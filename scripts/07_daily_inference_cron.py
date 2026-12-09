import io
import json
import os
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import Point, box, mapping
from shapely.ops import unary_union
from supabase import create_client

from ml_utils import PlattLogitCalibrator, classify_risk, compute_vpd_kpa  # noqa: F401

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()

MODEL_PATH = Path("models/winner_model.joblib")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")
PROVS_GEOJSON = Path("frontend/public/data/provinces_38.geojson")
PROFILES_JSON = Path("data/processed/zone_spatial_profiles.json")

WIB = timezone(timedelta(hours=7))
WITA = timezone(timedelta(hours=8))
WIT = timezone(timedelta(hours=9))

WITA_PROV_CODES = {"51", "52", "53", "62", "63", "64", "65", "71", "72", "73", "74", "75", "76"}
WIT_PROV_CODES = {"81", "82", "91", "92", "93", "94", "95", "96"}

BMKG_SLEEP_SEC = 1.1
HISTORY_WINDOW_DAYS = 30


def get_province_tz(province_id: str) -> timezone:
    pid = str(province_id).zfill(2)
    if pid in WIT_PROV_CODES:
        return WIT
    if pid in WITA_PROV_CODES:
        return WITA
    return WIB


def flatten_cuaca(cuaca_raw) -> list:
    slots = []
    for item in cuaca_raw:
        if isinstance(item, list):
            slots.extend(item)
        elif isinstance(item, dict):
            slots.append(item)
    return slots


def fetch_all_history_buffer(sb, cutoff_date: str) -> list[dict]:
    """Menarik seluruh baris weather_history_buffer dengan paginasi (melewati limit 1000 baris PostgREST)."""
    all_rows = []
    page_size = 1000
    offset = 0
    while True:
        resp = (
            sb.table("weather_history_buffer")
            .select("zone_id, obs_date, rain_mm, temp_max_c, humidity_min_pct")
            .gte("obs_date", cutoff_date)
            .order("obs_date", desc=False)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        all_rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return all_rows


def fetch_existing_hotspot_ids(sb) -> list:
    """Mengambil seluruh primary key `id` yang saat ini ada di active_hotspots (dengan paginasi)."""
    old_ids = []
    page_size = 1000
    offset = 0
    while True:
        resp = (
            sb.table("active_hotspots")
            .select("id")
            .order("id", desc=False)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        old_ids.extend(r["id"] for r in batch if "id" in r)
        if len(batch) < page_size:
            break
        offset += page_size
    return old_ids


def build_contiguous_30d_history(
    zone_records: list[dict], local_today: date, window_days: int = HISTORY_WINDOW_DAYS
) -> tuple[list[dict], int]:
    """
    Menyusun deret kalender 30 hari berturut-turut (H-30 s.d. H-1) tanpa tanggal bolong.
    - Jika ada hari terlewat (cron gagal), suhu & VPD diisi dari hari terdekat (ffill/bfill),
      sedangkan rain_mm diisi 0.0 mm agar ukuran jendela 7/14/30 hari tetap presisi kalender.
    Mengembalikan: (list_30_hari_terurut, jumlah_hari_terinterpolasi)
    """
    by_date = {}
    for rec in zone_records:
        d_str = str(rec["obs_date"])[:10]
        if d_str < local_today.isoformat():
            by_date[d_str] = rec

    calendar_dates = [
        (local_today - timedelta(days=offset)).isoformat()
        for offset in range(window_days, 0, -1)
    ]

    # Cari nilai awal fallback terdekat jika H-30 kebetulan kosong
    first_known = next((by_date[d] for d in calendar_dates if d in by_date), None)
    last_temp = float(first_known["temp_max_c"]) if first_known else 31.0
    last_vpd = float(first_known["vpd_kpa"]) if first_known else compute_vpd_kpa(31.0, 65.0)

    contiguous = []
    missing_days = 0
    for d_str in calendar_dates:
        if d_str in by_date:
            rec = by_date[d_str]
            last_temp = float(rec["temp_max_c"])
            last_vpd = float(rec["vpd_kpa"])
            contiguous.append({
                "obs_date": d_str,
                "rain_mm": float(rec["rain_mm"]),
                "temp_max_c": last_temp,
                "vpd_kpa": last_vpd,
            })
        else:
            missing_days += 1
            contiguous.append({
                "obs_date": d_str,
                "rain_mm": 0.0,
                "temp_max_c": last_temp,
                "vpd_kpa": last_vpd,
            })

    return contiguous, missing_days


def fetch_bmkg_forecast(session: requests.Session, adm4_code: str) -> dict:
    url = f"https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4={adm4_code}"
    for attempt in range(1, 4):
        try:
            time.sleep(BMKG_SLEEP_SEC)
            resp = session.get(url, timeout=(6, 12))
            if resp.status_code == 429:
                time.sleep(25)
                continue
            if resp.status_code != 200:
                return {}

            payload = resp.json()
            cuaca_raw = payload.get("data", [{}])[0].get("cuaca", [])
            slots = flatten_cuaca(cuaca_raw)
            if not slots:
                return {}

            grouped = defaultdict(list)
            for s in slots:
                dt_str = s.get("local_datetime") or s.get("datetime") or ""
                if len(dt_str) >= 10:
                    grouped[dt_str[:10]].append(s)

            daily = {}
            for tgl, day_slots in grouped.items():
                t_vals = [float(s["t"]) for s in day_slots if s.get("t") is not None]
                hu_vals = [float(s["hu"]) for s in day_slots if s.get("hu") is not None]
                ws_vals = [float(s["ws"]) for s in day_slots if s.get("ws") is not None]
                tp_vals = [float(s["tp"]) for s in day_slots if s.get("tp") is not None]

                if not (t_vals and hu_vals and ws_vals):
                    continue

                t_max = max(t_vals)
                hu_min = min(hu_vals)
                ws_max_ms = (max(ws_vals) / 3.6) * 0.748
                rain_mm = sum(tp_vals) if tp_vals else 0.0
                vpd = compute_vpd_kpa(t_max, hu_min)

                daily[tgl] = {
                    "temp_max_c": round(t_max, 2),
                    "humidity_min_pct": round(hu_min, 2),
                    "wind_speed_max_ms": round(ws_max_ms, 2),
                    "rain_mm": round(rain_mm, 2),
                    "vpd_kpa": round(vpd, 4),
                }
            return daily
        except Exception:
            time.sleep(3 * attempt)
    return {}


def compute_chained_rolling_features(
    past_30d_records: list[dict], future_items: list[tuple[int, date, dict]], local_today: date
) -> list[dict]:
    """
    Menghitung fitur memori kekeringan gambut & penguapan secara berantai berdasarkan kalender
    utuh (kebal terhadap slot horizon BMKG yang hilang maupun hari histori yang terlewat).
    """
    by_date = {
        rec["obs_date"]: {
            "rain_mm": rec["rain_mm"],
            "temp_max_c": rec["temp_max_c"],
            "vpd_kpa": rec["vpd_kpa"],
        }
        for rec in past_30d_records
    }

    for _, target_d, w in future_items:
        by_date[target_d.isoformat()] = {
            "rain_mm": w["rain_mm"],
            "temp_max_c": w["temp_max_c"],
            "vpd_kpa": w["vpd_kpa"],
        }

    # Pastikan urutan kalender dari H-30 s.d. max(target_d) tidak ada celah jika H+0/H+1 bolong dari BMKG
    max_h = max(h for h, _, _ in future_items)
    ordered_dates = [
        (local_today - timedelta(days=HISTORY_WINDOW_DAYS) + timedelta(days=i)).isoformat()
        for i in range(HISTORY_WINDOW_DAYS + max_h + 1)
    ]

    rains, temps, vpds = [], [], []
    date_to_idx = {}
    last_t = past_30d_records[-1]["temp_max_c"] if past_30d_records else 31.0
    last_v = past_30d_records[-1]["vpd_kpa"] if past_30d_records else 1.5

    for idx, d_str in enumerate(ordered_dates):
        if d_str in by_date:
            item = by_date[d_str]
            last_t = item["temp_max_c"]
            last_v = item["vpd_kpa"]
            rains.append(item["rain_mm"])
            temps.append(last_t)
            vpds.append(last_v)
        else:
            rains.append(0.0)
            temps.append(last_t)
            vpds.append(last_v)
        date_to_idx[d_str] = idx

    results = []
    for _, target_d, _ in future_items:
        end_i = date_to_idx[target_d.isoformat()] + 1
        r_slice_30 = rains[max(0, end_i - 30) : end_i]
        r_slice_14 = rains[max(0, end_i - 14) : end_i]
        r_slice_7 = rains[max(0, end_i - 7) : end_i]
        v_slice_7 = vpds[max(0, end_i - 7) : end_i]
        t_slice_7 = temps[max(0, end_i - 7) : end_i]

        streak = 0
        for val in reversed(rains[:end_i]):
            if val < 1.0:
                streak += 1
            else:
                break

        results.append({
            "rain_7d_mm": round(sum(r_slice_7), 2),
            "rain_14d_mm": round(sum(r_slice_14), 2),
            "rain_30d_mm": round(sum(r_slice_30), 2),
            "vpd_7d_mean": round(float(np.mean(v_slice_7)), 4),
            "temp_7d_mean": round(float(np.mean(t_slice_7)), 2),
            "dry_streak_days": streak,
        })
    return results


def sync_active_hotspots(sb, zones_gdf: gpd.GeoDataFrame, now_wib: datetime):
    if not FIRMS_MAP_KEY:
        print("[SKIP FIRMS] FIRMS_MAP_KEY belum diatur.")
        return

    print("Menarik titik panas aktif 24 jam NASA FIRMS (VIIRS_SNPP_NRT)...")
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/95,-11,141,6/1"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    text = resp.text.strip()
    if not text or "latitude" not in text.splitlines()[0]:
        print("  Tidak ada respon CSV valid dari FIRMS; mempertahankan data sebelumnya.")
        return

    df = pd.read_csv(io.StringIO(text))
    df["confidence"] = df["confidence"].astype(str).str.strip().str.lower()
    df = df[df["confidence"].isin(["n", "h", "nominal", "high"])].copy()
    df = df.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"]).reset_index(drop=True)

    # Catat seluruh ID lama SEBELUM melakukan insert agar bisa dihapus secara aman setelah insert tuntas
    old_hotspot_ids = fetch_existing_hotspot_ids(sb)

    if df.empty:
        if old_hotspot_ids:
            for i in range(0, len(old_hotspot_ids), 500):
                sb.table("active_hotspots").delete().in_("id", old_hotspot_ids[i : i + 500]).execute()
        sb.table("active_hotspot_areas").delete().neq("province_id", "").execute()
        print("  0 titik panas confidence nominal/high dalam 24 jam terakhir.")
        return

    df["pt_id"] = np.arange(len(df))
    half_deg = 0.00169
    pixel_polys = [
        box(lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    pts_gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lat, lon in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326",
    )
    pts_gdf["pixel_geom"] = pixel_polys

    if PROVS_GEOJSON.exists():
        provs_gdf = gpd.read_file(PROVS_GEOJSON)[["province_id", "geometry"]].copy()
        provs_buf = provs_gdf.to_crs("+proj=cea")
        provs_buf["geometry"] = provs_buf["geometry"].buffer(3000)
        provs_buf = provs_buf.to_crs("EPSG:4326")

        prov_joined = gpd.sjoin(pts_gdf, provs_buf, how="inner", predicate="within")
        prov_joined = prov_joined.drop_duplicates(subset=["pt_id"]).copy()

        zones_buf = zones_gdf[["zone_id", "geometry"]].to_crs("+proj=cea")
        zones_buf["geometry"] = zones_buf["geometry"].buffer(15000)
        zones_buf = zones_buf.to_crs("EPSG:4326")

        zone_matches = gpd.sjoin(
            prov_joined[["pt_id", "geometry"]], zones_buf, how="left", predicate="within"
        ).drop_duplicates(subset=["pt_id"])
        zone_map = dict(zip(zone_matches["pt_id"], zone_matches["zone_id"]))
        prov_joined["zone_id"] = prov_joined["pt_id"].map(zone_map)
        joined = prov_joined
    else:
        zones_buf = zones_gdf[["zone_id", "province_id", "geometry"]].to_crs("+proj=cea")
        zones_buf["geometry"] = zones_buf["geometry"].buffer(15000)
        zones_buf = zones_buf.to_crs("EPSG:4326")
        joined = gpd.sjoin(pts_gdf, zones_buf, how="inner", predicate="within")
        joined = joined.drop_duplicates(subset=["pt_id"])

    hotspot_rows = []
    polys_by_prov = defaultdict(list)

    for _, r in joined.iterrows():
        pid = str(r["province_id"]).zfill(2)
        pgeom = r["pixel_geom"]
        polys_by_prov[pid].append(pgeom)

        zid_val = r["zone_id"] if pd.notna(r.get("zone_id")) else None
        acq_dt = f"{r['acq_date']} {str(r['acq_time']).zfill(4)} UTC"
        hotspot_rows.append({
            "province_id": pid,
            "zone_id": zid_val,
            "lat": round(float(r["latitude"]), 5),
            "lon": round(float(r["longitude"]), 5),
            "confidence": str(r["confidence"]),
            "frp": round(float(r["frp"]), 2) if pd.notna(r.get("frp")) else None,
            "acq_datetime": acq_dt,
            "pixel_geojson": mapping(pgeom),
        })

    batch_ts = now_wib.isoformat()
    area_rows = []
    active_pids = set()
    for pid, geom_list in polys_by_prov.items():
        active_pids.add(pid)
        merged = unary_union(geom_list)
        merged_gs = gpd.GeoSeries([merged], crs="EPSG:4326").to_crs("+proj=cea")
        area_km2 = round(float(merged_gs.area.iloc[0] / 1e6), 4)
        area_rows.append({
            "province_id": pid,
            "hotspot_count": len(geom_list),
            "union_area_km2": area_km2,
            "union_area_ha": round(area_km2 * 100.0, 2),
            "updated_at": batch_ts,
        })

    # 1. INSERT-BEFORE-DELETE pada active_hotspots:
    # Masukkan semua titik baru terlebih dahulu; jika koneksi gagal di tengah jalan, titik lama masih aman
    for i in range(0, len(hotspot_rows), 500):
        sb.table("active_hotspots").insert(hotspot_rows[i : i + 500]).execute()

    if old_hotspot_ids:
        for i in range(0, len(old_hotspot_ids), 500):
            sb.table("active_hotspots").delete().in_("id", old_hotspot_ids[i : i + 500]).execute()

    # 2. UPSERT-BEFORE-CLEANUP pada active_hotspot_areas:
    # Upsert provinsi yang aktif sekarang, lalu hapus provinsi lama yang sudah tidak punya titik panas
    if area_rows:
        sb.table("active_hotspot_areas").upsert(area_rows).execute()
        existing_areas = sb.table("active_hotspot_areas").select("province_id").execute().data or []
        stale_pids = [r["province_id"] for r in existing_areas if r["province_id"] not in active_pids]
        if stale_pids:
            sb.table("active_hotspot_areas").delete().in_("province_id", stale_pids).execute()
    else:
        sb.table("active_hotspot_areas").delete().neq("province_id", "").execute()

    print(
        f"  {len(hotspot_rows)} titik panas aktif baru tersimpan "
        f"({len(old_hotspot_ids)} titik lama dibersihkan) & {len(area_rows)} ringkasan provinsi diperbarui."
    )


def main():
    now_utc = datetime.now(timezone.utc)
    now_wib = now_utc.astimezone(WIB)
    today_wib = now_wib.date()
    is_afternoon_run = now_wib.hour >= 14

    print(f"=== CRON INFERENSI KARHUTLA ({now_wib.strftime('%Y-%m-%d %H:%M WIB')}) ===")
    print(f"Mode proteksi sore H+0: {'AKTIF' if is_afternoon_run else 'NONAKTIF (Cron Pagi)'}")

    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    artifact = joblib.load(MODEL_PATH)
    base_model = artifact["base_model"]
    calibrator = artifact["calibrator"]
    feature_cols = artifact["features"]
    decision_threshold = float(artifact.get("threshold", 0.18))
    print(
        f"Model aktif: {artifact.get('model_name')} [{artifact.get('scenario')}] | "
        f"Threshold: {decision_threshold}"
    )

    spatial_profiles = {}
    if PROFILES_JSON.exists():
        spatial_profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))

    zones_resp = sb.table("monitoring_zones").select("*").execute()
    zones = zones_resp.data
    print(f"Memuat {len(zones)} zona pantauan dari Supabase...")

    cutoff_date = (today_wib - timedelta(days=35)).isoformat()
    hist_rows = fetch_all_history_buffer(sb, cutoff_date)
    print(f"Memuat {len(hist_rows):,} baris histori cuaca (35 hari terakhir) dari Supabase...")

    raw_hist_map = defaultdict(list)
    for row in hist_rows:
        t_c = float(row.get("temp_max_c") or 31.0)
        rh_p = float(row.get("humidity_min_pct") or 65.0)
        r_mm = float(row.get("rain_mm") or 0.0)
        raw_hist_map[row["zone_id"]].append({
            "obs_date": row["obs_date"],
            "rain_mm": r_mm,
            "temp_max_c": t_c,
            "vpd_kpa": compute_vpd_kpa(t_c, rh_p),
        })

    morning_h0_map = {}
    if is_afternoon_run:
        h0_resp = (
            sb.table("daily_predictions")
            .select("*")
            .eq("horizon", 0)
            .gte("forecast_date", today_wib.isoformat())
            .execute()
        )
        morning_h0_map = {(r["zone_id"], r["forecast_date"]): r for r in h0_resp.data}

    session = requests.Session()
    session.headers.update({"User-Agent": "KarhutlaRisk-DailyCron/2.1"})

    feature_rows, meta_rows, today_buffer_updates = [], [], []
    interpolated_zones_cnt = 0

    for idx, z in enumerate(zones, start=1):
        zid = z["zone_id"]
        local_tz = get_province_tz(z["province_id"])
        local_today = now_utc.astimezone(local_tz).date()
        local_is_afternoon = now_utc.astimezone(local_tz).hour >= 14

        daily_bmkg = fetch_bmkg_forecast(session, z["adm4_code"])
        if not daily_bmkg:
            continue

        horizon_items = []
        for h in [0, 1, 2]:
            target_d = local_today + timedelta(days=h)
            d_str = target_d.isoformat()
            w = daily_bmkg.get(d_str)

            if h == 0 and local_is_afternoon and (zid, d_str) in morning_h0_map:
                m0 = morning_h0_map[(zid, d_str)]
                w = {
                    "temp_max_c": float(m0["temp_max_c"]),
                    "humidity_min_pct": float(m0["humidity_min_pct"]),
                    "wind_speed_max_ms": float(m0["wind_speed_max_ms"]),
                    "rain_mm": max(float(m0["rain_mm"]), float(w["rain_mm"])) if w else float(m0["rain_mm"]),
                    "vpd_kpa": float(m0["vpd_kpa"]),
                }

            if w:
                horizon_items.append((h, target_d, w))

        if not horizon_items:
            continue

        # Reindex kalender H-30 s.d. H-1 agar bebas celah tanggal bolong
        past_30d, missing_cnt = build_contiguous_30d_history(
            raw_hist_map.get(zid, []), local_today, window_days=HISTORY_WINDOW_DAYS
        )
        if missing_cnt > 0:
            interpolated_zones_cnt += 1

        chained_feats = compute_chained_rolling_features(past_30d, horizon_items, local_today)

        z_prof = spatial_profiles.get(zid, {})
        hist_dens = float(z_prof.get("hist_fire_density", z["hist_fire_density"]))
        hist_day_rate = float(z_prof.get("hist_fire_day_rate", hist_dens))
        month_rate_map = z_prof.get("month_fire_rate", {})

        for (h, target_d, w), roll in zip(horizon_items, chained_feats):
            m = target_d.month
            zm_rate = float(month_rate_map.get(str(m), 0.02))

            feat_dict = {
                "temp_max_c": w["temp_max_c"],
                "humidity_min_pct": w["humidity_min_pct"],
                "wind_speed_max_ms": w["wind_speed_max_ms"],
                "rain_mm": w["rain_mm"],
                "vpd_kpa": w["vpd_kpa"],
                "rain_7d_mm": roll["rain_7d_mm"],
                "rain_14d_mm": roll["rain_14d_mm"],
                "rain_30d_mm": roll["rain_30d_mm"],
                "vpd_7d_mean": roll["vpd_7d_mean"],
                "temp_7d_mean": roll["temp_7d_mean"],
                "dry_streak_days": roll["dry_streak_days"],
                "month_sin": float(np.sin(2.0 * np.pi * m / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * m / 12.0)),
                "hist_fire_density": hist_dens,
                "hist_fire_day_rate": hist_day_rate,
                "zone_month_fire_rate": zm_rate,
                "drought_exposure": round(roll["vpd_7d_mean"] * hist_dens, 6),
                "area_km2": float(z["area_km2"]),
            }
            feature_rows.append([feat_dict[col] for col in feature_cols])
            meta_rows.append((zid, target_d.isoformat(), h, feat_dict))

            if h == 0:
                today_buffer_updates.append({
                    "zone_id": zid,
                    "obs_date": target_d.isoformat(),
                    "rain_mm": w["rain_mm"],
                    "temp_max_c": w["temp_max_c"],
                    "humidity_min_pct": w["humidity_min_pct"],
                })

        if idx % 30 == 0 or idx == len(zones):
            print(f"  Progres BMKG: {idx}/{len(zones)} zona selesai...", flush=True)

    if interpolated_zones_cnt > 0:
        print(
            f"  [INFO] Reindex kalender 30 hari mengisi celah tanggal bolong pada {interpolated_zones_cnt} zona."
        )

    if feature_rows:
        X_live = pd.DataFrame(feature_rows, columns=feature_cols)
        raw_probs = base_model.predict_proba(X_live)[:, 1]
        cal_probs = calibrator.transform(raw_probs)

        pred_upserts = []
        for (zid, fdate, h, fdict), prob in zip(meta_rows, cal_probs):
            p_val = round(float(prob), 4)
            pred_upserts.append({
                "zone_id": zid,
                "forecast_date": fdate,
                "horizon": h,
                "prob_calibrated": p_val,
                "risk_category": classify_risk(p_val, threshold=decision_threshold),
                "temp_max_c": fdict["temp_max_c"],
                "humidity_min_pct": fdict["humidity_min_pct"],
                "wind_speed_max_ms": fdict["wind_speed_max_ms"],
                "rain_mm": fdict["rain_mm"],
                "vpd_kpa": fdict["vpd_kpa"],
                "rain_7d_mm": fdict["rain_7d_mm"],
                "dry_streak_days": int(fdict["dry_streak_days"]),
                "updated_at": now_wib.isoformat(),
            })

        for i in range(0, len(pred_upserts), 500):
            sb.table("daily_predictions").upsert(pred_upserts[i : i + 500]).execute()
        print(f"Berhasil menyimpan {len(pred_upserts)} baris prediksi aktif ke Supabase.")

    if today_buffer_updates:
        sb.table("weather_history_buffer").upsert(today_buffer_updates).execute()
        sb.table("weather_history_buffer").delete().lt(
            "obs_date", (today_wib - timedelta(days=45)).isoformat()
        ).execute()

    try:
        zones_gdf = gpd.read_file(ZONES_GEOJSON)
        sync_active_hotspots(sb, zones_gdf, now_wib)
    except Exception as exc:
        print(f"[WARN FIRMS] Sinkronisasi titik panas aktif gagal, prediksi cuaca tetap aman: {exc}")

    print("=== PIPELINE CRON SELESAI ===")


if __name__ == "__main__":
    main()