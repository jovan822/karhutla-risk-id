import io
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import Point, box, mapping
from shapely.ops import unary_union
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()

MODEL_PATH = Path("models/winner_model.joblib")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")

WIB = timezone(timedelta(hours=7))
BMKG_SLEEP_SEC = 1.1


class PlattLogitCalibrator(BaseEstimator):
    """Wajib ada di namespace __main__ agar joblib.load dapat memuat winner_model.joblib."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def _to_logit(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y: np.ndarray):
        X_logit = self._to_logit(probs)
        self.lr_ = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
        self.lr_.fit(X_logit, y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        X_logit = self._to_logit(probs)
        return self.lr_.predict_proba(X_logit)[:, 1]


def flatten_cuaca(cuaca_raw) -> list:
    slots = []
    for item in cuaca_raw:
        if isinstance(item, list):
            slots.extend(item)
        elif isinstance(item, dict):
            slots.append(item)
    return slots


def classify_risk(prob: float) -> str:
    """Selaras dengan Decision Threshold (0.32) dan P99 Test Set (0.8211) LightGBM Plan B."""
    if prob >= 0.78:
        return "Ekstrem"
    if prob >= 0.50:
        return "Tinggi"
    if prob >= 0.32:
        return "Sedang"
    return "Rendah"


def fetch_bmkg_forecast(session: requests.Session, adm4_code: str) -> dict:
    """Mengembalikan ringkasan cuaca per tanggal YYYY-MM-DD dari API BMKG."""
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
                # Konversi km/jam -> m/s sekaligus koreksi ketinggian angin 10m BMKG ke 2m NASA POWER
                ws_max_ms = (max(ws_vals) / 3.6) * 0.748
                rain_mm = sum(tp_vals) if tp_vals else 0.0

                es = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
                vpd = max(0.0, es * (1.0 - (hu_min / 100.0)))

                daily[tgl] = {
                    "temp_max_c": round(t_max, 2),
                    "humidity_min_pct": round(hu_min, 2),
                    "wind_speed_max_ms": round(ws_max_ms, 2),
                    "rain_mm": round(rain_mm, 2),
                    "vpd_kpa": round(float(vpd), 4),
                }
            return daily
        except Exception:
            time.sleep(3 * attempt)
    return {}


def compute_streak_and_7d(past_rains: list, future_rains: list) -> list:
    """Menghitung (rain_7d_mm, dry_streak_days) secara berantai untuk H+0, H+1, H+2."""
    history = list(past_rains)
    results = []
    for r in future_rains:
        history.append(r)
        rain_7d = round(sum(history[-7:]), 2)
        streak = 0
        for val in reversed(history):
            if val < 1.0:
                streak += 1
            else:
                break
        results.append((rain_7d, streak))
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
        print("  Tidak ada data titik panas aktif baru dari FIRMS.")
        return

    df = pd.read_csv(io.StringIO(text))
    df["confidence"] = df["confidence"].astype(str).str.strip().str.lower()
    df = df[df["confidence"].isin(["n", "h", "nominal", "high"])].copy()

    if df.empty:
        sb.table("active_hotspots").delete().neq("id", 0).execute()
        sb.table("active_hotspot_areas").delete().neq("province_id", "").execute()
        print("  0 titik panas confidence nominal/high dalam 24 jam terakhir.")
        return

    # Buat kotak piksel 375m x 375m (~0.00169 derajat setengah sisi)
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

    # Cocokkan ke zona pantauan / provinsi terdekat (buffer ~15 km)
    zones_buf = zones_gdf[["zone_id", "province_id", "geometry"]].copy()
    zones_buf["geometry"] = zones_buf["geometry"].buffer(0.13)
    joined = gpd.sjoin(pts_gdf, zones_buf, how="inner", predicate="within")
    joined = joined.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])

    hotspot_rows = []
    polys_by_prov = defaultdict(list)

    for _, r in joined.iterrows():
        pid = str(r["province_id"]).zfill(2)
        pgeom = r["pixel_geom"]
        polys_by_prov[pid].append(pgeom)

        acq_dt = f"{r['acq_date']} {str(r['acq_time']).zfill(4)} UTC"
        hotspot_rows.append({
            "province_id": pid,
            "zone_id": r["zone_id"],
            "lat": round(float(r["latitude"]), 5),
            "lon": round(float(r["longitude"]), 5),
            "confidence": str(r["confidence"]),
            "frp": round(float(r["frp"]), 2) if pd.notna(r.get("frp")) else None,
            "acq_datetime": acq_dt,
            "pixel_geojson": mapping(pgeom),
        })

    # Hitung luas unik pasca-geometric union per provinsi
    area_rows = []
    for pid, geom_list in polys_by_prov.items():
        merged = unary_union(geom_list)
        merged_gs = gpd.GeoSeries([merged], crs="EPSG:4326").to_crs("+proj=cea")
        area_km2 = round(float(merged_gs.area.iloc[0] / 1e6), 4)
        area_rows.append({
            "province_id": pid,
            "hotspot_count": len(geom_list),
            "union_area_km2": area_km2,
            "union_area_ha": round(area_km2 * 100.0, 2),
            "updated_at": now_wib.isoformat(),
        })

    sb.table("active_hotspots").delete().neq("id", 0).execute()
    for i in range(0, len(hotspot_rows), 500):
        sb.table("active_hotspots").insert(hotspot_rows[i : i + 500]).execute()

    sb.table("active_hotspot_areas").delete().neq("province_id", "").execute()
    if area_rows:
        sb.table("active_hotspot_areas").upsert(area_rows).execute()

    print(f"  {len(hotspot_rows)} titik panas aktif & {len(area_rows)} ringkasan luas union tersimpan.")


def main():
    now_wib = datetime.now(WIB)
    today_date = now_wib.date()
    is_afternoon_run = now_wib.hour >= 14
    print(f"=== CRON INFERENSI KARHUTLA ({now_wib.strftime('%Y-%m-%d %H:%M WIB')}) ===")
    print(f"Mode proteksi sore H+0: {'AKTIF' if is_afternoon_run else 'NONAKTIF (Cron Pagi)'}")

    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    artifact = joblib.load(MODEL_PATH)
    base_model = artifact["base_model"]
    calibrator = artifact["calibrator"]
    feature_cols = artifact["features"]

    zones_resp = sb.table("monitoring_zones").select("*").execute()
    zones = zones_resp.data
    print(f"Memuat {len(zones)} zona pantauan dari Supabase...")

    # Ambil riwayat hujan 14 hari terakhir per zona
    cutoff_date = (today_date - timedelta(days=14)).isoformat()
    hist_resp = (
        sb.table("weather_history_buffer")
        .select("zone_id, obs_date, rain_mm")
        .gte("obs_date", cutoff_date)
        .lt("obs_date", today_date.isoformat())
        .order("obs_date", desc=False)
        .execute()
    )
    past_rain_map = defaultdict(list)
    for row in hist_resp.data:
        past_rain_map[row["zone_id"]].append(float(row["rain_mm"]))

    # Ambil prediksi H+0 pagi jika sekarang adalah cron sore
    morning_h0_map = {}
    if is_afternoon_run:
        h0_resp = (
            sb.table("daily_predictions")
            .select("*")
            .eq("horizon", 0)
            .eq("forecast_date", today_date.isoformat())
            .execute()
        )
        morning_h0_map = {r["zone_id"]: r for r in h0_resp.data}

    session = requests.Session()
    session.headers.update({"User-Agent": "KarhutlaRisk-DailyCron/1.0"})

    feature_rows = []
    meta_rows = []
    today_buffer_updates = []

    for idx, z in enumerate(zones, start=1):
        zid = z["zone_id"]
        daily_bmkg = fetch_bmkg_forecast(session, z["adm4_code"])
        if not daily_bmkg:
            continue

        horizon_items = []
        for h in [0, 1, 2]:
            target_d = today_date + timedelta(days=h)
            d_str = target_d.isoformat()
            w = daily_bmkg.get(d_str)

            # Proteksi H+0 saat cron sore: pertahankan puncak siang dari cron pagi
            if h == 0 and is_afternoon_run and zid in morning_h0_map:
                m0 = morning_h0_map[zid]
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

        past_rains = past_rain_map.get(zid, [0.0] * 7)
        future_rains = [item[2]["rain_mm"] for item in horizon_items]
        chained_drought = compute_streak_and_7d(past_rains, future_rains)

        for (h, target_d, w), (rain_7d, streak) in zip(horizon_items, chained_drought):
            m = target_d.month
            feat_dict = {
                "temp_max_c": w["temp_max_c"],
                "humidity_min_pct": w["humidity_min_pct"],
                "wind_speed_max_ms": w["wind_speed_max_ms"],
                "rain_mm": w["rain_mm"],
                "vpd_kpa": w["vpd_kpa"],
                "rain_7d_mm": rain_7d,
                "dry_streak_days": streak,
                "month_sin": float(np.sin(2.0 * np.pi * m / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * m / 12.0)),
                "hist_fire_density": float(z["hist_fire_density"]),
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
                "risk_category": classify_risk(p_val),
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

    zones_gdf = gpd.read_file(ZONES_GEOJSON)
    sync_active_hotspots(sb, zones_gdf, now_wib)
    print("=== PIPELINE CRON SELESAI ===")


if __name__ == "__main__":
    main()