"""
Pipeline Cron Inferensi Harian Karhutla (Open-Meteo Actual Backfill + BMKG Prakiraan + NASA FIRMS NRT).

Asumsi Zona Waktu (Timezone) & Slot Prakiraan BMKG:
1. Runner GitHub Actions (`ubuntu-latest`) selalu berjalan dalam zona waktu UTC (`timezone.utc`),
   dan jadwal cron (`23:17 UTC` / `06:17 WIB` serta `11:17 UTC` / `18:17 WIB`) dapat mengalami
   antrean tunda 3-6,5 jam (mis. jadwal sore baru dieksekusi pukul `17:25 UTC` = `00:25 WIB`
   hari berikutnya, atau jadwal pagi baru berjalan pukul `03:00 UTC` = `10:00 WIB`).
2. Indonesia memiliki 3 zona waktu tetap tanpa DST:
   - WIB  (`Asia/Jakarta`,  UTC+7)
   - WITA (`Asia/Makassar`, UTC+8)
   - WIT  (`Asia/Jayapura`, UTC+9)
3. Endpoint `/publik/prakiraan-cuaca?adm4=...` BMKG mengembalikan `local_datetime` sesuai
   zona waktu lokal desa/kecamatan masing-masing dan membuang slot 3-jaman yang sudah lewat
   pada hari berjalan (1 hari utuh = 8 slot 3-jaman; `< 6` slot berarti sebagian slot pagi/siang
   hari tersebut sudah terlewat dari respons API).
4. Pemisahan Cuaca Aktual vs Prakiraan (P1):
   - Untuk histori `H-5 s.d. H-1`, pipeline menyinkronkan akumulasi cuaca aktual 24 jam penuh
     dari Open-Meteo sesuai zona waktu lokal provinsi (`Asia/Jakarta`, `Asia/Makassar`, `Asia/Jayapura`),
     sehingga `rain_7d_mm`, `rain_30d_mm`, `api_30d_mm`, dan `dry_streak_days` tidak bias kering
     akibat terpotongnya slot pagi prakiraan BMKG atau hari cron yang terlewat.
   - Untuk horizon prakiraan `H+0 s.d. H+2`, pipeline menarik prakiraan BMKG secara konkuren
     terukur (`ThreadPoolExecutor` + *global rate limiter*) dengan proteksi puncak cuaca `H+0`.
"""

import io
import json
import os
import sys
import threading
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# WAJIB: Pastikan folder `scripts/` berada di `sys.path` sebelum `joblib.load` dipanggil
# agar kelas kustom `ml_utils.PlattLogitCalibrator` di dalam `models/winner_model.joblib` terbaca.
SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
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
from sklearn.exceptions import InconsistentVersionWarning
from supabase import create_client

from live_ops import (
    build_alert_digest,
    compute_live_verification_metrics,
    extract_local_hotspot_counts,
    send_webhook_alert,
)
from ml_utils import (  # noqa: F401
    WIB,
    WIT,
    WITA,
    PlattLogitCalibrator,
    classify_risk,
    compute_api_30d_window,
    compute_vpd_kpa,
    fetch_open_meteo_past_weather,
    get_province_tz,
    normalize_fire_rate_to_ref_area,
)
from nrt_exclusion_rules import filter_nrt_static_hotspots
from v3_features import compute_live_fire_persistence

load_dotenv(REPO_ROOT / ".env")
load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "https://hotspotriskid.vercel.app").strip()

MODEL_PATH = REPO_ROOT / "models" / "winner_model.joblib"
ZONES_GEOJSON = REPO_ROOT / "data" / "processed" / "monitoring_zones.geojson"
PROVS_GEOJSON = REPO_ROOT / "frontend" / "public" / "data" / "provinces_38.geojson"
PROFILES_JSON = REPO_ROOT / "data" / "processed" / "zone_spatial_profiles.json"

BMKG_MAX_WORKERS = max(1, min(8, int(os.environ.get("BMKG_MAX_WORKERS", "4"))))
BMKG_MIN_INTERVAL_SEC = max(0.2, float(os.environ.get("BMKG_MIN_INTERVAL_SEC", "0.35")))
HISTORY_WINDOW_DAYS = 30
# Hari prakiraan BMKG utuh memiliki 8 slot 3-jaman; < 6 slot menandakan slot awal hari sudah terpotong.
MIN_FULL_DAY_BMKG_SLOTS = 6
# Selaras dengan BUFFER_METERS = 5000 pada 04_build_ml_dataset.py.
ZONE_HOTSPOT_BUFFER_METERS = int(os.environ.get("FIRMS_ZONE_BUFFER_METERS", "5000"))

ENABLE_OPEN_METEO_BACKFILL = os.environ.get("ENABLE_OPEN_METEO_BACKFILL", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
OPEN_METEO_LOOKBACK_DAYS = max(1, min(14, int(os.environ.get("OPEN_METEO_LOOKBACK_DAYS", "5"))))


class BMKGRateLimiter:
    """Rate limiter lintas thread agar request paralel ke API publik BMKG tetap sopan & bebas 429."""

    def __init__(self, min_interval_sec: float = 0.35):
        self.min_interval_sec = float(min_interval_sec)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_turn(self):
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.min_interval_sec
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.min_interval_sec
        if sleep_for > 0:
            time.sleep(sleep_for)

    def trigger_cooldown(self, seconds: float = 25.0):
        with self._lock:
            target = time.monotonic() + float(seconds)
            if target > self._next_allowed:
                self._next_allowed = target


_thread_local = threading.local()


def _get_worker_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "KarhutlaRisk-DailyCron/2.3"})
        _thread_local.session = sess
    return sess


def load_model_artifact(model_path: Path) -> dict:
    """Memuat artefak winner_model.joblib sekaligus mengaudit konsistensi versi scikit-learn."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        artifact = joblib.load(model_path)

    for w_item in caught:
        if issubclass(w_item.category, InconsistentVersionWarning):
            print(f"[WARN MODEL VERSION] {w_item.message}", flush=True)

    return artifact


def flatten_cuaca(cuaca_raw) -> list:
    slots = []
    for item in cuaca_raw:
        if isinstance(item, list):
            slots.extend(item)
        elif isinstance(item, dict):
            slots.append(item)
    return slots


def sync_recent_actual_weather(sb, zones: list[dict], now_utc: datetime) -> int:
    """
    Menyinkronkan cuaca aktual 24 jam penuh (H-lookback s.d. H-1) dari Open-Meteo ke
    weather_history_buffer sebelum perhitungan fitur memori kekeringan 30 hari.
    """
    if not ENABLE_OPEN_METEO_BACKFILL or not zones:
        return 0

    actual_rows = fetch_open_meteo_past_weather(
        zones,
        now_utc=now_utc,
        days=OPEN_METEO_LOOKBACK_DAYS,
        user_agent="KarhutlaRisk-DailyCron-ActualBackfill/2.3",
    )
    if not actual_rows:
        return 0

    for i in range(0, len(actual_rows), 500):
        sb.table("weather_history_buffer").upsert(actual_rows[i : i + 500]).execute()
    return len(actual_rows)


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


def fetch_bmkg_forecast(adm4_code: str, limiter: BMKGRateLimiter) -> dict:
    url = f"https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4={adm4_code}"
    session = _get_worker_session()

    for attempt in range(1, 4):
        try:
            limiter.wait_turn()
            resp = session.get(url, timeout=(6, 12))
            if resp.status_code == 429:
                limiter.trigger_cooldown(25.0)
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
                    "slot_count": len(day_slots),
                }
            return daily
        except Exception:
            time.sleep(2 * attempt)
    return {}


def fetch_all_bmkg_forecasts_concurrent(zones: list[dict]) -> dict[str, dict]:
    """Menarik prakiraan BMKG seluruh zona secara konkuren terukur (aman kuota publik BMKG)."""
    limiter = BMKGRateLimiter(min_interval_sec=BMKG_MIN_INTERVAL_SEC)
    results_by_zone: dict[str, dict] = {}
    total = len(zones)
    completed = 0

    with ThreadPoolExecutor(max_workers=BMKG_MAX_WORKERS) as pool:
        future_to_zid = {
            pool.submit(fetch_bmkg_forecast, z["adm4_code"], limiter): z["zone_id"]
            for z in zones
        }
        for fut in as_completed(future_to_zid):
            zid = future_to_zid[fut]
            completed += 1
            try:
                results_by_zone[zid] = fut.result()
            except Exception:
                results_by_zone[zid] = {}

            if completed % 35 == 0 or completed == total:
                print(
                    f"  Progres BMKG ({BMKG_MAX_WORKERS} worker): {completed}/{total} zona selesai...",
                    flush=True,
                )

    return results_by_zone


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
            "api_30d_mm": round(compute_api_30d_window(r_slice_30), 2),
            "vpd_7d_mean": round(float(np.mean(v_slice_7)), 4),
            "temp_7d_mean": round(float(np.mean(t_slice_7)), 2),
            "dry_streak_days": streak,
        })
    return results


def upsert_daily_predictions_resilient(sb, pred_upserts: list[dict]):
    """
    Menyimpan baris prediksi harian beserta kolom memori gambut baru (`rain_30d_mm`, `vpd_7d_mean`).
    Apabila database Supabase belum menjalankan migrasi ALTER TABLE untuk kedua kolom opsional
    tersebut, otomatis melakukan fallback ke skema kolom dasar tanpa memutus layanan.
    """
    optional_cols = ("rain_30d_mm", "vpd_7d_mean")
    try:
        for i in range(0, len(pred_upserts), 500):
            sb.table("daily_predictions").upsert(pred_upserts[i : i + 500]).execute()
    except Exception as exc:
        err_str = str(exc)
        if any(col in err_str for col in optional_cols):
            print(
                "  [INFO] Kolom rain_30d_mm / vpd_7d_mean belum dimigrasi di Supabase; "
                "menyimpan dengan skema dasar (jalankan ALTER TABLE di supabase/schema.sql)."
            )
            legacy_rows = [
                {k: v for k, v in row.items() if k not in optional_cols}
                for row in pred_upserts
            ]
            for i in range(0, len(legacy_rows), 500):
                sb.table("daily_predictions").upsert(legacy_rows[i : i + 500]).execute()
        else:
            raise


def _is_missing_db_object_error(exc: Exception, obj_name: str) -> bool:
    err = str(exc)
    return any(tok in err for tok in ("PGRST202", "PGRST205", "42883", "42P01", obj_name))


def replace_active_hotspots_atomic(sb, hotspot_rows: list[dict], area_rows: list[dict]) -> bool:
    """
    Mengganti isi active_hotspots & active_hotspot_areas secara atomik via PostgreSQL RPC.
    Fallback otomatis ke insert+delete bila RPC belum dimigrasi di Supabase.
    """
    try:
        sb.rpc(
            "replace_active_hotspots",
            {"p_hotspots": hotspot_rows, "p_areas": area_rows},
        ).execute()
        return True
    except Exception as exc:
        if not _is_missing_db_object_error(exc, "replace_active_hotspots"):
            raise

        old_hotspot_ids = fetch_existing_hotspot_ids(sb)
        for i in range(0, len(hotspot_rows), 500):
            sb.table("active_hotspots").insert(hotspot_rows[i : i + 500]).execute()
        if old_hotspot_ids:
            for i in range(0, len(old_hotspot_ids), 500):
                sb.table("active_hotspots").delete().in_("id", old_hotspot_ids[i : i + 500]).execute()

        if area_rows:
            active_pids = {r["province_id"] for r in area_rows}
            sb.table("active_hotspot_areas").upsert(area_rows).execute()
            existing_areas = sb.table("active_hotspot_areas").select("province_id").execute().data or []
            stale_pids = [r["province_id"] for r in existing_areas if r["province_id"] not in active_pids]
            if stale_pids:
                sb.table("active_hotspot_areas").delete().in_("province_id", stale_pids).execute()
        else:
            sb.table("active_hotspot_areas").delete().neq("province_id", "").execute()

        print(
            "  [INFO] RPC replace_active_hotspots belum dimigrasi di Supabase; "
            "memakai fallback non-atomik (jalankan supabase/schema.sql)."
        )
        return False


def fetch_prediction_archive_window(sb, start_date: str) -> list[dict]:
    """Menarik baris prediction_archive sejak start_date dengan paginasi (>1000 baris)."""
    all_rows = []
    page_size = 1000
    offset = 0
    while True:
        resp = (
            sb.table("prediction_archive")
            .select(
                "zone_id, forecast_date, prob_calibrated, risk_category, "
                "decision_threshold, observed_hotspot_count, observed_fire"
            )
            .gte("forecast_date", start_date)
            .order("forecast_date", desc=False)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        all_rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return all_rows


def archive_and_verify_predictions(
    sb,
    pred_upserts: list[dict],
    firms_hotspots: list[dict] | None,
    zones: list[dict],
    decision_threshold: float,
    model_name: str,
    now_wib: datetime,
):
    """
    Mengarsipkan snapshot prediksi H+0 ke prediction_archive, memverifikasi hasil terhadap
    FIRMS NRT 24 jam, dan memperbarui metrik live 30 hari di live_verification_metrics.
    """
    today_wib = now_wib.date()
    today_iso = today_wib.isoformat()
    now_iso = now_wib.isoformat()

    try:
        archive_rows = [
            {
                "zone_id": r["zone_id"],
                "forecast_date": r["forecast_date"],
                "prob_calibrated": r["prob_calibrated"],
                "risk_category": r["risk_category"],
                "decision_threshold": decision_threshold,
                "model_name": model_name,
                "archived_at": now_iso,
            }
            for r in (pred_upserts or [])
            if int(r.get("horizon", -1)) == 0
        ]
        for i in range(0, len(archive_rows), 500):
            sb.table("prediction_archive").upsert(archive_rows[i : i + 500]).execute()

        if archive_rows:
            print(f"  [ARSIP] {len(archive_rows)} snapshot prediksi H+0 disimpan ke prediction_archive.")

        if firms_hotspots is None:
            print("  [VERIFIKASI LIVE] Dilewati karena feed FIRMS tidak tersedia pada siklus ini.")
            return

        zone_tz_map = {z["zone_id"]: get_province_tz(z["province_id"]) for z in zones}
        counts_by_key = extract_local_hotspot_counts(firms_hotspots, zone_tz_map, default_tz=WIB)

        window_start_iso = (today_wib - timedelta(days=30)).isoformat()
        archive_window = fetch_prediction_archive_window(sb, window_start_iso)

        verif_updates = []
        verified_30d = []
        for row in archive_window:
            zid = row["zone_id"]
            fdate = str(row["forecast_date"])[:10]
            cnt = counts_by_key.get((zid, fdate), 0)
            prev_cnt = row.get("observed_hotspot_count")
            prev_fire = row.get("observed_fire")

            new_fire = prev_fire
            new_cnt = prev_cnt
            if cnt > 0:
                new_cnt = max(int(prev_cnt or 0), cnt)
                new_fire = True
            elif fdate < today_iso and prev_fire is None:
                # Hari lokal telah selesai tanpa hotspot FIRMS -> finalisasi sebagai 0 api
                new_cnt = 0
                new_fire = False

            if new_fire != prev_fire or new_cnt != prev_cnt:
                verif_updates.append({
                    "zone_id": zid,
                    "forecast_date": fdate,
                    "prob_calibrated": row["prob_calibrated"],
                    "risk_category": row["risk_category"],
                    "decision_threshold": row.get("decision_threshold") or decision_threshold,
                    "observed_hotspot_count": new_cnt,
                    "observed_fire": new_fire,
                    "verified_at": now_iso,
                })
                row = {**row, "observed_hotspot_count": new_cnt, "observed_fire": new_fire}

            if fdate < today_iso and row.get("observed_fire") is not None:
                verified_30d.append(row)

        for i in range(0, len(verif_updates), 500):
            sb.table("prediction_archive").upsert(verif_updates[i : i + 500]).execute()

        # Retensi 90 hari agar ukuran tabel arsip tetap ringan
        sb.table("prediction_archive").delete().lt(
            "forecast_date", (today_wib - timedelta(days=90)).isoformat()
        ).execute()

        metrics = compute_live_verification_metrics(verified_30d, window_days=30)
        if metrics:
            metrics["updated_at"] = now_iso
            sb.table("live_verification_metrics").upsert(metrics).execute()
            print(
                f"  [VERIFIKASI LIVE 30H] {metrics['total_samples']} sampel "
                f"({metrics['positive_samples']} hari api) | "
                f"Prec={metrics['precision']} | Rec={metrics['recall']} | "
                f"PR-AUC={metrics['pr_auc']} | Brier={metrics['brier_score']}"
            )
    except Exception as exc:
        if _is_missing_db_object_error(exc, "prediction_archive") or _is_missing_db_object_error(
            exc, "live_verification_metrics"
        ):
            print(
                "  [INFO] Tabel prediction_archive / live_verification_metrics belum dimigrasi di Supabase "
                "(jalankan supabase/schema.sql untuk mengaktifkan drift monitoring)."
            )
        else:
            print(f"  [WARN ARSIP/VERIFIKASI] Gagal memperbarui arsip verifikasi live: {exc}")


def sync_active_hotspots(sb, zones_gdf: gpd.GeoDataFrame, now_wib: datetime) -> list[dict] | None:
    if not FIRMS_MAP_KEY:
        print("[SKIP FIRMS] FIRMS_MAP_KEY belum diatur.")
        return None

    print("Menarik titik panas aktif 24 jam NASA FIRMS (VIIRS_SNPP_NRT)...")
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/95,-11,141,6/1"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    text = resp.text.strip()
    if not text or "latitude" not in text.splitlines()[0]:
        print("  Tidak ada respon CSV valid dari FIRMS; mempertahankan data sebelumnya.")
        return None

    df = pd.read_csv(io.StringIO(text))
    df["confidence"] = df["confidence"].astype(str).str.strip().str.lower()
    df = df[df["confidence"].isin(["n", "h", "nominal", "high"])].copy()
    df = df.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"]).reset_index(drop=True)

    # Filter titik panas statis non-karhutla (gunung api aktif, kilang, smelter, pabrik baja)
    df, excl_audit = filter_nrt_static_hotspots(df)
    if not excl_audit["filter_enabled"]:
        print("  [FILTER NRT STATIS] NONAKTIF (FIRMS_EXCLUDE_STATIC_SOURCES=0).")
    else:
        total_excl = excl_audit["excluded_by_firms_type"] + excl_audit["excluded_by_static_site"]
        if total_excl > 0:
            print(
                f"  [FILTER NRT STATIS] Mengecualikan {total_excl} dari {excl_audit['input_count']} titik panas "
                f"non-karhutla (type!=0: {excl_audit['excluded_by_firms_type']}, "
                f"sumber statis: {excl_audit['excluded_by_static_site']} -> {excl_audit['site_hits']})."
            )
        else:
            print(
                f"  [FILTER NRT STATIS] Aktif — 0 dari {excl_audit['input_count']} titik panas berada di radius eksklusi."
            )

    if df.empty:
        atomic_ok = replace_active_hotspots_atomic(sb, [], [])
        mode = "atomic RPC" if atomic_ok else "fallback"
        print(f"  0 titik panas vegetasi aktif (confidence nominal/high) dalam 24 jam terakhir ({mode}).")
        return []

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

        # Cocokkan ke zona terdekat dalam radius ZONE_HOTSPOT_BUFFER_METERS (default 5 km, konsisten dgn training)
        prov_cea = prov_joined[["pt_id", "geometry"]].to_crs("+proj=cea")
        zones_cea = zones_gdf[["zone_id", "geometry"]].to_crs("+proj=cea")
        zone_matches = (
            gpd.sjoin_nearest(
                prov_cea,
                zones_cea,
                how="left",
                max_distance=ZONE_HOTSPOT_BUFFER_METERS,
                distance_col="dist_m",
            )
            .sort_values("dist_m", na_position="last")
            .drop_duplicates(subset=["pt_id"])
        )
        zone_map = dict(zip(zone_matches["pt_id"], zone_matches["zone_id"]))
        prov_joined["zone_id"] = prov_joined["pt_id"].map(zone_map)
        joined = prov_joined
    else:
        pts_cea = pts_gdf.to_crs("+proj=cea")
        zones_cea = zones_gdf[["zone_id", "province_id", "geometry"]].to_crs("+proj=cea")
        joined_cea = (
            gpd.sjoin_nearest(
                pts_cea,
                zones_cea,
                how="inner",
                max_distance=ZONE_HOTSPOT_BUFFER_METERS,
                distance_col="dist_m",
            )
            .sort_values("dist_m", na_position="last")
            .drop_duplicates(subset=["pt_id"])
        )
        joined = joined_cea.to_crs("EPSG:4326")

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
    for pid, geom_list in polys_by_prov.items():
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

    atomic_ok = replace_active_hotspots_atomic(sb, hotspot_rows, area_rows)
    mode = "atomic RPC" if atomic_ok else "fallback"
    print(
        f"  {len(hotspot_rows)} titik panas aktif & {len(area_rows)} ringkasan provinsi diperbarui ({mode})."
    )
    return hotspot_rows


def main():
    # Runner GitHub Actions beroperasi dalam UTC; konversi eksplisit ke WIB (Asia/Jakarta, UTC+7)
    # untuk logging & batas minimum tanggal valid nasional (WIB <= WITA <= WIT).
    now_utc = datetime.now(timezone.utc)
    now_wib = now_utc.astimezone(WIB)
    today_wib = now_wib.date()

    print(
        f"=== CRON INFERENSI KARHUTLA "
        f"(Runner: {now_utc.strftime('%Y-%m-%d %H:%M UTC')} | "
        f"Jakarta: {now_wib.strftime('%Y-%m-%d %H:%M WIB')}) ==="
    )
    print(
        f"Proteksi H+0 berbasis zona waktu lokal (WIB/WITA/WIT) & kelengkapan slot BMKG "
        f"(min {MIN_FULL_DAY_BMKG_SLOTS}/8 slot): AKTIF"
    )

    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    artifact = load_model_artifact(MODEL_PATH)
    base_model = artifact["base_model"]
    calibrator = artifact["calibrator"]
    feature_cols = artifact["features"]
    decision_threshold = float(artifact.get("threshold", 0.19))
    print(
        f"Model aktif: {artifact.get('model_name')} [{artifact.get('scenario')}] | "
        f"Threshold: {decision_threshold} | "
        f"sklearn(base={getattr(base_model, '_sklearn_version', 'n/a')}, "
        f"calib={getattr(calibrator, '_sklearn_version', 'n/a')})"
    )

    spatial_profiles = {}
    if PROFILES_JSON.exists():
        spatial_profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))

    zones_resp = sb.table("monitoring_zones").select("*").execute()
    zones = zones_resp.data or []
    print(f"Memuat {len(zones)} zona pantauan dari Supabase...")

    # P1: Rekonsiliasi cuaca aktual 24 jam penuh (H-5 s.d. H-1) dari Open-Meteo
    # agar weather_history_buffer tidak hanya berisi sisa slot prakiraan BMKG.
    try:
        synced_actual_cnt = sync_recent_actual_weather(sb, zones, now_utc)
        if synced_actual_cnt > 0:
            print(
                f"Sinkronisasi cuaca aktual Open-Meteo ({OPEN_METEO_LOOKBACK_DAYS} hari terakhir): "
                f"{synced_actual_cnt:,} baris diperbarui."
            )
    except Exception as exc:
        print(f"[WARN OPEN-METEO] Gagal memperbarui cuaca aktual H-1, memakai buffer yang ada: {exc}")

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

    # Selalu muat baseline H+0 hari berjalan lintas WIB/WITA/WIT (tidak dibatasi jam WIB >= 14).
    h0_cutoff = (now_utc.date() - timedelta(days=1)).isoformat()
    h0_resp = (
        sb.table("daily_predictions")
        .select("*")
        .eq("horizon", 0)
        .gte("forecast_date", h0_cutoff)
        .execute()
    )
    existing_h0_map = {
        (r["zone_id"], str(r["forecast_date"])[:10]): r
        for r in (h0_resp.data or [])
    }

    # Sinkronkan FIRMS lebih dulu (non-fatal) agar fitur persistensi api v3 (<= H-1) selalu segar
    firms_hotspots = None
    try:
        zones_gdf = gpd.read_file(ZONES_GEOJSON)
        firms_hotspots = sync_active_hotspots(sb, zones_gdf, now_wib)
    except Exception as exc:
        print(f"[WARN FIRMS] Sinkronisasi titik panas aktif gagal, prediksi cuaca tetap aman: {exc}")

    archive_30d_rows = []
    try:
        archive_30d_rows = fetch_prediction_archive_window(
            sb, (today_wib - timedelta(days=31)).isoformat()
        )
    except Exception as exc:
        if not _is_missing_db_object_error(exc, "prediction_archive"):
            print(f"[WARN ARSIP] Gagal membaca riwayat persistensi 30h: {exc}")

    zone_tz_map = {z["zone_id"]: get_province_tz(z["province_id"]) for z in zones}
    local_today_by_zone = {
        z["zone_id"]: now_utc.astimezone(zone_tz_map[z["zone_id"]]).date()
        for z in zones
    }
    active_counts_by_key = (
        extract_local_hotspot_counts(firms_hotspots, zone_tz_map, default_tz=WIB)
        if firms_hotspots
        else {}
    )
    live_persistence_map = compute_live_fire_persistence(
        zones,
        archive_rows=archive_30d_rows,
        active_counts_by_key=active_counts_by_key,
        local_today_by_zone=local_today_by_zone,
        neighbor_radius_km=75.0,
    )

    # P1: Tarik prakiraan BMKG secara paralel terukur (ThreadPoolExecutor + Global Rate Limiter)
    bmkg_by_zone = fetch_all_bmkg_forecasts_concurrent(zones)

    feature_rows, meta_rows, today_buffer_updates = [], [], []
    interpolated_zones_cnt = 0
    protected_h0_cnt = 0

    for z in zones:
        zid = z["zone_id"]
        local_tz = zone_tz_map[zid]
        local_now = now_utc.astimezone(local_tz)
        local_today = local_now.date()
        local_is_afternoon = local_now.hour >= 12

        daily_bmkg = bmkg_by_zone.get(zid) or {}
        if not daily_bmkg:
            continue

        horizon_items = []
        for h in [0, 1, 2]:
            target_d = local_today + timedelta(days=h)
            d_str = target_d.isoformat()
            w = daily_bmkg.get(d_str)

            existing_m0 = existing_h0_map.get((zid, d_str)) if h == 0 else None
            is_partial_day = (w is None) or (int(w.get("slot_count", 0)) < MIN_FULL_DAY_BMKG_SLOTS)

            # Lindungi H+0 hari lokal berjalan apabila slot pagi/siang BMKG sudah mulai terpotong (< 6 slot)
            # atau jam lokal sudah melewati tengah hari (>= 12:00 waktu setempat).
            if h == 0 and existing_m0 is not None and (local_is_afternoon or is_partial_day):
                if w is not None:
                    t_merged = max(float(existing_m0["temp_max_c"]), float(w["temp_max_c"]))
                    hu_merged = min(float(existing_m0["humidity_min_pct"]), float(w["humidity_min_pct"]))
                    ws_merged = max(float(existing_m0["wind_speed_max_ms"]), float(w["wind_speed_max_ms"]))
                    rain_merged = max(float(existing_m0["rain_mm"]), float(w["rain_mm"]))
                    w = {
                        "temp_max_c": round(t_merged, 2),
                        "humidity_min_pct": round(hu_merged, 2),
                        "wind_speed_max_ms": round(ws_merged, 2),
                        "rain_mm": round(rain_merged, 2),
                        "vpd_kpa": round(compute_vpd_kpa(t_merged, hu_merged), 4),
                        "slot_count": int(w.get("slot_count", 0)),
                    }
                else:
                    t_prev = float(existing_m0["temp_max_c"])
                    hu_prev = float(existing_m0["humidity_min_pct"])
                    w = {
                        "temp_max_c": round(t_prev, 2),
                        "humidity_min_pct": round(hu_prev, 2),
                        "wind_speed_max_ms": round(float(existing_m0["wind_speed_max_ms"]), 2),
                        "rain_mm": round(float(existing_m0["rain_mm"]), 2),
                        "vpd_kpa": round(
                            float(existing_m0.get("vpd_kpa") or compute_vpd_kpa(t_prev, hu_prev)), 4
                        ),
                        "slot_count": 0,
                    }
                protected_h0_cnt += 1

            if w:
                horizon_items.append((h, target_d, w))

        if not horizon_items:
            continue

        past_30d, missing_cnt = build_contiguous_30d_history(
            raw_hist_map.get(zid, []), local_today, window_days=HISTORY_WINDOW_DAYS
        )
        if missing_cnt > 0:
            interpolated_zones_cnt += 1

        chained_feats = compute_chained_rolling_features(past_30d, horizon_items, local_today)

        z_prof = spatial_profiles.get(zid, {})
        area_km2 = float(z["area_km2"])
        hist_dens = float(z_prof.get("hist_fire_density", z["hist_fire_density"]))
        hist_day_rate = float(z_prof.get("hist_fire_day_rate", hist_dens))
        month_rate_map = z_prof.get("month_fire_rate", {})
        month_rate_norm_map = z_prof.get("month_fire_rate_norm", {})
        z_pers = live_persistence_map.get(zid, {
            "fire_lag_1d": 0,
            "fire_count_7d_lag": 0.0,
            "days_since_last_fire": 30,
            "neighbor_hotspot_count_7d": 0.0,
        })

        for (h, target_d, w), roll in zip(horizon_items, chained_feats):
            m = target_d.month
            zm_rate = float(month_rate_map.get(str(m), 0.02))
            zm_rate_norm = float(
                month_rate_norm_map.get(
                    str(m), normalize_fire_rate_to_ref_area(zm_rate, area_km2)
                )
            )

            # shortcut: H+1/H+2 freezes 7d fire load from latest observed H-1 state; upgrade to separate horizon models if H+2 calibration drifts
            feat_dict = {
                "temp_max_c": w["temp_max_c"],
                "humidity_min_pct": w["humidity_min_pct"],
                "wind_speed_max_ms": w["wind_speed_max_ms"],
                "rain_mm": w["rain_mm"],
                "vpd_kpa": w["vpd_kpa"],
                "rain_7d_mm": roll["rain_7d_mm"],
                "rain_14d_mm": roll["rain_14d_mm"],
                "rain_30d_mm": roll["rain_30d_mm"],
                "api_30d_mm": roll["api_30d_mm"],
                "vpd_7d_mean": roll["vpd_7d_mean"],
                "temp_7d_mean": roll["temp_7d_mean"],
                "temp_anomaly_7d": round(w["temp_max_c"] - roll["temp_7d_mean"], 2),
                "vpd_anomaly_7d": round(w["vpd_kpa"] - roll["vpd_7d_mean"], 4),
                "dry_streak_days": roll["dry_streak_days"],
                "month_sin": float(np.sin(2.0 * np.pi * m / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * m / 12.0)),
                "hist_fire_density": hist_dens,
                "hist_fire_day_rate": hist_day_rate,
                "zone_month_fire_rate": zm_rate,
                "zone_month_fire_rate_norm": round(zm_rate_norm, 6),
                "drought_exposure": round(roll["vpd_7d_mean"] * hist_dens, 6),
                "drought_exposure_norm": round(roll["vpd_7d_mean"] * zm_rate_norm, 6),
                "area_km2": area_km2,
                "log_area_km2": round(float(np.log1p(max(area_km2, 1.0))), 4),
                "fire_lag_1d": int(z_pers["fire_lag_1d"]),
                "fire_count_7d_lag": float(z_pers["fire_count_7d_lag"]),
                "days_since_last_fire": min(30, int(z_pers["days_since_last_fire"]) + int(h)),
                "neighbor_hotspot_count_7d": float(z_pers["neighbor_hotspot_count_7d"]),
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

    if protected_h0_cnt > 0:
        print(
            f"  [INFO] Proteksi slot H+0 menggabungkan puncak cuaca harian pada {protected_h0_cnt} zona."
        )
    if interpolated_zones_cnt > 0:
        print(
            f"  [INFO] Reindex kalender 30 hari mengisi celah tanggal bolong pada {interpolated_zones_cnt} zona."
        )

    pred_upserts = []
    if feature_rows:
        X_live = pd.DataFrame(feature_rows, columns=feature_cols)
        raw_probs = base_model.predict_proba(X_live)[:, 1]
        cal_probs = calibrator.transform(raw_probs)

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
                "rain_30d_mm": fdict["rain_30d_mm"],
                "vpd_7d_mean": fdict["vpd_7d_mean"],
                "dry_streak_days": int(fdict["dry_streak_days"]),
                "updated_at": now_wib.isoformat(),
            })

        upsert_daily_predictions_resilient(sb, pred_upserts)

        # Bersihkan baris prediksi basi per horizon (WIB adalah batas tanggal paling awal di Indonesia:
        # today_wib <= today_wita <= today_wit).
        for h_clean in (0, 1, 2):
            min_valid_date = (today_wib + timedelta(days=h_clean)).isoformat()
            (
                sb.table("daily_predictions")
                .delete()
                .eq("horizon", h_clean)
                .lt("forecast_date", min_valid_date)
                .execute()
            )
        print(f"Berhasil menyimpan {len(pred_upserts)} baris prediksi aktif ke Supabase.")

    if today_buffer_updates:
        sb.table("weather_history_buffer").upsert(today_buffer_updates).execute()
        sb.table("weather_history_buffer").delete().lt(
            "obs_date", (today_wib - timedelta(days=45)).isoformat()
        ).execute()

    archive_and_verify_predictions(
        sb,
        pred_upserts=pred_upserts,
        firms_hotspots=firms_hotspots,
        zones=zones,
        decision_threshold=decision_threshold,
        model_name=str(artifact.get("model_name") or ""),
        now_wib=now_wib,
    )

    # Notifikasi peringatan dini opsional (hanya berjalan bila secret webhook/Telegram dikonfigurasi)
    has_alert_channel = bool(ALERT_WEBHOOK_URL or (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID))
    if pred_upserts and has_alert_channel:
        prev_h0_by_zone = {}
        for (zid_k, _), row in sorted(existing_h0_map.items(), key=lambda kv: kv[0][1]):
            prev_h0_by_zone[zid_k] = row
        zones_by_id = {z["zone_id"]: z for z in zones}
        alert_msg = build_alert_digest(
            pred_upserts,
            prev_h0_by_zone=prev_h0_by_zone,
            zones_by_id=zones_by_id,
            now_wib=now_wib,
            dashboard_url=DASHBOARD_URL,
        )
        if alert_msg:
            try:
                sent = send_webhook_alert(
                    alert_msg,
                    webhook_url=ALERT_WEBHOOK_URL,
                    telegram_bot_token=TELEGRAM_BOT_TOKEN,
                    telegram_chat_id=TELEGRAM_CHAT_ID,
                )
                print(f"  [ALERT] Ringkasan peringatan dini terkirim ke: {', '.join(sent)}.")
            except Exception as exc:
                print(f"  [WARN ALERT] Pengiriman notifikasi gagal (prediksi tetap tersimpan): {exc}")
        else:
            print("  [ALERT] 0 zona berstatus Ekstrem atau melonjak >=2 tingkat; tidak mengirim notifikasi.")

    print("=== PIPELINE CRON SELESAI ===")


if __name__ == "__main__":
    main()