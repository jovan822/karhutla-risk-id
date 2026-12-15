import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

PROVS_CSV = Path("data/processed/provinces_38.csv")
ZONES_CSV = Path("data/processed/monitoring_zones.csv")
METRICS_JSON = Path("models/model_metrics.json")

WIB = timezone(timedelta(hours=7))
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
SEED_HISTORY_DAYS = 35  # Mencukupi penuh kebutuhan fitur rain_30d_mm & dry_streak_days


def fetch_realtime_past_weather(zones_df: pd.DataFrame, today_wib, days: int = SEED_HISTORY_DAYS) -> list[dict]:
    """Menarik cuaca aktual H-35 s.d. H-1 secara batch dari Open-Meteo."""
    session = requests.Session()
    session.headers.update({"User-Agent": "KarhutlaRisk-InitialSeeder/2.0"})

    start_date = (today_wib - timedelta(days=days)).isoformat()
    end_date = (today_wib - timedelta(days=1)).isoformat()

    buffer_rows = []
    batch_size = 35
    zone_records = zones_df.to_dict(orient="records")

    for b_start in range(0, len(zone_records), batch_size):
        batch = zone_records[b_start : b_start + batch_size]
        lats = ",".join(str(round(float(z["lat"]), 4)) for z in batch)
        lons = ",".join(str(round(float(z["lon"]), 4)) for z in batch)

        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "precipitation_sum,temperature_2m_max,relative_humidity_2m_min",
            "timezone": "Asia/Jakarta",
        }

        payload = None
        for attempt in range(1, 4):
            try:
                resp = session.get(OPEN_METEO_URL, params=params, timeout=35)
                if resp.status_code == 429:
                    time.sleep(10 * attempt)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Gagal menarik histori {days} hari Open-Meteo: {exc}") from exc
                time.sleep(3 * attempt)

        items = payload if isinstance(payload, list) else [payload]

        for z, item in zip(batch, items):
            daily = item.get("daily", {})
            dates = daily.get("time", [])
            rains = daily.get("precipitation_sum", [])
            tmaxs = daily.get("temperature_2m_max", [])
            rhmins = daily.get("relative_humidity_2m_min", [])

            for idx, d_str in enumerate(dates):
                rain_val = rains[idx] if idx < len(rains) and rains[idx] is not None else 0.0
                tmax_val = tmaxs[idx] if idx < len(tmaxs) and tmaxs[idx] is not None else 31.0
                rh_val = rhmins[idx] if idx < len(rhmins) and rhmins[idx] is not None else 65.0

                buffer_rows.append({
                    "zone_id": z["zone_id"],
                    "obs_date": d_str,
                    "rain_mm": round(max(0.0, float(rain_val)), 2),
                    "temp_max_c": round(float(tmax_val), 2),
                    "humidity_min_pct": round(float(min(100.0, max(5.0, rh_val))), 2),
                })

        time.sleep(0.5)

    return buffer_rows


def main():
    parser = argparse.ArgumentParser(description="Seed master data & evaluasi model ke Supabase.")
    parser.add_argument(
        "--only-eval",
        action="store_true",
        help="Hanya memperbarui tabel model_evaluations tanpa menarik ulang histori cuaca.",
    )
    args = parser.parse_args()

    sb = create_client(SUPABASE_URL, SUPABASE_KEY)

    if not args.only_eval:
        print("1/4. Mengunggah 38 provinsi...")
        provs_df = pd.read_csv(PROVS_CSV)
        provs_df["province_id"] = provs_df["province_id"].astype(str).str.zfill(2)
        sb.table("provinces").upsert(provs_df.to_dict(orient="records")).execute()
        print(f"     {len(provs_df)} provinsi tersimpan.")

        print("2/4. Mengunggah zona pantauan kecamatan...")
        zones_df = pd.read_csv(ZONES_CSV)
        zones_df["province_id"] = zones_df["province_id"].astype(str).str.zfill(2)
        sb.table("monitoring_zones").upsert(zones_df.to_dict(orient="records")).execute()
        print(f"     {len(zones_df)} zona tersimpan.")

    print("3/4. Mengunggah hasil evaluasi 6 kandidat model ML (termasuk F1.5-Score)...")
    metrics_data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    sb.table("model_evaluations").delete().neq("id", 0).execute()
    eval_rows = []
    for m in metrics_data["models"]:
        eval_rows.append({
            "model_name": m["model_name"],
            "scenario": m["scenario"],
            "decision_threshold": m["decision_threshold"],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "f1_5_score": m["f1_5_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier_score": m["brier_score"],
            "false_positive_rate": m["false_positive_rate"],
            "confusion_matrix_json": m["confusion_matrix"],
            "feature_importance_json": m["feature_importance_pct"],
            "is_active": m["is_active"],
        })
    sb.table("model_evaluations").insert(eval_rows).execute()
    print(f"     {len(eval_rows)} baris evaluasi model tersimpan.")

    if args.only_eval:
        print("\n=== UPDATE model_evaluations SELESAI ===")
        return

    today_wib = datetime.now(WIB).date()
    print(
        f"4/4. Menarik cuaca AKTUAL {SEED_HISTORY_DAYS} hari terakhir "
        f"({(today_wib - timedelta(days=SEED_HISTORY_DAYS)).isoformat()} s.d. {(today_wib - timedelta(days=1)).isoformat()})..."
    )
    buffer_rows = fetch_realtime_past_weather(zones_df, today_wib, days=SEED_HISTORY_DAYS)

    sb.table("weather_history_buffer").delete().lt(
        "obs_date", (today_wib - timedelta(days=45)).isoformat()
    ).execute()

    for i in range(0, len(buffer_rows), 500):
        sb.table("weather_history_buffer").upsert(buffer_rows[i : i + 500]).execute()

    print(f"     {len(buffer_rows):,} baris buffer cuaca aktual {SEED_HISTORY_DAYS} hari tersimpan.")
    print("\n=== SEEDING SUPABASE SELESAI ===")


if __name__ == "__main__":
    main()