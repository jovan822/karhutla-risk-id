import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

PROVS_CSV = Path("data/processed/provinces_38.csv")
ZONES_CSV = Path("data/processed/monitoring_zones.csv")
METRICS_JSON = Path("models/model_metrics.json")
POWER_DIR = Path("data/raw/nasa_power")

WIB = timezone(timedelta(hours=7))


def main():
    sb = create_client(SUPABASE_URL, SUPABASE_KEY)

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

    print("3/4. Mengunggah hasil evaluasi 6 kandidat model ML...")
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

    print("4/4. Menyiapkan buffer cuaca awal 14 hari terakhir...")
    today_wib = datetime.now(WIB).date()
    buffer_rows = []
    for _, z in zones_df.iterrows():
        zid = z["zone_id"]
        pfile = POWER_DIR / f"{zid}.parquet"
        if not pfile.exists():
            continue
        wdf = pd.read_parquet(pfile).sort_values("date").tail(14).reset_index(drop=True)
        for idx, r in wdf.iterrows():
            obs_date = (today_wib - timedelta(days=(14 - idx))).isoformat()
            buffer_rows.append({
                "zone_id": zid,
                "obs_date": obs_date,
                "rain_mm": float(r["PRECTOTCORR"]),
                "temp_max_c": float(r["T2M_MAX"]),
                "humidity_min_pct": 65.0,
            })

    # Upsert per batch 500 baris
    for i in range(0, len(buffer_rows), 500):
        sb.table("weather_history_buffer").upsert(buffer_rows[i : i + 500]).execute()
    print(f"     {len(buffer_rows):,} baris buffer awal tersimpan.")
    print("\n=== SEEDING SUPABASE SELESAI ===")


if __name__ == "__main__":
    main()