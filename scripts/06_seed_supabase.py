import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

from ml_utils import WIB, fetch_open_meteo_past_weather

load_dotenv(REPO_ROOT / ".env")
load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

PROVS_CSV = REPO_ROOT / "data" / "processed" / "provinces_38.csv"
ZONES_CSV = REPO_ROOT / "data" / "processed" / "monitoring_zones.csv"
METRICS_JSON = REPO_ROOT / "models" / "model_metrics.json"

SEED_HISTORY_DAYS = 35


def sync_model_evaluations_safely(sb, metrics_data: dict) -> int:
    """
    Memperbarui tabel model_evaluations secara aman (insert baris baru terlebih dahulu,
    baru hapus ID lama) agar kegagalan insert tidak pernah mengosongkan tabel produksi.
    """
    existing_resp = sb.table("model_evaluations").select("id").execute()
    old_ids = [r["id"] for r in (existing_resp.data or []) if "id" in r]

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

    if old_ids:
        sb.table("model_evaluations").delete().in_("id", old_ids).execute()

    return len(eval_rows)


def main():
    parser = argparse.ArgumentParser(description="Seed master data & evaluasi model ke Supabase.")
    parser.add_argument(
        "--only-eval",
        action="store_true",
        help="Hanya memperbarui tabel model_evaluations tanpa menarik ulang histori cuaca.",
    )
    args = parser.parse_args()

    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    zones_df = None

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

    print("3/4. Mengunggah hasil evaluasi kandidat model ML secara aman (insert-then-cleanup)...")
    metrics_data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    saved_cnt = sync_model_evaluations_safely(sb, metrics_data)
    print(f"     {saved_cnt} baris evaluasi model tersimpan.")

    if args.only_eval:
        print("\n=== UPDATE model_evaluations SELESAI ===")
        return

    now_utc = datetime.now(timezone.utc)
    today_wib = now_utc.astimezone(WIB).date()
    print(
        f"4/4. Menarik cuaca AKTUAL {SEED_HISTORY_DAYS} hari terakhir lintas WIB/WITA/WIT "
        f"({(today_wib - timedelta(days=SEED_HISTORY_DAYS)).isoformat()} s.d. {(today_wib - timedelta(days=1)).isoformat()})..."
    )
    buffer_rows = fetch_open_meteo_past_weather(
        zones_df.to_dict(orient="records"),
        now_utc=now_utc,
        days=SEED_HISTORY_DAYS,
        user_agent="KarhutlaRisk-InitialSeeder/2.2",
    )

    sb.table("weather_history_buffer").delete().lt(
        "obs_date", (today_wib - timedelta(days=45)).isoformat()
    ).execute()

    for i in range(0, len(buffer_rows), 500):
        sb.table("weather_history_buffer").upsert(buffer_rows[i : i + 500]).execute()

    print(f"     {len(buffer_rows):,} baris buffer cuaca aktual {SEED_HISTORY_DAYS} hari tersimpan.")
    print("\n=== SEEDING SUPABASE SELESAI ===")


if __name__ == "__main__":
    main()