import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pandas as pd

from nrt_exclusion_rules import (
    detect_persistent_static_heat_cells,
    filter_nrt_static_hotspots,
)

RAW_DIR = REPO_ROOT / "data" / "raw" / "firms"
OUT_PATH = REPO_ROOT / "data" / "processed" / "firms_clean_2013_2025.parquet"
DETECTED_STATIC_CSV = REPO_ROOT / "data" / "processed" / "detected_static_heat_cells.csv"

LAT_MIN, LAT_MAX = -11.0, 6.0
LON_MIN, LON_MAX = 95.0, 141.0


def main():
    parser = argparse.ArgumentParser(
        description="Membersihkan data NASA FIRMS VIIRS S-NPP Indonesia (2013-2025) dari sumber panas non-vegetasi."
    )
    parser.add_argument(
        "--skip-auto-static",
        action="store_true",
        help="Nonaktifkan detektor otomatis sel panas statis lintas musim (hanya gunakan katalog lokasi & kolom type).",
    )
    args = parser.parse_args()

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        print(f"[ERROR] Tidak ada file CSV di {RAW_DIR.resolve()}")
        return

    print(f"Menemukan {len(csv_files)} file CSV FIRMS. Memproses...\n")
    frames = []
    use_cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "daynight", "type"]

    for fpath in csv_files:
        header = pd.read_csv(fpath, nrows=0).columns.tolist()
        selected = [c for c in use_cols if c in header]
        df = pd.read_csv(fpath, usecols=selected, low_memory=False)
        frames.append(df)
        print(f"  - {fpath.name}: {len(df):,} baris")

    full = pd.concat(frames, ignore_index=True)
    total_awal = len(full)

    full = full[
        (full["latitude"].between(LAT_MIN, LAT_MAX))
        & (full["longitude"].between(LON_MIN, LON_MAX))
    ].copy()

    if "type" in full.columns:
        type_num = pd.to_numeric(full["type"], errors="coerce")
        counts = type_num.value_counts(dropna=False).to_dict()
        print(
            f"\nAudit kolom 'type' FIRMS SP -> "
            f"0 (Vegetasi): {counts.get(0.0, 0):,} | "
            f"1 (Gunung Api): {counts.get(1.0, 0):,} | "
            f"2 (Statis/Flare): {counts.get(2.0, 0):,} | "
            f"3 (Offshore): {counts.get(3.0, 0):,} | "
            f"NaN (NRT): {sum(v for k, v in counts.items() if pd.isna(k)):,}"
        )
        before_type = len(full)
        full = full[(type_num == 0) | (type_num.isna())].copy()
        print(f"  [1/3] Membuang {before_type - len(full):,} titik non-vegetasi berdasarkan kolom 'type' FIRMS.")
        full = full.drop(columns=["type"])

    full["confidence"] = full["confidence"].astype(str).str.strip().str.lower()
    full = full[full["confidence"].isin(["n", "h", "nominal", "high"])].copy()

    full["acq_date"] = pd.to_datetime(full["acq_date"], errors="coerce")
    full = full.dropna(subset=["acq_date"])
    full["year"] = full["acq_date"].dt.year
    full = full[full["year"].between(2013, 2025)]

    dedup_cols = [c for c in ["latitude", "longitude", "acq_date", "acq_time"] if c in full.columns]
    full = full.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    # 2/3. Filter katalog kawah gunung api aktif & kawasan industri berat/kilang/smelter
    full, excl_audit = filter_nrt_static_hotspots(full)
    print(
        f"  [2/3] Filter katalog gunung api & kawasan industri membuang "
        f"{excl_audit['excluded_by_static_site']:,} titik panas non-karhutla."
    )
    if excl_audit["site_hits"]:
        for site_label, cnt in list(excl_audit["site_hits"].items())[:12]:
            print(f"        • {site_label}: {cnt:,} titik")

    # 3/3. Deteksi otomatis sel grid 0.02 deg (~2.2 km) yang menyala sepanjang musim hujan & kemarau
    if not args.skip_auto_static:
        static_mask, static_report = detect_persistent_static_heat_cells(full, date_col="acq_date")
        auto_cnt = int(static_mask.sum())
        if auto_cnt > 0:
            DETECTED_STATIC_CSV.parent.mkdir(parents=True, exist_ok=True)
            static_report.to_csv(DETECTED_STATIC_CSV, index=False, encoding="utf-8")
            full = full[~static_mask].reset_index(drop=True)
            print(
                f"  [3/3] Detektor otomatis sumber panas persisten membuang {auto_cnt:,} titik "
                f"pada {len(static_report)} sel grid statis (audit: {DETECTED_STATIC_CSV})."
            )
        else:
            print("  [3/3] Detektor otomatis sumber panas persisten: 0 sel tambahan ditemukan.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_PATH, index=False)

    print(f"\nTotal baris mentah : {total_awal:,}")
    print(f"Total baris bersih : {len(full):,}")
    print(f"Disimpan ke        : {OUT_PATH}\n")

    print("=== DISTRIBUSI HOTSPOT VEGETASI BERSIH PER TAHUN ===")
    yearly = full.groupby("year").size()
    for yr, cnt in yearly.items():
        split = "TRAIN" if yr <= 2022 else ("VAL  " if yr == 2023 else "TEST ")
        print(f"  {yr} [{split}]: {cnt:>9,} hotspot")


if __name__ == "__main__":
    main()