from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/firms")
OUT_PATH = Path("data/processed/firms_clean_2013_2025.parquet")

LAT_MIN, LAT_MAX = -11.0, 6.0
LON_MIN, LON_MAX = 95.0, 141.0


def main():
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

    # 1. Filter bounding box Indonesia
    full = full[
        (full["latitude"].between(LAT_MIN, LAT_MAX))
        & (full["longitude"].between(LON_MIN, LON_MAX))
    ]

    # 2. Audit & filter sumber panas non-vegetasi (1=volcano, 2=static industrial flare, 3=offshore)
    if "type" in full.columns:
        type_num = pd.to_numeric(full["type"], errors="coerce")
        counts = type_num.value_counts(dropna=False).to_dict()
        print(
            f"\nAudit kolom 'type' FIRMS -> "
            f"0 (Vegetasi): {counts.get(0.0, 0):,} | "
            f"1 (Gunung Api): {counts.get(1.0, 0):,} | "
            f"2 (Statis/Flare): {counts.get(2.0, 0):,} | "
            f"3 (Offshore): {counts.get(3.0, 0):,} | "
            f"NaN (NRT): {sum(v for k, v in counts.items() if pd.isna(k)):,}"
        )
        before_type = len(full)
        full = full[(type_num == 0) | (type_num.isna())].copy()
        print(f"Membuang {before_type - len(full):,} titik non-vegetasi (gunung api/flare/offshore).")
        full = full.drop(columns=["type"])

    # 3. Filter confidence nominal & high
    full["confidence"] = full["confidence"].astype(str).str.strip().str.lower()
    full = full[full["confidence"].isin(["n", "h", "nominal", "high"])]

    # 4. Parse tanggal & filter rentang 2013-2025
    full["acq_date"] = pd.to_datetime(full["acq_date"], errors="coerce")
    full = full.dropna(subset=["acq_date"])
    full["year"] = full["acq_date"].dt.year
    full = full[full["year"].between(2013, 2025)]

    # 5. Deduplikasi
    dedup_cols = [c for c in ["latitude", "longitude", "acq_date", "acq_time"] if c in full.columns]
    full = full.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_PATH, index=False)

    print(f"\nTotal baris mentah : {total_awal:,}")
    print(f"Total baris bersih : {len(full):,}")
    print(f"Disimpan ke        : {OUT_PATH}\n")

    print("=== DISTRIBUSI HOTSPOT VEGETASI PER TAHUN ===")
    yearly = full.groupby("year").size()
    for yr, cnt in yearly.items():
        split = "TRAIN" if yr <= 2022 else ("VAL  " if yr == 2023 else "TEST ")
        print(f"  {yr} [{split}]: {cnt:>9,} hotspot")


if __name__ == "__main__":
    main()