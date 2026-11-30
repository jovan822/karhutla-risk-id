from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ZONES_CSV = Path("data/processed/monitoring_zones.csv")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")
FIRMS_PARQUET = Path("data/processed/firms_clean_2013_2025.parquet")
POWER_DIR = Path("data/raw/nasa_power")

OUT_DIR = Path("data/processed/dataset")
NEG_POS_RATIO = 2  # Rasio negatif:positif khusus di Train Set (1:2)
RANDOM_SEED = 42


def compute_dry_streak(rain_series: pd.Series, threshold: float = 1.0) -> np.ndarray:
    """Menghitung jumlah hari berturut-turut dengan curah hujan di bawah threshold."""
    is_dry = (rain_series.values < threshold)
    streaks = np.zeros(len(is_dry), dtype=np.int32)
    count = 0
    for i, dry in enumerate(is_dry):
        if dry:
            count += 1
        else:
            count = 0
        streaks[i] = count
    return streaks


def engineer_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)

    df["temp_max_c"] = df["T2M_MAX"].astype(np.float32)

    # Hitung RH_min dari T2M_MAX dan T2MDEW (rumus Magnus-Tetens)
    es_tmax = 0.6108 * np.exp((17.27 * df["temp_max_c"]) / (df["temp_max_c"] + 237.3))
    ea_tdew = 0.6108 * np.exp((17.27 * df["T2MDEW"]) / (df["T2MDEW"] + 237.3))
    df["humidity_min_pct"] = np.clip(100.0 * (ea_tdew / es_tmax), 5.0, 100.0).astype(np.float32)

    df["wind_speed_max_ms"] = df["WS2M_MAX"].clip(lower=0.0).astype(np.float32)
    df["rain_mm"] = df["PRECTOTCORR"].clip(lower=0.0).astype(np.float32)

    # Vapor Pressure Deficit (VPD dalam kPa)
    df["vpd_kpa"] = (es_tmax * (1.0 - (df["humidity_min_pct"] / 100.0))).clip(lower=0.0).astype(np.float32)

    # Memori kekeringan: akumulasi hujan 7 hari & rentetan hari kering
    df["rain_7d_mm"] = df["rain_mm"].rolling(window=7, min_periods=1).sum().astype(np.float32)
    df["dry_streak_days"] = compute_dry_streak(df["rain_mm"], threshold=1.0)

    # Fitur siklikal bulan
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)

    df["year"] = df["date"].dt.year.astype(np.int16)
    return df


def main():
    print("1/4. Memuat poligon zona pantauan & data hotspot FIRMS...")
    zones_df = pd.read_csv(ZONES_CSV)
    zones_gdf = gpd.read_file(ZONES_GEOJSON)[["zone_id", "geometry"]]

    # Beri buffer ~5 km (0.045 derajat) pada poligon kecamatan agar api di perbatasan ikut terdeteksi
    zones_buf = zones_gdf.copy()
    zones_buf["geometry"] = zones_buf["geometry"].buffer(0.045)

    firms = pd.read_parquet(FIRMS_PARQUET, columns=["latitude", "longitude", "acq_date"])
    firms_gdf = gpd.GeoDataFrame(
        {"date": pd.to_datetime(firms["acq_date"]).dt.normalize()},
        geometry=gpd.points_from_xy(firms["longitude"], firms["latitude"]),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(firms_gdf, zones_buf, how="inner", predicate="within")
    fire_events = joined[["zone_id", "date"]].drop_duplicates()
    fire_events["fire"] = 1
    print(f"     Total pasangan (zona, tanggal) berstatus kebakaran: {len(fire_events):,}")

    # Buat daftar tanggal buffer (+/- 2 hari dari kejadian api) agar tidak dipakai sebagai sampel negatif
    buffer_frames = []
    for offset in [-2, -1, 0, 1, 2]:
        tmp = fire_events[["zone_id", "date"]].copy()
        tmp["date"] = tmp["date"] + pd.Timedelta(days=offset)
        buffer_frames.append(tmp)
    near_fire_dates = pd.concat(buffer_frames, ignore_index=True).drop_duplicates()
    near_fire_dates["near_fire"] = 1

    print("2/4. Menghitung fitur meteorologi & kekeringan seluruh zona (2013-2025)...")
    all_frames = []
    for zid in zones_df["zone_id"]:
        pfile = POWER_DIR / f"{zid}.parquet"
        if not pfile.exists():
            continue
        wdf = pd.read_parquet(pfile)
        wdf["date"] = pd.to_datetime(wdf["date"]).dt.normalize()
        wdf = engineer_weather_features(wdf)
        all_frames.append(wdf)

    full_df = pd.concat(all_frames, ignore_index=True)

    # Gabungkan metadata statis zona (untuk opsi Plan B ablation study)
    meta_cols = ["zone_id", "province_id", "area_km2", "hist_fire_density"]
    full_df = full_df.merge(zones_df[meta_cols], on="zone_id", how="left")

    # Gabungkan label kebakaran & penanda buffer api
    full_df = full_df.merge(fire_events, on=["zone_id", "date"], how="left")
    full_df["fire"] = full_df["fire"].fillna(0).astype(np.int8)

    full_df = full_df.merge(near_fire_dates, on=["zone_id", "date"], how="left")
    full_df["near_fire"] = full_df["near_fire"].fillna(0).astype(np.int8)

    feature_cols = [
        "zone_id", "province_id", "date", "year",
        "temp_max_c", "humidity_min_pct", "wind_speed_max_ms",
        "rain_mm", "vpd_kpa", "rain_7d_mm", "dry_streak_days",
        "month_sin", "month_cos", "area_km2", "hist_fire_density", "fire"
    ]

    print("3/4. Membagi dataset secara Time-Based Split (Train / Val / Test)...")
    # TRAIN SET (2013-2022): In-Zone Negative Sampling seimbang (1:2)
    train_raw = full_df[full_df["year"] <= 2022]
    train_pos = train_raw[train_raw["fire"] == 1]
    train_neg_pool = train_raw[(train_raw["fire"] == 0) & (train_raw["near_fire"] == 0)]

    n_neg_sample = min(len(train_neg_pool), len(train_pos) * NEG_POS_RATIO)
    train_neg = train_neg_pool.sample(n=n_neg_sample, random_state=RANDOM_SEED)
    train_df = pd.concat([train_pos, train_neg], ignore_index=True).sample(
        frac=1.0, random_state=RANDOM_SEED
    )[feature_cols]

    # VALIDATION SET (2023): Proporsi alami (imbalanced)
    val_df = full_df[full_df["year"] == 2023][feature_cols].reset_index(drop=True)

    # TEST SET (2024-2025): Proporsi alami (imbalanced)
    test_df = full_df[full_df["year"].between(2024, 2025)][feature_cols].reset_index(drop=True)

    print("4/4. Menyimpan file dataset bersih ke Parquet...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(OUT_DIR / "train_2013_2022.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val_2023.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test_2024_2025.parquet", index=False)

    print("\n=== SELESAI FASE 1 (DATASET FINAL SIAP LATIH) ===")
    for name, d in [("TRAIN (2013-2022)", train_df), ("VAL   (2023)     ", val_df), ("TEST  (2024-2025)", test_df)]:
        pos_cnt = int(d["fire"].sum())
        pos_pct = (pos_cnt / len(d)) * 100
        print(f"  {name} -> Total: {len(d):>8,} baris | Kebakaran (1): {pos_cnt:>6,} ({pos_pct:.2f}%)")


if __name__ == "__main__":
    main()