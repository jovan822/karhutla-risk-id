import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import numpy as np
import pandas as pd

from ml_utils import (
    compute_api_30d_series,
    normalize_fire_rate_to_ref_area,
)

ZONES_CSV = REPO_ROOT / "data" / "processed" / "monitoring_zones.csv"
ZONES_GEOJSON = REPO_ROOT / "data" / "processed" / "monitoring_zones.geojson"
PROFILES_JSON = REPO_ROOT / "data" / "processed" / "zone_spatial_profiles.json"
FIRMS_PARQUET = REPO_ROOT / "data" / "processed" / "firms_clean_2013_2025.parquet"
POWER_DIR = REPO_ROOT / "data" / "raw" / "nasa_power"

OUT_DIR = REPO_ROOT / "data" / "processed" / "dataset"
BUFFER_METERS = 5000
TRAIN_START_YEAR = 2013
TRAIN_END_YEAR = 2022
TRAIN_SPAN_YEARS = float(TRAIN_END_YEAR - TRAIN_START_YEAR + 1)
RANDOM_SEED = 42


def compute_dry_streak(rain_series: pd.Series, threshold: float = 1.0) -> np.ndarray:
    is_dry = rain_series.values < threshold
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

    es_tmax = 0.6108 * np.exp((17.27 * df["temp_max_c"]) / (df["temp_max_c"] + 237.3))
    ea_tdew = 0.6108 * np.exp((17.27 * df["T2MDEW"]) / (df["T2MDEW"] + 237.3))
    df["humidity_min_pct"] = np.clip(100.0 * (ea_tdew / es_tmax), 5.0, 100.0).astype(np.float32)

    df["wind_speed_max_ms"] = df["WS2M_MAX"].clip(lower=0.0).astype(np.float32)
    df["rain_mm"] = df["PRECTOTCORR"].clip(lower=0.0).astype(np.float32)

    df["vpd_kpa"] = (es_tmax * (1.0 - (df["humidity_min_pct"] / 100.0))).clip(lower=0.0).astype(np.float32)

    df["rain_7d_mm"] = df["rain_mm"].rolling(window=7, min_periods=1).sum().astype(np.float32)
    df["rain_14d_mm"] = df["rain_mm"].rolling(window=14, min_periods=1).sum().astype(np.float32)
    df["rain_30d_mm"] = df["rain_mm"].rolling(window=30, min_periods=1).sum().astype(np.float32)
    df["api_30d_mm"] = compute_api_30d_series(df["rain_mm"].to_numpy(), window=30)

    df["vpd_7d_mean"] = df["vpd_kpa"].rolling(window=7, min_periods=1).mean().astype(np.float32)
    df["temp_7d_mean"] = df["temp_max_c"].rolling(window=7, min_periods=1).mean().astype(np.float32)

    # Fitur anomali akut (menghilangkan kolinearitas r=0.93 antara temp_max_c dan temp_7d_mean
    # yang sebelumnya membuat arah SHAP temp_7d_mean terbalik)
    df["temp_anomaly_7d"] = (df["temp_max_c"] - df["temp_7d_mean"]).astype(np.float32)
    df["vpd_anomaly_7d"] = (df["vpd_kpa"] - df["vpd_7d_mean"]).astype(np.float32)

    df["dry_streak_days"] = compute_dry_streak(df["rain_mm"], threshold=1.0)

    month = df["date"].dt.month
    df["month"] = month.astype(np.int8)
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)

    df["year"] = df["date"].dt.year.astype(np.int16)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Membangun dataset ML Karhutla v2 (area-normalized spatial prior & distribusi alami hard-negatives)."
    )
    parser.add_argument(
        "--undersample-ratio",
        type=int,
        default=0,
        help="Rasio Neg:Pos pada Train Set (default 0 = distribusi alami tanpa membuang hard negatives near_fire).",
    )
    args = parser.parse_args()

    print("1/5. Memuat poligon zona pantauan & data hotspot FIRMS bersih...")
    zones_df = pd.read_csv(ZONES_CSV)
    zones_full_gdf = gpd.read_file(ZONES_GEOJSON)
    zones_gdf = zones_full_gdf[["zone_id", "geometry"]].copy()

    zones_buf = zones_gdf.to_crs("+proj=cea")
    zones_buf["geometry"] = zones_buf["geometry"].buffer(BUFFER_METERS)
    zones_buf = zones_buf.to_crs("EPSG:4326")

    firms = pd.read_parquet(FIRMS_PARQUET, columns=["latitude", "longitude", "acq_date"])
    firms_gdf = gpd.GeoDataFrame(
        {"date": pd.to_datetime(firms["acq_date"]).dt.normalize()},
        geometry=gpd.points_from_xy(firms["longitude"], firms["latitude"]),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(firms_gdf, zones_buf, how="inner", predicate="within")
    fire_events = (
        joined.groupby(["zone_id", "date"], as_index=False)
        .size()
        .rename(columns={"size": "daily_hotspot_count"})
    )
    fire_events["daily_hotspot_count"] = fire_events["daily_hotspot_count"].astype(np.int32)
    fire_events["fire"] = np.int8(1)
    print(
        f"     Total kejadian (zona, tanggal) berstatus kebakaran: {len(fire_events):,} hari "
        f"({int(fire_events['daily_hotspot_count'].sum()):,} titik hotspot)"
    )

    print("2/5. Menghitung profil spasial & musiman terstandar luas (2013-2022) bebas data leakage...")
    train_fire = fire_events[
        fire_events["date"].dt.year.between(TRAIN_START_YEAR, TRAIN_END_YEAR)
    ].copy()
    train_fire["month"] = train_fire["date"].dt.month

    hotspots_per_zone = train_fire.groupby("zone_id")["daily_hotspot_count"].sum().to_dict()
    firedays_per_zone = train_fire.groupby("zone_id").size().to_dict()

    area_safe = zones_df["area_km2"].clip(lower=1.0)
    zones_df["fire_count_13_22"] = zones_df["zone_id"].map(hotspots_per_zone).fillna(0).astype(int)
    fire_days_13_22 = zones_df["zone_id"].map(firedays_per_zone).fillna(0).astype(int)

    zones_df["hist_fire_density"] = (
        zones_df["fire_count_13_22"] / TRAIN_SPAN_YEARS / area_safe
    ).round(6)
    hist_fire_day_rate_series = (fire_days_13_22 / TRAIN_SPAN_YEARS / area_safe).round(6)

    supabase_cols = [
        "zone_id", "province_id", "province_name", "kabupaten_name", "kecamatan_name",
        "adm3_code", "adm4_code", "lat", "lon", "area_km2", "fire_count_13_22", "hist_fire_density"
    ]
    zones_df[supabase_cols].to_csv(ZONES_CSV, index=False, encoding="utf-8")

    zones_full_gdf["fire_count_13_22"] = zones_full_gdf["zone_id"].map(
        dict(zip(zones_df["zone_id"], zones_df["fire_count_13_22"]))
    )
    zones_full_gdf["hist_fire_density"] = zones_full_gdf["zone_id"].map(
        dict(zip(zones_df["zone_id"], zones_df["hist_fire_density"]))
    )
    zones_full_gdf.to_file(ZONES_GEOJSON, driver="GeoJSON")

    zones_df["hist_fire_day_rate"] = hist_fire_day_rate_series

    days_per_month_10yr = 30.4375 * TRAIN_SPAN_YEARS
    global_prior = float(len(train_fire)) / max(len(zones_df) * 3652.5, 1.0)
    smooth_weight = 10.0

    zm_counts = train_fire.groupby(["zone_id", "month"]).size().to_dict()
    zm_records = []
    spatial_profiles = {}

    for _, zrow in zones_df.iterrows():
        zid = zrow["zone_id"]
        z_area = float(zrow["area_km2"])
        month_map = {}
        month_norm_map = {}
        for m in range(1, 13):
            c = float(zm_counts.get((zid, m), 0))
            rate = (c + smooth_weight * global_prior) / (days_per_month_10yr + smooth_weight)
            rate_rounded = round(rate, 6)
            rate_norm = round(normalize_fire_rate_to_ref_area(rate, z_area), 6)
            month_map[str(m)] = rate_rounded
            month_norm_map[str(m)] = rate_norm
            zm_records.append({
                "zone_id": zid,
                "month": m,
                "zone_month_fire_rate": rate_rounded,
                "zone_month_fire_rate_norm": rate_norm,
            })

        spatial_profiles[zid] = {
            "hist_fire_density": float(zrow["hist_fire_density"]),
            "hist_fire_day_rate": float(zrow["hist_fire_day_rate"]),
            "month_fire_rate": month_map,
            "month_fire_rate_norm": month_norm_map,
        }

    PROFILES_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROFILES_JSON.write_text(json.dumps(spatial_profiles, indent=2), encoding="utf-8")
    zm_df = pd.DataFrame(zm_records)
    print(f"     Profil spasial & musiman terstandar disimpan ke: {PROFILES_JSON}")

    print("3/5. Menghitung fitur meteorologi, anomali panas & memori kekeringan gambut (2013-2025)...")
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

    meta_cols = ["zone_id", "province_id", "area_km2", "hist_fire_density", "hist_fire_day_rate"]
    full_df = full_df.merge(zones_df[meta_cols], on="zone_id", how="left")
    full_df = full_df.merge(zm_df, on=["zone_id", "month"], how="left")

    full_df["log_area_km2"] = np.log1p(full_df["area_km2"].clip(lower=1.0)).astype(np.float32)
    full_df["drought_exposure"] = (
        full_df["vpd_7d_mean"] * full_df["hist_fire_density"]
    ).astype(np.float32)
    full_df["drought_exposure_norm"] = (
        full_df["vpd_7d_mean"] * full_df["zone_month_fire_rate_norm"]
    ).astype(np.float32)

    full_df = full_df.merge(
        fire_events[["zone_id", "date", "fire", "daily_hotspot_count"]],
        on=["zone_id", "date"],
        how="left",
    )
    full_df["fire"] = full_df["fire"].fillna(0).astype(np.int8)
    full_df["daily_hotspot_count"] = full_df["daily_hotspot_count"].fillna(0).astype(np.int32)

    # Fitur persistensi api kausal (<= t-1 hari) hasil audit 6-gerbang v3 (0% kebocoran hari berjalan)
    from v3_features import PLAN_B_V3_PERSISTENCE, build_fire_persistence_features

    full_df = build_fire_persistence_features(full_df, zones_df, neighbor_radius_km=75.0)

    dataset_cols = [
        "zone_id", "province_id", "date", "year", "month",
        "temp_max_c", "humidity_min_pct", "wind_speed_max_ms",
        "rain_mm", "vpd_kpa",
        "rain_7d_mm", "rain_14d_mm", "rain_30d_mm", "api_30d_mm",
        "vpd_7d_mean", "temp_7d_mean", "temp_anomaly_7d", "vpd_anomaly_7d",
        "dry_streak_days", "month_sin", "month_cos",
        "area_km2", "log_area_km2",
        "hist_fire_density", "hist_fire_day_rate",
        "zone_month_fire_rate", "zone_month_fire_rate_norm",
        "drought_exposure", "drought_exposure_norm",
        *PLAN_B_V3_PERSISTENCE,
        "daily_hotspot_count", "fire",
    ]

    train_raw = full_df[full_df["year"] <= TRAIN_END_YEAR]
    if args.undersample_ratio and args.undersample_ratio > 0:
        print(f"4/5. Membagi dataset Time-Based Split (Opsional Undersampling Neg:Pos = {args.undersample_ratio}:1)...")
        train_pos = train_raw[train_raw["fire"] == 1]
        train_neg_pool = train_raw[train_raw["fire"] == 0]
        n_neg_sample = min(len(train_neg_pool), len(train_pos) * int(args.undersample_ratio))
        train_neg = train_neg_pool.sample(n=n_neg_sample, random_state=RANDOM_SEED)
        train_df = (
            pd.concat([train_pos, train_neg], ignore_index=True)
            .sort_values(["date", "zone_id"])
            .reset_index(drop=True)[dataset_cols]
        )
    else:
        print("4/5. Membagi dataset Time-Based Split (Distribusi Alami — mempertahankan hard negatives musim kemarau)...")
        train_df = train_raw.sort_values(["date", "zone_id"]).reset_index(drop=True)[dataset_cols]

    val_df = full_df[full_df["year"] == 2023].sort_values(["date", "zone_id"]).reset_index(drop=True)[dataset_cols]
    test_df = full_df[full_df["year"].between(2024, 2025)].sort_values(["date", "zone_id"]).reset_index(drop=True)[dataset_cols]

    print("5/5. Menyimpan file dataset bersih ke Parquet...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(OUT_DIR / "train_2013_2022.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val_2023.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test_2024_2025.parquet", index=False)

    print("\n=== SELESAI PEMBUATAN DATASET ML V2 ===")
    for name, d in [("TRAIN (2013-2022)", train_df), ("VAL   (2023)     ", val_df), ("TEST  (2024-2025)", test_df)]:
        pos_cnt = int(d["fire"].sum())
        hs_cnt = int(d["daily_hotspot_count"].sum())
        pos_pct = (pos_cnt / len(d)) * 100
        print(
            f"  {name} -> Total: {len(d):>8,} baris | Hari Api: {pos_cnt:>6,} ({pos_pct:.2f}%) | "
            f"Total Hotspot: {hs_cnt:>7,}"
        )


if __name__ == "__main__":
    main()