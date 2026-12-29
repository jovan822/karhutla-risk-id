from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Path & kolom sesuai 04_build_ml_dataset.py (pakai Train Set saja untuk EDA)
DATA_DIR = Path("data/processed/dataset")
OUT_DIR = Path("models/eval_plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_DIR / "train_2013_2022.parquet")
TARGET = "fire"

FEATURES_18 = [
    # Plan A (13 fitur cuaca, kekeringan & siklus musiman)
    "temp_max_c", "humidity_min_pct", "wind_speed_max_ms",
    "rain_mm", "vpd_kpa",
    "rain_7d_mm", "rain_14d_mm", "rain_30d_mm",
    "vpd_7d_mean", "temp_7d_mean", "dry_streak_days",
    "month_sin", "month_cos",
    # Plan B (+5 fitur spasial & musiman lokal)
    "area_km2", "hist_fire_density", "hist_fire_day_rate",
    "zone_month_fire_rate", "drought_exposure",
]

# --- A. UNIVARIAT (Proporsi target & statistik deskriptif 18 fitur) ---
print("=== 1. PROPORSI TARGET TRAIN SET (UNIVARIAT) ===")
print(df[TARGET].value_counts().rename({0: "Aman (0)", 1: "Api (1)"}))
print(df[TARGET].value_counts(normalize=True).mul(100).round(2).rename({0: "Aman (%)", 1: "Api (%)"}))

print("\n=== 2. STATISTIK DESKRIPTIF 18 FITUR (UNIVARIAT) ===")
print(df[FEATURES_18].describe().T[["mean", "std", "min", "50%", "max"]].round(4))

# --- B. BIVARIAT (Perbandingan median fitur saat Aman vs Api) ---
print("\n=== 3. MEDIAN FITUR: AMAN (0) VS API (1) (BIVARIAT) ===")
biv = df.groupby(TARGET)[FEATURES_18].median().T
biv.columns = ["Median_Aman_0", "Median_Api_1"]
print(biv.round(4))

# --- C. MULTIVARIAT (Correlation Heatmap 18 Fitur + Target) ---
plt.figure(figsize=(13, 10))
corr = df[FEATURES_18 + [TARGET]].corr(method="spearman")
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Multivariate Correlation Heatmap — Train Set 2013–2022 (Spearman)")
plt.tight_layout()
out_path = OUT_DIR / "0_eda_correlation_heatmap.png"
plt.savefig(out_path, dpi=200)
plt.close()
print(f"\nHeatmap tersimpan di: {out_path}")

# --- D. RINGKASAN SPLIT (Hanya volume & rasio target, tanpa mengintip fitur Val/Test) ---
print("\n=== 4. RINGKASAN DISTRIBUSI TARGET PER SPLIT ===")
for name, fname in [
    ("Train (2013-2022)", "train_2013_2022.parquet"),
    ("Val   (2023)", "val_2023.parquet"),
    ("Test  (2024-2025)", "test_2024_2025.parquet"),
]:
    tmp = pd.read_parquet(DATA_DIR / fname, columns=[TARGET])
    fire_rate = tmp[TARGET].mean() * 100
    print(f"{name:18s} | Total: {len(tmp):7,d} | Api: {int(tmp[TARGET].sum()):6,d} ({fire_rate:.2f}%)")