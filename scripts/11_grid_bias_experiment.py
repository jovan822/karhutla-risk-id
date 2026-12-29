"""
Fase 5 — Eksperimen Prototipe Perbandingan Target Poligon Kecamatan vs Grid Seragam 0.25° x 0.25°.

Mengukur secara empiris apakah penghapusan bias ukuran poligon administratif (`area_km2` bervariasi
~15 km² s.d. >10.000 km²) dengan kotak grid seragam 0.25° (~770 km²) di pusat tiap zona memperbaiki
PR-AUC, Brier Score, dan menghilangkan korelasi artifisial Spearman(area_km2, prob_prediksi).

Skrip eksperimen terisolasi — TIDAK menyentuh model produksi maupun Supabase.
Hasil disimpan ke `models/v3_audit/grid_bias_comparison.md` dan `.json`.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v3_features import PLAN_B_V3_PERSISTENCE, build_fire_persistence_features

DATA_DIR = REPO_ROOT / "data" / "processed" / "dataset"
ZONES_CSV = REPO_ROOT / "data" / "processed" / "monitoring_zones.csv"
FIRMS_PARQUET = REPO_ROOT / "data" / "processed" / "firms_clean_2013_2025.parquet"
OUT_DIR = REPO_ROOT / "models" / "v3_audit"
HALF_CELL_DEG = 0.125  # 0.25° x 0.25° (~27.8 km x 27.8 km ≈ 770 km² seragam di ekuator)


def build_uniform_grid_targets(zones_df: pd.DataFrame, firms_df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung kejadian api harian di dalam kotak grid seragam 0.25° berpusat di tiap zona."""
    f_lat = firms_df["latitude"].to_numpy(dtype=np.float64)
    f_lon = firms_df["longitude"].to_numpy(dtype=np.float64)
    f_dates = pd.to_datetime(firms_df["acq_date"]).dt.normalize().to_numpy()

    records = []
    for _, z in zones_df.iterrows():
        lat0, lon0 = float(z["lat"]), float(z["lon"])
        mask = (
            (f_lat >= lat0 - HALF_CELL_DEG)
            & (f_lat <= lat0 + HALF_CELL_DEG)
            & (f_lon >= lon0 - HALF_CELL_DEG)
            & (f_lon <= lon0 + HALF_CELL_DEG)
        )
        if not np.any(mask):
            continue
        sub_dates, counts = np.unique(f_dates[mask], return_counts=True)
        zid = z["zone_id"]
        for d, c in zip(sub_dates, counts):
            records.append({"zone_id": zid, "date": pd.Timestamp(d), "grid_hotspot_count": int(c)})

    if not records:
        return pd.DataFrame(columns=["zone_id", "date", "grid_hotspot_count", "grid_fire"])
    gdf = pd.DataFrame(records)
    gdf["grid_fire"] = np.int8(1)
    return gdf


def run_benchmark(label: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], train_mod):
    clf = lgb.LGBMClassifier(
        n_estimators=450,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=8,
        min_child_samples=70,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(train_df[features], train_df["fire"].values)

    raw_val = clf.predict_proba(val_df[features])[:, 1]
    calibrator, cal_name, _ = train_mod.fit_best_calibrator(raw_val, val_df["fire"].values)
    thresh = train_mod.find_best_threshold(val_df["fire"].values, calibrator.transform(raw_val))

    cal_test = calibrator.transform(clf.predict_proba(test_df[features])[:, 1])
    m = train_mod.compute_classification_metrics(test_df["fire"].values, cal_test, thresh)

    # Ukur korelasi bias ukuran poligon administratif (area_km2) terhadap probabilitas prediksi
    rho_area = float(spearmanr(test_df["area_km2"].to_numpy(dtype=float), cal_test).statistic)
    rho_actual = float(spearmanr(test_df["area_km2"].to_numpy(dtype=float), test_df["fire"].to_numpy(dtype=float)).statistic)

    return {
        "target_geometry": label,
        "test_pos_rate_pct": round(float(test_df["fire"].mean() * 100.0), 2),
        "calibration": cal_name,
        "threshold": thresh,
        "test_pr_auc": m["pr_auc"],
        "test_roc_auc": m["roc_auc"],
        "test_f1_5": m["f1_5_score"],
        "test_fpr": m["false_positive_rate"],
        "test_brier": m["brier_score"],
        "spearman_area_vs_pred": round(rho_area, 4),
        "spearman_area_vs_actual": round(rho_actual, 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_mod = importlib.import_module("05_train_and_evaluate")

    print("1/3. Memuat dataset cuaca & arsip FIRMS bersih (2013-2025)...")
    train_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "train_2013_2022.parquet"))
    val_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "val_2023.parquet"))
    test_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "test_2024_2025.parquet"))
    zones_df = pd.read_csv(ZONES_CSV)
    firms_df = pd.read_parquet(FIRMS_PARQUET, columns=["latitude", "longitude", "acq_date"])

    train_raw["__split__"] = "train"
    val_raw["__split__"] = "val"
    test_raw["__split__"] = "test"
    full_poly = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)
    full_poly["date"] = pd.to_datetime(full_poly["date"]).dt.normalize()
    full_poly = build_fire_persistence_features(full_poly, zones_df, neighbor_radius_km=75.0)

    print("2/3. Membangun target grid seragam 0.25° x 0.25° (~770 km²) di pusat 148 zona...")
    grid_events = build_uniform_grid_targets(zones_df, firms_df)
    full_grid = full_poly.drop(columns=PLAN_B_V3_PERSISTENCE + ["fire_count_3d_lag"], errors="ignore").merge(
        grid_events, on=["zone_id", "date"], how="left"
    )
    full_grid["fire"] = full_grid["grid_fire"].fillna(0).astype(np.int8)
    full_grid["daily_hotspot_count"] = full_grid["grid_hotspot_count"].fillna(0).astype(np.int32)
    full_grid = build_fire_persistence_features(full_grid, zones_df, neighbor_radius_km=75.0)

    # Pakai fitur dinamis cuaca + persistensi kausal (tanpa log_area_km2 agar perbandingan adil)
    eval_features = [c for c in train_mod.PLAN_A_V2_CANDIDATES if c in full_poly.columns] + PLAN_B_V3_PERSISTENCE

    print(f"3/3. Membandingkan Poligon Kecamatan vs Grid Seragam 0.25° ({len(eval_features)} fitur dinamis)...")
    res_poly = run_benchmark(
        "Poligon Kecamatan (area_km2 bervariasi)",
        full_poly[full_poly["__split__"] == "train"],
        full_poly[full_poly["__split__"] == "val"],
        full_poly[full_poly["__split__"] == "test"],
        eval_features,
        train_mod,
    )
    res_grid = run_benchmark(
        "Grid Seragam 0.25° x 0.25° (~770 km²)",
        full_grid[full_grid["__split__"] == "train"],
        full_grid[full_grid["__split__"] == "val"],
        full_grid[full_grid["__split__"] == "test"],
        eval_features,
        train_mod,
    )

    rows = [res_poly, res_grid]
    (OUT_DIR / "grid_bias_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = [
        "# Eksperimen Bias Ukuran Wilayah: Poligon Kecamatan vs Grid Seragam 0.25°",
        "",
        "| Geometri Target | Pos Rate Test | Test PR-AUC | Test ROC-AUC | Test F1.5 | Brier | ρ(area, pred) | ρ(area, actual) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['target_geometry']} | {r['test_pos_rate_pct']:.2f}% | "
            f"**{r['test_pr_auc']:.4f}** | {r['test_roc_auc']:.4f} | {r['test_f1_5']:.4f} | "
            f"{r['test_brier']:.4f} | `{r['spearman_area_vs_pred']:+.4f}` | `{r['spearman_area_vs_actual']:+.4f}` |"
        )
    out_md = OUT_DIR / "grid_bias_comparison.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n=== EKSPERIMEN GRID SELESAI! Ringkasan tersimpan di: {out_md} ===")


if __name__ == "__main__":
    main()
