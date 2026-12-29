"""
Fase 4 — Audit Fitur Berbasis Bukti Menuju Model v3 (6 Gerbang Validasi).

Skrip eksperimen terisolasi: TIDAK menyentuh `models/winner_model.joblib` maupun
`models/model_metrics.json` produksi v2. Seluruh hasil disimpan di `models/v3_audit/`.

6 Gerbang Wajib:
  1. EDA & Pergeseran Distribusi (`0_eda_v3_distributions.png`, `eda_summary.csv`)
  2. Correlation Heatmap Pearson + Spearman (`1_correlation_v3_heatmap.png`, `collinearity_pairs.csv`)
  3. Ablation Study Inkremental (`ablation_comparison.csv`) dengan 5-Fold Unique-Date CV +
     Leak-Free FoldSpatialFeaturesTransformer + Kalibrasi Multi-Rezim + Blind Test 2024-2025
  4. Permutation Importance PR-AUC (`2_permutation_importance_v3.png`, `permutation_importance_v3.csv`)
  5. TreeSHAP Beeswarm & Audit Arah Fisika (`3_shap_v3_beeswarm.png`, `shap_v3_summary.csv`)
  6. Keputusan Otomatis Keep / Drop (`v3_ablation_report.json`, `v3_ablation_report.md`)

Cara menjalankan di lokal (menggunakan .venv):
    python scripts/10_ablation_feature_audit.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from v3_features import (
    GROUP1_PERSISTENCE_FEATURES,
    GROUP2_CLIMATE_FEATURES,
    GROUP3_BIOPHYSICAL_FEATURES,
    attach_lagged_climate_indices,
    build_fire_persistence_features,
    evaluate_feature_gates,
    fetch_noaa_climate_indices,
)

DATA_DIR = REPO_ROOT / "data" / "processed" / "dataset"
ZONES_CSV = REPO_ROOT / "data" / "processed" / "monitoring_zones.csv"
CLIMATE_CACHE_CSV = REPO_ROOT / "data" / "raw" / "climate_indices_noaa.csv"
BIOPHYSICAL_CSV = REPO_ROOT / "data" / "processed" / "zone_biophysical.csv"
WINNER_MODEL_PATH = REPO_ROOT / "models" / "winner_model.joblib"
OUT_DIR = REPO_ROOT / "models" / "v3_audit"


def _load_training_helpers():
    return importlib.import_module("05_train_and_evaluate")


def _extract_lgbm_baseline_params() -> dict:
    """Mengambil hyperparameter pemenang v2 sebagai basis terkontrol untuk studi ablasi."""
    fallback = {
        "n_estimators": 450,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 8,
        "min_child_samples": 70,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5,
        "subsample_for_bin": 80000,
        "importance_type": "gain",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if not WINNER_MODEL_PATH.exists():
        return fallback
    art = joblib.load(WINNER_MODEL_PATH)
    base_model = art.get("base_model")
    if isinstance(base_model, lgb.LGBMClassifier):
        params = base_model.get_params()
        params["n_jobs"] = -1
        params["verbose"] = -1
        if params.get("random_state") is None:
            params["random_state"] = 42
        return params
    return fallback


def run_gate1_eda(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    candidate_features: list[str],
    out_dir: Path,
) -> pd.DataFrame:
    """Gerbang 1: Ringkasan statistik EDA, missing, kelas fire=0/1, dan shift Train/Val/Test."""
    rows = []
    for col in candidate_features:
        tr = pd.to_numeric(train_df[col], errors="coerce")
        va = pd.to_numeric(val_df[col], errors="coerce")
        te = pd.to_numeric(test_df[col], errors="coerce")
        pos = tr[train_df["fire"] == 1]
        neg = tr[train_df["fire"] == 0]
        tr_std = float(tr.std()) if float(tr.std()) > 1e-9 else 1.0
        rows.append({
            "feature": col,
            "missing_pct_all": round(float(pd.concat([tr, va, te]).isna().mean() * 100.0), 4),
            "train_mean_neg": round(float(neg.mean()), 4),
            "train_mean_pos": round(float(pos.mean()), 4),
            "train_median_neg": round(float(neg.median()), 4),
            "train_median_pos": round(float(pos.median()), 4),
            "train_skew": round(float(tr.skew()), 3),
            "val_shift_z": round(float((va.mean() - tr.mean()) / tr_std), 3),
            "test_shift_z": round(float((te.mean() - tr.mean()) / tr_std), 3),
        })

    eda_df = pd.DataFrame(rows)
    eda_df.to_csv(out_dir / "eda_summary.csv", index=False)

    n = len(candidate_features)
    ncols = min(3, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    plot_sample = train_df.sample(n=min(50000, len(train_df)), random_state=42)
    for idx, col in enumerate(candidate_features):
        ax = axes_flat[idx]
        s0 = plot_sample.loc[plot_sample["fire"] == 0, col].dropna()
        s1 = plot_sample.loc[plot_sample["fire"] == 1, col].dropna()
        # Pangkas persentil 99.5% hanya untuk visualisasi agar ekor ekstrem tidak memipihkan box
        hi = float(np.nanpercentile(plot_sample[col].dropna(), 99.5)) if len(s0) > 0 else 1.0
        lo = float(np.nanpercentile(plot_sample[col].dropna(), 0.5)) if len(s0) > 0 else 0.0
        bins = np.linspace(lo, max(hi, lo + 1e-3), 25)
        ax.hist(np.clip(s0, lo, hi), bins=bins, density=True, alpha=0.55, color="#3b82f6", label="Aman (0)")
        ax.hist(np.clip(s1, lo, hi), bins=bins, density=True, alpha=0.55, color="#ef4444", label="Api (1)")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.grid(linestyle=":", alpha=0.4)
        if idx == 0:
            ax.legend(fontsize=8)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Gerbang 1 — EDA Distribusi Fitur Kandidat v3 (Train 2013–2022: Aman vs Api)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_dir / "0_eda_v3_distributions.png", dpi=250)
    plt.close()
    print(f"  [OK] Gerbang 1 (EDA) tersimpan di: {out_dir / '0_eda_v3_distributions.png'}")
    return eda_df


def run_gate2_correlation(
    train_df: pd.DataFrame, all_features: list[str], out_dir: Path, cutoff: float = 0.85
) -> list[dict]:
    """Gerbang 2: Correlation Heatmap (Pearson + Spearman) & daftar pasangan kolinear |r| > cutoff."""
    cols = all_features + ["fire"]
    pearson = train_df[cols].corr(method="pearson")
    spearman = train_df[cols].corr(method="spearman")

    collinear = []
    for i in range(len(all_features)):
        for j in range(i + 1, len(all_features)):
            f1, f2 = all_features[i], all_features[j]
            rp = float(pearson.loc[f1, f2])
            rs = float(spearman.loc[f1, f2])
            if max(abs(rp), abs(rs)) > cutoff:
                collinear.append({
                    "feature_a": f1,
                    "feature_b": f2,
                    "pearson": round(rp, 4),
                    "spearman": round(rs, 4),
                })

    pd.DataFrame(collinear).to_csv(out_dir / "collinearity_pairs.csv", index=False)

    fig_dim = max(11, int(len(cols) * 0.52))
    fig, axes = plt.subplots(1, 2, figsize=(fig_dim * 1.9, fig_dim * 0.9))
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)

    for ax, mat, title in [
        (axes[0], pearson, "Pearson Correlation (Linear)"),
        (axes[1], spearman, "Spearman Correlation (Monotonik)"),
    ]:
        sns.heatmap(
            mat,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            cbar=False,
            annot_kws={"size": 6.5},
            linewidths=0.3,
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", labelrotation=45, labelsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)

    fig.suptitle(
        f"Gerbang 2 — Correlation Heatmap v3 ({len(all_features)} Fitur + Target, {len(collinear)} pasang |r|>{cutoff})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_dir / "1_correlation_v3_heatmap.png", dpi=250)
    plt.close()
    print(
        f"  [OK] Gerbang 2 (Correlation Heatmap) tersimpan; ditemukan {len(collinear)} pasang |r| > {cutoff}."
    )
    return collinear


def evaluate_feature_subset(
    label: str,
    features: list[str],
    train_sorted: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    zone_col: str,
    cv_splits: list,
    lgbm_params: dict,
    train_mod,
) -> tuple[dict, object]:
    """Gerbang 3: Evaluasi 1 skenario ablasi dengan 5-Fold Leak-Free CV, Multi-Regime Calibration & Blind Test."""
    uses_spatial = bool(train_mod.SPATIAL_HISTORY_COLS.intersection(features))
    X_train_prod = train_sorted[features].copy()
    y_train = train_sorted["fire"].values

    if uses_spatial:
        X_train_cv = X_train_prod.copy()
        X_train_cv["__zone_key__"] = train_sorted[zone_col].values
        X_train_cv["__date_key__"] = train_sorted["__norm_date__"].values
        X_train_cv["__area_km2__"] = train_sorted["area_km2"].values
        X_train_cv["__hotspot_count__"] = (
            train_sorted["daily_hotspot_count"].values
            if "daily_hotspot_count" in train_sorted.columns
            else y_train
        )
        cv_template = Pipeline([
            (
                "spatial",
                train_mod.FoldSpatialFeaturesTransformer(
                    feature_cols=features,
                    zone_col="__zone_key__",
                    date_col="__date_key__",
                    hotspot_col="__hotspot_count__",
                    area_col="__area_km2__",
                ),
            ),
            ("model", lgb.LGBMClassifier(**lgbm_params)),
        ])
    else:
        X_train_cv = X_train_prod
        cv_template = lgb.LGBMClassifier(**lgbm_params)

    # 5-Fold Unique-Date TimeSeriesSplit CV PR-AUC
    fold_pr_aucs = []
    for tr_idx, va_idx in cv_splits:
        est = clone(cv_template)
        est.fit(X_train_cv.iloc[tr_idx], y_train[tr_idx])
        p_va = est.predict_proba(X_train_cv.iloc[va_idx])[:, 1]
        fold_pr_aucs.append(float(average_precision_score(y_train[va_idx], p_va)))

    final_model = lgb.LGBMClassifier(**lgbm_params)
    final_model.fit(X_train_prod, y_train)

    X_val = val_df[features]
    y_val = val_df["fire"].values
    raw_val_prob = final_model.predict_proba(X_val)[:, 1]

    cal_probs_pool, cal_y_pool = train_mod.collect_multi_regime_calibration_pool(
        cv_template,
        X_train_cv,
        y_train,
        cv_splits,
        raw_val_prob,
        y_val,
        recent_folds=3,
    )
    calibrator, cal_name, _ = train_mod.fit_best_calibrator(cal_probs_pool, cal_y_pool)
    best_thresh = train_mod.find_best_threshold(cal_y_pool, calibrator.transform(cal_probs_pool))

    val_m = train_mod.compute_classification_metrics(y_val, calibrator.transform(raw_val_prob), best_thresh)

    X_test = test_df[features]
    y_test = test_df["fire"].values
    cal_test_prob = calibrator.transform(final_model.predict_proba(X_test)[:, 1])
    test_m = train_mod.compute_classification_metrics(y_test, cal_test_prob, best_thresh)

    summary = {
        "experiment": label,
        "n_features": len(features),
        "calibration": cal_name,
        "threshold": best_thresh,
        "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 4),
        "cv_pr_auc_std": round(float(np.std(fold_pr_aucs)), 4),
        "val_pr_auc": val_m["pr_auc"],
        "val_f1_5": val_m["f1_5_score"],
        "test_pr_auc": test_m["pr_auc"],
        "test_roc_auc": test_m["roc_auc"],
        "test_f1": test_m["f1_score"],
        "test_f1_5": test_m["f1_5_score"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_fpr": test_m["false_positive_rate"],
        "test_brier": test_m["brier_score"],
    }
    print(
        f"  [ABLATION] {label:<34} | CV PR-AUC={summary['cv_pr_auc_mean']:.4f}±{summary['cv_pr_auc_std']:.4f} "
        f"| Val PR-AUC={summary['val_pr_auc']:.4f} | Test PR-AUC={summary['test_pr_auc']:.4f} "
        f"| F1.5={summary['test_f1_5']:.4f} | Brier={summary['test_brier']:.4f}"
    )
    return summary, final_model


def run_gate4_permutation(
    model,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    out_dir: Path,
    n_repeats: int = 5,
) -> dict[str, dict]:
    """Gerbang 4: Permutation Importance PR-AUC pada Val 2023 (seleksi) & Test 2024-2025 (audit)."""
    res_val = permutation_importance(
        model,
        val_df[features],
        val_df["fire"].values,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )
    res_test = permutation_importance(
        model,
        test_df[features],
        test_df["fire"].values,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )

    rows = []
    perm_map = {}
    for idx, feat in enumerate(features):
        rec = {
            "feature": feat,
            "val_drop_pr_auc": float(res_val.importances_mean[idx]),
            "val_drop_std": float(res_val.importances_std[idx]),
            "test_drop_pr_auc": float(res_test.importances_mean[idx]),
            "test_drop_std": float(res_test.importances_std[idx]),
        }
        rows.append(rec)
        perm_map[feat] = rec

    imp_df = pd.DataFrame(rows).sort_values("val_drop_pr_auc", ascending=True).reset_index(drop=True)
    imp_df.sort_values("val_drop_pr_auc", ascending=False).to_csv(
        out_dir / "permutation_importance_v3.csv", float_format="%.6f", index=False
    )

    plt.figure(figsize=(10.5, max(6.5, len(features) * 0.34)))
    colors = ["#dc2626" if v > s and v > 0 else "#64748b" for v, s in zip(imp_df["val_drop_pr_auc"], imp_df["val_drop_std"])]
    plt.barh(imp_df["feature"], imp_df["val_drop_pr_auc"], xerr=imp_df["val_drop_std"], color=colors, alpha=0.88, capsize=3)
    plt.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    plt.title(
        f"Gerbang 4 — Permutation Importance PR-AUC v3 (Val 2023, {n_repeats} repeats)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.xlabel("Penurunan PR-AUC saat Fitur Diacak (Merah = Lolos > Std)")
    plt.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "2_permutation_importance_v3.png", dpi=250)
    plt.close()
    print(f"  [OK] Gerbang 4 (Permutation Importance) tersimpan di: {out_dir / '2_permutation_importance_v3.png'}")
    return perm_map


def run_gate5_shap(
    model, val_df: pd.DataFrame, features: list[str], out_dir: Path, max_samples: int = 5000
) -> dict[str, float]:
    """Gerbang 5: TreeSHAP Beeswarm + korelasi Spearman(nilai_fitur, nilai_SHAP) untuk audit fisika."""
    try:
        import shap
    except ImportError:
        print("  [SKIP Gerbang 5] Paket 'shap' belum terpasang (`pip install shap`).")
        return {}

    if len(val_df) > max_samples:
        sample_df, _ = train_test_split(val_df, train_size=max_samples, stratify=val_df["fire"], random_state=42)
    else:
        sample_df = val_df
    X_sample = sample_df[features].reset_index(drop=True)

    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        raw_sv = explainer.shap_values(X_sample)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1])
    else:
        sv = np.asarray(raw_sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]

    shap_corr = {}
    summary_rows = []
    for idx, feat in enumerate(features):
        vals = X_sample[feat].to_numpy(dtype=float)
        svals = sv[:, idx]
        rho = float(spearmanr(vals, svals).statistic) if np.std(vals) > 0 and np.std(svals) > 0 else 0.0
        if np.isnan(rho):
            rho = 0.0
        shap_corr[feat] = rho
        summary_rows.append({
            "feature": feat,
            "mean_abs_shap": round(float(np.abs(svals).mean()), 6),
            "shap_spearman_direction": round(rho, 4),
        })

    pd.DataFrame(summary_rows).sort_values("mean_abs_shap", ascending=False).to_csv(
        out_dir / "shap_v3_summary.csv", index=False
    )

    plt.close("all")
    shap.summary_plot(sv, X_sample, max_display=len(features), plot_size=(10.5, 7.8), show=False)
    plt.title(f"Gerbang 5 — TreeSHAP v3 Candidates (Val 2023, n={len(X_sample):,})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "3_shap_v3_beeswarm.png", dpi=250, bbox_inches="tight")
    plt.close()
    print(f"  [OK] Gerbang 5 (TreeSHAP) tersimpan di: {out_dir / '3_shap_v3_beeswarm.png'}")
    return shap_corr


def write_markdown_report(
    ablation_rows: list[dict],
    gate_decisions: list[dict],
    collinear_pairs: list[dict],
    out_path: Path,
):
    lines = [
        "# Laporan Audit Fitur Model v3 (Evidence-Based 6-Gate Protocol)",
        "",
        "> Artefak produksi `models/winner_model.joblib` (v2) **tidak diubah** oleh skrip ini.",
        "",
        "## 1. Tabel Perbandingan Ablasi (Controlled LightGBM Hyperparameters)",
        "",
        "| Skenario | #Fitur | CV PR-AUC | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1.5 | Test FPR | Brier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        lines.append(
            f"| {r['experiment']} | {r['n_features']} | "
            f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f} | "
            f"{r['val_pr_auc']:.4f} | **{r['test_pr_auc']:.4f}** | "
            f"{r['test_roc_auc']:.4f} | {r['test_f1_5']:.4f} | "
            f"{r['test_fpr']*100:.2f}% | {r['test_brier']:.4f} |"
        )

    lines += [
        "",
        "## 2. Keputusan Keep / Drop per Fitur Kandidat (Gerbang 4–6)",
        "",
        "| Fitur Kandidat | Val Drop PR-AUC (±Std) | Arah SHAP (ρ) | Keputusan | Alasan |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for d in gate_decisions:
        s_txt = f"{d['shap_spearman']:+.3f}" if d["shap_spearman"] is not None else "n/a"
        lines.append(
            f"| `{d['feature']}` | {d['val_drop_pr_auc']:+.5f} ± {d['val_drop_std']:.5f} | "
            f"{s_txt} | **{d['decision']}** | {d['reason']} |"
        )

    kept = [d["feature"] for d in gate_decisions if d["decision"] == "KEEP"]
    lines += [
        "",
        f"**Rekomendasi fitur baru untuk dibawa ke Fase 5 ({len(kept)} fitur):** "
        + (", ".join(f"`{f}`" for f in kept) if kept else "_Tidak ada fitur baru yang lolos seluruh gerbang._"),
        "",
        f"## 3. Pasangan Kolinearitas Tinggi (`|r| > 0.85`): {len(collinear_pairs)} pasang",
        "",
    ]
    if collinear_pairs:
        lines += ["| Fitur A | Fitur B | Pearson | Spearman |", "| :--- | :--- | :---: | :---: |"]
        for p in collinear_pairs:
            lines.append(f"| `{p['feature_a']}` | `{p['feature_b']}` | {p['pearson']:+.4f} | {p['spearman']:+.4f} |")
    else:
        lines.append("_Tidak ditemukan pasangan fitur dengan |r| > 0.85._")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit 6-gerbang fitur kandidat Model v3 (EDA, Correlation, Ablation, PermImp, TreeSHAP).")
    parser.add_argument("--refresh-climate", action="store_true", help="Unduh ulang ONI & DMI terbaru dari NOAA PSL.")
    parser.add_argument("--skip-climate", action="store_true", help="Lewati Grup 2 (ENSO/IOD) bila lingkungan lokal offline tanpa cache.")
    parser.add_argument("--perm-repeats", type=int, default=5, help="Jumlah pengulangan Permutation Importance (default 5).")
    parser.add_argument("--neighbor-radius-km", type=float, default=75.0, help="Radius spasial tetangga Grup 1 dalam km (default 75).")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_mod = _load_training_helpers()

    print("1/6. Memuat dataset v2 (Train 2013-2022, Val 2023, Test 2024-2025) & metadata zona...")
    train_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "train_2013_2022.parquet"))
    val_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "val_2023.parquet"))
    test_raw = train_mod.ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "test_2024_2025.parquet"))
    zones_df = pd.read_csv(ZONES_CSV)

    train_raw["__split__"] = "train"
    val_raw["__split__"] = "val"
    test_raw["__split__"] = "test"
    full_df = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)

    # Grup 1: Fire Persistence & Spatial Contagion (kausal murni <= t-1 hari)
    print(f"2/6. Membangun Grup 1 (Fire Persistence + Tetangga {args.neighbor_radius_km:.0f} km, kausal <= t-1)...")
    full_df = build_fire_persistence_features(full_df, zones_df, neighbor_radius_km=args.neighbor_radius_km)
    active_groups: dict[str, list[str]] = {"Grup 1 (Fire Persistence)": list(GROUP1_PERSISTENCE_FEATURES)}

    # Grup 2: Iklim Makro ENSO/IOD (lag bulan M-1)
    if not args.skip_climate:
        try:
            clim_df = fetch_noaa_climate_indices(CLIMATE_CACHE_CSV, refresh=args.refresh_climate)
            full_df = attach_lagged_climate_indices(full_df, clim_df)
            active_groups["Grup 2 (ENSO/IOD M-1)"] = list(GROUP2_CLIMATE_FEATURES)
            print(f"     Grup 2 aktif dari {CLIMATE_CACHE_CSV} ({len(clim_df)} bulan).")
        except Exception as exc:
            print(f"     [SKIP Grup 2] Gagal memuat ONI/DMI NOAA ({exc}); lanjut tanpa Grup 2.")

    # Grup 3: Biofisik / Gambut (opsional bila file lokal tersedia)
    if BIOPHYSICAL_CSV.exists():
        bio_df = pd.read_csv(BIOPHYSICAL_CSV)
        avail_bio = [c for c in GROUP3_BIOPHYSICAL_FEATURES if c in bio_df.columns]
        if avail_bio and "zone_id" in bio_df.columns:
            full_df = full_df.merge(bio_df[["zone_id"] + avail_bio], on="zone_id", how="left")
            for c in avail_bio:
                full_df[c] = pd.to_numeric(full_df[c], errors="coerce").fillna(0.0).astype(np.float32)
            active_groups["Grup 3 (Biofisik/Gambut)"] = avail_bio
            print(f"     Grup 3 aktif dari {BIOPHYSICAL_CSV} ({avail_bio}).")
    else:
        print(
            f"     [SKIP Grup 3] {BIOPHYSICAL_CSV} belum tersedia "
            "(opsional: sediakan kolom zone_id, peat_fraction, forest_shrub_fraction)."
        )

    train_df = full_df[full_df["__split__"] == "train"].drop(columns=["__split__"]).reset_index(drop=True)
    val_df = full_df[full_df["__split__"] == "val"].drop(columns=["__split__"]).reset_index(drop=True)
    test_df = full_df[full_df["__split__"] == "test"].drop(columns=["__split__"]).reset_index(drop=True)

    base_v2_features = [c for c in train_mod.PLAN_A_V2_CANDIDATES if c in train_df.columns] + [
        c for c in train_mod.PLAN_B_SPATIAL_V2 if c in train_df.columns
    ]
    all_candidates = [f for cols in active_groups.values() for f in cols]
    all_features = base_v2_features + all_candidates

    print("3/6. Menjalankan Gerbang 1 (EDA) & Gerbang 2 (Correlation Heatmap Pearson + Spearman)...")
    run_gate1_eda(train_df, val_df, test_df, all_candidates, OUT_DIR)
    collinear_pairs = run_gate2_correlation(train_df, all_features, OUT_DIR, cutoff=0.85)

    print("4/6. Menjalankan Gerbang 3 (Ablation Study Inkremental — 5-Fold Leak-Free CV + Blind Test)...")
    train_sorted, _, zone_col = train_mod.prepare_sorted_train(train_df)
    cv_splits, _ = train_mod.build_unique_date_splits(
        train_sorted["__norm_date__"].to_numpy(), n_splits=train_mod.N_SPLITS
    )
    val_sorted = val_df.sort_values("date").reset_index(drop=True)
    test_sorted = test_df.sort_values("date").reset_index(drop=True)
    lgbm_params = _extract_lgbm_baseline_params()

    experiments: list[tuple[str, list[str]]] = [("Baseline v2 (Plan B)", base_v2_features)]
    g1 = active_groups.get("Grup 1 (Fire Persistence)", [])
    g2 = active_groups.get("Grup 2 (ENSO/IOD M-1)", [])
    g3 = active_groups.get("Grup 3 (Biofisik/Gambut)", [])
    if g1:
        experiments.append(("v2 + Grup 1 (Fire Persistence)", base_v2_features + g1))
    if g2:
        experiments.append(("v2 + Grup 2 (ENSO/IOD M-1)", base_v2_features + g2))
    if g1 and g2:
        experiments.append(("v2 + Grup 1 + Grup 2", base_v2_features + g1 + g2))
    if g3:
        experiments.append(("v2 + Semua Grup (1+2+3)", base_v2_features + g1 + g2 + g3))

    ablation_rows = []
    full_model = None
    for exp_label, exp_feats in experiments:
        row_res, fitted_model = evaluate_feature_subset(
            exp_label,
            exp_feats,
            train_sorted,
            val_sorted,
            test_sorted,
            zone_col,
            cv_splits,
            lgbm_params,
            train_mod,
        )
        ablation_rows.append(row_res)
        if exp_feats == all_features:
            full_model = fitted_model

    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "ablation_comparison.csv", index=False)

    print("5/6. Menjalankan Gerbang 4 (Permutation Importance) & Gerbang 5 (TreeSHAP Fisika)...")
    perm_map = run_gate4_permutation(
        full_model, val_sorted, test_sorted, all_features, OUT_DIR, n_repeats=args.perm_repeats
    )
    shap_corr = run_gate5_shap(full_model, val_sorted, all_features, OUT_DIR, max_samples=5000)

    print("6/6. Menyusun Gerbang 6 (Keputusan Keep / Drop) & evaluasi set fitur lolos...")
    gate_decisions = evaluate_feature_gates(
        all_candidates, perm_stats=perm_map, shap_corr=shap_corr, collinear_pairs=collinear_pairs
    )
    kept_candidates = [d["feature"] for d in gate_decisions if d["decision"] == "KEEP"]
    if kept_candidates and set(kept_candidates) != set(all_candidates):
        pruned_res, _ = evaluate_feature_subset(
            f"v2 + Pruned KEEP ({len(kept_candidates)} fitur)",
            base_v2_features + kept_candidates,
            train_sorted,
            val_sorted,
            test_sorted,
            zone_col,
            cv_splits,
            lgbm_params,
            train_mod,
        )
        ablation_rows.append(pruned_res)
        pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "ablation_comparison.csv", index=False)

    report_payload = {
        "baseline_features_v2": base_v2_features,
        "candidate_groups": active_groups,
        "ablation_comparison": ablation_rows,
        "collinear_pairs_gt_085": collinear_pairs,
        "gate_decisions": gate_decisions,
        "recommended_v3_new_features": kept_candidates,
        "recommended_v3_full_features": base_v2_features + kept_candidates,
    }
    (OUT_DIR / "v3_ablation_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    write_markdown_report(
        ablation_rows, gate_decisions, collinear_pairs, OUT_DIR / "v3_ablation_report.md"
    )

    print(f"\n=== AUDIT FITUR V3 SELESAI! Lihat ringkasan di: {OUT_DIR / 'v3_ablation_report.md'} ===")


if __name__ == "__main__":
    main()
