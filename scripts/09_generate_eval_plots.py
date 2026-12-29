import argparse
import sys
import warnings
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split

from ml_utils import PlattLogitCalibrator, normalize_fire_rate_to_ref_area

DATA_DIR = REPO_ROOT / "data" / "processed" / "dataset"
MODELS_DIR = REPO_ROOT / "models"
OUT_PLOTS_DIR = REPO_ROOT / "models" / "eval_plots"


def _ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "temp_anomaly_7d" not in out.columns and {"temp_max_c", "temp_7d_mean"}.issubset(out.columns):
        out["temp_anomaly_7d"] = (out["temp_max_c"] - out["temp_7d_mean"]).astype(np.float32)
    if "vpd_anomaly_7d" not in out.columns and {"vpd_kpa", "vpd_7d_mean"}.issubset(out.columns):
        out["vpd_anomaly_7d"] = (out["vpd_kpa"] - out["vpd_7d_mean"]).astype(np.float32)
    if "log_area_km2" not in out.columns and "area_km2" in out.columns:
        out["log_area_km2"] = np.log1p(out["area_km2"].clip(lower=1.0)).astype(np.float32)
    if (
        "zone_month_fire_rate_norm" not in out.columns
        and {"zone_month_fire_rate", "area_km2"}.issubset(out.columns)
    ):
        out["zone_month_fire_rate_norm"] = normalize_fire_rate_to_ref_area(
            out["zone_month_fire_rate"].to_numpy(),
            out["area_km2"].to_numpy(),
        ).astype(np.float32)
    if (
        "drought_exposure_norm" not in out.columns
        and {"vpd_7d_mean", "zone_month_fire_rate_norm"}.issubset(out.columns)
    ):
        out["drought_exposure_norm"] = (
            out["vpd_7d_mean"] * out["zone_month_fire_rate_norm"]
        ).astype(np.float32)
    return out


def plot_confusion_matrices(y_val, val_preds, y_test, test_preds, threshold: float):
    """1. Confusion Matrix berdampingan: Val (2023) & Blind Test (2024–2025)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.8))
    datasets = [
        ("Validation Set (2023 - El Niño)", y_val, val_preds),
        ("Blind Test Set (2024–2025 - Alami)", y_test, test_preds),
    ]

    for ax, (title, y_true, y_pred) in zip(axes, datasets):
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

        annot = np.empty_like(cm, dtype=object)
        labels_quad = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{labels_quad[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: Aman (0)", "Pred: Api (1)"],
            yticklabels=["Aktual: Aman (0)", "Aktual: Api (1)"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{title}\n(Threshold = {threshold:.2f})", fontsize=12, fontweight="bold")
        ax.set_ylabel("Kelas Aktual (NASA FIRMS)", fontsize=10)
        ax.set_xlabel("Kelas Prediksi Model", fontsize=10)

    plt.tight_layout()
    out_path = OUT_PLOTS_DIR / "1_classification_confusion_matrix.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [OK] Confusion Matrix disimpan ke: {out_path}")


def plot_feature_correlation_heatmap(train_df: pd.DataFrame, features: list, scenario: str):
    """2. Heatmap Korelasi Pearson antar parameter/fitur input + target fire (Train Set)."""
    cols = features + ["fire"]
    corr = train_df[cols].corr(method="pearson")

    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot_kws={"size": 8},
        linewidths=0.5,
    )
    plt.title(
        f"Parameter Correlation Heatmap ({len(features)} Fitur {scenario} + Target Kebakaran)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    out_path = OUT_PLOTS_DIR / "2_feature_parameter_correlation_heatmap.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [OK] Feature Parameter Heatmap disimpan ke: {out_path}")


def plot_hyperparameter_heatmap(train_df: pd.DataFrame, val_df: pd.DataFrame, artifact: dict):
    """
    3. Heatmap Sensitivitas Hyperparameter LightGBM pada Validation Set 2023.
    Seluruh parameter lain disalin langsung dari base_model pemenang agar 100% konsisten.
    """
    base_model = artifact["base_model"]
    if not isinstance(base_model, lgb.LGBMClassifier):
        print("  [SKIP] Hyperparameter Heatmap hanya berlaku untuk LGBMClassifier.")
        return

    features = artifact["features"]
    X_tr, y_tr = train_df[features], train_df["fire"].values
    X_va, y_va = val_df[features], val_df["fire"].values

    base_params = base_model.get_params()
    base_params["n_jobs"] = -1
    base_params["verbose"] = -1
    if base_params.get("random_state") is None:
        base_params["random_state"] = 42

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    lr_grid = [0.02, 0.03, 0.05, 0.07]
    leaves_grid = [23, 31, 47, 63]
    mat1 = np.zeros((len(leaves_grid), len(lr_grid)))

    print("  Menghitung sensitivitas Hyperparameter Grid 1 (learning_rate x num_leaves)...")
    for i, nl in enumerate(leaves_grid):
        for j, lr in enumerate(lr_grid):
            p = {**base_params, "num_leaves": nl, "learning_rate": lr}
            clf = lgb.LGBMClassifier(**p)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)[:, 1]
            mat1[i, j] = average_precision_score(y_va, probs)

    sns.heatmap(
        mat1,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        xticklabels=lr_grid,
        yticklabels=leaves_grid,
        annot_kws={"size": 10, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title(
        "Hyperparameter Sensitivity: PR-AUC (Val 2023)\n(num_leaves vs learning_rate)",
        fontweight="bold",
    )
    axes[0].set_xlabel("learning_rate")
    axes[0].set_ylabel("num_leaves")

    depth_grid = [6, 8, 12, -1]
    child_grid = [40, 70, 100, 150]
    mat2 = np.zeros((len(depth_grid), len(child_grid)))

    print("  Menghitung sensitivitas Hyperparameter Grid 2 (max_depth x min_child_samples)...")
    for i, md in enumerate(depth_grid):
        for j, mc in enumerate(child_grid):
            p = {**base_params, "max_depth": md, "min_child_samples": mc}
            clf = lgb.LGBMClassifier(**p)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)[:, 1]
            mat2[i, j] = average_precision_score(y_va, probs)

    depth_labels = [str(d) if d != -1 else "-1 (Unlimited)" for d in depth_grid]
    sns.heatmap(
        mat2,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        xticklabels=child_grid,
        yticklabels=depth_labels,
        annot_kws={"size": 10, "weight": "bold"},
        ax=axes[1],
    )
    axes[1].set_title(
        "Hyperparameter Sensitivity: PR-AUC (Val 2023)\n(max_depth vs min_child_samples)",
        fontweight="bold",
    )
    axes[1].set_xlabel("min_child_samples")
    axes[1].set_ylabel("max_depth")

    plt.tight_layout()
    out_path = OUT_PLOTS_DIR / "3_hyperparameter_tuning_heatmap.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [OK] Hyperparameter Heatmap disimpan ke: {out_path}")


def plot_permutation_importance(base_model, val_df: pd.DataFrame, features: list, n_repeats: int = 5):
    """
    4. Permutation Feature Importance berbasis penurunan PR-AUC di Validation Set 2023.
    Karena PlattLogitCalibrator bersifat monotonik, ranking PR-AUC base_model identik
    dengan versi terkalibrasi.
    """
    X_va = val_df[features]
    y_va = val_df["fire"].values

    print(f"  Menghitung Permutation Importance ({n_repeats} repeats) di Val 2023...")
    result = permutation_importance(
        base_model,
        X_va,
        y_va,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )

    imp_df = (
        pd.DataFrame({
            "feature": features,
            "drop_pr_auc": result.importances_mean,
            "std": result.importances_std,
        })
        .sort_values("drop_pr_auc", ascending=True)
        .reset_index(drop=True)
    )

    csv_path = OUT_PLOTS_DIR / "4_permutation_importance_pr_auc.csv"
    imp_df.sort_values("drop_pr_auc", ascending=False).to_csv(
        csv_path, sep=",", float_format="%.6f", index=False
    )

    plt.figure(figsize=(10.5, 7))
    colors = ["#c0392b" if v > 0 else "#7f8c8d" for v in imp_df["drop_pr_auc"]]
    bars = plt.barh(
        imp_df["feature"],
        imp_df["drop_pr_auc"],
        xerr=imp_df["std"],
        color=colors,
        alpha=0.88,
        capsize=3,
    )
    plt.axvline(0.0, color="black", linestyle="--", linewidth=0.9)

    x_max = (imp_df["drop_pr_auc"] + imp_df["std"]).max()
    offset = max(x_max * 0.015, 0.001)
    for bar, val, std in zip(bars, imp_df["drop_pr_auc"], imp_df["std"]):
        x_pos = (val + std + offset) if val >= 0 else (val - std - offset)
        ha = "left" if val >= 0 else "right"
        plt.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    plt.xlim(
        min(0.0, (imp_df["drop_pr_auc"] - imp_df["std"]).min()) - offset * 6,
        x_max + offset * 8,
    )
    plt.title(
        "Permutation Feature Importance — Drop PR-AUC (Validation Set 2023)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Penurunan PR-AUC saat Fitur Diacak (Mean ± Std)", fontsize=10)
    plt.ylabel("Fitur", fontsize=10)
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()

    out_path = OUT_PLOTS_DIR / "4_permutation_importance_pr_auc.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [OK] Permutation Importance disimpan ke: {out_path} (+ CSV)")


def _get_positive_shap_values(explainer, X: pd.DataFrame) -> np.ndarray:
    """Mengambil nilai SHAP kelas positif (fire=1) secara aman lintas versi SHAP."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer shap values output has changed",
        )
        raw_sv = explainer.shap_values(X)

    if isinstance(raw_sv, list):
        return np.asarray(raw_sv[1])
    raw_sv = np.asarray(raw_sv)
    if raw_sv.ndim == 3:
        return raw_sv[:, :, 1]
    return raw_sv


def plot_shap_summary(base_model, val_df: pd.DataFrame, features: list, max_samples: int = 5000):
    """5. SHAP Beeswarm Plot, Bar Plot, dan CSV Mean |SHAP| pada sampel stratified Val 2023."""
    try:
        import shap
    except ImportError:
        print("  [SKIP] Paket 'shap' belum terpasang. Jalankan di CMD: pip install shap")
        return

    if max_samples is not None and len(val_df) > max_samples:
        sample_df, _ = train_test_split(
            val_df,
            train_size=max_samples,
            stratify=val_df["fire"],
            random_state=42,
        )
    else:
        sample_df = val_df

    X_sample = sample_df[features].reset_index(drop=True)
    shap_target = base_model
    if hasattr(base_model, "estimators_") and not hasattr(base_model, "booster_") and not hasattr(base_model, "feature_importances_"):
        # TreeExplainer hanya mendukung model pohon tunggal; pilih sub-estimator GBDT/tree utama dari VotingClassifier
        shap_target = base_model.estimators_[0]
        print(f"  [INFO SHAP] Ensemble terdeteksi; menghitung TreeSHAP pada sub-estimator utama ({type(shap_target).__name__}).")
    print(f"  Menghitung TreeSHAP pada {len(X_sample):,} sampel Validation Set 2023...")

    explainer = shap.TreeExplainer(shap_target)
    sv = _get_positive_shap_values(explainer, X_sample)

    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    csv_path = OUT_PLOTS_DIR / "5_shap_mean_abs.csv"
    shap_df.to_csv(csv_path, sep=",", float_format="%.6f", index=False)

    plt.close("all")
    shap.summary_plot(
        sv,
        X_sample,
        max_display=len(features),
        plot_size=(10.5, 7.5),
        show=False,
    )
    plt.title(
        f"SHAP Summary Plot — Besaran & Arah Pengaruh Fitur (Val 2023, n={len(X_sample):,})",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP value (dampak terhadap log-odds risiko kebakaran)", fontsize=10)
    plt.tight_layout()

    beeswarm_path = OUT_PLOTS_DIR / "5_shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()

    plt.close("all")
    shap.summary_plot(
        sv,
        X_sample,
        plot_type="bar",
        max_display=len(features),
        plot_size=(10.0, 7.0),
        show=False,
    )
    plt.title(
        f"SHAP Global Feature Importance — Mean |SHAP| (Val 2023, n={len(X_sample):,})",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("Rata-rata |SHAP value| (besaran pengaruh terhadap prediksi)", fontsize=10)
    plt.tight_layout()

    bar_path = OUT_PLOTS_DIR / "5b_shap_summary_bar.png"
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  [OK] SHAP Beeswarm, Bar Plot, & CSV disimpan ke: {OUT_PLOTS_DIR}")


def plot_pr_and_calibration_curves(
    y_val,
    val_probs_cal,
    y_test,
    test_probs_raw,
    test_probs_cal,
    threshold: float,
):
    """6. Kurva Precision-Recall (Val vs Test) & Kurva Kalibrasi (Raw vs Platt Calibrated)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    val_prec, val_rec, _ = precision_recall_curve(y_val, val_probs_cal)
    test_prec, test_rec, test_thr = precision_recall_curve(y_test, test_probs_cal)
    val_ap = average_precision_score(y_val, val_probs_cal)
    test_ap = average_precision_score(y_test, test_probs_cal)

    axes[0].plot(val_rec, val_prec, lw=2, color="#2980b9", label=f"Val 2023 (PR-AUC = {val_ap:.4f})")
    axes[0].plot(test_rec, test_prec, lw=2.2, color="#c0392b", label=f"Blind Test 2024–2025 (PR-AUC = {test_ap:.4f})")
    axes[0].axhline(
        y_test.mean(),
        color="#7f8c8d",
        linestyle="--",
        lw=1.2,
        label=f"Baseline Prevalensi Test ({y_test.mean():.4f})",
    )

    if len(test_thr) > 0:
        idx = int(np.argmin(np.abs(test_thr - threshold)))
        axes[0].scatter(
            test_rec[idx],
            test_prec[idx],
            color="black",
            zorder=5,
            s=55,
            label=f"Threshold = {threshold:.2f} (R={test_rec[idx]:.2f}, P={test_prec[idx]:.2f})",
        )

    axes[0].set_title("Precision-Recall Curve (Val vs Blind Test)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recall (Sensitivitas Deteksi Api)", fontsize=10)
    axes[0].set_ylabel("Precision", fontsize=10)
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=8.5)

    frac_raw, mean_raw = calibration_curve(y_test, test_probs_raw, n_bins=10, strategy="uniform")
    frac_cal, mean_cal = calibration_curve(y_test, test_probs_cal, n_bins=10, strategy="uniform")
    brier_raw = brier_score_loss(y_test, test_probs_raw)
    brier_cal = brier_score_loss(y_test, test_probs_cal)

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Kalibrasi Sempurna")
    axes[1].plot(
        mean_raw,
        frac_raw,
        "s-",
        lw=1.8,
        color="#e67e22",
        label=f"Raw Base Model (Brier = {brier_raw:.4f})",
    )
    axes[1].plot(
        mean_cal,
        frac_cal,
        "o-",
        lw=2.2,
        color="#27ae60",
        label=f"Platt Calibrated (Brier = {brier_cal:.4f})",
    )

    axes[1].set_title("Calibration Curve — Blind Test 2024–2025", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Rata-rata Probabilitas Prediksi", fontsize=10)
    axes[1].set_ylabel("Fraksi Aktual Kejadian Kebakaran", fontsize=10)
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_path = OUT_PLOTS_DIR / "6_pr_and_calibration_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [OK] PR & Calibration Curves disimpan ke: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate seluruh grafik evaluasi model kebakaran.")
    parser.add_argument(
        "--only-shap",
        action="store_true",
        help="Hanya menjalankan Plot 5 (SHAP Beeswarm, Bar, & CSV) tanpa mengulang plot lain.",
    )
    parser.add_argument(
        "--skip-hp",
        action="store_true",
        help="Lewati Plot 3 (Hyperparameter Sensitivity Heatmap) agar eksekusi lebih cepat.",
    )
    args = parser.parse_args()

    OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Memuat artefak winner_model.joblib dan dataset Parquet...")
    artifact = joblib.load(MODELS_DIR / "winner_model.joblib")
    val_df = _ensure_feature_columns(pd.read_parquet(DATA_DIR / "val_2023.parquet"))

    features = artifact["features"]
    base_model = artifact["base_model"]

    if args.only_shap:
        plot_shap_summary(base_model, val_df, features, max_samples=5000)
        print(f"\n=== SELESAI! Plot SHAP siap di: {OUT_PLOTS_DIR} ===")
        return

    train_df = _ensure_feature_columns(pd.read_parquet(DATA_DIR / "train_2013_2022.parquet"))
    test_df = _ensure_feature_columns(pd.read_parquet(DATA_DIR / "test_2024_2025.parquet"))

    scenario = artifact.get("scenario", "Plan B")
    threshold = float(artifact["threshold"])
    calibrator = artifact["calibrator"]

    val_probs_raw = base_model.predict_proba(val_df[features])[:, 1]
    test_probs_raw = base_model.predict_proba(test_df[features])[:, 1]

    val_probs_cal = calibrator.transform(val_probs_raw)
    test_probs_cal = calibrator.transform(test_probs_raw)

    val_preds = (val_probs_cal >= threshold).astype(int)
    test_preds = (test_probs_cal >= threshold).astype(int)

    print("\n" + "=" * 72)
    print(f"CLASSIFICATION REPORT — BLIND TEST SET (2024-2025) | Threshold = {threshold}")
    print("=" * 72)
    report_txt = classification_report(
        test_df["fire"].values,
        test_preds,
        target_names=["Aman / Tidak Api (0)", "Kebakaran / Api (1)"],
        digits=4,
    )
    print(report_txt)
    (OUT_PLOTS_DIR / "classification_report_test_2024_2025.txt").write_text(report_txt, encoding="utf-8")

    plot_confusion_matrices(val_df["fire"].values, val_preds, test_df["fire"].values, test_preds, threshold)

    plot_feature_correlation_heatmap(train_df, features, scenario)

    if args.skip_hp:
        print("  [SKIP] Plot 3 (Hyperparameter Sensitivity Heatmap) dilewati (--skip-hp).")
    else:
        plot_hyperparameter_heatmap(train_df, val_df, artifact)

    plot_permutation_importance(base_model, val_df, features, n_repeats=5)

    plot_shap_summary(base_model, val_df, features, max_samples=5000)

    plot_pr_and_calibration_curves(
        val_df["fire"].values,
        val_probs_cal,
        test_df["fire"].values,
        test_probs_raw,
        test_probs_cal,
        threshold,
    )

    print(f"\n=== SELESAI! Seluruh grafik (300 DPI) siap di: {OUT_PLOTS_DIR} ===")


if __name__ == "__main__":
    main()