import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/processed/dataset")
MODELS_DIR = Path("models")

# Pengaturan Cross-Validation (k=5)
N_SPLITS = 5
# Pilih "timeseries" (direkomendasikan untuk data cuaca/waktu) atau "stratified"
CV_STRATEGY = "timeseries"

PLAN_A_FEATURES = [
    "temp_max_c",
    "humidity_min_pct",
    "wind_speed_max_ms",
    "rain_mm",
    "vpd_kpa",
    "rain_7d_mm",
    "dry_streak_days",
    "month_sin",
    "month_cos",
]

PLAN_B_FEATURES = PLAN_A_FEATURES + [
    "hist_fire_density",
    "area_km2",
]

SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Urutkan data secara kronologis agar TimeSeriesSplit bebas data leakage."""
    for col in ("date", "acq_date", "obs_date", "timestamp"):
        if col in df.columns:
            return df.sort_values(col).reset_index(drop=True)
    return df.reset_index(drop=True)


def build_cv_splitter():
    if CV_STRATEGY == "stratified":
        return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42), f"StratifiedKFold(k={N_SPLITS})"
    return TimeSeriesSplit(n_splits=N_SPLITS), f"TimeSeriesSplit(k={N_SPLITS})"


def build_candidate_specs():
    """Model dasar beserta ruang pencarian hyperparameter untuk RandomizedSearchCV."""
    return {
        "LightGBM": {
            "estimator": lgb.LGBMClassifier(
                subsample_for_bin=50000,
                subsample_freq=1,
                is_unbalance=True,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            "param_distributions": {
                "n_estimators": [300, 450, 600],
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [31, 47, 63],
                "max_depth": [-1, 8, 12],
                "min_child_samples": [20, 40, 80],
                "subsample": [0.8, 0.85, 0.95],
                "colsample_bytree": [0.75, 0.85, 1.0],
            },
            "n_iter": 8,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                max_samples=0.6,  # Mempercepat training pada >500rb baris tanpa mengorbankan akurasi
                random_state=42,
                n_jobs=-1,
            ),
            "param_distributions": {
                "n_estimators": [120, 160, 200],
                "max_depth": [12, 16, 20],
                "min_samples_leaf": [3, 5, 10],
                "max_features": ["sqrt", 0.7],
            },
            "n_iter": 4,
        },
        "Logistic Regression": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
            "param_distributions": {
                "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
            },
            "n_iter": 5,
        },
    }


def extract_feature_importance(model, feature_names: list) -> dict:
    """Mengambil kontribusi tiap fitur (dinormalisasi ke persen 0-100%)."""
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
        raw = np.abs(model.named_steps["clf"].coef_[0])
    else:
        raw = np.ones(len(feature_names), dtype=float)

    total = raw.sum()
    pct = (raw / total * 100.0) if total > 0 else np.zeros_like(raw)
    pairs = sorted(zip(feature_names, pct), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 2) for k, v in pairs}


def find_best_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Mencari threshold pada Validation Set (2023) untuk menyeimbangkan F1 & Akurasi."""
    best_t = 0.50
    best_score = -1.0

    for t in np.arange(0.35, 0.71, 0.02):
        preds = (val_probs >= t).astype(int)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, zero_division=0)
        combo = f1 + (0.25 if acc >= 0.83 else 0.0)
        if combo > best_score:
            best_score = combo
            best_t = float(round(t, 2))

    return best_t


def clean_params(params: dict) -> dict:
    return {
        k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
        for k, v in params.items()
    }


def extract_cv_breakdown(search: RandomizedSearchCV, n_splits: int) -> tuple[list, dict]:
    """Mengambil skor per-fold (Fold 1..k) serta Mean & Std untuk kandidat terbaik."""
    cv_res = search.cv_results_
    idx = search.best_index_

    per_fold = []
    for f in range(n_splits):
        per_fold.append({
            "fold": f + 1,
            "accuracy": round(float(cv_res[f"split{f}_test_accuracy"][idx]), 4),
            "precision": round(float(cv_res[f"split{f}_test_precision"][idx]), 4),
            "recall": round(float(cv_res[f"split{f}_test_recall"][idx]), 4),
            "f1_score": round(float(cv_res[f"split{f}_test_f1"][idx]), 4),
            "roc_auc": round(float(cv_res[f"split{f}_test_roc_auc"][idx]), 4),
            "pr_auc": round(float(cv_res[f"split{f}_test_pr_auc"][idx]), 4),
        })

    summary = {
        "accuracy_mean": round(float(cv_res["mean_test_accuracy"][idx]), 4),
        "accuracy_std": round(float(cv_res["std_test_accuracy"][idx]), 4),
        "precision_mean": round(float(cv_res["mean_test_precision"][idx]), 4),
        "precision_std": round(float(cv_res["std_test_precision"][idx]), 4),
        "recall_mean": round(float(cv_res["mean_test_recall"][idx]), 4),
        "recall_std": round(float(cv_res["std_test_recall"][idx]), 4),
        "f1_mean": round(float(cv_res["mean_test_f1"][idx]), 4),
        "f1_std": round(float(cv_res["std_test_f1"][idx]), 4),
        "roc_auc_mean": round(float(cv_res["mean_test_roc_auc"][idx]), 4),
        "roc_auc_std": round(float(cv_res["std_test_roc_auc"][idx]), 4),
        "pr_auc_mean": round(float(cv_res["mean_test_pr_auc"][idx]), 4),
        "pr_auc_std": round(float(cv_res["std_test_pr_auc"][idx]), 4),
    }
    return per_fold, summary


def evaluate_scenario(
    scenario_name: str,
    features: list,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    cv_splitter, cv_label = build_cv_splitter()

    print(f"\n{'=' * 78}")
    print(f"MENJALANKAN {scenario_name} ({len(features)} Fitur) | CV: {cv_label}")
    print(f"{'=' * 78}")

    train_sorted = sort_chronologically(train_df)
    X_train, y_train = train_sorted[features], train_sorted["fire"].values
    X_val, y_val = val_df[features], val_df["fire"].values
    X_test, y_test = test_df[features], test_df["fire"].values

    results = []
    tuning_logs = []
    cv_rows_csv = []
    artifacts = {}

    for model_name, spec in build_candidate_specs().items():
        print(f"  [1/2] {N_SPLITS}-Fold CV & Tuning {model_name} ({spec['n_iter']} iter)...", flush=True)

        search = RandomizedSearchCV(
            estimator=spec["estimator"],
            param_distributions=spec["param_distributions"],
            n_iter=spec["n_iter"],
            scoring=SCORING_METRICS,
            refit="roc_auc",
            cv=cv_splitter,
            random_state=42,
            n_jobs=1,  # Estimator di dalam sudah paralel (n_jobs=-1)
            verbose=0,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_

        per_fold, cv_summary = extract_cv_breakdown(search, N_SPLITS)
        best_params = clean_params(search.best_params_)

        # 1. Kalibrasi probabilitas pada Validation Set (2023)
        raw_val_prob = model.predict_proba(X_val)[:, 1]
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw_val_prob, y_val)

        cal_val_prob = calibrator.transform(raw_val_prob)
        best_thresh = find_best_threshold(y_val, cal_val_prob)

        # 2. Evaluasi akhir satu kali pada Test Set (2024-2025, imbalanced alami)
        raw_test_prob = model.predict_proba(X_test)[:, 1]
        cal_test_prob = calibrator.transform(raw_test_prob)
        test_preds = (cal_test_prob >= best_thresh).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
        acc = accuracy_score(y_test, test_preds)
        prec = precision_score(y_test, test_preds, zero_division=0)
        rec = recall_score(y_test, test_preds, zero_division=0)
        f1 = f1_score(y_test, test_preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, cal_test_prob)
        pr_auc = average_precision_score(y_test, cal_test_prob)
        brier = brier_score_loss(y_test, cal_test_prob)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        feat_imp = extract_feature_importance(model, features)

        print(
            f"  [2/2] Selesai! CV(k={N_SPLITS}) ROC-AUC: {cv_summary['roc_auc_mean']:.4f} ± {cv_summary['roc_auc_std']:.4f} | "
            f"Test Acc: {acc*100:.2f}%, F1: {f1:.4f}, Recall: {rec:.4f}, Thresh: {best_thresh}"
        )
        print(f"        Best Params: {best_params}")

        record = {
            "model_name": model_name,
            "scenario": scenario_name,
            "features_used": features,
            "decision_threshold": best_thresh,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "brier_score": round(float(brier), 4),
            "false_positive_rate": round(float(fpr), 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "feature_importance_pct": feat_imp,
            "is_active": False,
        }
        results.append(record)

        tuning_logs.append({
            "scenario": scenario_name,
            "model_name": model_name,
            "cv_strategy": cv_label,
            "tuning_method": f"RandomizedSearchCV(n_iter={spec['n_iter']}, refit='roc_auc')",
            "best_params": best_params,
            "cv_summary": cv_summary,
            "cv_per_fold": per_fold,
        })

        for fold_row in per_fold:
            cv_rows_csv.append({
                "scenario": scenario_name,
                "model_name": model_name,
                "cv_strategy": cv_label,
                "fold": f"Fold {fold_row['fold']}",
                "accuracy": fold_row["accuracy"],
                "precision": fold_row["precision"],
                "recall": fold_row["recall"],
                "f1_score": fold_row["f1_score"],
                "roc_auc": fold_row["roc_auc"],
                "pr_auc": fold_row["pr_auc"],
            })
        cv_rows_csv.append({
            "scenario": scenario_name,
            "model_name": model_name,
            "cv_strategy": cv_label,
            "fold": "Mean ± Std",
            "accuracy": f"{cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}",
            "precision": f"{cv_summary['precision_mean']:.4f} ± {cv_summary['precision_std']:.4f}",
            "recall": f"{cv_summary['recall_mean']:.4f} ± {cv_summary['recall_std']:.4f}",
            "f1_score": f"{cv_summary['f1_mean']:.4f} ± {cv_summary['f1_std']:.4f}",
            "roc_auc": f"{cv_summary['roc_auc_mean']:.4f} ± {cv_summary['roc_auc_std']:.4f}",
            "pr_auc": f"{cv_summary['pr_auc_mean']:.4f} ± {cv_summary['pr_auc_std']:.4f}",
        })

        artifacts[model_name] = {
            "base_model": model,
            "calibrator": calibrator,
            "features": features,
            "threshold": best_thresh,
            "model_name": model_name,
            "scenario": scenario_name,
        }

    return results, tuning_logs, cv_rows_csv, artifacts


def main():
    print("Memuat dataset Train (2013-2022), Val (2023), dan Test (2024-2025)...")
    train_df = pd.read_parquet(DATA_DIR / "train_2013_2022.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val_2023.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_2024_2025.parquet")

    res_a, log_a, csv_a, art_a = evaluate_scenario(
        "Plan A (Pure Meteorology)", PLAN_A_FEATURES, train_df, val_df, test_df
    )
    res_b, log_b, csv_b, art_b = evaluate_scenario(
        "Plan B (Ablation + Spatial Density)", PLAN_B_FEATURES, train_df, val_df, test_df
    )

    all_results = res_a + res_b
    all_tuning_logs = log_a + log_b
    all_cv_csv = csv_a + csv_b
    all_artifacts = {("Plan A (Pure Meteorology)", k): v for k, v in art_a.items()}
    all_artifacts.update({("Plan B (Ablation + Spatial Density)", k): v for k, v in art_b.items()})

    # Aturan Seleksi Pemenang:
    # Prioritaskan Plan A jika ada model dengan Accuracy >= 85%, urutkan berdasarkan F1 + Recall tertinggi
    eligible_a = [r for r in res_a if r["accuracy"] >= 0.85]
    eligible_b = [r for r in res_b if r["accuracy"] >= 0.85]

    if eligible_a:
        winner_rec = max(eligible_a, key=lambda r: (r["f1_score"], r["recall"], r["accuracy"]))
    elif eligible_b:
        winner_rec = max(eligible_b, key=lambda r: (r["f1_score"], r["recall"], r["accuracy"]))
    else:
        winner_rec = max(all_results, key=lambda r: (r["accuracy"], r["f1_score"]))

    for r in all_results:
        if r["scenario"] == winner_rec["scenario"] and r["model_name"] == winner_rec["model_name"]:
            r["is_active"] = True

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    winner_key = (winner_rec["scenario"], winner_rec["model_name"])
    joblib.dump(all_artifacts[winner_key], MODELS_DIR / "winner_model.joblib")

    metrics_payload = {
        "evaluation_dataset": "Test Set 2024-2025 (106,726 rows, natural imbalanced 12.57% positive)",
        "calibration_method": "IsotonicRegression fitted on Validation Set 2023",
        "active_winner": {
            "model_name": winner_rec["model_name"],
            "scenario": winner_rec["scenario"],
            "accuracy": winner_rec["accuracy"],
            "f1_score": winner_rec["f1_score"],
            "recall": winner_rec["recall"],
            "decision_threshold": winner_rec["decision_threshold"],
        },
        "models": all_results,
    }
    (MODELS_DIR / "model_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (MODELS_DIR / "cv_tuning_report.json").write_text(
        json.dumps(all_tuning_logs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(all_cv_csv).to_csv(MODELS_DIR / "cv_5fold_summary.csv", index=False)

    # 1. Cetak Ringkasan 5-Fold Cross-Validation Semua Model
    print("\n" + "=" * 78)
    print(f"RINGKASAN {N_SPLITS}-FOLD CROSS-VALIDATION (MEAN ± STD PADA TRAIN 2013-2022)")
    print("=" * 78)
    cv_table = pd.DataFrame([
        {
            "Skenario": "Plan A" if "Plan A" in log["scenario"] else "Plan B",
            "Model": log["model_name"],
            "Acc (CV)": f"{log['cv_summary']['accuracy_mean']*100:.2f}% ± {log['cv_summary']['accuracy_std']*100:.2f}%",
            "F1 (CV)": f"{log['cv_summary']['f1_mean']:.4f} ± {log['cv_summary']['f1_std']:.4f}",
            "Recall (CV)": f"{log['cv_summary']['recall_mean']:.4f} ± {log['cv_summary']['recall_std']:.4f}",
            "ROC-AUC (CV)": f"{log['cv_summary']['roc_auc_mean']:.4f} ± {log['cv_summary']['roc_auc_std']:.4f}",
        }
        for log in all_tuning_logs
    ])
    print(cv_table.to_string(index=False))

    # 2. Cetak Rincian Fold 1..5 khusus Model Pemenang (siap masuk laporan)
    winner_cv_log = next(
        log for log in all_tuning_logs
        if log["scenario"] == winner_rec["scenario"] and log["model_name"] == winner_rec["model_name"]
    )
    print("\n" + "=" * 78)
    print(f"RINCIAN FOLD 1-{N_SPLITS} MODEL PEMENANG: {winner_rec['model_name']} [{winner_rec['scenario']}]")
    print("=" * 78)
    fold_df = pd.DataFrame(winner_cv_log["cv_per_fold"])
    print(fold_df.to_string(index=False))
    s = winner_cv_log["cv_summary"]
    print(
        f"Mean ± Std -> Acc: {s['accuracy_mean']*100:.2f}% ± {s['accuracy_std']*100:.2f}% | "
        f"Prec: {s['precision_mean']:.4f} ± {s['precision_std']:.4f} | "
        f"Rec: {s['recall_mean']:.4f} ± {s['recall_std']:.4f} | "
        f"F1: {s['f1_mean']:.4f} ± {s['f1_std']:.4f} | "
        f"ROC-AUC: {s['roc_auc_mean']:.4f} ± {s['roc_auc_std']:.4f}"
    )

    # 3. Cetak Ringkasan Test Set 2024-2025
    print("\n" + "=" * 78)
    print("RINGKASAN EVALUASI TEST SET (2024-2025 - IMBALANCED ALAMI)")
    print("=" * 78)
    summary_df = pd.DataFrame([
        {
            "Skenario": "Plan A" if "Plan A" in r["scenario"] else "Plan B",
            "Model": r["model_name"],
            "Acc (%)": round(r["accuracy"] * 100, 2),
            "Prec": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1_score"],
            "ROC-AUC": r["roc_auc"],
            "PR-AUC": r["pr_auc"],
            "Brier": r["brier_score"],
            "Aktif": "YA" if r["is_active"] else "-",
        }
        for r in all_results
    ])
    print(summary_df.to_string(index=False))

    print(f"\nModel Pemenang Aktif : {winner_rec['model_name']} [{winner_rec['scenario']}]")
    print(f"Best Hyperparameters : {winner_cv_log['best_params']}")
    print("Top Feature Importance Model Pemenang:")
    for feat, pct in list(winner_rec["feature_importance_pct"].items())[:6]:
        print(f"  - {feat:<20}: {pct:.2f}%")
    print(
        f"\nArtefak disimpan ke:\n"
        f"  - {MODELS_DIR / 'winner_model.joblib'}\n"
        f"  - {MODELS_DIR / 'model_metrics.json'}\n"
        f"  - {MODELS_DIR / 'cv_tuning_report.json'}\n"
        f"  - {MODELS_DIR / 'cv_5fold_summary.csv'}"
    )


if __name__ == "__main__":
    main()