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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/processed/dataset")
MODELS_DIR = Path("models")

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


def build_candidates():
    return {
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=450,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            is_unbalance=True,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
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
        # Prioritaskan F1 tinggi sekaligus menjaga akurasi validasi tetap kuat
        combo = f1 + (0.25 if acc >= 0.83 else 0.0)
        if combo > best_score:
            best_score = combo
            best_t = float(round(t, 2))

    return best_t


def evaluate_scenario(scenario_name: str, features: list, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    print(f"\n{'=' * 72}")
    print(f"MENJALANKAN {scenario_name} ({len(features)} Fitur)")
    print(f"{'=' * 72}")

    X_train, y_train = train_df[features], train_df["fire"].values
    X_val, y_val = val_df[features], val_df["fire"].values
    X_test, y_test = test_df[features], test_df["fire"].values

    results = []
    artifacts = {}

    for model_name, model in build_candidates().items():
        print(f"  Melatih {model_name}...", end=" ", flush=True)
        model.fit(X_train, y_train)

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

        print(f"Selesai! (Acc: {acc*100:.2f}%, F1: {f1:.4f}, Recall: {rec:.4f}, Thresh: {best_thresh})")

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
        artifacts[model_name] = {
            "base_model": model,
            "calibrator": calibrator,
            "features": features,
            "threshold": best_thresh,
            "model_name": model_name,
            "scenario": scenario_name,
        }

    return results, artifacts


def main():
    print("Memuat dataset Train (2013-2022), Val (2023), dan Test (2024-2025)...")
    train_df = pd.read_parquet(DATA_DIR / "train_2013_2022.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val_2023.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_2024_2025.parquet")

    res_a, art_a = evaluate_scenario("Plan A (Pure Meteorology)", PLAN_A_FEATURES, train_df, val_df, test_df)
    res_b, art_b = evaluate_scenario("Plan B (Ablation + Spatial Density)", PLAN_B_FEATURES, train_df, val_df, test_df)

    all_results = res_a + res_b
    all_artifacts = {
        ("Plan A (Pure Meteorology)", k): v for k, v in art_a.items()
    }
    all_artifacts.update({
        ("Plan B (Ablation + Spatial Density)", k): v for k, v in art_b.items()
    })

    # Aturan Seleksi Pemenang:
    # 1. Prioritaskan Plan A jika ada model dengan Accuracy >= 85%, urutkan berdasarkan F1-Score + Recall tertinggi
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

    print("\n" + "=" * 72)
    print("RINGKASAN EVALUASI TEST SET (2024-2025 - IMBALANCED ALAMI)")
    print("=" * 72)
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
    print("Top Feature Importance Model Pemenang:")
    for feat, pct in list(winner_rec["feature_importance_pct"].items())[:6]:
        print(f"  - {feat:<20}: {pct:.2f}%")
    print(f"\nArtefak disimpan ke: {MODELS_DIR / 'winner_model.joblib'} dan {MODELS_DIR / 'model_metrics.json'}")


if __name__ == "__main__":
    main()