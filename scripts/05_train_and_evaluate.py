import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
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
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/processed/dataset")
MODELS_DIR = Path("models")
N_SPLITS = 5

DATE_COL_CANDIDATES = ("date", "acq_date", "obs_date", "timestamp", "tanggal")
ZONE_COL_CANDIDATES = (
    "zone_id",
    "adm4_code",
    "adm4",
    "kecamatan_id",
    "kecamatan",
    "region_id",
    "location_id",
    "id_zona",
    "kode_adm4",
    "station_id",
)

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


class PlattLogitCalibrator(BaseEstimator):
    """
    Platt Scaling (Sigmoid Calibration) pada ruang log-odds (logit).
    Menyediakan method .transform(probs) agar 100% drop-in compatible dengan
    IsotonicRegression di 07_daily_inference_cron.py.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def _to_logit(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y: np.ndarray):
        X_logit = self._to_logit(probs)
        self.lr_ = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
        self.lr_.fit(X_logit, y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        X_logit = self._to_logit(probs)
        return self.lr_.predict_proba(X_logit)[:, 1]


class FoldFireDensityTransformer(BaseEstimator, TransformerMixin):
    """
    Menghitung ulang hist_fire_density HANYA dari data latih di setiap fold CV.
    Menggunakan sum(fire) / durasi_tahun_aktual_fold / area_km2 agar skala fitur
    100% identik dengan hist_fire_density produksi (fire_count_13_22 / 10.0 / area_km2)
    meskipun train set telah mengalami negative undersampling 1:2.
    """

    def __init__(
        self,
        feature_cols: list,
        zone_col: str = "__zone_key__",
        date_col: str = "__date_key__",
        area_col: str = "area_km2",
        density_col: str = "hist_fire_density",
    ):
        self.feature_cols = feature_cols
        self.zone_col = zone_col
        self.date_col = date_col
        self.area_col = area_col
        self.density_col = density_col

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float)
        area_arr = np.maximum(np.nan_to_num(X[self.area_col].to_numpy(dtype=float), nan=1.0), 1.0)

        dates = pd.to_datetime(X[self.date_col])
        span_days = (dates.max() - dates.min()).days + 1
        n_years = max(span_days / 365.25, 0.5)

        tmp = pd.DataFrame({
            "zone": X[self.zone_col].values,
            "area": area_arr,
            "y": y_arr,
        })
        stats = tmp.groupby("zone", sort=False).agg(
            fire_count=("y", "sum"),
            area_km2=("area", "first"),
        )
        # Kejadian api per tahun per km2 (identik dengan rumus 02_build_spatial_mask.py)
        stats["density"] = (stats["fire_count"] / n_years) / np.maximum(stats["area_km2"], 1.0)

        self.zone_density_map_ = stats["density"].to_dict()
        self.global_density_ = float(stats["density"].median()) if len(stats) > 0 else 0.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X[self.feature_cols].copy()
        mapped = X[self.zone_col].map(self.zone_density_map_).fillna(self.global_density_)
        X_out[self.density_col] = mapped.to_numpy(dtype=float)
        return X_out


def detect_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def prepare_sorted_train(train_df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    """Deteksi kolom tanggal & zona, lalu urutkan data train secara kronologis."""
    date_col = detect_column(train_df, DATE_COL_CANDIDATES)
    if date_col is None:
        raise ValueError(
            f"Kolom tanggal tidak ditemukan di train_df. Kolom tersedia: {train_df.columns.tolist()}. "
            f"Tambahkan nama kolom tanggal ke DATE_COL_CANDIDATES."
        )

    zone_col = detect_column(train_df, ZONE_COL_CANDIDATES)
    if zone_col is None:
        zone_col = "area_km2"
        print(
            "[INFO] Kolom ID zona eksplisit tidak ditemukan; menggunakan 'area_km2' "
            "sebagai kunci zona untuk perhitungan hist_fire_density per-fold."
        )
    else:
        print(f"[INFO] Kolom temporal: '{date_col}' | Kolom identitas zona: '{zone_col}'")

    sorted_df = train_df.copy()
    sorted_df["__norm_date__"] = pd.to_datetime(sorted_df[date_col]).dt.normalize()
    sorted_df = sorted_df.sort_values(["__norm_date__", zone_col]).reset_index(drop=True)
    return sorted_df, date_col, zone_col


def build_unique_date_splits(
    norm_dates: np.ndarray, n_splits: int = N_SPLITS
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict]]:
    """
    TimeSeriesSplit berbasis tanggal unik: seluruh zona pada tanggal yang sama
    dijamin berada di fold yang sama (tidak ada tanggal yang terbelah).
    """
    unique_dates = np.sort(np.unique(norm_dates))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    splits = []
    fold_ranges = []
    for fold_idx, (train_d_idx, val_d_idx) in enumerate(tscv.split(unique_dates), start=1):
        train_dates = unique_dates[train_d_idx]
        val_dates = unique_dates[val_d_idx]

        train_idx = np.flatnonzero(np.isin(norm_dates, train_dates))
        val_idx = np.flatnonzero(np.isin(norm_dates, val_dates))
        splits.append((train_idx, val_idx))

        fold_ranges.append({
            "fold": fold_idx,
            "train_start": pd.Timestamp(train_dates[0]).strftime("%Y-%m-%d"),
            "train_end": pd.Timestamp(train_dates[-1]).strftime("%Y-%m-%d"),
            "val_start": pd.Timestamp(val_dates[0]).strftime("%Y-%m-%d"),
            "val_end": pd.Timestamp(val_dates[-1]).strftime("%Y-%m-%d"),
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
        })

    return splits, fold_ranges


def build_candidate_specs():
    """
    Model dasar beserta ruang pencarian hyperparameter ter-regularisasi.
    CATATAN: is_unbalance / class_weight='balanced' sengaja DILEPAS karena
    train_2013_2022.parquet sudah melalui negative undersampling 1:2 di skrip 04.
    """
    return {
        "LightGBM": {
            "estimator": lgb.LGBMClassifier(
                subsample_for_bin=50000,
                subsample_freq=1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            "param_distributions": {
                "n_estimators": [250, 350, 500, 650],
                "learning_rate": [0.02, 0.03, 0.05, 0.08],
                "num_leaves": [15, 23, 31],
                "max_depth": [5, 7, 10, -1],
                "min_child_samples": [30, 50, 80, 120],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.75, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 0.5, 1.0],
                "reg_lambda": [0.0, 1.0, 3.0, 5.0],
            },
            "n_iter": 20,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                max_samples=0.7,
                random_state=42,
                n_jobs=-1,
            ),
            "param_distributions": {
                "n_estimators": [150, 220, 300],
                "max_depth": [10, 14, 18],
                "min_samples_leaf": [5, 10, 20],
                "max_features": ["sqrt", 0.7],
            },
            "n_iter": 8,
        },
        "Logistic Regression": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            "param_distributions": {
                "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
            },
            "n_iter": 6,
        },
    }


def fit_best_calibrator(raw_val_prob: np.ndarray, y_val: np.ndarray) -> tuple[object, str, dict]:
    """
    Membandingkan Platt Scaling (Sigmoid di ruang logit) vs IsotonicRegression
    pada Validation Set 2023 menggunakan 5-Fold TimeSeriesSplit out-of-fold
    agar evaluasi Brier Score bebas in-sample overfitting Isotonic, lalu me-refit
    pemenangnya pada penuh Validation Set 2023.
    """
    tscv = TimeSeriesSplit(n_splits=5)
    oof_sig = np.zeros_like(raw_val_prob, dtype=float)
    oof_iso = np.zeros_like(raw_val_prob, dtype=float)
    eval_mask = np.zeros(len(y_val), dtype=bool)

    for tr_idx, va_idx in tscv.split(raw_val_prob):
        if len(np.unique(y_val[tr_idx])) < 2:
            continue
        sig = PlattLogitCalibrator().fit(raw_val_prob[tr_idx], y_val[tr_idx])
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw_val_prob[tr_idx], y_val[tr_idx]
        )
        oof_sig[va_idx] = sig.transform(raw_val_prob[va_idx])
        oof_iso[va_idx] = iso.transform(raw_val_prob[va_idx])
        eval_mask[va_idx] = True

    if eval_mask.sum() > 0:
        brier_sig = float(brier_score_loss(y_val[eval_mask], oof_sig[eval_mask]))
        brier_iso = float(brier_score_loss(y_val[eval_mask], oof_iso[eval_mask]))
    else:
        sig_full = PlattLogitCalibrator().fit(raw_val_prob, y_val)
        iso_full = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_val_prob, y_val)
        brier_sig = float(brier_score_loss(y_val, sig_full.transform(raw_val_prob)))
        brier_iso = float(brier_score_loss(y_val, iso_full.transform(raw_val_prob)))

    # Pilih Brier Score terendah (tie-breaker memilih Sigmoid karena kurva probabilitas mulus)
    if brier_sig <= brier_iso + 1e-4:
        calibrator = PlattLogitCalibrator().fit(raw_val_prob, y_val)
        cal_name = "PlattLogitSigmoid"
    else:
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw_val_prob, y_val
        )
        cal_name = "IsotonicRegression"

    cal_diag = {
        "selected": cal_name,
        "oof_brier_sigmoid": round(brier_sig, 5),
        "oof_brier_isotonic": round(brier_iso, 5),
    }
    return calibrator, cal_name, cal_diag


def prefix_param_grid(param_dist: dict, prefix: str) -> dict:
    return {f"{prefix}{k}": v for k, v in param_dist.items()} if prefix else param_dist


def strip_param_prefix(params: dict, prefix: str) -> dict:
    if not prefix:
        return params
    return {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in params.items()}


def clean_params(params: dict) -> dict:
    return {
        k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
        for k, v in params.items()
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
    """
    Mencari threshold pada Validation Set (2023) mulai 0.10 s.d. 0.70
    agar tetap optimal setelah probabilitas terkalibrasi ke base-rate alami,
    dengan guardrail akurasi >= 0.83.
    """
    best_t = 0.35
    best_score = -1.0

    for t in np.arange(0.10, 0.71, 0.02):
        preds = (val_probs >= t).astype(int)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, zero_division=0)
        combo = f1 + (0.25 if acc >= 0.83 else 0.0)
        if combo > best_score:
            best_score = combo
            best_t = float(round(t, 2))

    return best_t


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def extract_cv_breakdown(cv_res: dict, best_idx: int, n_splits: int) -> tuple[list, dict]:
    """Mengambil skor per-fold (Fold 1..k) serta Mean & Std untuk kandidat terbaik."""
    per_fold = []
    for f in range(n_splits):
        per_fold.append({
            "fold": f + 1,
            "accuracy": round(float(cv_res[f"split{f}_test_accuracy"][best_idx]), 4),
            "precision": round(float(cv_res[f"split{f}_test_precision"][best_idx]), 4),
            "recall": round(float(cv_res[f"split{f}_test_recall"][best_idx]), 4),
            "f1_score": round(float(cv_res[f"split{f}_test_f1"][best_idx]), 4),
            "roc_auc": round(float(cv_res[f"split{f}_test_roc_auc"][best_idx]), 4),
            "pr_auc": round(float(cv_res[f"split{f}_test_pr_auc"][best_idx]), 4),
        })

    summary = {
        "accuracy_mean": round(float(cv_res["mean_test_accuracy"][best_idx]), 4),
        "accuracy_std": round(float(cv_res["std_test_accuracy"][best_idx]), 4),
        "precision_mean": round(float(cv_res["mean_test_precision"][best_idx]), 4),
        "precision_std": round(float(cv_res["std_test_precision"][best_idx]), 4),
        "recall_mean": round(float(cv_res["mean_test_recall"][best_idx]), 4),
        "recall_std": round(float(cv_res["std_test_recall"][best_idx]), 4),
        "f1_mean": round(float(cv_res["mean_test_f1"][best_idx]), 4),
        "f1_std": round(float(cv_res["std_test_f1"][best_idx]), 4),
        "roc_auc_mean": round(float(cv_res["mean_test_roc_auc"][best_idx]), 4),
        "roc_auc_std": round(float(cv_res["std_test_roc_auc"][best_idx]), 4),
        "pr_auc_mean": round(float(cv_res["mean_test_pr_auc"][best_idx]), 4),
        "pr_auc_std": round(float(cv_res["std_test_pr_auc"][best_idx]), 4),
    }
    return per_fold, summary


def train_and_validate_scenario(
    scenario_name: str,
    features: list,
    train_sorted: pd.DataFrame,
    val_df: pd.DataFrame,
    zone_col: str,
    cv_splits: list,
    fold_ranges: list,
):
    """
    Tahap Training, 5-Fold Unique-Date CV, Tuning berbasis PR-AUC, dan Validasi (2023).
    CATATAN: test_df sengaja TIDAK diterima di fungsi ini agar seleksi model bebas test leakage.
    """
    uses_fold_density = "hist_fire_density" in features
    cv_label = (
        f"UniqueDateTimeSeriesSplit(k={N_SPLITS}) + TrueAnnual FoldFireDensity"
        if uses_fold_density
        else f"UniqueDateTimeSeriesSplit(k={N_SPLITS})"
    )

    print(f"\n{'=' * 78}")
    print(f"MELATIH & VALIDASI {scenario_name} ({len(features)} Fitur)")
    print(f"Strategi CV: {cv_label}")
    print(f"{'=' * 78}")

    X_train_prod = train_sorted[features].copy()
    y_train = train_sorted["fire"].values

    if uses_fold_density:
        X_train_cv = X_train_prod.copy()
        X_train_cv["__zone_key__"] = train_sorted[zone_col].values
        X_train_cv["__date_key__"] = train_sorted["__norm_date__"].values
    else:
        X_train_cv = X_train_prod

    X_val = val_df[features]
    y_val = val_df["fire"].values

    tuning_logs = []
    cv_rows_csv = []
    artifacts = {}

    for model_name, spec in build_candidate_specs().items():
        print(f"  [1/2] {N_SPLITS}-Fold CV & Tuning {model_name} ({spec['n_iter']} iter)...", flush=True)

        if uses_fold_density:
            cv_estimator = Pipeline([
                (
                    "density",
                    FoldFireDensityTransformer(
                        feature_cols=features,
                        zone_col="__zone_key__",
                        date_col="__date_key__",
                    ),
                ),
                ("model", clone(spec["estimator"])),
            ])
            param_prefix = "model__"
        else:
            cv_estimator = clone(spec["estimator"])
            param_prefix = ""

        search = RandomizedSearchCV(
            estimator=cv_estimator,
            param_distributions=prefix_param_grid(spec["param_distributions"], param_prefix),
            n_iter=spec["n_iter"],
            scoring=SCORING_METRICS,
            refit=False,
            cv=cv_splits,
            random_state=42,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train_cv, y_train)

        cv_res = search.cv_results_
        # Seleksi hyperparameter terbaik menggunakan PR-AUC (Average Precision)
        best_idx = int(np.argmax(cv_res["mean_test_pr_auc"]))
        best_params = clean_params(strip_param_prefix(cv_res["params"][best_idx], param_prefix))
        per_fold, cv_summary = extract_cv_breakdown(cv_res, best_idx, N_SPLITS)

        # Refit final pada penuh Train 2013-2022 dengan fitur produksi (100% kompatibel dengan cron BMKG)
        final_model = clone(spec["estimator"]).set_params(**best_params)
        final_model.fit(X_train_prod, y_train)

        # Adu kalibrasi probabilitas (Sigmoid vs Isotonic) & pencarian threshold pada Val Set (2023)
        raw_val_prob = final_model.predict_proba(X_val)[:, 1]
        calibrator, cal_name, cal_diag = fit_best_calibrator(raw_val_prob, y_val)

        cal_val_prob = calibrator.transform(raw_val_prob)
        best_thresh = find_best_threshold(y_val, cal_val_prob)
        val_metrics = compute_classification_metrics(y_val, cal_val_prob, best_thresh)

        print(
            f"  [2/2] Selesai! CV PR-AUC: {cv_summary['pr_auc_mean']:.4f} ± {cv_summary['pr_auc_std']:.4f} | "
            f"CV ROC-AUC: {cv_summary['roc_auc_mean']:.4f} | Calib: {cal_name} "
            f"(Sig={cal_diag['oof_brier_sigmoid']:.4f} vs Iso={cal_diag['oof_brier_isotonic']:.4f})"
        )
        print(
            f"        Val 2023 -> Acc: {val_metrics['accuracy']*100:.2f}%, F1: {val_metrics['f1_score']:.4f}, "
            f"PR-AUC: {val_metrics['pr_auc']:.4f}, Rec: {val_metrics['recall']:.4f}, "
            f"Thresh: {best_thresh} | MaxProb: {cal_val_prob.max():.3f}"
        )
        print(f"        Best Params: {best_params}")

        tuning_logs.append({
            "scenario": scenario_name,
            "model_name": model_name,
            "cv_strategy": cv_label,
            "tuning_method": f"RandomizedSearchCV(n_iter={spec['n_iter']}, metric='pr_auc')",
            "calibration_comparison": cal_diag,
            "best_params": best_params,
            "decision_threshold": best_thresh,
            "fold_date_ranges": fold_ranges,
            "cv_summary": cv_summary,
            "cv_per_fold": per_fold,
            "val_2023_metrics": val_metrics,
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

        artifacts[(scenario_name, model_name)] = {
            "base_model": final_model,
            "calibrator": calibrator,
            "calibration_method": cal_name,
            "features": features,
            "threshold": best_thresh,
            "model_name": model_name,
            "scenario": scenario_name,
        }

    return tuning_logs, cv_rows_csv, artifacts


def evaluate_on_test_set(
    all_artifacts: dict, winner_key: tuple[str, str], test_df: pd.DataFrame
) -> list[dict]:
    """Evaluasi blind satu kali pada Test Set 2024-2025 SETELAH model pemenang terkunci."""
    y_test = test_df["fire"].values
    results = []

    for (scenario_name, model_name), art in all_artifacts.items():
        X_test = test_df[art["features"]]
        raw_test_prob = art["base_model"].predict_proba(X_test)[:, 1]
        cal_test_prob = art["calibrator"].transform(raw_test_prob)

        m = compute_classification_metrics(y_test, cal_test_prob, art["threshold"])
        feat_imp = extract_feature_importance(art["base_model"], art["features"])

        results.append({
            "model_name": model_name,
            "scenario": scenario_name,
            "calibration_method": art["calibration_method"],
            "features_used": art["features"],
            "decision_threshold": art["threshold"],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier_score": m["brier_score"],
            "false_positive_rate": m["false_positive_rate"],
            "max_calibrated_prob": round(float(cal_test_prob.max()), 4),
            "p99_calibrated_prob": round(float(np.percentile(cal_test_prob, 99)), 4),
            "confusion_matrix": m["confusion_matrix"],
            "feature_importance_pct": feat_imp,
            "is_active": (scenario_name, model_name) == winner_key,
        })

    return results


def main():
    print("Memuat dataset Train (2013-2022), Val (2023), dan Test (2024-2025)...")
    train_df = pd.read_parquet(DATA_DIR / "train_2013_2022.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val_2023.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_2024_2025.parquet")

    train_sorted, _, zone_col = prepare_sorted_train(train_df)
    cv_splits, fold_ranges = build_unique_date_splits(
        train_sorted["__norm_date__"].to_numpy(), n_splits=N_SPLITS
    )

    print("\nBatas Tanggal 5-Fold Unique-Date TimeSeriesSplit (Train 2013-2022):")
    for fr in fold_ranges:
        print(
            f"  Fold {fr['fold']}: Train [{fr['train_start']} s.d. {fr['train_end']}] ({fr['train_rows']:,} baris) "
            f"-> Val [{fr['val_start']} s.d. {fr['val_end']}] ({fr['val_rows']:,} baris)"
        )

    # 1. Training, CV, Tuning, & Validasi (2023) — Test Set belum disentuh sama sekali
    log_a, csv_a, art_a = train_and_validate_scenario(
        "Plan A (Pure Meteorology)", PLAN_A_FEATURES, train_sorted, val_df, zone_col, cv_splits, fold_ranges
    )
    log_b, csv_b, art_b = train_and_validate_scenario(
        "Plan B (Ablation + Spatial Density)", PLAN_B_FEATURES, train_sorted, val_df, zone_col, cv_splits, fold_ranges
    )

    all_tuning_logs = log_a + log_b
    all_cv_csv = csv_a + csv_b
    all_artifacts = {**art_a, **art_b}

    # 2. Seleksi Pemenang berbasis PR-AUC Validation 2023 (imbalanced alami) & CV PR-AUC
    winner_cv_log = max(
        all_tuning_logs,
        key=lambda log: (
            log["val_2023_metrics"]["pr_auc"],
            log["cv_summary"]["pr_auc_mean"],
            log["val_2023_metrics"]["f1_score"],
        ),
    )
    winner_key = (winner_cv_log["scenario"], winner_cv_log["model_name"])
    print(
        f"\n>>> PEMENANG TERPILIH (BERBASIS VAL 2023 PR-AUC + CV PR-AUC, SEBELUM TEST SET): "
        f"{winner_key[1]} [{winner_key[0]}] "
        f"(Val PR-AUC: {winner_cv_log['val_2023_metrics']['pr_auc']:.4f}, "
        f"CV PR-AUC: {winner_cv_log['cv_summary']['pr_auc_mean']:.4f}, "
        f"Val F1: {winner_cv_log['val_2023_metrics']['f1_score']:.4f})"
    )

    # 3. Evaluasi Final Blind satu kali pada Test Set 2024-2025
    all_results = evaluate_on_test_set(all_artifacts, winner_key, test_df)
    winner_rec = next(r for r in all_results if r["is_active"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_artifacts[winner_key], MODELS_DIR / "winner_model.joblib")

    pos_rate = test_df["fire"].mean() * 100.0
    metrics_payload = {
        "evaluation_dataset": f"Test Set 2024-2025 ({len(test_df):,} rows, natural imbalanced {pos_rate:.2f}% positive)",
        "calibration_method": f"{winner_rec['calibration_method']} selected via OOF Brier Score on Validation Set 2023",
        "selection_method": "Validation Set 2023 PR-AUC + 5-Fold Unique-Date TimeSeriesSplit CV PR-AUC (blind to Test Set)",
        "active_winner": {
            "model_name": winner_rec["model_name"],
            "scenario": winner_rec["scenario"],
            "calibration_method": winner_rec["calibration_method"],
            "accuracy": winner_rec["accuracy"],
            "f1_score": winner_rec["f1_score"],
            "recall": winner_rec["recall"],
            "pr_auc": winner_rec["pr_auc"],
            "roc_auc": winner_rec["roc_auc"],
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

    # Ringkasan 1: 5-Fold Unique-Date CV (Mean ± Std)
    print("\n" + "=" * 78)
    print(f"RINGKASAN {N_SPLITS}-FOLD UNIQUE-DATE CV (TRAIN 2013-2022, TRUE-SCALE FOLD DENSITY)")
    print("=" * 78)
    cv_table = pd.DataFrame([
        {
            "Skenario": "Plan A" if "Plan A" in log["scenario"] else "Plan B",
            "Model": log["model_name"],
            "Calib": log["calibration_comparison"]["selected"][:7],
            "PR-AUC (CV)": f"{log['cv_summary']['pr_auc_mean']:.4f} ± {log['cv_summary']['pr_auc_std']:.4f}",
            "ROC-AUC (CV)": f"{log['cv_summary']['roc_auc_mean']:.4f} ± {log['cv_summary']['roc_auc_std']:.4f}",
            "Val23 PR-AUC": log["val_2023_metrics"]["pr_auc"],
            "Val23 F1": log["val_2023_metrics"]["f1_score"],
        }
        for log in all_tuning_logs
    ])
    print(cv_table.to_string(index=False))

    # Ringkasan 2: Rincian Fold 1-5 Model Pemenang
    print("\n" + "=" * 78)
    print(f"RINCIAN FOLD 1-{N_SPLITS} MODEL PEMENANG: {winner_rec['model_name']} [{winner_rec['scenario']}]")
    print("=" * 78)
    print(pd.DataFrame(winner_cv_log["cv_per_fold"]).to_string(index=False))
    s = winner_cv_log["cv_summary"]
    print(
        f"Mean ± Std -> Acc: {s['accuracy_mean']*100:.2f}% ± {s['accuracy_std']*100:.2f}% | "
        f"Prec: {s['precision_mean']:.4f} ± {s['precision_std']:.4f} | "
        f"Rec: {s['recall_mean']:.4f} ± {s['recall_std']:.4f} | "
        f"F1: {s['f1_mean']:.4f} ± {s['f1_std']:.4f} | "
        f"PR-AUC: {s['pr_auc_mean']:.4f} ± {s['pr_auc_std']:.4f}"
    )

    # Ringkasan 3: Evaluasi Final Blind Test Set 2024-2025
    print("\n" + "=" * 78)
    print("RINGKASAN EVALUASI FINAL BLIND TEST SET (2024-2025 - IMBALANCED ALAMI)")
    print("=" * 78)
    summary_df = pd.DataFrame([
        {
            "Skenario": "Plan A" if "Plan A" in r["scenario"] else "Plan B",
            "Model": r["model_name"],
            "Thresh": r["decision_threshold"],
            "Acc (%)": round(r["accuracy"] * 100, 2),
            "Prec": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1_score"],
            "ROC-AUC": r["roc_auc"],
            "PR-AUC": r["pr_auc"],
            "Brier": r["brier_score"],
            "MaxP": r["max_calibrated_prob"],
            "Aktif": "YA" if r["is_active"] else "-",
        }
        for r in all_results
    ])
    print(summary_df.to_string(index=False))

    print(f"\nModel Pemenang Aktif : {winner_rec['model_name']} [{winner_rec['scenario']}]")
    print(f"Metode Kalibrasi     : {winner_rec['calibration_method']}")
    print(f"Decision Threshold   : {winner_rec['decision_threshold']} (Max Prob Test: {winner_rec['max_calibrated_prob']}, P99: {winner_rec['p99_calibrated_prob']})")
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