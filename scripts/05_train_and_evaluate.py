import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_utils import PlattLogitCalibrator, normalize_fire_rate_to_ref_area
from v3_features import PLAN_B_V3_PERSISTENCE, compute_stratified_metrics

DATA_DIR = REPO_ROOT / "data" / "processed" / "dataset"
MODELS_DIR = REPO_ROOT / "models"
N_SPLITS = 5

DATE_COL_CANDIDATES = ("date", "acq_date", "obs_date", "timestamp", "tanggal")
ZONE_COL_CANDIDATES = ("zone_id", "adm4_code", "adm4", "kecamatan_id")

# Fitur v2 bebas multikolinearitas ekstrem (menggantikan pasangan temp_7d_mean r=0.93
# dengan temp_anomaly_7d & vpd_anomaly_7d serta menambahkan indeks peluruhan hujan gambut api_30d_mm)
PLAN_A_V2_CANDIDATES = [
    "temp_max_c",
    "humidity_min_pct",
    "wind_speed_max_ms",
    "rain_mm",
    "vpd_kpa",
    "rain_7d_mm",
    "rain_30d_mm",
    "api_30d_mm",
    "vpd_7d_mean",
    "temp_anomaly_7d",
    "vpd_anomaly_7d",
    "dry_streak_days",
    "month_sin",
    "month_cos",
]

# Fitur spasial & musiman v2 terstandar luas referensi 500 km^2 (menghilangkan bias poligon raksasa area_km2
# dan kolinearitas 4 fitur riwayat api yang membalik arah SHAP hist_fire_density)
PLAN_B_SPATIAL_V2 = [
    "hist_fire_density",
    "zone_month_fire_rate_norm",
    "drought_exposure_norm",
    "log_area_km2",
]

SPATIAL_HISTORY_COLS = {
    "hist_fire_density",
    "hist_fire_day_rate",
    "zone_month_fire_rate",
    "zone_month_fire_rate_norm",
    "drought_exposure",
    "drought_exposure_norm",
}

SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def ensure_v2_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menjamin ketersediaan kolom turunan v2 apabila pengguna melatih pada Parquet yang dibuat
    sebelum pembaruan 04_build_ml_dataset.py.
    """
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


class FoldSpatialFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    Menghitung ulang seluruh fitur riwayat spasial & musiman terstandar luas HANYA dari data latih
    di setiap fold CV pada skala kalender tahunan penuh agar 100% bebas data leakage.
    """

    def __init__(
        self,
        feature_cols: list,
        zone_col: str = "__zone_key__",
        date_col: str = "__date_key__",
        hotspot_col: str = "__hotspot_count__",
        area_col: str = "__area_km2__",
        train_origin_date: str = "2013-01-01",
    ):
        self.feature_cols = feature_cols
        self.zone_col = zone_col
        self.date_col = date_col
        self.hotspot_col = hotspot_col
        self.area_col = area_col
        self.train_origin_date = train_origin_date

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float)
        hs_arr = (
            np.nan_to_num(X[self.hotspot_col].to_numpy(dtype=float), nan=0.0)
            if self.hotspot_col in X.columns
            else y_arr
        )
        raw_area_col = self.area_col if self.area_col in X.columns else "area_km2"
        area_arr = np.maximum(np.nan_to_num(X[raw_area_col].to_numpy(dtype=float), nan=1.0), 1.0)

        dates = pd.to_datetime(X[self.date_col])
        origin = min(pd.Timestamp(self.train_origin_date), dates.min())
        span_days = max((dates.max() - origin).days + 1, 180)
        n_years = max(span_days / 365.25, 0.5)

        months = dates.dt.month.to_numpy()
        tmp = pd.DataFrame({
            "zone": X[self.zone_col].values,
            "month": months,
            "area": area_arr,
            "hotspots": hs_arr,
            "fire_days": y_arr,
        })

        stats = tmp.groupby("zone", sort=False).agg(
            hotspot_sum=("hotspots", "sum"),
            fire_day_sum=("fire_days", "sum"),
            area_km2=("area", "first"),
        )
        safe_area = np.maximum(stats["area_km2"], 1.0)
        stats["density"] = (stats["hotspot_sum"] / n_years) / safe_area
        stats["day_rate"] = (stats["fire_day_sum"] / n_years) / safe_area

        self.zone_density_map_ = stats["density"].to_dict()
        self.zone_day_rate_map_ = stats["day_rate"].to_dict()
        self.zone_area_map_ = safe_area.to_dict()

        n_zones = max(len(stats), 1)
        self.global_prior_ = float(y_arr.sum()) / max(n_zones * span_days, 1.0)
        days_per_month_fold = 30.4375 * n_years
        smooth_w = 10.0

        pos_tmp = tmp[tmp["fire_days"] > 0]
        zm_counts = pos_tmp.groupby(["zone", "month"])["fire_days"].sum().to_dict()

        self.zm_rate_map_ = {}
        self.zm_rate_norm_map_ = {}
        for z in stats.index:
            z_area = float(self.zone_area_map_.get(z, 500.0))
            for m in range(1, 13):
                c = float(zm_counts.get((z, m), 0.0))
                raw_rate = (c + smooth_w * self.global_prior_) / (days_per_month_fold + smooth_w)
                self.zm_rate_map_[(z, m)] = raw_rate
                self.zm_rate_norm_map_[(z, m)] = normalize_fire_rate_to_ref_area(raw_rate, z_area)

        self.default_zm_rate_ = self.global_prior_
        self.default_zm_rate_norm_ = normalize_fire_rate_to_ref_area(self.global_prior_, 500.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X[self.feature_cols].copy()
        zones = X[self.zone_col]
        dens = zones.map(self.zone_density_map_).fillna(0.0).to_numpy(dtype=float)
        months = pd.to_datetime(X[self.date_col]).dt.month
        keys = list(zip(zones.values, months.values))

        if "hist_fire_density" in self.feature_cols:
            X_out["hist_fire_density"] = dens
        if "hist_fire_day_rate" in self.feature_cols:
            X_out["hist_fire_day_rate"] = (
                zones.map(self.zone_day_rate_map_).fillna(0.0).to_numpy(dtype=float)
            )
        if "zone_month_fire_rate" in self.feature_cols:
            X_out["zone_month_fire_rate"] = np.array(
                [self.zm_rate_map_.get(k, self.default_zm_rate_) for k in keys], dtype=float
            )

        zm_norm = np.array(
            [self.zm_rate_norm_map_.get(k, self.default_zm_rate_norm_) for k in keys], dtype=float
        )
        if "zone_month_fire_rate_norm" in self.feature_cols:
            X_out["zone_month_fire_rate_norm"] = zm_norm
        if "drought_exposure" in self.feature_cols and "vpd_7d_mean" in X_out.columns:
            X_out["drought_exposure"] = X_out["vpd_7d_mean"].to_numpy(dtype=float) * dens
        if "drought_exposure_norm" in self.feature_cols and "vpd_7d_mean" in X_out.columns:
            X_out["drought_exposure_norm"] = X_out["vpd_7d_mean"].to_numpy(dtype=float) * zm_norm

        return X_out


def detect_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def prepare_sorted_train(train_df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    date_col = detect_column(train_df, DATE_COL_CANDIDATES)
    if date_col is None:
        raise ValueError(f"Kolom tanggal tidak ditemukan. Tersedia: {train_df.columns.tolist()}")

    zone_col = detect_column(train_df, ZONE_COL_CANDIDATES) or "area_km2"
    print(f"[INFO] Kolom temporal: '{date_col}' | Kolom identitas zona: '{zone_col}'")

    sorted_df = train_df.copy()
    sorted_df["__norm_date__"] = pd.to_datetime(sorted_df[date_col]).dt.normalize()
    sorted_df = sorted_df.sort_values(["__norm_date__", zone_col]).reset_index(drop=True)
    return sorted_df, date_col, zone_col


def build_unique_date_splits(
    norm_dates: np.ndarray, n_splits: int = N_SPLITS
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict]]:
    unique_dates = np.sort(np.unique(norm_dates))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    splits, fold_ranges = [], []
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
    specs = {
        "LightGBM": {
            "estimator": lgb.LGBMClassifier(
                subsample_for_bin=80000,
                subsample_freq=1,
                importance_type="gain",
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            "param_distributions": {
                "n_estimators": [300, 450, 600, 750],
                "learning_rate": [0.02, 0.03, 0.05, 0.07],
                "num_leaves": [23, 31, 47],
                "max_depth": [6, 8, 12, -1],
                "min_child_samples": [40, 70, 100, 150],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.70, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 0.5, 1.0],
                "reg_lambda": [0.5, 1.5, 3.0, 5.0],
            },
            "n_iter": 20,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                max_samples=45000,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            ),
            "param_distributions": {
                "n_estimators": [120, 160, 200],
                "max_depth": [10, 12, 14],
                "min_samples_leaf": [20, 35, 50],
            },
            "n_iter": 6,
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

    try:
        from xgboost import XGBClassifier

        specs["XGBoost"] = {
            "estimator": XGBClassifier(
                eval_metric="logloss",
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            ),
            "param_distributions": {
                "n_estimators": [300, 450, 600],
                "learning_rate": [0.02, 0.04, 0.06],
                "max_depth": [5, 7, 9],
                "min_child_weight": [10, 30, 60],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.70, 0.85, 1.0],
                "reg_lambda": [1.0, 3.0, 5.0],
            },
            "n_iter": 12,
        }
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier

        specs["CatBoost"] = {
            "estimator": CatBoostClassifier(
                loss_function="Logloss",
                random_seed=42,
                thread_count=-1,
                verbose=0,
                allow_writing_files=False,
            ),
            "param_distributions": {
                "iterations": [400, 600, 800],
                "learning_rate": [0.03, 0.05, 0.08],
                "depth": [5, 6, 8],
                "l2_leaf_reg": [3.0, 6.0, 10.0],
            },
            "n_iter": 8,
        }
    except ImportError:
        pass

    return specs


def collect_multi_regime_calibration_pool(
    cv_template,
    X_train_cv: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
    raw_val_2023_prob: np.ndarray,
    y_val_2023: np.ndarray,
    recent_folds: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mengumpulkan prediksi Out-of-Fold (OOF) dari beberapa fold terakhir Train (mencakup rezim
    iklim normal, El Nino moderat 2019, dan La Nina 2020-2022) digabung dengan Val 2023 (El Nino kuat).
    Mencegah bias over-prediction akibat fitting kalibrasi hanya pada puncak El Nino 2023,
    serta tetap 100% blind terhadap Test Set 2024-2025.
    """
    oof_probs_list, oof_y_list = [], []
    selected_splits = cv_splits[-recent_folds:] if len(cv_splits) >= recent_folds else cv_splits

    for tr_idx, va_idx in selected_splits:
        fold_est = clone(cv_template)
        fold_est.fit(X_train_cv.iloc[tr_idx], y_train[tr_idx])
        fold_prob = fold_est.predict_proba(X_train_cv.iloc[va_idx])[:, 1]
        oof_probs_list.append(fold_prob)
        oof_y_list.append(y_train[va_idx])

    oof_probs_list.append(raw_val_2023_prob)
    oof_y_list.append(y_val_2023)

    return np.concatenate(oof_probs_list), np.concatenate(oof_y_list)


def fit_best_calibrator(raw_prob_pool: np.ndarray, y_pool: np.ndarray) -> tuple[object, str, dict]:
    tscv = TimeSeriesSplit(n_splits=5)
    oof_sig = np.zeros_like(raw_prob_pool, dtype=float)
    oof_iso = np.zeros_like(raw_prob_pool, dtype=float)
    eval_mask = np.zeros(len(y_pool), dtype=bool)

    for tr_idx, va_idx in tscv.split(raw_prob_pool):
        if len(np.unique(y_pool[tr_idx])) < 2:
            continue
        sig = PlattLogitCalibrator().fit(raw_prob_pool[tr_idx], y_pool[tr_idx])
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw_prob_pool[tr_idx], y_pool[tr_idx]
        )
        oof_sig[va_idx] = sig.transform(raw_prob_pool[va_idx])
        oof_iso[va_idx] = iso.transform(raw_prob_pool[va_idx])
        eval_mask[va_idx] = True

    if eval_mask.sum() > 0:
        brier_sig = float(brier_score_loss(y_pool[eval_mask], oof_sig[eval_mask]))
        brier_iso = float(brier_score_loss(y_pool[eval_mask], oof_iso[eval_mask]))
    else:
        sig_full = PlattLogitCalibrator().fit(raw_prob_pool, y_pool)
        iso_full = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_prob_pool, y_pool)
        brier_sig = float(brier_score_loss(y_pool, sig_full.transform(raw_prob_pool)))
        brier_iso = float(brier_score_loss(y_pool, iso_full.transform(raw_prob_pool)))

    if brier_sig <= brier_iso + 1e-4:
        calibrator = PlattLogitCalibrator().fit(raw_prob_pool, y_pool)
        cal_name = "PlattLogitSigmoid"
    else:
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw_prob_pool, y_pool
        )
        cal_name = "IsotonicRegression"

    return calibrator, cal_name, {
        "selected": cal_name,
        "calibration_pool_rows": int(len(y_pool)),
        "calibration_pool_pos_rate": round(float(np.mean(y_pool)), 5),
        "oof_brier_sigmoid": round(brier_sig, 5),
        "oof_brier_isotonic": round(brier_iso, 5),
    }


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


def _raw_feature_importance(model, n_features: int) -> np.ndarray:
    if isinstance(model, VotingClassifier) and hasattr(model, "estimators_"):
        normed = []
        for sub in model.estimators_:
            r = _raw_feature_importance(sub, n_features)
            tot = r.sum()
            normed.append(r / tot if tot > 0 else np.zeros(n_features, dtype=float))
        return np.mean(normed, axis=0) if normed else np.ones(n_features, dtype=float)
    if hasattr(model, "booster_"):
        return np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    if hasattr(model, "get_feature_importance"):
        return np.asarray(model.get_feature_importance(), dtype=float)
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    if isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
        return np.abs(model.named_steps["clf"].coef_[0])
    return np.ones(n_features, dtype=float)


def extract_feature_importance(model, feature_names: list) -> dict:
    """
    Mengekstrak kontribusi fitur berbasis Information Gain (GBDT), Gini Decrease (RF),
    |koefisien terstandar| (LR), atau rata-rata ternormalisasi untuk Soft-Voting Ensemble.
    """
    raw = _raw_feature_importance(model, len(feature_names))
    total = raw.sum()
    pct = (raw / total * 100.0) if total > 0 else np.zeros_like(raw)
    pairs = sorted(zip(feature_names, pct), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 2) for k, v in pairs}


def find_best_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """
    Mengoptimalkan F1.5-Score dengan batas aman False Positive Rate <= 16% agar sensitivitas
    deteksi dini tetap tinggi tanpa membanjiri alarm palsu.
    """
    best_t = 0.22
    best_score = -1.0
    neg_mask = y_val == 0
    n_neg = int(neg_mask.sum())

    for t in np.arange(0.12, 0.55, 0.01):
        preds = (val_probs >= t).astype(int)
        fpr = float(preds[neg_mask].sum()) / n_neg if n_neg > 0 else 0.0
        if fpr > 0.16:
            continue
        f15 = fbeta_score(y_val, preds, beta=1.5, zero_division=0)
        if f15 > best_score:
            best_score = f15
            best_t = float(round(t, 2))

    if best_score < 0:
        for t in np.arange(0.15, 0.55, 0.02):
            preds = (val_probs >= t).astype(int)
            f15 = fbeta_score(y_val, preds, beta=1.5, zero_division=0)
            if f15 > best_score:
                best_score = f15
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
        "f1_5_score": round(float(fbeta_score(y_true, preds, beta=1.5, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def extract_cv_breakdown(cv_res: dict, best_idx: int, n_splits: int) -> tuple[list, dict]:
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
    uses_spatial = bool(SPATIAL_HISTORY_COLS.intersection(features))
    cv_label = (
        f"UniqueDateTimeSeriesSplit(k={N_SPLITS}) + LeakFree AreaNormalized FoldSpatialFeaturesTransformer"
        if uses_spatial
        else f"UniqueDateTimeSeriesSplit(k={N_SPLITS})"
    )

    print(f"\n{'=' * 78}")
    print(f"MELATIH & VALIDASI {scenario_name} ({len(features)} Fitur)")
    print(f"Strategi CV: {cv_label}")
    print(f"{'=' * 78}")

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
    else:
        X_train_cv = X_train_prod

    val_sorted = val_df.sort_values("date").reset_index(drop=True) if "date" in val_df.columns else val_df
    X_val = val_sorted[features]
    y_val = val_sorted["fire"].values

    tuning_logs, cv_rows_csv, artifacts = [], [], {}

    for model_name, spec in build_candidate_specs().items():
        print(f"  [1/2] {N_SPLITS}-Fold CV & Tuning {model_name} ({spec['n_iter']} iter)...", flush=True)

        if uses_spatial:
            cv_estimator = Pipeline([
                (
                    "spatial",
                    FoldSpatialFeaturesTransformer(
                        feature_cols=features,
                        zone_col="__zone_key__",
                        date_col="__date_key__",
                        hotspot_col="__hotspot_count__",
                        area_col="__area_km2__",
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
        best_idx = int(np.argmax(cv_res["mean_test_pr_auc"]))
        best_params = clean_params(strip_param_prefix(cv_res["params"][best_idx], param_prefix))
        per_fold, cv_summary = extract_cv_breakdown(cv_res, best_idx, N_SPLITS)

        final_model = clone(spec["estimator"]).set_params(**best_params)
        final_model.fit(X_train_prod, y_train)

        raw_val_prob = final_model.predict_proba(X_val)[:, 1]

        # P2: Kalibrasi multi-rezim iklim (OOF 3 fold terakhir Train 2018-2022 + Val 2023)
        # agar probabilitas akurat di tahun normal, La Nina, maupun El Nino.
        if uses_spatial:
            tuned_cv_template = Pipeline([
                (
                    "spatial",
                    FoldSpatialFeaturesTransformer(
                        feature_cols=features,
                        zone_col="__zone_key__",
                        date_col="__date_key__",
                        hotspot_col="__hotspot_count__",
                        area_col="__area_km2__",
                    ),
                ),
                ("model", clone(spec["estimator"]).set_params(**best_params)),
            ])
        else:
            tuned_cv_template = clone(spec["estimator"]).set_params(**best_params)

        cal_probs_pool, cal_y_pool = collect_multi_regime_calibration_pool(
            tuned_cv_template,
            X_train_cv,
            y_train,
            cv_splits,
            raw_val_prob,
            y_val,
            recent_folds=3,
        )
        calibrator, cal_name, cal_diag = fit_best_calibrator(cal_probs_pool, cal_y_pool)

        cal_pool_transformed = calibrator.transform(cal_probs_pool)
        best_thresh = find_best_threshold(cal_y_pool, cal_pool_transformed)

        cal_val_prob = calibrator.transform(raw_val_prob)
        val_metrics = compute_classification_metrics(y_val, cal_val_prob, best_thresh)

        print(
            f"  [2/2] Selesai! CV PR-AUC: {cv_summary['pr_auc_mean']:.4f} ± {cv_summary['pr_auc_std']:.4f} | "
            f"CV ROC-AUC: {cv_summary['roc_auc_mean']:.4f} | Calib(Multi-Regime): {cal_name} "
            f"(Sig={cal_diag['oof_brier_sigmoid']:.4f} vs Iso={cal_diag['oof_brier_isotonic']:.4f})"
        )
        print(
            f"        Val 2023 -> Acc: {val_metrics['accuracy']*100:.2f}%, Prec: {val_metrics['precision']:.4f}, "
            f"Rec: {val_metrics['recall']:.4f}, F1: {val_metrics['f1_score']:.4f}, "
            f"PR-AUC: {val_metrics['pr_auc']:.4f}, Thresh(F1.5): {best_thresh}"
        )
        print(f"        Best Params: {best_params}")

        tuning_logs.append({
            "scenario": scenario_name,
            "model_name": model_name,
            "cv_strategy": cv_label,
            "tuning_method": f"RandomizedSearchCV(n_iter={spec['n_iter']}, metric='pr_auc')",
            "threshold_objective": "F1.5-Score with FPR <= 0.16 guardrail on Multi-Regime OOF + Val 2023",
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
                **{k: fold_row[k] for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc")},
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

    # Bangun & uji Soft-Voting Ensemble dari 2-3 model berbasis pohon terbaik di skenario ini
    tree_logs = sorted(
        [l for l in tuning_logs if l["model_name"] != "Logistic Regression"],
        key=lambda l: l["cv_summary"]["pr_auc_mean"],
        reverse=True,
    )
    top_members = tree_logs[:3] if len(tree_logs) >= 2 else tuning_logs[:2]
    if len(top_members) >= 2:
        member_names = [m["model_name"] for m in top_members]
        ens_name = f"Soft-Voting Ensemble ({' + '.join(member_names)})"
        print(f"  [1/2] {N_SPLITS}-Fold CV {ens_name}...", flush=True)

        def _make_voting():
            return VotingClassifier(
                estimators=[
                    (
                        m["model_name"].lower().replace(" ", "_"),
                        clone(artifacts[(scenario_name, m["model_name"])]["base_model"]),
                    )
                    for m in top_members
                ],
                voting="soft",
            )

        if uses_spatial:
            ens_cv_template = Pipeline([
                (
                    "spatial",
                    FoldSpatialFeaturesTransformer(
                        feature_cols=features,
                        zone_col="__zone_key__",
                        date_col="__date_key__",
                        hotspot_col="__hotspot_count__",
                        area_col="__area_km2__",
                    ),
                ),
                ("model", _make_voting()),
            ])
        else:
            ens_cv_template = _make_voting()

        ens_fold_rows = []
        for f_idx, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
            est = clone(ens_cv_template)
            est.fit(X_train_cv.iloc[tr_idx], y_train[tr_idx])
            p_va = est.predict_proba(X_train_cv.iloc[va_idx])[:, 1]
            fm = compute_classification_metrics(y_train[va_idx], p_va, 0.5)
            ens_fold_rows.append({
                "fold": f_idx,
                "accuracy": fm["accuracy"],
                "precision": fm["precision"],
                "recall": fm["recall"],
                "f1_score": fm["f1_score"],
                "roc_auc": fm["roc_auc"],
                "pr_auc": fm["pr_auc"],
            })

        ens_cv_summary = {}
        for m_key, out_prefix in [
            ("accuracy", "accuracy"),
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1_score", "f1"),
            ("roc_auc", "roc_auc"),
            ("pr_auc", "pr_auc"),
        ]:
            vals = [r[m_key] for r in ens_fold_rows]
            ens_cv_summary[f"{out_prefix}_mean"] = round(float(np.mean(vals)), 4)
            ens_cv_summary[f"{out_prefix}_std"] = round(float(np.std(vals)), 4)

        ens_final = _make_voting()
        ens_final.fit(X_train_prod, y_train)
        raw_val_ens = ens_final.predict_proba(X_val)[:, 1]
        cal_probs_pool, cal_y_pool = collect_multi_regime_calibration_pool(
            ens_cv_template,
            X_train_cv,
            y_train,
            cv_splits,
            raw_val_ens,
            y_val,
            recent_folds=3,
        )
        calibrator, cal_name, cal_diag = fit_best_calibrator(cal_probs_pool, cal_y_pool)
        best_thresh = find_best_threshold(cal_y_pool, calibrator.transform(cal_probs_pool))
        val_metrics = compute_classification_metrics(y_val, calibrator.transform(raw_val_ens), best_thresh)

        print(
            f"  [2/2] Selesai! CV PR-AUC: {ens_cv_summary['pr_auc_mean']:.4f} ± {ens_cv_summary['pr_auc_std']:.4f} | "
            f"Val PR-AUC: {val_metrics['pr_auc']:.4f} | Val F1.5: {val_metrics['f1_5_score']:.4f} | Thresh: {best_thresh}"
        )

        tuning_logs.append({
            "scenario": scenario_name,
            "model_name": ens_name,
            "cv_strategy": cv_label,
            "tuning_method": f"SoftVotingClassifier({', '.join(member_names)})",
            "threshold_objective": "F1.5-Score with FPR <= 0.16 guardrail on Multi-Regime OOF + Val 2023",
            "calibration_comparison": cal_diag,
            "best_params": {"members": member_names, "voting": "soft"},
            "decision_threshold": best_thresh,
            "fold_date_ranges": fold_ranges,
            "cv_summary": ens_cv_summary,
            "cv_per_fold": ens_fold_rows,
            "val_2023_metrics": val_metrics,
        })
        for fold_row in ens_fold_rows:
            cv_rows_csv.append({
                "scenario": scenario_name,
                "model_name": ens_name,
                "cv_strategy": cv_label,
                "fold": f"Fold {fold_row['fold']}",
                **{k: fold_row[k] for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc")},
            })
        cv_rows_csv.append({
            "scenario": scenario_name,
            "model_name": ens_name,
            "cv_strategy": cv_label,
            "fold": "Mean ± Std",
            "accuracy": f"{ens_cv_summary['accuracy_mean']:.4f} ± {ens_cv_summary['accuracy_std']:.4f}",
            "precision": f"{ens_cv_summary['precision_mean']:.4f} ± {ens_cv_summary['precision_std']:.4f}",
            "recall": f"{ens_cv_summary['recall_mean']:.4f} ± {ens_cv_summary['recall_std']:.4f}",
            "f1_score": f"{ens_cv_summary['f1_mean']:.4f} ± {ens_cv_summary['f1_std']:.4f}",
            "roc_auc": f"{ens_cv_summary['roc_auc_mean']:.4f} ± {ens_cv_summary['roc_auc_std']:.4f}",
            "pr_auc": f"{ens_cv_summary['pr_auc_mean']:.4f} ± {ens_cv_summary['pr_auc_std']:.4f}",
        })
        artifacts[(scenario_name, ens_name)] = {
            "base_model": ens_final,
            "calibrator": calibrator,
            "calibration_method": cal_name,
            "features": features,
            "threshold": best_thresh,
            "model_name": ens_name,
            "scenario": scenario_name,
        }

    return tuning_logs, cv_rows_csv, artifacts


def evaluate_on_test_set(
    all_artifacts: dict, winner_key: tuple[str, str], test_df: pd.DataFrame
) -> tuple[list[dict], np.ndarray]:
    y_test = test_df["fire"].values
    results = []
    winner_cal_probs = None

    for (scenario_name, model_name), art in all_artifacts.items():
        X_test = test_df[art["features"]]
        raw_test_prob = art["base_model"].predict_proba(X_test)[:, 1]
        cal_test_prob = art["calibrator"].transform(raw_test_prob)

        m = compute_classification_metrics(y_test, cal_test_prob, art["threshold"])
        feat_imp = extract_feature_importance(art["base_model"], art["features"])
        is_winner = (scenario_name, model_name) == winner_key
        if is_winner:
            winner_cal_probs = cal_test_prob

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
            "f1_5_score": m["f1_5_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier_score": m["brier_score"],
            "false_positive_rate": m["false_positive_rate"],
            "max_calibrated_prob": round(float(cal_test_prob.max()), 4),
            "p99_calibrated_prob": round(float(np.percentile(cal_test_prob, 99)), 4),
            "confusion_matrix": m["confusion_matrix"],
            "feature_importance_pct": feat_imp,
            "is_active": is_winner,
        })

    return results, winner_cal_probs


def _check_extra_runtime_deps(model) -> list[str]:
    found = set()
    stack = [model]
    while stack:
        cur = stack.pop()
        mod = type(cur).__module__.split(".")[0]
        if mod in {"xgboost", "catboost"}:
            found.add(mod)
        if hasattr(cur, "estimators_"):
            stack.extend(cur.estimators_)
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description="Pelatihan, kalibrasi multi-rezim, & evaluasi stratified model Karhutla.")
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Tetap timpa models/winner_model.joblib meskipun Test PR-AUC lebih rendah dari baseline sebelumnya.",
    )
    args = parser.parse_args()

    print("Memuat dataset Train (2013-2022), Val (2023), dan Test (2024-2025)...")
    train_df = ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "train_2013_2022.parquet"))
    val_df = ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "val_2023.parquet"))
    test_df = ensure_v2_derived_columns(pd.read_parquet(DATA_DIR / "test_2024_2025.parquet"))

    plan_a_features = [c for c in PLAN_A_V2_CANDIDATES if c in train_df.columns]
    v3_pers_cols = [c for c in PLAN_B_V3_PERSISTENCE if c in train_df.columns]
    plan_b_features = (
        plan_a_features
        + [c for c in PLAN_B_SPATIAL_V2 if c in train_df.columns]
        + v3_pers_cols
    )
    plan_b_label = (
        "Plan B (Peat-Drought + Area-Normalized Spatial + Fire Persistence v3)"
        if v3_pers_cols
        else "Plan B (Peat-Drought + Area-Normalized Spatial & Seasonality)"
    )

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

    log_a, csv_a, art_a = train_and_validate_scenario(
        "Plan A (Peat-Drought Meteorology)",
        plan_a_features,
        train_sorted,
        val_df,
        zone_col,
        cv_splits,
        fold_ranges,
    )
    log_b, csv_b, art_b = train_and_validate_scenario(
        plan_b_label,
        plan_b_features,
        train_sorted,
        val_df,
        zone_col,
        cv_splits,
        fold_ranges,
    )

    all_tuning_logs = log_a + log_b
    all_cv_csv = csv_a + csv_b
    all_artifacts = {**art_a, **art_b}

    winner_cv_log = max(
        all_tuning_logs,
        key=lambda log: (
            round(
                0.5 * log["val_2023_metrics"]["pr_auc"] + 0.5 * log["cv_summary"]["pr_auc_mean"],
                4,
            ),
            log["val_2023_metrics"]["f1_5_score"],
        ),
    )
    winner_key = (winner_cv_log["scenario"], winner_cv_log["model_name"])
    print(
        f"\n>>> PEMENANG TERPILIH (BERBASIS BALANCED CV + VAL 2023 PR-AUC, SEBELUM TEST SET): "
        f"{winner_key[1]} [{winner_key[0]}] "
        f"(Val PR-AUC: {winner_cv_log['val_2023_metrics']['pr_auc']:.4f}, "
        f"CV PR-AUC: {winner_cv_log['cv_summary']['pr_auc_mean']:.4f}, "
        f"Val F1.5: {winner_cv_log['val_2023_metrics']['f1_5_score']:.4f})"
    )

    all_results, winner_cal_probs = evaluate_on_test_set(all_artifacts, winner_key, test_df)
    winner_rec = next(r for r in all_results if r["is_active"])
    stratified_eval = compute_stratified_metrics(
        test_df, winner_cal_probs, winner_rec["decision_threshold"], compute_classification_metrics
    )

    # Guardrail promosi: jangan menimpa model produksi jika Test PR-AUC turun > 0.002 dari baseline aktif
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    prev_pr_auc = None
    metrics_path = MODELS_DIR / "model_metrics.json"
    if metrics_path.exists():
        try:
            prev_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            prev_pr_auc = float(prev_payload.get("active_winner", {}).get("pr_auc"))
        except Exception:
            prev_pr_auc = None

    should_promote = (
        args.force_promote
        or prev_pr_auc is None
        or float(winner_rec["pr_auc"]) >= prev_pr_auc - 0.002
    )
    if should_promote:
        joblib.dump(all_artifacts[winner_key], MODELS_DIR / "winner_model.joblib")
        print(
            f"[PROMOSI OK] models/winner_model.joblib diperbarui "
            f"(Test PR-AUC: {winner_rec['pr_auc']:.4f}"
            + (f" vs baseline {prev_pr_auc:.4f})" if prev_pr_auc is not None else ")")
        )
    else:
        cand_path = MODELS_DIR / "candidate_winner_model.joblib"
        joblib.dump(all_artifacts[winner_key], cand_path)
        print(
            f"[GUARDRAIL PROMOSI] Test PR-AUC ({winner_rec['pr_auc']:.4f}) lebih rendah dari baseline "
            f"({prev_pr_auc:.4f}); winner_model.joblib lama DIPERTAHANKAN. Kandidat disimpan ke {cand_path}."
        )

    extra_deps = _check_extra_runtime_deps(all_artifacts[winner_key]["base_model"])
    if extra_deps:
        print(
            f"[PERHATIAN DEPENDENSI] Model pemenang memakai paket {extra_deps}; "
            "pastikan versinya dikunci di requirements.txt sebelum push agar cron GitHub Actions kompatibel!"
        )

    pos_rate = test_df["fire"].mean() * 100.0
    metrics_payload = {
        "evaluation_dataset": f"Test Set 2024-2025 ({len(test_df):,} rows, natural imbalanced {pos_rate:.2f}% positive)",
        "calibration_method": (
            f"{winner_rec['calibration_method']} selected via Multi-Regime OOF Brier Score "
            f"(2018-2022 La Nina/Normal/El Nino + 2023 Strong El Nino)"
        ),
        "selection_method": "Balanced 5-Fold Unique-Date TimeSeriesSplit CV PR-AUC + Val 2023 PR-AUC (blind to Test Set)",
        "feature_importance_method": "Information Gain (%) for GBDT / Gini Impurity (%) for RF / Standardized |Coef| (%) for LR",
        "active_winner": {
            "model_name": winner_rec["model_name"],
            "scenario": winner_rec["scenario"],
            "calibration_method": winner_rec["calibration_method"],
            "accuracy": winner_rec["accuracy"],
            "precision": winner_rec["precision"],
            "recall": winner_rec["recall"],
            "f1_score": winner_rec["f1_score"],
            "f1_5_score": winner_rec["f1_5_score"],
            "pr_auc": winner_rec["pr_auc"],
            "roc_auc": winner_rec["roc_auc"],
            "decision_threshold": winner_rec["decision_threshold"],
        },
        "stratified_evaluation": stratified_eval,
        "models": all_results,
    }
    if should_promote:
        metrics_path.write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        (MODELS_DIR / "candidate_model_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    (MODELS_DIR / "cv_tuning_report.json").write_text(
        json.dumps(all_tuning_logs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    cv_df = pd.DataFrame(all_cv_csv)
    cv_path = MODELS_DIR / "cv_5fold_summary.csv"
    try:
        cv_df.to_csv(cv_path, sep=",", index=False, encoding="utf-8")
    except PermissionError:
        fallback_path = MODELS_DIR / "cv_5fold_summary_backup.csv"
        cv_df.to_csv(fallback_path, sep=",", index=False, encoding="utf-8")
        print(f"[WARNING] {cv_path} terkunci (tutup Excel). Hasil disimpan ke: {fallback_path}")

    print("\n" + "=" * 92)
    print("RINGKASAN EVALUASI FINAL BLIND TEST SET (2024-2025 - IMBALANCED ALAMI)")
    print("=" * 92)
    summary_df = pd.DataFrame([
        {
            "Skenario": "Plan A" if "Plan A" in r["scenario"] else "Plan B",
            "Model": r["model_name"],
            "Thresh": r["decision_threshold"],
            "Acc (%)": round(r["accuracy"] * 100, 2),
            "Prec": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1_score"],
            "F1.5": r["f1_5_score"],
            "ROC-AUC": r["roc_auc"],
            "PR-AUC": r["pr_auc"],
            "Brier": r["brier_score"],
            "Aktif": "YA" if r["is_active"] else "-",
        }
        for r in all_results
    ])
    print(summary_df.to_string(index=False))

    print("\nEVALUASI STRATIFIED MODEL PEMENANG — PER TAHUN (2024 vs 2025):")
    if stratified_eval["by_year"]:
        yr_df = pd.DataFrame([{"Tahun": k, **v} for k, v in stratified_eval["by_year"].items()])
        print(yr_df[["Tahun", "samples", "positive_rate_pct", "precision", "recall", "f1_5_score", "pr_auc", "roc_auc", "brier_score"]].to_string(index=False))

    print("\nEVALUASI STRATIFIED MODEL PEMENANG — PER GUGUS PULAU:")
    if stratified_eval["by_island"]:
        isl_df = pd.DataFrame([{"Pulau": k, **v} for k, v in stratified_eval["by_island"].items()])
        print(isl_df[["Pulau", "samples", "positive_rate_pct", "precision", "recall", "f1_5_score", "pr_auc", "roc_auc", "brier_score"]].to_string(index=False))

    print(f"\nModel Pemenang Aktif : {winner_rec['model_name']} [{winner_rec['scenario']}]")
    print(f"Metode Kalibrasi     : {winner_rec['calibration_method']} (Multi-Regime 2018-2023)")
    print(
        f"Decision Threshold   : {winner_rec['decision_threshold']} "
        f"(Max Prob Test: {winner_rec['max_calibrated_prob']}, P99: {winner_rec['p99_calibrated_prob']})"
    )
    print("Top Feature Importance (Information Gain %) Model Pemenang:")
    for feat, pct in list(winner_rec["feature_importance_pct"].items())[:10]:
        print(f"  - {feat:<26}: {pct:.2f}%")


if __name__ == "__main__":
    main()