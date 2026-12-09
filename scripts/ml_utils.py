import re
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

# Pemetaan kabupaten pemekaran Papua (GADM 4.1 -> 38 Provinsi)
PAPUA_SELATAN_KABS = {"merauke", "bovendigoel", "mappi", "asmat"}
PAPUA_TENGAH_KABS = {
    "nabire", "puncakjaya", "paniai", "mimika", "puncak", "dogiyai", "intanjaya", "deiyai"
}
PAPUA_PEGUNUNGAN_KABS = {
    "jayawijaya", "pegununganbintang", "yahukimo", "tolikara",
    "mamberamotengah", "yalimo", "lannyjaya", "nduga"
}
PAPUA_BARAT_DAYA_KABS = {
    "sorong", "sorongselatan", "rajaampat", "tambrauw", "maybrat", "kotasorong"
}

PROV_NAME_FIX = {
    "jakartaraya": "DKI Jakarta",
    "yogyakarta": "DI Yogyakarta",
    "bangkabelitung": "Kepulauan Bangka Belitung",
}


def norm_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"^(kabupaten|kab\.?|kota|kecamatan|kec\.?|distrik)\s+", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def map_38_provinces(row) -> str:
    p_raw = str(row["NAME_1"]).strip()
    p_norm = norm_text(p_raw)
    k_norm = norm_text(str(row["NAME_2"]))

    if p_norm in PROV_NAME_FIX:
        return PROV_NAME_FIX[p_norm]

    if p_norm == "papua":
        if k_norm in PAPUA_SELATAN_KABS:
            return "Papua Selatan"
        if k_norm in PAPUA_TENGAH_KABS:
            return "Papua Tengah"
        if k_norm in PAPUA_PEGUNUNGAN_KABS:
            return "Papua Pegunungan"
        return "Papua"

    if p_norm == "papuabarat":
        if k_norm in PAPUA_BARAT_DAYA_KABS:
            return "Papua Barat Daya"
        return "Papua Barat"

    return p_raw


class PlattLogitCalibrator(BaseEstimator):
    """Platt Scaling (Sigmoid Calibration) pada ruang log-odds (logit)."""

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


def compute_vpd_kpa(temp_max_c: float, humidity_min_pct: float) -> float:
    """Rumus Magnus-Tetens konsisten antara training NASA POWER dan live BMKG."""
    es = 0.6108 * np.exp((17.27 * temp_max_c) / (temp_max_c + 237.3))
    rh_clipped = min(100.0, max(5.0, humidity_min_pct))
    return float(max(0.0, es * (1.0 - (rh_clipped / 100.0))))


def classify_risk(prob: float, threshold: float = 0.22) -> str:
    """
    Klasifikasi kategori risiko dinamis mengikuti decision_threshold (F1.5) model pemenang:
    - Rendah : < threshold
    - Sedang : [threshold, tinggi_cut)
    - Tinggi : [tinggi_cut, ekstrem_cut)
    - Ekstrem: >= ekstrem_cut
    """
    t_sedang = float(threshold)
    t_tinggi = max(round(t_sedang + 0.22, 2), 0.45)
    t_ekstrem = max(round(t_tinggi + 0.25, 2), 0.72)

    if prob >= t_ekstrem:
        return "Ekstrem"
    if prob >= t_tinggi:
        return "Tinggi"
    if prob >= t_sedang:
        return "Sedang"
    return "Rendah"