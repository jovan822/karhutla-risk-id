import re
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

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

# Offset tetap 3 zona waktu Indonesia (tanpa DST)
WIB = timezone(timedelta(hours=7), name="WIB")
WITA = timezone(timedelta(hours=8), name="WITA")
WIT = timezone(timedelta(hours=9), name="WIT")

WITA_PROV_CODES = {"51", "52", "53", "62", "63", "64", "65", "71", "72", "73", "74", "75", "76"}
WIT_PROV_CODES = {"81", "82", "91", "92", "93", "94", "95", "96"}

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ZONE_REF_AREA_KM2 = 500.0
API_DECAY_FACTOR = 0.92


def get_province_tz(province_id: str) -> timezone:
    pid = str(province_id).zfill(2)
    if pid in WIT_PROV_CODES:
        return WIT
    if pid in WITA_PROV_CODES:
        return WITA
    return WIB


def get_province_iana_tz(province_id: str) -> str:
    pid = str(province_id).zfill(2)
    if pid in WIT_PROV_CODES:
        return "Asia/Jayapura"
    if pid in WITA_PROV_CODES:
        return "Asia/Makassar"
    return "Asia/Jakarta"


def norm_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"^(kabupaten|kab\.?|kota|kotamadya|kecamatan|kec\.?|distrik)\s+", "", s)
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


def effective_buffered_area_km2(area_km2, buffer_km: float = 5.0):
    """
    Estimasi luas efektif poligon + buffer (km^2) berbasis jari-jari ekuivalen lingkaran:
    A_eff = (sqrt(A) + sqrt(pi) * buffer_km)^2.
    """
    a_safe = np.maximum(np.asarray(area_km2, dtype=float), 1.0)
    return np.square(np.sqrt(a_safe) + np.sqrt(np.pi) * float(buffer_km))


def normalize_fire_rate_to_ref_area(
    raw_rate,
    area_km2,
    ref_area_km2: float = ZONE_REF_AREA_KM2,
    buffer_km: float = 5.0,
):
    """
    Menstandarkan probabilitas harian minimal 1 titik api dalam poligon berluas sembarang
    ke luas referensi seragam (default 500 km^2) menggunakan proses Poisson spasial:
        p_norm = 1 - (1 - p_raw) ^ (A_ref / A_eff)
    Bebas bias ukuran administrasi kecamatan besar vs kecil.
    """
    p_clipped = np.clip(np.asarray(raw_rate, dtype=float), 0.0, 0.999999)
    eff_area = effective_buffered_area_km2(area_km2, buffer_km=buffer_km)
    exponent = float(ref_area_km2) / np.maximum(eff_area, 1.0)
    res = 1.0 - np.power(1.0 - p_clipped, exponent)
    if np.ndim(res) == 0:
        return float(res)
    return res


def compute_api_30d_window(rain_slice, decay: float = API_DECAY_FACTOR) -> float:
    """
    Menghitung Antecedent Precipitation Index (API) 30 hari terboboti peluruhan eksponensial
    dari irisan hujan kronologis [tertua ... terbaru]:
        API_t = sum_{k=0..W-1} rain_{t-k} * decay^k
    """
    arr = np.asarray(rain_slice, dtype=float)
    if arr.size == 0:
        return 0.0
    powers = np.arange(arr.size - 1, -1, -1, dtype=float)
    weights = np.power(float(decay), powers)
    return float(np.dot(arr, weights))


def compute_api_30d_series(rain_values, window: int = 30, decay: float = API_DECAY_FACTOR) -> np.ndarray:
    """Versi vektorisasi penuh API 30 hari untuk deret waktu panjang pada pembuatan dataset ML."""
    arr = np.nan_to_num(np.asarray(rain_values, dtype=np.float64), nan=0.0)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    kernel = np.power(float(decay), np.arange(window, dtype=np.float64))
    conv = np.convolve(arr, kernel, mode="full")[:n]
    return conv.astype(np.float32)


def fetch_open_meteo_past_weather(
    zone_records: list[dict],
    now_utc: datetime,
    days: int = 5,
    batch_size: int = 35,
    user_agent: str = "KarhutlaRisk-ActualWeatherSync/2.2",
) -> list[dict]:
    """
    Menarik observasi/reanalisis cuaca aktual 24 jam penuh (H-days s.d. H-1) secara batch
    dari Open-Meteo dikelompokkan berdasarkan zona waktu provinsi masing-masing
    (Asia/Jakarta, Asia/Makassar, Asia/Jayapura).
    """
    if not zone_records or days <= 0:
        return []

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})

    by_iana: dict[str, list[dict]] = {}
    for z in zone_records:
        iana = get_province_iana_tz(z.get("province_id", "11"))
        by_iana.setdefault(iana, []).append(z)

    tz_obj_map = {
        "Asia/Jakarta": WIB,
        "Asia/Makassar": WITA,
        "Asia/Jayapura": WIT,
    }

    buffer_rows = []
    for iana_tz, tz_zones in by_iana.items():
        local_today = now_utc.astimezone(tz_obj_map[iana_tz]).date()
        start_date = (local_today - timedelta(days=days)).isoformat()
        end_date = (local_today - timedelta(days=1)).isoformat()

        for b_start in range(0, len(tz_zones), batch_size):
            batch = tz_zones[b_start : b_start + batch_size]
            lats = ",".join(str(round(float(z["lat"]), 4)) for z in batch)
            lons = ",".join(str(round(float(z["lon"]), 4)) for z in batch)

            params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": start_date,
                "end_date": end_date,
                "daily": "precipitation_sum,temperature_2m_max,relative_humidity_2m_min",
                "timezone": iana_tz,
            }

            payload = None
            for attempt in range(1, 4):
                try:
                    resp = session.get(OPEN_METEO_FORECAST_URL, params=params, timeout=30)
                    if resp.status_code == 429:
                        time.sleep(8 * attempt)
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"Gagal menarik histori cuaca aktual {days} hari Open-Meteo ({iana_tz}): {exc}"
                        ) from exc
                    time.sleep(2 * attempt)

            items = payload if isinstance(payload, list) else [payload]
            for z, item in zip(batch, items):
                daily = (item or {}).get("daily", {})
                dates = daily.get("time", [])
                rains = daily.get("precipitation_sum", [])
                tmaxs = daily.get("temperature_2m_max", [])
                rhmins = daily.get("relative_humidity_2m_min", [])

                for idx, d_str in enumerate(dates):
                    rain_val = rains[idx] if idx < len(rains) and rains[idx] is not None else None
                    tmax_val = tmaxs[idx] if idx < len(tmaxs) and tmaxs[idx] is not None else None
                    rh_val = rhmins[idx] if idx < len(rhmins) and rhmins[idx] is not None else None
                    if rain_val is None and tmax_val is None and rh_val is None:
                        continue

                    buffer_rows.append({
                        "zone_id": z["zone_id"],
                        "obs_date": str(d_str)[:10],
                        "rain_mm": round(max(0.0, float(rain_val if rain_val is not None else 0.0)), 2),
                        "temp_max_c": round(float(tmax_val if tmax_val is not None else 31.0), 2),
                        "humidity_min_pct": round(
                            float(min(100.0, max(5.0, rh_val if rh_val is not None else 65.0))), 2
                        ),
                    })

            time.sleep(0.35)

    return buffer_rows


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