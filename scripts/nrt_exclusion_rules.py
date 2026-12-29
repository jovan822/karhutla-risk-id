"""
Daftar aturan eksklusi titik panas statis non-karhutla (kawah gunung api aktif,
kilang migas, pabrik baja/petrokimia, fasilitas LNG, dan smelter nikel) serta
detektor otomatis sumber panas persisten lintas musim untuk:
  - Pipeline pembersihan arsip training (`01_clean_firms.py`)
  - Seleksi zona pantauan bersih (`02_build_spatial_mask.py`)
  - Pipeline harian NASA FIRMS VIIRS NRT (`07_daily_inference_cron.py`)

Catatan Desain & Auditabilitas:
- Kontrol global melalui environment variable:
    * `FIRMS_EXCLUDE_STATIC_SOURCES` (default: `"1"` / aktif; set `"0"` atau `"false"` untuk membatalkan seluruh filter)
    * `FIRMS_EXCLUDE_VOLCANOES`      (default: `"1"` / aktif)
    * `FIRMS_EXCLUDE_INDUSTRIAL`     (default: `"1"` / aktif)
- Setiap entri juga memiliki flag `"enabled": True/False` untuk pembatalan per titik.
"""

import os
from collections import Counter

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088

# Daftar koordinat pusat anomali termal persisten non-vegetasi di Indonesia (28 aktif + 3 kandidat).
# Radius dibuat ketat (3.0 - 4.5 km) tepat pada kawah aktif / kompleks tungku & flare
# agar tidak memotong kebakaran vegetasi/gambut di luar area fasilitas.
STATIC_HEAT_EXCLUSION_SITES = [
    # --- A. KAWAH GUNUNG API AKTIF (Sumber PVMBG / Smithsonian GVP) ---
    {
        "site_id": "VOLC_SINABUNG",
        "name": "Gunung Sinabung (Karo)",
        "category": "volcano",
        "province": "Sumatera Utara",
        "lat": 3.1700,
        "lon": 98.3920,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kubah lava & awan panas dekat Naman Teran.",
    },
    {
        "site_id": "VOLC_MARAPI",
        "name": "Gunung Marapi (Agam/Tanah Datar)",
        "category": "volcano",
        "province": "Sumatera Barat",
        "lat": -0.3810,
        "lon": 100.4730,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Kawah puncak aktif erupsi termal.",
    },
    {
        "site_id": "VOLC_ANAK_KRAKATAU",
        "name": "Gunung Anak Krakatau",
        "category": "volcano",
        "province": "Lampung",
        "lat": -6.1020,
        "lon": 105.4230,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Pulau vulkanik aktif Selat Sunda.",
    },
    {
        "site_id": "VOLC_MERAPI",
        "name": "Gunung Merapi (Sleman/Magelang)",
        "category": "volcano",
        "province": "DI Yogyakarta / Jawa Tengah",
        "lat": -7.5407,
        "lon": 110.4457,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kubah lava aktif & guguran pijar dekat Pakem.",
    },
    {
        "site_id": "VOLC_BROMO",
        "name": "Kawah Gunung Bromo (Tengger)",
        "category": "volcano",
        "province": "Jawa Timur",
        "lat": -7.9425,
        "lon": 112.9530,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Kawah aktif kaldera Tengger.",
    },
    {
        "site_id": "VOLC_SEMERU",
        "name": "Gunung Semeru (Jonggring Saloko)",
        "category": "volcano",
        "province": "Jawa Timur",
        "lat": -8.1080,
        "lon": 112.9220,
        "radius_km": 4.0,
        "enabled": True,
        "notes": "Kawah aktif & alur luncuran awan panas dekat Pronojiwo.",
    },
    {
        "site_id": "VOLC_RAUNG",
        "name": "Kaldera Gunung Raung",
        "category": "volcano",
        "province": "Jawa Timur",
        "lat": -8.1250,
        "lon": 114.0420,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kaldera aktif dekat Tlogosari.",
    },
    {
        "site_id": "VOLC_IJEN",
        "name": "Kawah Gunung Ijen",
        "category": "volcano",
        "province": "Jawa Timur",
        "lat": -8.0580,
        "lon": 114.2420,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Anomali termal solfatara/kawah asam.",
    },
    {
        "site_id": "VOLC_LEWOTOBI",
        "name": "Gunung Lewotobi Laki-laki",
        "category": "volcano",
        "province": "Nusa Tenggara Timur",
        "lat": -8.5360,
        "lon": 122.7750,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kawah erupsi aktif Flores Timur.",
    },
    {
        "site_id": "VOLC_SIRUNG",
        "name": "Gunung Sirung (Pulau Pantar, Alor)",
        "category": "volcano",
        "province": "Nusa Tenggara Timur",
        "lat": -8.5080,
        "lon": 124.1300,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Kawah fumarol/erupsi aktif di Pantar Tengah.",
    },
    {
        "site_id": "VOLC_SOPUTAN",
        "name": "Gunung Soputan (Minahasa Tenggara)",
        "category": "volcano",
        "province": "Sulawesi Utara",
        "lat": 1.1120,
        "lon": 124.7370,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Kawah aktif dekat Amurang Timur.",
    },
    {
        "site_id": "VOLC_KARANGETANG",
        "name": "Gunung Karangetang (Siau)",
        "category": "volcano",
        "province": "Sulawesi Utara",
        "lat": 2.7810,
        "lon": 125.4070,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Kawah lava pijar Kepulauan Sitaro.",
    },
    {
        "site_id": "VOLC_IBU",
        "name": "Gunung Ibu (Halmahera Barat)",
        "category": "volcano",
        "province": "Maluku Utara",
        "lat": 1.4880,
        "lon": 127.6300,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kawah erupsi persisten dekat Kec. Ibu.",
    },
    {
        "site_id": "VOLC_DUKONO",
        "name": "Gunung Dukono (Halmahera Utara)",
        "category": "volcano",
        "province": "Maluku Utara",
        "lat": 1.6930,
        "lon": 127.8940,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Kawah erupsi menerus Halmahera Utara.",
    },
    # --- B. KAWASAN INDUSTRI BERAT, KILANG MIGAS, LNG & SMELTER NIKEL ---
    {
        "site_id": "IND_CIWANDAN",
        "name": "Kawasan Industri Petrokimia Ciwandan (Cilegon)",
        "category": "industrial",
        "province": "Banten",
        "lat": -6.0200,
        "lon": 105.9620,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Flare petrokimia & pabrik semen Ciwandan.",
    },
    {
        "site_id": "IND_KRAKATAU_STEEL",
        "name": "Kompleks Baja Krakatau Steel (Cilegon)",
        "category": "industrial",
        "province": "Banten",
        "lat": -5.9930,
        "lon": 106.0120,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Blast furnace & pabrik baja Cilegon.",
    },
    {
        "site_id": "IND_RU6_BALONGAN",
        "name": "Kilang Pertamina RU VI Balongan",
        "category": "industrial",
        "province": "Jawa Barat",
        "lat": -6.3650,
        "lon": 108.3870,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Gas flare kilang minyak Balongan.",
    },
    {
        "site_id": "IND_RU4_CILACAP",
        "name": "Kilang Pertamina RU IV Cilacap",
        "category": "industrial",
        "province": "Jawa Tengah",
        "lat": -7.6970,
        "lon": 109.0000,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Gas flare kilang minyak Cilacap Tengah.",
    },
    {
        "site_id": "IND_BANYU_URIP",
        "name": "Fasilitas Flare Migas Banyu Urip / Cepu",
        "category": "industrial",
        "province": "Jawa Timur",
        "lat": -7.2690,
        "lon": 111.7870,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Flare lapangan migas dekat Ngasem, Bojonegoro.",
    },
    {
        "site_id": "IND_RU2_DUMAI",
        "name": "Kilang Pertamina RU II Dumai",
        "category": "industrial",
        "province": "Riau",
        "lat": 1.6760,
        "lon": 101.4640,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Flare kilang pesisir Dumai Timur (terpisah dari gambut Sungai Sembilan).",
    },
    {
        "site_id": "IND_BONTANG_LNG",
        "name": "Kompleks Badak LNG & Pupuk Kaltim (Bontang)",
        "category": "industrial",
        "province": "Kalimantan Timur",
        "lat": 0.1060,
        "lon": 117.4820,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Flare kilang LNG & petrokimia Bontang.",
    },
    {
        "site_id": "IND_IMIP_MOROWALI",
        "name": "Kawasan Smelter Nikel IMIP Bahodopi",
        "category": "industrial",
        "province": "Sulawesi Tengah",
        "lat": -2.8280,
        "lon": 122.1550,
        "radius_km": 4.5,
        "enabled": True,
        "notes": "Tungku RKEF & PLTU smelter Bahodopi.",
    },
    {
        "site_id": "IND_VDNI_MOROSI",
        "name": "Kawasan Smelter Nikel Morosi / Bondoala",
        "category": "industrial",
        "province": "Sulawesi Tenggara",
        "lat": -3.8900,
        "lon": 122.4270,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Tungku smelter nikel VDNI/OSS dekat Bondoala.",
    },
    {
        "site_id": "IND_IWIP_WEDA",
        "name": "Kawasan Smelter Nikel IWIP Tanjung Ulie",
        "category": "industrial",
        "province": "Maluku Utara",
        "lat": 0.4730,
        "lon": 127.9470,
        "radius_km": 4.5,
        "enabled": True,
        "notes": "Tungku smelter nikel Weda Tengah.",
    },
    {
        "site_id": "IND_HARITA_OBI",
        "name": "Kawasan Smelter Nikel Kawasi (Pulau Obi)",
        "category": "industrial",
        "province": "Maluku Utara",
        "lat": -1.5300,
        "lon": 127.3970,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Fasilitas smelter nikel Pulau Obi.",
    },
    {
        "site_id": "IND_TANGGUH_LNG",
        "name": "Kilang Tangguh LNG (Teluk Bintuni)",
        "category": "industrial",
        "province": "Papua Barat",
        "lat": -2.4430,
        "lon": 133.1330,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Flare fasilitas LNG Teluk Bintuni.",
    },
    {
        "site_id": "IND_VALE_SOROWAKO",
        "name": "Smelter Nikel Sorowako / Vale Indonesia (Luwu Timur)",
        "category": "industrial",
        "province": "Sulawesi Selatan",
        "lat": -2.0100,
        "lon": 121.4300,
        "radius_km": 3.5,
        "enabled": True,
        "notes": "Terdeteksi lintas 12/12 bulan (5 tahun) oleh detected_static_heat_cells.csv.",
    },
    {
        "site_id": "IND_KARAWANG_CORRIDOR",
        "name": "Kawasan Industri Berat Karawang",
        "category": "industrial",
        "province": "Jawa Barat",
        "lat": -6.2100,
        "lon": 107.3300,
        "radius_km": 3.0,
        "enabled": True,
        "notes": "Terdeteksi lintas 12/12 bulan oleh detected_static_heat_cells.csv.",
    },
    # --- C. KANDIDAT PERLU VERIFIKASI CITRA SATELIT (NONAKTIF DEFAULT AGAR GAMBUT AMAN) ---
    {
        "site_id": "CAND_JAMBI_MUARO_1",
        "name": "Kandidat Anomali Statis Jambi 1 (Perlu Verifikasi)",
        "category": "industrial",
        "province": "Jambi",
        "lat": -1.5700,
        "lon": 103.6900,
        "radius_km": 2.5,
        "enabled": False,
        "notes": "Dari detected_static_heat_cells.csv; nonaktif sampai dipastikan bukan gambut.",
    },
    {
        "site_id": "CAND_JAMBI_MUARO_2",
        "name": "Kandidat Anomali Statis Jambi 2 (Perlu Verifikasi)",
        "category": "industrial",
        "province": "Jambi",
        "lat": -1.4900,
        "lon": 103.5100,
        "radius_km": 2.5,
        "enabled": False,
        "notes": "Dari detected_static_heat_cells.csv; nonaktif sampai dipastikan bukan gambut.",
    },
    {
        "site_id": "CAND_JAMBI_TANJAB_3",
        "name": "Kandidat Anomali Statis Jambi 3 (Perlu Verifikasi)",
        "category": "industrial",
        "province": "Jambi",
        "lat": -1.0500,
        "lon": 103.2700,
        "radius_km": 2.5,
        "enabled": False,
        "notes": "Dari detected_static_heat_cells.csv; nonaktif sampai dipastikan bukan gambut.",
    },
]


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def get_active_exclusion_sites() -> list[dict]:
    """Mengembalikan daftar lokasi eksklusi yang sedang aktif berdasarkan flag env & per-item."""
    if not _env_flag("FIRMS_EXCLUDE_STATIC_SOURCES", default=True):
        return []

    exclude_volc = _env_flag("FIRMS_EXCLUDE_VOLCANOES", default=True)
    exclude_ind = _env_flag("FIRMS_EXCLUDE_INDUSTRIAL", default=True)

    active = []
    for site in STATIC_HEAT_EXCLUSION_SITES:
        if not site.get("enabled", True):
            continue
        cat = site.get("category")
        if cat == "volcano" and not exclude_volc:
            continue
        if cat == "industrial" and not exclude_ind:
            continue
        active.append(site)
    return active


def _haversine_km(lat1_deg: np.ndarray, lon1_deg: np.ndarray, lat2_deg: float, lon2_deg: float) -> np.ndarray:
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def is_near_static_exclusion_site(lat: float, lon: float, extra_margin_km: float = 2.0) -> str | None:
    """
    Mengecek apakah titik representatif kecamatan berada terlalu dekat dengan pusat kawah gunung api
    atau kawasan industri berat (digunakan saat menyeleksi kecamatan kecil di 02_build_spatial_mask.py).
    Mengembalikan `site_id` jika berada di dalam `radius_km + extra_margin_km`, selain itu `None`.
    """
    lat_arr = np.array([float(lat)], dtype=float)
    lon_arr = np.array([float(lon)], dtype=float)
    for site in get_active_exclusion_sites():
        d_km = float(_haversine_km(lat_arr, lon_arr, float(site["lat"]), float(site["lon"]))[0])
        if d_km <= float(site["radius_km"]) + float(extra_margin_km):
            return str(site["site_id"])
    return None


def filter_nrt_static_hotspots(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Memfilter titik panas FIRMS (NRT maupun arsip historis) yang jatuh di dalam radius sumber panas
    statis non-karhutla atau bertipe non-vegetasi bila kolom `type` tersedia.
    """
    audit = {
        "filter_enabled": _env_flag("FIRMS_EXCLUDE_STATIC_SOURCES", default=True),
        "input_count": int(len(df)),
        "excluded_by_firms_type": 0,
        "excluded_by_static_site": 0,
        "site_hits": {},
        "remaining_count": int(len(df)),
    }

    if df.empty or not audit["filter_enabled"]:
        return df, audit

    working = df.copy()

    # 1. Jika feed menyertakan kolom `type` FIRMS SP (1=volcano, 2=static land, 3=offshore)
    if "type" in working.columns:
        type_num = pd.to_numeric(working["type"], errors="coerce")
        non_veg_mask = type_num.notna() & (type_num != 0)
        excluded_type_cnt = int(non_veg_mask.sum())
        if excluded_type_cnt > 0:
            working = working[~non_veg_mask].copy()
            audit["excluded_by_firms_type"] = excluded_type_cnt

    if working.empty:
        audit["remaining_count"] = 0
        return working.reset_index(drop=True), audit

    # 2. Filter berbasis koordinat lokasi eksklusi statis (Haversine)
    active_sites = get_active_exclusion_sites()
    if not active_sites:
        audit["remaining_count"] = int(len(working))
        return working.reset_index(drop=True), audit

    lats = working["latitude"].to_numpy(dtype=float)
    lons = working["longitude"].to_numpy(dtype=float)
    matched_site_names = np.full(len(working), None, dtype=object)

    for site in active_sites:
        unmatched_idx = np.flatnonzero(pd.isna(matched_site_names))
        if len(unmatched_idx) == 0:
            break
        dists = _haversine_km(
            lats[unmatched_idx],
            lons[unmatched_idx],
            float(site["lat"]),
            float(site["lon"]),
        )
        inside = dists <= float(site["radius_km"])
        if np.any(inside):
            matched_site_names[unmatched_idx[inside]] = f"{site['site_id']} ({site['name']})"

    exclude_mask = pd.notna(matched_site_names)
    if np.any(exclude_mask):
        hit_counts = Counter(matched_site_names[exclude_mask])
        audit["excluded_by_static_site"] = int(exclude_mask.sum())
        audit["site_hits"] = dict(sorted(hit_counts.items()))
        working = working[~exclude_mask].copy()

    audit["remaining_count"] = int(len(working))
    return working.reset_index(drop=True), audit


def detect_persistent_static_heat_cells(
    df: pd.DataFrame,
    date_col: str = "acq_date",
    grid_deg: float = 0.02,
    min_calendar_months: int = 10,
    min_avg_months_per_active_year: float = 8.0,
    min_avg_days_per_active_year: float = 35.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Mendeteksi otomatis sel grid kecil (~2.2 km x 2.2 km pada grid_deg=0.02) yang memancarkan
    anomali termal terus-menerus sepanjang tahun (musim hujan & musim kemarau) pada arsip
    multi-tahun FIRMS — ciri khas cerobong flare migas, tungku smelter/semen/PLTU, dan fumarol/lava
    yang belum tercatat pada katalog statis.

    Kebakaran hutan/gambut sejati bersifat musiman & episodik (bahan bakar habis setelah terbakar),
    sehingga tidak pernah menyala di sel 2.2 km yang sama pada >= 10 bulan kalender berbeda dengan
    rata-rata >= 8 bulan aktif & >= 35 hari unik setiap tahunnya.

    Mengembalikan:
        (is_static_row_mask: pd.Series[bool], detected_cells_report: pd.DataFrame)
    """
    if df.empty or date_col not in df.columns:
        return pd.Series(False, index=df.index), pd.DataFrame()

    dates = pd.to_datetime(df[date_col], errors="coerce")
    lat_bin = (np.floor(df["latitude"].to_numpy(dtype=float) / grid_deg) * grid_deg).round(4)
    lon_bin = (np.floor(df["longitude"].to_numpy(dtype=float) / grid_deg) * grid_deg).round(4)

    helper = pd.DataFrame({
        "lat_bin": lat_bin,
        "lon_bin": lon_bin,
        "acq_day": dates.dt.normalize(),
        "year": dates.dt.year,
        "month": dates.dt.month,
        "ym": dates.dt.year * 100 + dates.dt.month,
    })

    grouped = (
        helper.groupby(["lat_bin", "lon_bin"], as_index=False)
        .agg(
            total_hotspots=("acq_day", "size"),
            unique_days=("acq_day", "nunique"),
            active_years=("year", "nunique"),
            unique_year_months=("ym", "nunique"),
            calendar_months_covered=("month", "nunique"),
        )
    )
    grouped["avg_months_per_active_year"] = (
        grouped["unique_year_months"] / grouped["active_years"].clip(lower=1)
    ).round(2)
    grouped["avg_days_per_active_year"] = (
        grouped["unique_days"] / grouped["active_years"].clip(lower=1)
    ).round(2)

    persistent = grouped[
        (grouped["calendar_months_covered"] >= int(min_calendar_months))
        & (grouped["avg_months_per_active_year"] >= float(min_avg_months_per_active_year))
        & (grouped["avg_days_per_active_year"] >= float(min_avg_days_per_active_year))
        & (grouped["unique_days"] >= 60)
    ].copy()

    if persistent.empty:
        return pd.Series(False, index=df.index), persistent

    persistent["lat_center"] = (persistent["lat_bin"] + grid_deg / 2.0).round(4)
    persistent["lon_center"] = (persistent["lon_bin"] + grid_deg / 2.0).round(4)
    persistent = persistent.sort_values("unique_days", ascending=False).reset_index(drop=True)

    static_keys = set(zip(persistent["lat_bin"], persistent["lon_bin"]))
    row_keys = list(zip(lat_bin, lon_bin))
    row_mask = pd.Series([k in static_keys for k in row_keys], index=df.index, dtype=bool)
    return row_mask, persistent
