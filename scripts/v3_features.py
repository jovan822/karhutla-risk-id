"""
Rekayasa fitur kandidat Model v3 (bebas kebocoran temporal) dan gerbang keputusan Keep/Drop.

Seluruh fitur Grup 1 (Fire Persistence) dan Grup 2 (Iklim Makro ENSO/IOD) dihitung secara
kausal murni (<= t-1 hari / <= M-1 bulan) sehingga 100% setara dengan inferensi live harian.
"""

from __future__ import annotations

import math
from pathlib import Path

NOAA_ONI_URLS = (
    "https://psl.noaa.gov/data/correlation/oni.data",
    "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data",
)
NOAA_DMI_URLS = (
    "https://psl.noaa.gov/data/timeseries/month/data/dmi.had.long.data",
    "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
)

GROUP1_PERSISTENCE_FEATURES = [
    "fire_lag_1d",
    "fire_count_3d_lag",
    "fire_count_7d_lag",
    "days_since_last_fire",
    "neighbor_hotspot_count_7d",
]

GROUP2_CLIMATE_FEATURES = [
    "oni_nino34",
    "dmi_iod",
]

GROUP3_BIOPHYSICAL_FEATURES = [
    "peat_fraction",
    "forest_shrub_fraction",
]

# Arah fisika SHAP yang diharapkan terhadap log-odds kebakaran:
# +1 = nilai tinggi menaikkan risiko, -1 = nilai tinggi menurunkan risiko, 0 = tidak dibatasi tanda.
EXPECTED_SHAP_SIGN = {
    "fire_lag_1d": 1,
    "fire_count_3d_lag": 1,
    "fire_count_7d_lag": 1,
    "days_since_last_fire": -1,
    "neighbor_hotspot_count_7d": 1,
    "oni_nino34": 1,
    "dmi_iod": 1,
    "peat_fraction": 1,
    "forest_shrub_fraction": 0,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_psl_monthly_table(text: str, missing_abs_limit: float = 50.0) -> dict[tuple[int, int], float]:
    """Mem-parsing tabel bulanan standar NOAA PSL (`YYYY v1 v2 ... v12`) menjadi {(year, month): val}."""
    parsed: dict[tuple[int, int], float] = {}
    for line in (text or "").splitlines():
        parts = line.strip().split()
        if len(parts) != 13 or not parts[0].isdigit():
            continue
        year = int(parts[0])
        if not (1900 <= year <= 2100):
            continue
        for m_idx, raw_val in enumerate(parts[1:], start=1):
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if abs(val) >= missing_abs_limit:
                continue
            parsed[(year, m_idx)] = val
    return parsed


def _download_first_ok(urls: tuple[str, ...], headers: dict) -> str:
    import requests

    last_exc = None
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            last_exc = exc
    raise last_exc


def fetch_noaa_climate_indices(cache_csv: Path, refresh: bool = False):
    """
    Mengunduh ONI (ENSO Nino 3.4) & DMI (IOD) dari feed publik NOAA PSL dan menyimpannya ke CSV lokal.
    Mengembalikan DataFrame berkolom [year, month, oni_nino34, dmi_iod].
    """
    import pandas as pd

    if cache_csv.exists() and not refresh:
        return pd.read_csv(cache_csv)

    headers = {"User-Agent": "KarhutlaRisk-V3Research/1.0"}
    oni_map = parse_psl_monthly_table(_download_first_ok(NOAA_ONI_URLS, headers))
    dmi_map = parse_psl_monthly_table(_download_first_ok(NOAA_DMI_URLS, headers))
    all_keys = sorted(set(oni_map.keys()) | set(dmi_map.keys()))

    rows = [
        {
            "year": yr,
            "month": mo,
            "oni_nino34": oni_map.get((yr, mo)),
            "dmi_iod": dmi_map.get((yr, mo)),
        }
        for yr, mo in all_keys
    ]
    df = pd.DataFrame(rows)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False, encoding="utf-8")
    return df


def build_fire_persistence_features(
    full_df,
    zones_df,
    neighbor_radius_km: float = 75.0,
    max_days_since: int = 30,
):
    """
    Menghitung 5 fitur Grup 1 (Fire Persistence & Spatial Contagion) pada deret kalender padat
    secara kausal murni (HANYA menggunakan kejadian <= t-1 hari, 0% kebocoran hari berjalan).
    """
    import numpy as np
    import pandas as pd

    work = full_df[["zone_id", "date", "fire", "daily_hotspot_count"]].copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()

    all_dates = pd.date_range(work["date"].min(), work["date"].max(), freq="D")
    zone_ids = sorted(work["zone_id"].astype(str).unique().tolist())

    fire_mat = (
        work.pivot_table(index="date", columns="zone_id", values="fire", aggfunc="max")
        .reindex(index=all_dates, columns=zone_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.int8)
    )
    hs_mat = (
        work.pivot_table(index="date", columns="zone_id", values="daily_hotspot_count", aggfunc="sum")
        .reindex(index=all_dates, columns=zone_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    n_days, n_zones = fire_mat.shape

    # 1. fire_lag_1d: status kebakaran kemarin (t-1)
    fire_lag_1d = np.zeros((n_days, n_zones), dtype=np.int8)
    if n_days > 1:
        fire_lag_1d[1:] = (fire_mat[:-1] > 0).astype(np.int8)

    # 2. fire_count_3d_lag & fire_count_7d_lag: total hotspot pada [t-3..t-1] dan [t-7..t-1]
    hs_shifted = np.zeros((n_days, n_zones), dtype=np.float32)
    if n_days > 1:
        hs_shifted[1:] = hs_mat[:-1]
    hs_df = pd.DataFrame(hs_shifted, index=all_dates, columns=zone_ids)
    fire_count_3d = hs_df.rolling(window=3, min_periods=1).sum().to_numpy(dtype=np.float32)
    fire_count_7d = hs_df.rolling(window=7, min_periods=1).sum().to_numpy(dtype=np.float32)

    # 3. days_since_last_fire: jumlah hari sejak api terakhir sebelum t (dibatasi [1, max_days_since])
    days_since = np.full((n_days, n_zones), max_days_since, dtype=np.int16)
    running = np.full(n_zones, max_days_since, dtype=np.int16)
    for t in range(n_days):
        days_since[t] = running
        has_fire = fire_mat[t] > 0
        running = np.where(has_fire, 1, np.minimum(max_days_since, running + 1))

    # 4. neighbor_hotspot_count_7d: total hotspot zona tetangga (j != i) radius <= 75 km pada [t-7..t-1]
    coord_map = {
        str(r["zone_id"]): (float(r["lat"]), float(r["lon"]))
        for _, r in zones_df.iterrows()
    }
    adj = np.zeros((n_zones, n_zones), dtype=np.float32)
    for i, zi in enumerate(zone_ids):
        if zi not in coord_map:
            continue
        lat1, lon1 = coord_map[zi]
        for j in range(i + 1, n_zones):
            zj = zone_ids[j]
            if zj not in coord_map:
                continue
            lat2, lon2 = coord_map[zj]
            if haversine_km(lat1, lon1, lat2, lon2) <= neighbor_radius_km:
                adj[i, j] = 1.0
                adj[j, i] = 1.0

    neighbor_shifted = hs_shifted @ adj.T
    neighbor_7d = (
        pd.DataFrame(neighbor_shifted, index=all_dates, columns=zone_ids)
        .rolling(window=7, min_periods=1)
        .sum()
        .to_numpy(dtype=np.float32)
    )

    date_to_i = {d: idx for idx, d in enumerate(all_dates)}
    zone_to_j = {z: idx for idx, z in enumerate(zone_ids)}
    row_i = work["date"].map(date_to_i).to_numpy()
    row_j = work["zone_id"].astype(str).map(zone_to_j).to_numpy()

    out = full_df.copy()
    out["fire_lag_1d"] = fire_lag_1d[row_i, row_j].astype(np.int8)
    out["fire_count_3d_lag"] = fire_count_3d[row_i, row_j].astype(np.float32)
    out["fire_count_7d_lag"] = fire_count_7d[row_i, row_j].astype(np.float32)
    out["days_since_last_fire"] = days_since[row_i, row_j].astype(np.int16)
    out["neighbor_hotspot_count_7d"] = neighbor_7d[row_i, row_j].astype(np.float32)
    return out


def attach_lagged_climate_indices(df, climate_df):
    """
    Menempelkan ONI (ENSO) & DMI (IOD) bulan sebelumnya (M-1) agar 100% bebas kebocoran intra-bulan.
    Nilai kosong di ujung akhir hanya di-forward-fill dari bulan sebelumnya (tanpa backward-fill).
    """
    import numpy as np
    import pandas as pd

    clim = climate_df.copy().sort_values(["year", "month"]).reset_index(drop=True)
    for col in GROUP2_CLIMATE_FEATURES:
        if col in clim.columns:
            clim[col] = pd.to_numeric(clim[col], errors="coerce").ffill()

    out = df.copy()
    dates = pd.to_datetime(out["date"])
    yr = dates.dt.year
    mo = dates.dt.month
    out["__lag_year__"] = np.where(mo == 1, yr - 1, yr).astype(np.int16)
    out["__lag_month__"] = np.where(mo == 1, 12, mo - 1).astype(np.int8)

    clim_keyed = clim[["year", "month", "oni_nino34", "dmi_iod"]].rename(
        columns={"year": "__lag_year__", "month": "__lag_month__"}
    )
    out = out.merge(clim_keyed, on=["__lag_year__", "__lag_month__"], how="left")
    out = out.drop(columns=["__lag_year__", "__lag_month__"])
    for col in GROUP2_CLIMATE_FEATURES:
        out[col] = out[col].fillna(0.0).astype(np.float32)
    return out


def evaluate_feature_gates(
    candidate_features: list[str],
    perm_stats: dict[str, dict],
    shap_corr: dict[str, float],
    collinear_pairs: list[dict],
    collinearity_cutoff: float = 0.85,
) -> list[dict]:
    """
    Gerbang 6 (Keep / Drop) berbasis bukti:
    1. Permutation Importance Val 2023 harus positif konsisten (drop_pr_auc > std dan > 0).
    2. Arah TreeSHAP (korelasi Spearman fitur vs SHAP) harus sesuai fisika domain karhutla.
    3. Jika dua fitur kandidat kolinear (|r| > 0.85), pertahankan yang drop_pr_auc lebih tinggi.
    """
    decisions: dict[str, dict] = {}
    for feat in candidate_features:
        pstat = perm_stats.get(feat, {})
        drop_mean = float(pstat.get("val_drop_pr_auc", 0.0))
        drop_std = float(pstat.get("val_drop_std", 0.0))
        scorr = shap_corr.get(feat)
        exp_sign = EXPECTED_SHAP_SIGN.get(feat, 0)

        pass_perm = drop_mean > 0.0 and drop_mean > drop_std
        if exp_sign == 0 or scorr is None:
            pass_physics = True
        else:
            pass_physics = (exp_sign * float(scorr)) > 0.0

        reasons = []
        if not pass_perm:
            reasons.append(f"PermImp Val lemah ({drop_mean:+.5f} ± {drop_std:.5f})")
        if not pass_physics:
            reasons.append(f"Arah SHAP berlawanan fisika (rho={scorr:+.3f}, harap {'+' if exp_sign > 0 else '-'})")

        decisions[feat] = {
            "feature": feat,
            "val_drop_pr_auc": round(drop_mean, 6),
            "val_drop_std": round(drop_std, 6),
            "shap_spearman": round(float(scorr), 4) if scorr is not None else None,
            "expected_sign": exp_sign,
            "pass_perm": pass_perm,
            "pass_physics": pass_physics,
            "decision": "KEEP" if (pass_perm and pass_physics) else "DROP",
            "reason": "; ".join(reasons) if reasons else "Lolos semua gerbang bukti",
        }

    # Pangkas redundansi kolinearitas (|r| > cutoff) antar fitur kandidat yang sama-sama lolos
    cand_set = set(candidate_features)
    for pair in collinear_pairs or []:
        f1, f2 = pair.get("feature_a"), pair.get("feature_b")
        max_r = max(abs(float(pair.get("pearson", 0.0))), abs(float(pair.get("spearman", 0.0))))
        if max_r <= collinearity_cutoff:
            continue

        if f1 in cand_set and f2 in cand_set:
            if decisions[f1]["decision"] == "KEEP" and decisions[f2]["decision"] == "KEEP":
                loser, winner = (
                    (f1, f2)
                    if decisions[f1]["val_drop_pr_auc"] < decisions[f2]["val_drop_pr_auc"]
                    else (f2, f1)
                )
                decisions[loser]["decision"] = "DROP"
                decisions[loser]["reason"] = (
                    f"Kolinear |r|={max_r:.2f} > {collinearity_cutoff} dengan {winner} "
                    f"(drop_pr_auc lebih rendah)"
                )
        else:
            # Jika kandidat kolinear kuat terhadap fitur v2 eksisting, catat peringatan / drop jika lebih lemah
            cand = f1 if f1 in cand_set else (f2 if f2 in cand_set else None)
            other = f2 if cand == f1 else f1
            if cand and decisions[cand]["decision"] == "KEEP":
                other_drop = float(perm_stats.get(other, {}).get("val_drop_pr_auc", 0.0))
                if decisions[cand]["val_drop_pr_auc"] <= other_drop:
                    decisions[cand]["decision"] = "DROP"
                    decisions[cand]["reason"] = (
                        f"Kolinear |r|={max_r:.2f} > {collinearity_cutoff} dengan fitur v2 '{other}'"
                    )

    return [decisions[f] for f in candidate_features]
