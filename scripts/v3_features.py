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


# 4 fitur pemenang hasil Audit 6-Gerbang Fase 4 (fire_count_3d_lag & Grup 2 di-drop)
PLAN_B_V3_PERSISTENCE = [
    "fire_lag_1d",
    "fire_count_7d_lag",
    "days_since_last_fire",
    "neighbor_hotspot_count_7d",
]


def map_province_to_island(province_id) -> str:
    """Memetakan kode BPS 2-digit provinsi ke 5 gugus pulau utama untuk evaluasi stratified."""
    pid = str(province_id).strip().zfill(2)
    if pid.startswith(("1", "2")):
        return "Sumatera"
    if pid.startswith(("3", "5")):
        return "Jawa-Bali-Nusra"
    if pid.startswith("6"):
        return "Kalimantan"
    if pid.startswith(("7", "8")):
        return "Sulawesi-Maluku"
    if pid.startswith("9"):
        return "Papua"
    return "Lainnya"


def compute_live_fire_persistence(
    zones: list[dict],
    archive_rows: list[dict],
    active_counts_by_key: dict[tuple[str, str], int],
    local_today_by_zone: dict[str, object],
    neighbor_radius_km: float = 75.0,
    max_days_since: int = 30,
) -> dict[str, dict]:
    """
    Menghitung 4 fitur persistensi api live (<= local_today - 1 hari) per zona dari gabungan
    prediction_archive (30 hari terakhir) + titik panas FIRMS aktif 24 jam.
    """
    from datetime import timedelta

    counts: dict[tuple[str, str], int] = {}
    fired: dict[tuple[str, str], bool] = {}

    for row in archive_rows or []:
        zid = str(row.get("zone_id") or "")
        fdate = str(row.get("forecast_date") or "")[:10]
        if not zid or not fdate:
            continue
        cnt = int(row.get("observed_hotspot_count") or 0)
        is_fire = bool(row.get("observed_fire")) or cnt > 0
        key = (zid, fdate)
        counts[key] = max(counts.get(key, 0), cnt)
        fired[key] = fired.get(key, False) or is_fire

    for (zid, fdate), cnt in (active_counts_by_key or {}).items():
        if cnt <= 0:
            continue
        key = (str(zid), str(fdate)[:10])
        counts[key] = max(counts.get(key, 0), int(cnt))
        fired[key] = True

    coord_map = {
        str(z["zone_id"]): (float(z["lat"]), float(z["lon"]))
        for z in (zones or [])
        if z.get("zone_id") and z.get("lat") is not None and z.get("lon") is not None
    }
    zone_ids = list(coord_map.keys())
    neighbors: dict[str, list[str]] = {zid: [] for zid in zone_ids}
    for i, zi in enumerate(zone_ids):
        lat1, lon1 = coord_map[zi]
        for j in range(i + 1, len(zone_ids)):
            zj = zone_ids[j]
            lat2, lon2 = coord_map[zj]
            if haversine_km(lat1, lon1, lat2, lon2) <= neighbor_radius_km:
                neighbors[zi].append(zj)
                neighbors[zj].append(zi)

    result: dict[str, dict] = {}
    for z in zones or []:
        zid = str(z["zone_id"])
        local_today = local_today_by_zone.get(zid)
        if local_today is None:
            result[zid] = {
                "fire_lag_1d": 0,
                "fire_count_7d_lag": 0.0,
                "days_since_last_fire": max_days_since,
                "neighbor_hotspot_count_7d": 0.0,
            }
            continue

        d_lag1 = (local_today - timedelta(days=1)).isoformat()
        fire_lag_1d = 1 if fired.get((zid, d_lag1), False) else 0

        past_7_dates = [(local_today - timedelta(days=k)).isoformat() for k in range(1, 8)]
        fire_count_7d = float(sum(counts.get((zid, d), 0) for d in past_7_dates))

        nb_ids = neighbors.get(zid, [])
        nb_count_7d = float(
            sum(counts.get((nb, d), 0) for nb in nb_ids for d in past_7_dates)
        )

        days_since = max_days_since
        for k in range(1, max_days_since + 1):
            dk = (local_today - timedelta(days=k)).isoformat()
            if fired.get((zid, dk), False):
                days_since = k
                break

        result[zid] = {
            "fire_lag_1d": fire_lag_1d,
            "fire_count_7d_lag": round(fire_count_7d, 2),
            "days_since_last_fire": int(days_since),
            "neighbor_hotspot_count_7d": round(nb_count_7d, 2),
        }
    return result


def compute_stratified_metrics(df, probs, threshold: float, compute_metrics_fn) -> dict:
    """Menghitung metrik evaluasi terpecah per tahun (2024 vs 2025) & per gugus pulau."""
    import numpy as np

    probs_arr = np.asarray(probs, dtype=float)
    y_arr = df["fire"].to_numpy(dtype=int)

    def _eval_slice(mask):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return None
        y_sub = y_arr[idx]
        p_sub = probs_arr[idx]
        pos_cnt = int(y_sub.sum())
        base = {
            "samples": int(len(idx)),
            "positive_samples": pos_cnt,
            "positive_rate_pct": round(pos_cnt / len(idx) * 100.0, 2),
        }
        if len(np.unique(y_sub)) < 2:
            base.update({"pr_auc": None, "roc_auc": None, "f1_5_score": None, "brier_score": None})
            return base
        m = compute_metrics_fn(y_sub, p_sub, threshold)
        base.update({
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "f1_5_score": m["f1_5_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier_score": m["brier_score"],
            "false_positive_rate": m["false_positive_rate"],
        })
        return base

    by_year = {}
    if "year" in df.columns:
        for yr in sorted(df["year"].dropna().unique().tolist()):
            rec = _eval_slice((df["year"] == yr).to_numpy())
            if rec:
                by_year[str(int(yr))] = rec

    by_island = {}
    if "province_id" in df.columns:
        islands = df["province_id"].map(map_province_to_island)
        for isl in ["Sumatera", "Kalimantan", "Jawa-Bali-Nusra", "Sulawesi-Maluku", "Papua"]:
            rec = _eval_slice((islands == isl).to_numpy())
            if rec:
                by_island[isl] = rec

    return {"by_year": by_year, "by_island": by_island}
