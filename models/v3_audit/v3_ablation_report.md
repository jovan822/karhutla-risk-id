# Laporan Audit Fitur Model v3 (Evidence-Based 6-Gate Protocol)

> Artefak produksi `models/winner_model.joblib` (v2) **tidak diubah** oleh skrip ini.

## 1. Tabel Perbandingan Ablasi (Controlled LightGBM Hyperparameters)

| Skenario | #Fitur | CV PR-AUC | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1.5 | Test FPR | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline v2 (Plan B) | 18 | 0.4988 ± 0.1388 | 0.6250 | **0.4069** | 0.8540 | 0.4772 | 11.10% | 0.0601 |
| v2 + Grup 1 (Fire Persistence) | 23 | 0.5958 ± 0.1320 | 0.6925 | **0.4912** | 0.8802 | 0.5240 | 8.93% | 0.0550 |
| v2 + Grup 2 (ENSO/IOD M-1) | 20 | 0.4903 ± 0.1283 | 0.6280 | **0.4098** | 0.8516 | 0.4742 | 11.83% | 0.0604 |
| v2 + Grup 1 + Grup 2 | 25 | 0.5923 ± 0.1315 | 0.6908 | **0.4915** | 0.8797 | 0.5237 | 9.77% | 0.0551 |
| v2 + Pruned KEEP (4 fitur) | 22 | 0.5912 ± 0.1312 | 0.6910 | **0.4886** | 0.8785 | 0.5209 | 9.44% | 0.0553 |

## 2. Keputusan Keep / Drop per Fitur Kandidat (Gerbang 4–6)

| Fitur Kandidat | Val Drop PR-AUC (±Std) | Arah SHAP (ρ) | Keputusan | Alasan |
| :--- | :---: | :---: | :---: | :--- |
| `fire_lag_1d` | +0.00842 ± 0.00058 | +0.617 | **KEEP** | Lolos semua gerbang bukti |
| `fire_count_3d_lag` | +0.00720 ± 0.00136 | +0.773 | **DROP** | Kolinear |r|=0.93 > 0.85 dengan fire_count_7d_lag (drop_pr_auc lebih rendah) |
| `fire_count_7d_lag` | +0.05613 ± 0.00294 | +0.866 | **KEEP** | Lolos semua gerbang bukti |
| `days_since_last_fire` | +0.01063 ± 0.00057 | -0.964 | **DROP** | Kolinear |r|=0.85 > 0.85 dengan fire_count_7d_lag (drop_pr_auc lebih rendah) |
| `neighbor_hotspot_count_7d` | +0.00093 ± 0.00015 | +0.852 | **KEEP** | Lolos semua gerbang bukti |
| `oni_nino34` | +0.00145 ± 0.00052 | +0.932 | **KEEP** | Lolos semua gerbang bukti |
| `dmi_iod` | -0.00044 ± 0.00022 | +0.007 | **DROP** | PermImp Val lemah (-0.00044 ± 0.00022) |

**Rekomendasi fitur baru untuk dibawa ke Fase 5 (4 fitur):** `fire_lag_1d`, `fire_count_7d_lag`, `neighbor_hotspot_count_7d`, `oni_nino34`

## 3. Pasangan Kolinearitas Tinggi (`|r| > 0.85`): 8 pasang

| Fitur A | Fitur B | Pearson | Spearman |
| :--- | :--- | :---: | :---: |
| `humidity_min_pct` | `vpd_kpa` | -0.9468 | -0.9405 |
| `vpd_kpa` | `vpd_7d_mean` | +0.8809 | +0.7582 |
| `rain_7d_mm` | `api_30d_mm` | +0.8774 | +0.8773 |
| `rain_30d_mm` | `api_30d_mm` | +0.9242 | +0.9314 |
| `temp_anomaly_7d` | `vpd_anomaly_7d` | +0.8997 | +0.8851 |
| `zone_month_fire_rate_norm` | `drought_exposure_norm` | +0.9062 | +0.9823 |
| `fire_count_3d_lag` | `fire_count_7d_lag` | +0.9314 | +0.8093 |
| `fire_count_7d_lag` | `days_since_last_fire` | -0.1186 | -0.8532 |
