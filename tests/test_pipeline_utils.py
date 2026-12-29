"""
Unit test suite untuk utilitas ML, aturan eksklusi titik panas statis NRT,
serta validasi deserialisasi artefak `models/winner_model.joblib`.

Dapat dijalankan via:
    python -m unittest discover -s tests -v
atau:
    pytest -v
"""

import os
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import InconsistentVersionWarning

    HAS_ML_STACK = True
except ImportError:
    HAS_ML_STACK = False


@unittest.skipUnless(HAS_ML_STACK, "Memerlukan dependensi ML (numpy, pandas, scikit-learn, joblib)")
class TestMLUtils(unittest.TestCase):
    def setUp(self):
        import ml_utils

        self.ml_utils = ml_utils

    def test_vpd_increases_with_temp_and_low_humidity(self):
        vpd_cool_wet = self.ml_utils.compute_vpd_kpa(25.0, 85.0)
        vpd_hot_dry = self.ml_utils.compute_vpd_kpa(35.0, 40.0)
        self.assertGreater(vpd_hot_dry, vpd_cool_wet)
        self.assertGreaterEqual(vpd_cool_wet, 0.0)

    def test_classify_risk_matches_dynamic_threshold(self):
        # Threshold aktif model pemenang = 0.18 -> sedang=0.18, tinggi=0.45, ekstrem=0.72
        self.assertEqual(self.ml_utils.classify_risk(0.17, threshold=0.18), "Rendah")
        self.assertEqual(self.ml_utils.classify_risk(0.18, threshold=0.18), "Sedang")
        self.assertEqual(self.ml_utils.classify_risk(0.45, threshold=0.18), "Tinggi")
        self.assertEqual(self.ml_utils.classify_risk(0.72, threshold=0.18), "Ekstrem")

    def test_poisson_area_normalization_invariance(self):
        # Intensitas api per km^2 identik pada poligon kecil (40 km^2) vs raksasa (6000 km^2)
        lam = 0.0001
        eff_small = float(self.ml_utils.effective_buffered_area_km2(40.0))
        eff_large = float(self.ml_utils.effective_buffered_area_km2(6000.0))
        p_small = 1.0 - float(np.exp(-lam * eff_small))
        p_large = 1.0 - float(np.exp(-lam * eff_large))

        self.assertGreater(p_large, p_small * 10.0)
        norm_small = self.ml_utils.normalize_fire_rate_to_ref_area(p_small, 40.0)
        norm_large = self.ml_utils.normalize_fire_rate_to_ref_area(p_large, 6000.0)
        self.assertAlmostEqual(norm_small, norm_large, places=10)

    def test_api_30d_weights_recent_rain_higher(self):
        rain_old = [50.0] + [0.0] * 29
        rain_recent = [0.0] * 29 + [50.0]
        api_old = self.ml_utils.compute_api_30d_window(rain_old)
        api_recent = self.ml_utils.compute_api_30d_window(rain_recent)
        self.assertAlmostEqual(api_recent, 50.0, places=5)
        self.assertLess(api_old, 5.0)

        series_val = float(self.ml_utils.compute_api_30d_series(rain_recent)[-1])
        self.assertAlmostEqual(series_val, api_recent, places=4)

    def test_map_38_provinces_and_timezones(self):
        self.assertEqual(
            self.ml_utils.map_38_provinces({"NAME_1": "Papua", "NAME_2": "Merauke"}),
            "Papua Selatan",
        )
        self.assertEqual(
            self.ml_utils.map_38_provinces({"NAME_1": "Papua Barat", "NAME_2": "Sorong"}),
            "Papua Barat Daya",
        )
        self.assertEqual(self.ml_utils.get_province_iana_tz("14"), "Asia/Jakarta")
        self.assertEqual(self.ml_utils.get_province_iana_tz("62"), "Asia/Makassar")
        self.assertEqual(self.ml_utils.get_province_iana_tz("93"), "Asia/Jayapura")


@unittest.skipUnless(HAS_ML_STACK, "Memerlukan dependensi ML (numpy, pandas)")
class TestNRTExclusionRules(unittest.TestCase):
    def setUp(self):
        import nrt_exclusion_rules

        self.rules = nrt_exclusion_rules

    def test_excludes_volcanoes_and_smelters_while_preserving_peatlands(self):
        sample = pd.DataFrame([
            # Gunung Sinabung (harus dibuang)
            {"latitude": 3.1705, "longitude": 98.3925, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "h"},
            # Kawasan industri Ciwandan Cilegon (harus dibuang)
            {"latitude": -6.0210, "longitude": 105.9630, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "n"},
            # Smelter IMIP Morowali (harus dibuang)
            {"latitude": -2.8300, "longitude": 122.1560, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "h"},
            # Smelter Sorowako & Industri Karawang dari detected_static_heat_cells (harus dibuang)
            {"latitude": -2.0105, "longitude": 121.4305, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "h"},
            {"latitude": -6.2105, "longitude": 107.3305, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "n"},
            # Kandidat Jambi berstatus enabled=False (harus tetap dipertahankan sampai diverifikasi)
            {"latitude": -1.5700, "longitude": 103.6900, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "n"},
            # Gambut Tulung Selapan OKI (harus dipertahankan)
            {"latitude": -3.0604, "longitude": 105.6982, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "h"},
            # Gambut Sebangau Kuala Kalteng (harus dipertahankan)
            {"latitude": -2.9009, "longitude": 113.8353, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "n"},
        ])

        clean_df, audit = self.rules.filter_nrt_static_hotspots(sample)
        self.assertTrue(audit["filter_enabled"])
        self.assertEqual(audit["excluded_by_static_site"], 5)
        self.assertEqual(len(clean_df), 3)

    def test_env_flag_disables_static_exclusion_reversibly(self):
        sample = pd.DataFrame([
            {"latitude": -6.0210, "longitude": 105.9630, "acq_date": "2026-08-01", "acq_time": 600, "confidence": "n"},
        ])
        with mock.patch.dict(os.environ, {"FIRMS_EXCLUDE_STATIC_SOURCES": "0"}):
            clean_df, audit = self.rules.filter_nrt_static_hotspots(sample)
        self.assertFalse(audit["filter_enabled"])
        self.assertEqual(len(clean_df), 1)

    def test_persistent_static_heat_detector(self):
        # Simulasikan 1 flare industri menyala 12 bulan/tahun selama 2 tahun (120 hari unik)
        flare_dates = pd.date_range("2022-01-01", "2023-12-31", freq="6D")
        flare_df = pd.DataFrame({
            "latitude": -5.505,
            "longitude": 105.505,
            "acq_date": flare_dates,
        })
        # Simulasikan kebakaran gambut musiman (hanya Agustus-September = 2 bulan, 12 hari)
        peat_dates = pd.date_range("2023-08-15", periods=12, freq="2D")
        peat_df = pd.DataFrame({
            "latitude": -2.505,
            "longitude": 113.505,
            "acq_date": peat_dates,
        })
        combined = pd.concat([flare_df, peat_df], ignore_index=True)

        static_mask, report = self.rules.detect_persistent_static_heat_cells(combined)
        self.assertEqual(len(report), 1)
        self.assertEqual(int(static_mask.sum()), len(flare_df))


@unittest.skipUnless(HAS_ML_STACK, "Memerlukan dependensi ML (scikit-learn, lightgbm, joblib)")
class TestWinnerModelArtifact(unittest.TestCase):
    def test_load_winner_model_without_version_warning(self):
        import ml_utils  # noqa: F401 - diperlukan agar PlattLogitCalibrator terbaca

        model_path = REPO_ROOT / "models" / "winner_model.joblib"
        self.assertTrue(model_path.exists(), f"Artefak model tidak ditemukan: {model_path}")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InconsistentVersionWarning)
            artifact = joblib.load(model_path)

        version_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
        self.assertEqual(
            len(version_warnings),
            0,
            f"Ditemukan InconsistentVersionWarning saat memuat model: {[str(w.message) for w in version_warnings]}",
        )

        self.assertIn("base_model", artifact)
        self.assertIn("calibrator", artifact)
        self.assertIn("features", artifact)
        self.assertIn("threshold", artifact)

        # Uji 1 baris inferensi dummy
        X_dummy = pd.DataFrame([[0.0] * len(artifact["features"])], columns=artifact["features"])
        raw_prob = artifact["base_model"].predict_proba(X_dummy)[:, 1]
        cal_prob = artifact["calibrator"].transform(raw_prob)
        self.assertEqual(len(cal_prob), 1)
        self.assertGreaterEqual(float(cal_prob[0]), 0.0)
        self.assertLessEqual(float(cal_prob[0]), 1.0)


class TestLiveOps(unittest.TestCase):
    def setUp(self):
        import live_ops

        self.live_ops = live_ops

    def test_extract_local_hotspot_counts_respects_timezone(self):
        from datetime import timedelta, timezone

        wib = timezone(timedelta(hours=7))
        wit = timezone(timedelta(hours=9))
        rows = [
            # 16:30 UTC -> 23:30 WIB (hari sama) vs 01:30 WIT (hari berikutnya!)
            {"zone_id": "Z001", "acq_datetime": "2026-08-10 1630 UTC"},
            {"zone_id": "Z002", "acq_datetime": "2026-08-10 1630 UTC"},
            {"zone_id": None, "acq_datetime": "2026-08-10 1630 UTC"},
        ]
        counts = self.live_ops.extract_local_hotspot_counts(
            rows, {"Z001": wib, "Z002": wit}, default_tz=wib
        )
        self.assertEqual(counts, {("Z001", "2026-08-10"): 1, ("Z002", "2026-08-11"): 1})

    def test_compute_live_verification_metrics_matches_exact_values_and_sklearn(self):
        self.assertIsNone(self.live_ops.compute_live_verification_metrics([]))

        verified = [
            {"forecast_date": "2026-08-01", "prob_calibrated": 0.80, "decision_threshold": 0.19, "observed_fire": True},
            {"forecast_date": "2026-08-01", "prob_calibrated": 0.30, "decision_threshold": 0.19, "observed_fire": False},
            {"forecast_date": "2026-08-02", "prob_calibrated": 0.30, "decision_threshold": 0.19, "observed_fire": True},
            {"forecast_date": "2026-08-02", "prob_calibrated": 0.05, "decision_threshold": 0.19, "observed_fire": False},
            # Baris belum terverifikasi harus diabaikan
            {"forecast_date": "2026-08-03", "prob_calibrated": 0.90, "decision_threshold": 0.19, "observed_fire": None},
        ]
        m = self.live_ops.compute_live_verification_metrics(verified, window_days=30)
        self.assertEqual(m["total_samples"], 4)
        self.assertEqual(m["positive_samples"], 2)
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (2, 1, 1, 0))
        self.assertEqual(m["date_start"], "2026-08-01")
        self.assertEqual(m["date_end"], "2026-08-02")
        self.assertAlmostEqual(m["precision"], 0.6667, places=4)
        self.assertAlmostEqual(m["recall"], 1.0, places=4)

        if HAS_ML_STACK:
            from sklearn.metrics import average_precision_score, brier_score_loss

            y_true = [1, 0, 1, 0]
            y_prob = [0.80, 0.30, 0.30, 0.05]
            self.assertAlmostEqual(m["pr_auc"], float(average_precision_score(y_true, y_prob)), places=4)
            self.assertAlmostEqual(m["brier_score"], float(brier_score_loss(y_true, y_prob)), places=4)

    def test_build_alert_digest_and_webhook_dispatch(self):
        from datetime import datetime, timedelta, timezone

        wib = timezone(timedelta(hours=7))
        now_wib = datetime(2026, 8, 15, 6, 17, tzinfo=wib)
        zones_by_id = {
            "Z001": {"province_id": "14", "kecamatan_name": "Bukit Batu", "kabupaten_name": "Bengkalis", "province_name": "Riau"},
            "Z002": {"province_id": "62", "kecamatan_name": "Sebangau Kuala", "kabupaten_name": "Pulang Pisau", "province_name": "Kalimantan Tengah"},
            "Z003": {"province_id": "16", "kecamatan_name": "Tulung Selapan", "kabupaten_name": "OKI", "province_name": "Sumatera Selatan"},
        }
        prev_h0 = {
            "Z001": {"risk_category": "Tinggi"},
            "Z002": {"risk_category": "Rendah"},
            "Z003": {"risk_category": "Rendah"},
        }
        preds = [
            {"zone_id": "Z001", "horizon": 0, "prob_calibrated": 0.78, "risk_category": "Ekstrem"},
            {"zone_id": "Z002", "horizon": 0, "prob_calibrated": 0.52, "risk_category": "Tinggi"},  # lompat +2
            {"zone_id": "Z003", "horizon": 0, "prob_calibrated": 0.25, "risk_category": "Sedang"},  # lompat +1 (skip)
        ]

        msg = self.live_ops.build_alert_digest(preds, prev_h0, zones_by_id, now_wib)
        self.assertIsNotNone(msg)
        self.assertIn("Bukit Batu", msg)
        self.assertIn("Sebangau Kuala", msg)
        self.assertNotIn("Tulung Selapan", msg)
        self.assertIn("?prov=14&zone=Z001&h=0", msg)

        calls = []

        class _FakeResp:
            def raise_for_status(self):
                return None

        def _fake_post(url, json=None, timeout=10):
            calls.append((url, json))
            return _FakeResp()

        sent = self.live_ops.send_webhook_alert(
            msg,
            webhook_url="https://discord.example/hook",
            telegram_bot_token="123:ABC",
            telegram_chat_id="-100999",
            http_post=_fake_post,
        )
        self.assertEqual(sent, ["webhook", "telegram"])
        self.assertEqual(len(calls), 2)
        self.assertIn("content", calls[0][1])
        self.assertEqual(calls[1][1]["chat_id"], "-100999")


class TestV3Features(unittest.TestCase):
    def setUp(self):
        import v3_features

        self.v3 = v3_features

    def test_parse_psl_monthly_table_handles_missing_sentinels(self):
        sample_txt = (
            "1950 2025\n"
            "2023  -0.70 -0.40 -0.10  0.20  0.50  0.80  1.10  1.30  1.60  1.80  1.90  2.00\n"
            "2024   1.80  1.50 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90\n"
            "-99.90\n"
        )
        parsed = self.v3.parse_psl_monthly_table(sample_txt)
        self.assertEqual(parsed[(2023, 1)], -0.70)
        self.assertEqual(parsed[(2023, 12)], 2.00)
        self.assertEqual(parsed[(2024, 2)], 1.50)
        self.assertNotIn((2024, 3), parsed)

    def test_evaluate_feature_gates_enforces_perm_physics_and_collinearity(self):
        cands = ["fire_lag_1d", "fire_count_3d_lag", "fire_count_7d_lag", "days_since_last_fire", "oni_nino34"]
        perm_stats = {
            "fire_lag_1d": {"val_drop_pr_auc": 0.030, "val_drop_std": 0.002},
            "fire_count_3d_lag": {"val_drop_pr_auc": 0.012, "val_drop_std": 0.002},
            "fire_count_7d_lag": {"val_drop_pr_auc": 0.020, "val_drop_std": 0.002},
            "days_since_last_fire": {"val_drop_pr_auc": 0.015, "val_drop_std": 0.002},
            "oni_nino34": {"val_drop_pr_auc": 0.001, "val_drop_std": 0.003},  # <= std -> DROP
        }
        shap_corr = {
            "fire_lag_1d": 0.85,
            "fire_count_3d_lag": 0.70,
            "fire_count_7d_lag": 0.75,
            "days_since_last_fire": 0.40,  # diharapkan negatif (-1) -> terbalik -> DROP
            "oni_nino34": 0.20,
        }
        collinear = [
            {"feature_a": "fire_count_3d_lag", "feature_b": "fire_count_7d_lag", "pearson": 0.91, "spearman": 0.93}
        ]
        decisions = {
            d["feature"]: d
            for d in self.v3.evaluate_feature_gates(cands, perm_stats, shap_corr, collinear)
        }
        self.assertEqual(decisions["fire_lag_1d"]["decision"], "KEEP")
        self.assertEqual(decisions["fire_count_7d_lag"]["decision"], "KEEP")
        self.assertEqual(decisions["fire_count_3d_lag"]["decision"], "DROP")  # kalah kolinearitas dr 7d
        self.assertEqual(decisions["days_since_last_fire"]["decision"], "DROP")  # arah SHAP terbalik
        self.assertEqual(decisions["oni_nino34"]["decision"], "DROP")  # perm <= std

    @unittest.skipUnless(HAS_ML_STACK, "Memerlukan dependensi ML (numpy, pandas)")
    def test_group1_persistence_and_group2_climate_have_zero_temporal_leakage(self):
        # Dua zona berjarak ~22 km (< 75 km) dan satu zona jauh (~1000 km)
        zones_df = pd.DataFrame([
            {"zone_id": "Z001", "lat": -2.0, "lon": 113.0},
            {"zone_id": "Z002", "lat": -2.2, "lon": 113.0},
            {"zone_id": "Z003", "lat": -2.0, "lon": 122.0},
        ])
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        rows = []
        for d in dates:
            for z in ("Z001", "Z002", "Z003"):
                rows.append({"zone_id": z, "date": d, "fire": 0, "daily_hotspot_count": 0})
        df = pd.DataFrame(rows)
        # Api di Z001 pada hari ke-2 (2024-01-02 = 3 hotspot) & di Z002 pada hari ke-3 (2024-01-03 = 5 hotspot)
        df.loc[(df["zone_id"] == "Z001") & (df["date"] == "2024-01-02"), ["fire", "daily_hotspot_count"]] = [1, 3]
        df.loc[(df["zone_id"] == "Z002") & (df["date"] == "2024-01-03"), ["fire", "daily_hotspot_count"]] = [1, 5]

        res = self.v3.build_fire_persistence_features(df, zones_df, neighbor_radius_km=75.0)
        z1_d2 = res[(res["zone_id"] == "Z001") & (res["date"] == "2024-01-02")].iloc[0]
        z1_d3 = res[(res["zone_id"] == "Z001") & (res["date"] == "2024-01-03")].iloc[0]
        z1_d4 = res[(res["zone_id"] == "Z001") & (res["date"] == "2024-01-04")].iloc[0]
        z3_d4 = res[(res["zone_id"] == "Z003") & (res["date"] == "2024-01-04")].iloc[0]

        # Pada hari ke-2 (saat Z001 terbakar), fitur lag HARUS 0 (tidak boleh bocor dari hari berjalan!)
        self.assertEqual(int(z1_d2["fire_lag_1d"]), 0)
        self.assertEqual(float(z1_d2["fire_count_3d_lag"]), 0.0)
        self.assertEqual(int(z1_d2["days_since_last_fire"]), 30)

        # Pada hari ke-3, Z001 melihat api kemarinnya (lag=1, days_since=1), belum melihat api Z002 hari ke-3
        self.assertEqual(int(z1_d3["fire_lag_1d"]), 1)
        self.assertEqual(float(z1_d3["fire_count_3d_lag"]), 3.0)
        self.assertEqual(int(z1_d3["days_since_last_fire"]), 1)
        self.assertEqual(float(z1_d3["neighbor_hotspot_count_7d"]), 0.0)

        # Pada hari ke-4, Z001 melihat 5 hotspot tetangga Z002 dari hari ke-3; Z003 (jauh) tetap 0
        self.assertEqual(int(z1_d4["fire_lag_1d"]), 0)
        self.assertEqual(int(z1_d4["days_since_last_fire"]), 2)
        self.assertEqual(float(z1_d4["neighbor_hotspot_count_7d"]), 5.0)
        self.assertEqual(float(z3_d4["neighbor_hotspot_count_7d"]), 0.0)

        # Uji Grup 2: Januari 2024 wajib menempelkan nilai Desember 2023 (M-1), bukan Januari 2024
        clim_df = pd.DataFrame([
            {"year": 2023, "month": 12, "oni_nino34": 2.0, "dmi_iod": 0.9},
            {"year": 2024, "month": 1, "oni_nino34": 1.5, "dmi_iod": 0.4},
        ])
        with_clim = self.v3.attach_lagged_climate_indices(res, clim_df)
        self.assertAlmostEqual(float(with_clim["oni_nino34"].iloc[0]), 2.0, places=5)
        self.assertAlmostEqual(float(with_clim["dmi_iod"].iloc[0]), 0.9, places=5)

    def test_live_fire_persistence_and_island_mapping(self):
        from datetime import date

        self.assertEqual(self.v3.map_province_to_island("14"), "Sumatera")
        self.assertEqual(self.v3.map_province_to_island("62"), "Kalimantan")
        self.assertEqual(self.v3.map_province_to_island("35"), "Jawa-Bali-Nusra")
        self.assertEqual(self.v3.map_province_to_island("73"), "Sulawesi-Maluku")
        self.assertEqual(self.v3.map_province_to_island("93"), "Papua")

        zones = [
            {"zone_id": "Z001", "lat": -2.0, "lon": 113.0},
            {"zone_id": "Z002", "lat": -2.2, "lon": 113.0},  # ~22 km dari Z001
            {"zone_id": "Z003", "lat": -2.0, "lon": 122.0},  # jauh
        ]
        archive_rows = [
            {"zone_id": "Z001", "forecast_date": "2026-08-10", "observed_hotspot_count": 4, "observed_fire": True},
            {"zone_id": "Z002", "forecast_date": "2026-08-11", "observed_hotspot_count": 6, "observed_fire": True},
        ]
        # FIRMS aktif hari ini (2026-08-13) tidak boleh bocor ke <= H-1; tapi 2026-08-12 boleh
        active_counts = {
            ("Z001", "2026-08-12"): 2,
            ("Z001", "2026-08-13"): 99,
        }
        today_map = {"Z001": date(2026, 8, 13), "Z002": date(2026, 8, 13), "Z003": date(2026, 8, 13)}
        res = self.v3.compute_live_fire_persistence(zones, archive_rows, active_counts, today_map)

        self.assertEqual(res["Z001"]["fire_lag_1d"], 1)
        self.assertEqual(res["Z001"]["fire_count_7d_lag"], 6.0)  # 4 (Aug 10) + 2 (Aug 12), tanpa 99 (Aug 13)
        self.assertEqual(res["Z001"]["days_since_last_fire"], 1)
        self.assertEqual(res["Z001"]["neighbor_hotspot_count_7d"], 6.0)  # Z002 (Aug 11)

        self.assertEqual(res["Z002"]["fire_lag_1d"], 0)
        self.assertEqual(res["Z002"]["days_since_last_fire"], 2)  # Aug 13 - Aug 11
        self.assertEqual(res["Z003"]["days_since_last_fire"], 30)
        self.assertEqual(res["Z003"]["neighbor_hotspot_count_7d"], 0.0)

    @unittest.skipUnless(HAS_ML_STACK, "Memerlukan dependensi ML (numpy, pandas, scikit-learn)")
    def test_stratified_metrics_splits_by_year_and_island(self):
        import importlib

        train_mod = importlib.import_module("05_train_and_evaluate")
        df = pd.DataFrame([
            {"year": 2024, "province_id": "14", "fire": 1},
            {"year": 2024, "province_id": "14", "fire": 0},
            {"year": 2025, "province_id": "62", "fire": 1},
            {"year": 2025, "province_id": "62", "fire": 0},
        ])
        probs = np.array([0.8, 0.1, 0.7, 0.2])
        strat = self.v3.compute_stratified_metrics(df, probs, 0.19, train_mod.compute_classification_metrics)
        self.assertIn("2024", strat["by_year"])
        self.assertIn("2025", strat["by_year"])
        self.assertIn("Sumatera", strat["by_island"])
        self.assertIn("Kalimantan", strat["by_island"])
        self.assertEqual(strat["by_island"]["Sumatera"]["pr_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
