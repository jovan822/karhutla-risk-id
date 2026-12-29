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


if __name__ == "__main__":
    unittest.main()
