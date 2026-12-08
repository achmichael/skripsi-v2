import unittest

import pandas as pd

from core.config.config import FEATURE_SETS, ENERGY_COLS
from preprocessing.scenario_pipeline import candidate_features

LEAKAGE = {
    "Nominal_Token_Terakhir_Rp",
    "Frekuensi_Isi_Token_Per_Bulan",
    "Durasi_Dari_Frekuensi",
    "Rasio_Fisika_vs_Frekuensi",
    "Estimasi_kWh_Didapat",
    "Estimasi_Fisika_Durasi_Hari",
    "Kota/Kabupaten",
    "Kota",
    "Daya_Listrik_Rumah_VA",
    "Alat_Lain_Ada",
}


class TestFeatureSets(unittest.TestCase):
    def test_no_leakage(self):
        for name, features in FEATURE_SETS.items():
            self.assertFalse(set(features) & LEAKAGE, name)

    def test_watt_has_energy_without_raw_categories(self):
        features = FEATURE_SETS["watt"]
        self.assertTrue(set(ENERGY_COLS).issubset(features))
        self.assertFalse(any(
            "_Kategori" in c or "_Jenis" in c or c.endswith("_Jumlah")
            for c in features
        ))

    def test_ordinal_has_no_energy(self):
        self.assertFalse(any(
            c.endswith("_Energi_kWhPerHari") for c in FEATURE_SETS["ordinal"]
        ))

    def test_status_subsidi_dropped_when_constant(self):
        for capacity in ("1300", "2200"):
            raw = pd.read_csv(
                f"dataset/prabayar_{capacity}.csv", encoding="utf-8-sig"
            )
            _, dropped = candidate_features(raw, "ordinal")
            self.assertIn("Status_Subsidi_Listrik", dropped, capacity)

        raw = pd.read_csv("dataset/prabayar_900.csv", encoding="utf-8-sig")
        _, dropped = candidate_features(raw, "ordinal")
        self.assertNotIn("Status_Subsidi_Listrik", dropped)


if __name__ == "__main__":
    unittest.main()
