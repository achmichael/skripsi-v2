from typing import Any

PBJT_DEFAULT = 0.10

PBJT_CITY = {
    "Bandung": 0.08,
    "Banjarmasin": 0.10,
    "Bantul": 0.10,
    "Batam": 0.07,
    "Bekasi": 0.10,
    "Bogor": 0.10,
    "Bojonegoro": 0.10,
    "Cimahi": 0.09,
    "Cirebon": 0.10,
    "Denpasar": 0.10,
    "Depok": {
        "250 - 1.000 VA": 0.03,
        "1.001 - 3.500 VA": 0.04,
        "> 3.500 VA": 0.07
    },
    "Gresik": 0.10,
    "Jakarta Barat": 0.03,
    "Jakarta Pusat": 0.03,
    "Jakarta Selatan": 0.03,
    "Jakarta Timur": 0.03,
    "Jakarta Utara": 0.03,
    "Jember": 0.10,
    "Kediri": 0.10,
    "Lamongan": 0.10,
    "Madiun": 0.10,
    "Makassar": 0.10,
    "Malang": 0.10,
    "Medan": 0.10,
    "Mojokerto": 0.10,
    "Palembang": 0.10,
    "Pamekasan": 0.10,
    "Pasuruan": 0.10,
    "Pekanbaru": 0.10,
    "Pontianak": 0.10,
    "Probolinggo": 0.10,
    "Purwokerto": 0.10,
    "Semarang": 0.10,
    "Sidoarjo": 0.10,
    "Sleman": 0.10,
    "Solo": 0.10,
    "Surabaya": 0.10,
    "Tangerang": 0.10,
    "Tangerang Selatan": 0.10,
    "Yogyakarta": 0.10
}

PROFILE = [
    "Jumlah_Anggota_Keluarga", "Nominal_Token_Terakhir_Rp", "Frekuensi_Isi_Token_Per_Bulan"
]

DEVICES = [
    "Kulkas",
    "AC",
    "Kipas",
    "TV",
    "RiceCooker",
    "MesinCuci",
    "Other"
]

TOKEN_BEHAVIOR = [
    "Nominal_Token_Terakhir_Rp",
    "Frekuensi_Isi_Token_Per_Bulan",
]

FEATURE_EXTRACTION = [
    "Durasi_Dari_Frekuensi", "Rasio_Fisika_vs_Frekuensi",
]

KULKAS = [ # LG
    "Kulkas_Jumlah", "Kulkas_Kategori", "Kulkas_Energi_kWhPerHari",
]

TV = [ # Konstan 60 watt (Samsung)
    "TV_Jumlah", "TV_Kategori", "TV_Energi_kWhPerHari",
]

AC = [ # Daikin Indonesia
    "AC_Jumlah", "AC_PK_Kategori", "AC_Kategori", "AC_Energi_kWhPerHari",
]

KIPAS = [ # Panasonic (48W)
    "Kipas_Jumlah", "Kipas_Kategori", "Kipas_Energi_kWhPerHari",
]

RICE_COOKER = [ # Panasonic (400 W)
    "RiceCooker_Jumlah", "RiceCooker_Kategori", "RiceCooker_Energi_kWhPerHari",
]

MESIN_CUCI = [ # SHARP ES-M8500XT-SA (170 W)
    "MesinCuci_Jumlah", "MesinCuci_Kategori", "MesinCuci_Energi_kWhPerHari",
]

REDUNDANT_WITH_ENERGY = [
    "Kulkas_EstimasiWattPerUnit", "Kulkas_EstimasiJamPerHari",
    "TV_EstimasiWattPerUnit", "TV_EstimasiJamPerHari",
    "AC_EstimasiWattPerUnit", "AC_EstimasiJamPerHari",
    "Kipas_EstimasiWattPerUnit", "Kipas_EstimasiJamPerHari",
    "RiceCooker_EstimasiWattPerUnit", "RiceCooker_EstimasiJamPerHari",
    "MesinCuci_EstimasiWattPerUnit", "MesinCuci_EstimasiFrekuensiPerMinggu",
    "MesinCuci_EstimasiDurasiSekaliPakaiJam",
]

ENERGY_COLS = [
    "Kulkas_Energi_kWhPerHari", "TV_Energi_kWhPerHari", "AC_Energi_kWhPerHari",
    "Kipas_Energi_kWhPerHari", "RiceCooker_Energi_kWhPerHari", "MesinCuci_Energi_kWhPerHari",
    "Alat_Lain_1_Energi_kWhPerHari", "Alat_Lain_2_Energi_kWhPerHari", "Alat_Lain_3_Energi_kWhPerHari"
]

ACCUMULATE_ENERGY = ["Total_Energi_Semua_kWhPerHari"]


ALAT_LAIN_1 = [
    "Alat_Lain_1_Jenis", "Alat_Lain_1_Jumlah", "Alat_Lain_1_Kategori",
    "Alat_Lain_1_Energi_kWhPerHari",
]

ALAT_LAIN_2 = [
    "Alat_Lain_2_Jenis", "Alat_Lain_2_Jumlah", "Alat_Lain_2_Kategori",
    "Alat_Lain_2_Energi_kWhPerHari",
]

ALAT_LAIN_3 = [
    "Alat_Lain_3_Jenis", "Alat_Lain_3_Jumlah", "Alat_Lain_3_Kategori",
    "Alat_Lain_3_Energi_kWhPerHari",
]

OTHER_DEVICES = ALAT_LAIN_1 + ALAT_LAIN_2 + ALAT_LAIN_3

# ---------------------------------------------------------------------------
# Feature sets untuk 4 skenario uji (S1..S4).
# Leakage TIDAK dimasukkan: Nominal_Token_Terakhir_Rp,
# Frekuensi_Isi_Token_Per_Bulan, Durasi_Dari_Frekuensi,
# Rasio_Fisika_vs_Frekuensi, Estimasi_kWh_Didapat,
# Estimasi_Fisika_Durasi_Hari, Kota/Kabupaten, Daya_Listrik_Rumah_VA.
# Alat_Lain_Ada juga tidak dipakai.
# ---------------------------------------------------------------------------

PROFILE_FEATURES = list(PROFILE) + ["Status_Subsidi_Listrik"]

CONTEXT_TOKEN = ["Estimasi_kWh_Didapat", "Status_Subsidi_Listrik"]

WATT_FEATURES = CONTEXT_TOKEN + list(ACCUMULATE_ENERGY)

ORDINAL_FEATURES = CONTEXT_TOKEN + [
    "Kulkas_Jumlah", "Kulkas_Kategori",
    "TV_Jumlah", "TV_Kategori",
    "AC_Jumlah", "AC_PK_Kategori", "AC_Kategori",
    "Kipas_Jumlah", "Kipas_Kategori",
    "RiceCooker_Jumlah", "RiceCooker_Kategori",
    "MesinCuci_Jumlah", "MesinCuci_Kategori",
    "Alat_Lain_1_Jenis", "Alat_Lain_1_Jumlah", "Alat_Lain_1_Kategori",
    "Alat_Lain_2_Jenis", "Alat_Lain_2_Jumlah", "Alat_Lain_2_Kategori",
    "Alat_Lain_3_Jenis", "Alat_Lain_3_Jumlah", "Alat_Lain_3_Kategori",
]

FEATURE_SETS = {
    "watt": WATT_FEATURES,
    "ordinal": ORDINAL_FEATURES,
}

SCENARIOS = {
    "S1_watt_all":    {"feature_set": "watt",    "feature_selection": False},
    "S2_watt_fs":     {"feature_set": "watt",    "feature_selection": True},
    "S3_ordinal_all": {"feature_set": "ordinal", "feature_selection": False},
    "S4_ordinal_fs":  {"feature_set": "ordinal", "feature_selection": True},
}

# Total_kWh_per_hari tidak ditambahkan secara default.
ADD_TOTAL_KWH = False

# "rank" -> ordinal murni 0..n-1 menurut intensitas/ukuran/PK.
# "midpoint" -> perilaku lama (watt untuk AC/Kulkas, titik tengah jam untuk intensitas).
ORDINAL_ENCODING = "rank"

# Integrated Gradients top-k feature selection (S2/S4).
IG_TOP_K = 5
IG_STEPS = 50

# ---------------------------------------------------------------------------
# Encoding rank murni (bukan watt / bukan jam). Urutan = intensitas/ukuran/PK.
# ---------------------------------------------------------------------------

_INTENSITY_RANK = {
    "Tidak ada / tidak digunakan": 0,
    "Jarang, kurang dari 2 jam per hari": 1,
    "Sedang, sekitar 2-5 jam per hari": 2,
    "Sering, sekitar 6-10 jam per hari": 3,
    "Sangat sering, lebih dari 10 jam per hari": 4,
}

_WEEKLY_RANK = {
    "Tidak ada / tidak digunakan": 0,
    "Jarang, 1-2 kali per minggu": 1,
    "Sedang, 3-4 kali per minggu": 2,
    "Sering, 5-6 kali per minggu": 3,
    "Sangat sering, hampir setiap hari": 4,
}

_OTHER_RANK = {
    "Tidak diisi": 0,
    "Jarang, 1-2 kali per minggu": 1,
    "Sedang, 3-4 kali per minggu": 2,
    "Sering, hampir setiap hari": 3,
    "Sangat sering, setiap hari dan cukup lama": 4,
}

_KULKAS_RANK = {
    "Tidak ada": 0,
    "Tidak tahu": 0,
    "Kecil / 1 pintu": 1,
    "Sedang / 2 pintu": 2,
    "Besar / side by side": 3,
}

_AC_PK_RANK = {
    "Tidak ada AC": 0,
    "Tidak tahu": 0,
    "1/2 PK": 1,
    "3/4 PK": 2,
    "1 PK": 3,
    "1.5 PK": 4,
    "2 PK atau lebih": 5,
    "2 PK": 5,
}

ORDINAL_RANK_MAPS = {
    "Kulkas_Kategori": _KULKAS_RANK,
    "TV_Kategori": _INTENSITY_RANK,
    "AC_PK_Kategori": _AC_PK_RANK,
    "AC_Kategori": _INTENSITY_RANK,
    "Kipas_Kategori": _INTENSITY_RANK,
    "RiceCooker_Kategori": _INTENSITY_RANK,
    "MesinCuci_Kategori": _WEEKLY_RANK,
    "Alat_Lain_1_Kategori": _OTHER_RANK,
    "Alat_Lain_2_Kategori": _OTHER_RANK,
    "Alat_Lain_3_Kategori": _OTHER_RANK,
}

# Backward-compat: daftar fitur tunggal lama tidak lagi dipakai pipeline baru.
# Nilai ini bebas leakage dan hanya untuk pemanggil lama (train.py/predict.py).
FEATURES = list(WATT_FEATURES)

COMMON = {
    "layer_sizes": None,
    "min_delta": 1e-5, # 0.00001
    "lr_decay": 0.001,
    "clip_value": 5.0,
    "batch_size": 16,
    "target_label": "durasi token (hari)",
    "target": "Token_Habis_Dalam_Hari"
}

DAILY_USAGE_HOURS = {
    "Tidak ada / tidak digunakan": 0.0,
    "Jarang, kurang dari 2 jam per hari": 1.0,
    "Sedang, sekitar 2-5 jam per hari": 3.5,
    "Sering, sekitar 6-10 jam per hari": 8.0,
    "Sangat sering, lebih dari 10 jam per hari": 12.0,
}

AC_WATT_BY_PK = {
    "Tidak ada AC": 0,
    "1/2 PK": 380,
    "3/4 PK": 615,
    "1 PK": 900,
    "1.5 PK": 1190,
    "2 PK atau lebih": 1520,
    "Tidak tahu": 0,
}

KULKAS_WATT_BY_SIZE = {
    "Tidak ada": 0,
    "Kecil / 1 pintu": 60,
    "Sedang / 2 pintu": 90,
    "Besar / side by side": 170,
    "Tidak tahu": 0,
}

WEEKLY_USAGE_FREQUENCY = {
    "Tidak ada / tidak digunakan": 0.0,
    "Jarang, 1-2 kali per minggu": 1.5,
    "Sedang, 3-4 kali per minggu": 3.5,
    "Sering, 5-6 kali per minggu": 5.5,
    "Sangat sering, hampir setiap hari": 7.0,
}

OTHER_DEFAULT_WATT = {
    "Pompa air": 250,
    "Setrika": 350,
    "Dispenser": 350,
    "Komputer/Laptop": 100,
    "Oven/Microwave": 700,
    "Blender/Mixer": 250,
    "Charger HP/perangkat kecil": 20,
    "Lainnya": 150,
    "Tidak diisi": 0,
}

OTHER_DEVICE_USAGE_DAILY_HOURS = {
    "Tidak diisi": 0.0,
    "Tidak ada / tidak digunakan": 0.0,
    "Jarang, kurang dari 2 jam per hari": 1.0,
    "Sedang, sekitar 2-5 jam per hari": 3.5,
    "Sering, sekitar 6-10 jam per hari": 8.0,
    "Sangat sering, lebih dari 10 jam per hari": 12.0,
    "Jarang, 1-2 kali per minggu": 0.3,
    "Sedang, 3-4 kali per minggu": 0.6,
    "Sering, hampir setiap hari": 1.0,
    "Sangat sering, setiap hari dan cukup lama": 3.0,
}

OTHER_DEVICE_WEEKLY_FREQ = {
    "Jarang, 1-2 kali per minggu": 1.5,
    "Sedang, 3-4 kali per minggu": 3.5,
    "Sering, 5-6 kali per minggu": 5.5,
    "Sangat sering, hampir setiap hari": 7.0
}

OTHER_DEVICE_SESSION_HOURS = {
    "Setrika": 1,
}

DAILY_DEVICE_WATT = {
    "TV": 60,
    "Kipas": 48,
    "RiceCooker": 400,
}

WEEKLY_DEVICE_WATT = {
    "MesinCuci": 170,
}

WEEKLY_DEVICE_DURATION_HOURS = {
    "MesinCuci": 1, # Satu siklus mode normal
}

NONE_CATEGORY_ALIASES = frozenset({
    "tidak ada",
    "tidak ada ac",
    "tidak ada / tidak digunakan",
    "tidak digunakan",
    "tidak diisi",
})


configs: dict[str, Any] = {
    "models_config": {
        "900": {
            **COMMON,
            "dataset_path": "dataset/prabayar_900.csv",
            "model_path": "results/prabayar_900/models/model_prabayar_900.json",
            "metrics_dir": "results/prabayar_900/metrics",
            "hidden_layers": [64, 4],
            "learning_rate": 0.05,
            "patience": 50,
            "l2_lambda": 0.0001,
            "use_log_transform": False,
            "batch_size": 16,
            "clip_value": 5.0,
            "features": list(FEATURES),
        },
        "1300": {
            **COMMON,
            "dataset_path": "dataset/prabayar_1300.csv",
            "model_path": "results/prabayar_1300/models/model_prabayar_1300.json",
            "metrics_dir": "results/prabayar_1300/metrics",
            "hidden_layers": [8],
            "learning_rate": 0.05,
            "patience": 50,
            "l2_lambda": 0.00,
            "use_log_transform": False,
            "batch_size": 8,
            "clip_value": 1.0,
            "features": list(FEATURES),
        },
        "2200": {
            **COMMON,
            "dataset_path": "dataset/prabayar_2200.csv",
            "model_path": "results/prabayar_2200/models/model_prabayar_2200.json",
            "metrics_dir": "results/prabayar_2200/metrics",
            "hidden_layers": [32, 16],
            "learning_rate": 0.05,
            "patience": 50,
            "l2_lambda": 0.001,
            "use_log_transform": False,
            "batch_size": 8,
            "clip_value": 1.0,
            "features": list(FEATURES),
        }
    },
    "preprocessing": {
        "nullable_cols": [
            "Kulkas_Kategori",
            "Alat_Lain_1_Kategori",
            "Alat_Lain_2_Kategori",
            "Alat_Lain_3_Kategori"
        ],
        "mapping_categories": {
            "watt": {
                "AC_PK_Kategori": {
                    "Tidak ada AC": 0,
                    "Tidak tahu": 0,
                    "1/2 PK": 380,
                    "3/4 PK": 615,
                    "1 PK": 900,
                    "1.5 PK": 1190,
                    "2 PK atau lebih": 1520,
                },
                "Kulkas_Kategori": {
                    "Tidak ada": 0,
                    "Tidak tahu": 0,
                    "Kecil / 1 pintu": 60, # 60 watt
                    "Sedang / 2 pintu": 90, # 80 watt
                    "Besar / side by side": 170,
                },
            },
            "intensity": {
                "TV_Kategori": {
                    "Tidak ada / tidak digunakan": 0,
                    "Jarang, kurang dari 2 jam per hari": 1,
                    "Sedang, sekitar 2-5 jam per hari": 3.5,
                    "Sering, sekitar 6-10 jam per hari": 8,
                    "Sangat sering, lebih dari 10 jam per hari": 12,
                },
                "AC_Kategori": {
                    "Tidak ada / tidak digunakan": 0,
                    "Jarang, kurang dari 2 jam per hari": 1,
                    "Sedang, sekitar 2-5 jam per hari": 3.5,
                    "Sering, sekitar 6-10 jam per hari": 8,
                    "Sangat sering, lebih dari 10 jam per hari": 12,
                },
                "Kipas_Kategori": {
                    "Tidak ada / tidak digunakan": 0,
                    "Jarang, kurang dari 2 jam per hari": 1,
                    "Sedang, sekitar 2-5 jam per hari": 3.5,
                    "Sering, sekitar 6-10 jam per hari": 8,
                    "Sangat sering, lebih dari 10 jam per hari": 12,
                },
                "RiceCooker_Kategori": {
                    "Tidak ada / tidak digunakan": 0,
                    "Jarang, kurang dari 2 jam per hari": 1,
                    "Sedang, sekitar 2-5 jam per hari": 3.5,
                    "Sering, sekitar 6-10 jam per hari": 8,
                    "Sangat sering, lebih dari 10 jam per hari": 12,
                },
                "MesinCuci_Kategori": {
                    "Tidak ada / tidak digunakan": 0,
                    "Jarang, 1-2 kali per minggu": 1,
                    "Sedang, 3-4 kali per minggu": 2,
                    "Sering, 5-6 kali per minggu": 3,
                    "Sangat sering, hampir setiap hari": 4,
                },
                "Alat_Lain_1_Kategori": {
                    "Tidak diisi": 0,
                    "Jarang, 1-2 kali per minggu": 1,
                    "Sedang, 3-4 kali per minggu": 2,
                    "Sering, hampir setiap hari": 3,
                    "Sangat sering, setiap hari dan cukup lama": 4,
                },
                "Alat_Lain_2_Kategori": {
                    "Tidak diisi": 0,
                    "Jarang, 1-2 kali per minggu": 1,
                    "Sedang, 3-4 kali per minggu": 2,
                    "Sering, hampir setiap hari": 3,
                    "Sangat sering, setiap hari dan cukup lama": 4,
                },
                "Alat_Lain_3_Kategori": {
                    "Tidak diisi": 0,
                    "Jarang, 1-2 kali per minggu": 1,
                    "Sedang, 3-4 kali per minggu": 2,
                    "Sering, hampir setiap hari": 3,
                    "Sangat sering, setiap hari dan cukup lama": 4,
                },
            },
            # "Alat_Lain_Ada": {
            #     "Tidak": 0,
            #     "Ya": 1,
            # },
        },
        "no_scaling_cols": [
            "Kulkas_Kategori",
            "TV_Kategori",
            "AC_PK_Kategori",
            "AC_Kategori",
            "Kipas_Kategori",
            "RiceCooker_Kategori",
            "MesinCuci_Kategori",
            "Alat_Lain_1_Jenis",
            "Alat_Lain_1_Kategori",
            "Alat_Lain_2_Jenis",
            "Alat_Lain_2_Kategori",
            "Alat_Lain_3_Jenis",
            "Alat_Lain_3_Kategori",
            "Status_Subsidi_Listrik",
        ],
        "missing_value_strategy": ["mode", "IQR", "clear"],
        "frequency_cols": [
            "Alat_Lain_1_Jenis",
            "Alat_Lain_2_Jenis",
            "Alat_Lain_3_Jenis"
        ],
        "frequency_categories": {
            "Alat_Lain_1_Jenis": [
                "Charger HP/perangkat kecil",
                "Blender/Mixer",
                "Setrika",
                "Dispenser",
                "Komputer/Laptop",
                "Pompa air",
                "Oven/Microwave",
                "Lainnya",
            ],
            "Alat_Lain_2_Jenis": [
                "Charger HP/perangkat kecil",
                "Blender/Mixer",
                "Setrika",
                "Dispenser",
                "Komputer/Laptop",
                "Pompa air",
                "Oven/Microwave",
                "Lainnya",
            ],
            "Alat_Lain_3_Jenis": [
                "Charger HP/perangkat kecil",
                "Blender/Mixer",
                "Setrika",
                "Dispenser",
                "Komputer/Laptop",
                "Pompa air",
                "Oven/Microwave",
                "Lainnya",
            ],
        },
    }
}
