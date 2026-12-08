FORBIDDEN_FEATURES = {
    "Frekuensi_Isi_Token_Per_Bulan",
    "Durasi_Dari_Frekuensi",
    "Rasio_Fisika_vs_Frekuensi",
    "Fisika_vs_Frekuensi_Gap",
    "Rasio_Token_vs_Energi",
    "Energi_Per_Nominal",
    "Token_Nominal_Kategori",
    "Nominal_Token_Terakhir_Rp",
    "Tarif_PLN_Eksak_Rp",
    "Estimasi_Tarif_Per_kWh_Rp",
    "Estimasi_Biaya_Energi_Bulanan_Rp",
    "Total_Energi_Semua_kWhPerBulan",
    "Daya_x_TotalEnergi",
    "Jumlah_Anggota_Keluarga",
    "Daya_Listrik_Rumah_VA",
    "Estimasi_Fisika_Durasi_Hari",
}

def validate_features(feature_list, scenario_name):
    forbidden = set(feature_list) & FORBIDDEN_FEATURES
    if forbidden:
        raise ValueError(
            f"Skenario {scenario_name} mengandung fitur terlarang: {sorted(forbidden)}"
        )
    
    if "Estimasi_Fisika_Durasi_Hari" in feature_list:
        raise ValueError(
            f"Skenario {scenario_name}: Estimasi_Fisika_Durasi_Hari hanya untuk baseline, bukan fitur model"
        )
