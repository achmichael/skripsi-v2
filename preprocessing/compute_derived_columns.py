# https://www.telkomsel.com/jelajah/jelajah-lifestyle/token-listrik-100-ribu-berapa-kwh-ini-cara-hitungnya#section-Token%20Lama
import pandas as pd
import numpy as np
from core.config.config import (
    DAILY_USAGE_HOURS,
    AC_WATT_BY_PK,
    KULKAS_WATT_BY_SIZE,
    WEEKLY_USAGE_FREQUENCY,
    DAILY_DEVICE_WATT,
    WEEKLY_DEVICE_WATT,
    WEEKLY_DEVICE_DURATION_HOURS,
    OTHER_DEFAULT_WATT,
    OTHER_DEVICE_USAGE_DAILY_HOURS,
    ENERGY_COLS,
    PBJT_DEFAULT,
)
from utils.helper import calculate_rate, pbjt_rate

def compute_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def safe_float(val):
        try:
            return float(val) if pd.notna(val) else 0.0
        except (ValueError, TypeError):
            return 0.0

    devices = [
        ('Kulkas', 'always_on'),
        ('TV', 'daily'),
        ('AC', 'daily_with_pk'),
        ('Kipas', 'daily'),
        ('RiceCooker', 'daily'),
        ('MesinCuci', 'weekly'),
    ]

    for device, device_type in devices:
        jumlah_col = f"{device}_Jumlah"
        kategori_col = f"{device}_Kategori"
        kwh_col = f"{device}_Energi_kWhPerHari"

        if jumlah_col not in df.columns:
            continue

        jumlah = df[jumlah_col].apply(safe_float)

        if device_type == 'always_on':
            if kategori_col in df.columns:
                watt = df[kategori_col].map(KULKAS_WATT_BY_SIZE).fillna(
                    KULKAS_WATT_BY_SIZE.get("Tidak tahu", 100)
                )
            else:
                watt = 100.0

            jam = (jumlah > 0).astype(float) * 24.0
            wh_per_hari = jumlah * watt * jam

        elif device_type == 'daily_with_pk':
            pk_col = f"{device}_PK_Kategori"
            if pk_col in df.columns:
                watt = df[pk_col].map(AC_WATT_BY_PK).fillna(
                    AC_WATT_BY_PK.get("Tidak tahu", 700)
                )
            else:
                watt = 700.0

            if kategori_col in df.columns:
                jam = df[kategori_col].map(DAILY_USAGE_HOURS).fillna(0.0)
            else:
                jam = 0.0

            wh_per_hari = jumlah * watt * jam

        elif device_type == 'daily':
            watt = DAILY_DEVICE_WATT.get(device, 0)

            if kategori_col in df.columns:
                jam = df[kategori_col].map(DAILY_USAGE_HOURS).fillna(0.0)
            else:
                jam = 0.0

            wh_per_hari = jumlah * watt * jam

        elif device_type == 'weekly':
            watt = WEEKLY_DEVICE_WATT.get(device, 350)
            frekuensi_col = f"{device}_EstimasiFrekuensiPerMinggu"
            durasi_col = f"{device}_EstimasiDurasiSekaliPakaiJam"

            if kategori_col in df.columns:
                frekuensi = df[kategori_col].map(WEEKLY_USAGE_FREQUENCY).fillna(0.0)
            else:
                frekuensi = 0.0

            durasi = WEEKLY_DEVICE_DURATION_HOURS.get(device, 1.5)

            wh_per_hari = (jumlah * watt * frekuensi * durasi) / 7.0

            df[frekuensi_col] = frekuensi
            df[durasi_col] = durasi

        df[kwh_col] = (wh_per_hari / 1000.0).round(6)

    for idx in (1, 2, 3):
        prefix = f"Alat_Lain_{idx}"
        jumlah_col = f"{prefix}_Jumlah"
        if jumlah_col not in df.columns:
            continue

        jenis_col = f"{prefix}_Jenis"
        kategori_col = f"{prefix}_Kategori"

        jumlah = df[jumlah_col].apply(safe_float)

        if jenis_col in df.columns:
            watt = df[jenis_col].map(OTHER_DEFAULT_WATT).fillna(
                OTHER_DEFAULT_WATT["Lainnya"]
            )
        else:
            watt = 0.0

        if kategori_col in df.columns:
            jam = df[kategori_col].map(OTHER_DEVICE_USAGE_DAILY_HOURS).fillna(0.0)
        else:
            jam = 0.0

        wh_per_hari = jumlah * watt * jam

        df[f"{prefix}_Energi_kWhPerHari"] = (wh_per_hari / 1000.0).round(6)

    total_energi = sum(df[col] for col in ENERGY_COLS if col in df.columns)
    df["Total_Energi_Semua_kWhPerHari"] = total_energi

    if "Daya_Listrik_Rumah_VA" in df.columns:
        df["Tarif_PLN_Eksak_Rp"] = df.apply(calculate_rate, 1)
    else:
        df["Tarif_PLN_Eksak_Rp"] = 1444.70

    if "Kota/Kabupaten" in df.columns:
        pbjt = df.apply(
            lambda row: pbjt_rate(
                row["Kota/Kabupaten"], row.get("Daya_Listrik_Rumah_VA")
            ),
            axis=1,
        )
    else:
        pbjt = PBJT_DEFAULT

    if (
        "Nominal_Token_Terakhir_Rp" in df.columns
        and "Total_Energi_Semua_kWhPerHari" in df.columns
    ):
        df["PBJT_Rate"] = pbjt

        df["Nilai_Jual_Tenaga_Listrik"]=df["Nominal_Token_Terakhir_Rp"] / (1 + pbjt)
        # Perhitungan PBJT dihitung berdasarkan nilai jual tenaga listrik, bukan berdasarkan nominal token yang dibayarkan
        df["Estimasi_kWh_Didapat"] = (
            df["Nilai_Jual_Tenaga_Listrik"]
        ) / df["Tarif_PLN_Eksak_Rp"]

        # print('\n=== Estimasi kWh dari Nominal Token ===')
        # log_cols = ['Daya_Listrik_Rumah_VA', 'Status_Subsidi_Listrik', 'PBJT_Rate',
        #             'Nominal_Token_Terakhir_Rp', 'Tarif_PLN_Eksak_Rp', 'Estimasi_kWh_Didapat', 'Total_Energi_Semua_kWhPerHari', 'Nilai_Jual_Tenaga_Listrik']
        # available_cols = [c for c in log_cols if c in df.columns]
        # print(df[available_cols].head(10).to_string(index=False))

        df["Estimasi_Fisika_Durasi_Hari"] = (
            df["Estimasi_kWh_Didapat"] / df["Total_Energi_Semua_kWhPerHari"]
        )
    else:
        df["Estimasi_kWh_Didapat"] = 0.0
        df["Estimasi_Fisika_Durasi_Hari"] = 0.0

    if (
        "Estimasi_kWh_Didapat" in df.columns
        and "Token_Habis_Dalam_Hari" in df.columns
    ):
        days = df["Token_Habis_Dalam_Hari"].astype(float)
        df["Konsumsi_Implisit_kWhPerHari"] = (
            df["Estimasi_kWh_Didapat"] / days.clip(lower=1.0)
        )
    else:
        df["Konsumsi_Implisit_kWhPerHari"] = 0.0

    return df
