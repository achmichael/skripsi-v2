from pydantic import BaseModel, Field, field_validator
from typing import List, Literal, Optional

Scenario = Literal["default", "S1_watt_all", "S2_watt_fs", "S3_ordinal_all", "S4_ordinal_fs"]

class Appliance(BaseModel):
    name: str = Field(..., description="Nama perangkat")
    jumlah: int = Field(..., ge=0, le=10, description="Jumlah unit")
    kategori: str = Field(..., description="Kategori penggunaan")

class PredictionInput(BaseModel):
    capacity: Literal["900", "1300", "2200"] = Field(..., description="Daya listrik rumah (VA)")
    scenario: Scenario = Field(default="default", description="Skenario model (default=pipeline lama)")
    kota: str = Field(..., description="Kota/Kabupaten")
    status_subsidi: Literal["Subsidi", "Non Subsidi"] = Field(..., description="Status subsidi listrik")
    nominal_token: int = Field(..., ge=20000, le=5000000, description="Nominal token (Rp)")

    # Appliances
    kulkas_jumlah: int = Field(0, ge=0, le=10)
    kulkas_kategori: str = "Tidak ada"

    tv_jumlah: int = Field(0, ge=0, le=10)
    tv_kategori: str = "Tidak ada / tidak digunakan"

    ac_jumlah: int = Field(0, ge=0, le=10)
    ac_pk: str = "Tidak ada AC"
    ac_kategori: str = "Tidak ada / tidak digunakan"

    kipas_jumlah: int = Field(0, ge=0, le=10)
    kipas_kategori: str = "Tidak ada / tidak digunakan"

    rice_cooker_jumlah: int = Field(0, ge=0, le=10)
    rice_cooker_kategori: str = "Tidak ada / tidak digunakan"

    mesin_cuci_jumlah: int = Field(0, ge=0, le=10)
    mesin_cuci_kategori: str = "Tidak ada / tidak digunakan"

    # Peralatan lain (3 slot, sesuai kolom Alat_Lain_1..3)
    alat_lain_1_jumlah: int = Field(0, ge=0, le=3)
    alat_lain_1_jenis: str = "Tidak diisi"
    alat_lain_1_kategori: str = "Tidak ada / tidak digunakan"

    alat_lain_2_jumlah: int = Field(0, ge=0, le=3)
    alat_lain_2_jenis: str = "Tidak diisi"
    alat_lain_2_kategori: str = "Tidak ada / tidak digunakan"

    alat_lain_3_jumlah: int = Field(0, ge=0, le=3)
    alat_lain_3_jenis: str = "Tidak diisi"
    alat_lain_3_kategori: str = "Tidak ada / tidak digunakan"

class PredictionOutput(BaseModel):
    predicted_days: float = Field(..., description="Prediksi durasi token (hari)")
    capacity: str = Field(..., description="Daya yang dipilih")
    scenario: str = Field(..., description="Skenario yang digunakan")
    model_version: str = Field(..., description="Versi model")

class FieldSchema(BaseModel):
    name: str
    label: str
    type: str
    unit: Optional[str] = None
    min: Optional[int | float] = None
    max: Optional[int | float] = None
    required: bool = True
    help_text: Optional[str] = None
    options: Optional[List[str]] = None
    default: Optional[str | int] = None

class FormSchema(BaseModel):
    capacity: str
    fields: List[FieldSchema]
