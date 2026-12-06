"""Preprocessing per-fold untuk eksperimen skenario S1..S4.

Semua statistik yang bergantung data (mode imputasi, frequency encoding)
di-fit HANYA pada DataFrame train fold, lalu diterapkan ke validation fold.
Kolom turunan energi bersifat deterministik sehingga aman dihitung per baris.
"""

import numpy as np
import pandas as pd

from core.config.config import (
    configs,
    FEATURE_SETS,
    ORDINAL_RANK_MAPS,
    ADD_TOTAL_KWH,
)
from preprocessing.compute_derived_columns import compute_derived_columns
from preprocessing.validation import validate_features
from utils.helper import mapping_categories, frequency_mapping, frequency_encode


class ScenarioPreprocessor:
    def __init__(self, feature_set, encoding):
        self.feature_set = feature_set
        self.encoding = encoding
        self.prep_cfg = configs["preprocessing"]
        self.nullable_cols = list(self.prep_cfg["nullable_cols"])
        self.frequency_cols = list(self.prep_cfg["frequency_cols"])
        self.modes = {}
        self.freq_map = {}

    def _prepare(self, df):
        out = df.copy()

        for col in self.nullable_cols:
            if col in out.columns:
                out[col] = out[col].mask(
                    out[col].isin(["Tidak tahu", "Tidak diisi"])
                )

        out = compute_derived_columns(out)

        if "Status_Subsidi_Listrik" in out.columns:
            out["Status_Subsidi_Listrik"] = out["Status_Subsidi_Listrik"].map({
                "Subsidi": 0,
                "Non Subsidi": 1,
            }).astype(float)

        return out

    def fit(self, df):
        prepared = self._prepare(df)

        for col in self.nullable_cols:
            if col in prepared.columns:
                mode_value = prepared[col].mode()
                if not mode_value.empty:
                    self.modes[col] = mode_value.iloc[0]

        self.freq_map = frequency_mapping(prepared, configs)
        return self

    def transform(self, df):
        out = self._prepare(df)

        for col, mode_value in self.modes.items():
            if col in out.columns:
                out[col] = out[col].fillna(mode_value)

        out = frequency_encode(out, self.freq_map)

        if self.encoding == "rank":
            for col, mapping in ORDINAL_RANK_MAPS.items():
                if col not in out.columns:
                    continue
                out[col] = out[col].map(mapping).fillna(0.0).astype(float)
        else:
            out = mapping_categories(out, configs)

        return out


def candidate_features(full_df, feature_set):
    """Fitur desain dikurangi fitur konstan (mis. Status_Subsidi di 1300/2200)."""
    design = FEATURE_SETS[feature_set]
    validate_features(design, f"{feature_set}_design")
    
    encoding = "rank" if feature_set == "ordinal" else "watt"
    pre = ScenarioPreprocessor(feature_set, encoding).fit(full_df)
    transformed = pre.transform(full_df)

    kept, dropped = [], []
    for col in design:
        if col not in transformed.columns:
            raise ValueError(f"Kolom fitur tidak ditemukan: {col}")
        if transformed[col].nunique(dropna=False) <= 1:
            dropped.append(col)
        else:
            kept.append(col)

    validate_features(kept, f"{feature_set}_after_constant_filter")
    return kept, dropped


def build_xy(df, feature_names, target, use_log=False):
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom fitur tidak ditemukan di dataset: {missing[:5]}")

    columns = list(feature_names)
    if ADD_TOTAL_KWH and "Total_Energi_Semua_kWhPerHari" in df.columns:
        columns = columns + ["Total_Energi_Semua_kWhPerHari"]

    x_df = df[columns].apply(pd.to_numeric, errors="coerce")
    if x_df.isna().any().any():
        bad_cols = x_df.columns[x_df.isna().any()].tolist()
        raise ValueError(f"Nilai non-numerik pada kolom: {bad_cols}")

    y_raw = df[target].astype(float).values
    y = np.log1p(np.maximum(y_raw, 0)).tolist() if use_log else y_raw.tolist()

    return x_df.values.tolist(), y, columns
