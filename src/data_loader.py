"""Data loading, metadata, and cleaning utilities for Adult Census Income."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "adult.csv"
UCI_ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

RAW_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

EDUCATION_ORDER = [
    "Preschool",
    "1st-4th",
    "5th-6th",
    "7th-8th",
    "9th",
    "10th",
    "11th",
    "12th",
    "HS-grad",
    "Some-college",
    "Assoc-voc",
    "Assoc-acdm",
    "Bachelors",
    "Masters",
    "Prof-school",
    "Doctorate",
]

EDUCATION_MAP: dict[str, int] = {name: idx + 1 for idx, name in enumerate(EDUCATION_ORDER)}

MODEL_NUMERIC_FEATURES = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "net_capital",
]

MODEL_CATEGORICAL_FEATURES = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

TARGET_COLUMN = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

FEATURE_DESCRIPTIONS: list[dict[str, str]] = [
    {"Fitur": "age", "Tipe": "Numerik", "Deskripsi": "Usia individu (tahun)"},
    {"Fitur": "workclass", "Tipe": "Kategorikal", "Deskripsi": "Kategori pekerjaan/sektor (Private, Self-emp, Gov, dll.)"},
    {"Fitur": "fnlwgt", "Tipe": "Numerik", "Deskripsi": "Bobot sampling sensus (di-drop saat pemodelan individu)"},
    {"Fitur": "education", "Tipe": "Kategorikal", "Deskripsi": "Tingkat pendidikan terakhir (1-to-1 dengan education_num)"},
    {"Fitur": "education_num", "Tipe": "Numerik (Ordinal)", "Deskripsi": "Representasi numerik tingkat pendidikan (1=Preschool .. 16=Doctorate)"},
    {"Fitur": "marital_status", "Tipe": "Kategorikal", "Deskripsi": "Status pernikahan individu"},
    {"Fitur": "occupation", "Tipe": "Kategorikal", "Deskripsi": "Jenis pekerjaan/jabatan spesifik"},
    {"Fitur": "relationship", "Tipe": "Kategorikal", "Deskripsi": "Peran individu dalam keluarga/rumah tangga"},
    {"Fitur": "race", "Tipe": "Kategorikal", "Deskripsi": "Kelompok ras"},
    {"Fitur": "sex", "Tipe": "Kategorikal", "Deskripsi": "Jenis kelamin (Male / Female)"},
    {"Fitur": "capital_gain", "Tipe": "Numerik", "Deskripsi": "Keuntungan modal investasi (USD)"},
    {"Fitur": "capital_loss", "Tipe": "Numerik", "Deskripsi": "Kerugian modal investasi (USD)"},
    {"Fitur": "hours_per_week", "Tipe": "Numerik", "Deskripsi": "Jam kerja rata-rata per minggu"},
    {"Fitur": "native_country", "Tipe": "Kategorikal", "Deskripsi": "Negara asal individu"},
    {"Fitur": "income", "Tipe": "Target (Biner)", "Deskripsi": "Kelas pendapatan tahunan: <=50K atau >50K"},
]


def load_raw_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Adult Census Income CSV locally or fall back to UCI repository."""
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(UCI_ADULT_URL, names=RAW_COLUMNS, sep=r",\s*", engine="python")
        df.to_csv(data_path, index=False)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def get_data_quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute raw data quality diagnostics including '?' placeholders and duplicates."""
    qmark_counts = (df == "?").sum()
    nan_counts = df.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Kolom": df.columns,
            "Tipe Data": df.dtypes.astype(str).values,
            "Missing ('?')": qmark_counts.values,
            "Missing (NaN)": nan_counts.values,
            "Total Missing": (qmark_counts + nan_counts).values,
        }
    )
    missing_df["Persentase (%)"] = (missing_df["Total Missing"] / len(df) * 100).round(2)
    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "total_missing_cells": int(missing_df["Total Missing"].sum()),
        "missing_table": missing_df.sort_values("Total Missing", ascending=False).reset_index(drop=True),
    }


def prepare_features_df(
    df: pd.DataFrame,
    missing_strategy: str = "most_frequent",
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Clean raw census records and engineer features for modeling."""
    cleaned = df.copy()
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    cleaned = cleaned.replace("?", np.nan)
    if missing_strategy == "unknown":
        for col in MODEL_CATEGORICAL_FEATURES:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].fillna("Unknown")

    if "education_num" not in cleaned.columns and "education" in cleaned.columns:
        cleaned["education_num"] = cleaned["education"].map(EDUCATION_MAP).fillna(9).astype(int)

    cleaned["capital_gain"] = pd.to_numeric(cleaned["capital_gain"], errors="coerce").fillna(0)
    cleaned["capital_loss"] = pd.to_numeric(cleaned["capital_loss"], errors="coerce").fillna(0)
    cleaned["net_capital"] = cleaned["capital_gain"] - cleaned["capital_loss"]
    return cleaned


def build_single_input_df(
    age: int,
    workclass: str,
    education: str,
    marital_status: str,
    occupation: str,
    relationship: str,
    race: str,
    sex: str,
    capital_gain: int,
    capital_loss: int,
    hours_per_week: int,
    native_country: str,
) -> pd.DataFrame:
    """Construct a single-row model-ready DataFrame from UI form inputs."""
    edu_num = EDUCATION_MAP.get(education, 9)
    record = {
        "age": int(age),
        "workclass": workclass,
        "education": education,
        "education_num": int(edu_num),
        "marital_status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital_gain": int(capital_gain),
        "capital_loss": int(capital_loss),
        "hours_per_week": int(hours_per_week),
        "native_country": native_country,
        "net_capital": int(capital_gain) - int(capital_loss),
    }
    return pd.DataFrame([record])
