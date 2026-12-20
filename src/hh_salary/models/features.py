"""Leakage-free feature preparation for Tabular-only and Tabular+Text salary models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_COLS = [
    "experience_id",
    "primary_role_id",
    "area_grouped",
    "employment_id",
    "schedule_id",
]

NUM_COLS = [
    "is_moscow",
    "is_spb",
    "is_capital",
    "is_remote",
    "is_hybrid",
    "is_on_site",
    "is_internship",
    "employer_trusted_num",
    "employer_accredited_num",
    "has_test_num",
    "n_key_skills",
    "description_len",
    "log_description_len",
    "title_len",
]


def add_inference_features(
    df: pd.DataFrame,
    top_areas: list[str] | None = None,
    n_top_areas: int = 25,
) -> tuple[pd.DataFrame, list[str]]:
    """Create inference-safe engineered tabular & text columns."""
    out = df.copy()

    area_str = out["area_id"].fillna("missing").astype(str)
    if top_areas is None:
        top_areas = area_str.value_counts().head(n_top_areas).index.tolist()

    out["area_grouped"] = area_str.where(area_str.isin(top_areas), "other")
    out["is_moscow"] = (area_str == "1").astype(float)
    out["is_spb"] = (area_str == "2").astype(float)
    out["is_capital"] = area_str.isin(["1", "2"]).astype(float)

    for col in ("is_remote", "is_hybrid", "is_on_site", "is_internship"):
        out[col] = out[col].fillna(False).astype(float)

    out["employer_trusted_num"] = out["employer_trusted"].fillna(False).astype(float)
    out["employer_accredited_num"] = out["employer_accredited_it"].fillna(False).astype(float)
    out["has_test_num"] = out["has_test"].fillna(False).astype(float)

    out["title_masked"] = out["title_masked"].fillna("").astype(str)
    out["description_masked"] = out["description_masked"].fillna("").astype(str)
    out["key_skills_text"] = (
        out["key_skills"].fillna("").astype(str).str.replace("|", " ; ", regex=False)
    )
    out["title_len"] = out["title_masked"].str.len().astype(float)
    out["description_len"] = out["description_len"].fillna(0).astype(float)
    out["log_description_len"] = np.log1p(out["description_len"])
    out["n_key_skills"] = out["n_key_skills"].fillna(0).astype(float)

    for col in CAT_COLS:
        out[col] = out[col].fillna("missing").astype(str)

    return out, top_areas


def build_sklearn_preprocessor(
    *,
    include_text: bool,
    max_title_features: int = 3000,
    max_desc_features: int = 15000,
    max_skill_features: int = 1500,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for Tabular-only or Tabular+Text models."""
    transformers: list[tuple[str, object, object]] = [
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", min_frequency=5),
            CAT_COLS,
        ),
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            ),
            NUM_COLS,
        ),
        (
            "skills",
            TfidfVectorizer(
                max_features=max_skill_features,
                min_df=3,
                token_pattern=r"[^;]+",
                lowercase=True,
            ),
            "key_skills_text",
        ),
    ]

    if include_text:
        transformers.extend(
            [
                (
                    "title_tfidf",
                    TfidfVectorizer(
                        max_features=max_title_features,
                        min_df=3,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                    "title_masked",
                ),
                (
                    "desc_tfidf",
                    TfidfVectorizer(
                        max_features=max_desc_features,
                        min_df=5,
                        max_df=0.85,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                    "description_masked",
                ),
            ]
        )

    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)
