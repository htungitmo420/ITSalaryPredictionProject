"""Data collection, FX normalization, cleaning, and leakage prevention."""

from .cbr import fetch_cbr_rates, load_or_fetch_rates
from .cleaning import (
    build_cleaned_dataframe,
    mask_salary_mentions,
    normalize_salary,
    strip_html,
)
from .collector import VacancyCollector

__all__ = [
    "VacancyCollector",
    "build_cleaned_dataframe",
    "fetch_cbr_rates",
    "load_or_fetch_rates",
    "mask_salary_mentions",
    "normalize_salary",
    "strip_html",
]
