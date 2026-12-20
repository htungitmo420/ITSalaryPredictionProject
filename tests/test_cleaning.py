"""Unit tests for salary normalization, HTML stripping, leakage masking, and deduplication."""

import math

import pytest

from hh_salary.data.cleaning import (
    build_cleaned_dataframe,
    mask_salary_mentions,
    normalize_salary,
    strip_html,
)

FX_RATES = {"RUB": 1.0, "RUR": 1.0, "USD": 100.0, "EUR": 110.0}


def test_strip_html_removes_tags_and_normalizes_whitespace() -> None:
    html = "<p>Senior <b>Python</b> Developer</p><ul><li>FastAPI</li><li>PostgreSQL</li></ul>"
    assert strip_html(html) == "Senior Python Developer FastAPI PostgreSQL"


def test_normalize_salary_gross_to_net_and_midpoint() -> None:
    sal = {"from": 200_000, "to": 300_000, "currency": "RUR", "gross": True}
    out = normalize_salary(sal, rates_to_rub=FX_RATES, gross_to_net_multiplier=0.87)
    assert out["has_salary"] is True
    assert out["salary_bound_type"] == "both"
    assert math.isclose(out["salary_from_net_rub"], 174_000.0)
    assert math.isclose(out["salary_to_net_rub"], 261_000.0)
    assert math.isclose(out["salary_net_rub"], 217_500.0)


def test_normalize_salary_usd_net_from_only() -> None:
    sal = {"from": 3000, "to": None, "currency": "USD", "gross": False}
    out = normalize_salary(sal, rates_to_rub=FX_RATES)
    assert out["salary_bound_type"] == "from_only"
    assert math.isclose(out["salary_net_rub"], 300_000.0)


@pytest.mark.parametrize(
    ("raw_text", "must_not_contain", "must_preserve"),
    [
        (
            "Ищем Python 3.12 разработчика в команду из 15 человек. Оклад 250 000 руб на руки.",
            "250 000",
            "3.12",
        ),
        (
            "ЗП от 180к до 220к, опыт работы с 2024 года.",
            "180к",
            "2024",
        ),
        (
            "Compensation: $4,500 monthly, Docker and Kubernetes required.",
            "4,500",
            "Kubernetes",
        ),
    ],
)
def test_mask_salary_mentions_removes_leaks_but_keeps_non_salary_numbers(
    raw_text: str, must_not_contain: str, must_preserve: str
) -> None:
    masked = mask_salary_mentions(raw_text)
    assert "[SALARY]" in masked
    assert must_not_contain not in masked
    assert must_preserve in masked


def test_build_cleaned_dataframe_deduplicates_reposts_and_filters_outliers() -> None:
    base_desc = "<p>Разработка backend сервисов на Python, FastAPI, PostgreSQL и Kafka.</p>"
    records = [
        {
            "id": "1",
            "name": "Python Developer",
            "description": base_desc + " Оклад 200 000 руб.",
            "employer": {"id": "emp_1", "name": "Acme"},
            "area": {"id": "1", "name": "Москва"},
            "experience": {"id": "between1And3"},
            "salary": {"from": 200_000, "to": 200_000, "currency": "RUR", "gross": False},
            "key_skills": [{"name": "Python"}, {"name": "FastAPI"}],
        },
        # Same employer + title + description reposted in another city -> should deduplicate
        {
            "id": "2",
            "name": "Python Developer",
            "description": base_desc + " Оклад 200 000 руб.",
            "employer": {"id": "emp_1", "name": "Acme"},
            "area": {"id": "2", "name": "Санкт-Петербург"},
            "experience": {"id": "between1And3"},
            "salary": {"from": 200_000, "to": 200_000, "currency": "RUR", "gross": False},
            "key_skills": [{"name": "Python"}],
        },
        # Outlier typo salary (500 RUB) -> should be filtered out
        {
            "id": "3",
            "name": "Go Developer",
            "description": base_desc + " Go, gRPC, Docker.",
            "employer": {"id": "emp_2", "name": "Beta"},
            "area": {"id": "2", "name": "Санкт-Петербург"},
            "experience": {"id": "between3And6"},
            "salary": {"from": 500, "to": None, "currency": "RUR", "gross": False},
            "key_skills": [{"name": "Go"}],
        },
        # Non-monthly (HOUR) salary_range -> should be filtered out
        {
            "id": "4",
            "name": "Python Tutor",
            "description": base_desc + " Hourly mentoring sessions.",
            "employer": {"id": "emp_3", "name": "Gamma"},
            "area": {"id": "2", "name": "Санкт-Петербург"},
            "experience": {"id": "between1And3"},
            "salary_range": {
                "from": 25_000,
                "to": None,
                "currency": "RUR",
                "gross": False,
                "mode": {"id": "HOUR"},
            },
            "key_skills": [{"name": "Python"}],
        },
        # New 2026 salary_range + employment_form + work_format schema -> kept
        {
            "id": "5",
            "name": "ML Engineer",
            "description": base_desc + " PyTorch, Transformers, NLP.",
            "employer": {"id": "emp_4", "name": "Delta"},
            "area": {"id": "1", "name": "Москва"},
            "experience": {"id": "between3And6"},
            "employment_form": {"id": "FULL"},
            "work_format": [{"id": "REMOTE"}, {"id": "HYBRID"}],
            "salary_range": {
                "from": 250_000,
                "to": 350_000,
                "currency": "RUR",
                "gross": False,
                "mode": {"id": "MONTH"},
            },
            "key_skills": [{"name": "PyTorch"}],
        },
    ]

    df = build_cleaned_dataframe(records, rates_to_rub=FX_RATES, require_salary=True)
    assert len(df) == 2
    assert list(df["vacancy_id"]) == ["1", "5"]
    assert bool(df.loc[0, "salary_leaked_in_text"]) is True
    assert "200 000" not in df.loc[0, "description_masked"]
    assert df.loc[1, "employment_id"] == "FULL"
    assert bool(df.loc[1, "is_remote"]) is True
    assert bool(df.loc[1, "is_hybrid"]) is True
    assert math.isclose(df.loc[1, "salary_net_rub"], 300_000.0)
