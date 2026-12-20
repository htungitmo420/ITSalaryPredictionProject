"""HTML stripping, salary normalization (FX + Gross->Net), leakage masking, and deduplication."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from hh_salary.data.cbr import HH_CURRENCY_ALIASES

_WHITESPACE_RE = re.compile(r"\s+")

# Regex patterns to mask salary mentions leaked inside job descriptions.
# Designed to catch Russian/English salary phrases while preserving years (2025),
# library versions (3.12), and team sizes.
_SALARY_PATTERNS: list[re.Pattern[str]] = [
    # Explicit currency amounts: "250 000 руб", "от 180 000 ₽", "3 500 USD", "$4,500", "200к руб"
    re.compile(
        r"(?ix)"
        r"(?:\b(?:от|до|from|up\s+to)\s+)?"
        r"(?:[$€₽]\s*\d[\d\s.,]{1,10}(?:\s*[-–—]\s*[$€₽]?\s*\d[\d\s.,]{1,10})?(?:\s*[kк]\b)?"
        r"|\b\d[\d\s.,]{1,10}(?:\s*[-–—]\s*\d[\d\s.,]{1,10})?\s*"
        r"(?:тыс\.?\s*(?:руб\.?|р\.?|₽)|[kк]\s*(?:руб\.?|р\.?|₽|rub|usd|eur)?|"
        r"руб(?:лей|ля|\.)?|₽|rub|usd|eur|долл(?:аров|\.)?|евро)\b)"
    ),
    # Keyword-anchored salary figures without currency symbol:
    # "оклад 180 000", "зп от 200к", "з/п 150-200 тыс", "зарплата от 220000"
    re.compile(
        r"(?ix)"
        r"\b(оклад|зп|з/п|зарплат[аыуе]|доход|вилк[аиуе]|компенсаци[яию]|salary|compensation)"
        r"(\s*(?:[:—–-]|от|до|в\s+размере|составляет)?\s*)"
        r"\d[\d\s.,]{1,10}(?:\s*[-–—до]+\s*\d[\d\s.,]{1,10})?"
        r"(?:\s*(?:тыс\.?|[kк]|руб\.?|р\.?|₽|net|gross|на\s+руки))?"
    ),
]


def strip_html(raw_html: str | None) -> str:
    """Convert hh.ru HTML vacancy description to normalized plain text."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "lxml")
    text = soup.get_text(separator=" ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def mask_salary_mentions(text: str) -> str:
    """Mask explicit salary figures inside job description text to prevent target leakage."""
    if not text:
        return ""
    masked = _SALARY_PATTERNS[0].sub("[SALARY]", text)
    masked = _SALARY_PATTERNS[1].sub(r"\1 [SALARY]", masked)
    return _WHITESPACE_RE.sub(" ", masked).strip()


def normalize_salary(
    salary_obj: dict[str, Any] | None,
    rates_to_rub: dict[str, float],
    gross_to_net_multiplier: float = 0.87,
) -> dict[str, Any]:
    """Convert hh.ru `salary_range` (or legacy `salary`) object to monthly Net RUB."""
    empty = {
        "has_salary": False,
        "salary_mode": None,
        "salary_currency_orig": None,
        "salary_is_gross": None,
        "salary_bound_type": "none",
        "salary_from_net_rub": np.nan,
        "salary_to_net_rub": np.nan,
        "salary_net_rub": np.nan,
    }
    if not salary_obj:
        return empty

    raw_from = salary_obj.get("from")
    raw_to = salary_obj.get("to")
    mode_obj = salary_obj.get("mode") or {}
    salary_mode = mode_obj.get("id") if isinstance(mode_obj, dict) else None
    currency = (salary_obj.get("currency") or "RUR").upper()
    currency_norm = HH_CURRENCY_ALIASES.get(currency, currency)

    if raw_from is None and raw_to is None:
        return empty

    rate = rates_to_rub.get(currency) or rates_to_rub.get(currency_norm)
    if rate is None:
        return {**empty, "salary_mode": salary_mode, "salary_currency_orig": currency}

    is_gross = salary_obj.get("gross")
    tax_mult = gross_to_net_multiplier if is_gross is True else 1.0

    net_from = float(raw_from) * rate * tax_mult if raw_from is not None else np.nan
    net_to = float(raw_to) * rate * tax_mult if raw_to is not None else np.nan

    if not np.isnan(net_from) and not np.isnan(net_to):
        # Guard against rare swapped bounds from employer typos
        if net_from > net_to:
            net_from, net_to = net_to, net_from
        bound_type = "both"
        target = 0.5 * (net_from + net_to)
    elif not np.isnan(net_from):
        bound_type = "from_only"
        target = net_from
    else:
        bound_type = "to_only"
        target = net_to

    return {
        "has_salary": True,
        "salary_mode": salary_mode,
        "salary_currency_orig": currency,
        "salary_is_gross": is_gross,
        "salary_bound_type": bound_type,
        "salary_from_net_rub": net_from,
        "salary_to_net_rub": net_to,
        "salary_net_rub": target,
    }


def _dedup_fingerprint(employer_id: str | None, title: str, description: str) -> str:
    """Fingerprint (employer, normalized title, description prefix) to catch cross-city reposts."""
    norm_title = re.sub(r"\W+", " ", title.lower()).strip()
    norm_desc = re.sub(r"\W+", " ", description.lower()).strip()[:400]
    raw = f"{employer_id or 'unknown'}|{norm_title}|{norm_desc}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def parse_vacancy_record(
    record: dict[str, Any],
    rates_to_rub: dict[str, float],
    gross_to_net_multiplier: float = 0.87,
) -> dict[str, Any]:
    """Flatten one raw hh.ru vacancy JSON object into a tabular + text record."""
    employer = record.get("employer") or {}
    area = record.get("area") or {}
    experience = record.get("experience") or {}
    schedule = record.get("schedule") or {}
    employment = record.get("employment_form") or record.get("employment") or {}
    work_formats = [wf.get("id") for wf in (record.get("work_format") or []) if wf.get("id")]
    work_formats_set = set(work_formats)
    work_schedules = [
        ws.get("id") for ws in (record.get("work_schedule_by_days") or []) if ws.get("id")
    ]
    working_hours = [
        wh.get("id") for wh in (record.get("working_hours") or []) if wh.get("id")
    ]
    roles = record.get("professional_roles") or []
    skills = [s["name"].strip() for s in (record.get("key_skills") or []) if s.get("name")]

    raw_desc = record.get("description")
    if not raw_desc:
        snippet = record.get("snippet") or {}
        raw_desc = " ".join(
            part for part in (snippet.get("requirement"), snippet.get("responsibility")) if part
        )

    title = (record.get("name") or "").strip()
    desc_plain = strip_html(raw_desc)
    desc_masked = mask_salary_mentions(desc_plain)
    title_masked = mask_salary_mentions(title)

    salary_obj = record.get("salary_range") or record.get("salary")
    salary_info = normalize_salary(
        salary_obj,
        rates_to_rub=rates_to_rub,
        gross_to_net_multiplier=gross_to_net_multiplier,
    )

    employer_id = str(employer.get("id")) if employer.get("id") is not None else None
    return {
        "vacancy_id": str(record["id"]),
        "published_at": record.get("published_at"),
        "title": title,
        "title_masked": title_masked,
        "description_plain": desc_plain,
        "description_masked": desc_masked,
        "description_len": len(desc_masked),
        "salary_leaked_in_text": desc_masked != desc_plain or title_masked != title,
        "area_id": str(area.get("id")) if area.get("id") is not None else None,
        "area_name": area.get("name"),
        "employer_id": employer_id,
        "employer_name": employer.get("name"),
        "employer_trusted": employer.get("trusted"),
        "employer_accredited_it": employer.get("accredited_it_employer"),
        "experience_id": experience.get("id"),
        "schedule_id": schedule.get("id") or (work_schedules[0] if work_schedules else None),
        "employment_id": employment.get("id"),
        "work_formats": "|".join(work_formats) if work_formats else None,
        "working_hours": "|".join(working_hours) if working_hours else None,
        "is_remote": "REMOTE" in work_formats_set,
        "is_hybrid": "HYBRID" in work_formats_set,
        "is_on_site": "ON_SITE" in work_formats_set,
        "is_internship": bool(record.get("internship", False)),
        "primary_role_id": str(roles[0]["id"]) if roles else None,
        "primary_role_name": roles[0].get("name") if roles else None,
        "all_role_ids": "|".join(str(r["id"]) for r in roles if r.get("id")),
        "key_skills": "|".join(skills),
        "n_key_skills": len(skills),
        "has_test": bool(record.get("has_test", False)),
        "archived": bool(record.get("archived", False)),
        "dedup_hash": _dedup_fingerprint(employer_id, title, desc_plain),
        **salary_info,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_cleaned_dataframe(
    raw_records: list[dict[str, Any]],
    rates_to_rub: dict[str, float],
    *,
    require_salary: bool = True,
    gross_to_net_multiplier: float = 0.87,
    min_net_rub: float = 15_000.0,
    max_net_rub: float = 1_500_000.0,
    min_description_chars: int = 50,
) -> pd.DataFrame:
    """Parse, clean, filter outliers, and deduplicate raw hh.ru vacancy records."""
    if not raw_records:
        return pd.DataFrame()

    rows = [
        parse_vacancy_record(
            rec,
            rates_to_rub=rates_to_rub,
            gross_to_net_multiplier=gross_to_net_multiplier,
        )
        for rec in raw_records
    ]
    df = pd.DataFrame(rows)

    # Deduplicate by exact vacancy_id first, then by (employer, title, description) repost hash
    df = df.drop_duplicates(subset=["vacancy_id"], keep="first")
    df = df.drop_duplicates(subset=["dedup_hash"], keep="first")

    # Drop empty / stub descriptions
    df = df[df["description_len"] >= min_description_chars]

    if require_salary:
        df = df[df["has_salary"] & df["salary_net_rub"].notna()]
        # Keep only monthly salaries (exclude HOUR, SHIFT, SERVICE, FLY_IN_FLY_OUT)
        df = df[df["salary_mode"].isna() | (df["salary_mode"] == "MONTH")]
        df = df[df["salary_net_rub"].between(min_net_rub, max_net_rub)]
        df["log_salary_net_rub"] = np.log1p(df["salary_net_rub"])
    else:
        df = df[~df["has_salary"]]

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    return df.reset_index(drop=True)
