"""Fetch and cache CBR daily exchange rates (currency -> RUB) for salary normalization."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

CBR_JSON_URL = "https://www.cbr-xml-daily.ru/daily_json.js"

# Map hh.ru legacy currency codes to ISO codes used by CBR
HH_CURRENCY_ALIASES: dict[str, str] = {
    "RUR": "RUB",
    "RUB": "RUB",
    "BYR": "BYN",  # hh.ru historically uses BYR for Belarusian ruble
}


def fetch_cbr_rates(timeout_seconds: float = 15.0) -> dict[str, Any]:
    """Fetch RUB exchange rates from CBR daily JSON mirror."""
    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.get(CBR_JSON_URL)
        response.raise_for_status()
        payload = response.json()

    rates: dict[str, float] = {"RUB": 1.0, "RUR": 1.0}
    for code, entry in payload.get("Valute", {}).items():
        nominal = float(entry.get("Nominal", 1.0))
        value = float(entry["Value"])
        rates[code.upper()] = value / nominal

    # Add hh.ru alias for BYR -> BYN
    if "BYN" in rates:
        rates["BYR"] = rates["BYN"]

    return {
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "cbr_date": payload.get("Date"),
        "source": CBR_JSON_URL,
        "rates_to_rub": rates,
    }


def load_or_fetch_rates(cache_path: Path, force_refresh: bool = False) -> dict[str, float]:
    """Load cached FX rates or fetch a fresh snapshot from CBR."""
    if cache_path.exists() and not force_refresh:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return {k.upper(): float(v) for k, v in data["rates_to_rub"].items()}

    snapshot = fetch_cbr_rates()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {k.upper(): float(v) for k, v in snapshot["rates_to_rub"].items()}
