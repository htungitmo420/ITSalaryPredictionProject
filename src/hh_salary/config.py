"""Project paths, environment credentials, and YAML configuration loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "collection.yaml"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_interim: Path = PROJECT_ROOT / "data" / "interim"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    reports: Path = PROJECT_ROOT / "reports"
    token_cache: Path = PROJECT_ROOT / ".hh_token.json"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_raw,
            self.data_raw / "reference",
            self.data_interim,
            self.data_processed,
            self.reports / "figures",
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class HHCredentials:
    client_id: str
    client_secret: str
    user_agent: str
    access_token: str | None = None
    redirect_uri: str | None = None


def load_yaml_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_credentials(env_path: Path | None = None) -> HHCredentials:
    """Load hh.ru credentials from `.env` and environment variables."""
    load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)

    client_id = os.getenv("HH_CLIENT_ID", "").strip()
    client_secret = os.getenv("HH_CLIENT_SECRET", "").strip()
    user_agent = os.getenv("HH_USER_AGENT", "").strip()
    access_token = os.getenv("HH_ACCESS_TOKEN", "").strip() or None
    redirect_uri = os.getenv("HH_REDIRECT_URI", "").strip() or None

    if not user_agent or "your-email@example.com" in user_agent:
        raise ValueError(
            "Please set a valid HH_USER_AGENT in .env with your contact email, "
            'e.g. HH_USER_AGENT="ITMO-ML-Salary-Research/1.0 (you@example.com)".'
        )

    if not access_token and (
        not client_id
        or not client_secret
        or client_id == "your_client_id_here"
        or client_secret == "your_client_secret_here"
    ):
        raise ValueError(
            "Missing hh.ru API credentials. Copy `.env.example` to `.env` and fill in "
            "HH_CLIENT_ID and HH_CLIENT_SECRET (or HH_ACCESS_TOKEN)."
        )

    return HHCredentials(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
        access_token=access_token,
        redirect_uri=redirect_uri,
    )
