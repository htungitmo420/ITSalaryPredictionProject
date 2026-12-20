"""OAuth 2.0 application-token manager for api.hh.ru."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from hh_salary.config import HHCredentials, ProjectPaths


class HHOAuthError(RuntimeError):
    """Raised when obtaining an OAuth access token from hh.ru fails."""


@dataclass
class TokenInfo:
    access_token: str
    token_type: str = "bearer"
    expires_at: float | None = None

    def is_expired(self, leeway_seconds: float = 60.0) -> bool:
        if self.expires_at is None:
            return False
        return time.time() >= (self.expires_at - leeway_seconds)


class HHTokenManager:
    """Manages hh.ru application access tokens via `client_credentials` grant."""

    def __init__(
        self,
        credentials: HHCredentials,
        token_url: str = "https://api.hh.ru/token",
        cache_path: Path | None = None,
        timeout_seconds: float = 20.0,
        trust_env: bool = True,
    ) -> None:
        self.credentials = credentials
        self.token_url = token_url
        self.cache_path = cache_path or ProjectPaths().token_cache
        self.timeout_seconds = timeout_seconds
        self.trust_env = trust_env
        self._cached: TokenInfo | None = None

    def get_token(self, force_refresh: bool = False) -> str:
        """Return a valid Bearer access token, requesting a new one if needed."""
        if self.credentials.access_token and not force_refresh:
            return self.credentials.access_token

        if not force_refresh:
            if self._cached and not self._cached.is_expired():
                return self._cached.access_token
            disk_token = self._load_from_disk()
            if disk_token and not disk_token.is_expired():
                self._cached = disk_token
                return disk_token.access_token

        token_info = self._request_client_credentials_token()
        self._cached = token_info
        self._save_to_disk(token_info)
        return token_info.access_token

    def _request_client_credentials_token(self) -> TokenInfo:
        headers = {
            "HH-User-Agent": self.credentials.user_agent,
            "User-Agent": self.credentials.user_agent,
            "Content-Type": "application/x-www-form-urlencoded",
        }
        payload = {
            "grant_type": "client_credentials",
            "client_id": self.credentials.client_id,
            "client_secret": self.credentials.client_secret,
        }

        with httpx.Client(timeout=self.timeout_seconds, trust_env=self.trust_env) as client:
            response = client.post(self.token_url, headers=headers, data=payload)

        if response.status_code != 200:
            raise HHOAuthError(
                f"Failed to obtain hh.ru access token (HTTP {response.status_code}): "
                f"{response.text[:400]}"
            )

        data = response.json()
        access_token = data.get("access_token")
        if not access_token:
            raise HHOAuthError(f"Token response missing 'access_token': {data}")

        expires_in = data.get("expires_in")
        expires_at = (time.time() + float(expires_in)) if expires_in is not None else None
        return TokenInfo(
            access_token=access_token,
            token_type=data.get("token_type", "bearer"),
            expires_at=expires_at,
        )

    def _load_from_disk(self) -> TokenInfo | None:
        if not self.cache_path.exists():
            return None
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if raw.get("client_id") != self.credentials.client_id:
                return None
            return TokenInfo(
                access_token=raw["access_token"],
                token_type=raw.get("token_type", "bearer"),
                expires_at=raw.get("expires_at"),
            )
        except (OSError, KeyError, json.JSONDecodeError):
            return None

    def _save_to_disk(self, token_info: TokenInfo) -> None:
        payload = {
            "client_id": self.credentials.client_id,
            "access_token": token_info.access_token,
            "token_type": token_info.token_type,
            "expires_at": token_info.expires_at,
        }
        try:
            self.cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass
