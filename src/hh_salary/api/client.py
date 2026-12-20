"""Rate-limited, retry-safe REST client for api.hh.ru."""

from __future__ import annotations

import random
import time
from contextlib import suppress
from typing import Any, Self

import httpx

from hh_salary.api.auth import HHTokenManager
from hh_salary.config import HHCredentials


class HHAPIError(RuntimeError):
    """Raised on non-recoverable HeadHunter API errors."""

    def __init__(self, status_code: int, message: str, payload: Any = None) -> None:
        super().__init__(f"hh.ru API error (HTTP {status_code}): {message}")
        self.status_code = status_code
        self.payload = payload


class HHClient:
    """Synchronous HTTP client for read-only hh.ru vacancy collection."""

    def __init__(
        self,
        credentials: HHCredentials,
        base_url: str = "https://api.hh.ru",
        token_url: str = "https://api.hh.ru/token",
        timeout_seconds: float = 20.0,
        min_request_interval_seconds: float = 0.30,
        max_retries: int = 6,
        backoff_base_seconds: float = 2.0,
        trust_env: bool = True,
    ) -> None:
        self.credentials = credentials
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.min_request_interval = min_request_interval_seconds
        self.max_retries = max_retries
        self.backoff_base = backoff_base_seconds
        self.trust_env = trust_env
        self._last_request_ts = 0.0

        self.token_manager = HHTokenManager(
            credentials=credentials,
            token_url=token_url,
            timeout_seconds=timeout_seconds,
            trust_env=trust_env,
        )
        self._client = self._build_client()

    def _build_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            trust_env=self.trust_env,
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
                keepalive_expiry=15.0,
            ),
            headers={
                "HH-User-Agent": self.credentials.user_agent,
                "User-Agent": self.credentials.user_agent,
                "Accept": "application/json",
            },
        )

    def reset_connection(self) -> None:
        """Close and recreate the underlying HTTP pool to recover from stale TLS/proxy EOFs."""
        with suppress(httpx.HTTPError, OSError):
            self._client.close()
        self._client = self._build_client()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _sleep_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        remaining = self.min_request_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _get(
        self,
        endpoint: str,
        params: dict[str, Any] | list[tuple[str, Any]] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any] | list[Any]:
        token = self.token_manager.get_token() if require_auth else None
        refreshed_once = False

        for attempt in range(self.max_retries + 1):
            self._sleep_for_rate_limit()
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            self._last_request_ts = time.monotonic()

            try:
                response = self._client.get(endpoint, params=params, headers=headers)
            except httpx.RequestError as exc:
                self.reset_connection()
                if attempt >= self.max_retries:
                    raise HHAPIError(0, f"Network error after retries: {exc}") from exc
                self._backoff_sleep(attempt)
                continue

            if response.status_code == 200:
                return response.json()

            if response.status_code == 401 and require_auth and not refreshed_once:
                token = self.token_manager.get_token(force_refresh=True)
                refreshed_once = True
                continue

            if response.status_code == 403:
                payload = self._safe_json(response)
                errors = payload.get("errors", []) if isinstance(payload, dict) else []
                error_types = {e.get("type") for e in errors if isinstance(e, dict)}
                if "captcha_required" in error_types:
                    raise HHAPIError(
                        403,
                        "hh.ru requested CAPTCHA verification. Slow down request rate "
                        "(increase min_request_interval_seconds) and resume later.",
                        payload=payload,
                    )
                raise HHAPIError(403, response.text[:400], payload=payload)

            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(float(retry_after))
                else:
                    self._backoff_sleep(attempt)
                continue

            raise HHAPIError(response.status_code, response.text[:400], self._safe_json(response))

        raise HHAPIError(0, "Exhausted retries without a valid response.")

    def _backoff_sleep(self, attempt: int) -> None:
        delay = self.backoff_base * (2**attempt) + random.uniform(0.1, 0.7)
        time.sleep(delay)

    @staticmethod
    def _safe_json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            return response.text

    def get_dictionaries(self) -> dict[str, Any]:
        result = self._get("/dictionaries", require_auth=True)
        assert isinstance(result, dict)
        return result

    def get_areas(self) -> list[dict[str, Any]]:
        result = self._get("/areas", require_auth=True)
        assert isinstance(result, list)
        return result

    def get_professional_roles(self) -> dict[str, Any]:
        result = self._get("/professional_roles", require_auth=True)
        assert isinstance(result, dict)
        return result

    def get_it_role_ids(self, category_id: str = "11") -> list[tuple[str, str]]:
        """Return list of (role_id, role_name) for the IT category ('11')."""
        roles_doc = self.get_professional_roles()
        for category in roles_doc.get("categories", []):
            if str(category.get("id")) == str(category_id):
                return [
                    (str(role["id"]), str(role["name"]))
                    for role in category.get("roles", [])
                ]
        raise HHAPIError(
            404, f"Professional role category id='{category_id}' not found in /professional_roles."
        )

    def search_vacancies(
        self,
        *,
        professional_role: str | list[str] | None = None,
        area: str | None = None,
        experience: str | None = None,
        only_with_salary: bool = False,
        date_from: str | None = None,
        date_to: str | None = None,
        page: int = 0,
        per_page: int = 100,
        text: str | None = None,
    ) -> dict[str, Any]:
        params: list[tuple[str, Any]] = [
            ("page", page),
            ("per_page", min(per_page, 100)),
        ]
        if professional_role is not None:
            if isinstance(professional_role, list):
                for role_id in professional_role:
                    params.append(("professional_role", role_id))
            else:
                params.append(("professional_role", professional_role))
        if area is not None:
            params.append(("area", area))
        if experience is not None:
            params.append(("experience", experience))
        if only_with_salary:
            params.append(("only_with_salary", "true"))
        if date_from is not None:
            params.append(("date_from", date_from))
        if date_to is not None:
            params.append(("date_to", date_to))
        if text is not None:
            params.append(("text", text))

        result = self._get("/vacancies", params=params, require_auth=True)
        assert isinstance(result, dict)
        return result

    def get_vacancy(self, vacancy_id: str | int) -> dict[str, Any]:
        result = self._get(f"/vacancies/{vacancy_id}", require_auth=True)
        assert isinstance(result, dict)
        return result
