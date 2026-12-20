"""HeadHunter (hh.ru) OAuth 2.0 authentication and REST API client."""

from .auth import HHOAuthError, HHTokenManager
from .client import HHAPIError, HHClient

__all__ = ["HHAPIError", "HHClient", "HHOAuthError", "HHTokenManager"]
