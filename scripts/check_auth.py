"""Smoke test: verify hh.ru OAuth credentials and fetch 3 sample IT vacancies."""

from __future__ import annotations

from hh_salary.api import HHClient
from hh_salary.config import load_credentials, load_yaml_config


def main() -> None:
    cfg = load_yaml_config()
    api_cfg = cfg["api"]
    creds = load_credentials()

    with HHClient(
        credentials=creds,
        base_url=api_cfg["base_url"],
        token_url=api_cfg["token_url"],
        timeout_seconds=api_cfg["timeout_seconds"],
        min_request_interval_seconds=api_cfg["min_request_interval_seconds"],
        trust_env=bool(api_cfg.get("use_system_proxy", False)),
    ) as client:
        token = client.token_manager.get_token()
        print(f"[OK] Obtained hh.ru OAuth access token (length={len(token)}).")

        it_roles = client.get_it_role_ids(cfg["collection"]["it_category_id"])
        print(f"[OK] Loaded {len(it_roles)} IT professional roles from /professional_roles.")

        sample = client.search_vacancies(
            professional_role=it_roles[0][0],
            area="2",  # Saint Petersburg
            only_with_salary=True,
            per_page=3,
            page=0,
        )
        print(
            f"[OK] Search /vacancies returned found={sample.get('found')} "
            f"for role='{it_roles[0][1]}' in SPb."
        )
        for item in sample.get("items", []):
            sal = item.get("salary_range") or item.get("salary") or {}
            print(
                f"  - [{item['id']}] {item['name']} | "
                f"salary={sal.get('from')}..{sal.get('to')} {sal.get('currency')} "
                f"(gross={sal.get('gross')})"
            )


if __name__ == "__main__":
    main()
