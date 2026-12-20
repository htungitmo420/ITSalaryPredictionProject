"""CLI script to collect labeled and unlabeled IT vacancies from api.hh.ru."""

from __future__ import annotations

import argparse

from hh_salary.api import HHClient
from hh_salary.config import ProjectPaths, load_credentials, load_yaml_config
from hh_salary.data import VacancyCollector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect labeled & unlabeled IT vacancies from api.hh.ru (resumable JSONL)."
    )
    parser.add_argument(
        "--labeled",
        type=int,
        default=None,
        help="Target number of labeled vacancies (with salary). Defaults to configs/collection.yaml.",
    )
    parser.add_argument(
        "--unlabeled",
        type=int,
        default=None,
        help="Target number of unlabeled vacancies (without salary). Defaults to configs/collection.yaml.",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Skip GET /vacancies/{id} calls (faster, but omits full descriptions & key_skills).",
    )
    parser.add_argument(
        "--use-proxy",
        action="store_true",
        help="Use Windows/environment HTTP proxy (disabled by default to avoid VPN TLS EOF drops).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config()
    api_cfg = cfg["api"]
    col_cfg = cfg["collection"]
    paths = ProjectPaths()
    creds = load_credentials()

    target_labeled = args.labeled if args.labeled is not None else int(col_cfg["target_labeled"])
    target_unlabeled = (
        args.unlabeled if args.unlabeled is not None else int(col_cfg["target_unlabeled"])
    )
    fetch_details = not args.no_details and bool(col_cfg.get("fetch_full_details", True))

    trust_env = args.use_proxy or bool(api_cfg.get("use_system_proxy", False))

    with HHClient(
        credentials=creds,
        base_url=api_cfg["base_url"],
        token_url=api_cfg["token_url"],
        timeout_seconds=api_cfg["timeout_seconds"],
        min_request_interval_seconds=api_cfg["min_request_interval_seconds"],
        max_retries=api_cfg["max_retries"],
        backoff_base_seconds=api_cfg["backoff_base_seconds"],
        trust_env=trust_env,
    ) as client:
        collector = VacancyCollector(client=client, paths=paths, collection_cfg=col_cfg)
        it_roles = collector.save_reference_snapshots()
        print(f"Found {len(it_roles)} IT professional roles in category {col_cfg['it_category_id']}.")

        if target_labeled > 0:
            n_labeled = collector.collect(
                only_with_salary=True,
                target_count=target_labeled,
                output_path=paths.data_raw / "vacancies_labeled.jsonl",
                it_roles=it_roles,
                fetch_full_details=fetch_details,
            )
            print(f"Labeled collection complete: {n_labeled} vacancies saved.")

        if target_unlabeled > 0:
            n_unlabeled = collector.collect(
                only_with_salary=False,
                target_count=target_unlabeled,
                output_path=paths.data_raw / "vacancies_unlabeled.jsonl",
                it_roles=it_roles,
                fetch_full_details=fetch_details,
            )
            print(f"Unlabeled collection complete: {n_unlabeled} vacancies saved.")


if __name__ == "__main__":
    main()
