"""Unit tests for stratified round-robin VacancyCollector and proportional quota allocation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hh_salary.config import ProjectPaths
from hh_salary.data.collector import VacancyCollector, compute_proportional_quotas


class FakeHHClient:
    """In-memory stub simulating api.hh.ru search & detail endpoints."""

    def __init__(self, slices_data: dict[tuple[str, str], list[dict[str, Any]]]) -> None:
        self.slices_data = slices_data
        self.by_id = {
            str(item["id"]): item
            for items in slices_data.values()
            for item in items
        }

    def search_vacancies(
        self,
        *,
        professional_role: str | None = None,
        experience: str | None = None,
        page: int = 0,
        per_page: int = 100,
        **_: Any,
    ) -> dict[str, Any]:
        items = self.slices_data.get((str(professional_role), str(experience)), [])
        start = page * per_page
        chunk = items[start : start + per_page]
        pages = max(1, (len(items) + per_page - 1) // per_page) if items else 0
        return {"found": len(items), "pages": pages, "page": page, "items": chunk}

    def get_vacancy(self, vacancy_id: str | int) -> dict[str, Any]:
        item = dict(self.by_id[str(vacancy_id)])
        item["description"] = f"<p>Full description for {vacancy_id}</p>"
        return item


def _make_paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        root=tmp_path,
        data_raw=tmp_path / "data" / "raw",
        data_interim=tmp_path / "data" / "interim",
        data_processed=tmp_path / "data" / "processed",
        reports=tmp_path / "reports",
        token_cache=tmp_path / ".hh_token.json",
    )


def test_compute_proportional_quotas_sums_to_target_and_keeps_small_slices() -> None:
    counts = {"big": 1000, "medium": 300, "tiny": 10, "empty": 0}
    quotas = compute_proportional_quotas(counts, target_total=100)
    assert sum(quotas.values()) == 100
    assert quotas["empty"] == 0
    assert quotas["tiny"] >= 1
    assert quotas["big"] > quotas["medium"] > quotas["tiny"]


def test_collector_balances_across_roles_and_experiences(tmp_path: Path) -> None:
    # Role 96 has 40 items, role 165 has 20 items across 2 experiences
    slices_data: dict[tuple[str, str], list[dict[str, Any]]] = {}
    vid = 1
    for role_id, n_per_exp in [("96", 20), ("165", 10)]:
        for exp in ["noExperience", "between1And3"]:
            slices_data[(role_id, exp)] = [
                {
                    "id": str(vid + i),
                    "role": role_id,
                    "exp": exp,
                    "salary": {"from": 150_000, "currency": "RUR"},
                }
                for i in range(n_per_exp)
            ]
            vid += n_per_exp

    collector = VacancyCollector(
        client=FakeHHClient(slices_data),  # type: ignore[arg-type]
        paths=_make_paths(tmp_path),
        collection_cfg={
            "country_area_id": "113",
            "experiences": ["noExperience", "between1And3"],
            "per_page": 10,
            "max_pages_per_query": 20,
            "round_robin_batch": 3,
            "fetch_full_details": True,
        },
    )
    out = tmp_path / "labeled.jsonl"
    total = collector.collect(
        only_with_salary=True,
        target_count=18,
        output_path=out,
        it_roles=[("96", "Dev"), ("165", "DS")],
    )
    assert total == 18

    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    roles_seen = {r["role"] for r in saved}
    exps_seen = {r["exp"] for r in saved}
    assert roles_seen == {"96", "165"}
    assert exps_seen == {"noExperience", "between1And3"}
    # Role 96 has 2x population of role 165 -> proportional allocation gives ~12 vs ~6
    n_96 = sum(1 for r in saved if r["role"] == "96")
    n_165 = sum(1 for r in saved if r["role"] == "165")
    assert n_96 == 12
    assert n_165 == 6


def test_collector_unlabeled_filters_salary_and_resumes_without_duplicates(tmp_path: Path) -> None:
    slices_data = {
        ("96", "between1And3"): [
            # Mix of disclosed and undisclosed vacancies
            {"id": str(i), "salary": ({"from": 100_000} if i % 2 == 0 else None)}
            for i in range(1, 21)
        ]
    }
    collector = VacancyCollector(
        client=FakeHHClient(slices_data),  # type: ignore[arg-type]
        paths=_make_paths(tmp_path),
        collection_cfg={
            "country_area_id": "113",
            "experiences": ["between1And3"],
            "per_page": 10,
            "round_robin_batch": 5,
            "fetch_full_details": False,
        },
    )
    out = tmp_path / "unlabeled.jsonl"

    # First run: collect 4 unlabeled
    first = collector.collect(
        only_with_salary=False,
        target_count=4,
        output_path=out,
        it_roles=[("96", "Dev")],
    )
    assert first == 4

    # Resume: collect up to 8 unlabeled -> should add exactly 4 new unique items
    second = collector.collect(
        only_with_salary=False,
        target_count=8,
        output_path=out,
        it_roles=[("96", "Dev")],
    )
    assert second == 8

    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 8
    assert len({r["id"] for r in saved}) == 8
    assert all(r["salary"] is None for r in saved)
