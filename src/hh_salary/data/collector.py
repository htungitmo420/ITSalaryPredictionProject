"""Resumable stratified round-robin collector for IT vacancies on api.hh.ru."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

from hh_salary.api.client import HHAPIError, HHClient
from hh_salary.config import ProjectPaths
from hh_salary.data.cbr import load_or_fetch_rates


def _load_existing_ids(jsonl_path: Path) -> set[str]:
    seen: set[str] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    seen.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return seen


def _append_jsonl(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def compute_proportional_quotas(
    slice_counts: dict[str, int],
    target_total: int,
) -> dict[str, int]:
    """Allocate `target_total` proportionally across non-empty slices (stratified sampling).

    Every slice with `count > 0` gets at least 1 slot when `target_total` permits,
    and no slice is assigned more than its available `count`.
    """
    non_empty = {k: int(v) for k, v in slice_counts.items() if int(v) > 0}
    if not non_empty or target_total <= 0:
        return {k: 0 for k in slice_counts}

    total_available = sum(non_empty.values())
    if target_total >= total_available:
        return {k: non_empty.get(k, 0) for k in slice_counts}

    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for key, count in non_empty.items():
        exact = target_total * (count / total_available)
        base = min(count, math.floor(exact))
        quotas[key] = base
        remainders.append((exact - base, key))

    # Give at least 1 slot to smallest non-empty slices if budget allows
    allocated = sum(quotas.values())
    if allocated < target_total:
        for _, key in sorted(remainders, key=lambda x: (-x[0], x[1])):
            if allocated >= target_total:
                break
            if quotas[key] < non_empty[key]:
                quotas[key] += 1
                allocated += 1

    # Ensure every non-empty slice gets >= 1 if target_total >= len(non_empty)
    if target_total >= len(non_empty):
        zero_keys = [k for k, q in quotas.items() if q == 0]
        donor_keys = sorted(
            [k for k, q in quotas.items() if q > 1],
            key=lambda k: -quotas[k],
        )
        for zkey in zero_keys:
            for dkey in donor_keys:
                if quotas[dkey] > 1:
                    quotas[dkey] -= 1
                    quotas[zkey] += 1
                    break

    return {k: quotas.get(k, 0) for k in slice_counts}


@dataclass
class _SliceState:
    key: str
    role_id: str
    role_name: str
    experience: str
    found: int
    quota: int = 0
    collected: int = 0
    exhausted: bool = False
    iterator: Iterator[dict[str, Any]] | None = field(default=None, repr=False)


class VacancyCollector:
    """Collects balanced labeled & unlabeled IT vacancies with JSONL checkpointing.

    Strategy:
    1. Query `area=113` (all Russia) across every `(IT role, experience)` slice to discover
       exact population counts (`found`) while caching page 0 (zero wasted calls).
    2. Compute proportional quotas so both labeled and unlabeled samples preserve the true
       geographic, role, and experience distribution of the Russian IT market.
    3. Fetch vacancies in round-robin batches across all active slices so even an early
       `Ctrl+C` produces a balanced, representative snapshot.
    4. Automatically bisect date windows if a slice needs > 2,000 vacancies.
    """

    def __init__(
        self,
        client: HHClient,
        paths: ProjectPaths,
        collection_cfg: dict[str, Any],
    ) -> None:
        self.client = client
        self.paths = paths
        self.cfg = collection_cfg
        self.paths.ensure_dirs()

    def save_reference_snapshots(self) -> list[tuple[str, str]]:
        """Save dictionaries, professional_roles, and CBR FX rates to data/raw/reference/."""
        ref_dir = self.paths.data_raw / "reference"
        ref_dir.mkdir(parents=True, exist_ok=True)

        roles_path = ref_dir / "professional_roles.json"
        if not roles_path.exists():
            roles_doc = self.client.get_professional_roles()
            roles_path.write_text(
                json.dumps(roles_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            roles_doc = json.loads(roles_path.read_text(encoding="utf-8"))

        dict_path = ref_dir / "dictionaries.json"
        if not dict_path.exists():
            dictionaries = self.client.get_dictionaries()
            dict_path.write_text(
                json.dumps(dictionaries, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        fx_path = ref_dir / "fx_rates.json"
        try:
            load_or_fetch_rates(fx_path)
        except (httpx.HTTPError, OSError, KeyError, ValueError) as exc:
            print(f"[warn] Could not fetch CBR FX rates right now ({exc}); retry during cleaning.")

        it_category_id = str(self.cfg.get("it_category_id", "11"))
        for category in roles_doc.get("categories", []):
            if str(category.get("id")) == it_category_id:
                return [
                    (str(role["id"]), str(role["name"]))
                    for role in category.get("roles", [])
                ]
        raise RuntimeError(f"IT category id={it_category_id} not found in professional_roles.")

    def collect(
        self,
        *,
        only_with_salary: bool,
        target_count: int,
        output_path: Path,
        it_roles: list[tuple[str, str]],
        fetch_full_details: bool | None = None,
    ) -> int:
        """Collect up to `target_count` unique balanced vacancies into `output_path`."""
        if fetch_full_details is None:
            fetch_full_details = bool(self.cfg.get("fetch_full_details", True))

        seen_ids = _load_existing_ids(output_path)
        if len(seen_ids) >= target_count:
            print(f"[skip] {output_path.name} already has {len(seen_ids)} >= {target_count} items.")
            return len(seen_ids)

        remaining_needed = target_count - len(seen_ids)
        country_area = str(self.cfg.get("country_area_id", "113"))
        experiences = list(
            self.cfg.get(
                "experiences",
                ["noExperience", "between1And3", "between3And6", "moreThan6"],
            )
        )
        per_page = int(self.cfg.get("per_page", 100))
        max_pages = int(self.cfg.get("max_pages_per_query", 20))
        lookback_days = int(self.cfg.get("lookback_days", 30))
        rr_batch = max(1, int(self.cfg.get("round_robin_batch", 15)))

        now_utc = datetime.now(UTC)
        start_utc = now_utc - timedelta(days=lookback_days)
        date_from = start_utc.strftime("%Y-%m-%dT%H:%M:%S")
        date_to = now_utc.strftime("%Y-%m-%dT%H:%M:%S")

        mode_label = "labeled" if only_with_salary else "unlabeled"

        # Discover population counts across all (role, experience) slices in Russia first.
        slices: list[_SliceState] = []
        prefetched_pages: dict[str, dict[str, Any]] = {}
        total_combos = len(it_roles) * len(experiences)

        disc_pbar = tqdm(
            total=total_combos,
            desc=f"Discovering {mode_label} slices",
            unit="slice",
        )
        try:
            for role_id, role_name in it_roles:
                for exp in experiences:
                    key = f"{role_id}:{exp}"
                    page0 = self.client.search_vacancies(
                        professional_role=role_id,
                        area=country_area,
                        experience=exp,
                        only_with_salary=only_with_salary,
                        date_from=date_from,
                        date_to=date_to,
                        page=0,
                        per_page=per_page,
                    )
                    found = int(page0.get("found", 0))
                    if found > 0:
                        prefetched_pages[key] = page0
                        slices.append(
                            _SliceState(
                                key=key,
                                role_id=role_id,
                                role_name=role_name,
                                experience=exp,
                                found=found,
                            )
                        )
                    disc_pbar.update(1)
        finally:
            disc_pbar.close()

        if not slices:
            print(f"[warn] No {mode_label} vacancies found across IT slices.")
            return len(seen_ids)

        # Compute proportional quotas for the remaining needed count
        quotas = compute_proportional_quotas(
            {s.key: s.found for s in slices},
            target_total=remaining_needed,
        )
        for s in slices:
            s.quota = quotas[s.key]
            s.iterator = self._iter_slice_items(
                role_id=s.role_id,
                area=country_area,
                experience=s.experience,
                only_with_salary=only_with_salary,
                date_from=date_from,
                date_to=date_to,
                per_page=per_page,
                max_pages=max_pages,
                prefetched_page0=prefetched_pages.get(s.key),
                need_bisect=(s.quota > per_page * max_pages),
            )

        self._save_discovery_summary(mode_label, country_area, date_from, date_to, slices)

        pbar = tqdm(
            total=target_count,
            initial=len(seen_ids),
            desc=f"Collecting {mode_label} (balanced)",
            unit="vac",
        )
        try:
            # Pass A: satisfy proportional quotas in round-robin batches
            self._run_round_robin(
                slices=slices,
                respect_quota=True,
                batch_size=rr_batch,
                only_with_salary=only_with_salary,
                fetch_full_details=fetch_full_details,
                target_count=target_count,
                seen_ids=seen_ids,
                output_path=output_path,
                pbar=pbar,
            )

            # Pass B (spillover): if some slices exhausted early (e.g. due to dedup or
            # unlabeled filtering), top up evenly from remaining non-exhausted slices.
            if len(seen_ids) < target_count:
                self._run_round_robin(
                    slices=slices,
                    respect_quota=False,
                    batch_size=rr_batch,
                    only_with_salary=only_with_salary,
                    fetch_full_details=fetch_full_details,
                    target_count=target_count,
                    seen_ids=seen_ids,
                    output_path=output_path,
                    pbar=pbar,
                )
        except KeyboardInterrupt:
            print(
                f"\n[interrupted] Saved {len(seen_ids)} balanced {mode_label} vacancies "
                f"to {output_path}."
            )
        finally:
            pbar.close()

        return len(seen_ids)

    def _run_round_robin(
        self,
        *,
        slices: list[_SliceState],
        respect_quota: bool,
        batch_size: int,
        only_with_salary: bool,
        fetch_full_details: bool,
        target_count: int,
        seen_ids: set[str],
        output_path: Path,
        pbar: tqdm,
    ) -> None:
        consecutive_net_errors = 0
        while len(seen_ids) < target_count:
            made_progress = False
            for s in slices:
                if len(seen_ids) >= target_count:
                    return
                if s.exhausted or s.iterator is None:
                    continue
                if respect_quota and s.collected >= s.quota:
                    continue

                quota_left = (s.quota - s.collected) if respect_quota else batch_size
                step_limit = min(batch_size, quota_left, target_count - len(seen_ids))
                saved_in_step = 0

                while saved_in_step < step_limit:
                    try:
                        item = next(s.iterator)
                    except StopIteration:
                        s.exhausted = True
                        break

                    vac_id = str(item["id"])
                    if vac_id in seen_ids:
                        continue
                    has_sal = item.get("salary_range") is not None or item.get("salary") is not None
                    if not only_with_salary and has_sal:
                        continue

                    record = item
                    if fetch_full_details:
                        try:
                            record = self.client.get_vacancy(vac_id)
                            consecutive_net_errors = 0
                        except HHAPIError as exc:
                            if exc.status_code == 404:
                                continue
                            if exc.status_code == 0:
                                consecutive_net_errors += 1
                                pbar.write(
                                    f"[warn] Network error on vacancy {vac_id} "
                                    f"({consecutive_net_errors}/5); resetting connection..."
                                )
                                if consecutive_net_errors >= 5:
                                    raise
                                if hasattr(self.client, "reset_connection"):
                                    self.client.reset_connection()
                                time.sleep(10.0)
                                continue
                            raise

                    _append_jsonl(output_path, record)
                    seen_ids.add(vac_id)
                    s.collected += 1
                    saved_in_step += 1
                    made_progress = True
                    pbar.update(1)

            if not made_progress:
                break

    def _iter_slice_items(
        self,
        *,
        role_id: str,
        area: str,
        experience: str,
        only_with_salary: bool,
        date_from: str,
        date_to: str,
        per_page: int,
        max_pages: int,
        prefetched_page0: dict[str, Any] | None = None,
        need_bisect: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Lazily yield vacancy summary dicts for one slice, bisecting time if > 2,000 needed."""
        first_page = (
            prefetched_page0
            if prefetched_page0 is not None
            else self.client.search_vacancies(
                professional_role=role_id,
                area=area,
                experience=experience,
                only_with_salary=only_with_salary,
                date_from=date_from,
                date_to=date_to,
                page=0,
                per_page=per_page,
            )
        )
        found = int(first_page.get("found", 0))
        if found == 0:
            return

        if need_bisect and found > per_page * max_pages:
            t_start = datetime.strptime(date_from, "%Y-%m-%dT%H:%M:%S")
            t_end = datetime.strptime(date_to, "%Y-%m-%dT%H:%M:%S")
            if (t_end - t_start) > timedelta(hours=12):
                t_mid = t_start + (t_end - t_start) / 2
                mid_str = t_mid.strftime("%Y-%m-%dT%H:%M:%S")
                yield from self._iter_slice_items(
                    role_id=role_id,
                    area=area,
                    experience=experience,
                    only_with_salary=only_with_salary,
                    date_from=date_from,
                    date_to=mid_str,
                    per_page=per_page,
                    max_pages=max_pages,
                    need_bisect=True,
                )
                yield from self._iter_slice_items(
                    role_id=role_id,
                    area=area,
                    experience=experience,
                    only_with_salary=only_with_salary,
                    date_from=mid_str,
                    date_to=date_to,
                    per_page=per_page,
                    max_pages=max_pages,
                    need_bisect=True,
                )
                return

        total_pages = min(int(first_page.get("pages", 1)), max_pages)
        for page_idx in range(total_pages):
            page_data = (
                first_page
                if page_idx == 0
                else self.client.search_vacancies(
                    professional_role=role_id,
                    area=area,
                    experience=experience,
                    only_with_salary=only_with_salary,
                    date_from=date_from,
                    date_to=date_to,
                    page=page_idx,
                    per_page=per_page,
                )
            )
            yield from page_data.get("items", [])

    def _save_discovery_summary(
        self,
        mode_label: str,
        area: str,
        date_from: str,
        date_to: str,
        slices: list[_SliceState],
    ) -> None:
        summary_path = self.paths.data_raw / "reference" / f"discovery_{mode_label}.json"
        payload = {
            "mode": mode_label,
            "area": area,
            "date_from": date_from,
            "date_to": date_to,
            "total_found_sum": sum(s.found for s in slices),
            "total_quota_sum": sum(s.quota for s in slices),
            "slices": [
                {
                    "role_id": s.role_id,
                    "role_name": s.role_name,
                    "experience": s.experience,
                    "found": s.found,
                    "quota": s.quota,
                }
                for s in slices
            ],
        }
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
