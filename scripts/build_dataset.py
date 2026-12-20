"""Clean raw JSONL vacancies and export Parquet datasets for modeling."""

from __future__ import annotations

from hh_salary.config import ProjectPaths, load_yaml_config
from hh_salary.data.cbr import load_or_fetch_rates
from hh_salary.data.cleaning import build_cleaned_dataframe, load_jsonl


def main() -> None:
    cfg = load_yaml_config()
    clean_cfg = cfg["cleaning"]
    paths = ProjectPaths()
    paths.ensure_dirs()

    rates = load_or_fetch_rates(paths.data_raw / "reference" / "fx_rates.json")
    print(
        f"Loaded FX rates to RUB: USD={rates.get('USD', float('nan')):.2f}, "
        f"EUR={rates.get('EUR', float('nan')):.2f}"
    )

    labeled_raw_path = paths.data_raw / "vacancies_labeled.jsonl"
    unlabeled_raw_path = paths.data_raw / "vacancies_unlabeled.jsonl"

    raw_labeled = load_jsonl(labeled_raw_path)
    raw_unlabeled = load_jsonl(unlabeled_raw_path)
    all_raw = raw_labeled + raw_unlabeled

    if all_raw:
        df_labeled = build_cleaned_dataframe(
            all_raw,
            rates_to_rub=rates,
            require_salary=True,
            gross_to_net_multiplier=float(clean_cfg["gross_to_net_multiplier"]),
            min_net_rub=float(clean_cfg["min_net_rub"]),
            max_net_rub=float(clean_cfg["max_net_rub"]),
            min_description_chars=int(clean_cfg["min_description_chars"]),
        )
        out_labeled = paths.data_processed / "vacancies_labeled.parquet"
        df_labeled.to_parquet(out_labeled, index=False)
        leaked_pct = 100.0 * df_labeled["salary_leaked_in_text"].mean() if len(df_labeled) else 0.0
        print(
            f"[OK] Saved {len(df_labeled)} cleaned monthly labeled vacancies -> {out_labeled} "
            f"(from {len(raw_labeled)} labeled + {len(raw_unlabeled)} unlabeled raw; "
            f"salary text masked in {leaked_pct:.1f}% of rows)"
        )

        df_unlabeled = build_cleaned_dataframe(
            all_raw,
            rates_to_rub=rates,
            require_salary=False,
            gross_to_net_multiplier=float(clean_cfg["gross_to_net_multiplier"]),
            min_description_chars=int(clean_cfg["min_description_chars"]),
        )
        out_unlabeled = paths.data_processed / "vacancies_unlabeled.parquet"
        df_unlabeled.to_parquet(out_unlabeled, index=False)
        print(
            f"[OK] Saved {len(df_unlabeled)} cleaned unlabeled vacancies -> {out_unlabeled}"
        )
    else:
        print("[skip] No raw JSONL files found in data/raw/.")


if __name__ == "__main__":
    main()
