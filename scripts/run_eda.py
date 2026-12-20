"""Generate fixed employer-grouped 5-fold CV split, run EDA and statistical tests, and save figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from hh_salary.config import ProjectPaths
from hh_salary.evaluation.metrics import make_employer_group_folds

sns.set_theme(style="whitegrid", context="notebook")

EXP_ORDER = ["noExperience", "between1And3", "between3And6", "moreThan6"]
EXP_LABELS = {
    "noExperience": "No exp",
    "between1And3": "1–3 yrs",
    "between3And6": "3–6 yrs",
    "moreThan6": "6+ yrs",
}


def run_statistical_tests(lab: pd.DataFrame, unl: pd.DataFrame) -> dict[str, Any]:
    """Compute Mann-Whitney U and Chi-square tests for key market & selection-bias questions."""
    results: dict[str, Any] = {}

    def _mwu(name: str, a: pd.Series, b: pd.Series, label_a: str, label_b: str) -> None:
        a_clean = a.dropna()
        b_clean = b.dropna()
        stat, pval = stats.mannwhitneyu(a_clean, b_clean, alternative="two-sided")
        results[name] = {
            "test": "Mann-Whitney U (two-sided)",
            label_a: {"n": len(a_clean), "median_rub": round(float(a_clean.median()), 1)},
            label_b: {"n": len(b_clean), "median_rub": round(float(b_clean.median()), 1)},
            "median_diff_rub": round(float(a_clean.median() - b_clean.median()), 1),
            "statistic": float(stat),
            "p_value": float(pval),
        }

    _mwu(
        "moscow_vs_spb",
        lab.loc[lab["area_id"] == "1", "salary_net_rub"],
        lab.loc[lab["area_id"] == "2", "salary_net_rub"],
        "moscow",
        "spb",
    )

    _mwu(
        "capitals_vs_regions",
        lab.loc[lab["area_id"].isin(["1", "2"]), "salary_net_rub"],
        lab.loc[~lab["area_id"].isin(["1", "2"]), "salary_net_rub"],
        "moscow_spb",
        "regions",
    )

    _mwu(
        "remote_vs_onsite_only",
        lab.loc[lab["is_remote"], "salary_net_rub"],
        lab.loc[lab["is_on_site"] & ~lab["is_remote"] & ~lab["is_hybrid"], "salary_net_rub"],
        "remote",
        "onsite_only",
    )

    acc_mask = lab["employer_accredited_it"].fillna(False).astype(bool)
    _mwu(
        "accredited_it_vs_other",
        lab.loc[acc_mask, "salary_net_rub"],
        lab.loc[~acc_mask, "salary_net_rub"],
        "accredited_it",
        "non_accredited",
    )

    _mwu(
        "bound_from_only_vs_to_only",
        lab.loc[lab["salary_bound_type"] == "from_only", "salary_net_rub"],
        lab.loc[lab["salary_bound_type"] == "to_only", "salary_net_rub"],
        "from_only",
        "to_only",
    )

    combined = pd.concat(
        [lab.assign(is_disclosed=1), unl.assign(is_disclosed=0)],
        ignore_index=True,
    )
    for col in ["experience_id", "employer_accredited_it", "is_remote", "is_hybrid"]:
        ct = pd.crosstab(combined[col].fillna("missing"), combined["is_disclosed"])
        chi2, pval, dof, _ = stats.chi2_contingency(ct)
        results[f"selection_bias_chi2_{col}"] = {
            "test": "Chi-square test of independence",
            "chi2": round(float(chi2), 2),
            "dof": int(dof),
            "p_value": float(pval),
        }

    _stat_len, pval_len = stats.mannwhitneyu(
        lab["description_len"], unl["description_len"], alternative="two-sided"
    )
    results["selection_bias_desc_len"] = {
        "test": "Mann-Whitney U (two-sided)",
        "disclosed_median_chars": int(lab["description_len"].median()),
        "undisclosed_median_chars": int(unl["description_len"].median()),
        "p_value": float(pval_len),
    }

    return results


def plot_salary_distribution(lab: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    raw_k = lab["salary_net_rub"] / 1000.0
    sns.histplot(raw_k, bins=50, kde=True, color="#2563eb", ax=axes[0])
    axes[0].axvline(raw_k.median(), color="#dc2626", ls="--", label=f"Median: {raw_k.median():.1f}k")
    axes[0].axvline(raw_k.mean(), color="#059669", ls=":", label=f"Mean: {raw_k.mean():.1f}k")
    axes[0].set_title(f"Monthly Net Salary (skew={raw_k.skew():.2f})")
    axes[0].set_xlabel("Net RUB (thousands)")
    axes[0].legend()

    log_s = lab["log_salary_net_rub"]
    sns.histplot(log_s, bins=50, kde=True, color="#7c3aed", ax=axes[1])
    axes[1].set_title(f"log1p(Net Salary) (skew={log_s.skew():.2f})")
    axes[1].set_xlabel("log1p(Net RUB)")

    bound_order = ["both", "from_only", "to_only"]
    sns.boxplot(
        data=lab,
        x="salary_bound_type",
        y=raw_k,
        order=bound_order,
        showfliers=False,
        palette="Set2",
        hue="salary_bound_type",
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Net Salary by Disclosed Bound Type")
    axes[2].set_xlabel("Bound Type")
    axes[2].set_ylabel("Net RUB (thousands)")

    plt.tight_layout()
    fig.savefig(fig_dir / "01_salary_distribution.png", dpi=160)
    plt.close(fig)


def plot_salary_by_role_and_exp(lab: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Top 15 roles by count, ordered by median salary
    top_roles = lab["primary_role_name"].value_counts().head(15).index
    sub = lab[lab["primary_role_name"].isin(top_roles)].copy()
    sub["salary_k"] = sub["salary_net_rub"] / 1000.0
    role_order = (
        sub.groupby("primary_role_name")["salary_k"].median().sort_values(ascending=False).index
    )

    sns.boxplot(
        data=sub,
        y="primary_role_name",
        x="salary_k",
        order=role_order,
        showfliers=False,
        color="#3b82f6",
        ax=axes[0],
    )
    axes[0].set_title("Top 15 IT Roles by Median Net Salary")
    axes[0].set_xlabel("Monthly Net Salary (thousand RUB)")
    axes[0].set_ylabel("")

    # Experience level boxplot
    exp_df = lab.copy()
    exp_df["salary_k"] = exp_df["salary_net_rub"] / 1000.0
    exp_df["exp_label"] = exp_df["experience_id"].map(EXP_LABELS)
    sns.boxplot(
        data=exp_df,
        x="exp_label",
        y="salary_k",
        order=[EXP_LABELS[e] for e in EXP_ORDER],
        showfliers=False,
        palette="viridis",
        hue="exp_label",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Net Salary by Experience Level")
    axes[1].set_xlabel("Experience")
    axes[1].set_ylabel("Monthly Net Salary (thousand RUB)")

    plt.tight_layout()
    fig.savefig(fig_dir / "02_salary_by_role_and_exp.png", dpi=160)
    plt.close(fig)


def plot_city_and_workformat(
    lab: pd.DataFrame, stat_tests: dict[str, Any], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    df = lab.copy()
    df["salary_k"] = df["salary_net_rub"] / 1000.0
    df["region_group"] = np.where(
        df["area_id"] == "1",
        "Moscow",
        np.where(df["area_id"] == "2", "Saint Petersburg", "Other Regions"),
    )
    sns.boxplot(
        data=df,
        x="region_group",
        y="salary_k",
        order=["Moscow", "Saint Petersburg", "Other Regions"],
        showfliers=False,
        palette="Blues_r",
        hue="region_group",
        legend=False,
        ax=axes[0],
    )
    p_ms = stat_tests["moscow_vs_spb"]["p_value"]
    axes[0].set_title(f"Salary by Region (Moscow vs SPb p={p_ms:.1e})")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Monthly Net Salary (thousand RUB)")

    df["work_mode"] = np.where(
        df["is_remote"],
        "Remote",
        np.where(df["is_hybrid"], "Hybrid", "On-site / Other"),
    )
    sns.boxplot(
        data=df,
        x="work_mode",
        y="salary_k",
        order=["Remote", "Hybrid", "On-site / Other"],
        showfliers=False,
        palette="Set2",
        hue="work_mode",
        legend=False,
        ax=axes[1],
    )
    p_rem = stat_tests["remote_vs_onsite_only"]["p_value"]
    axes[1].set_title(f"Salary by Work Format (Remote vs On-site p={p_rem:.1e})")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Monthly Net Salary (thousand RUB)")

    plt.tight_layout()
    fig.savefig(fig_dir / "03_salary_by_city_and_workformat.png", dpi=160)
    plt.close(fig)


def plot_selection_bias(lab: pd.DataFrame, unl: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Experience distribution disclosed vs undisclosed
    exp_comp = pd.DataFrame(
        {
            "Disclosed (labeled)": lab["experience_id"].value_counts(normalize=True),
            "Undisclosed (unlabeled)": unl["experience_id"].value_counts(normalize=True),
        }
    ).reindex(EXP_ORDER)
    exp_comp.index = [EXP_LABELS[e] for e in EXP_ORDER]
    (exp_comp * 100.0).plot(kind="bar", ax=axes[0], color=["#2563eb", "#f97316"])
    axes[0].set_title("Selection Bias: Experience Distribution (%)")
    axes[0].set_ylabel("Share of Vacancies (%)")
    axes[0].tick_params(axis="x", rotation=0)

    # Right: Binary employer & work-format indicators
    indicators = pd.DataFrame(
        {
            "Disclosed (labeled)": [
                lab["employer_accredited_it"].fillna(False).mean() * 100,
                lab["is_hybrid"].mean() * 100,
                lab["is_remote"].mean() * 100,
                (lab["area_id"] == "1").mean() * 100,
            ],
            "Undisclosed (unlabeled)": [
                unl["employer_accredited_it"].fillna(False).mean() * 100,
                unl["is_hybrid"].mean() * 100,
                unl["is_remote"].mean() * 100,
                (unl["area_id"] == "1").mean() * 100,
            ],
        },
        index=["Accredited IT", "Hybrid", "Remote", "Moscow"],
    )
    indicators.plot(kind="bar", ax=axes[1], color=["#2563eb", "#f97316"])
    axes[1].set_title("Selection Bias: Employer & Work-Format Share (%)")
    axes[1].set_ylabel("Share of Vacancies (%)")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    fig.savefig(fig_dir / "04_selection_bias_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    paths = ProjectPaths()
    paths.ensure_dirs()
    fig_dir = paths.reports / "figures"

    lab = pd.read_parquet(paths.data_processed / "vacancies_labeled.parquet")
    unl = pd.read_parquet(paths.data_processed / "vacancies_unlabeled.parquet")

    # Persist fixed 5-fold employer-grouped CV split shared across all models.
    folds = make_employer_group_folds(lab, n_splits=5, group_col="employer_id")
    folds_df = pd.DataFrame({"vacancy_id": lab["vacancy_id"], "fold": folds})
    folds_path = paths.data_processed / "folds.parquet"
    folds_df.to_parquet(folds_path, index=False)
    print(f"[OK] Saved fixed 5-fold employer GroupKFold -> {folds_path}")
    print("     Fold counts:", folds.value_counts().sort_index().to_dict())

    stat_tests = run_statistical_tests(lab, unl)

    plot_salary_distribution(lab, fig_dir)
    plot_salary_by_role_and_exp(lab, fig_dir)
    plot_city_and_workformat(lab, stat_tests, fig_dir)
    plot_selection_bias(lab, unl, fig_dir)

    summary = {
        "n_labeled": len(lab),
        "n_unlabeled": len(unl),
        "n_unique_employers_labeled": int(lab["employer_id"].nunique()),
        "salary_leaked_in_text_pct": round(float(lab["salary_leaked_in_text"].mean() * 100), 2),
        "salary_net_rub_summary": {
            k: round(float(v), 1)
            for k, v in lab["salary_net_rub"]
            .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            .items()
        },
        "salary_skew_raw": round(float(lab["salary_net_rub"].skew()), 3),
        "salary_skew_log1p": round(float(lab["log_salary_net_rub"].skew()), 3),
        "statistical_tests": stat_tests,
    }
    summary_path = paths.reports / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved EDA summary -> {summary_path}")
    print(f"[OK] Saved 4 EDA figures -> {fig_dir}")


if __name__ == "__main__":
    main()
