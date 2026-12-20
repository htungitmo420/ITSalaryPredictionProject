"""Unit tests for regression metrics and employer GroupKFold split."""

import math

import numpy as np
import pandas as pd

from hh_salary.evaluation.metrics import (
    compute_range_coverage,
    compute_regression_metrics,
    make_employer_group_folds,
)


def test_compute_regression_metrics_exact_predictions() -> None:
    y = np.array([100_000.0, 200_000.0, 300_000.0])
    metrics = compute_regression_metrics(y, y)
    assert math.isclose(metrics["mae_rub"], 0.0)
    assert math.isclose(metrics["mdape_pct"], 0.0)
    assert math.isclose(metrics["rmsle"], 0.0)
    assert math.isclose(metrics["r2"], 1.0)


def test_make_employer_group_folds_prevents_employer_leakage() -> None:
    df = pd.DataFrame(
        {
            "employer_id": ["A", "A", "B", "B", "C", "C", "D", "D", None, None],
            "salary_net_rub": [100_000] * 10,
        }
    )
    folds = make_employer_group_folds(df, n_splits=5)
    assert set(folds.unique()) == {0, 1, 2, 3, 4}
    # Every known employer must appear in exactly one fold
    for emp_id, group in df.dropna(subset=["employer_id"]).groupby("employer_id"):
        assert folds.loc[group.index].nunique() == 1, f"Employer {emp_id} leaked across folds!"


def test_compute_range_coverage_exact() -> None:
    y = np.array([100_000.0, 150_000.0, 200_000.0, 250_000.0])
    lo = np.array([90_000.0, 140_000.0, 180_000.0, 260_000.0])
    hi = np.array([110_000.0, 160_000.0, 220_000.0, 300_000.0])
    res = compute_range_coverage(y, lo, hi)
    assert res["coverage_pct"] == 75.0
    assert res["median_width_rub"] == 30_000.0

