"""Simple regression metrics (MAE, MdAPE, R2), salary range coverage, and employer GroupKFold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute core salary regression metrics in Net RUB scale."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), a_min=1.0, a_max=None)

    abs_pct_err = np.abs(yt - yp) / np.clip(np.abs(yt), a_min=1.0, a_max=None)
    rmsle = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(np.clip(yt, 1.0, None))) ** 2)))

    return {
        "mae_rub": float(mean_absolute_error(yt, yp)),
        "mdape_pct": float(np.median(abs_pct_err) * 100.0),
        "mape_pct": float(np.mean(abs_pct_err) * 100.0),
        "rmsle": rmsle,
        "r2": float(r2_score(yt, yp)),
    }


def compute_range_coverage(
    y_true: np.ndarray | pd.Series,
    y_low: np.ndarray | pd.Series,
    y_high: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Measure how often actual salary falls inside an estimated [y_low, y_high] range."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(y_low, dtype=np.float64)
    hi = np.maximum(np.asarray(y_high, dtype=np.float64), lo)

    covered = (yt >= lo) & (yt <= hi)
    width = hi - lo
    return {
        "coverage_pct": round(float(np.mean(covered) * 100.0), 1),
        "median_width_rub": round(float(np.median(width)), 0),
        "mean_width_rub": round(float(np.mean(width)), 0),
    }


def make_employer_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "employer_id",
) -> pd.Series:
    """Assign each row to a CV fold [0..n_splits-1] grouped by employer_id to prevent leakage."""
    fallback = pd.Series("unknown_" + df.index.astype(str), index=df.index)
    groups = df[group_col].fillna(fallback).astype(str)
    gkf = GroupKFold(n_splits=n_splits)
    folds = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(df, groups=groups)):
        folds[val_idx] = fold_idx
    return pd.Series(folds, index=df.index, name="fold")
