"""Evaluates 6 clear models on the fixed 5-fold Employer-GroupKFold split:
1. Dummy Median (baseline)
2. Ridge (Tabular only)
3. Ridge (Tabular + Text)
4. LightGBM (Tabular + Text)
5. CatBoost (Tabular only)
6. CatBoost (Tabular + Text)

Also trains 5-fold LightGBM Quantile Regression (P10, P50, P90) to estimate salary ranges,
and computes Grouped Permutation Feature Importance (+RUB MAE), Ridge top keywords,
and Top 20 IT skills pay.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor, Pool
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from hh_salary.config import ProjectPaths
from hh_salary.evaluation.metrics import compute_range_coverage, compute_regression_metrics
from hh_salary.models.features import (
    CAT_COLS,
    NUM_COLS,
    add_inference_features,
    build_sklearn_preprocessor,
)

sns.set_theme(style="whitegrid", context="notebook")
QUANTILES = (0.10, 0.50, 0.90)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    name: str,
    features: str,
) -> dict[str, Any]:
    m = compute_regression_metrics(y_true, y_pred)
    return {
        "model": name,
        "features": features,
        "mae_rub": round(m["mae_rub"], 0),
        "mdape_pct": round(m["mdape_pct"], 2),
        "r2": round(m["r2"], 4),
    }


def run_cv_ridge(df: pd.DataFrame, folds: np.ndarray, *, include_text: bool) -> np.ndarray:
    oof = np.zeros(len(df), dtype=np.float64)
    y_log = np.log1p(df["salary_net_rub"].to_numpy(dtype=np.float64))
    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        tr_df, top_areas = add_inference_features(df.iloc[tr])
        va_df, _ = add_inference_features(df.iloc[va], top_areas=top_areas)
        prep = build_sklearn_preprocessor(include_text=include_text)
        x_tr = prep.fit_transform(tr_df)
        x_va = prep.transform(va_df)
        model = Ridge(alpha=3.0).fit(x_tr, y_log[tr])
        oof[va] = np.expm1(model.predict(x_va))
    return oof


def run_cv_lgbm(df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    oof = np.zeros(len(df), dtype=np.float64)
    y_log = np.log1p(df["salary_net_rub"].to_numpy(dtype=np.float64))
    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        tr_df, top_areas = add_inference_features(df.iloc[tr])
        va_df, _ = add_inference_features(df.iloc[va], top_areas=top_areas)
        prep = build_sklearn_preprocessor(
            include_text=True,
            max_title_features=1500,
            max_desc_features=4000,
            max_skill_features=1000,
        )
        x_tr = prep.fit_transform(tr_df)
        x_va = prep.transform(va_df)
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=1500,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + int(f),
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            x_tr,
            y_log[tr],
            eval_set=[(x_va, y_log[va])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        oof[va] = np.expm1(model.predict(x_va))
    return oof


def _build_catboost_fold(
    tr_raw: pd.DataFrame, va_raw: pd.DataFrame, *, include_text: bool
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    tr_df, top_areas = add_inference_features(tr_raw)
    va_df, _ = add_inference_features(va_raw, top_areas=top_areas)
    text_cols = ["title_masked", "key_skills_text"] if include_text else ["key_skills_text"]
    svd_cols = [f"desc_svd_{i:02d}" for i in range(48)] if include_text else []

    if include_text:
        tfidf = TfidfVectorizer(
            max_features=12000, min_df=5, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True
        )
        svd = TruncatedSVD(n_components=len(svd_cols), random_state=42)
        tr_svd = svd.fit_transform(tfidf.fit_transform(tr_df["description_masked"]))
        va_svd = svd.transform(tfidf.transform(va_df["description_masked"]))
        tr_df = pd.concat(
            [tr_df.reset_index(drop=True), pd.DataFrame(tr_svd, columns=svd_cols)], axis=1
        )
        va_df = pd.concat(
            [va_df.reset_index(drop=True), pd.DataFrame(va_svd, columns=svd_cols)], axis=1
        )

    return tr_df, va_df, CAT_COLS + NUM_COLS + svd_cols + text_cols, text_cols


def run_cv_catboost(
    df: pd.DataFrame, folds: np.ndarray, *, include_text: bool
) -> tuple[np.ndarray, dict[str, Any]]:
    oof = np.zeros(len(df), dtype=np.float64)
    y_log = np.log1p(df["salary_net_rub"].to_numpy(dtype=np.float64))
    fold0: dict[str, Any] = {}

    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        tr_df, va_df, feat_cols, text_cols = _build_catboost_fold(
            df.iloc[tr], df.iloc[va], include_text=include_text
        )
        tr_pool = Pool(tr_df[feat_cols], label=y_log[tr], cat_features=CAT_COLS, text_features=text_cols)
        va_pool = Pool(va_df[feat_cols], label=y_log[va], cat_features=CAT_COLS, text_features=text_cols)
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1000,
            learning_rate=0.06,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42 + int(f),
            early_stopping_rounds=60,
            thread_count=-1,
            verbose=False,
        )
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof[va] = np.expm1(model.predict(va_pool))
        if f == 0:
            fold0 = {
                "model": model,
                "va_df": va_df[feat_cols].reset_index(drop=True),
                "y_va_raw": df.iloc[va]["salary_net_rub"].to_numpy(dtype=np.float64),
                "feature_cols": feat_cols,
                "text_cols": text_cols,
            }
    return oof, fold0


def fit_fold0_catboost(df: pd.DataFrame, folds: np.ndarray) -> dict[str, Any]:
    """Fit Fold 0 CatBoost (Tab+Text) to compute Permutation Feature Importance."""
    tr, va = folds != 0, folds == 0
    y_raw = df["salary_net_rub"].to_numpy(dtype=np.float64)
    y_log = np.log1p(y_raw)
    tr_df, va_df, feat_cols, text_cols = _build_catboost_fold(
        df.iloc[tr], df.iloc[va], include_text=True
    )
    tr_pool = Pool(tr_df[feat_cols], label=y_log[tr], cat_features=CAT_COLS, text_features=text_cols)
    va_pool = Pool(va_df[feat_cols], label=y_log[va], cat_features=CAT_COLS, text_features=text_cols)
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=1000,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=42,
        early_stopping_rounds=60,
        thread_count=-1,
        verbose=False,
    )
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    return {
        "model": model,
        "va_df": va_df[feat_cols].reset_index(drop=True),
        "y_va_raw": y_raw[va],
        "feature_cols": feat_cols,
        "text_cols": text_cols,
    }


def run_cv_lgbm_quantiles(df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    """5-fold LightGBM Quantile Regression predicting [P10, P50, P90] salary ranges in Net RUB."""
    oof_q = np.zeros((len(df), len(QUANTILES)), dtype=np.float64)
    y_log = np.log1p(df["salary_net_rub"].to_numpy(dtype=np.float64))

    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        tr_df, top_areas = add_inference_features(df.iloc[tr])
        va_df, _ = add_inference_features(df.iloc[va], top_areas=top_areas)
        prep = build_sklearn_preprocessor(
            include_text=True,
            max_title_features=1500,
            max_desc_features=4000,
            max_skill_features=1000,
        )
        x_tr = prep.fit_transform(tr_df)
        x_va = prep.transform(va_df)

        fold_preds = np.zeros((int(va.sum()), len(QUANTILES)), dtype=np.float64)
        for q_idx, alpha in enumerate(QUANTILES):
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=1000,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42 + int(f) * 10 + q_idx,
                n_jobs=-1,
                verbosity=-1,
            )
            model.fit(
                x_tr,
                y_log[tr],
                eval_set=[(x_va, y_log[va])],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            fold_preds[:, q_idx] = model.predict(x_va)
        oof_q[va] = np.expm1(np.clip(np.sort(fold_preds, axis=1), 0.0, None))
    return oof_q


def compute_permutation_importance(
    artifacts: dict[str, Any], n_repeats: int = 5
) -> list[dict[str, Any]]:
    """Measure extra validation MAE (+RUB) when shuffling each logical feature group."""
    model: CatBoostRegressor = artifacts["model"]
    va_df: pd.DataFrame = artifacts["va_df"]
    y_va: np.ndarray = artifacts["y_va_raw"]
    feat_cols: list[str] = artifacts["feature_cols"]
    text_cols: list[str] = artifacts["text_cols"]

    base_pool = Pool(va_df[feat_cols], cat_features=CAT_COLS, text_features=text_cols)
    base_mae = compute_regression_metrics(y_va, np.expm1(model.predict(base_pool)))["mae_rub"]

    svd_cols = [c for c in feat_cols if c.startswith("desc_svd_")]
    groups = {
        "Job Description Text": [*svd_cols, "description_len", "log_description_len"],
        "Key Skills": ["key_skills_text", "n_key_skills"],
        "Job Title": ["title_masked", "title_len"],
        "Location / City": ["is_moscow", "is_spb", "is_capital", "area_grouped"],
        "Experience Level": ["experience_id"],
        "hh.ru Role Tag": ["primary_role_id"],
        "Work Format & Employer": [
            "is_remote",
            "is_hybrid",
            "is_on_site",
            "is_internship",
            "employment_id",
            "schedule_id",
            "employer_trusted_num",
            "employer_accredited_num",
            "has_test_num",
        ],
    }

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for group_name, cols in groups.items():
        active_cols = [c for c in cols if c in va_df.columns]
        deltas = []
        for _ in range(n_repeats):
            perm_df = va_df.copy()
            perm_idx = rng.permutation(len(perm_df))
            for col in active_cols:
                perm_df[col] = perm_df[col].to_numpy()[perm_idx]
            perm_pool = Pool(perm_df[feat_cols], cat_features=CAT_COLS, text_features=text_cols)
            perm_mae = compute_regression_metrics(y_va, np.expm1(model.predict(perm_pool)))[
                "mae_rub"
            ]
            deltas.append(perm_mae - base_mae)
        rows.append(
            {
                "feature_group": group_name,
                "mae_increase_rub": round(float(np.mean(deltas)), 0),
                "std_rub": round(float(np.std(deltas)), 0),
            }
        )

    rows.sort(key=lambda r: r["mae_increase_rub"], reverse=True)
    return rows


def extract_ridge_keywords(df: pd.DataFrame, top_n: int = 10) -> dict[str, list[dict[str, Any]]]:
    feat_df, _ = add_inference_features(df)
    prep = build_sklearn_preprocessor(include_text=True)
    x = prep.fit_transform(feat_df)
    y = np.log1p(df["salary_net_rub"].to_numpy(dtype=np.float64))
    model = Ridge(alpha=3.0).fit(x, y)

    names = prep.get_feature_names_out()
    coefs = model.coef_
    mask = np.array([n.startswith(("skills__", "title_tfidf__", "desc_tfidf__")) for n in names])
    t_names, t_coefs = names[mask], coefs[mask]
    order = np.argsort(t_coefs)

    def _fmt(indices: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for idx in indices:
            source, term = str(t_names[idx]).split("__", 1)
            out.append({"source": source, "term": term.strip(), "coef": round(float(t_coefs[idx]), 4)})
        return out

    return {
        "top_positive": _fmt(order[-top_n:][::-1]),
        "top_negative": _fmt(order[:top_n]),
    }


def compute_top_skills(lab: pd.DataFrame, unl: pd.DataFrame, top_n: int = 20) -> list[dict[str, Any]]:
    """Summarize median Net RUB salary, IQR, and undisclosed share for the top-N IT skills."""
    def _split(series: pd.Series) -> list[list[str]]:
        return [[s.strip() for s in str(v).split("|") if s.strip()] for v in series.fillna("")]

    lab_sk = _split(lab["key_skills"])
    unl_sk = _split(unl["key_skills"])
    display_map: dict[str, Counter[str]] = {}
    counts: Counter[str] = Counter()
    for rows in (lab_sk, unl_sk):
        for items in rows:
            for item in set(items):
                k = item.lower()
                counts[k] += 1
                display_map.setdefault(k, Counter())[item] += 1

    salaries = lab["salary_net_rub"].to_numpy(dtype=np.float64)
    out = []
    for key, _ in counts.most_common(top_n):
        idx = [i for i, items in enumerate(lab_sk) if any(s.lower() == key for s in items)]
        n_unl = sum(1 for items in unl_sk if any(s.lower() == key for s in items))
        sal = salaries[idx]
        out.append(
            {
                "skill": display_map[key].most_common(1)[0][0],
                "n_disclosed": len(idx),
                "undisclosed_pct": round(100.0 * n_unl / max(1, len(idx) + n_unl), 1),
                "median_net_rub": round(float(np.median(sal)), 0),
                "p25_net_rub": round(float(np.percentile(sal, 25)), 0),
                "p75_net_rub": round(float(np.percentile(sal, 75)), 0),
            }
        )
    out.sort(key=lambda r: r["median_net_rub"], reverse=True)
    return out


def save_figures(
    summary_df: pd.DataFrame,
    lab: pd.DataFrame,
    oof_df: pd.DataFrame,
    perm_importance: list[dict[str, Any]],
    keywords: dict[str, list[dict[str, Any]]],
    top_skills: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    # Fig 05: 6-model MAE comparison
    df_p = summary_df.sort_values("mae_rub", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    colors = ["#2563eb" if "Text" in f else "#94a3b8" for f in df_p["features"]]
    sns.barplot(data=df_p, y="model", x="mae_rub", palette=colors, hue="model", legend=False, ax=ax)
    ax.set_title("5-Fold Cross-Validation MAE (Lower is Better)")
    ax.set_xlabel("MAE (Monthly Net RUB)")
    ax.set_ylabel("")
    for idx, val in enumerate(df_p["mae_rub"]):
        ax.text(val + 500, idx, f"{val:,.0f} RUB", va="center", fontsize=8.5)
    ax.set_xlim(0, df_p["mae_rub"].max() * 1.16)
    plt.tight_layout()
    fig.savefig(fig_dir / "05_model_comparison.png", dpi=160)
    plt.close(fig)

    # Fig 06: Predicted vs Actual + 30 sample [P10, P90] salary ranges
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    axes[0].scatter(oof_df["y_true"] / 1000.0, oof_df["catboost_tab_text"] / 1000.0, alpha=0.18, s=10, color="#2563eb")
    axes[0].plot([0, 450], [0, 450], "r--", lw=1.4, label="Ideal y = x")
    axes[0].set_xlim(0, 450)
    axes[0].set_ylim(0, 450)
    axes[0].set_title("CatBoost (Tab + Text): Predicted vs Actual Salary")
    axes[0].set_xlabel("Actual Net Salary (thousand RUB)")
    axes[0].set_ylabel("Predicted Net Salary (thousand RUB)")
    axes[0].legend()

    order = np.argsort(oof_df["q50_rub"].to_numpy())
    pick = order[np.linspace(150, len(order) - 150, 30, dtype=int)]
    sub = oof_df.iloc[pick].reset_index(drop=True)
    x = np.arange(len(sub))
    lo, mid, hi, yt = sub["q10_rub"] / 1000.0, sub["q50_rub"] / 1000.0, sub["q90_rub"] / 1000.0, sub["y_true"] / 1000.0
    inside = (yt >= lo) & (yt <= hi)
    axes[1].fill_between(x, lo, hi, color="#93c5fd", alpha=0.45, label="Estimated range [P10, P90]")
    axes[1].plot(x, mid, color="#1d4ed8", lw=1.5, label="Predicted median (P50)")
    axes[1].scatter(x[inside], yt[inside], color="#059669", s=24, zorder=4, label="Actual (inside)")
    axes[1].scatter(x[~inside], yt[~inside], color="#dc2626", s=26, marker="x", zorder=5, label="Actual (outside)")
    axes[1].set_title("Estimated Salary Ranges [P10, P90] on 30 Validation Postings")
    axes[1].set_xlabel("Validation vacancies (sorted by predicted salary)")
    axes[1].set_ylabel("Monthly Net Salary (thousand RUB)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "06_salary_ranges.png", dpi=160)
    plt.close(fig)

    # Fig 07: Grouped Permutation Importance (+RUB MAE) + Ridge keywords
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    perm_df = pd.DataFrame(perm_importance)
    sns.barplot(data=perm_df, y="feature_group", x="mae_increase_rub", color="#2563eb", ax=axes[0])
    axes[0].set_title("Permutation Importance: Extra MAE When Shuffled (+RUB)")
    axes[0].set_xlabel("MAE increase when feature group is shuffled (RUB)")
    axes[0].set_ylabel("")
    for idx, val in enumerate(perm_df["mae_increase_rub"]):
        axes[0].text(val + 150, idx, f"+{val:,.0f} RUB", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(1000.0, perm_df["mae_increase_rub"].max() * 1.22))

    tok_df = pd.concat(
        [pd.DataFrame(keywords["top_positive"]), pd.DataFrame(keywords["top_negative"])],
        ignore_index=True,
    ).sort_values("coef")
    axes[1].barh(tok_df["term"], tok_df["coef"], color=["#dc2626" if c < 0 else "#059669" for c in tok_df["coef"]])
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_title("Ridge Regression: Top Words Raising vs Lowering Salary")
    axes[1].set_xlabel("Log-salary coefficient")
    plt.tight_layout()
    fig.savefig(fig_dir / "07_explainability_importance_ridge.png", dpi=160)
    plt.close(fig)

    # Fig 08: Top 20 IT Skills median salary
    sk = pd.DataFrame(top_skills).sort_values("median_net_rub", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    y_pos = np.arange(len(sk))
    ax.hlines(y_pos, sk["p25_net_rub"] / 1000.0, sk["p75_net_rub"] / 1000.0, color="#93c5fd", lw=5, label="IQR (P25 to P75)")
    ax.scatter(sk["median_net_rub"] / 1000.0, y_pos, color="#1d4ed8", s=45, zorder=3, label="Median Net RUB")
    med_k = float(lab["salary_net_rub"].median()) / 1000.0
    ax.axvline(med_k, color="#dc2626", ls="--", lw=1.2, label=f"Market median ({med_k:.1f}k)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['skill']} (n={r['n_disclosed']})" for _, r in sk.iterrows()], fontsize=9)
    ax.set_xlabel("Monthly Net Salary (thousand RUB)")
    ax.set_title("Top 20 IT Skills on hh.ru: Median Net Salary and IQR")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(fig_dir / "08_top_skills_salary.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Retrain all models from scratch.")
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_dirs()
    fig_dir = paths.reports / "figures"

    lab = pd.read_parquet(paths.data_processed / "vacancies_labeled.parquet")
    unl = pd.read_parquet(paths.data_processed / "vacancies_unlabeled.parquet")
    folds_df = pd.read_parquet(paths.data_processed / "folds.parquet")
    lab = lab.merge(folds_df, on="vacancy_id", how="inner")
    folds = lab["fold"].to_numpy()
    y_true = lab["salary_net_rub"].to_numpy(dtype=np.float64)

    cache_path = paths.data_interim / "oof_predictions.parquet"
    cache = pd.read_parquet(cache_path) if (cache_path.exists() and not args.retrain) else None

    def _reuse_or_run(cache_cols: tuple[str, ...], fn: Any) -> np.ndarray:
        if cache is not None:
            for col in cache_cols:
                if col in cache.columns and len(cache) == len(lab):
                    print(f"[reuse] {col}", flush=True)
                    return cache[col].to_numpy(dtype=np.float64)
        return fn()

    oof = pd.DataFrame({"vacancy_id": lab["vacancy_id"], "fold": folds, "y_true": y_true})

    def _dummy() -> np.ndarray:
        out = np.zeros_like(y_true)
        for f in range(5):
            out[folds == f] = np.median(y_true[folds != f])
        return out

    oof["dummy_median"] = _reuse_or_run(("dummy_median",), _dummy)
    oof["ridge_tab"] = _reuse_or_run(("ridge_tab",), lambda: run_cv_ridge(lab, folds, include_text=False))
    oof["ridge_tab_text"] = _reuse_or_run(("ridge_tab_text",), lambda: run_cv_ridge(lab, folds, include_text=True))
    oof["lgbm_tab_text"] = _reuse_or_run(("lgbm_tab_text",), lambda: run_cv_lgbm(lab, folds))
    oof["catboost_tab"] = _reuse_or_run(
        ("catboost_tab", "cb_tab_log_rmse"), lambda: run_cv_catboost(lab, folds, include_text=False)[0]
    )

    if cache is not None and any(c in cache.columns for c in ("catboost_tab_text", "cb_txt_log_rmse")):
        col = "catboost_tab_text" if "catboost_tab_text" in cache.columns else "cb_txt_log_rmse"
        print(f"[reuse] {col}", flush=True)
        oof["catboost_tab_text"] = cache[col].to_numpy(dtype=np.float64)
        cb_artifacts = fit_fold0_catboost(lab, folds)
    else:
        oof["catboost_tab_text"], cb_artifacts = run_cv_catboost(lab, folds, include_text=True)

    # Quantile salary ranges [P10, P50, P90]
    if cache is not None and all(c in cache.columns for c in ("q10_rub", "q50_rub", "q90_rub")):
        print("[reuse] quantile ranges (P10, P50, P90)", flush=True)
        for col in ("q10_rub", "q50_rub", "q90_rub"):
            oof[col] = cache[col].to_numpy(dtype=np.float64)
    elif cache is not None and all(c in cache.columns for c in ("q10_raw_rub", "q50_raw_rub", "q90_raw_rub")):
        print("[reuse] quantile ranges from raw cache (P10, P50, P90)", flush=True)
        oof["q10_rub"] = cache["q10_raw_rub"].to_numpy(dtype=np.float64)
        oof["q50_rub"] = cache["q50_raw_rub"].to_numpy(dtype=np.float64)
        oof["q90_rub"] = cache["q90_raw_rub"].to_numpy(dtype=np.float64)
    else:
        print("[train] 5-fold LightGBM Quantile Regression (P10, P50, P90) ...", flush=True)
        q_preds = run_cv_lgbm_quantiles(lab, folds)
        oof["q10_rub"], oof["q50_rub"], oof["q90_rub"] = q_preds[:, 0], q_preds[:, 1], q_preds[:, 2]

    specs = [
        ("catboost_tab_text", "CatBoost (Tabular + Text)", "Tabular + Text"),
        ("ridge_tab_text", "Ridge (Tabular + Text)", "Tabular + Text"),
        ("lgbm_tab_text", "LightGBM (Tabular + Text)", "Tabular + Text"),
        ("catboost_tab", "CatBoost (Tabular only)", "Tabular only"),
        ("ridge_tab", "Ridge (Tabular only)", "Tabular only"),
        ("dummy_median", "Dummy Median", "Baseline"),
    ]
    summary_df = (
        pd.DataFrame([evaluate_model(y_true, oof[k].to_numpy(), name, feat) for k, name, feat in specs])
        .sort_values("mae_rub", ascending=True)
        .reset_index(drop=True)
    )
    print("\n=== 6-Model Salary Prediction Comparison ===")
    print(summary_df.to_string(index=False))

    range_stats = compute_range_coverage(y_true, oof["q10_rub"], oof["q90_rub"])
    print("\n=== Salary Range [P10, P90] Evaluation ===", range_stats)

    perm_importance = compute_permutation_importance(cb_artifacts, n_repeats=5)
    print("\n=== Grouped Permutation Importance (Fold 0 Validation) ===")
    print(pd.DataFrame(perm_importance).to_string(index=False))

    keywords = extract_ridge_keywords(lab, top_n=10)
    top_skills = compute_top_skills(lab, unl, top_n=20)

    oof.to_parquet(cache_path, index=False)
    summary_df.to_csv(paths.reports / "salary_models_summary.csv", index=False)

    report = {
        "models_summary": summary_df.to_dict(orient="records"),
        "salary_range_p10_p90": range_stats,
        "permutation_importance_groups": perm_importance,
        "ridge_keywords": keywords,
        "top_20_skills": top_skills,
    }
    report_path = paths.reports / "salary_models_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_figures(summary_df, lab, oof, perm_importance, keywords, top_skills, fig_dir)
    print(f"\n[OK] Saved clean Goal 1 & 2 outputs -> {report_path}")


if __name__ == "__main__":
    main()
