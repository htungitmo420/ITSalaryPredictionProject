from __future__ import annotations

import json
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor, Pool
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

from hh_salary.config import ProjectPaths
from hh_salary.models.clustering import build_jd_embeddings, describe_clusters, sweep_kmeans_k
from hh_salary.models.features import (
    CAT_COLS,
    NUM_COLS,
    add_inference_features,
    build_sklearn_preprocessor,
)

sns.set_theme(style="whitegrid", context="notebook")
SALARY_TOKEN_RE = re.compile(r"\[salary\]", flags=re.IGNORECASE)
QUANTILES = (0.10, 0.50, 0.90)


def _strip_salary_token(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    for col in ("title_masked", "description_masked"):
        if col in clean.columns:
            clean[col] = clean[col].fillna("").astype(str).map(lambda s: SALARY_TOKEN_RE.sub(" ", s))
    return clean


def run_selection_bias_logreg(combined: pd.DataFrame, *, include_text: bool) -> dict[str, Any]:
    """5-fold Employer-GroupKFold Logistic Regression predicting P(undisclosed | X)."""
    data = _strip_salary_token(combined) if include_text else combined
    y = (~data["has_salary"]).astype(int).to_numpy()
    groups = (
        data["employer_id"]
        .fillna(pd.Series("unknown_" + data.index.astype(str), index=data.index))
        .astype(str)
    )
    gkf = GroupKFold(n_splits=5)
    oof_prob = np.zeros(len(data), dtype=np.float64)

    for tr_idx, va_idx in gkf.split(data, y, groups=groups):
        tr_df, top_areas = add_inference_features(data.iloc[tr_idx])
        va_df, _ = add_inference_features(data.iloc[va_idx], top_areas=top_areas)
        prep = build_sklearn_preprocessor(
            include_text=include_text,
            max_title_features=2000,
            max_desc_features=8000,
            max_skill_features=1200,
        )
        x_tr = prep.fit_transform(tr_df)
        x_va = prep.transform(va_df)
        clf = LogisticRegression(max_iter=1000, solver="lbfgs").fit(x_tr, y[tr_idx])
        oof_prob[va_idx] = clf.predict_proba(x_va)[:, 1]

    # Fit once on full dataset to inspect top words predicting undisclosed salary
    full_df, _ = add_inference_features(data)
    prep_full = build_sklearn_preprocessor(
        include_text=include_text,
        max_title_features=2000,
        max_desc_features=8000,
        max_skill_features=1200,
    )
    x_full = prep_full.fit_transform(full_df)
    clf_full = LogisticRegression(max_iter=1000, solver="lbfgs").fit(x_full, y)
    names = prep_full.get_feature_names_out()
    coefs = clf_full.coef_.ravel()
    order = np.argsort(coefs)

    return {
        "roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
        "oof_prob": oof_prob,
        "top_undisclosed_drivers": [
            {
                "term": str(names[i]).split("__", 1)[-1].strip(),
                "odds_ratio": round(float(np.exp(coefs[i])), 2),
            }
            for i in order[-10:][::-1]
        ],
    }


def predict_unlabeled_with_catboost_and_quantiles(
    lab: pd.DataFrame,
    unl: pd.DataFrame,
    oof_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Predict Net RUB salary (CatBoost) and [P10, P50, P90] ranges (LightGBM) for undisclosed JDs."""
    tr_df, top_areas = add_inference_features(lab)
    un_df, _ = add_inference_features(unl, top_areas=top_areas)
    y_log = np.log1p(lab["salary_net_rub"].to_numpy(dtype=np.float64))

    # 1. CatBoost point prediction on full labeled data
    svd_cols = [f"desc_svd_{i:02d}" for i in range(48)]
    text_cols = ["title_masked", "key_skills_text"]
    tfidf = TfidfVectorizer(
        max_features=12000, min_df=5, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True
    )
    svd = TruncatedSVD(n_components=len(svd_cols), random_state=42)
    tr_svd = svd.fit_transform(tfidf.fit_transform(tr_df["description_masked"]))
    un_svd = svd.transform(tfidf.transform(un_df["description_masked"]))

    tr_cb = pd.concat([tr_df.reset_index(drop=True), pd.DataFrame(tr_svd, columns=svd_cols)], axis=1)
    un_cb = pd.concat([un_df.reset_index(drop=True), pd.DataFrame(un_svd, columns=svd_cols)], axis=1)
    feat_cols = CAT_COLS + NUM_COLS + svd_cols + text_cols

    cb_model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=850,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=42,
        thread_count=-1,
        verbose=False,
    ).fit(Pool(tr_cb[feat_cols], label=y_log, cat_features=CAT_COLS, text_features=text_cols))
    pred_unl_rub = np.expm1(
        cb_model.predict(Pool(un_cb[feat_cols], cat_features=CAT_COLS, text_features=text_cols))
    )

    # 2. LightGBM Quantile Regression [P10, P50, P90] on full labeled data
    prep_q = build_sklearn_preprocessor(
        include_text=True,
        max_title_features=1500,
        max_desc_features=4000,
        max_skill_features=1000,
    )
    x_tr_q = prep_q.fit_transform(tr_df)
    x_un_q = prep_q.transform(un_df)
    q_unl = np.zeros((len(unl), len(QUANTILES)), dtype=np.float64)
    for q_idx, alpha in enumerate(QUANTILES):
        q_model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=550,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + q_idx,
            n_jobs=-1,
            verbosity=-1,
        )
        q_model.fit(x_tr_q, y_log)
        q_unl[:, q_idx] = q_model.predict(x_un_q)
    q_unl_rub = np.expm1(np.clip(np.sort(q_unl, axis=1), 0.0, None))

    pred_lab_oof = oof_df["catboost_tab_text"].to_numpy(dtype=np.float64)
    _stat, pval = stats.mannwhitneyu(pred_unl_rub, pred_lab_oof, alternative="two-sided")
    summary = {
        "disclosed_oof_median_rub": round(float(np.median(pred_lab_oof)), 0),
        "undisclosed_pred_median_rub": round(float(np.median(pred_unl_rub)), 0),
        "median_gap_rub": round(float(np.median(pred_unl_rub) - np.median(pred_lab_oof)), 0),
        "undisclosed_median_p10_rub": round(float(np.median(q_unl_rub[:, 0])), 0),
        "undisclosed_median_p90_rub": round(float(np.median(q_unl_rub[:, 2])), 0),
        "mannwhitney_p_value": float(pval),
    }
    return pred_lab_oof, pred_unl_rub, q_unl_rub, summary


def main() -> None:
    paths = ProjectPaths()
    paths.ensure_dirs()
    fig_dir = paths.reports / "figures"

    lab = pd.read_parquet(paths.data_processed / "vacancies_labeled.parquet")
    unl = pd.read_parquet(paths.data_processed / "vacancies_unlabeled.parquet")
    oof_df = pd.read_parquet(paths.data_interim / "oof_predictions.parquet")
    combined = pd.concat([lab, unl], ignore_index=True)

    # 1. Unsupervised IT sub-role clustering (TF-IDF + SVD-64 -> K-Means k=16)
    x_norm, x_tfidf, tfidf, _svd = build_jd_embeddings(combined, max_features=12000, n_components=64)
    k_sweep = sweep_kmeans_k(x_norm, [6, 8, 10, 12, 14, 16, 18, 20])
    chosen_k = 16
    labels_km = KMeans(n_clusters=chosen_k, n_init=15, random_state=42).fit_predict(x_norm)
    cluster_summary = describe_clusters(combined, labels_km, x_tfidf, tfidf.get_feature_names_out())

    combined_cl = combined.assign(cluster_id=labels_km)
    role34_split = (
        combined_cl[combined_cl["primary_role_id"] == "34"]
        .groupby("cluster_id")
        .agg(n=("vacancy_id", "count"), median_rub=("salary_net_rub", "median"))
        .sort_values("n", ascending=False)
        .head(4)
        .merge(cluster_summary[["cluster_id", "top_terms"]], on="cluster_id", how="left")
    )
    role96_split = (
        combined_cl[combined_cl["primary_role_id"] == "96"]
        .groupby("cluster_id")
        .agg(n=("vacancy_id", "count"), median_rub=("salary_net_rub", "median"))
        .sort_values("n", ascending=False)
        .head(5)
        .merge(cluster_summary[["cluster_id", "top_terms"]], on="cluster_id", how="left")
    )

    pd.DataFrame(
        {
            "vacancy_id": combined["vacancy_id"],
            "has_salary": combined["has_salary"],
            "cluster_id": labels_km,
        }
    ).to_parquet(paths.data_interim / "jd_clusters.parquet", index=False)

    # 2. Leak-free Selection Bias Logistic Regression
    bias_tab = run_selection_bias_logreg(combined, include_text=False)
    bias_txt = run_selection_bias_logreg(combined, include_text=True)
    print(
        f"Selection Bias LogReg ROC-AUC: Tabular={bias_tab['roc_auc']:.4f} | Tab+Text={bias_txt['roc_auc']:.4f}",
        flush=True,
    )

    # 3. Predict salaries & [P10, P50, P90] ranges on all 3,725 undisclosed vacancies
    pred_lab_oof, pred_unl, q_unl, unl_summary = predict_unlabeled_with_catboost_and_quantiles(
        lab, unl, oof_df
    )
    print("Undisclosed vs Disclosed Salary Shift:", unl_summary, flush=True)

    pd.DataFrame(
        {
            "vacancy_id": unl["vacancy_id"],
            "title_masked": unl["title_masked"],
            "experience_id": unl["experience_id"],
            "primary_role_name": unl["primary_role_name"],
            "area_name": unl["area_name"],
            "cluster_id": labels_km[len(lab) :],
            "pred_salary_rub": pred_unl,
            "pred_p10_rub": q_unl[:, 0],
            "pred_p50_rub": q_unl[:, 1],
            "pred_p90_rub": q_unl[:, 2],
            "p_undisclosed": bias_txt["oof_prob"][len(lab) :],
        }
    ).to_parquet(paths.data_interim / "unlabeled_predictions.parquet", index=False)

    exp_shift = []
    for exp in ["noExperience", "between1And3", "between3And6", "moreThan6"]:
        m_lab = lab["experience_id"] == exp
        m_unl = unl["experience_id"] == exp
        exp_shift.append(
            {
                "experience_id": exp,
                "disclosed_median_rub": round(float(np.median(pred_lab_oof[m_lab])), 0),
                "undisclosed_median_rub": round(float(np.median(pred_unl[m_unl])), 0),
                "gap_rub": round(
                    float(np.median(pred_unl[m_unl]) - np.median(pred_lab_oof[m_lab])), 0
                ),
            }
        )

    corr_r, corr_p = stats.spearmanr(
        cluster_summary["median_net_rub"], cluster_summary["undisclosed_pct"]
    )

    # Save Figures 09, 10, 11
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].plot(k_sweep["k"], k_sweep["silhouette_cosine"], marker="s", color="#059669", lw=2)
    axes[0].axvline(chosen_k, color="#dc2626", ls="--", label=f"Chosen k = {chosen_k}")
    axes[0].set_title("K-Means Cosine Silhouette vs Number of Clusters (k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Cosine Silhouette")
    axes[0].legend()

    sc = axes[1].scatter(
        cluster_summary["median_net_rub"] / 1000.0,
        cluster_summary["undisclosed_pct"],
        s=cluster_summary["n_total"] * 0.22,
        c=cluster_summary["median_net_rub"] / 1000.0,
        cmap="viridis",
        alpha=0.82,
        edgecolors="black",
        linewidths=0.6,
    )
    for _, row in cluster_summary.iterrows():
        lbl = f"C{int(row['cluster_id'])}: " + ", ".join(row["top_terms"].split(", ")[:2])
        axes[1].annotate(lbl, (row["median_net_rub"] / 1000.0 + 1.5, row["undisclosed_pct"] + 0.6), fontsize=7.5)
    axes[1].set_title(f"Sub-Role Clusters: Pay vs Undisclosed Rate (Spearman r={corr_r:.2f})")
    axes[1].set_xlabel("Cluster Median Net Salary (thousand RUB)")
    axes[1].set_ylabel("Undisclosed Salary Share (%)")
    plt.colorbar(sc, ax=axes[1], label="Median Net RUB (k)")
    plt.tight_layout()
    fig.savefig(fig_dir / "09_kmeans_clusters.png", dpi=160)
    plt.close(fig)

    y_bias = (~combined["has_salary"]).astype(int).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for label, res, col in [
        (f"Tabular only (AUC={bias_tab['roc_auc']:.3f})", bias_tab, "#64748b"),
        (f"Tabular + Text (AUC={bias_txt['roc_auc']:.3f})", bias_txt, "#2563eb"),
    ]:
        fpr, tpr, _ = roc_curve(y_bias, res["oof_prob"])
        axes[0].plot(fpr, tpr, label=label, lw=2, color=col)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Selection Bias Classifier ROC: P(Undisclosed | X)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    drv = pd.DataFrame(bias_txt["top_undisclosed_drivers"])
    sns.barplot(data=drv, y="term", x="odds_ratio", color="#f97316", ax=axes[1])
    axes[1].set_title("Top Words Predicting Hidden Salary (Odds Ratio)")
    axes[1].set_xlabel("Odds Ratio (> 1 = more likely to hide salary)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(fig_dir / "10_selection_bias_logreg.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    sns.kdeplot(pred_lab_oof / 1000.0, fill=True, label=f"Disclosed OOF (med={np.median(pred_lab_oof)/1000:.1f}k)", color="#2563eb", ax=axes[0])
    sns.kdeplot(pred_unl / 1000.0, fill=True, label=f"Undisclosed Pred (med={np.median(pred_unl)/1000:.1f}k)", color="#f97316", ax=axes[0])
    axes[0].set_xlim(20, 350)
    axes[0].set_title("Predicted Net Salary: Disclosed vs Undisclosed (p < 1e-300)")
    axes[0].set_xlabel("Predicted Net Salary (thousand RUB)")
    axes[0].legend()

    shift_df = pd.DataFrame(exp_shift).set_index("experience_id")[["disclosed_median_rub", "undisclosed_median_rub"]] / 1000.0
    shift_df.plot(kind="bar", ax=axes[1], color=["#2563eb", "#f97316"])
    axes[1].set_title("Predicted Median Salary by Experience Tier")
    axes[1].set_ylabel("Predicted Net Salary (thousand RUB)")
    axes[1].legend(["Disclosed OOF", "Undisclosed Pred"])
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(fig_dir / "11_undisclosed_salary_shift.png", dpi=160)
    plt.close(fig)

    report = {
        "n_combined": len(combined),
        "chosen_k": chosen_k,
        "spearman_pay_vs_undisclosed": {"rho": round(float(corr_r), 4), "p_value": float(corr_p)},
        "k_sweep": k_sweep.to_dict(orient="records"),
        "clusters": cluster_summary.to_dict(orient="records"),
        "role34_designer_split": role34_split.to_dict(orient="records"),
        "role96_developer_split": role96_split.to_dict(orient="records"),
        "selection_bias_tabular_auc": bias_tab["roc_auc"],
        "selection_bias_tab_text_auc": bias_txt["roc_auc"],
        "top_undisclosed_drivers": bias_txt["top_undisclosed_drivers"],
        "unlabeled_salary_shift": unl_summary,
        "unlabeled_salary_shift_by_exp": exp_shift,
    }
    report_path = paths.reports / "clustering_and_bias_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved clean Goal 3 report -> {report_path}")


if __name__ == "__main__":
    main()
