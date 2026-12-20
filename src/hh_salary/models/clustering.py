"""Unsupervised role clustering and selection-bias utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import Normalizer


def build_jd_embeddings(
    df: pd.DataFrame,
    *,
    max_features: int = 12000,
    n_components: int = 64,
    random_state: int = 42,
) -> tuple[np.ndarray, Any, TfidfVectorizer, TruncatedSVD]:
    """Build L2-normalized SVD embeddings from masked title, description, and key skills."""
    title = df["title_masked"].fillna("").astype(str)
    skills = df["key_skills"].fillna("").astype(str).str.replace("|", " ", regex=False)
    desc = df["description_masked"].fillna("").astype(str)
    # Upweight title & key skills slightly so clustering captures role/stack sharply
    corpus = (title + " " + title + " " + skills + " " + desc).tolist()

    tfidf = TfidfVectorizer(
        max_features=max_features,
        min_df=5,
        max_df=0.80,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_tfidf = tfidf.fit_transform(corpus)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    x_svd = svd.fit_transform(x_tfidf)
    x_norm = Normalizer(norm="l2").fit_transform(x_svd)
    return x_norm, x_tfidf, tfidf, svd


def sweep_kmeans_k(
    x_norm: np.ndarray,
    k_values: list[int],
    *,
    silhouette_sample_size: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate KMeans across candidate k values."""
    rows: list[dict[str, Any]] = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(x_norm)
        sil = float(
            silhouette_score(
                x_norm,
                labels,
                metric="cosine",
                sample_size=min(silhouette_sample_size, len(x_norm)),
                random_state=random_state,
            )
        )
        dbi = float(davies_bouldin_score(x_norm, labels))
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_cosine": round(sil, 4),
                "davies_bouldin": round(dbi, 4),
            }
        )
    return pd.DataFrame(rows)


def describe_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    x_tfidf: Any,
    feature_names: np.ndarray,
    *,
    top_n_terms: int = 8,
) -> pd.DataFrame:
    """Summarize each discovered cluster with top TF-IDF terms, salary median, and undisclosed rate."""
    rows: list[dict[str, Any]] = []
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        sub = df.iloc[mask]
        mean_vec = np.asarray(x_tfidf[mask].mean(axis=0)).ravel()
        top_idx = np.argsort(mean_vec)[-top_n_terms:][::-1]
        top_terms = ", ".join(str(feature_names[i]) for i in top_idx)

        labeled_sub = sub[sub["has_salary"]]
        median_sal = (
            round(float(labeled_sub["salary_net_rub"].median()), 0)
            if len(labeled_sub) > 0
            else np.nan
        )
        top_role = (
            str(sub["primary_role_name"].value_counts().index[0])
            if sub["primary_role_name"].notna().any()
            else "unknown"
        )
        rows.append(
            {
                "cluster_id": int(cid),
                "n_total": int(mask.sum()),
                "n_labeled": len(labeled_sub),
                "undisclosed_pct": round(float((~sub["has_salary"]).mean() * 100.0), 1),
                "median_net_rub": median_sal,
                "top_hh_role": top_role,
                "top_terms": top_terms,
            }
        )
    return pd.DataFrame(rows).sort_values("median_net_rub", ascending=False).reset_index(drop=True)
