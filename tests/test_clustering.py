"""Unit tests for L08 JD embedding & clustering helpers."""

import numpy as np
import pandas as pd

from hh_salary.models.clustering import build_jd_embeddings, describe_clusters, sweep_kmeans_k


def test_build_jd_embeddings_and_kmeans_sweep() -> None:
    df = pd.DataFrame(
        {
            "title_masked": ["Python Backend Developer"] * 6 + ["UI UX Designer"] * 6,
            "key_skills": ["Python|FastAPI|SQL"] * 6 + ["Figma|UX|Design"] * 6,
            "description_masked": [
                "Python backend microservices PostgreSQL Docker Kafka REST API"
            ]
            * 6
            + ["Figma prototypes user research design systems typography UI UX"] * 6,
            "has_salary": [True, True, False] * 4,
            "salary_net_rub": [200_000.0, 220_000.0, np.nan] * 2 + [120_000.0, 130_000.0, np.nan] * 2,
            "primary_role_name": ["Программист, разработчик"] * 6 + ["Дизайнер, художник"] * 6,
        }
    )
    x_norm, x_tfidf, tfidf, _ = build_jd_embeddings(df, max_features=200, n_components=4)
    assert x_norm.shape == (12, 4)

    sweep = sweep_kmeans_k(x_norm, [2, 3], silhouette_sample_size=12)
    assert list(sweep["k"]) == [2, 3]
    assert sweep.loc[0, "silhouette_cosine"] > 0.5

    labels = np.array([0] * 6 + [1] * 6)
    summary = describe_clusters(df, labels, x_tfidf, tfidf.get_feature_names_out(), top_n_terms=3)
    assert len(summary) == 2
    assert set(summary["n_total"]) == {6}
    assert summary["median_net_rub"].max() > summary["median_net_rub"].min()
