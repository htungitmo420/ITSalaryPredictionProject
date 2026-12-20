"""Unit tests for leakage-free inference feature builder."""

import pandas as pd

from hh_salary.models.features import (
    CAT_COLS,
    NUM_COLS,
    add_inference_features,
    build_sklearn_preprocessor,
)


def test_add_inference_features_no_leakage_and_transforms_cleanly() -> None:
    df = pd.DataFrame(
        {
            "area_id": ["1", "2", "99", "99", "1", "2"],
            "experience_id": ["noExperience", "between1And3", "between3And6", "moreThan6", "between1And3", "between3And6"],
            "primary_role_id": ["96", "96", "165", "165", "113", "113"],
            "employment_id": ["FULL"] * 6,
            "schedule_id": ["FIVE_ON_TWO_OFF"] * 6,
            "is_remote": [True, False, True, False, False, True],
            "is_hybrid": [False, True, False, True, False, False],
            "is_on_site": [False, True, False, True, True, False],
            "is_internship": [True, False, False, False, False, False],
            "employer_trusted": [True] * 6,
            "employer_accredited_it": [True, False, True, None, False, True],
            "has_test": [False] * 6,
            "n_key_skills": [3, 5, 4, 2, 0, 6],
            "description_len": [500, 1200, 800, 2000, 300, 1500],
            "title_masked": [
                "Junior Python Developer",
                "Middle Backend Developer",
                "Senior Data Developer",
                "Lead ML Engineer",
                "System Engineer",
                "DevOps Engineer",
            ],
            "description_masked": [
                "Python FastAPI SQL Docker Git",
                "Python Django PostgreSQL Redis Kafka",
                "PyTorch Transformers NLP ML Python",
                "LLM PyTorch Distributed Training Python",
                "Python Linux Networking Bash Windows Server",
                "Kubernetes Docker Terraform CI CD Linux",
            ],
            "key_skills": [
                "Python|SQL|Git",
                "Python|Django|PostgreSQL",
                "Python|PyTorch|NLP",
                "PyTorch|ML",
                "",
                "Docker|Kubernetes|Linux",
            ],
        }
    )

    tr_df, top_areas = add_inference_features(df, n_top_areas=2)
    assert set(top_areas).issubset({"1", "2", "99"})
    for col in CAT_COLS + NUM_COLS:
        assert col in tr_df.columns

    prep_tab = build_sklearn_preprocessor(include_text=False)
    x_tab = prep_tab.fit_transform(tr_df)
    assert x_tab.shape[0] == 6

    prep_txt = build_sklearn_preprocessor(include_text=True, max_desc_features=50, max_title_features=20)
    x_txt = prep_txt.fit_transform(tr_df)
    assert x_txt.shape[0] == 6
    assert x_txt.shape[1] >= x_tab.shape[1]
