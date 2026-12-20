# IT Salary Prediction, Explainability, and Role Clustering (hh.ru)

A practical machine learning project built on self-collected Russian IT job postings from the official HeadHunter API (`api.hh.ru`).

## Project Goals

In my 30-day Russia-wide `hh.ru` snapshot across all 25 IT professional roles, only 44.0% of vacancies disclosed a salary (11,153 of 25,356). In this individual project, I address three concrete goals:

1. **Predict monthly Net RUB salary and estimate salary ranges** for IT vacancies, including postings that hide their salary.
2. **Identify key skills and textual factors driving compensation**
3. **Discover real IT sub-roles via unsupervised clustering** of job descriptions and **test for selection bias** between disclosed and undisclosed vacancies.

## Dataset and Leakage Controls

I collected the dataset directly through `api.hh.ru` using proportional sampling across all 25 IT roles and 4 experience levels.

- **Normalization:** I converted foreign currencies (`USD`, `EUR`) to RUB via Central Bank of Russia daily rates, converted gross salaries to net (`x 0.87`), kept only monthly salaries inside `[15,000, 1,500,000]` Net RUB, and removed duplicate reposts.
- **Salary text masking:** Explicit salary numbers appeared inside the job description text in **19.5%** of labeled postings. I replaced all salary mentions with `[SALARY]` while preserving unrelated numbers.
- **Final datasets:**
  - `data/processed/vacancies_labeled.parquet`: **9,089** monthly IT vacancies across **5,935** employers (median **104,400 RUB**, mean **125,212 RUB**, IQR **70,000 to 154,500 RUB**).
  - `data/processed/vacancies_unlabeled.parquet`: **3,725** strictly undisclosed IT vacancies.
- **Validation split:** Every model uses the same fixed **5-fold Employer-Grouped Cross-Validation** so no company appears in both training and validation sets.

## 1. Monthly Net RUB Salary & Range Prediction

All models predict `log1p(salary_net_rub)` using only inference-safe inputs (metadata, skills, masked title, and masked description) and are evaluated on the same 5-fold Employer-GroupKFold split:

| Rank | Model                | Features       |  MAE (RUB) | MdAPE (%) |         R2 |
| ---: | -------------------- | -------------- | ---------: | --------: | ---------: |
|    1 | **CatBoost**         | Tabular + Text | **31,719** | **20.16** | **0.5635** |
|    2 | **Ridge Regression** | Tabular + Text |     31,848 |     20.34 |     0.5651 |
|    3 | **LightGBM**         | Tabular + Text |     32,138 |     20.61 |     0.5450 |
|    4 | CatBoost             | Tabular only   |     34,374 |     21.93 |     0.4976 |
|    5 | Ridge Regression     | Tabular only   |     35,207 |     22.95 |     0.4866 |
|    6 | Dummy Median         | Baseline       |     54,604 |     38.80 |    -0.0763 |

- **Main takeaway:** Adding job description text lowers MAE by **9.5%** for Ridge (`35,207` -> `31,848 RUB`) and **7.7%** for CatBoost (`34,374` -> `31,719 RUB`). **CatBoost (Tabular + Text)** achieves the lowest overall MAE (**31,719 RUB**, median percentage error **20.16%**).
- **Salary range estimation (`[P10, P90]`):** I trained 5-fold **LightGBM Quantile Regression** (`alpha = 0.10, 0.50, 0.90`) to produce a practical low-to-high range for every posting (including all 3,725 undisclosed vacancies). On unseen employers, **71.8%** of actual salaries fall inside `[P10, P90]` with a median range width of **78,228 RUB**.

### Example Predictions on Real Undisclosed `hh.ru` Vacancies

All 3,725 undisclosed-salary predictions are saved in `data/interim/unlabeled_predictions.parquet`. Five real postings from different IT roles and experience levels:

| Vacancy (hh.ru)                                                                      | City             | Experience    | Key Skills                                      | Predicted Net Salary (CatBoost) | Estimated Range `[P10, P90]` (LightGBM) |
| ------------------------------------------------------------------------------------ | ---------------- | ------------- | ----------------------------------------------- | ------------------------------: | --------------------------------------: |
| [Менеджер службы технической поддержки](https://hh.ru/vacancy/139978397)             | Saint Petersburg | No experience | Tech Support, Databases                         |                  **65,000 RUB** |                    51,000 to 91,000 RUB |
| [Data Analyst / Аналитик данных](https://hh.ru/vacancy/140411116)                    | Moscow           | 1 to 3 yrs    | SQL, Airflow, pandas, sklearn, FastAPI          |                 **165,000 RUB** |                  112,000 to 196,000 RUB |
| [QA Automation Engineer (Python, API, Ozon Bank)](https://hh.ru/vacancy/140360753)   | Saint Petersburg | 3 to 6 yrs    | Python, Pytest, API Automation                  |                 **174,000 RUB** |                   93,000 to 219,000 RUB |
| [Backend Developer Python + React (Middle/Middle+)](https://hh.ru/vacancy/140114980) | Moscow           | 3 to 6 yrs    | Python, FastAPI, PostgreSQL, Docker, K8s        |                 **198,000 RUB** |                  144,000 to 251,000 RUB |
| [Lead DevOps](https://hh.ru/vacancy/140377564)                                       | Moscow           | 6+ yrs        | Kubernetes, Terraform, Ansible, Linux, Highload |                 **338,000 RUB** |                  129,000 to 393,000 RUB |

## 2. Key Skills and Textual Factors Driving Compensation

- **Permutation Feature Importance (CatBoost on validation fold, 5 repeats):** Shuffling **Job Description Text** increases validation MAE by **+8,077 RUB** (+- 320), followed by **Experience Level** (**+7,685 RUB**), **Location / City** (**+6,153 RUB**), **hh.ru Role Tag** (**+1,299 RUB**), **Work Format & Employer** (**+992 RUB**), **Job Title** (**+676 RUB**), and **Key Skills** (**+115 RUB** alone, because skills strongly overlap with the job description text).
- **Ridge text weights:** Top words pushing salary up are `опыт` (`+0.471`), `опыт разработки` (`+0.325`), `дмс` (`+0.318`), `ментор` (`+0.309`), `senior` (`+0.300`), and `релокация` (`+0.296`). Top words pushing salary down are `стажер` (`-0.693`), `junior` (`-0.383`), `учреждения` (`-0.361`), and `профессиональное образование` (`-0.315`).
- **Top 20 IT skills (`key_skills`):** Engineering and leadership skills lead well above the `104.4k RUB` market median (`Управление командой` `177.5k`, `PostgreSQL` `174.0k`, `Python` `170.0k`, `Git` `167.7k`, `SQL` `140.7k`, `1С программирование` `140.0k`), while support and PC setup skills sit at the lower end (`Техническая поддержка` `72.3k`, `Настройка ПК` `77.0k`, `Настройка ПО` `78.3k`).
- **Geography and work format:** Moscow (`150.0k RUB`) exceeds Saint Petersburg (`110.0k RUB`) and other regions (`83.1k RUB`); remote roles (`130.5k RUB`) exceed on-site-only roles (`100.0k RUB`).

## 3. Unsupervised IT Sub-Role Clustering & Selection Bias

- **Sub-role discovery (TF-IDF + SVD-64 -> K-Means, `k = 16`):** Clustering all 12,814 job descriptions separates noisy `hh.ru` categories into real sub-roles:
  - Inside **Role 34 (_Designer_)**, K-Means isolates **198 florists** (`флорист, букетов`, `60k RUB`, `0.5%` undisclosed) and **257 furniture/sales designers** (`мебели`, `110k RUB`) from graphic/UI designers (`80k RUB`).
  - Inside **Role 96 (_Developer_)**, K-Means separates **Backend/API** (`180k RUB`, `41.6%` undisclosed), **1C ERP** (`150k RUB`), and **general/embedded** (`130k RUB`).
  - Across the 16 clusters, higher-paying sub-roles hide salaries much more frequently.
- **Selection bias classifier (`P(undisclosed | X)`):** After removing all `[SALARY]` placeholders so there is zero leakage, 5-fold Employer-GroupKFold **Logistic Regression** achieves **ROC-AUC = 0.788** (Tabular only) and **0.838** (Tabular + Text). Top text indicators of a hidden salary are corporate benefits and negotiation phrases (`дмс` OR `51.9`, `страхование` OR `9.2`, `уровень` OR `7.9`, `обсуждается` OR `6.8`, `банка` OR `5.3`).
- **Predicted salary shift on undisclosed vacancies:** Running my CatBoost model on all **3,725 undisclosed postings** yields a predicted median of **171,584 RUB** (typical `[P10, P90]` range `110.6k to 215.9k RUB`) versus **103,203 RUB** on disclosed OOF predictions (**+68,380 RUB**, **+66.3%**, Mann-Whitney `p < 1e-300`). The upward gap persists inside every experience tier (`+14.0k` no experience, `+31.1k` 1 to 3 yrs, `+39.4k` 3 to 6 yrs, `+34.9k` 6+ yrs).

## Quickstart and Notebooks

```powershell
# 1. Install dependencies (Python 3.12)
uv sync --extra boosting --extra dev --extra notebooks

# 2. Verify lint and unit tests
uv run ruff check src scripts tests
uv run pytest -v

# 3. Open the 4 notebooks
uv run jupyter lab
```

Notebooks in `notebooks/` (all pre-executed with inline code and charts):

1. `01_data_and_eda.ipynb`: Dataset summary, leakage checks, salary distributions, and city/role/experience patterns.
2. `02_salary_prediction_and_ranges.ipynb`: Goal 1 (6-model comparison, CatBoost predictions, LightGBM `[P10, P90]` ranges, and 10 real undisclosed vacancy examples).
3. `03_explainability_and_skills.ipynb`: Goal 2 (Permutation Feature Importance, Ridge positive/negative keywords, and Top 20 IT skills pay).
4. `04_clustering_and_selection_bias.ipynb`: Goal 3 (K-Means `k = 16` sub-roles, noisy role splits, Logistic Regression selection bias, and undisclosed salary shift).
