# F&B Business Survival Analysis & Closure Risk Prediction

End-to-end data engineering, exploratory analytics, non-parametric hypothesis testing, and machine learning benchmarking project analyzing **61,907 F&B establishments** from the [Yelp Open Dataset](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset) to identify survival drivers and predict business closure risk.

---

## Business Context & Objectives

Food and beverage (F&B) businesses face high early-stage attrition, yet closure risk varies significantly across operating longevity, customer engagement, pricing tier, category mix, and geography. This project addresses three practical decision-making needs:

1. **Early-Warning Risk Monitoring:** Detect establishments at elevated risk of closing (`Event = 1`) under natural class imbalance (~30.7% closed vs. ~69.3% active).
2. **Site & Concept Benchmarking:** Quantify how price segments, store categories, and city markets correlate with closure rates.
3. **Model Trade-off Evaluation:** Compare six classifier families on a single standardized holdout split to align model selection with precision-oriented vs. recall-oriented business costs.

---

## DA / DE / AE Competencies Highlighted

- **Data Engineering (DE):** Chunked streaming ingestion and aggregation of large raw JSON logs (`yelp_academic_dataset_business.json` + `yelp_academic_dataset_checkin.json`) joined on `business_id` into analytical tables.
- **Analytics Engineering (AE):** Layered data organization (`raw` → `interim` → `processed` → `splits`), explicit schema and data dictionary documentation in [`data/README.md`](data/README.md), and reproducible feature/split generation.
- **Data Analytics & ML (DA):** Deep-dive cohort/segment EDA, statistical significance testing (Mann-Whitney U with Rank-Biserial effect size, Chi-square with Cramér's V), imbalance handling (SMOTE & class weighting), hyperparameter tuning, and deterministic seed-locked verification (`tests/test_reproducibility.py`).

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["data/raw/<br/>Yelp JSONs<br/>(business + checkin)"] --> B["notebooks/01_data_pipeline/<br/>Chunked Ingestion, Merge & Cleaning"]
    B --> C["data/processed/<br/>dataset_preprocessed.csv<br/>(61,907 x 13)"]
    C --> D["notebooks/02_eda_and_statistics/<br/>EDA & Non-Parametric Tests"]
    C --> E["data/processed/splits/<br/>Scaled Train / SMOTE / Test<br/>(49,525 / 68,648 / 12,382)"]
    E --> F["notebooks/03_modeling/<br/>6-Model Benchmark<br/>(Raw vs. Class-Weight / SMOTE)"]
    F --> G["tests/test_reproducibility.py<br/>Seed=42 Determinism Check"]
```

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── data/
│   ├── README.md                                  # Data layers, split summary & 13-column schema
│   ├── raw/                                       # Raw Yelp JSON files (gitignored)
│   ├── interim/                                   # Intermediate merged dataset (gitignored)
│   └── processed/
│       ├── dataset_preprocessed.csv               # Cleaned analytical table (61,907 rows x 13 cols)
│       └── splits/                                # Train/Test/SMOTE CSV splits (gitignored, regenerable)
├── notebooks/
│   ├── 01_data_pipeline/
│   │   ├── 01_ingest_and_merge_yelp.ipynb         # Chunked JSON ingestion & check-in aggregation
│   │   ├── 02_clean_and_preprocess.ipynb          # Missing value audit & feature cleaning
│   │   └── 03_feature_scaling_and_smote.ipynb     # Train/test split, scaling & SMOTE balancing
│   ├── 02_eda_and_statistics/
│   │   ├── 01_eda_overview.ipynb                  # Dataset profiling & target class balance
│   │   ├── 02_eda_deep_dive.ipynb                 # Operating span, price tier, city & category EDA
│   │   └── 03_statistical_tests.ipynb             # Mann-Whitney U, Rank-Biserial & Chi-square tests
│   └── 03_modeling/
│       ├── 01_logistic_regression.ipynb           # Interpretable baseline & feature coefficients
│       ├── 02_decision_tree.ipynb                 # Decision Tree (Raw & SMOTE)
│       ├── 03_random_forest.ipynb                 # Random Forest + RandomizedSearchCV tuning
│       ├── 04_xgboost.ipynb                       # XGBoost (Raw & SMOTE)
│       ├── 05_svm_baseline.ipynb                  # SVM baseline evaluation
│       ├── 06_svm_smote_tuning.ipynb              # SVM class-weight, SMOTE & hyperparameter tuning
│       └── 07_mlp_classifier.ipynb                # Multi-Layer Perceptron (Raw & SMOTE)
├── src/
│   └── __init__.py                                # Package placeholder for modularized ETL/ML code
├── tests/
│   └── test_reproducibility.py                    # Deterministic run-to-run verification (Seed=42)
└── models/                                        # Saved model artifacts (.pkl/.joblib, gitignored)
```

---

## Dataset Overview

- **Source:** [Yelp Open Dataset on Kaggle](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset) (`business.json` merged with `checkin.json` via `business_id`).
- **Analytical Table:** [`data/processed/dataset_preprocessed.csv`](data/processed/dataset_preprocessed.csv) containing **61,907** F&B establishments and **13** columns (`0` exact duplicates; `8,435` missing `PriceRange` records or `13.63%` audited during preprocessing).
- **Target Variable (`Event`):** `1` = Closed (`30.7%`), `0` = Active (`69.3%`).
- **Modeling Feature Set:** **30** engineered features split into **49,525** training rows (`34,324` open / `15,201` closed), **68,648** SMOTE-balanced training rows (`34,324` / `34,324`), and **12,382** holdout test rows (`8,581` open / `3,801` closed).
- Full schema and layer documentation are available in [`data/README.md`](data/README.md).

---

## Key Analytical Insights

1. **Observed Operating Span (`Duration_Day`) is the strongest separator:**
   - Mann-Whitney U test yields `U = 619,154,385.0` (`p < 1e-300`) with a **large** Rank-Biserial effect size (`r = 0.519`).
   - Active establishments show a median operating span of **2,834 days** (mean `2,595.49`), compared to **1,131 days** (mean `1,371.87`) for closed ones.
2. **Customer Engagement Signals (`Total_Checkins` & `review_count`):**
   - Active establishments record higher cumulative check-ins (median **52** vs. **36**; Mann-Whitney `U = 461,096,018.5`, `p = 8.75e-150`, Rank-Biserial `r = 0.131`) and review counts (median **34** vs. **23**).
3. **Price Tier Disparities (`PriceRange`):**
   - Observed closure rates across tiers `1` to `4` are **28.35%**, **31.79%**, **40.98%**, and **36.33%**, respectively.
4. **Category & Geographic Spread:**
   - Among the top 15 categories, `American (New)` records a **39.88%** closure rate versus **14.73%** for `Fast Food`.
   - Across the 15 largest cities in the sample, closure rates span **10.48 percentage points**, ranging from **27.13%** in Edmonton to **37.60%** in Saint Louis.

---

## Model Benchmark (Shared 12,382-Record Test Set)

Target: `Event = 1` (Closed, `30.70%` positive rate on the test split).

| Model | Sampling / Weighting | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Raw | **0.8046** | 0.7233 | 0.5888 | 0.6492 | **0.8643** |
| **XGBoost** | SMOTE | 0.7869 | 0.6421 | 0.6909 | **0.6656** | 0.8594 |
| **Random Forest (Tuned)** | Raw | 0.7987 | **0.7301** | 0.5459 | 0.6247 | 0.8570 |
| **Random Forest** | Class-Weight Balanced | 0.7818 | 0.6358 | 0.6767 | 0.6556 | 0.8491 |
| **Random Forest (Tuned)** | SMOTE | 0.7787 | 0.6311 | 0.6719 | 0.6509 | 0.8471 |
| **MLP Classifier** | Raw | 0.7962 | 0.6976 | 0.5930 | 0.6411 | 0.8538 |
| **MLP Classifier** | SMOTE | 0.7644 | 0.5911 | 0.7545 | 0.6629 | 0.8515 |
| **SVM (Baseline)** | Raw | 0.7882 | 0.7242 | 0.5009 | 0.5922 | 0.8331 |
| **SVM** | Class-Weight Balanced | 0.7441 | 0.5590 | **0.7882** | 0.6541 | 0.8453 |
| **SVM (Tuned)** | SMOTE | 0.7495 | 0.5674 | 0.7740 | 0.6548 | 0.8437 |
| **Logistic Regression** | SMOTE | 0.7158 | 0.5268 | 0.7290 | 0.6116 | 0.7905 |
| **Decision Tree** | Raw | 0.6413 | 0.4329 | 0.5428 | 0.4816 | 0.6602 |
| **Decision Tree** | SMOTE | 0.6056 | 0.4128 | 0.6743 | 0.5121 | 0.6575 |

**Model Selection Takeaways:**
- **Best Ranking & Overall Accuracy:** **XGBoost (Raw)** leads with **ROC-AUC = 0.8643** and **Accuracy = 0.8046**.
- **Best Precision-Recall Balance:** **XGBoost (SMOTE)** achieves the highest **F1-Score = 0.6656** (lifting closed-business recall from `0.5888` to `0.6909`).
- **Maximum Closure Detection:** **SVM (Class-Weight Balanced)** delivers the highest **Recall = 0.7882**, suitable when missed closure risks are costlier than false alarms.
- **Reproducibility Verified:** Independent Random Forest + SMOTE runs (`SEED = 42`) achieved **100.00%** prediction agreement with a max predicted-probability difference of **2.78e-17**.

---

## Quickstart & Reproducibility

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Reproducibility Verification
Execute the deterministic check against [`data/processed/splits/`](data/processed/splits) (requires generated CSV splits in `data/processed/splits/`):
```bash
python tests/test_reproducibility.py
```

### 3. Notebook Execution Order
1. **Data Pipeline** ([`notebooks/01_data_pipeline/`](notebooks/01_data_pipeline)): Run `01` → `02` → `03` (`01` reads raw Yelp JSONs from `data/raw/`; `03` regenerates scaled and SMOTE splits from `data/processed/dataset_preprocessed.csv`).
2. **EDA & Statistical Testing** ([`notebooks/02_eda_and_statistics/`](notebooks/02_eda_and_statistics)): Run `01` → `02` → `03`.
3. **Modeling** ([`notebooks/03_modeling/`](notebooks/03_modeling)): Run `01` through `07`.

> **Note on Notebook File Paths:** The notebooks were authored to read CSVs from the working directory (e.g., `dataset_preprocessed.csv`, `X_train_scaled.csv`). When executing them locally, either adjust the CSV paths to point to `data/processed/` and `data/processed/splits/`, or run from the corresponding data directory.

---

## Planned Enhancements (Roadmap)

- Refactor notebook ingestion, cleaning, and training steps into reusable CLI modules under [`src/`](src).
- Persist intermediate and analytical tables in Parquet / DuckDB for faster local analytical queries.
- Add dbt SQL mart models (by city, price segment, and cohort year) and threshold-tuning / SHAP explainability scripts.

---

## Data Attribution

Raw data sourced from the [Yelp Open Dataset (Kaggle)](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset), used under the Yelp Dataset License for academic and personal portfolio research.
