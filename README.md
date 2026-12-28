# Tanzania Cholera Risk Prediction (Dar es Salaam)

Machine learning early-warning prototype for cholera test positivity risk in Dar es Salaam, Tanzania, using the **CholeraClima-TZ** dataset.

> **Status:** Research prototype. Not a clinical diagnostic tool.

## Problem

Cholera remains a recurrent public health threat in Tanzania, driven by seasonal rainfall, contaminated water sources, and crowded urban settlements. Dar es Salaam accounts for a large share of reported cases.

## Dataset

**CholeraClima-TZ** (Zenodo, Leo, Judith, Sept 2026): 2,951 records, 32 columns, 0 missing values. Target: `result` (2,744 negative / 207 positive, ~7.0% positive). Features include demographics, geography, symptoms, water/sanitation, climate, and time.

## Approach

- Cleaned inconsistent categorical casing (`Yes`/`YES`/`yes`, `No`/`NO`/`no`).
- Dropped post-diagnosis leakage (`Outcome`).
- Collapsed rare districts (<20 records; `UBUNGO` had 4 rows) into `OTHER`.
- Engineered `is_well` from `Watersource`.
- Compared Logistic Regression, Random Forest, XGBoost with class imbalance handling.
- Tuned threshold on validation split and used SHAP for interpretability.

## Results

| Model | F1 (positive class) | PR-AUC |
|---|---|---|
| Logistic Regression | 0.238 | 0.271 |
| Random Forest | 0.352 | 0.288 |
| XGBoost (default 0.5) | 0.368 | 0.308 |

XGBoost with tuned threshold (0.702): **F1 = 0.415**, **PR-AUC = 0.444**.

Without `Day`: F1 @ 0.5 = **0.444**, PR-AUC = 0.372 (deployed model).

## District-level risk (no-Day model, test set)

| District | n | Actual positive rate | Mean predicted probability |
|---|---|---|---|
| TEMEKE | 24 | 50.0% | 57.2% |
| ILALA | 42 | 11.9% | 42.8% |
| KIGAMBONI | 8 | 0.0% | 17.5% |
| KINONDONI | 516 | 4.5% | 14.8% |

## Repository Structure

- `app/streamlit_app.py` — Streamlit early-warning app
- `data/raw/CholeraClima-TZ.csv` — dataset
- `models/` — trained pipelines, district risk table and plots
- `notebooks/01_data_inspection_and_eda.ipynb` — EDA and modeling

## Run Locally

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

## Limitations

- Dar es Salaam only.
- Small positive class (207 cases).
- `Day` likely proxies reporting timing.
- Not validated prospectively; not a clinical diagnostic tool.

## Data Source

CholeraClima-TZ: Integrated Cholera Cases, Geospatial and Meteorological Data for Epidemiological Analysis (Zenodo, Leo, Judith, 2026).
