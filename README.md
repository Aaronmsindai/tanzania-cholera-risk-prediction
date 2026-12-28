# Tanzania Cholera Risk Prediction (Dar es Salaam)

Machine learning early-warning prototype for cholera test positivity risk in Dar es Salaam, Tanzania, using the **CholeraClima-TZ** dataset.

> **Status:** Research prototype. Not a clinical diagnostic tool.

## Live Demo
🔗 **[Open the Streamlit App](https://tanzania-cholera-risk-prediction-mwfzwappbdklmzulfprj5af.streamlit.app)**

## Problem
Cholera remains a recurrent public health threat in Tanzania, driven by seasonal rainfall, contaminated water sources, and crowded urban settlements.

## Dataset
CholeraClima-TZ (Zenodo, Leo, Judith, Sept 2026): 2,951 records, 32 columns, 0 missing values. Target: `result` (2,744 negative / 207 positive → ~7.0% positive).

## Approach
- Normalized categorical casing (`Yes`/`YES`/`yes`, `No`/`NO`/`no`).
- Dropped post-diagnosis leakage (`Outcome`).
- Collapsed rare districts (<20 records; `UBUNGO` had 4 rows) into `OTHER`.
- Engineered `is_well` from `Watersource`.
- Compared Logistic Regression, Random Forest, XGBoost.
- Tuned threshold on validation split and used SHAP for interpretability.

## Results
| Model | F1 (positive) | PR-AUC |
|---|---|---|
| Logistic Regression | 0.238 | 0.271 |
| Random Forest | 0.352 | 0.288 |
| XGBoost (default 0.5) | 0.368 | 0.308 |

XGBoost with tuned threshold (0.702): **F1 = 0.415**, **PR-AUC = 0.444**.

Without `Day`: F1 @0.5 = **0.444**, PR-AUC = 0.372 (deployed model).

## District Risk (no-Day model, test set)
| District | n | Actual rate | Mean pred prob |
|---|---|---|---|
| TEMEKE | 24 | 50.0% | 57.2% |
| ILALA | 42 | 11.9% | 42.8% |
| KIGAMBONI | 8 | 0.0% | 17.5% |
| KINONDONI | 516 | 4.5% | 14.8% |

## Visualizations
![SHAP Summary](models/shap_summary.png)
![District Risk](models/district_risk_bar.png)

## Run Locally
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

## Limitations
- Dar es Salaam only.
- Small positive class (207 cases).
- `Day` likely proxies reporting timing.
- Not validated prospectively; not a clinical diagnostic tool.
