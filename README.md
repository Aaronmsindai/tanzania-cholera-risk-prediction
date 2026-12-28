cd /Users/aaron/cholera-early-warning-tz

cat << 'EOF' > README.md
# Tanzania Cholera Risk Prediction (Dar es Salaam)

Machine learning early-warning prototype for cholera test positivity risk in Dar es Salaam, Tanzania, using the **CholeraClima-TZ** dataset (clinical, demographic, water/sanitation, meteorological, and geospatial variables).

> **Status:** Research prototype. Not a clinical diagnostic tool.

## Live Demo

🔗 **[Open the Streamlit App](https://tanzania-cholera-risk-prediction-mwfzwappbdklmzulfprj5af.streamlit.app)**

## Problem

Cholera remains a recurrent public health threat in Tanzania, driven by seasonal rainfall, contaminated water sources, and crowded urban settlements. Dar es Salaam accounts for a large share of reported cases. This project asks:

**Can routinely collected clinical, water-source, and meteorological data predict cholera test positivity at the patient level, and which districts should be prioritized for early warning?**

## Dataset

**CholeraClima-TZ** (Zenodo, Leo, Judith, Sept 2026) — cleaned and curated cholera dataset from Dar es Salaam with:
- **2,951 records**
- **32 columns**
- **0 missing values**
- Target: `result` (0 = negative: 2,744; 1 = positive: 207 → ~7.0% positive)
- Features: demographics (`Age`, `Sex`, `Occupation`), geography (`District`, `Ward`), symptoms (`Diarrhea`, `Vomiting`, `Severedehydration`), water/sanitation (`Watersource`, `Cleanwater`, `Wastewater`), climate (`Rainfall`, `Temp_*`, `Humidity`, wind), and time (`Year`, `Month`, `Day`).

## Approach

1. **Cleaning**
   - Normalized inconsistent categorical casing (`Yes`/`YES`/`yes`, `No`/`NO`/`no`).
   - Dropped post-diagnosis leakage (`Outcome`: Alive/Died).
   - Dropped IDs/text fields (`Date`, `Ward`, `Region`, `Concatenated_*`, etc.).
   - Collapsed rare districts (<20 records; `UBUNGO` had only 4 rows) into `OTHER`.
   - Engineered `is_well` from `Watersource` (well water showed 37.1% positivity vs 5.2–14% for other sources).

2. **Models compared** (stratified 80/20 split; class imbalance handled via `class_weight="balanced"` and `scale_pos_weight`)
   - Logistic Regression
   - Random Forest
   - XGBoost

3. **Threshold tuning & interpretability**
   - Tuned decision threshold on a validation split to optimize F1 for the rare positive class.
   - Used SHAP to identify key predictors.

4. **Sensitivity check**
   - Retrained without `Day` (top SHAP feature) to test whether it was a reporting-batch artifact.

## Results

### Baseline comparison (test set, 591 records)

| Model | F1 (positive class) | PR-AUC |
|---|---|---|
| Logistic Regression | 0.238 | 0.271 |
| Random Forest | 0.352 | 0.288 |
| XGBoost (default 0.5) | 0.368 | 0.308 |

### XGBoost with tuned threshold (0.702)

| Metric | Value |
|---|---|
| F1 (positive class) | **0.415** |
| PR-AUC | **0.444** |
| Precision (positive) | 0.41 |
| Recall (positive) | 0.41 |
| Accuracy | 0.92 |

### Sensitivity check: without `Day`

| Model | F1 @0.5 | PR-AUC |
|---|---|---|
| With `Day` (threshold 0.702) | 0.415 | 0.444 |
| Without `Day` | **0.444** | 0.372 |

`Day` improves ranking (PR-AUC) but likely reflects outbreak/reporting timing rather than a causal driver. The deployed Streamlit app uses the **no-Day** model so inputs are interpretable for prospective use.

### Top SHAP features (with-Day model)

1. `Day` — temporal/reporting structure
2. `District_KINONDONI` — geographic signal
3. `Temp_range`
4. `Age`
5. `Wind_Spd`
6. `y_wind`
7. `Humidity`
8. `Sex_f`
9. `Wind_Dir`
10. `Month_Oct`

### District-level risk (no-Day model, test set)

| District | n | Actual positive rate | Mean predicted probability |
|---|---|---|---|
| TEMEKE | 24 | 50.0% | 57.2% |
| ILALA | 42 | 11.9% | 42.8% |
| KIGAMBONI | 8 | 0.0% | 17.5% |
| KINONDONI | 516 | 4.5% | 14.8% |

## Visualizations

### SHAP Summary
![SHAP Summary](models/shap_summary.png)

### District Risk Bar Plot
![District Risk](models/district_risk_bar.png)

## Repository Structure

```text
tanzania-cholera-risk-prediction/
├── app/
│   └── streamlit_app.py
├── data/
│   └── raw/
│       └── CholeraClima-TZ.csv
├── models/
│   ├── xgb_cholera_no_day_pipeline.joblib
│   ├── xgb_cholera_pipeline.joblib
│   ├── district_risk_bar.png
│   ├── district_risk_table.csv
│   └── shap_summary.png
├── notebooks/
│   └── 01_data_inspection_and_eda.ipynb
├── requirements.txt
└── README.md
Run Locally
pip install -r requirements.txt
streamlit run app/streamlit_app.py
 
The Streamlit app lets a user choose district, demographics, symptoms, water source, and meteorological conditions, and outputs a cholera test positivity probability plus a district risk snapshot.
 
Limitations
• Data covers Dar es Salaam only; generalizing to other regions requires new data.
• Small positive class (207 cases) → wide uncertainty; metrics are modest but 4–6× better than random (PR-AUC baseline ≈ 0.07).
• Day likely proxies reporting/outbreak timing rather than a causal mechanism.
• District UBUNGO had only 4 records and was collapsed.
• Not validated prospectively; not a clinical diagnostic tool. 
Data Source
 
CholeraClima-TZ: Integrated Cholera Cases, Geospatial and Meteorological Data for Epidemiological Analysis (Zenodo, Leo, Judith, 2026).
EOF

Then commit and push to GitHub:

```bash
git add README.md
git commit -m "Update README with live demo link and visualizations"
git push origin main
