import os
import math
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cholera Risk Early Warning (Tanzania)", layout="wide")

st.title("Cholera Risk Prediction — Dar es Salaam")
st.markdown("Enter patient and environmental conditions to estimate cholera test positivity risk.")

# Robust base directory resolution
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "xgb_cholera_no_day_pipeline.joblib")
model = joblib.load(MODEL_PATH)

# Exact feature order from training (includes engineered is_well)
FEATURES = [
    "Age", "District", "Sex", "Occupation", "Month",
    "Diarrhea", "Vomiting", "Severedehydration",
    "Watersource", "is_well", "Rainfall", "Temp_max", "Temp_min",
    "Temp_mean", "Temp_range", "Humidity",
    "Wind_Dir", "x_wind", "y_wind", "Wind_Spd",
    "Year", "Cleanwater", "Wastewater"
]

st.sidebar.header("Input Patient & Environment")

with st.sidebar:
    district = st.selectbox("District", ["KINONDONI", "ILALA", "TEMEKE", "KIGAMBONI"])
    age = st.number_input("Age", min_value=0, max_value=100, value=28)
    sex = st.selectbox("Sex", ["F", "M"])
    occupation = st.selectbox(
        "Occupation",
        ["jobless", "student/dependent", "business", "farmer", "technician", "entrepreneur", "other"]
    )
    month = st.selectbox("Month", ["Jan", "Feb", "Mar", "Apr", "May", "Aug", "Sep", "Oct", "Nov", "Dec"])
    diarrhea = st.selectbox("Diarrhea", ["yes", "no"])
    vomiting = st.selectbox("Vomiting", ["yes", "no"])
    dehydration = st.selectbox("Severe dehydration", ["yes", "no"])
    watersource = st.selectbox("Water source", ["WELL", "DAWASCO", "NIL"])

    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=100.0, value=2.0, step=0.5)
    temp_max = st.number_input("Temp max (°C)", min_value=15.0, max_value=45.0, value=31.0)
    temp_min = st.number_input("Temp min (°C)", min_value=10.0, max_value=35.0, value=22.0)
    temp_mean = (temp_max + temp_min) / 2
    temp_range = temp_max - temp_min
    humidity = st.number_input("Humidity (%)", min_value=30.0, max_value=100.0, value=79.0)
    wind_dir = st.number_input("Wind direction (deg)", min_value=0, max_value=360, value=170)
    wind_spd = st.number_input("Wind speed (m/s)", min_value=0.0, max_value=30.0, value=5.0)
    year = st.number_input("Year", min_value=2010, max_value=2030, value=2025)
    cleanwater = st.selectbox("Cleanwater code", [1, 2])
    wastewater = st.selectbox("Wastewater code", [1, 2])

# Wind trig features
x_wind = math.cos(math.radians(wind_dir))
y_wind = math.sin(math.radians(wind_dir))

# Engineered feature matching training
is_well = int(watersource.strip().lower() == "well")

input_dict = {
    "Age": float(age),
    "District": district,
    "Sex": sex,
    "Occupation": occupation,
    "Month": month,
    "Diarrhea": diarrhea,
    "Vomiting": vomiting,
    "Severedehydration": dehydration,
    "Watersource": watersource,
    "is_well": is_well,
    "Rainfall": float(rainfall),
    "Temp_max": float(temp_max),
    "Temp_min": float(temp_min),
    "Temp_mean": float(temp_mean),
    "Temp_range": float(temp_range),
    "Humidity": float(humidity),
    "Wind_Dir": float(wind_dir),
    "x_wind": x_wind,
    "y_wind": y_wind,
    "Wind_Spd": float(wind_spd),
    "Year": int(year),
    "Cleanwater": int(cleanwater),
    "Wastewater": int(wastewater),
}

input_df = pd.DataFrame([input_dict])[FEATURES]

# Normalize strings to lowercase to match training preprocessing
for col in ["Diarrhea", "Vomiting", "Severedehydration", "Sex", "Watersource"]:
    input_df[col] = input_df[col].str.strip().str.lower()

# Prediction
prob = float(model.predict_proba(input_df)[0, 1])
risk_level = "HIGH" if prob >= 0.5 else ("MODERATE" if prob >= 0.25 else "LOW")
color = "red" if risk_level == "HIGH" else ("orange" if risk_level == "MODERATE" else "green")

st.subheader("Prediction")
st.markdown(
    f"### Cholera test positivity probability: <span style='color:{color}'>{prob:.1%}</span>",
    unsafe_allow_html=True
)
st.markdown(
    f"**Risk level:** <span style='color:{color}'>{risk_level}</span>",
    unsafe_allow_html=True
)

st.info(
    "This model is a research prototype trained on Dar es Salaam cholera surveillance data "
    "(CholeraClima-TZ). It is not a clinical diagnostic tool."
)

# Optional: District risk snapshot
dist_csv = os.path.join(MODELS_DIR, "district_risk_table.csv")
dist_png = os.path.join(MODELS_DIR, "district_risk_bar.png")

if os.path.exists(dist_csv):
    st.subheader("District Risk Snapshot")
    dist_df = pd.read_csv(dist_csv)
    st.dataframe(dist_df)

if os.path.exists(dist_png):
    st.image(dist_png, caption="District-level cholera risk (test set)")