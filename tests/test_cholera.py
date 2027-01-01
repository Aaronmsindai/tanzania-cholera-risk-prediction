import os
import pandas as pd
import joblib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")

def test_district_risk_table_exists():
    path = os.path.join(MODELS_DIR, "district_risk_table.csv")
    assert os.path.exists(path), "district_risk_table.csv missing"
    df = pd.read_csv(path)
    assert len(df) >= 3
    for col in ["District", "n", "actual_rate", "mean_pred_prob"]:
        assert col in df.columns

def test_model_files_exist_and_load():
    for fname in ["xgb_cholera_pipeline.joblib", "xgb_cholera_no_day_pipeline.joblib"]:
        path = os.path.join(MODELS_DIR, fname)
        assert os.path.exists(path), f"{fname} missing"
        model = joblib.load(path)
        assert hasattr(model, "predict_proba")

def test_visualizations_exist():
    for fname in ["shap_summary.png", "district_risk_bar.png"]:
        path = os.path.join(MODELS_DIR, fname)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0
