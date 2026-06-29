import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="DevIntel Salary Prediction API v2",
    description="High-performance native LightGBM inference pipeline.",
    version="2.0"
)

# Centralized path routing
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "data", "processed", "final_salary_model.joblib")
COLUMNS_PATH = os.path.join(BASE_DIR, "data", "processed", "model_columns.joblib")

# Warm up production assets in memory
if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
    model = joblib.load(MODEL_PATH)
    expected_columns = joblib.load(COLUMNS_PATH)
else:
    raise FileNotFoundError("❌ Critical production artifacts missing! Run baseline_model.py first.")

# Strict structural validation schema matching your 174-column hybrid matrix
class DeveloperInferenceProfile(BaseModel):
    SurveyYear: int
    YearsCode: float
    YearsCodePro: float
    WorkExp: float
    Age: str
    Country: str
    DevType: str
    EdLevel: str
    Employment: str
    OrgSize: str
    RemoteWork: str
    MainBranch: str
    TechStack: list[str]  # Array containing selected tools (e.g., ["Python", "PostgreSQL", "AWS"])

@app.get("/")
def health_check():
    return {"status": "operational", "engine": "LightGBM Native CatV2"}

@app.post("/predict")
def predict_compensation(profile: DeveloperInferenceProfile):
    try:
        # 1. Initialize a single-row DataFrame matching the exact expected column names
        input_df = pd.DataFrame(0, index=[0], columns=expected_columns)
        
        # 2. Fill baseline continuous features
        input_df["SurveyYear"] = profile.SurveyYear
        input_df["YearsCode"] = profile.YearsCode
        input_df["YearsCodePro"] = profile.YearsCodePro
        input_df["WorkExp"] = profile.WorkExp
        
        # 3. Handle Standard Categorical features as raw text strings (matching training sanitization)
        core_categorical_inputs = {
            "Age": profile.Age,
            "Country": profile.Country,
            "DevType": profile.DevType,
            "EdLevel": profile.EdLevel,
            "Employment": profile.Employment,
            "OrgSize": profile.OrgSize,
            "RemoteWork": profile.RemoteWork,
            "MainBranch": profile.MainBranch
        }
        
        for col, value in core_categorical_inputs.items():
            if col in input_df.columns:
                # Sanitize spaces and brackets exactly like training phase
                clean_value = str(value).replace(" ", "_").replace(",", "_").replace(".", "_")
                input_df[col] = clean_value
                
        # 4. Inject Engineered High-Value Interaction Terms on the fly
        is_us = 1 if "United_States_of_America" in str(input_df["Country"].iloc[0]) else 0
        input_df["Is_US"] = is_us
        input_df["US_Experience_Multiplier"] = is_us * profile.YearsCodePro

        # 5. Map Multi-Select Tech Stack binary items
        for tech in profile.TechStack:
            # Reconstruct prefixes to search for matching columns
            clean_tech_name = str(tech).replace(" ", "_").replace(",", "_").replace(".", "_")
            for prefix in ["Lang_", "DB_", "Cloud_", "Tool_", "Collab_"]:
                target_column = f"{prefix}{clean_tech_name}"
                if target_column in input_df.columns:
                    input_df[target_column] = 1

        # 6. Sanitize final structural feature headers for LightGBM's C++ layout
        input_df.columns = input_df.columns.astype(str).str.replace(r'[ \t,.:;"\'()\[\]{}]', '_', regex=True)
        input_df.columns = input_df.columns.str.replace(r'_{2,}', '_', regex=True)

        # 7. Force standard text columns to explicit 'category' type for the booster engine
        text_cols = ["Age", "Country", "DevType", "EdLevel", "Employment", "OrgSize", "RemoteWork", "MainBranch"]
        for col in text_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype("category")

        # 8. Inference execution & inversion of log target transformation
        predicted_log_salary = model.predict(input_df)[0]
        final_salary_usd = np.expm1(predicted_log_salary)

        return {
            "predicted_yearly_salary_usd": round(float(final_salary_usd), 2),
            "status": "success",
            "metrics_context": "Global Optimization Baseline"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference pipeline failure: {str(e)}")