import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="DevIntel Salary Prediction API",
    description="Production API calculating global developer compensation using Stack Overflow Survey data.",
    version="1.0"
)

# Define absolute paths to your processed model assets
BASE_DIR = r"C:\Software\Dev_Analysis"
MODEL_PATH = os.path.join(BASE_DIR, "data", "processed", "final_salary_model.joblib")
COLUMNS_PATH = os.path.join(BASE_DIR, "data", "processed", "model_columns.joblib")

# Load model assets globally so they stay warm in memory
if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
    model = joblib.load(MODEL_PATH)
    expected_columns = joblib.load(COLUMNS_PATH)
else:
    raise FileNotFoundError("❌ Production model artifacts missing! Run baseline_model.py first.")

# Define the expected JSON input structure from your frontend
class DeveloperProfile(BaseModel):
    Age: str                    # e.g., "25-34 years old"
    YearsCode: float            # e.g., 10.0
    YearsCodePro: float         # e.g., 5.0
    WorkExp: float              # e.g., 6.0
    SurveyYear: int             # e.g., 2026
    Country: str                # e.g., "United States of America"
    DevType: str                # e.g., "Data scientist or machine learning specialist"
    EdLevel: str                # e.g., "Master's degree"
    Employment: str             # e.g., "Employed, full-time"
    OrgSize: str                # e.g., "10,000 or more employees"
    RemoteWork: str             # e.g., "Remote"
    TechStack: list[str]        # e.g., ["Python", "Docker", "PostgreSQL"]

@app.get("/")
def home():
    return {"status": "online", "message": "Salary Prediction API is active and ready for inference."}

@app.post("/predict")
def predict_salary(profile: DeveloperProfile):
    try:
        # 1. Initialize a single-row dataframe filled entirely with zeros matching training columns
        input_data = pd.DataFrame(0, index=[0], columns=expected_columns)
        
        # 2. Map continuous/numeric parameters directly
        age_map = {
            "Under 18 years old": 1, "18-24 years old": 2, "25-34 years old": 3,
            "35-44 years old": 4, "45-54 years old": 5, "55-64 years old": 6,
            "65 years or older": 7, "Prefer not to say": 0
        }
        input_data["Age"] = age_map.get(profile.Age, 3) # default to 25-34 if missing
        input_data["YearsCode"] = profile.YearsCode
        input_data["YearsCodePro"] = profile.YearsCodePro
        input_data["WorkExp"] = profile.WorkExp
        input_data["SurveyYear"] = profile.SurveyYear

        # 3. Handle Standard Categoricals (One-Hot Columns)
        features_to_check = [
            f"Country_{profile.Country}",
            f"DevType_{profile.DevType}",
            f"EdLevel_{profile.EdLevel}",
            f"Employment_{profile.Employment}",
            f"OrgSize_{profile.OrgSize}",
            f"RemoteWork_{profile.RemoteWork}"
        ]
        
        for feat in features_to_check:
            clean_feat = feat.replace(" ", "_").replace(".", "_")
            if clean_feat in input_data.columns:
                input_data[clean_feat] = 1

        # 4. Handle Multi-Select Tech Stack Items
        for tech in profile.TechStack:
            for col in input_data.columns:
                if col.endswith(f"_{tech.replace(' ', '_').replace('.', '_')}"):
                    input_data[col] = 1

        # 5. Run Inference
        predicted_salary_log = model.predict(input_data)[0]
        
        # Convert log scale prediction back to standard dollar amount using exponential math
        predicted_salary = np.expm1(predicted_salary_log)
        
        return {
            "predicted_salary_usd": round(float(predicted_salary), 2),
            "currency": "USD",
            "interval": "Yearly"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error: {str(e)}")