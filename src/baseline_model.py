import os
import numpy as np
import pandas as pd
import joblib
import re
from config import PROCESSED_DIR, REGRESSION_TARGET
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

def run_high_accuracy_pipeline():
    print("=" * 60)
    print("🚀 RUNNING ADVANCED LIGHTGBM PRODUCTION PIPELINE")
    print("=" * 60)

    # 1. Load data
    processed_file = os.path.join(PROCESSED_DIR, "master_cleaned_dataset.csv")
    if not os.path.exists(processed_file):
        print(f"❌ Error: Cleaned data not found at {processed_file}")
        return

    df = pd.read_csv(processed_file)

    # Drop administrative keys
    cols_to_drop = [REGRESSION_TARGET, "ResponseId", "CompTotal", "Currency"]
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]

    X = df.drop(columns=cols_to_drop)
    y_raw = df[REGRESSION_TARGET]

    # 2. FEATURE ENGINEERING & CATEGORICAL PREP
    print("🛠️ Engineering interaction terms & optimizing features...")
    
    # Map Age string brackets to clean sequential integers (Ordinal)
    age_map = {
        "Under 18 years old": 1, "18-24 years old": 2, "25-34 years old": 3,
        "35-44 years old": 4, "45-54 years old": 5, "55-64 years old": 6,
        "65 years or older": 7, "Prefer not to say": 0
    }
    X["Age"] = X["Age"].map(age_map).fillna(3).astype(int)

    # Clean text columns before passing them to LightGBM's native categorical engine
    text_cols = X.select_dtypes(include=["object"]).columns.tolist()
    for col in text_cols:
        X[col] = X[col].astype(str).str.replace(r'[ \t,.:;"\'()\[\]{}]', '_', regex=True)
        # Convert to pandas 'category' type so LightGBM processes it natively without one-hot encoding explosion
        X[col] = X[col].astype("category")

    # --- ADVANCED STEP: Add a high-value US Salary Interaction Term ---
    # Add the high-value US Salary Interaction Term
    X["Is_US"] = X["Country"].apply(lambda x: 1 if "United_States_of_America" in str(x) else 0)
    X["US_Experience_Multiplier"] = X["Is_US"] * X["YearsCodePro"]
    
    y = np.log1p(y_raw)

    # 1. FIRST: Clean the column headers completely
    print("🧹 Stripping illegal JSON characters from column headers...")
    X.columns = X.columns.astype(str).str.replace(r'[ \t,.:;"\'()\[\]{}]', '_', regex=True)
    X.columns = X.columns.str.replace(r'_{2,}', '_', regex=True)

    # 2. SECOND: Clean text values and grab the updated category list
    text_cols = X.select_dtypes(include=["object"]).columns.tolist()
    for col in text_cols:
        X[col] = X[col].astype(str).str.replace(r'[ \t,.:;"\'()\[\]{}]', '_', regex=True)
        X[col] = X[col].astype("category")

    print(f"📦 Safely identified native categorical features: {text_cols}")

    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"📋 Training Matrix Shape: {X_train.shape} (No column explosion!)")

    # 4. Fit Deeper, Optimized LightGBM Regressor (Addressing Point 5)
    print("\n⚡ Training deep sequential LightGBM Regressor...")
    model = lgb.LGBMRegressor(
        n_estimators=1000,        # Increased from 300 to prevent underfitting
        learning_rate=0.015,       # Slower learning rate for finer, high-accuracy adjustments
        num_leaves=63,             # Doubled leaf capacity to capture multi-select tool interactions
        max_depth=12,              # Deepened trees to catch intersection logic
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
    
    # Tell LightGBM explicitly which columns are native categoricals
    model.fit(X_train, y_train, categorical_feature=text_cols)

    # 5. Evaluate Performance
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_test_raw = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
    mae = mean_absolute_error(y_test_raw, y_pred)
    r2 = r2_score(y_test_raw, y_pred)

    print("\n📈 [NEW ADVANCED PIPELINE METRICS]")
    print(f"- Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"- Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"- R² Score (Variance Explained): {r2:.4f}")

    # Feature Importance
    importances = model.feature_importances_
    model_importances = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    print("\n🎯 [TOP 10 STRUCTURAL PREDICTORS]")
    print(model_importances.head(10).to_string())

    # 6. Save Artifacts
    model_columns = X.columns.tolist()
    joblib.dump(model_columns, os.path.join(PROCESSED_DIR, "model_columns.joblib"))
    joblib.dump(model, os.path.join(PROCESSED_DIR, "final_salary_model.joblib"), compress=3)
    print("\n💾 SUCCESS: High-accuracy artifacts saved!")

if __name__ == "__main__":
    run_high_accuracy_pipeline()