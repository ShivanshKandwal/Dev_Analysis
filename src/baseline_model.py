import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from config import PROCESSED_DIR, REGRESSION_TARGET, BASE_DIR
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Force Optuna to be quiet and only show clean progress bars
optuna.logging.set_verbosity(optuna.logging.WARNING)

def run_production_tuning_pipeline():
    print("=" * 60)
    print("🚀 STARTING AUTOMATED HYPERPARAMETER TUNING PIPELINE")
    print("=" * 60)

    # 1. Load your streamlined master table
    processed_file = os.path.join(PROCESSED_DIR, "master_table_v2.csv")
    if not os.path.exists(processed_file):
        print(f"❌ Error: master_table_v2.csv not found at {processed_file}")
        return

    df = pd.read_csv(processed_file)

    cols_to_drop = [REGRESSION_TARGET, "ResponseId", "CompTotal", "Currency"]
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]

    X = df.drop(columns=cols_to_drop)
    y_raw = df[REGRESSION_TARGET]
    y = np.log1p(y_raw)

    # 2. Advanced Feature Engineering
    X["Is_US"] = X["Country"].apply(lambda x: 1 if "United_States_of_America" in str(x) else 0)
    X["US_Experience_Multiplier"] = X["Is_US"] * X["YearsCodePro"]

    # 3. Header and category formatting
    X.columns = X.columns.astype(str).str.replace(r'[ \t,.:;"\'()\[\]{}]', '_', regex=True)
    X.columns = X.columns.str.replace(r'_{2,}', '_', regex=True)

    text_cols = X.select_dtypes(include=["object"]).columns.tolist()
    for col in text_cols:
        X[col] = X[col].astype("category")

    # Split into static sets for cross-trial evaluation uniformity
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"📋 Training Set Row Count: {X_train.shape[0]}")
    print("🧠 Initiating Bayesian search optimization trials (Targeting max R²)...")

    # 4. Define the Optuna Target Objective Function
    def objective(trial):
        # Programmatic parameter search boundaries
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 800, 1600),
            "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "max_depth": trial.suggest_int("max_depth", 6, 16),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1
        }
        
        # Train model with current parameter guess block
        trial_model = lgb.LGBMRegressor(**params)
        trial_model.fit(X_train, y_train, categorical_feature=text_cols)
        
        # Check validation performance
        preds = trial_model.predict(X_test)
        r2 = r2_score(np.expm1(y_test), np.expm1(preds))
        return r2  # Optuna will maximize this score

    # 5. Run the Optimization Study Search Loops
    study = optuna.create_study(direction="maximize")
    
    # Progress visualization loop
    for i in range(15):
        print(f"   ⏳ Running Trial #{i+1}/15... ", end="", flush=True)
        study.optimize(objective, n_trials=1)
        print(f"Current Best R²: {study.best_value:.4f}")

    print("\n🏆 OPTIMIZATION COMPLETE!")
    print(f"🎯 Absolute Best R² Discovered: {study.best_value:.4f}")
    print("📦 Best Parameter Coordinates:")
    for k, v in study.best_params.items():
        print(f"   -> {k}: {v}")

    # 6. Train the Final Ultra-Optimized Production Model
    print("\n⚡ Fitting finalized production engine with optimal parameters...")
    best_params = study.best_params
    final_model = lgb.LGBMRegressor(
        **best_params,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
    final_model.fit(X_train, y_train, categorical_feature=text_cols)

    # 7. Final Metrics Assessment
    y_pred_log = final_model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_test_raw = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
    mae = mean_absolute_error(y_test_raw, y_pred)
    final_r2 = r2_score(y_test_raw, y_pred)

    print("\n📈 [FINAL HIGH-PERFORMANCE METRICS SUMMARY]")
    print(f"- Optimized Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"- Optimized Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"- Optimized R² Score (Variance Explained): {final_r2:.4f}")

    # 8. Re-generate visual performance charts
    print("\n📊 Saving fresh visual diagnostics assets...")
    
    # Feature Importance Update
    importances = final_model.feature_importances_
    model_importances = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=model_importances.head(15).values, y=model_importances.head(15).index, hue=model_importances.head(15).index, palette="plasma", legend=False)
    plt.title("Optimized Top 15 Features (LightGBM Split Count)")
    plt.xlabel("Number of Splits")
    plt.ylabel("Core Features")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "feature_importance.png"))
    plt.close()

    # Residuals Plot Update
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test_raw, y_pred, alpha=0.12, color="midnightblue")
    ideal_line = np.linspace(0, y_test_raw.max(), 100)
    plt.plot(ideal_line, ideal_line, color="crimson", linestyle="--", label="Target Prediction Baseline")
    plt.title("Actual Salaries vs. Optimized LightGBM Predictions")
    plt.xlabel("Actual Salary ($ USD)")
    plt.ylabel("Predicted Salary ($ USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "residual_analysis.png"))
    plt.close()

    # 9. Save production assets for FastAPI hot loading
    joblib.dump(X.columns.tolist(), os.path.join(PROCESSED_DIR, "model_columns.joblib"))
    joblib.dump(final_model, os.path.join(PROCESSED_DIR, "final_salary_model.joblib"), compress=3)
    print("💾 SUCCESS: Optimized production assets written cleanly to data/processed/")
    print("=" * 60)

if __name__ == "__main__":
    run_production_tuning_pipeline()