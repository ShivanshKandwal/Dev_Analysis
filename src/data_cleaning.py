import os
import numpy as np
import pandas as pd
from config import INTERSECTION_COLUMNS, PROCESSED_DIR, RAW_DATA_PATHS, REGRESSION_TARGET
from utils import SemicolonMultiLabelBinarizer


def pre_clean_year_dataset(year, path):
    print(f"🧹 Processing Year: {year}")
    if not os.path.exists(path):
        print(f"⚠️ Raw file for {year} missing. Skipping.")
        return None

    # Load file safely
# Updated clean code
    df = pd.read_csv(
        path, low_memory=False, encoding="utf-8", encoding_errors="replace"
    )
    # Keep only intersecting features across timelines
    available_cols = [col for col in INTERSECTION_COLUMNS if col in df.columns]
    df = df[available_cols].copy()

    # Append tracking metric to preserve historical identity during data merge
    df["SurveyYear"] = year

    # --- Target Scrubbing: ConvertedCompYearly ---
    if REGRESSION_TARGET in df.columns:
        # Drop rows where target variable is completely missing
        df = df.dropna(subset=[REGRESSION_TARGET])
        # Ensure salary is parsed as a continuous numeric value
        df[REGRESSION_TARGET] = pd.to_numeric(
            df[REGRESSION_TARGET], errors="coerce"
        )
        df = df.dropna(subset=[REGRESSION_TARGET])
        # Remove radical extreme wage skew outliers (e.g., $0 or billions) using standard bounds
        df = df[
            (df[REGRESSION_TARGET] >= 5000) & (df[REGRESSION_TARGET] <= 1000000)
        ]

    # --- Clean Standard Continuous/Numeric Columns ---
    numeric_cols = ["YearsCode", "YearsCodePro", "WorkExp"]
    for col in numeric_cols:
        if col in df.columns:
            # Handle categorical text options like 'Less than 1 year' or 'More than 50 years'
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("Less than 1 year", "0")
                .str.replace("More than 50 years", "50")
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # Impute missing values with column median to prevent data loss
            df[col] = df[col].fillna(df[col].median())

    return df


def execute_pipeline():
    cleaned_dfs = []

    for year, path in RAW_DATA_PATHS.items():
        processed_df = pre_clean_year_dataset(year, path)
        if processed_df is not None:
            cleaned_dfs.append(processed_df)

    if not cleaned_dfs:
        print("❌ Pipeline execution aborted: No datasets loaded.")
        return

    # Master Longitudinal Integration Merge Step
    print("\n🔗 Harmonizing and concatenating all data splits...")
    master_df = pd.concat(cleaned_dfs, axis=0, ignore_index=True)

    # --- Isolate Multi-Select Strings for Feature Binarization ---
    # Pick categorical columns known to contain delimited options
    multi_select_features = [
        col
        for col in master_df.columns
        if "HaveWorkedWith" in col or "WantToWorkWith" in col or "LearnCode" in col
    ]

    print(f"📦 Binarizing {len(multi_select_features)} multi-select features...")
    binarizer = SemicolonMultiLabelBinarizer(max_features=40)
    binarizer.fit(master_df[multi_select_features])
    encoded_features_df = binarizer.transform(master_df[multi_select_features])

    # Remove the unparsed original multi-select strings and combine with the flat binary columns
    master_df = master_df.drop(columns=multi_select_features)
    final_dataset = pd.concat([master_df, encoded_features_df], axis=1)

    # --- Fill remaining basic categoricals ---
    categorical_remainder = final_dataset.select_dtypes(
        include=["object"]
    ).columns
    final_dataset[categorical_remainder] = final_dataset[
        categorical_remainder
    ].fillna("Missing/Unspecified")

    # Save Output
    output_file_path = os.path.join(PROCESSED_DIR, "master_cleaned_dataset.csv")
    final_dataset.to_csv(output_file_path, index=False)
    print(f"\n🎉 SUCCESS! Fully cleaned structured pipeline saved to:")
    print(f"👉 {output_file_path}")
    print(f"📊 Final Dataset Shape: {final_dataset.shape}")


if __name__ == "__main__":
    execute_pipeline()