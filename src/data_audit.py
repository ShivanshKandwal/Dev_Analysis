import os
import pandas as pd


def run_initial_data_audit(file_path):
    print("=" * 60)
    print(f"🚀 STARTING INITIAL DATA AUDIT FOR: {file_path}")
    print("=" * 60)

    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at {file_path}")
        return

    # 1. Load Data with robust encoding to handle specialized characters
    try:
        df = pd.read_csv(file_path, low_memory=False, encoding="utf-8")
    except UnicodeDecodeError:
        print("⚠️ UTF-8 decoding failed. Retrying with Latin-1 encoding...")
        df = pd.read_csv(file_path, low_memory=False, encoding="latin-1")

    # 2. Shape Metrics
    row_count, col_count = df.shape
    print(f"\n📊 [DIMENSIONS]\n- Total Rows: {row_count:,}\n- Total Columns: {col_count}")

    # 3. Data Type and Null Percentage Evaluation
    print("\n🔍 [COLUMN ANALYSIS (Top Missing/Null Data)]")
    null_counts = df.isnull().sum()
    null_percentages = (null_counts / row_count) * 100

    audit_df = pd.DataFrame(
        {
            "DataType": df.dtypes,
            "NullCount": null_counts,
            "NullPercentage": null_percentages,
        }
    )

    # Display columns with the highest missing values to identify data density gaps
    print(
        audit_df.sort_values(by="NullPercentage", ascending=False)
        .head(15)
        .to_string()
    )

    # 4. Identify Multi-Select Semicolon-Separated Columns
    print("\n🏷️ [MULTI-SELECT STRING COLUMNS DETECTED]")
    multi_select_cols = []

    # Check object/string columns for the standard Stack Overflow semicolon delimiter
    string_cols = df.select_dtypes(include=["object"]).columns
    for col in string_cols:
        # Sample non-null values safely to inspect pattern formatting
        sample_values = df[col].dropna().head(100).astype(str)
        if sample_values.str.contains(";").any():
            multi_select_cols.append(col)

    print(f"Found {len(multi_select_cols)} multi-select columns:")
    print(multi_select_cols)

    # 5. Target Variables Validation Check
    targets = ["ConvertedCompYearly", "JobSat", "Employment", "DevType"]
    print("\n🎯 [TARGET VARIABLES STATUS]")
    for target in targets:
        if target in df.columns:
            missing_pct = audit_df.loc[target, "NullPercentage"]
            dtype = audit_df.loc[target, "DataType"]
            print(
                f"✅ '{target}' - Type: {dtype} | Missing: {missing_pct:.2f}%"
            )
        else:
            print(f"❌ '{target}' NOT FOUND in this dataset.")

    print("\n" + "=" * 60)
    print("🏁 DATA AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 60)

    return audit_df, multi_select_cols


if __name__ == "__main__":
    # Absolute path compiled from your environment layout
    RAW_DATA_PATH = r"C:\Software\Dev_Analysis\data\raw\2024\survey_results_public.csv"
    run_initial_data_audit(RAW_DATA_PATH)