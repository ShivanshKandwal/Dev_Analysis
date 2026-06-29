import os

# Base Directories
BASE_DIR = r"C:\Software\Dev_Analysis"
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Ensure processed directory exists
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Raw Data Paths per Year
RAW_DATA_PATHS = {
    2022: os.path.join(RAW_DIR, "2022", "survey_results_public.csv"),
    2023: os.path.join(RAW_DIR, "2023", "survey_results_public.csv"),
    2024: os.path.join(RAW_DIR, "2024", "survey_results_public.csv"),
}

# Longitudinal Intersection Columns (Identified in Audit)
INTERSECTION_COLUMNS = [
    "Age",
    "BuyNewTool",
    "CodingActivities",
    "CompTotal",
    "ConvertedCompYearly",
    "Country",
    "Currency",
    "DatabaseHaveWorkedWith",
    "DatabaseWantToWorkWith",
    "DevType",
    "EdLevel",
    "Employment",
    "LanguageHaveWorkedWith",
    "LanguageWantToWorkWith",
    "LearnCode",
    "LearnCodeOnline",
    "MainBranch",
    "MiscTechHaveWorkedWith",
    "MiscTechWantToWorkWith",
    "NEWCollabToolsHaveWorkedWith",
    "NEWCollabToolsWantToWorkWith",
    "NEWSOSites",
    "OfficeStackAsyncHaveWorkedWith",
    "OfficeStackAsyncWantToWorkWith",
    "OfficeStackSyncHaveWorkedWith",
    "OfficeStackSyncWantToWorkWith",
    "OpSysPersonal use",
    "OpSysProfessional use",
    "OrgSize",
    "PlatformHaveWorkedWith",
    "PlatformWantToWorkWith",
    "RemoteWork",
    "ResponseId",
    "SOAccount",
    "SOComm",
    "SOPartFreq",
    "SOVisitFreq",
    "SurveyEase",
    "SurveyLength",
    "ToolsTechHaveWorkedWith",
    "ToolsTechWantToWorkWith",
    "WebframeHaveWorkedWith",
    "WebframeWantToWorkWith",
    "WorkExp",
    "YearsCode",
    "YearsCodePro",
]

# Targets & Crucial Feature Mappings
REGRESSION_TARGET = "ConvertedCompYearly"

ORDINAL_MAPPINGS = {
    "JobSat": {
        "Very satisfied": 5,
        "Slightly satisfied": 4,
        "Neither satisfied nor dissatisfied": 3,
        "Slightly dissatisfied": 2,
        "Very dissatisfied": 1,
    }
}