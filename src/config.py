from pathlib import Path

# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
PREPARED_DIR = DATA_DIR / "prepared"
SPLIT_DIR = DATA_DIR / "splitted"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PREPARED_DATA_PATH = (
    PREPARED_DIR / "phase2_prepared_data.xlsx"
)

COMPLETE_DATA_PATH = (
    PREPARED_DIR / "Phase2_Final_Complete_Dataset.xlsx"
)

TRAIN_PATH = SPLIT_DIR / "train.xlsx"
VAL_PATH = SPLIT_DIR / "val.xlsx"
TEST_PATH = SPLIT_DIR / "test.xlsx"

PREPARED_SHEET = "Prepared_Data"


# ==========================================
# 2. Reproducibility
# ==========================================

RANDOM_STATE = 42
CV_FOLDS = 5
N_JOBS = -1


# ==========================================
# 3. Prediction targets
# ==========================================

TARGET = "FT_RESULT"

HOME_GOALS_TARGET = "F_TIME_H_GOAL"
AWAY_GOALS_TARGET = "F_TIME_A_GOAL"

CLASS_LABELS = ["A", "D", "H"]

ORDINAL_MAPPING = {
    "A": 0,
    "D": 1,
    "H": 2
}


# ==========================================
# 4. Metadata columns
# ==========================================

METADATA_COLUMNS = [
    "ROW_ID",
    "DATE",
    "SEASON",
    "SPLIT",
    "H_TEAM",
    "A_TEAM"
]

TARGET_COLUMNS = [
    TARGET,
    HOME_GOALS_TARGET,
    AWAY_GOALS_TARGET
]

EXCLUDED_COLUMNS = METADATA_COLUMNS + TARGET_COLUMNS


# ==========================================
# 5. Numerical input features
# ==========================================

FEATURE_COLUMNS = [
    # Home team features
    "H_ELO",
    "H_REST_DAYS",
    "H_PRIOR_PTS",
    "H_PPG",
    "H_NO_FORM",
    "H_FORM_POINTS",
    "H_WIN_RATE_L5",
    "H_VENUE_PPG",
    "H_LAST_SEASON_PPG",
    "H_LAST_SEASON_GD_PG",
    "H_H2H_PPG",
    "HOME_AVG_L5M_GF",
    "HOME_AVG_L5M_GA",
    "HOME_AVG_L5M_PTS",
    "HOME_AVG_L5M_SHOTS",
    "HOME_AVG_L5M_SOT",
    "HOME_AVG_L5M_SHOTACC",

    # Away team features
    "A_ELO",
    "A_REST_DAYS",
    "A_PRIOR_PTS",
    "A_PPG",
    "A_NO_FORM",
    "A_FORM_POINTS",
    "A_WIN_RATE_L5",
    "A_VENUE_PPG",
    "A_LAST_SEASON_PPG",
    "A_LAST_SEASON_GD_PG",
    "A_H2H_PPG",
    "AWAY_AVG_L5M_GF",
    "AWAY_AVG_L5M_GA",
    "AWAY_AVG_L5M_PTS",
    "AWAY_AVG_L5M_SHOTS",
    "AWAY_AVG_L5M_SOT",
    "AWAY_AVG_L5M_SHOTACC",

    # Historical availability
    "NO_FORM_HISTORY",

    # Home-away differences
    "ELO_DIFF",
    "PPG_DIFF",
    "FORM_POINTS_DIFF",
    "PRIOR_PTS_DIFF",
    "REST_DAYS_DIFF",
    "L5_GF_DIFF",
    "L5_GA_DIFF",
    "L5_PTS_DIFF",
    "L5_SHOTS_DIFF",
    "L5_SOT_DIFF",
    "L5_SHOTACC_DIFF"
]


# ==========================================
# 6. Evaluation settings
# ==========================================

PRIMARY_METRIC = "f1_macro"

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro"
}


# ==========================================
# 7. Expected dataset dimensions
# ==========================================

EXPECTED_ROWS = 9880
EXPECTED_COLUMNS = 55
EXPECTED_FEATURES = 46

EXPECTED_SPLIT_COUNTS = {
    "train": 6840,
    "val": 1520,
    "test": 1520
}
