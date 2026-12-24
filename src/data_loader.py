import pandas as pd

from src.config import (
    PREPARED_DATA_PATH,
    PREPARED_SHEET,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMNS,
    TARGET,
    HOME_GOALS_TARGET,
    AWAY_GOALS_TARGET,
    CLASS_LABELS,
    EXPECTED_ROWS,
    EXPECTED_COLUMNS,
    EXPECTED_FEATURES,
    EXPECTED_SPLIT_COUNTS,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    DATA_DIR
)


# ==========================================
# 1. Load prepared dataset
# ==========================================

def load_dataset():

    df = pd.read_excel(
        PREPARED_DATA_PATH,
        sheet_name=PREPARED_SHEET
    )

    df["DATE"] = pd.to_datetime(
        df["DATE"],
        errors="raise"
    ).dt.normalize()

    df["SPLIT"] = (
        df["SPLIT"].astype(str).str.strip().str.lower()
    )

    df = df.sort_values(
        ["DATE", "ROW_ID"]
    ).reset_index(drop=True)

    return df


# ==========================================
# 2. Validate dataset
# ==========================================

def validate_dataset(df):

    required_columns = (
        METADATA_COLUMNS
        + TARGET_COLUMNS
        + FEATURE_COLUMNS
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    assert not missing_columns, (
        f"Missing columns: {missing_columns}"
    )

    assert df.shape == (
        EXPECTED_ROWS, EXPECTED_COLUMNS
    ), f"Unexpected shape: {df.shape}"

    assert len(FEATURE_COLUMNS) == EXPECTED_FEATURES

    assert not df["ROW_ID"].isna().any(), (
        "Missing row IDs"
    )

    assert df["ROW_ID"].is_unique, (
        "Duplicate row IDs found"
    )

    assert not df.duplicated(
        subset=["DATE", "H_TEAM", "A_TEAM"]
    ).any(), "Duplicate matches found"

    assert not df[METADATA_COLUMNS].isna().any().any(), (
        "Missing metadata values"
    )

    assert not df[TARGET_COLUMNS].isna().any().any(), (
        "Missing target values"
    )

    assert set(df[TARGET].unique()) == set(CLASS_LABELS), (
        "Unexpected target classes"
    )

    for col in FEATURE_COLUMNS:
        assert pd.api.types.is_numeric_dtype(df[col]), (
            f"Non-numeric feature: {col}"
        )

    actual_counts = df["SPLIT"].value_counts().to_dict()

    assert actual_counts == EXPECTED_SPLIT_COUNTS, (
        f"Incorrect split counts: {actual_counts}"
    )

    print("Dataset validation passed.")


# ==========================================
# 3. Retrieve chronological splits
# ==========================================

def get_splits(df):

    train = df[df["SPLIT"] == "train"].copy()
    val = df[df["SPLIT"] == "val"].copy()
    test = df[df["SPLIT"] == "test"].copy()

    assert train["DATE"].max() < val["DATE"].min(), (
        "Training and validation dates overlap"
    )

    assert val["DATE"].max() < test["DATE"].min(), (
        "Validation and testing dates overlap"
    )

    return train, val, test


# ==========================================
# 4. Verify original Phase 1 splits
# ==========================================

def verify_frozen_splits(df):

    original_paths = {
        "train": TRAIN_PATH,
        "val": VAL_PATH,
        "test": TEST_PATH
    }

    key_columns = [
        "DATE",
        "H_TEAM",
        "A_TEAM",
        TARGET,
        HOME_GOALS_TARGET,
        AWAY_GOALS_TARGET
    ]

    def match_keys(frame):

        frame = frame.copy()

        frame["DATE"] = pd.to_datetime(
            frame["DATE"],
            format="mixed",
            dayfirst=True,
            errors="raise"
        ).dt.strftime("%Y-%m-%d")

        for col in ["H_TEAM", "A_TEAM", TARGET]:
            frame[col] = (
                frame[col].astype(str).str.strip()
            )

        return set(
            frame[key_columns].itertuples(
                index=False,
                name=None
            )
        )

    for split_name, path in original_paths.items():

        original = pd.read_excel(path)

        prepared = df[
            df["SPLIT"] == split_name
        ]

        original_keys = match_keys(original)
        prepared_keys = match_keys(prepared)

        assert len(original) == len(prepared)

        assert len(original_keys) == len(original)

        assert original_keys == prepared_keys, (
            f"{split_name} membership or targets differ "
            "from the original Phase 1 split"
        )

        print(f"{split_name}: frozen split verified")


# ==========================================
# 5. Separate features and targets
# ==========================================

def get_xy(df, target=TARGET):

    if target not in TARGET_COLUMNS:
        raise ValueError(f"Invalid target: {target}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[target].copy()

    return X, y


# ==========================================
# 6. Export split indices
# ==========================================

def export_split_indices(df):

    output_dir = DATA_DIR / "split_indices"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name in ["train", "val", "test"]:

        indices = df.loc[
            df["SPLIT"] == split_name,
            ["ROW_ID"]
        ]

        indices.to_csv(
            output_dir / f"{split_name}_indices.csv",
            index=False
        )

    print("Split indices exported successfully.")


# ==========================================
# 7. Run dataset verification
# ==========================================

if __name__ == "__main__":

    df = load_dataset()

    validate_dataset(df)

    train, val, test = get_splits(df)

    verify_frozen_splits(df)

    X_train, y_train = get_xy(train)
    X_val, y_val = get_xy(val)
    X_test, y_test = get_xy(test)

    export_split_indices(df)

    print("\nDataset shape:", df.shape)

    print("\nTraining features:", X_train.shape)
    print("Validation features:", X_val.shape)
    print("Testing features:", X_test.shape)

    print("\nTraining date range:")
    print(train["DATE"].min(), train["DATE"].max())

    print("\nValidation date range:")
    print(val["DATE"].min(), val["DATE"].max())

    print("\nTesting date range:")
    print(test["DATE"].min(), test["DATE"].max())

    print("\nMissing feature values:")
    print(df[FEATURE_COLUMNS].isna().sum().sum())

    print("\nData loader completed successfully.")
