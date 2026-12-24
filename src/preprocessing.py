import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURE_COLUMNS,
    CV_FOLDS
)


# ==========================================
# 1. Models requiring standardization
# ==========================================

SCALED_MODELS = {
    "logistic_regression",
    "ordinal_linear",
    "knn",
    "svm",
    "poisson"
}

UNSCALED_MODELS = {
    "dummy",
    "decision_tree",
    "gradient_boosting"
}


# ==========================================
# 2. Create preprocessing pipeline
# ==========================================

def build_preprocessor(scale=False):

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        )
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    return Pipeline(steps)


# ==========================================
# 3. Combine preprocessing and model
# ==========================================

def build_model_pipeline(model, model_name):

    if model_name not in (
        SCALED_MODELS | UNSCALED_MODELS
    ):
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    scale = model_name in SCALED_MODELS

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale=scale)
        ),
        ("model", model)
    ])


# ==========================================
# 4. Five-fold chronological CV
# ==========================================

def create_cv_splits(train_df):

    train_df = train_df.reset_index(drop=True)

    if not train_df["SPLIT"].eq("train").all():
        raise ValueError(
            "CV must use training data only."
        )

    if not train_df["DATE"].is_monotonic_increasing:
        raise ValueError(
            "Training data must be sorted by date."
        )

    seasons = (
        train_df["SEASON"]
        .drop_duplicates()
        .tolist()
    )

    if len(seasons) != 18:
        raise ValueError(
            "Expected 18 training seasons."
        )

    folds = []

    for fold in range(CV_FOLDS):

        train_end = 8 + (fold * 2)
        val_end = train_end + 2

        train_seasons = seasons[:train_end]

        val_seasons = seasons[
            train_end:val_end
        ]

        train_indices = np.flatnonzero(
            train_df["SEASON"]
            .isin(train_seasons)
            .to_numpy()
        )

        val_indices = np.flatnonzero(
            train_df["SEASON"]
            .isin(val_seasons)
            .to_numpy()
        )

        assert len(train_indices) > 0
        assert len(val_indices) > 0

        assert len(
            np.intersect1d(
                train_indices,
                val_indices
            )
        ) == 0

        assert (
            train_df.iloc[train_indices]["DATE"].max()
            <
            train_df.iloc[val_indices]["DATE"].min()
        )

        folds.append(
            (train_indices, val_indices)
        )

    return folds


# ==========================================
# 5. Display CV information
# ==========================================

def describe_cv_splits(train_df, folds):

    records = []

    for fold_number, indices in enumerate(
        folds, start=1
    ):

        train_idx, val_idx = indices

        fold_train = train_df.iloc[train_idx]
        fold_val = train_df.iloc[val_idx]

        records.append({
            "fold": fold_number,
            "train_matches": len(fold_train),
            "val_matches": len(fold_val),
            "train_start": fold_train["DATE"].min(),
            "train_end": fold_train["DATE"].max(),
            "val_start": fold_val["DATE"].min(),
            "val_end": fold_val["DATE"].max()
        })

    return pd.DataFrame(records)


# ==========================================
# 6. Test preprocessing
# ==========================================

if __name__ == "__main__":

    from src.data_loader import (
        load_dataset,
        validate_dataset,
        get_splits,
        get_xy
    )

    from src.config import (
        RESULTS_DIR,
        DATA_DIR
    )

    df = load_dataset()
    validate_dataset(df)

    train, _, _ = get_splits(df)

    X_train, y_train = get_xy(train)

    folds = create_cv_splits(train)

    summary = describe_cv_splits(
        train,
        folds
    )

    print("\nCross-validation summary:")
    print(summary.to_string(index=False))

    # Test using the first CV fold only

    train_idx, val_idx = folds[0]

    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]

    preprocessor = build_preprocessor(
        scale=True
    )

    X_processed_train = (
        preprocessor.fit_transform(X_fold_train)
    )

    X_processed_val = (
        preprocessor.transform(X_fold_val)
    )

    assert np.isfinite(
        X_processed_train
    ).all()

    assert np.isfinite(
        X_processed_val
    ).all()

    assert (
        X_processed_train.shape[1]
        == len(FEATURE_COLUMNS)
    )

    print("\nPreprocessing verification:")

    print(
        "Processed training shape:",
        X_processed_train.shape
    )

    print(
        "Processed validation shape:",
        X_processed_val.shape
    )

    print(
        "Missing training values:",
        np.isnan(X_processed_train).sum()
    )

    print(
        "Missing validation values:",
        np.isnan(X_processed_val).sum()
    )

    # Save CV summary

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        RESULTS_DIR / "cv_fold_summary.csv",
        index=False
    )

    # Save reproducible CV fold indices

    cv_dir = DATA_DIR / "split_indices" / "cv"

    cv_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for number, (tr, va) in enumerate(
        folds, start=1
    ):

        train.iloc[tr][["ROW_ID"]].to_csv(
            cv_dir / f"fold_{number}_train.csv",
            index=False
        )

        train.iloc[va][["ROW_ID"]].to_csv(
            cv_dir / f"fold_{number}_val.csv",
            index=False
        )

    print("\nCV fold indices exported.")

    print(
        "\nPreprocessing completed successfully."
    )
