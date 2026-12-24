import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    RandomizedSearchCV,
    ParameterGrid
)

from src.config import (
    RANDOM_STATE,
    PRIMARY_METRIC,
    SCORING,
    MODELS_DIR,
    RESULTS_DIR,
    N_JOBS,
    CLASS_LABELS
)

from src.preprocessing import (
    build_model_pipeline
)

from src.evaluation import (
    evaluate_model,
    summarize_cv_scores
)


# ==========================================
# 1. Hyperparameter tuning
# ==========================================

def tune_model(
    model,
    model_name,
    param_distributions,
    X_train,
    y_train,
    cv_splits,
    n_iter=30
):

    pipeline = build_model_pipeline(
        model,
        model_name
    )

    # Add the pipeline prefix to parameters

    parameters = {
        f"model__{key}": value
        for key, value in
        param_distributions.items()
    }

    # Avoid requesting more configurations
    # than the available parameter space

    if all(
        isinstance(value, (list, tuple, np.ndarray))
        for value in parameters.values()
    ):

        total_configs = len(
            ParameterGrid(parameters)
        )

        n_iter = min(
            n_iter,
            total_configs
        )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=n_iter,
        scoring=SCORING,
        refit=PRIMARY_METRIC,
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        return_train_score=True,
        error_score="raise",
        verbose=1
    )

    start = time.perf_counter()

    search.fit(
        X_train,
        y_train
    )

    tuning_time = (
        time.perf_counter() - start
    )

    print(f"\nModel: {model_name}")

    print(
        "Best parameters:",
        search.best_params_
    )

    print(
        "Best CV Macro F1:",
        round(search.best_score_, 4)
    )

    print(
        "Tuning time:",
        round(tuning_time, 2),
        "seconds"
    )

    return search, tuning_time


# ==========================================
# 2. Evaluate individual CV folds
# ==========================================

def evaluate_cv(
    pipeline,
    X_train,
    y_train,
    cv_splits
):

    records = []

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1
    ):

        fold_model = clone(pipeline)

        X_tr = X_train.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]

        X_va = X_train.iloc[val_idx]
        y_va = y_train.iloc[val_idx]

        start = time.perf_counter()

        fold_model.fit(
            X_tr,
            y_tr
        )

        fit_time = (
            time.perf_counter() - start
        )

        evaluation = evaluate_model(
            fold_model,
            X_va,
            y_va
        )

        records.append({
            "fold": fold,
            "train_matches": len(X_tr),
            "val_matches": len(X_va),
            "fit_time_seconds": fit_time,
            **evaluation["metrics"]
        })

    return pd.DataFrame(records)


# ==========================================
# 3. Measure inference time
# ==========================================

def measure_inference_time(
    model,
    X,
    repeats=5
):

    # Warm-up prediction

    model.predict(X.iloc[:1])

    times = []

    for _ in range(repeats):

        start = time.perf_counter()

        model.predict(X)

        elapsed = (
            time.perf_counter() - start
        )

        times.append(
            elapsed / len(X)
        )

    return {
        "inference_ms_per_sample":
            np.median(times) * 1000,

        "inference_std_ms":
            np.std(times, ddof=1) * 1000
    }


# ==========================================
# 4. Save trained model
# ==========================================

def save_model(model, model_name):

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        MODELS_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        model,
        path,
        compress=3
    )

    size_kb = (
        path.stat().st_size / 1024
    )

    return path, size_kb


# ==========================================
# 5. Save experiment results
# ==========================================

def save_results(
    model_name,
    cv_scores,
    validation_results,
    best_params,
    efficiency,
    tuning_results=None,
    validation_ids=None
):

    output_dir = (
        RESULTS_DIR / model_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Raw cross-validation scores

    cv_scores.to_csv(
        output_dir / "cv_scores.csv",
        index=False
    )

    # CV mean and standard deviation

    cv_summary = summarize_cv_scores(
        cv_scores
    )

    cv_summary.to_csv(
        output_dir / "cv_summary.csv",
        index=False
    )

    # Validation metrics

    pd.DataFrame([
        validation_results["metrics"]
    ]).to_csv(
        output_dir / "validation_metrics.csv",
        index=False
    )

    # Per-class metrics

    validation_results["per_class"].to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    # Confusion matrix

    validation_results["confusion_matrix"].to_csv(
        output_dir / "confusion_matrix.csv"
    )

    # Validation predictions

    predictions_df = pd.DataFrame({
        "prediction":
            validation_results["predictions"]
    })

    if validation_ids is not None:

        predictions_df.insert(
            0,
            "ROW_ID",
            np.asarray(validation_ids)
        )

    probabilities = (
        validation_results["probabilities"]
    )

    if probabilities is not None:

        for index, label in enumerate(
            CLASS_LABELS
        ):

            predictions_df[f"prob_{label}"] = (
                probabilities[:, index]
            )

    predictions_df.to_csv(
        output_dir / "validation_predictions.csv",
        index=False
    )

    # Hyperparameter search results

    if tuning_results is not None:

        pd.DataFrame(tuning_results).to_csv(
            output_dir / "tuning_results.csv",
            index=False
        )

    # Best parameters

    with open(
        output_dir / "best_parameters.json",
        "w"
    ) as file:

        json.dump(
            best_params,
            file,
            indent=4,
            default=str
        )

    # Efficiency results

    pd.DataFrame([
        efficiency
    ]).to_csv(
        output_dir / "efficiency.csv",
        index=False
    )

    print(
        f"\nResults saved to: {output_dir}"
    )


# ==========================================
# 6. Complete model training workflow
# ==========================================

def train_model(
    model,
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    cv_splits,
    param_distributions=None,
    n_iter=30,
    validation_ids=None
):

    tuning_results = None
    tuning_time = 0

    # Tune candidate models

    if param_distributions:

        search, tuning_time = tune_model(
            model=model,
            model_name=model_name,
            param_distributions=param_distributions,
            X_train=X_train,
            y_train=y_train,
            cv_splits=cv_splits,
            n_iter=n_iter
        )

        pipeline = clone(
            search.best_estimator_
        )

        best_params = search.best_params_

        tuning_results = search.cv_results_

    # Models without hyperparameter search

    else:

        pipeline = build_model_pipeline(
            model,
            model_name
        )

        best_params = {}


    # Evaluate selected configuration
    # across the five CV folds

    cv_scores = evaluate_cv(
        pipeline,
        X_train,
        y_train,
        cv_splits
    )

    # Train final pipeline on all training data

    start = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start
    )

    # Evaluate validation data only

    validation_results = evaluate_model(
        pipeline,
        X_val,
        y_val
    )

    validation_results["actual"] = (
        np.asarray(y_val)
    )

    # Measure inference time

    inference = measure_inference_time(
        pipeline,
        X_val
    )

    # Save trained pipeline

    model_path, model_size = save_model(
        pipeline,
        model_name
    )

    efficiency = {
        "model": model_name,
        "tuning_time_seconds": tuning_time,
        "training_time_seconds": training_time,
        "model_size_kb": model_size,
        **inference
    }

    # Save experiment results

    save_results(
        model_name=model_name,
        cv_scores=cv_scores,
        validation_results=validation_results,
        best_params=best_params,
        efficiency=efficiency,
        tuning_results=tuning_results,
        validation_ids=validation_ids
    )

    # Add actual outcomes to prediction log

    predictions_path = (
        RESULTS_DIR
        / model_name
        / "validation_predictions.csv"
    )

    predictions_df = pd.read_csv(
        predictions_path
    )

    predictions_df["actual"] = (
        validation_results["actual"]
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # Display results

    cv_summary = summarize_cv_scores(
        cv_scores
    )

    print("\nCross-validation summary:")

    print(
        cv_summary.to_string(index=False)
    )

    print("\nValidation metrics:")

    for name, value in (
        validation_results["metrics"].items()
    ):

        print(f"{name}: {value:.4f}")

    print(
        "\nModel saved to:",
        model_path
    )

    return {
        "model": pipeline,
        "cv_scores": cv_scores,
        "cv_summary": cv_summary,
        "validation_results": validation_results,
        "best_params": best_params,
        "efficiency": efficiency
    }


# ==========================================
# 7. Verify training module
# ==========================================

if __name__ == "__main__":

    print(
        "Training module imported successfully."
    )

    print("Random state:", RANDOM_STATE)

    print("Primary metric:", PRIMARY_METRIC)

    print(
        "Training framework ready."
    )
