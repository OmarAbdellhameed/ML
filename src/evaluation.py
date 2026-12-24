import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    log_loss,
)

from src.config import CLASS_LABELS


# ==========================================
# 1. Calculate classification metrics
# ==========================================


def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0
        ),
    }


# ==========================================
# 2. Calculate per-class metrics
# ==========================================


def calculate_per_class_metrics(y_true, y_pred):

    report = classification_report(
        y_true, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )

    report_df = pd.DataFrame(report).T

    return report_df.loc[CLASS_LABELS].reset_index().rename(columns={"index": "class"})


# ==========================================
# 3. Generate confusion matrix
# ==========================================


def get_confusion_matrix(y_true, y_pred, normalize=None):

    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS, normalize=normalize)

    return pd.DataFrame(matrix, index=CLASS_LABELS, columns=CLASS_LABELS)


# ==========================================
# 4. Align probability columns
# ==========================================


def align_probabilities(probabilities, classes):

    probabilities = np.asarray(probabilities)

    classes = list(classes)

    if set(classes) != set(CLASS_LABELS):
        raise ValueError("Unexpected probability classes.")

    column_indices = [classes.index(label) for label in CLASS_LABELS]

    return probabilities[:, column_indices]


# ==========================================
# 5. Calculate probability metrics
# ==========================================


def calculate_probability_metrics(y_true, probabilities, classes):

    probabilities = align_probabilities(probabilities, classes)

    y_true = np.asarray(y_true)

    if not np.isin(y_true, CLASS_LABELS).all():
        raise ValueError("Unknown target class.")

    if probabilities.shape != (len(y_true), len(CLASS_LABELS)):
        raise ValueError("Invalid probability dimensions.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    if np.any(probabilities < 0):
        raise ValueError("Negative probabilities found.")

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Probabilities must sum to one.")

    one_hot = (y_true[:, None] == np.array(CLASS_LABELS)[None, :]).astype(float)

    brier_score = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))

    return {
        "log_loss": log_loss(y_true, probabilities, labels=CLASS_LABELS),
        "brier_score": brier_score,
    }


# ==========================================
# 6. Summarize cross-validation scores
# ==========================================


def summarize_cv_scores(scores_df):

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "log_loss",
        "brier_score",
    ]

    records = []

    for metric in metric_columns:
        if metric not in scores_df.columns:
            continue

        values = scores_df[metric].dropna()

        if values.empty:
            continue

        records.append(
            {
                "metric": metric,
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "max": values.max(),
                "n_folds": len(values),
            }
        )

    return pd.DataFrame(records)


# ==========================================
# 7. Evaluate a trained model
# ==========================================


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    metrics = calculate_metrics(y, predictions)

    per_class = calculate_per_class_metrics(y, predictions)

    matrix = get_confusion_matrix(y, predictions)

    probabilities = None

    if hasattr(model, "predict_proba"):
        raw_probabilities = model.predict_proba(X)

        probabilities = align_probabilities(raw_probabilities, model.classes_)

        probability_metrics = calculate_probability_metrics(
            y, probabilities, CLASS_LABELS
        )

        metrics.update(probability_metrics)

    return {
        "metrics": metrics,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "predictions": predictions,
        "probabilities": probabilities,
    }


# ==========================================
# 8. Test evaluation functions
# ==========================================

if __name__ == "__main__":
    y_true = ["H", "D", "A", "H", "D", "A", "H", "D", "A"]

    y_pred = ["H", "H", "A", "H", "D", "D", "A", "D", "A"]

    metrics = calculate_metrics(y_true, y_pred)

    print("\nClassification metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nPer-class metrics:")

    print(calculate_per_class_metrics(y_true, y_pred).to_string(index=False))

    print("\nConfusion matrix:")

    print(get_confusion_matrix(y_true, y_pred))

    print("\nNormalized confusion matrix:")

    print(get_confusion_matrix(y_true, y_pred, normalize="true").round(4))

    probabilities = np.full((len(y_pred), 3), 0.1)

    for i, label in enumerate(y_pred):
        probabilities[i, CLASS_LABELS.index(label)] = 0.8

    print("\nProbability metrics:")

    probability_metrics = calculate_probability_metrics(
        y_true, probabilities, CLASS_LABELS
    )

    for name, value in probability_metrics.items():
        print(f"{name}: {value:.4f}")

    assert np.isclose(metrics["accuracy"], 6 / 9)

    assert np.isclose(metrics["f1_macro"], 2 / 3)

    assert np.isclose(probability_metrics["brier_score"], 0.5266666666666666)

    print("\nEvaluation completed successfully.")
