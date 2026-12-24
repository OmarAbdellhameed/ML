import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted


class OrdinalLinearClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        lower_threshold=0.5,
        upper_threshold=1.5,
        fit_intercept=True
    ):
        self.lower_threshold = lower_threshold
        self.upper_threshold = upper_threshold
        self.fit_intercept = fit_intercept

    def fit(self, X, y):

        if self.lower_threshold >= self.upper_threshold:
            raise ValueError(
                "Lower threshold must be smaller "
                "than upper threshold."
            )

        mapping = {
            "A": 0,
            "D": 1,
            "H": 2
        }

        y = np.asarray(y)

        y_encoded = np.array(
            [mapping[label] for label in y],
            dtype=float
        )

        self.classes_ = np.array(["A", "D", "H"])

        self.model_ = LinearRegression(
            fit_intercept=self.fit_intercept
        )

        self.model_.fit(X, y_encoded)

        self.n_features_in_ = self.model_.n_features_in_

        return self

    def predict_continuous(self, X):

        check_is_fitted(self, "model_")

        return self.model_.predict(X)

    def predict(self, X):

        scores = self.predict_continuous(X)

        predictions = np.where(
            scores < self.lower_threshold,
            "A",
            np.where(
                scores < self.upper_threshold,
                "D",
                "H"
            )
        )

        return predictions


if __name__ == "__main__":

    X = np.array([
        [0],
        [1],
        [2],
        [3],
        [4],
        [5]
    ])

    y = np.array([
        "A", "A",
        "D", "D",
        "H", "H"
    ])

    model = OrdinalLinearClassifier()

    model.fit(X, y)

    print("Classes:", model.classes_)

    print(
        "Continuous predictions:",
        model.predict_continuous(X).round(4)
    )

    print("Predicted outcomes:", model.predict(X))

    print("Actual outcomes:", y)

    assert np.array_equal(model.predict(X), y)

    print(
        "Ordinal Linear Classifier "
        "tested successfully."
    )