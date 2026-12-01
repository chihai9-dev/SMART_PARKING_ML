"""Unit tests for the remaining model utilities."""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tuning import tune_model


class TestModel(unittest.TestCase):
    def test_tune_model_returns_fitted_best_estimator(self):
        X = np.array([[0.0], [0.1], [0.2], [1.0], [1.1], [1.2], [2.0], [2.1], [2.2]])
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        model = tune_model(
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [1, 2, 3]},
            X,
            y,
            cv=3,
            n_jobs=1,
        )

        np.testing.assert_array_equal(model.predict(X), y)


if __name__ == "__main__":
    unittest.main()
