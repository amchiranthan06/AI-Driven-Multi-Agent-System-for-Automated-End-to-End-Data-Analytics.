from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from flaml import AutoML
from unittest.mock import patch

from run_camera_ready_experiments import benchmark_one_dataset, refit_flaml_selected_model


class MatchedRefitTests(unittest.TestCase):
    def test_refit_uses_all_outer_training_rows_and_never_fits_test_rows(self):
        class RecordingEstimator:
            def __init__(self):
                self.params = {"fixed_config": 1}
                self.fit_calls = []
                self.prediction_inputs = []

            def fit(self, X, y):
                self.fit_calls.append((np.asarray(X).copy(), np.asarray(y).copy()))

            def predict(self, X):
                self.prediction_inputs.append(np.asarray(X).copy())
                return np.zeros(len(X), dtype=int)

        class State:
            retrain_final = False

        class AutoMLStub:
            def __init__(self):
                self._state = State()
                self._model = RecordingEstimator()
                self.best_estimator = "rf"

            @property
            def model(self):
                return self._model

        outer_train = pd.DataFrame({"signal": np.arange(12, dtype=float)})
        outer_train_target = pd.Series(["negative", "positive"] * 6)
        outer_test = pd.DataFrame({"signal": [1000.0, 2000.0]})
        automl = AutoMLStub()

        predictions, dropped, train_rows, estimator_name = refit_flaml_selected_model(
            automl,
            "classification",
            outer_train,
            outer_train_target,
            outer_test,
        )

        self.assertEqual(train_rows, len(outer_train))
        self.assertEqual(dropped, [])
        self.assertEqual(estimator_name, "rf")
        self.assertEqual(predictions.tolist(), ["negative", "negative"])
        self.assertEqual(len(automl.model.fit_calls), 1)
        fitted_X, fitted_y = automl.model.fit_calls[0]
        self.assertEqual(fitted_X.shape[0], len(outer_train))
        self.assertEqual(fitted_y.shape[0], len(outer_train))
        self.assertAlmostEqual(float(fitted_X.mean()), 0.0, places=6)
        self.assertEqual(automl.model.params, {"fixed_config": 1})
        self.assertEqual(automl._state.retrain_final, False)
        self.assertEqual(len(automl.model.prediction_inputs), 1)
        self.assertEqual(automl.model.prediction_inputs[0].shape[0], len(outer_test))

    def test_all_benchmark_methods_share_outer_split_and_training_rows(self):
        class RecordingEstimator:
            def __init__(self):
                self.params = {"fixed_config": 1}
                self.fit_rows = []

            def fit(self, X, y):
                self.fit_rows.append(len(y))

            def predict(self, X):
                return np.zeros(len(X), dtype=int)

        class State:
            retrain_final = False

        class AutoMLStub:
            def __init__(self):
                self._state = State()
                self._model = RecordingEstimator()
                self.best_estimator = "rf"

            def fit(self, **kwargs):
                self.search_rows = len(kwargs["y_train"])
                self.validation_rows = len(kwargs["y_val"])
                self.time_budget = kwargs["time_budget"]

            @property
            def model(self):
                return self._model

        frame = pd.DataFrame({
            "signal": np.linspace(-2, 2, 100),
            "noise": np.random.default_rng(45).normal(size=100),
            "target": np.tile(["negative", "positive"], 50),
        })
        automl_instances = []

        def make_automl():
            instance = AutoMLStub()
            automl_instances.append(instance)
            return instance

        with tempfile.TemporaryDirectory() as temporary_dir:
            with patch("run_camera_ready_experiments.AutoML", side_effect=make_automl), \
                    patch("run_camera_ready_experiments.count_flaml_trials", return_value=1):
                split_records = []
                rows = benchmark_one_dataset(
                    "Tiny", frame, "target", 17, Path(temporary_dir), split_records
                )

        self.assertEqual(len(rows), 4)
        self.assertEqual(len({row["split_id"] for row in rows}), 1)
        self.assertEqual({row["method"] for row in rows}, {
            "Proposed selector", "Dummy baseline", "FLAML AutoML"
        })
        outer_train_counts = {row["outer_train_rows"] for row in rows}
        outer_test_counts = {row["outer_test_rows"] for row in rows}
        self.assertEqual(len(outer_train_counts), 1)
        self.assertEqual(len(outer_test_counts), 1)
        self.assertEqual(
            {row["final_fit_train_rows"] for row in rows}, outer_train_counts
        )
        self.assertTrue(all(row["status"] == "complete" for row in rows))
        self.assertTrue(all(set(row["metrics"]) == {
            "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"
        } for row in rows))
        flaml_rows = [row for row in rows if row["method"] == "FLAML AutoML"]
        self.assertEqual({row["budget_seconds"] for row in flaml_rows}, {8, 60})
        self.assertTrue(all(row["flaml_budget_includes_final_refit"] is False for row in flaml_rows))
        self.assertTrue(all(row["flaml_automatic_retrain_disabled"] is True for row in flaml_rows))
        self.assertTrue(all(row["flaml_search_seconds"] is not None for row in flaml_rows))
        self.assertTrue(all(row["flaml_final_refit_seconds"] is not None for row in flaml_rows))
        self.assertEqual(
            [model.time_budget for model in automl_instances], [8, 60]
        )
        self.assertTrue(all(model.search_rows < rows[0]["outer_train_rows"] for model in automl_instances))
        self.assertTrue(all(model.validation_rows > 0 for model in automl_instances))
        self.assertEqual(len(split_records), 1)

    def test_flaml_search_has_no_automatic_refit_then_explicit_refit_predicts(self):
        X_train = np.arange(48, dtype=float).reshape(24, 2)
        y_train = np.array(["a", "b"] * 12)
        X_validation = np.arange(16, dtype=float).reshape(8, 2) + 100
        y_validation = np.array(["a", "b"] * 4)
        automl = AutoML()
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_validation,
            y_val=y_validation,
            task="classification",
            metric="accuracy",
            time_budget=2,
            eval_method="holdout",
            estimator_list=["rf"],
            n_jobs=1,
            seed=17,
            ensemble=False,
            retrain_full=False,
            use_ray=False,
            verbose=0,
        )
        self.assertIs(automl._state.retrain_final, False)

        outer_train = pd.DataFrame({"signal": np.arange(30, dtype=float)})
        outer_target = pd.Series(["a", "b"] * 15)
        outer_test = pd.DataFrame({"signal": [1000.0, 2000.0]})
        predictions, _, train_rows, estimator_name = refit_flaml_selected_model(
            automl,
            "classification",
            outer_train,
            outer_target,
            outer_test,
        )

        self.assertEqual(train_rows, len(outer_train))
        self.assertEqual(estimator_name, "rf")
        self.assertEqual(predictions.shape, (len(outer_test),))
        self.assertIs(automl._state.retrain_final, False)


if __name__ == "__main__":
    unittest.main()
