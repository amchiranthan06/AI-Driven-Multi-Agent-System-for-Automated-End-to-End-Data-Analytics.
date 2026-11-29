from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
import pandas as pd

from app.data_pipeline import clean_dataframe
from app.ml_pipeline import (
    _fit_candidate,
    make_group_holdout_indices,
    train_and_evaluate,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


class LeakageTests(unittest.TestCase):
    def test_exact_duplicate_rows_stay_on_one_side_of_holdout(self):
        frame = pd.DataFrame({"feature": range(40), "target": [i % 2 for i in range(40)]})
        frame = pd.concat([frame, frame.iloc[[3, 8, 11]]], ignore_index=True)

        train_indices, test_indices = make_group_holdout_indices(frame, random_state=19)
        train_rows = set(pd.util.hash_pandas_object(frame.iloc[train_indices], index=False))
        test_rows = set(pd.util.hash_pandas_object(frame.iloc[test_indices], index=False))

        self.assertFalse(train_rows & test_rows)
        self.assertEqual(len(train_indices) + len(test_indices), len(frame))

    def test_cleaning_retains_duplicates_for_grouped_split(self):
        frame = pd.DataFrame({"x": [1, 1, 2], "target": [0, 0, 1]})

        cleaned, summary = clean_dataframe(frame)

        self.assertEqual(len(cleaned), len(frame))
        self.assertEqual(summary["duplicate_rows"], 1)
        self.assertEqual(summary["dropped_duplicates"], 0)

    def test_feature_screening_and_task_inference_run_on_training_partition(self):
        rng = np.random.default_rng(8)
        feature = rng.normal(size=240)
        target = (feature + rng.normal(scale=0.25, size=len(feature)) > 0).astype(int)
        frame = pd.DataFrame({
            "feature": feature,
            "category": np.where(feature > 0, "high", "low"),
            "id": np.arange(len(feature)),
            "target_copy": target,
            "target": target,
        })

        outcome = train_and_evaluate(frame, "target", random_state=13)

        self.assertEqual(outcome.task_type, "classification")
        self.assertIn("id", outcome.dropped_features)
        self.assertIn("target_copy", outcome.dropped_features)
        self.assertEqual(len(outcome.metrics_table), 3)
        self.assertTrue(all(np.isfinite(row["accuracy"]) for row in outcome.metrics_table))
        self.assertEqual(len(outcome.fit_diagnostics), 2)
        self.assertEqual(
            [row["phase"] for row in outcome.fit_diagnostics],
            ["validation_selection", "outer_train_final_fit"],
        )
        self.assertTrue(all(row["iterations_used"] is not None for row in outcome.fit_diagnostics))

    def test_logistic_diagnostics_record_iterations_status_and_warnings(self):
        estimator = LogisticRegression(max_iter=3)

        class WarningPipeline:
            def __init__(self, model):
                self.named_steps = {"model": model}

            def fit(self, X, y):
                estimator.n_iter_ = np.asarray([3])
                warnings.warn("did not converge", ConvergenceWarning)
                warnings.warn("unknown solver option", UserWarning)

        diagnostics = []
        _fit_candidate(
            WarningPipeline(estimator),
            estimator,
            "Logistic Regression",
            pd.DataFrame({"x": [0.0, 1.0]}),
            pd.Series([0, 1]),
            "validation_selection",
            diagnostics,
        )

        self.assertEqual(len(diagnostics), 1)
        row = diagnostics[0]
        self.assertEqual(row["iterations_used"], [3])
        self.assertEqual(row["max_iter"], 3)
        self.assertEqual(row["convergence_status"], "not_converged")
        self.assertEqual(
            {item["category"] for item in row["warnings"]},
            {"ConvergenceWarning", "UserWarning"},
        )

    def test_test_only_feature_values_do_not_change_training_screen(self):
        rng = np.random.default_rng(11)
        rows = 200
        target = np.tile([0, 1], rows // 2)
        target[160:] = np.arange(40) + 10
        frame = pd.DataFrame({
            "signal": rng.normal(size=rows),
            "train_constant": ["A"] * 160 + ["B", "C"] * 20,
            "target": target,
        })
        train_indices = np.arange(160)
        test_indices = np.arange(160, rows)

        with patch("app.ml_pipeline._evaluate_pipeline", return_value={
            "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5,
            "r2": 0.0, "mae": 1.0, "mse": 1.0, "rmse": 1.0,
        }):
            outcome = train_and_evaluate(
                frame,
                "target",
                random_state=5,
                outer_split=(train_indices, test_indices),
            )

        self.assertIn("train_constant", outcome.dropped_features)
        self.assertEqual(outcome.task_type, "classification")

    def test_target_missing_rows_are_removed_only_after_outer_split(self):
        rng = np.random.default_rng(21)
        frame = pd.DataFrame({
            "feature": rng.normal(size=100),
            "target": np.tile([0, 1], 50).astype(float),
        })
        frame.loc[[92, 97], "target"] = np.nan
        train_indices = np.arange(80)
        test_indices = np.arange(80, 100)

        with patch("app.ml_pipeline._evaluate_pipeline", return_value={
            "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5,
            "r2": 0.0, "mae": 1.0, "mse": 1.0, "rmse": 1.0,
        }):
            outcome = train_and_evaluate(
                frame,
                "target",
                random_state=5,
                outer_split=(train_indices, test_indices),
            )

        self.assertEqual(outcome.task_type, "classification")
        self.assertEqual(len(outcome.metrics_table), 3)
        self.assertTrue(all(np.isfinite(row["accuracy"]) for row in outcome.metrics_table))

if __name__ == "__main__":
    unittest.main()
