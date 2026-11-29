from __future__ import annotations

from dataclasses import dataclass
import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ImportError:  # pragma: no cover - dependency might not be present on first boot
    ColumnTransformer = None
    GroupShuffleSplit = None
    ConvergenceWarning = None


@dataclass
class TrainingOutcome:
    task_type: str
    target_column: str
    best_model: str
    best_metric: str
    candidates: list[dict[str, Any]]
    metrics_table: list[dict[str, Any]]
    fit_diagnostics: list[dict[str, Any]]
    evaluation_notes: list[str]
    dropped_features: list[str]


def can_train_models() -> bool:
    return ColumnTransformer is not None


def make_group_holdout_indices(
    frame: pd.DataFrame,
    random_state: int,
    test_size: float = 0.2,
) -> tuple[Any, Any]:
    """Split rows while keeping exact duplicate records in the same partition."""
    if GroupShuffleSplit is None:
        raise RuntimeError("scikit-learn is required to split model data.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if len(frame) < 2:
        raise ValueError("At least two rows are required for a holdout split.")
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_indices, test_indices = next(splitter.split(frame, groups=groups))
    if not len(train_indices) or not len(test_indices):
        raise ValueError("The grouped holdout split produced an empty partition.")
    return train_indices, test_indices


def train_and_evaluate(
    df: pd.DataFrame,
    target_column: str,
    random_state: int = 42,
    outer_split: tuple[Any, Any] | None = None,
) -> TrainingOutcome:
    if not can_train_models():
        raise RuntimeError("scikit-learn is not installed for model training.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    # Split the submitted rows before any target-dependent row filtering.
    model_df = df.copy().reset_index(drop=True)
    if outer_split is None:
        outer_train_indices, test_indices = make_group_holdout_indices(model_df, random_state, 0.2)
    else:
        outer_train_indices, test_indices = outer_split
        if len(outer_train_indices) + len(test_indices) != len(model_df):
            raise ValueError("outer_split indices must partition the input rows.")
        if set(outer_train_indices).intersection(test_indices):
            raise ValueError("outer_split train and test indices must not overlap.")

    # Rows without a target are ineligible for supervised fitting/scoring, but
    # their removal happens only after their outer partition has been fixed.
    outer_train_frame = model_df.iloc[outer_train_indices].dropna(subset=[target_column]).copy()
    outer_test_frame = model_df.iloc[test_indices].dropna(subset=[target_column]).copy()
    if len(outer_train_frame) < 2 or outer_test_frame.empty:
        raise ValueError("The split needs at least two target-complete training rows and one test row.")
    X_train_validation = outer_train_frame.drop(columns=[target_column])
    y_train_validation = outer_train_frame[target_column]
    X_test = outer_test_frame.drop(columns=[target_column])
    y_test = outer_test_frame[target_column]
    inner_groups = pd.util.hash_pandas_object(outer_train_frame, index=False).to_numpy()
    inner_train_indices, validation_indices = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state + 1).split(
            X_train_validation, groups=inner_groups
        )
    )
    X_train = X_train_validation.iloc[inner_train_indices]
    y_train = y_train_validation.iloc[inner_train_indices]
    X_validation = X_train_validation.iloc[validation_indices]
    y_validation = y_train_validation.iloc[validation_indices]

    # Task inference and feature screening are learned from inner-training rows only.
    task_type = _infer_task_type(y_train)
    validation_dropped_features = _non_predictive_features(X_train, y_train)
    X_train_fit = X_train.drop(columns=validation_dropped_features)
    X_validation_fit = X_validation.drop(columns=validation_dropped_features)
    if X_train_fit.empty:
        raise ValueError("No usable feature columns remain after training-only screening.")
    preprocessor = _build_preprocessor(X_train_fit)
    candidates = _candidate_models(task_type, random_state)

    best_score: float | None = None
    best_model_name = ""
    best_metric = "f1" if task_type == "classification" else "r2"
    validation_scores: dict[str, float] = {}
    fit_diagnostics: list[dict[str, Any]] = []
    for model_name, estimator in candidates:
        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(estimator)),
        ])
        _fit_candidate(pipeline, estimator, model_name, X_train_fit, y_train, "validation_selection", fit_diagnostics)
        validation_metrics = _evaluate_pipeline(task_type, pipeline, X_validation_fit, y_validation)
        score = float(validation_metrics[best_metric])
        validation_scores[model_name] = score
        if best_score is None or score > best_score:
            best_score = score
            best_model_name = model_name

    # The final fit may use all outer-training rows, never the outer test partition.
    X_final_train = pd.concat([X_train, X_validation], axis=0)
    y_final_train = pd.concat([y_train, y_validation], axis=0)
    dropped_features = _non_predictive_features(X_final_train, y_final_train)
    X_final_fit = X_final_train.drop(columns=dropped_features)
    X_test_fit = X_test.drop(columns=dropped_features)
    if X_final_fit.empty:
        raise ValueError("No usable feature columns remain after training-only screening.")
    final_preprocessor = _build_preprocessor(X_final_fit)
    metrics_table: list[dict[str, Any]] = []
    for model_name, estimator in candidates:
        pipeline = Pipeline([
            ("preprocessor", clone(final_preprocessor)),
            ("model", clone(estimator)),
        ])
        _fit_candidate(pipeline, estimator, model_name, X_final_fit, y_final_train, "outer_train_final_fit", fit_diagnostics)
        row = {"model": model_name, **_evaluate_pipeline(task_type, pipeline, X_test_fit, y_test)}
        metrics_table.append(row)

    return TrainingOutcome(
        task_type=task_type,
        target_column=target_column,
        best_model=best_model_name,
        best_metric=best_metric,
        candidates=[
            {"model": model_name, "reason": _model_reason(task_type, model_name),
             "validation_score": validation_scores[model_name]}
            for model_name, _ in candidates
        ],
        metrics_table=metrics_table,
        fit_diagnostics=fit_diagnostics,
        evaluation_notes=_build_evaluation_notes(task_type, metrics_table, best_model_name),
        dropped_features=dropped_features,
    )


def _fit_candidate(
    pipeline: Pipeline,
    estimator: Any,
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    phase: str,
    diagnostics: list[dict[str, Any]],
) -> None:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipeline.fit(X, y)

    if not isinstance(estimator, LogisticRegression):
        return

    fitted_model = pipeline.named_steps["model"]
    raw_iterations = getattr(fitted_model, "n_iter_", None)
    iterations = None if raw_iterations is None else np.asarray(raw_iterations).reshape(-1).astype(int).tolist()
    warning_rows = [
        {"category": item.category.__name__, "message": str(item.message)}
        for item in captured
    ]
    convergence_warning = bool(
        ConvergenceWarning is not None
        and any(issubclass(item.category, ConvergenceWarning) for item in captured)
    )
    reached_limit = iterations is not None and any(value >= int(estimator.max_iter) for value in iterations)
    if convergence_warning or reached_limit:
        status = "not_converged"
    elif iterations is None:
        status = "not_verified"
    else:
        status = "converged"
    diagnostics.append({
        "model": model_name,
        "phase": phase,
        "iterations_used": iterations,
        "max_iter": int(estimator.max_iter),
        "convergence_status": status,
        "warnings": warning_rows,
    })


def _build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [column for column in features if pd.api.types.is_numeric_dtype(features[column])]
    categorical_features = [column for column in features if column not in numeric_features]
    transformers = []
    if numeric_features:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features))
    if categorical_features:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features))
    return ColumnTransformer(transformers, remainder="drop")


def _non_predictive_features(features: pd.DataFrame, target: pd.Series) -> list[str]:
    excluded: list[str] = []
    for column in features.columns:
        series = features[column]
        normalized = re.sub(r"\s+", "_", str(column).strip().lower())
        is_identifier_name = (
            normalized in {"id", "uuid", "index", "row_number"}
            or normalized.endswith("_id")
            or normalized.endswith("_uuid")
            or bool(re.fullmatch(r"unnamed(?::_?\d+)?", normalized))
        )
        is_empty_or_constant = series.nunique(dropna=True) <= 1
        is_target_copy = series.reset_index(drop=True).equals(target.reset_index(drop=True))
        is_unique_text_key = (
            not pd.api.types.is_numeric_dtype(series)
            and len(series) > 0
            and series.nunique(dropna=True) / len(series) >= 0.98
        )
        if is_identifier_name or is_empty_or_constant or is_target_copy or is_unique_text_key:
            excluded.append(column)
    return excluded


def _infer_task_type(target: pd.Series) -> str:
    unique_count = target.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(target):
        return "classification"
    if unique_count <= min(12, max(3, len(target) // 20)):
        return "classification"
    return "regression"


def _recommended_test_size(task_type: str, target: pd.Series) -> float:
    base = 0.2
    row_count = max(len(target), 1)
    if task_type != "classification":
        return base
    class_count = max(target.nunique(dropna=True), 1)
    minimum_fraction = class_count / row_count
    return min(0.5, max(base, minimum_fraction))


def _can_stratify(target: pd.Series, test_size: float) -> bool:
    row_count = len(target)
    class_count = target.nunique(dropna=True)
    if row_count < 4 or class_count < 2 or int(target.value_counts().min()) < 2:
        return False
    test_rows = math.ceil(row_count * test_size)
    train_rows = row_count - test_rows
    return test_rows >= class_count and train_rows >= class_count


def _candidate_models(task_type: str, random_state: int = 42):
    if task_type == "classification":
        return [
            ("Logistic Regression", LogisticRegression(max_iter=200)),
            ("Random Forest Classifier", RandomForestClassifier(n_estimators=200, random_state=random_state)),
            ("Gradient Boosting Classifier", GradientBoostingClassifier(random_state=random_state)),
        ]
    return [
        ("Linear Regression", LinearRegression()),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=200, random_state=random_state)),
        ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=random_state)),
    ]


def _evaluate_pipeline(task_type: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = pipeline.predict(X_test)
    if task_type == "classification":
        average = "weighted"
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, average=average, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, average=average, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, average=average, zero_division=0)),
        }
        if y_test.nunique(dropna=True) == 2 and hasattr(pipeline, "predict_proba"):
            try:
                probabilities = pipeline.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
            except ValueError:
                pass
        return metrics

    mse = float(mean_squared_error(y_test, predictions))
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": mse,
        "rmse": mse ** 0.5,
        "r2": float(r2_score(y_test, predictions)),
    }


def _model_reason(task_type: str, model_name: str) -> str:
    reasons = {
        "Logistic Regression": "Strong baseline for interpretable classification.",
        "Random Forest Classifier": "Handles nonlinear patterns and mixed feature types well.",
        "Gradient Boosting Classifier": "Useful when interactions and ranking quality matter.",
        "Linear Regression": "Clear baseline for continuous targets and linear trends.",
        "Random Forest Regressor": "Captures nonlinear relationships without heavy tuning.",
        "Gradient Boosting Regressor": "Often performs well on tabular regression tasks.",
    }
    return reasons.get(model_name, f"Candidate {task_type} model for tabular data.")


def _build_evaluation_notes(task_type: str, metrics_table: list[dict[str, Any]], best_model_name: str) -> list[str]:
    if not metrics_table:
        return ["No model metrics were generated."]
    best_row = next((row for row in metrics_table if row["model"] == best_model_name), metrics_table[0])
    if task_type == "classification":
        return [
            f"Best classifier: {best_model_name} with F1-score {best_row.get('f1', 0.0):.3f}.",
            f"Accuracy landed at {best_row.get('accuracy', 0.0):.3f}, which is a good headline metric but should be read beside recall and precision.",
        ]
    return [
        f"Best regressor: {best_model_name} with R^2 {best_row.get('r2', 0.0):.3f}.",
        f"RMSE for the selected model is {best_row.get('rmse', 0.0):.3f}, which gives the typical prediction error scale.",
    ]
