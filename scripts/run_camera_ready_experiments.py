from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
from flaml import AutoML
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT / "scripts"))

import run_research_experiments as common
import app.dataset_store as dataset_store
import app.visualization as visualization_module
from app.agents.graph import run_analytics
from app.dataset_store import profile_csv_file
from app.llm.ollama_client import ollama_client
from app.ml_pipeline import (
    _build_preprocessor,
    _infer_task_type,
    _non_predictive_features,
    make_group_holdout_indices,
    train_and_evaluate,
)

SEEDS = [17, 42, 2026, 123, 777]
FLAML_BUDGETS = [8, 60]
DATASET_TARGETS = {
    "WDBC": "diagnosis",
    "Wine": "target",
    "Iris": "target",
    "Diabetes": "target",
    "California Housing": "target",
}
NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s*%?")


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def package_version(name: str) -> str:
    if name == "python":
        return platform.python_version()
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def hardware_snapshot() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or "not reported by OS",
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_ram_bytes": memory.total,
        "available_ram_bytes_at_start": memory.available,
    }


def make_split_id(train_indices: Any, test_indices: Any) -> str:
    payload = json.dumps(
        {"train": list(map(int, train_indices)), "test": list(map(int, test_indices))},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def classification_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(common.accuracy_score(actual, predicted)),
        "precision_weighted": float(common.precision_score(actual, predicted, average="weighted", zero_division=0)),
        "recall_weighted": float(common.recall_score(actual, predicted, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
    }


def select_metrics(task: str, row: dict[str, Any]) -> dict[str, float]:
    if task == "classification":
        return {
            "accuracy": float(row["accuracy"]),
            "precision_weighted": float(row["precision"]),
            "recall_weighted": float(row["recall"]),
            "f1_weighted": float(row["f1"]),
        }
    return {key: float(row[key]) for key in ("r2", "mae", "rmse")}


def refit_flaml_selected_model(
    automl: AutoML,
    task: str,
    X_outer_train: pd.DataFrame,
    y_outer_train: pd.Series,
    X_outer_test: pd.DataFrame,
) -> tuple[np.ndarray, list[str], int, str]:
    """Refit FLAML's chosen configuration on outer-training rows only."""
    state = getattr(automl, "_state", None)
    if state is None or getattr(state, "retrain_final", None) is not False:
        raise RuntimeError("FLAML automatic final retraining must be disabled before the explicit refit.")

    dropped = _non_predictive_features(X_outer_train, y_outer_train)
    X_train_fit = X_outer_train.drop(columns=dropped)
    X_test_fit = X_outer_test.drop(columns=dropped)
    if X_train_fit.empty:
        raise ValueError("No usable feature columns remain for the FLAML final refit.")
    preprocessor = _build_preprocessor(X_train_fit)
    X_train_ready = preprocessor.fit_transform(X_train_fit)
    X_test_ready = preprocessor.transform(X_test_fit)

    selected_model = automl.model
    if selected_model is None:
        raise RuntimeError("FLAML did not retain a selected estimator for the explicit refit.")
    estimator_name = str(automl.best_estimator)
    params_before_fit = repr(getattr(selected_model, "params", None))
    if task == "classification":
        label_encoder = LabelEncoder()
        y_train_ready = label_encoder.fit_transform(y_outer_train)
    else:
        label_encoder = None
        y_train_ready = y_outer_train.to_numpy()

    selected_model.fit(X_train_ready, y_train_ready)
    if automl.model is not selected_model:
        raise RuntimeError("The selected FLAML estimator wrapper changed during explicit refit.")
    if getattr(state, "retrain_final", None) is not False:
        raise RuntimeError("FLAML automatic retraining became enabled after explicit refit.")
    if repr(getattr(selected_model, "params", None)) != params_before_fit:
        raise RuntimeError("The selected FLAML configuration changed during explicit refit.")

    predictions = selected_model.predict(X_test_ready)
    if label_encoder is not None:
        predictions = label_encoder.inverse_transform(np.asarray(predictions, dtype=int))
    return np.asarray(predictions), dropped, len(y_train_ready), estimator_name


def benchmark_one_dataset(
    name: str,
    frame: pd.DataFrame,
    target_column: str,
    seed: int,
    output_dir: Path,
    split_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    complete = frame.reset_index(drop=True)
    train_indices, test_indices = make_group_holdout_indices(complete, seed, test_size=0.2)
    outer_train_frame = complete.iloc[train_indices].dropna(subset=[target_column]).copy()
    outer_test_frame = complete.iloc[test_indices].dropna(subset=[target_column]).copy()
    split_id = make_split_id(train_indices, test_indices)
    split_records.append({
        "dataset": name,
        "seed": seed,
        "split_id": split_id,
        "rows_before_target_filter": len(complete),
        "rows_without_target": int(complete[target_column].isna().sum()),
        "train_indices": list(map(int, train_indices)),
        "test_indices": list(map(int, test_indices)),
        "train_rows": len(train_indices),
        "test_rows": len(test_indices),
        "train_target_complete_rows": len(outer_train_frame),
        "test_target_complete_rows": len(outer_test_frame),
        "train_rows_excluded_after_split_for_missing_target": len(train_indices) - len(outer_train_frame),
        "test_rows_excluded_after_split_for_missing_target": len(test_indices) - len(outer_test_frame),
        "split_strategy": "80/20 GroupShuffleSplit; exact duplicate records stay together; no label stratification",
    })

    selector_outcome, selector_seconds, selector_memory = common.measure(
        lambda: train_and_evaluate(
            complete,
            target_column,
            random_state=seed,
            outer_split=(train_indices, test_indices),
        )
    )
    task = selector_outcome.task_type
    selected_test_row = next(
        row for row in selector_outcome.metrics_table if row["model"] == selector_outcome.best_model
    )
    records: list[dict[str, Any]] = [{
        "dataset": name,
        "seed": seed,
        "method": "Proposed selector",
        "budget_seconds": None,
        "split_id": split_id,
        "outer_train_rows": len(outer_train_frame),
        "outer_test_rows": len(outer_test_frame),
        "final_fit_train_rows": len(outer_train_frame),
        "task": task,
        "selected_model": selector_outcome.best_model,
        "selection_metric": selector_outcome.best_metric,
        "validation_candidate_scores": selector_outcome.candidates,
        "metrics": select_metrics(task, selected_test_row),
        "runtime_seconds": selector_seconds,
        **selector_memory,
        "excluded_features": selector_outcome.dropped_features,
        "fit_diagnostics": [
            {
                "dataset": name,
                "seed": seed,
                "selected_by_validation": diagnostic["model"] == selector_outcome.best_model,
                **diagnostic,
            }
            for diagnostic in selector_outcome.fit_diagnostics
        ],
        "status": "complete",
    }]

    X_train = outer_train_frame.drop(columns=[target_column])
    y_train = outer_train_frame[target_column]
    X_test = outer_test_frame.drop(columns=[target_column])
    y_test = outer_test_frame[target_column]
    dummy_dropped = _non_predictive_features(X_train, y_train)
    X_train_fit = X_train.drop(columns=dummy_dropped)
    X_test_fit = X_test.drop(columns=dummy_dropped)

    def fit_dummy() -> tuple[str, dict[str, float]]:
        preprocessor = _build_preprocessor(X_train_fit)
        X_train_ready = preprocessor.fit_transform(X_train_fit)
        X_test_ready = preprocessor.transform(X_test_fit)
        estimator = DummyClassifier(strategy="prior") if task == "classification" else DummyRegressor(strategy="mean")
        estimator.fit(X_train_ready, y_train)
        predictions = estimator.predict(X_test_ready)
        metrics = (
            classification_metrics(y_test, predictions)
            if task == "classification"
            else common.metric_dict(task, y_test, predictions)
        )
        return ("most_frequent" if task == "classification" else "mean", metrics)

    (dummy_model, dummy_scores), dummy_seconds, dummy_memory = common.measure(fit_dummy)
    records.append({
        "dataset": name,
        "seed": seed,
        "method": "Dummy baseline",
        "budget_seconds": None,
        "split_id": split_id,
        "outer_train_rows": len(outer_train_frame),
        "outer_test_rows": len(outer_test_frame),
        "final_fit_train_rows": len(y_train),
        "task": task,
        "selected_model": dummy_model,
        "metrics": dummy_scores,
        "runtime_seconds": dummy_seconds,
        **dummy_memory,
        "excluded_features": dummy_dropped,
        "status": "complete",
    })

    inner_train_indices, validation_indices = make_group_holdout_indices(
        outer_train_frame, seed + 1, test_size=0.25
    )
    X_inner_train = outer_train_frame.iloc[inner_train_indices].drop(columns=[target_column])
    y_inner_train = outer_train_frame.iloc[inner_train_indices][target_column]
    X_validation = outer_train_frame.iloc[validation_indices].drop(columns=[target_column])
    y_validation = outer_train_frame.iloc[validation_indices][target_column]
    flaml_dropped = _non_predictive_features(X_inner_train, y_inner_train)
    X_inner_fit = X_inner_train.drop(columns=flaml_dropped)
    X_validation_fit = X_validation.drop(columns=flaml_dropped)

    for budget in FLAML_BUDGETS:
        log_dir = output_dir / "flaml_trial_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
        log_path = log_dir / f"{safe_name}_seed_{seed}_budget_{budget}s.jsonl"
        automl = AutoML()
        phase_times: dict[str, Any] = {"search_seconds": None, "final_refit_seconds": None}

        def fit_flaml() -> tuple[str, dict[str, float]]:
            preprocessor = _build_preprocessor(X_inner_fit)
            X_inner_ready = preprocessor.fit_transform(X_inner_fit)
            X_validation_ready = preprocessor.transform(X_validation_fit)
            search_started = time.perf_counter()
            automl.fit(
                X_train=X_inner_ready,
                y_train=y_inner_train,
                X_val=X_validation_ready,
                y_val=y_validation,
                task=task,
                metric=common.flaml_weighted_f1 if task == "classification" else "r2",
                time_budget=budget,
                eval_method="holdout",
                estimator_list=["lgbm", "rf", "extra_tree", "xgboost"],
                n_jobs=1,
                seed=seed,
                ensemble=False,
                retrain_full=False,
                log_type="all",
                log_file_name=str(log_path),
                verbose=0,
            )
            phase_times["search_seconds"] = time.perf_counter() - search_started
            if getattr(getattr(automl, "_state", None), "retrain_final", None) is not False:
                raise RuntimeError("Expected FLAML automatic final retraining to remain disabled.")

            refit_started = time.perf_counter()
            predictions, final_dropped, final_refit_rows, best_learner = refit_flaml_selected_model(
                automl,
                task,
                X_train,
                y_train,
                X_test,
            )
            phase_times["final_refit_seconds"] = time.perf_counter() - refit_started
            metrics = (
                classification_metrics(y_test, predictions)
                if task == "classification"
                else common.metric_dict(task, y_test, predictions)
            )
            phase_times["final_refit_rows"] = final_refit_rows
            phase_times["final_refit_excluded_features"] = final_dropped
            phase_times["automatic_retrain_disabled"] = True
            return best_learner, metrics

        try:
            (best_learner, scores), elapsed, memory = common.measure(fit_flaml)
            trial_count = count_flaml_trials(log_path)
            records.append({
                "dataset": name,
                "seed": seed,
                "method": "FLAML AutoML",
                "budget_seconds": budget,
                "split_id": split_id,
                "outer_train_rows": len(outer_train_frame),
                "outer_test_rows": len(outer_test_frame),
                "final_fit_train_rows": phase_times.get("final_refit_rows"),
                "flaml_search_train_rows": len(y_inner_train),
                "flaml_validation_rows": len(y_validation),
                "task": task,
                "selected_model": best_learner,
                "metrics": scores,
                "runtime_seconds": elapsed,
                **memory,
                "excluded_features": phase_times.get("final_refit_excluded_features", flaml_dropped),
                "flaml_trial_count": trial_count,
                "flaml_trial_log": str(log_path.relative_to(output_dir)),
                "configured_time_budget_seconds": budget,
                "flaml_search_seconds": phase_times.get("search_seconds"),
                "flaml_final_refit_seconds": phase_times.get("final_refit_seconds"),
                "flaml_final_refit_rows": phase_times.get("final_refit_rows"),
                "flaml_budget_includes_final_refit": False,
                "flaml_automatic_retrain_disabled": phase_times.get("automatic_retrain_disabled", False),
                "status": "complete",
            })
        except Exception as exc:
            records.append({
                "dataset": name,
                "seed": seed,
                "method": "FLAML AutoML",
                "budget_seconds": budget,
                "split_id": split_id,
                "outer_train_rows": len(outer_train_frame),
                "outer_test_rows": len(outer_test_frame),
                "final_fit_train_rows": phase_times.get("final_refit_rows"),
                "flaml_search_train_rows": len(y_inner_train),
                "flaml_validation_rows": len(y_validation),
                "task": task,
                "selected_model": "",
                "metrics": {},
                "runtime_seconds": None,
                "peak_rss_mb": None,
                "rss_delta_mb": None,
                "excluded_features": flaml_dropped,
                "flaml_trial_count": count_flaml_trials(log_path),
                "flaml_trial_log": str(log_path.relative_to(output_dir)),
                "configured_time_budget_seconds": budget,
                "flaml_search_seconds": phase_times.get("search_seconds"),
                "flaml_final_refit_seconds": phase_times.get("final_refit_seconds"),
                "flaml_final_refit_rows": phase_times.get("final_refit_rows"),
                "flaml_budget_includes_final_refit": False,
                "flaml_automatic_retrain_disabled": phase_times.get("automatic_retrain_disabled", False),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return records


def count_flaml_trials(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    count = 0
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "learner" in row:
                count += 1
    return count


def summarize(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    completed = frame.loc[frame["status"] == "complete"]
    summaries = []
    for (dataset, method, budget), group in completed.groupby(
        ["dataset", "method", "budget_seconds"], dropna=False
    ):
        metrics = sorted({metric for row in group["metrics"] for metric in row})
        result: dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "budget_seconds": None if pd.isna(budget) else int(budget),
            "runs": int(len(group)),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group["metrics"] if metric in row]
            result[f"{metric}_mean"] = float(np.mean(values))
            result[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        result["runtime_seconds_mean"] = float(group["runtime_seconds"].mean())
        result["runtime_seconds_sd"] = float(group["runtime_seconds"].std(ddof=1)) if len(group) > 1 else 0.0
        if "flaml_trial_count" in group:
            result["flaml_trials_mean"] = float(group["flaml_trial_count"].mean())
            result["flaml_trials_sd"] = float(group["flaml_trial_count"].std(ddof=1)) if len(group) > 1 else 0.0
        summaries.append(result)
    return pd.DataFrame(summaries)


def split_agent_claims(text: str) -> list[str]:
    claims = []
    for line in text.splitlines():
        stripped = re.sub(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)", "", line).strip()
        if not stripped or stripped.startswith("▸"):
            continue
        if re.fullmatch(r"(?:Dataset Overview|Model Performance|Key Insights|Recommended Next Actions)", stripped, re.I):
            continue
        claims.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", stripped) if part.strip())
    return claims


def computed_evidence(claim: str, state: dict[str, Any]) -> str:
    metadata = state.get("metadata", {})
    summary = state.get("model_summary", {})
    best_model = summary.get("best_model", "not available")
    best_row = next(
        (row for row in summary.get("metrics_table", []) if row.get("model") == best_model), {}
    )
    facts: list[tuple[str, float]] = []
    for label, key in (("rows", "row_count"), ("columns", "column_count")):
        value = metadata.get(key)
        if isinstance(value, (int, float)):
            facts.append((label, float(value)))
    for key, value in best_row.items():
        if key != "model" and isinstance(value, (int, float)):
            facts.append((key, float(value)))
    facts.extend((f"{row.get('model')} validation score", float(row["validation_score"]))
                 for row in summary.get("candidates", [])
                 if isinstance(row.get("validation_score"), (int, float)))

    numeric_matches = []
    for match in NUMBER_RE.finditer(claim):
        raw = match.group(0).replace(",", "").strip()
        percentage = raw.endswith("%")
        value = float(raw[:-1] if percentage else raw)
        if percentage:
            value /= 100
        label = claim[max(0, match.start() - 20):match.start()].lower()
        if "row" in label:
            candidate_facts = [item for item in facts if item[0] == "rows"]
        elif "column" in label:
            candidate_facts = [item for item in facts if item[0] == "columns"]
        else:
            candidate_facts = facts
        matches = [name for name, reference in candidate_facts
                   if abs(value - reference) <= max(0.00051, abs(reference) * 0.001)]
        numeric_matches.append((raw, matches))

    available = ", ".join(f"{key}={value:.4f}" for key, value in facts)
    base = (
        f"Backend state: target={summary.get('target_column', state.get('target_column', 'unknown'))}; "
        f"task={summary.get('task_type', 'unknown')}; selected model={best_model}; {available or 'no numeric metrics'}"
    )
    if not numeric_matches:
        charts = ", ".join(chart.get("title", "") for chart in state.get("charts", [])) or "none"
        return f"Qualitative claim; compare with the computed state and chart artifacts. {base}; charts={charts}."
    if all(matches for _, matches in numeric_matches):
        descriptions = [f"{raw} matches {', '.join(matches)}" for raw, matches in numeric_matches]
        return f"Numeric values match backend facts: {'; '.join(descriptions)}. {base}."
    unmatched = [raw for raw, matches in numeric_matches if not matches]
    return f"No direct backend match for numeric value(s) {', '.join(unmatched)}. Available evidence: {base}."


async def collect_agent_outputs(
    name: str,
    frame: pd.DataFrame,
    target_column: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    state = await run_analytics(
        question=(
            "Summarize the dataset and model results. Use only computed metrics and verified facts. "
            "The requested prediction target is explicitly selected."
        ),
        dataset_preview=frame.to_csv(index=False),
        target_column=target_column,
    )
    selected = {
        item.get("agent"): item for item in state.get("results", [])
        if item.get("agent") in {"visualization", "report", "insight"}
    }
    evidence_state = {
        "metadata": state.get("metadata", {}),
        "model_summary": state.get("model_summary", {}),
        "target_column": target_column,
        "charts": state.get("charts", []),
    }
    outputs = {
        "dataset": name,
        "target": target_column,
        "agent_sources": state.get("agent_sources", {}),
        "agent_statuses": {agent: item.get("status") for agent, item in selected.items()},
        "charts": [{"title": chart.get("title"), "caption": chart.get("caption")} for chart in state.get("charts", [])],
        "report_output": selected.get("report", {}).get("output", ""),
        "visualization_output": selected.get("visualization", {}).get("output", ""),
        "insight_output": selected.get("insight", {}).get("output", ""),
    }
    claim_rows = []
    for agent in ("report", "visualization"):
        item = selected.get(agent, {})
        for index, claim in enumerate(split_agent_claims(item.get("output", "")), 1):
            claim_rows.append({
                "dataset": name,
                "agent": agent,
                "claim_number": index,
                "agent_source": state.get("agent_sources", {}).get(agent, "not recorded"),
                "agent_status": item.get("status", "not run"),
                "claim": claim,
                "computed_evidence": computed_evidence(claim, evidence_state),
                "label_correct_unsupported_wrong": "",
            })
    return outputs, claim_rows


def write_synthetic_csv(path: Path, rows: int = 1_000_000, seed: int = 42, chunk_rows: int = 100_000) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, rows, chunk_rows):
        size = min(chunk_rows, rows - start)
        feature_1 = rng.normal(50, 10, size)
        feature_2 = rng.normal(0, 1, size)
        category = rng.choice(["A", "B", "C"], size)
        target = feature_1 * 2 + feature_2 * 5 + rng.normal(0, 5, size)
        block = pd.DataFrame({
            "feature_1": feature_1,
            "feature_2": feature_2,
            "category": category,
            "id": np.arange(start, start + size),
            "target": target,
        })
        block.to_csv(path, index=False, mode="w" if start == 0 else "a", header=start == 0)


async def run_large_workflow(
    name: str,
    csv_path: Path,
    dataset_id: str,
    target_column: str,
    source: str,
    baseline_ollama_available: bool,
) -> dict[str, Any]:
    status_before = await ollama_client.status()
    if status_before.model_available != baseline_ollama_available:
        raise RuntimeError("Ollama availability changed between paired large-file runs; stopping to preserve conditions.")
    profile, profile_seconds, profile_memory = common.measure(lambda: profile_csv_file(csv_path))
    with common.PeakMemory() as memory:
        started = time.perf_counter()
        state = await run_analytics(
            question="Profile the large dataset, evaluate the selected model, and summarize results.",
            dataset_id=dataset_id,
            target_column=target_column,
        )
        workflow_seconds = time.perf_counter() - started
    workflow_memory = memory.as_mb()
    status_after = await ollama_client.status()
    if status_after.model_available != baseline_ollama_available:
        raise RuntimeError("Ollama availability changed during a large-file workflow; paired measurements are invalid.")
    return {
        "run": name,
        "file": str(csv_path.relative_to(ROOT)),
        "file_source": source,
        "file_size_bytes": csv_path.stat().st_size,
        "rows": int(profile["row_count"]),
        "columns": int(profile["column_count"]),
        "target_column": target_column,
        "profile_chunk_rows": dataset_store.CHUNK_SIZE,
        "training_sample_limit_rows": dataset_store.TRAINING_SAMPLE_ROWS,
        "training_sample_rows_used": min(dataset_store.TRAINING_SAMPLE_ROWS, int(profile["row_count"])),
        "training_sampling_method": "first n CSV rows; not randomized",
        "profile_runtime_seconds": profile_seconds,
        "profile_peak_backend_rss_mb": profile_memory["peak_rss_mb"],
        "workflow_runtime_seconds": round(workflow_seconds, 3),
        "workflow_peak_backend_rss_mb": workflow_memory["peak_rss_mb"],
        "workflow_rss_delta_mb": workflow_memory["rss_delta_mb"],
        "per_agent_timings": state.get("agent_timings", []),
        "agent_statuses": {item.get("agent"): item.get("status") for item in state.get("results", [])},
        "agent_sources": state.get("agent_sources", {}),
        "model_summary": state.get("model_summary", {}),
        "ollama_model": status_before.model,
        "ollama_available_before": status_before.model_available,
        "ollama_available_after": status_after.model_available,
        "memory_scope": "Python backend process RSS sampled at 50 ms; excludes Ollama process memory and GPU/VRAM.",
    }


async def main_async(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    run_started_utc = datetime.now(timezone.utc).isoformat()
    hardware = hardware_snapshot()
    ollama_initial = await ollama_client.status()
    visualization_module.GENERATED_CHARTS_DIR = output_dir / "agent_chart_artifacts"
    visualization_module.GENERATED_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_model_results.jsonl"
    split_path = output_dir / "outer_splits.jsonl"
    agent_outputs_path = output_dir / "agent_outputs.jsonl"
    claim_sheet_path = output_dir / "agent_claim_review_sheet.csv"
    for path in (raw_path, split_path):
        path.touch()
    if not args.skip_agent_output_capture:
        for path in (agent_outputs_path, claim_sheet_path):
            path.touch()
    initial_metadata = {
        "run_status": "running",
        "run_started_utc": run_started_utc,
        "starting_commit": git_value("rev-parse", "HEAD"),
        "working_tree_status_at_run": git_value("status", "--short"),
        "seeds": SEEDS,
        "flaml_time_budgets_seconds": FLAML_BUDGETS,
        "flaml_max_iter": "not set; search is bounded by time_budget",
        "versions": {
            name: package_version(package)
            for name, package in {
                "python": "python", "flaml": "flaml", "scikit_learn": "scikit-learn",
                "pandas": "pandas", "numpy": "numpy", "psutil": "psutil",
                "langgraph": "langgraph", "matplotlib": "matplotlib",
            }.items()
        },
        "hardware": hardware,
        "ollama_model": ollama_initial.model,
        "ollama_base_url": ollama_client.base_url,
        "ollama_available_for_large_runs": ollama_initial.model_available,
        "agent_output_capture_enabled": not args.skip_agent_output_capture,
        "large_file_experiments_enabled": not args.skip_large_file_experiments,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(initial_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    cache_dir = output_dir / "sklearn_cache"
    data = common.load_datasets(cache_dir)
    records: list[dict[str, Any]] = []
    split_records: list[dict[str, Any]] = []
    dataset_manifest = []
    agent_outputs = []
    claim_rows = []

    for name, (frame, target_column, source) in data.items():
        task = "classification" if name in {"WDBC", "Wine", "Iris"} else "regression"
        dataset_manifest.append({
            "dataset": name,
            "source": source,
            "rows": len(frame),
            "columns_including_target": len(frame.columns),
            "target": target_column,
            "task_predeclared_for_benchmark": task,
        })
        print(f"[{name}] paired holdouts; selector and dummy; FLAML budgets 8 s and 60 s", flush=True)
        for seed in SEEDS:
            batch = benchmark_one_dataset(
                name, frame, target_column, seed, output_dir, split_records
            )
            records.extend(batch)
            for record in batch:
                append_jsonl(raw_path, record)
            append_jsonl(split_path, split_records[-1])
        if not args.skip_agent_output_capture:
            print(f"[{name}] capturing actual Report and Visualization agent outputs", flush=True)
            outputs, claims = await collect_agent_outputs(name, frame, target_column)
            agent_outputs.append(outputs)
            claim_rows.extend(claims)
            append_jsonl(agent_outputs_path, outputs)
            if claims:
                pd.DataFrame(claims).to_csv(
                    claim_sheet_path,
                    mode="a",
                    header=claim_sheet_path.stat().st_size == 0,
                    index=False,
                )
        pd.DataFrame(dataset_manifest).to_csv(output_dir / "dataset_manifest.csv", index=False)

    with raw_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    pd.DataFrame(dataset_manifest).to_csv(output_dir / "dataset_manifest.csv", index=False)
    with split_path.open("w", encoding="utf-8") as handle:
        for record in split_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize(records)
    summary.to_csv(output_dir / "summary_mean_sd.csv", index=False)
    flat_rows = []
    for record in records:
        flat_rows.append({
            **{key: value for key, value in record.items() if key != "metrics"},
            **{f"metric_{key}": value for key, value in record.get("metrics", {}).items()},
        })
    pd.DataFrame(flat_rows).to_csv(output_dir / "raw_model_results.csv", index=False)
    if not args.skip_agent_output_capture:
        pd.DataFrame(claim_rows, columns=[
            "dataset", "agent", "claim_number", "agent_source", "agent_status", "claim",
            "computed_evidence", "label_correct_unsupported_wrong",
        ]).to_csv(claim_sheet_path, index=False)
        with agent_outputs_path.open("w", encoding="utf-8") as handle:
            for output in agent_outputs:
                handle.write(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n")

    stress_runs = []
    if not args.skip_large_file_experiments:
        large_root = output_dir / "large_file_inputs"
        synthetic_id = "synthetic_seed_42"
        synthetic_dir = large_root / synthetic_id
        synthetic_dir.mkdir(parents=True, exist_ok=True)
        synthetic_path = synthetic_dir / "data.csv"
        write_synthetic_csv(synthetic_path)
        stress_path = output_dir / "large_file_results.json"
        stress_path.write_text(json.dumps({
            "paired_ollama_condition": ollama_initial.model_available,
            "ollama_model": ollama_initial.model,
            "runs": stress_runs,
            "run_status": "running",
        }, indent=2), encoding="utf-8")
        crop_path = BACKEND / "app/datasets/b7d02382adf34748959849d78c182b64/data.csv"
        stress_runs.append(await run_large_workflow(
            "project_crop_yield_csv",
            crop_path,
            crop_path.parent.name,
            "Yield_tons_per_hectare",
            "Local project CSV; public provenance was not recorded in the source project.",
            ollama_initial.model_available,
        ))
        stress_path.write_text(json.dumps({
            "paired_ollama_condition": ollama_initial.model_available,
            "ollama_model": ollama_initial.model,
            "runs": stress_runs,
            "run_status": "running",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        dataset_store.DATASETS_DIR = large_root
        stress_runs.append(await run_large_workflow(
            "synthetic_seed_42",
            synthetic_path,
            synthetic_id,
            "target",
            "Generated by this script with NumPy default_rng(seed=42); 1,000,000 rows and five columns.",
            ollama_initial.model_available,
        ))
        stress_path.write_text(
            json.dumps({
                "paired_ollama_condition": ollama_initial.model_available,
                "ollama_model": ollama_initial.model,
                "runs": stress_runs,
                "run_status": "complete",
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    optimizer_rows = [
        diagnostic
        for record in records
        for diagnostic in record.get("fit_diagnostics", [])
    ]
    pd.DataFrame(optimizer_rows).to_csv(output_dir / "optimizer_diagnostics.csv", index=False)
    optimizer_summary = {}
    for dataset_name in DATASET_TARGETS:
        dataset_rows = [row for row in optimizer_rows if row["dataset"] == dataset_name]
        failed_rows = [row for row in dataset_rows if row["convergence_status"] == "not_converged"]
        selected_fits = [
            row for row in dataset_rows
            if row["phase"] == "outer_train_final_fit" and row["selected_by_validation"]
        ]
        optimizer_summary[dataset_name] = {
            "fit_count": len(dataset_rows),
            "not_converged_fit_count": len(failed_rows),
            "selected_model_fit_count": len(selected_fits),
            "selected_model_not_converged_fit_count": sum(
                row["convergence_status"] == "not_converged" for row in selected_fits
            ),
        }

    metadata = {
        "run_status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_started_utc": run_started_utc,
        "run_completed_utc": datetime.now(timezone.utc).isoformat(),
        "starting_commit": git_value("rev-parse", "HEAD"),
        "working_tree_status_at_run": git_value("status", "--short"),
        "seeds": SEEDS,
        "flaml_time_budgets_seconds": FLAML_BUDGETS,
        "flaml_max_iter": "not set; search is bounded by time_budget",
        "flaml_budget_scope": "The configured 8s/60s time_budget applies to AutoML.fit search only; it excludes external preprocessing and the separately timed explicit final refit.",
        "flaml_final_fit": "Automatic retraining is disabled and asserted false; the selected estimator wrapper is explicitly fit once on all target-complete outer-training rows using a preprocessor newly fit on those same rows. Outer-test rows are transformed and scored only.",
        "flaml_estimator_pool": ["lgbm", "rf", "extra_tree", "xgboost"],
        "selector_estimator_pool": "Logistic Regression, Random Forest, Gradient Boosting (classification); Linear Regression, Random Forest, Gradient Boosting (regression). Pools intentionally differ.",
        "holdout_protocol": "Five repeated 80/20 group holdouts on unfiltered rows; target-missing rows are excluded separately within each partition after splitting; exact duplicate rows are grouped; one inner 75/25 group holdout within target-complete outer training rows for model selection and FLAML validation.",
        "selector_metric": "weighted F1 for classification; R2 for regression",
        "reported_metrics": "accuracy and weighted F1 for classification; R2, MAE, and RMSE for regression",
        "flaml_preprocessing": "Search preprocessing is fit on inner-training rows only and transforms validation rows. After search, new feature screening and preprocessing are fit on all target-complete outer-training rows for one explicit final refit; test rows are transformed only.",
        "full_data_decisions": "Dataset columns, target names, and benchmark task families are predeclared. Exact duplicate groups are identified by hashing full original rows, including target values, only to keep identical rows in one split; these hashes are not model features or selection criteria. The application computes full-file descriptive profiles and advisory target suggestions from a prefix capped at 50,000 rows; these are not used to select benchmark models or evaluation rows.",
        "logistic_regression_diagnostics": {
            "fields": ["dataset", "seed", "phase", "iterations_used", "max_iter", "convergence_status", "warnings", "selected_by_validation"],
            "summary_by_dataset": optimizer_summary,
            "source_file": "optimizer_diagnostics.csv",
        },
        "agent_output_capture_enabled": not args.skip_agent_output_capture,
        "large_file_experiments_enabled": not args.skip_large_file_experiments,
        "ollama_model": ollama_initial.model,
        "ollama_base_url": ollama_client.base_url,
        "ollama_available_for_large_runs": ollama_initial.model_available,
        "versions": {
            name: package_version(package)
            for name, package in {
                "python": "python",
                "flaml": "flaml",
                "scikit_learn": "scikit-learn",
                "scipy": "scipy",
                "pandas": "pandas",
                "numpy": "numpy",
                "psutil": "psutil",
                "langgraph": "langgraph",
                "matplotlib": "matplotlib",
            }.items()
        },
        "hardware": hardware,
        "runtime_note": "All benchmark methods were run sequentially in this process on the recorded host. FLAML search and explicit final-refit times are separate; total runtime includes both. Backend RSS excludes the separate Ollama process and GPU/VRAM.",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Completed camera-ready experiment run: {output_dir}", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"Agent claim rows for author review: {len(claim_rows)}", flush=True)
    print(json.dumps(stress_runs, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled five-seed ATIS camera-ready experiments.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "revision/results" / f"run_{datetime.now():%Y%m%d_%H%M%S}",
    )
    parser.add_argument(
        "--skip-agent-output-capture",
        action="store_true",
        help="Skip the separate LLM Report/Visualization output capture.",
    )
    parser.add_argument(
        "--skip-large-file-experiments",
        action="store_true",
        help="Skip the two large-file workflow experiments.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
