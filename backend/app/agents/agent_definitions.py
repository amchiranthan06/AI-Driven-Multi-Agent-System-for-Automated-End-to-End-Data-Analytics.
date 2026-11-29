from __future__ import annotations

import logging
from typing import Any

from app.agents.base import BaseAgent, previous_outputs
from app.agents.state import AgentResult, AnalyticsState
from app.data_pipeline import clean_dataframe, load_dataframe, summarize_dataframe
from app.dataset_store import load_training_sample
from app.ml_pipeline import can_train_models, train_and_evaluate

logger = logging.getLogger(__name__)


def _format_bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines if line)


def _section(title: str, lines: list[str]) -> str:
    """Format a named section with indented bullet points."""
    body = "\n".join(f"  • {line}" for line in lines if line)
    return f"▸ {title}\n{body}"


def _build_chart_explanations(
    charts: list,
    task_type: str,
    target: str,
    metadata: dict,
) -> list[str]:
    """
    Given the list of ChartArtifact dicts that were actually generated,
    return a list of explanation strings — one per chart — that say what
    the chart shows and what to look for.
    """
    if not charts:
        return ["No charts were generated for this dataset."]

    explanations = []
    for i, chart in enumerate(charts, 1):
        title = chart.get("title", "")
        caption = chart.get("caption", "")

        # Match known chart types by title keywords and produce targeted guidance
        t = title.lower()

        if "missing" in t:
            explanation = (
                f"Chart {i} — {title}: "
                "Bars show how many cells are null per column. "
                "Columns on the right have the most missing data. "
                "Look for columns where missingness exceeds 20–30% — "
                "those may need dropping or careful imputation."
            )

        elif "target distribution" in t or ("distribution" in t and target and target.lower() in t):
            if task_type == "classification":
                explanation = (
                    f"Chart {i} — {title}: "
                    "Shows how many samples belong to each class of the target. "
                    "Unequal bar lengths mean class imbalance — if one class dominates, "
                    "the model may learn to predict only that class and still score high accuracy. "
                    "Consider SMOTE or class-weight adjustment if imbalance is severe."
                )
            else:
                explanation = (
                    f"Chart {i} — {title}: "
                    "Shows how the continuous target variable is distributed. "
                    "Look for skewness — a long right or left tail may benefit from "
                    "a log transform before regression. "
                    "Multiple peaks suggest the data contains distinct sub-populations."
                )

        elif "box" in t or ("by " in t and target and target.lower() in t):
            col = title.split(" by ")[0] if " by " in title else title
            explanation = (
                f"Chart {i} — {title}: "
                f"Each box shows the spread of '{col}' for one class of '{target}'. "
                f"Boxes that don't overlap indicate '{col}' is a strong discriminator between classes. "
                "Outliers (dots beyond the whiskers) may indicate measurement errors or rare events. "
                "Wide boxes mean high variance within that class."
            )

        elif "vs " in t and target and target.lower() in t:
            parts = title.split(" vs ")
            feat = parts[1] if len(parts) > 1 else title
            explanation = (
                f"Chart {i} — {title}: "
                f"Scatter plot of target '{target}' against feature '{feat}'. "
                "A clear upward or downward trend shows a linear relationship the model can exploit. "
                "A random cloud means little direct linear relationship — "
                "but non-linear models may still find a pattern."
            )

        elif "correlation" in t or "heatmap" in t:
            explanation = (
                f"Chart {i} — {title}: "
                "Colour intensity shows how strongly each pair of numeric columns moves together. "
                "Dark red = strong positive correlation, dark blue = strong negative. "
                "Pairs with high correlation (|r| > 0.8) may cause multicollinearity — "
                "consider removing one from each pair. "
                "The column most correlated with the target is the most predictive feature."
            )

        elif "over time" in t or "time" in t:
            col = title.replace(" over time", "")
            explanation = (
                f"Chart {i} — {title}: "
                f"Line chart of '{col}' plotted chronologically. "
                "Look for trends (overall rise or fall), seasonality (repeating peaks), "
                "and sudden breaks that may indicate data collection issues. "
                "A strong trend means the model may need time-aware features."
            )

        elif "model comparison" in t or "classification model" in t or "regression model" in t:
            if task_type == "classification":
                explanation = (
                    f"Chart {i} — {title}: "
                    "Grouped bars compare every trained model on accuracy, precision, recall, and F1. "
                    "The tallest F1 bar is the best-balanced model. "
                    "If accuracy is high but F1 is low, the model struggles with minority classes. "
                    "A model with high precision but low recall is conservative — it misses positives."
                )
            else:
                explanation = (
                    f"Chart {i} — {title}: "
                    "Bars compare R², RMSE, and MAE across all trained regressors. "
                    "Higher R² and lower RMSE/MAE is better. "
                    "If models score similarly, prefer the simpler one (e.g. Linear Regression) "
                    "for easier interpretation and deployment."
                )

        elif "distribution of" in t:
            col = title.replace("Distribution of ", "").replace("distribution of ", "")
            explanation = (
                f"Chart {i} — {title}: "
                f"Histogram of '{col}' showing how values are spread. "
                "A bell shape is normal; a long tail means skew. "
                "Skewed features often benefit from log or square-root transformation before modeling. "
                "Gaps or spikes may indicate data entry patterns worth investigating."
            )

        elif "by " in t:
            parts = title.split(" by ")
            metric = parts[0] if parts else title
            cat = parts[1] if len(parts) > 1 else ""
            explanation = (
                f"Chart {i} — {title}: "
                f"Shows total '{metric}' aggregated by each category of '{cat}'. "
                "The longest bar is the dominant category. "
                "Large gaps between categories suggest this feature is highly informative for the model."
            )

        elif "vs " in t:
            parts = title.split(" vs ")
            y_col = parts[0] if parts else title
            x_col = parts[1] if len(parts) > 1 else ""
            explanation = (
                f"Chart {i} — {title}: "
                f"Scatter of '{y_col}' against '{x_col}'. "
                "A tight diagonal cluster indicates a strong relationship between these features. "
                "Outlier points far from the main cluster may be data quality issues."
            )

        else:
            # Generic fallback using the caption already in the artifact
            explanation = f"Chart {i} — {title}: {caption}" if caption else f"Chart {i} — {title}."

        explanations.append(explanation)

    return explanations


class DataPreprocessingAgent(BaseAgent):
    name = "data_preprocessing"
    title = "Data Preprocessing Agent"
    system_prompt = ""

    async def run(self, state: AnalyticsState) -> AgentResult:
        if state.get("dataset_path") and state.get("metadata"):
            metadata = state["metadata"]
            sample_df = load_training_sample(state["dataset_path"])
            cleaned, cleaning_summary = clean_dataframe(sample_df)
            metadata["cleaning_summary"] = cleaning_summary
            metadata["training_sample_duplicate_rows"] = cleaning_summary["duplicate_rows"]
            metadata["cleaned_row_count"] = int(metadata.get("row_count", len(cleaned)))
            metadata["training_sample_csv"] = cleaned.to_csv(index=False)
            metadata["cleaned_dataset_preview"] = cleaned.head(20).to_csv(index=False)
            metadata["cleaned_dtypes"] = {column: str(dtype) for column, dtype in cleaned.dtypes.items()}

            # --- Overview section ---
            overview = [
                f"{metadata['row_count']:,} rows × {metadata['column_count']} columns",
                f"Training sample capped at {len(cleaned):,} rows to protect local memory",
            ]
            overview.append("Exact duplicate records are retained and kept in one split during model evaluation")

            # --- Column types section ---
            num_cols = metadata["numeric_columns"][:8]
            cat_cols = metadata["categorical_columns"][:8]
            col_lines = []
            if num_cols:
                col_lines.append(f"Numeric ({len(metadata['numeric_columns'])}): {', '.join(num_cols)}"
                                  + (" …" if len(metadata["numeric_columns"]) > 8 else ""))
            if cat_cols:
                col_lines.append(f"Categorical ({len(metadata['categorical_columns'])}): {', '.join(cat_cols)}"
                                  + (" …" if len(metadata["categorical_columns"]) > 8 else ""))

            # --- Numeric stats section ---
            stats_lines = []
            for col, stats in list(metadata.get("numeric_stats", {}).items())[:5]:
                stats_lines.append(
                    f"{col}: min={stats.get('min', 0):.2f}  max={stats.get('max', 0):.2f}  mean={stats.get('mean', 0):.2f}"
                )

            # --- Missing values section ---
            missing_lines = []
            if metadata.get("missing_by_column"):
                worst = sorted(metadata["missing_by_column"].items(), key=lambda item: item[1], reverse=True)[:6]
                for col, count in worst:
                    pct = count / metadata["row_count"] * 100 if metadata["row_count"] else 0
                    missing_lines.append(f"{col}: {count:,} missing ({pct:.1f}%)")
                missing_lines.append("Imputation deferred to each training split (prevents data leakage)")
            else:
                missing_lines.append("No missing values detected — dataset is complete")

            # --- Target suggestions section ---
            targets = metadata.get("target_suggestions", [])
            target_lines = [f"Suggested targets: {', '.join(targets) if targets else 'none identified'}"]

            sections = [
                _section("Overview", overview),
                _section("Column Types", col_lines) if col_lines else "",
                _section("Numeric Stats (sample)", stats_lines) if stats_lines else "",
                _section("Missing Values", missing_lines),
                _section("Target Column Suggestions", target_lines),
            ]
            output = "\n\n".join(s for s in sections if s)
            return {"agent": self.name, "title": self.title, "status": "complete", "output": output}

        csv_text = state.get("dataset_preview", "").strip()
        if not csv_text:
            return {"agent": self.name, "title": self.title, "status": "error", "output": "- No CSV data was uploaded."}

        df = load_dataframe(csv_text)
        metadata = summarize_dataframe(df)
        state["metadata"] = metadata
        cleaned, cleaning_summary = clean_dataframe(df)
        state.setdefault("metadata", {})["cleaning_summary"] = cleaning_summary
        state["metadata"]["training_sample_duplicate_rows"] = cleaning_summary["duplicate_rows"]
        state["metadata"]["cleaned_row_count"] = int(len(cleaned))
        state["metadata"]["cleaned_dataset_csv"] = cleaned.to_csv(index=False)
        state["metadata"]["cleaned_dataset_preview"] = cleaned.head(20).to_csv(index=False)
        state["metadata"]["cleaned_dtypes"] = {column: str(dtype) for column, dtype in cleaned.dtypes.items()}

        overview = [
            f"{metadata['row_count']:,} rows × {metadata['column_count']} columns",
            f"Duplicate rows detected: {metadata['duplicate_rows']:,}",
        ]
        overview.append("Exact duplicate records are retained and kept in one split during model evaluation")

        col_lines = []
        if metadata["numeric_columns"]:
            col_lines.append(f"Numeric ({len(metadata['numeric_columns'])}): {', '.join(metadata['numeric_columns'][:8])}"
                              + (" …" if len(metadata["numeric_columns"]) > 8 else ""))
        if metadata["categorical_columns"]:
            col_lines.append(f"Categorical ({len(metadata['categorical_columns'])}): {', '.join(metadata['categorical_columns'][:8])}"
                              + (" …" if len(metadata["categorical_columns"]) > 8 else ""))

        pattern_lines = metadata.get("pattern_notes", [])[:4]

        missing_lines = []
        if metadata["missing_by_column"]:
            for col, count in sorted(metadata["missing_by_column"].items(), key=lambda x: x[1], reverse=True)[:6]:
                pct = count / metadata["row_count"] * 100 if metadata["row_count"] else 0
                missing_lines.append(f"{col}: {count:,} missing ({pct:.1f}%)")
            missing_lines.append(f"Total missing cells: {cleaning_summary['remaining_missing']:,} — imputation deferred to training splits")
        else:
            missing_lines.append("No missing values — dataset is complete")

        targets = metadata.get("target_suggestions", [])
        target_lines = [f"Suggested targets: {', '.join(targets) if targets else 'none identified'}"]

        sections = [
            _section("Overview", overview),
            _section("Column Types", col_lines) if col_lines else "",
            _section("Patterns Detected", pattern_lines) if pattern_lines else "",
            _section("Missing Values", missing_lines),
            _section("Target Column Suggestions", target_lines),
        ]
        output = "\n\n".join(s for s in sections if s)
        return {"agent": self.name, "title": self.title, "status": "complete", "output": output}

    def build_prompt(self, state: AnalyticsState) -> str:
        raise NotImplementedError

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        return reason


class ModelTrainingAgent(BaseAgent):
    name = "model_training"
    title = "Model Selection and Training Agent"
    system_prompt = ""

    async def run(self, state: AnalyticsState) -> AgentResult:
        metadata = state.setdefault("metadata", {})
        cleaned_csv = metadata.get("training_sample_csv") or metadata.get("cleaned_dataset_csv") or state.get("dataset_preview", "")
        df = load_dataframe(cleaned_csv)

        target_column = state.get("target_column") or metadata.get("target_column")
        if not target_column:
            return {
                "agent": self.name,
                "title": self.title,
                "status": "waiting",
                "output": _section("Status", [
                    "No target column was selected — training is paused",
                    f"Suggested target columns: {', '.join(metadata.get('target_suggestions', [])) or 'none identified'}",
                    "Choose the prediction target before model selection starts",
                ]),
            }

        metadata["target_column"] = target_column

        if not can_train_models():
            summary = {
                "task_type": "unknown",
                "best_model": "Pending scikit-learn install",
                "best_metric": "n/a",
                "target_column": target_column,
                "candidates": [],
                "metrics_table": [],
            }
            state["model_summary"] = summary
            return {"agent": self.name, "title": self.title, "status": "fallback",
                    "output": _section("Status", [
                        f"Target: {target_column}  |  Task type: unavailable",
                        "scikit-learn not installed — training skipped",
                    ])}

        outcome = train_and_evaluate(df, target_column)
        metadata["task_type"] = outcome.task_type
        state["model_summary"] = {
            "task_type": outcome.task_type,
            "best_model": outcome.best_model,
            "best_metric": outcome.best_metric,
            "target_column": outcome.target_column,
            "candidates": outcome.candidates,
            "metrics_table": outcome.metrics_table,
            "dropped_features": outcome.dropped_features,
        }

        # --- Setup section ---
        n_rows = len(df.dropna(subset=[target_column]))
        train_n = int(n_rows * 0.75 * 0.75)
        val_n = int(n_rows * 0.75 * 0.25)
        test_n = n_rows - int(n_rows * 0.75)
        setup = [
            f"Target: {outcome.target_column}  |  Task type: {outcome.task_type}",
            f"Training rows: ~{train_n:,}  |  Validation: ~{val_n:,}  |  Test (held-out): ~{test_n:,}",
        ]
        if outcome.dropped_features:
            setup.append(f"Excluded non-predictive features: {', '.join(outcome.dropped_features)}")
        else:
            setup.append("No features excluded — all columns used for training")

        # --- Candidate scores section ---
        metric_label = "F1" if outcome.task_type == "classification" else "R²"
        candidate_lines = []
        for item in outcome.candidates:
            score = item.get("validation_score")
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
            best_marker = " ← selected" if item["model"] == outcome.best_model else ""
            candidate_lines.append(f"{item['model']}: validation {metric_label} = {score_str}{best_marker}")

        sections = [
            _section("Training Setup", setup),
            _section(f"Candidate Models (validation {metric_label})", candidate_lines),
        ]
        return {"agent": self.name, "title": self.title, "status": "complete",
                "output": "\n\n".join(sections)}

    def build_prompt(self, state: AnalyticsState) -> str:
        raise NotImplementedError

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        return reason


class ModelEvaluationAgent(BaseAgent):
    name = "model_evaluation"
    title = "Model Evaluation Agent"
    system_prompt = ""

    async def run(self, state: AnalyticsState) -> AgentResult:
        summary = state.get("model_summary", {})
        if not summary:
            return {"agent": self.name, "title": self.title, "status": "waiting",
                    "output": _section("Status", ["Waiting for model training to complete"])}

        metrics_table = summary.get("metrics_table", [])
        if not metrics_table:
            return {"agent": self.name, "title": self.title, "status": "fallback",
                    "output": _section("Status", [
                        f"Target: {summary.get('target_column', 'unknown')}",
                        "Metrics will populate once scikit-learn training is available",
                    ])}

        task_type = summary.get("task_type")
        best_model = summary.get("best_model")

        # --- Best model section ---
        best_row = next((row for row in metrics_table if row["model"] == best_model), metrics_table[0])
        best_lines = [f"Winner: {best_model}"]
        if task_type == "classification":
            best_lines += [
                f"Accuracy : {best_row.get('accuracy', 0):.4f}",
                f"Precision: {best_row.get('precision', 0):.4f}",
                f"Recall   : {best_row.get('recall', 0):.4f}",
                f"F1 Score : {best_row.get('f1', 0):.4f}",
            ]
            if "roc_auc" in best_row:
                best_lines.append(f"ROC-AUC  : {best_row['roc_auc']:.4f}")
        else:
            best_lines += [
                f"R²   : {best_row.get('r2', 0):.4f}",
                f"MAE  : {best_row.get('mae', 0):.4f}",
                f"RMSE : {best_row.get('rmse', 0):.4f}",
            ]

        # --- All candidates comparison ---
        compare_lines = []
        if task_type == "classification":
            compare_lines.append("Model                          | Accuracy | Precision | Recall |   F1")
            compare_lines.append("─" * 68)
            for row in sorted(metrics_table, key=lambda r: r.get("f1", 0), reverse=True):
                marker = " ✓" if row["model"] == best_model else "  "
                compare_lines.append(
                    f"{row['model']:<30}{marker} | "
                    f"{row.get('accuracy', 0):.3f}    | "
                    f"{row.get('precision', 0):.3f}     | "
                    f"{row.get('recall', 0):.3f}  | "
                    f"{row.get('f1', 0):.3f}"
                )
        else:
            compare_lines.append("Model                          |    R²   |   MAE   |  RMSE")
            compare_lines.append("─" * 56)
            for row in sorted(metrics_table, key=lambda r: r.get("r2", 0), reverse=True):
                marker = " ✓" if row["model"] == best_model else "  "
                compare_lines.append(
                    f"{row['model']:<30}{marker} | "
                    f"{row.get('r2', 0):.4f} | "
                    f"{row.get('mae', 0):.4f} | "
                    f"{row.get('rmse', 0):.4f}"
                )

        # --- Interpretation ---
        interp_lines = []
        if task_type == "classification":
            f1 = best_row.get("f1", 0)
            if f1 >= 0.90:
                interp_lines.append(f"F1 of {f1:.3f} is strong — model generalises well to unseen data")
            elif f1 >= 0.75:
                interp_lines.append(f"F1 of {f1:.3f} is reasonable — review per-class recall before deploying")
            else:
                interp_lines.append(f"F1 of {f1:.3f} is modest — consider class imbalance handling or feature engineering")
            prec = best_row.get("precision", 0)
            rec = best_row.get("recall", 0)
            if abs(prec - rec) > 0.1:
                interp_lines.append(f"Precision ({prec:.3f}) vs Recall ({rec:.3f}) gap suggests a threshold tuning opportunity")
        else:
            r2 = best_row.get("r2", 0)
            if r2 >= 0.85:
                interp_lines.append(f"R² of {r2:.3f} indicates the model explains most variance in {summary.get('target_column', 'the target')}")
            elif r2 >= 0.60:
                interp_lines.append(f"R² of {r2:.3f} is moderate — additional feature engineering may improve it")
            else:
                interp_lines.append(f"R² of {r2:.3f} is low — the target may have high noise or need non-linear features")

        sections = [
            _section("Best Model on Held-Out Test Set", best_lines),
            _section("All Candidates Comparison", compare_lines),
            _section("Interpretation", interp_lines) if interp_lines else "",
        ]
        return {"agent": self.name, "title": self.title, "status": "complete",
                "output": "\n\n".join(s for s in sections if s)}

    def build_prompt(self, state: AnalyticsState) -> str:
        raise NotImplementedError

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        return reason


class VisualizationAgent(BaseAgent):
    name = "visualization"
    title = "Visualization Agent"
    system_prompt = (
        "You are a data visualization advisor. Given the dataset schema and model results, "
        "recommend specific, named chart types for the actual columns present. "
        "Be concrete — name the columns, chart types, and what insight each reveals. "
        "Do NOT include metric values, percentages, or model scores. "
        "Format your response as a numbered list of 4 recommendations."
    )

    async def run(self, state: AnalyticsState) -> AgentResult:
        # Generate charts now so we can explain them
        from app.visualization import generate_chart_artifacts
        charts = await generate_chart_artifacts(state)
        state["charts"] = charts

        metadata = state.get("metadata", {})
        model_summary = state.get("model_summary", {})
        task_type = model_summary.get("task_type", "")
        target = model_summary.get("target_column") or state.get("target_column", "")

        # Build per-chart explanations from what was actually generated
        chart_explanations = _build_chart_explanations(charts, task_type, target, metadata)

        # Try LLM for forward-looking recommendations on top
        llm_status = await self.llm.status()
        if llm_status.model_available:
            prompt = self.build_prompt(state)
            output, diagnostics = await self.llm.generate_with_diagnostics(
                prompt=prompt,
                system=self.system_prompt,
                require_final_marker=False,
            )
            if output:
                state.setdefault("agent_sources", {})[self.name] = "ollama_recommendations"
                full_output = output
                if chart_explanations:
                    full_output += "\n\n" + _section("Charts Generated", chart_explanations)
                return {"agent": self.name, "title": self.title, "status": "complete", "output": full_output}
            logger.warning("VisualizationAgent LLM suppressed: %s", diagnostics.get("failure_reason"))

        # Deterministic fallback
        state.setdefault("agent_sources", {})[self.name] = "deterministic_recommendations"
        recs = self._deterministic_recommendations(state)
        if chart_explanations:
            recs += "\n\n" + _section("Charts Generated", chart_explanations)
        return {
            "agent": self.name,
            "title": self.title,
            "status": "complete",
            "output": recs,
        }

    def _deterministic_recommendations(self, state: AnalyticsState) -> str:
        model_summary = state.get("model_summary", {})
        metadata = state.get("metadata", {})
        task_type = model_summary.get("task_type")
        target = model_summary.get("target_column") or state.get("target_column", "")
        num_cols = metadata.get("numeric_columns", [])[:5]
        cat_cols = metadata.get("categorical_columns", [])[:3]
        missing = metadata.get("missing_by_column", {})

        recs = []
        if missing:
            recs.append(f"1. Bar chart of missing-value counts per column — reveals which features need imputation attention")
        if target:
            recs.append(f"{'2' if missing else '1'}. Distribution chart of '{target}' — shows class balance (classification) or value spread (regression)")
        if num_cols and target:
            feat = next((c for c in num_cols if c != target), num_cols[0] if num_cols else None)
            if feat:
                chart = "box plot" if task_type == "classification" else "scatter plot"
                recs.append(f"{len(recs)+1}. {chart.capitalize()} of '{feat}' grouped by '{target}' — exposes feature-target relationship")
        if len(num_cols) >= 3:
            recs.append(f"{len(recs)+1}. Correlation heatmap of numeric columns ({', '.join(num_cols[:4])}) — identifies multicollinearity")
        if model_summary.get("metrics_table"):
            recs.append(f"{len(recs)+1}. Grouped bar chart comparing all candidate models by {'F1 and accuracy' if task_type == 'classification' else 'R² and RMSE'}")

        if not recs:
            quality_chart = (
                "confusion matrix and per-class F1"
                if task_type == "classification"
                else "actual-vs-predicted scatter and residuals plot"
                if task_type == "regression"
                else "task-appropriate prediction-quality charts"
            )
            recs = [
                "1. Missing-values bar chart by column",
                "2. Target column distribution",
                "3. Key feature distributions",
                f"4. Candidate model comparison and {quality_chart}",
            ]

        return "\n".join(recs)

    def build_prompt(self, state: AnalyticsState) -> str:
        model_summary = state.get("model_summary", {})
        metadata = state.get("metadata", {})
        columns = metadata.get("columns", [])
        num_cols = metadata.get("numeric_columns", [])[:8]
        cat_cols = metadata.get("categorical_columns", [])[:5]
        target = model_summary.get("target_column") or state.get("target_column", "not selected")
        task_type = model_summary.get("task_type", "not determined")
        missing = metadata.get("missing_by_column", {})
        candidates = [c["model"] for c in model_summary.get("candidates", [])]

        return (
            f"Dataset has {metadata.get('row_count', '?')} rows and {metadata.get('column_count', '?')} columns.\n"
            f"Target column: {target}\n"
            f"Task type: {task_type}\n"
            f"Numeric columns: {', '.join(num_cols) or 'none'}\n"
            f"Categorical columns: {', '.join(cat_cols) or 'none'}\n"
            f"Columns with missing values: {', '.join(missing.keys()) or 'none'}\n"
            f"Trained models: {', '.join(candidates) or 'none'}\n\n"
            "Give exactly 4 specific chart recommendations. For each: name the chart type, "
            "the exact column names to use, and what the chart will reveal about this dataset."
        )

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        return self._deterministic_recommendations(state)


class InsightAgent(BaseAgent):
    name = "insight"
    title = "Insight Agent"
    system_prompt = ""

    async def run(self, state: AnalyticsState) -> AgentResult:
        state.setdefault("agent_sources", {})[self.name] = "rule_based"
        return self._build_result(state)

    def _build_result(self, state: AnalyticsState) -> AgentResult:
        summary = state.get("model_summary", {})
        metadata = state.get("metadata", {})
        metrics_table = summary.get("metrics_table", [])
        best_model = summary.get("best_model", "not trained")
        best_row = next((row for row in metrics_table if row.get("model") == best_model), {})
        task_type = summary.get("task_type")
        target = summary.get("target_column", state.get("target_column", "not selected"))
        row_count = int(metadata.get("row_count", 0) or 0)
        sample_csv = metadata.get("training_sample_csv", "")
        sample_rows = 0
        class_distribution = []

        if sample_csv:
            sample_df = load_dataframe(sample_csv)
            sample_rows = len(sample_df)
            if task_type == "classification" and target in sample_df.columns:
                counts = sample_df[target].dropna().value_counts()
                if len(counts) > 1:
                    total = counts.sum()
                    for label, count in counts.head(6).items():
                        class_distribution.append(f"{str(label)[:32]}: {count:,} ({count/total*100:.1f}%)")

        # --- Key findings ---
        findings = []
        if task_type == "classification" and best_row:
            f1 = best_row.get("f1", 0)
            acc = best_row.get("accuracy", 0)
            findings.append(f"Best model '{best_model}' achieved F1={f1:.3f} and accuracy={acc:.3f} on the held-out test set")
            if best_row.get("precision", 0) < best_row.get("recall", 0) - 0.05:
                findings.append(f"Model leans toward higher recall ({best_row['recall']:.3f}) than precision ({best_row['precision']:.3f}) — useful when false negatives are costly")
            elif best_row.get("recall", 0) < best_row.get("precision", 0) - 0.05:
                findings.append(f"Model leans toward higher precision ({best_row['precision']:.3f}) — useful when false positives are costly")
        elif task_type == "regression" and best_row:
            r2 = best_row.get("r2", 0)
            mae = best_row.get("mae", 0)
            rmse = best_row.get("rmse", 0)
            findings.append(f"Best model '{best_model}' explains {r2*100:.1f}% of target variance (R²={r2:.3f})")
            if rmse > 0 and mae > 0:
                ratio = rmse / mae
                if ratio > 1.5:
                    findings.append(f"RMSE/MAE ratio of {ratio:.2f} suggests a few large errors — consider outlier treatment")
                else:
                    findings.append(f"RMSE ({rmse:.3f}) and MAE ({mae:.3f}) are close, indicating errors are consistently distributed")

        # --- Candidate ranking ---
        candidates = summary.get("candidates", [])
        candidate_scores = [c for c in candidates if isinstance(c.get("validation_score"), (int, float))]
        ranking_lines = []
        if candidate_scores:
            ranked = sorted(candidate_scores, key=lambda c: c["validation_score"], reverse=True)
            metric_label = "validation F1" if task_type == "classification" else "validation R²"
            for i, item in enumerate(ranked, 1):
                marker = " (selected)" if item["model"] == best_model else ""
                ranking_lines.append(f"#{i} {item['model']}: {item['validation_score']:.4f}{marker}")

        # --- Data quality ---
        quality_lines = []
        missing = metadata.get("missing_by_column", {})
        if missing:
            for col, count in sorted(missing.items(), key=lambda x: x[1], reverse=True)[:4]:
                pct = (count / row_count * 100) if row_count else 0
                quality_lines.append(f"{col}: {count:,} missing ({pct:.1f}% of rows)")
        else:
            quality_lines.append("No missing values — dataset is complete")
        dropped = summary.get("dropped_features", [])
        if dropped:
            quality_lines.append(f"Excluded features (ID-like or constant): {', '.join(dropped)}")
        if sample_rows and row_count:
            quality_lines.append(f"Model trained on {sample_rows:,} of {row_count:,} total rows ({sample_rows/row_count*100:.0f}%)")

        # --- Class distribution ---
        # --- Next steps ---
        if task_type == "classification":
            next_steps = [
                "Review the confusion matrix to identify which classes are most often misclassified",
                "Compare model performance against a dummy baseline (e.g., always-predict-majority)",
                "If class imbalance is present, evaluate SMOTE or class-weight adjustment",
            ]
        elif task_type == "regression":
            next_steps = [
                "Plot residuals vs predicted values to check for heteroscedasticity",
                "Compare MAE/RMSE against the target variable's standard deviation as a baseline",
                "Investigate the largest-error samples for outlier patterns",
            ]
        else:
            next_steps = [
                "Confirm the target column and re-run the full pipeline",
                "Inspect the evaluation charts for patterns before interpreting results",
            ]

        sections = [
            _section("Key Findings", findings) if findings else "",
            _section(f"Model Ranking ({metric_label if candidate_scores else 'validation'})", ranking_lines) if ranking_lines else "",
            _section("Data Quality", quality_lines),
            _section("Target Class Distribution", class_distribution) if class_distribution else "",
            _section("Recommended Next Steps", next_steps),
        ]
        output = "\n\n".join(s for s in sections if s)

        return {
            "agent": self.name,
            "title": self.title,
            "status": "complete",
            "output": output,
        }

    def build_prompt(self, state: AnalyticsState) -> str:
        return "Summarize verified model metrics and dataset-quality facts from the shared workflow state."

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        return self._build_result(state)["output"]


class ReportAgent(BaseAgent):
    name = "report"
    title = "Report Agent"
    system_prompt = (
        "You are a senior data science report writer producing an executive analytics report. "
        "Write in clear, professional prose. Use the exact numbers and model names from the provided context. "
        "Do not invent facts. Structure your report with these four sections:\n"
        "1. Dataset Overview\n"
        "2. Model Performance\n"
        "3. Key Insights\n"
        "4. Recommended Next Actions\n"
        "Each section should be 2-4 sentences. Be specific and factual."
    )

    async def run(self, state: AnalyticsState) -> AgentResult:
        llm_status = await self.llm.status()
        if not llm_status.model_available:
            state.setdefault("agent_sources", {})[self.name] = "deterministic_fallback"
            return {
                "agent": self.name,
                "title": self.title,
                "status": "fallback",
                "output": self.fallback(state, llm_status.detail),
            }

        prompt = self.build_prompt(state)
        output, diagnostics = await self.llm.generate_with_diagnostics(
            prompt=prompt,
            system=self.system_prompt,
            require_final_marker=False,
        )
        result_status = "complete" if output else "fallback"
        state.setdefault("agent_sources", {})[self.name] = "ollama" if output else "deterministic_fallback"
        if not output:
            logger.warning(
                "Suppressed %s response: %s (done_reason=%s, response_chars=%s)",
                self.name,
                diagnostics.get("failure_reason", "unknown"),
                diagnostics.get("done_reason", "unknown"),
                diagnostics.get("response_chars", 0),
            )
        return {
            "agent": self.name,
            "title": self.title,
            "status": result_status,
            "output": output or self.fallback(state, "The model response was empty or truncated."),
        }

    def build_prompt(self, state: AnalyticsState) -> str:
        summary = state.get("model_summary", {})
        metadata = state.get("metadata", {})
        metrics_table = summary.get("metrics_table", [])
        best_model = summary.get("best_model", "not trained")
        task_type = summary.get("task_type", "unknown")
        target = summary.get("target_column", state.get("target_column", "not selected"))
        row_count = metadata.get("row_count", "?")
        col_count = metadata.get("column_count", "?")

        # Build a structured facts block so the LLM doesn't hallucinate
        facts = [
            f"Dataset: {row_count} rows, {col_count} columns",
            f"Target column: {target}",
            f"Task type: {task_type}",
            f"Best model: {best_model}",
        ]
        best_row = next((r for r in metrics_table if r.get("model") == best_model), {})
        if best_row and task_type == "classification":
            facts += [
                f"Accuracy: {best_row.get('accuracy', 0):.4f}",
                f"F1 Score: {best_row.get('f1', 0):.4f}",
                f"Precision: {best_row.get('precision', 0):.4f}",
                f"Recall: {best_row.get('recall', 0):.4f}",
            ]
            if "roc_auc" in best_row:
                facts.append(f"ROC-AUC: {best_row['roc_auc']:.4f}")
        elif best_row and task_type == "regression":
            facts += [
                f"R²: {best_row.get('r2', 0):.4f}",
                f"MAE: {best_row.get('mae', 0):.4f}",
                f"RMSE: {best_row.get('rmse', 0):.4f}",
            ]

        missing = metadata.get("missing_by_column", {})
        if missing:
            worst = sorted(missing.items(), key=lambda x: x[1], reverse=True)[:3]
            facts.append("Missing values in: " + ", ".join(f"{c} ({n})" for c, n in worst))
        else:
            facts.append("No missing values")

        candidates = summary.get("candidates", [])
        if len(candidates) > 1:
            ranked = sorted([c for c in candidates if isinstance(c.get("validation_score"), (int, float))],
                            key=lambda c: c["validation_score"], reverse=True)
            if ranked:
                facts.append("All candidates: " + ", ".join(f"{c['model']} ({c['validation_score']:.3f})" for c in ranked))

        facts_block = "\n".join(f"- {f}" for f in facts)
        prior = previous_outputs(state, max_chars=3000)

        return (
            f"Analytical question: {state.get('question', 'Full pipeline analysis')}\n\n"
            f"Verified facts from the pipeline:\n{facts_block}\n\n"
            f"Prior agent analysis:\n{prior}\n\n"
            "Write the four-section executive report now. Use only the facts listed above."
        )

    def fallback(self, state: AnalyticsState, reason: str) -> str:
        summary = state.get("model_summary", {})
        metadata = state.get("metadata", {})
        metrics_table = summary.get("metrics_table", [])
        best_model = summary.get("best_model", "not trained yet")
        task_type = summary.get("task_type", "unknown")
        target = summary.get("target_column", state.get("target_column", "not selected"))
        row_count = metadata.get("row_count", "?")
        col_count = metadata.get("column_count", "?")

        lines = []

        lines.append("1. Dataset Overview")
        missing = metadata.get("missing_by_column", {})
        if missing:
            worst = sorted(missing.items(), key=lambda x: x[1], reverse=True)[:2]
            missing_note = "; ".join(f"{c} ({n} missing)" for c, n in worst)
            lines.append(f"The dataset contains {row_count:,} rows and {col_count} columns. "
                         f"Missing values were found in: {missing_note}. "
                         f"The target column is '{target}' ({task_type} task).")
        else:
            lines.append(f"The dataset contains {row_count:,} rows and {col_count} columns with no missing values. "
                         f"The target column is '{target}' ({task_type} task).")

        lines.append("\n2. Model Performance")
        best_row = next((r for r in metrics_table if r.get("model") == best_model), {})
        if best_row and task_type == "classification":
            lines.append(
                f"'{best_model}' was selected as the best model with "
                f"accuracy {best_row.get('accuracy', 0):.3f}, "
                f"F1 {best_row.get('f1', 0):.3f}, "
                f"precision {best_row.get('precision', 0):.3f}, and "
                f"recall {best_row.get('recall', 0):.3f} on the held-out test set."
            )
        elif best_row and task_type == "regression":
            lines.append(
                f"'{best_model}' was selected as the best model with "
                f"R² {best_row.get('r2', 0):.3f}, "
                f"MAE {best_row.get('mae', 0):.3f}, and "
                f"RMSE {best_row.get('rmse', 0):.3f} on the held-out test set."
            )
        else:
            lines.append(f"'{best_model}' was selected. Full metrics are not available for this run.")

        candidates = summary.get("candidates", [])
        ranked = sorted([c for c in candidates if isinstance(c.get("validation_score"), (int, float))],
                        key=lambda c: c["validation_score"], reverse=True)
        if len(ranked) > 1:
            comp = ", ".join(f"{c['model']} ({c['validation_score']:.3f})" for c in ranked)
            lines.append(f"All candidate models were evaluated: {comp}.")

        lines.append("\n3. Key Insights")
        if task_type == "classification" and best_row:
            f1 = best_row.get("f1", 0)
            qual = "strong" if f1 >= 0.9 else "reasonable" if f1 >= 0.75 else "modest"
            lines.append(f"The {qual} F1 score of {f1:.3f} indicates the model generalises {qual}ly to unseen data. "
                         "Review the confusion matrix to understand per-class performance.")
        elif task_type == "regression" and best_row:
            r2 = best_row.get("r2", 0)
            lines.append(f"An R² of {r2:.3f} means the model explains {r2*100:.1f}% of the variance in '{target}'. "
                         "Compare RMSE against the target's standard deviation to gauge practical error magnitude.")
        else:
            lines.append("Detailed interpretation requires reviewing the evaluation charts and metrics table.")

        lines.append("\n4. Recommended Next Actions")
        if task_type == "classification":
            lines.append("Examine per-class recall in the confusion matrix, compare against a majority-class baseline, "
                         "and consider threshold tuning if precision and recall are imbalanced.")
        elif task_type == "regression":
            lines.append("Plot residuals against predicted values to detect heteroscedasticity, "
                         "and compare MAE to the target's standard deviation to assess practical usefulness.")
        else:
            lines.append("Confirm the target column selection and re-run the pipeline for complete evaluation.")

        return "\n".join(lines)


AGENTS = [
    DataPreprocessingAgent(),
    ModelTrainingAgent(),
    ModelEvaluationAgent(),
    VisualizationAgent(),
    InsightAgent(),
    ReportAgent(),
]
