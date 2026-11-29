from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    ("Dummy baseline", None, "Dummy"),
    ("Proposed selector", None, "Proposed"),
    ("FLAML AutoML", 8, "FLAML 8 s"),
    ("FLAML AutoML", 60, "FLAML 60 s"),
]
COLORS = ["#6B7280", "#167D8D", "#D18A00", "#B64856"]
DATASET_ORDER = ["WDBC", "Wine", "Iris", "Diabetes", "California Housing"]


def format_score(summary: pd.DataFrame, dataset: str, method: str, budget: int | None, metric: str) -> str:
    mask = (summary["dataset"] == dataset) & (summary["method"] == method)
    if budget is None:
        mask &= summary["budget_seconds"].isna()
    else:
        mask &= summary["budget_seconds"] == budget
    row = summary.loc[mask]
    if row.empty:
        return "NOT RUN"
    mean = row.iloc[0].get(f"{metric}_mean")
    sd = row.iloc[0].get(f"{metric}_sd")
    if pd.isna(mean) or pd.isna(sd):
        return "NOT AVAILABLE"
    return f"{mean:.4f} ± {sd:.4f}"


def make_paper_tables(summary: pd.DataFrame, output_dir: Path) -> None:
    primary_lines = [
        "| Dataset | Metric | Dummy baseline | Proposed selector | FLAML (8 s) | FLAML (60 s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    detailed_lines = [
        "| Dataset | Metric | Dummy baseline | Proposed selector | FLAML (8 s) | FLAML (60 s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASET_ORDER:
        primary = "accuracy" if dataset in {"WDBC", "Wine", "Iris"} else "r2"
        primary_lines.append(
            f"| {dataset} | {primary.upper()} | " + " | ".join(
                format_score(summary, dataset, method, budget, primary)
                for method, budget, _ in METHODS
            ) + " |"
        )
        metrics = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"] if primary == "accuracy" else ["r2", "mae", "rmse"]
        for metric in metrics:
            detailed_lines.append(
                f"| {dataset} | {metric} | " + " | ".join(
                    format_score(summary, dataset, method, budget, metric)
                    for method, budget, _ in METHODS
                ) + " |"
            )
    (output_dir / "paper_primary_results_table.md").write_text(
        "\n".join(primary_lines) + "\n\nValues are mean ± sample standard deviation across five seeded holdouts.\n",
        encoding="utf-8",
    )
    (output_dir / "paper_detailed_results_table.md").write_text(
        "\n".join(detailed_lines) + "\n\nValues are mean ± sample standard deviation across five seeded holdouts.\n",
        encoding="utf-8",
    )


def draw_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    datasets: list[str],
    metric: str,
    title: str,
    ylabel: str,
    include_legend: bool = False,
) -> list:
    x = np.arange(len(datasets))
    width = 0.19 if len(datasets) >= 3 else 0.22
    offset = (len(METHODS) - 1) / 2
    handles = []
    for i, ((method, budget, label), color) in enumerate(zip(METHODS, COLORS)):
        means, deviations = [], []
        for dataset in datasets:
            row_mask = (summary["dataset"] == dataset) & (summary["method"] == method)
            row_mask &= summary["budget_seconds"].isna() if budget is None else summary["budget_seconds"] == budget
            row = summary.loc[row_mask]
            means.append(float(row.iloc[0][f"{metric}_mean"]) if not row.empty and pd.notna(row.iloc[0].get(f"{metric}_mean")) else np.nan)
            deviations.append(float(row.iloc[0][f"{metric}_sd"]) if not row.empty and pd.notna(row.iloc[0].get(f"{metric}_sd")) else 0.0)
        bars = ax.bar(
            x + (i - offset) * width,
            means,
            width,
            yerr=deviations,
            capsize=2.5,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            label=label,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
        )
        if not handles:
            handles = [bars]
        else:
            handles.append(bars)
    ax.set_title(title, fontsize=10, loc="left", pad=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_xticks(x, datasets, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#D8DEE6", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return handles


def create_figures(summary_path: Path, output_dir: Path) -> None:
    summary = pd.read_csv(summary_path)
    make_paper_tables(summary, output_dir)
    figure, axes = plt.subplots(2, 3, figsize=(11.2, 6.6), constrained_layout=True)
    draw_panel(
        axes[0, 0], summary, DATASET_ORDER[:3], "accuracy",
        "(a) Classification accuracy", "Accuracy",
    )
    draw_panel(
        axes[0, 1], summary, DATASET_ORDER[:3], "f1_weighted",
        "(b) Weighted F1", "Weighted F1",
    )
    draw_panel(
        axes[0, 2], summary, DATASET_ORDER[3:], "r2",
        "(c) Regression R²", "R²",
    )
    draw_panel(
        axes[1, 0], summary, DATASET_ORDER[3:], "mae",
        "(d) Regression MAE", "MAE",
    )
    draw_panel(
        axes[1, 1], summary, DATASET_ORDER[3:], "rmse",
        "(e) Regression RMSE", "RMSE",
    )
    axes[1, 2].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(handles, labels, loc="center left", frameon=False, fontsize=9, title="Method", title_fontsize=9)
    axes[1, 2].text(
        0.02,
        0.25,
        "Error bars show sample standard deviation across five seeded holdouts.\n"
        "Each panel has its own metric scale.\n"
        "The two FLAML columns are separate searches with 8 s and 60 s budgets.",
        transform=axes[1, 2].transAxes,
        fontsize=8,
        va="top",
        wrap=True,
    )
    figure.suptitle("Predictive performance across repeated seeded holdouts", fontsize=13, y=1.02)
    for extension in ("png", "pdf", "svg"):
        target = output_dir / f"predictive_performance_errorbars.{extension}"
        figure.savefig(target, dpi=350, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create paper tables and error-bar figures from new raw results.")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    create_figures(run_dir / "summary_mean_sd.csv", run_dir)
    print(f"Wrote mean±SD tables and error-bar figures under {run_dir}")


if __name__ == "__main__":
    main()
