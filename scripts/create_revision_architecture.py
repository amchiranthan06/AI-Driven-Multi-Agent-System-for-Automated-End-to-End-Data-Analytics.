from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "revision"
STAGES = [
    (
        "1",
        "Data Preprocessing Agent",
        "Reads the prepared profile and training sample; records missingness and duplicates. "
        "Missing values and duplicate rows are retained for split-aware handling.",
        "Pandas profile and preprocessing metadata",
        "#1769AA",
    ),
    (
        "2",
        "Model Selection and Training Agent",
        "Requires a user-selected target; infers task from training rows, filters features, "
        "and fits three fixed candidate pipelines. Selects by validation weighted F1 or R-squared.",
        "Selected model, validation scores, and test metrics",
        "#238636",
    ),
    (
        "3",
        "Model Evaluation Agent",
        "Presents the selected model's held-out test metrics computed by the Python pipeline; "
        "it does not use the test set to choose the model.",
        "Accuracy / weighted F1, or R-squared / MAE / RMSE",
        "#C66A12",
    ),
    (
        "4",
        "Visualization Agent",
        "Builds schema-driven Matplotlib charts and evaluation plots. Ollama may add chart "
        "recommendations; generated chart code is a fallback only if no schema-driven chart exists.",
        "Chart artifacts and chart descriptions",
        "#6544A5",
    ),
    (
        "5",
        "Insight Agent",
        "Produces deterministic, rule-based interpretations and recommendations from the "
        "computed profile, model metrics, and candidate rankings; it does not call the LLM.",
        "Rule-based insights and next steps",
        "#C43D69",
    ),
    (
        "6",
        "Report Agent",
        "Combines verified results, charts, and insights into a report. Ollama drafts the "
        "narrative; deterministic text is returned if generation fails.",
        "Final analytics report",
        "#138A9E",
    ),
]


def add_box(ax, x, y, width, height, edge, face, linewidth=1.2, radius=0.025):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    return patch


def build_diagram() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 10.2), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.979, "Implemented Six-Agent Workflow", ha="center", va="top",
            fontsize=17, fontweight="bold", color="#17243A")
    ax.text(0.5, 0.952, "CSV analytics; six fixed sequential LangGraph nodes with shared state",
            ha="center", va="top", fontsize=9.5, color="#536174")

    setup_y, setup_h = 0.865, 0.055
    add_box(ax, 0.08, setup_y, 0.84, setup_h, "#49657A", "#F1F5F8")
    ax.text(0.5, setup_y + setup_h * 0.69, "REQUEST SETUP  |  BEFORE THE GRAPH",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#34495E")
    ax.text(0.5, setup_y + setup_h * 0.30,
            "CSV profile in 100,000-row chunks; target suggestions from a prefix capped at 50,000 rows",
            ha="center", va="center", fontsize=7.7, color="#263445")

    arrow = dict(arrowstyle="-|>", mutation_scale=11, linewidth=1.05, color="#536174")
    ax.add_patch(FancyArrowPatch((0.5, setup_y), (0.5, 0.824), **arrow))

    x, width, height = 0.075, 0.85, 0.105
    start_y, gap = 0.824, 0.016
    for index, (number, title, detail, output, color) in enumerate(STAGES):
        y = start_y - index * (height + gap) - height
        add_box(ax, x, y, width, height, color, "#FFFFFF", linewidth=1.15, radius=0.018)
        add_box(ax, x + 0.012, y + 0.018, 0.058, height - 0.036, color, color, linewidth=0.8, radius=0.014)
        ax.text(x + 0.041, y + height / 2, number, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")
        ax.text(x + 0.087, y + height * 0.76, title, ha="left", va="center",
                fontsize=9.1, fontweight="bold", color="#17243A")
        detail_lines = textwrap.fill(detail, width=85)
        ax.text(x + 0.087, y + height * 0.46, detail_lines, ha="left", va="center",
                fontsize=7.2, color="#293648")
        ax.text(x + 0.087, y + height * 0.15, f"Output: {output}", ha="left", va="center",
                fontsize=7.0, color=color, fontweight="medium")
        if index < len(STAGES) - 1:
            next_y = start_y - (index + 1) * (height + gap)
            ax.add_patch(FancyArrowPatch((0.5, y), (0.5, next_y), **arrow))

    last_y = start_y - (len(STAGES) - 1) * (height + gap) - height
    footer_y, footer_h = 0.01, 0.065
    ax.add_patch(FancyArrowPatch((0.5, last_y), (0.5, footer_y + footer_h), **arrow))
    add_box(ax, 0.075, footer_y, 0.85, footer_h, "#49657A", "#F1F5F8")
    ax.text(0.5, footer_y + footer_h * 0.77,
            "AnalyticsState carries outputs between nodes; /stream sends per-node progress events",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#34495E")
    ax.text(0.5, footer_y + footer_h * 0.48,
            "LLM generation retries at most once; deterministic fallbacks remain available",
            ha="center", va="center", fontsize=7.5, color="#263445")
    ax.text(0.5, footer_y + footer_h * 0.20,
            "No checkpoint persistence or conditional graph routing is implemented",
            ha="center", va="center", fontsize=7.2, color="#536174")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.985, bottom=0.018)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"implemented_six_agent_workflow.{suffix}",
                    dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build_diagram()
