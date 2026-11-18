"""Draw a shared-panel figure for Step7_3d final fixed-effect curves.

This script does not refit any model. It only reads the adjusted prediction
grid produced by step7_3d_length_stronger_fe.py and combines the three outcome
curves into one paper-friendly 1x3 panel figure.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
INPUT_GRID = ROOT / "outputs" / "step7_analysis" / "step7_3d_length_stronger_fe" / "adjusted_prediction_grid.csv"
FIGURE_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_3d_length_stronger_fe" / "figures"
OUTPUT_FIGURE = FIGURE_ROOT / "strong_adjusted_outcomes_panel.png"
OUTPUT_FIGURE_PDF = FIGURE_ROOT / "strong_adjusted_outcomes_panel.pdf"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

OUTCOMES = [
    ("CPCC", "CPCC", "Adjusted CPCC"),
    ("DetectSuccess", "Detection", "Adjusted Pr(DetectSuccess)"),
    ("CritiqueSuccess", "Strict critique success", "Adjusted Pr(CritiqueSuccess)"),
]
SCOPES = [
    ("content", "content", "#1f77b4", "o"),
    ("reasoning", "reasoning", "#ff7f0e", "s"),
]
def log(message: str) -> None:
    """Append progress to the shared live console log."""

    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def read_grid() -> list[dict[str, Any]]:
    if not INPUT_GRID.exists():
        raise FileNotFoundError(f"Missing adjusted prediction grid: {INPUT_GRID}")
    with INPUT_GRID.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_save_figure(fig: Any, output_path: Path, *, dpi: int = 300) -> None:
    """Save via a temporary file before replacing the target figure."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=output_path.suffix,
        dir=str(output_path.parent),
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def draw_panel(rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    # Keep the figure style close to the original three separate charts and
    # make the typography paper-friendly.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 16.5,
            "axes.labelsize": 15.5,
            "xtick.labelsize": 14.0,
            "ytick.labelsize": 14.0,
            "legend.fontsize": 16.0,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), sharex=True, sharey=False, dpi=180)

    for ax, (outcome, title, ylabel) in zip(axes, OUTCOMES):
        outcome_rows = [row for row in rows if row["outcome"] == outcome]
        for scope, label, color, marker in SCOPES:
            scoped = sorted(
                [row for row in outcome_rows if row["outcome_scope"] == scope],
                key=lambda row: float(row["approx_tokens"]),
            )
            x = [float(row["approx_tokens"]) for row in scoped]
            y = [float(row["predicted"]) for row in scoped]
            lower = [float(row["ci_lower"]) for row in scoped]
            upper = [float(row["ci_upper"]) for row in scoped]
            # Markers are sparse anchors on the continuous fitted curve. They
            # are not the observed within-model quintile bins; those are shown
            # separately on the top reference axis.
            marker_indices = sorted({0, len(x) // 4, len(x) // 2, (3 * len(x)) // 4, len(x) - 1})
            ax.plot(
                x,
                y,
                color=color,
                linewidth=2.8,
                label=label,
                marker=marker,
                markersize=6.4,
                markevery=marker_indices,
            )
            ax.fill_between(x, lower, upper, color=color, alpha=0.14, linewidth=0)

        ax.set_title(title, fontsize=16.5, pad=14)
        ax.set_xscale("log")
        ax.set_xlim(min(x) * 0.92, max(x) * 1.06)
        ax.grid(True, axis="both", alpha=0.22, linewidth=0.8)
        ax.tick_params(axis="both", labelsize=14.0)
        ax.set_ylabel(ylabel, fontsize=15.5, labelpad=7)
        ax.set_xlabel("Reasoning tokens (log scale)", fontsize=15.5, labelpad=8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}".rstrip("0").rstrip(".")))
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=3))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}" if value >= 1 else ""))
        ax.xaxis.set_minor_locator(NullLocator())

    handles = [
        Line2D([0], [0], color=color, linewidth=2.8, marker=marker, markersize=6.4, label=label)
        for _, label, color, marker in SCOPES
    ]
    labels = [label for _, label, _, _ in SCOPES]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=2.0,
        columnspacing=2.4,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.76, wspace=0.30)
    atomic_save_figure(fig, OUTPUT_FIGURE)
    atomic_save_figure(fig, OUTPUT_FIGURE_PDF)
    plt.close(fig)


def main() -> None:
    log("Step7_3d combined panel figure: start")
    rows = read_grid()
    draw_panel(rows)
    log(f"Step7_3d combined panel figure: wrote {OUTPUT_FIGURE}")
    print(f"Wrote {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()
