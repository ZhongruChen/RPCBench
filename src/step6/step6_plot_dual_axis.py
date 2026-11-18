"""Plot an EMNLP-ready CPCC x EFI dual-axis scatter for the 11 tested models."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Ellipse


ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = ROOT / "outputs" / "step6_metrics" / "overall" / "model_dual_axis_metrics.csv"
OUTPUT_DIR = ROOT / "outputs" / "step6_metrics" / "overall"

LABELS = {
    "gpt-5.5": "GPT-5.5",
    "claude-sonnet-4-6": "Claude-Sonnet-4-6",
    "gemini-3.1-pro-preview": "Gemini-3.1-Pro-Preview",
    "deepseek-v4-pro": "DeepSeek-V4-Pro",
    "deepseek-v4-flash": "DeepSeek-V4-Flash",
    "qwen3.5-plus": "Qwen3.5-Plus",
    "qwen3.5-397b-a17b": "Qwen3.5-397B-A17B",
    "qwen3.5-122b-a10b": "Qwen3.5-122B-A10B",
    "qwen3.5-35b-a3b": "Qwen3.5-35B-A3B",
    "llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
    "llama-3.1-70b-instruct": "Llama-3.1-70B-Instruct",
}

OFFSETS = {
    "qwen3.5-plus": (0.006, 0.010),
    "qwen3.5-397b-a17b": (0.006, -0.010),
    "qwen3.5-122b-a10b": (0.006, 0.000),
    "gpt-5.5": (-0.075, 0.010),
    "deepseek-v4-pro": (-0.090, -0.008),
    "claude-sonnet-4-6": (0.006, -0.018),
    "gemini-3.1-pro-preview": (-0.095, 0.008),
    "qwen3.5-35b-a3b": (0.006, -0.012),
    "deepseek-v4-flash": (-0.110, -0.010),
    "llama-3.1-70b-instruct": (0.010, 0.010),
    "llama-3.1-8b-instruct": (0.010, -0.016),
}

ACCESS_GROUP = {
    "gpt-5.5": "Closed-source",
    "claude-sonnet-4-6": "Closed-source",
    "gemini-3.1-pro-preview": "Closed-source",
    "deepseek-v4-pro": "Closed-source",
    "deepseek-v4-flash": "Closed-source",
    "qwen3.5-plus": "Closed-source",
    "qwen3.5-397b-a17b": "Open-weight",
    "qwen3.5-122b-a10b": "Open-weight",
    "qwen3.5-35b-a3b": "Open-weight",
    "llama-3.1-8b-instruct": "Open-weight",
    "llama-3.1-70b-instruct": "Open-weight",
}

STYLE = {
    "Closed-source": {"marker": "o", "facecolor": "#0072B2", "edgecolor": "#111111"},
    "Open-weight": {"marker": "s", "facecolor": "#D55E00", "edgecolor": "#111111"},
}

INSET_OFFSETS = {
    "qwen3.5-plus": (-0.0190, 0.0115),
    "qwen3.5-397b-a17b": (-0.0175, -0.0180),
    "qwen3.5-122b-a10b": (0.0060, 0.0125),
    "gpt-5.5": (-0.0270, 0.0070),
    "deepseek-v4-pro": (-0.0380, -0.0060),
    "claude-sonnet-4-6": (0.0035, 0.0000),
    "gemini-3.1-pro-preview": (-0.0400, 0.0030),
    "qwen3.5-35b-a3b": (0.0030, -0.0100),
    "deepseek-v4-flash": (0.0030, -0.0060),
}

JITTER = {
    "qwen3.5-plus": (-0.0035, 0.0046),
    "qwen3.5-397b-a17b": (0.0035, -0.0044),
    "qwen3.5-122b-a10b": (0.0000, 0.0000),
}


def load_rows() -> list[dict[str, str]]:
    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def median(values: list[float]) -> float:
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2


def main() -> int:
    rows = load_rows()
    cpcc = [float(row["CPCC"]) for row in rows]
    efi = [float(row["EFI"]) for row in rows]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 12,
        }
    )

    fig, (ax, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(8.2, 3.75),
        dpi=240,
        gridspec_kw={"width_ratios": [1.0, 1.38], "wspace": 0.30},
    )

    def draw_points(
        axis: plt.Axes,
        source_rows: list[dict[str, str]],
        *,
        label_groups: bool,
        jitter: bool = False,
    ) -> None:
        """Draw model points with shape-coded access groups."""
        for group_name, style in STYLE.items():
            group_rows = [row for row in source_rows if ACCESS_GROUP[row["tested_model"]] == group_name]
            axis.scatter(
                [float(row["CPCC"]) + (JITTER.get(row["tested_model"], (0.0, 0.0))[0] if jitter else 0.0) for row in group_rows],
                [float(row["EFI"]) + (JITTER.get(row["tested_model"], (0.0, 0.0))[1] if jitter else 0.0) for row in group_rows],
                s=44,
                marker=style["marker"],
                facecolor=style["facecolor"],
                edgecolor=style["edgecolor"],
                linewidth=0.75,
                alpha=0.94,
                label=group_name if label_groups else None,
            )

    draw_points(ax, rows, label_groups=True, jitter=True)

    cpcc_med = median(cpcc)
    efi_med = median(efi)
    ax.axvline(cpcc_med, color="#777777", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.axhline(efi_med, color="#777777", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(cpcc_med - 0.003, 0.327, "median CPCC", color="#555555", fontsize=11.0, ha="right")
    ax.text(0.087, efi_med + 0.010, "median EFI", color="#555555", fontsize=11.0)

    # Label the two low-end outliers in the full view; the dense top cluster is labeled in the inset.
    for row in rows:
        model = row["tested_model"]
        if not model.startswith("llama"):
            continue
        x = float(row["CPCC"])
        y = float(row["EFI"])
        dx, dy = (0.012, 0.010) if "70b" in model else (0.012, -0.017)
        ax.annotate(
            LABELS.get(model, model),
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=10.5,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": "#666666", "alpha": 0.75},
        )

    ax.set_title("(a) Full range", fontsize=13, pad=5)
    ax.set_xlabel("CPCC")
    ax.set_ylabel("EFI")
    ax.set_xlim(0.075, 0.575)
    ax.set_ylim(0.315, 0.925)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
    zoom_ellipse = Ellipse(
        (0.505, 0.820),
        width=0.118,
        height=0.185,
        fill=False,
        edgecolor="#111111",
        linewidth=1.05,
        linestyle="-",
        alpha=0.92,
        zorder=3,
    )
    ax.add_patch(zoom_ellipse)

    dense_rows = [row for row in rows if not row["tested_model"].startswith("llama")]
    draw_points(ax_zoom, dense_rows, label_groups=False, jitter=True)
    ax_zoom.set_title("(b) High-performing region", fontsize=13, pad=5)
    ax_zoom.set_xlabel("CPCC")
    ax_zoom.set_ylabel("EFI")
    ax_zoom.set_xlim(0.452, 0.568)
    ax_zoom.set_ylim(0.732, 0.912)
    ax_zoom.axvline(cpcc_med, color="#777777", linestyle="--", linewidth=0.85, alpha=0.62)
    ax_zoom.axhline(efi_med, color="#777777", linestyle="--", linewidth=0.85, alpha=0.62)
    ax_zoom.text(cpcc_med - 0.0015, 0.738, "median CPCC", color="#555555", fontsize=10.0, ha="right", va="bottom")
    ax_zoom.text(0.4570, efi_med + 0.0085, "median EFI", color="#555555", fontsize=10.0, va="bottom")
    ax_zoom.grid(True, linestyle=":", linewidth=0.55, alpha=0.50)

    dense_rows = [row for row in rows if not row["tested_model"].startswith("llama")]
    for row in dense_rows:
        model = row["tested_model"]
        jx, jy = JITTER.get(model, (0.0, 0.0))
        x = float(row["CPCC"]) + jx
        y = float(row["EFI"]) + jy
        dx, dy = INSET_OFFSETS.get(model, (0.0025, 0.0040))
        ax_zoom.annotate(
            LABELS.get(model, model),
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=9.3,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.42, "color": "#666666", "alpha": 0.72},
        )

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=2,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.5,
    )
    connector_top = ConnectionPatch(
        xyA=(0.556, 0.905),
        coordsA=ax.transData,
        xyB=(0.452, 0.912),
        coordsB=ax_zoom.transData,
        color="#111111",
        linewidth=0.8,
        alpha=0.80,
    )
    connector_bottom = ConnectionPatch(
        xyA=(0.556, 0.735),
        coordsA=ax.transData,
        xyB=(0.452, 0.732),
        coordsB=ax_zoom.transData,
        color="#111111",
        linewidth=0.8,
        alpha=0.80,
    )
    fig.add_artist(connector_top)
    fig.add_artist(connector_bottom)

    fig.subplots_adjust(bottom=0.22, left=0.07, right=0.99, top=0.90)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "dual_axis_scatter.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "dual_axis_scatter.pdf", bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
