"""Step7_7 within-model decile trend analysis.

This step refines Step7_6 from 5 within-model bins to 10 within-model bins.
It reads the Step7_3 item-level table, assigns equal-count reasoning-length
bins inside each tested model, and plots CPCC, detection rate, and strict
critique success with the same panel order as the fixed-effect curve figure.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_ITEM_LEVEL = ROOT / "outputs" / "step7_analysis" / "step7_3_reasoning_length_quality" / "item_level.csv"
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_7_within_model_decile_trends"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

BIN_COUNT = 10
BIN_NAME = "decile"
BIN_LABEL_PREFIX = "Q"
SCOPES = ["content", "reasoning"]

# The panel order mirrors Step7_3d's fixed-effect figure:
# CPCC, detection, and strict critique success.
METRICS = [
    ("CPCC", "CPCC", "CPCC"),
    ("PDR", "Detection", "Detection rate (PDR)"),
    ("strict_success_rate", "Strict critique success", "Strict success rate"),
]


def log(message: str) -> None:
    """Mirror progress to stdout and live_console.log."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_7 {message}"
    print(line, flush=True)
    LIVE_CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    """Write a text artifact atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV artifact atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            df.to_csv(handle, index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_save_figure(fig: Any, output_path: Path, *, dpi: int = 300) -> None:
    """Save a matplotlib figure via a temporary file before replacement."""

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


def assign_within_model_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Assign equal-count length bins separately for each tested model."""

    ordered = df.sort_values(["tested_model", "text_reasoning_tokens", "input_index"]).copy()
    ordered["_rank0"] = ordered.groupby("tested_model").cumcount()
    ordered["_n_model"] = ordered.groupby("tested_model")["input_index"].transform("size")
    ordered["length_bin_id"] = (ordered["_rank0"] * BIN_COUNT // ordered["_n_model"] + 1).clip(upper=BIN_COUNT)
    ordered["length_bin"] = ordered["length_bin_id"].map(lambda value: f"{BIN_LABEL_PREFIX}{int(value)}")
    return ordered.drop(columns=["_rank0", "_n_model"])


def harmonic(a: float, b: float) -> float:
    return 0.0 if math.isclose(a + b, 0.0) else 2.0 * a * b / (a + b)


def summarize_slice(rows: pd.DataFrame, scope: str) -> dict[str, Any]:
    """Compute aggregate metrics for one bin using the Step6 metric definitions."""

    n = len(rows)
    d = rows[f"{scope}_D"].astype(float)
    l = rows[f"{scope}_L"].astype(float)
    s = rows[f"{scope}_S"].astype(float)
    f = rows[f"{scope}_F"].astype(float)
    d_sum = float(d.sum())
    pdr = d_sum / n if n else 0.0
    cla = float((l * d).sum()) / (2.0 * d_sum) if d_sum else 0.0
    csq = float((s * d).sum()) / (2.0 * d_sum) if d_sum else 0.0
    ccp = harmonic(cla, csq)
    f0_n = int((f == 0).sum())
    f1_n = int((f == 1).sum())
    f2_n = int((f == 2).sum())
    strict_success_n = int(rows[f"{scope}_strict_success"].sum())
    return {
        "n_items": n,
        "token_min": int(rows["text_reasoning_tokens"].min()),
        "token_median": float(rows["text_reasoning_tokens"].median()),
        "token_mean": float(rows["text_reasoning_tokens"].mean()),
        "token_max": int(rows["text_reasoning_tokens"].max()),
        "PDR": pdr,
        "CLA": cla,
        "CSQ": csq,
        "CCP": ccp,
        "CPCC": pdr * ccp,
        "EFI": float(f.sum()) / (2.0 * n) if n else 0.0,
        "F0_rate": f0_n / n if n else 0.0,
        "strict_success_rate": strict_success_n / n if n else 0.0,
        "D1_n": int(d_sum),
        "strict_success_n": strict_success_n,
        "F0_n": f0_n,
        "F1_n": f1_n,
        "F2_n": f2_n,
    }


def build_overall_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bin_id in range(1, BIN_COUNT + 1):
        bin_rows = df[df["length_bin_id"] == bin_id]
        for scope in SCOPES:
            summary = summarize_slice(bin_rows, scope)
            summary.update(
                {
                    "outcome_scope": scope,
                    "length_bin_id": bin_id,
                    "length_bin": f"{BIN_LABEL_PREFIX}{bin_id}",
                }
            )
            rows.append(summary)
    return pd.DataFrame(rows)


def build_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, bin_id), bin_rows in df.groupby(["tested_model", "length_bin_id"], sort=True):
        for scope in SCOPES:
            summary = summarize_slice(bin_rows, scope)
            summary.update(
                {
                    "tested_model": model,
                    "outcome_scope": scope,
                    "length_bin_id": int(bin_id),
                    "length_bin": f"{BIN_LABEL_PREFIX}{int(bin_id)}",
                }
            )
            rows.append(summary)
    return pd.DataFrame(rows)


def build_trend_summary(overall: pd.DataFrame, by_model: pd.DataFrame) -> pd.DataFrame:
    """Summarize long-end penalties and per-model support for the same trend."""

    rows: list[dict[str, Any]] = []
    mid_start = max(2, int(math.ceil(BIN_COUNT * 0.2)))
    mid_end = max(mid_start, int(math.floor(BIN_COUNT * 0.8)))
    mid_ids = list(range(mid_start, mid_end + 1))
    for scope in SCOPES:
        scoped = overall[overall["outcome_scope"] == scope].sort_values("length_bin_id")
        for metric, _, _ in METRICS:
            values = {int(row.length_bin_id): float(getattr(row, metric)) for row in scoped.itertuples()}
            best_mid_id = max(mid_ids, key=lambda idx: values[idx])
            best_mid_value = values[best_mid_id]
            last_value = values[BIN_COUNT]

            model_mid_better = 0
            model_last_better = 0
            for _, model_rows in by_model[by_model["outcome_scope"] == scope].groupby("tested_model"):
                model_values = {
                    int(row.length_bin_id): float(getattr(row, metric))
                    for row in model_rows.itertuples()
                }
                if len(model_values) != BIN_COUNT:
                    continue
                model_best_mid = max(model_values[idx] for idx in mid_ids)
                if model_best_mid > model_values[BIN_COUNT]:
                    model_mid_better += 1
                elif model_values[BIN_COUNT] > model_best_mid:
                    model_last_better += 1

            rows.append(
                {
                    "outcome_scope": scope,
                    "metric": metric,
                    "first_bin": values[1],
                    "last_bin": last_value,
                    "last_minus_first": last_value - values[1],
                    "best_mid_bin": f"{BIN_LABEL_PREFIX}{best_mid_id}",
                    "best_mid_value": best_mid_value,
                    "overthinking_penalty": best_mid_value - last_value,
                    "model_mid_better_n": model_mid_better,
                    "model_last_better_n": model_last_better,
                }
            )
    return pd.DataFrame(rows)


def set_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 16.5,
            "axes.labelsize": 16,
            "xtick.labelsize": 14.5,
            "ytick.labelsize": 14.5,
            "legend.fontsize": 16,
        }
    )


def draw_metric_figure(overall: pd.DataFrame, metric: str, title: str, ylabel: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_plot_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=180)
    for scope, color, marker in [("content", "#1f77b4", "o"), ("reasoning", "#ff7f0e", "s")]:
        scoped = overall[overall["outcome_scope"] == scope].sort_values("length_bin_id")
        ax.plot(
            scoped["length_bin_id"],
            scoped[metric],
            color=color,
            linewidth=2.8,
            marker=marker,
            markersize=6.4,
            label=scope,
        )
    ax.set_title(title)
    ax.set_xlabel(f"Within-model reasoning length {BIN_NAME}")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, BIN_COUNT + 1), [f"{BIN_LABEL_PREFIX}{idx}" for idx in range(1, BIN_COUNT + 1)])
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    atomic_save_figure(fig, FIGURE_ROOT / f"{BIN_NAME}_{metric.lower()}_trend.png")
    plt.close(fig)


def draw_panel(overall: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=180)
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        for scope, color, marker in [("content", "#1f77b4", "o"), ("reasoning", "#ff7f0e", "s")]:
            scoped = overall[overall["outcome_scope"] == scope].sort_values("length_bin_id")
            ax.plot(
                scoped["length_bin_id"],
                scoped[metric],
                color=color,
                linewidth=2.8,
                marker=marker,
                markersize=6.4,
                label=scope,
            )
        ax.set_title(title)
        ax.set_xlabel(f"Reasoning length {BIN_NAME}")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, BIN_COUNT + 1), [f"{BIN_LABEL_PREFIX}{idx}" for idx in range(1, BIN_COUNT + 1)])
        ax.grid(True, alpha=0.22)

    handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=2.8, marker="o", markersize=6.4, label="content"),
        Line2D([0], [0], color="#ff7f0e", linewidth=2.8, marker="s", markersize=6.4, label="reasoning"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=2.0,
        columnspacing=2.4,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.76, wspace=0.30)
    atomic_save_figure(fig, FIGURE_ROOT / f"within_model_{BIN_NAME}_trends_panel.png")
    atomic_save_figure(fig, FIGURE_ROOT / f"within_model_{BIN_NAME}_trends_panel.pdf")
    plt.close(fig)


def build_summary_md(trend_summary: pd.DataFrame) -> str:
    """Build the Chinese handoff note required for this analysis step."""

    lines = [
        "# Step7_7 模型内十分位趋势分析说明",
        "",
        "## 一、目标",
        "本步将 Step7_3 的 item-level（样本级）结果按每个模型自身的 reasoning length（推理长度）切成 10 个等频分箱，用于检查 Q1--Q10 中 CPCC、PDR 和 strict success rate（严格成功率）的趋势。",
        "",
        "## 二、输出",
        "`overall_decile_metrics.csv` 保存总体十分位指标，`model_decile_metrics.csv` 保存模型层面十分位指标，`trend_summary.csv` 保存趋势摘要。",
        "",
        "主图为 `figures/within_model_decile_trends_panel.png`，三张单指标图分别为 `figures/decile_cpcc_trend.png`、`figures/decile_pdr_trend.png` 和 `figures/decile_strict_success_rate_trend.png`。",
        "",
        "## 三、趋势摘要",
        "| scope | metric | first_bin | last_bin | best_mid_bin | best_mid_value | overthinking_penalty | model_mid_better_n | model_last_better_n |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in trend_summary.itertuples(index=False):
        lines.append(
            f"| {row.outcome_scope} | {row.metric} | {row.first_bin:.4f} | {row.last_bin:.4f} | "
            f"{row.best_mid_bin} | {row.best_mid_value:.4f} | {row.overthinking_penalty:.4f} | "
            f"{row.model_mid_better_n} | {row.model_last_better_n} |"
        )
    lines.extend(
        [
            "",
            "## 四、解释",
            "十分位图比五分位图更细，适合观察趋势是否由少数粗分箱造成。由于每个模型先在自身长度分布内等频切分，Q1--Q10 表示每个模型从较短到较长的相对推理长度，而不是共享同一组绝对 token（词元）阈值。",
            "图中的 Detection rate (PDR) 是每个分箱内 DetectSuccess 的均值，Strict success rate 是每个分箱内 CritiqueSuccess 的均值，因此二者都是比例指标，不是样本数量。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    log("start")
    if not INPUT_ITEM_LEVEL.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_ITEM_LEVEL}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_ITEM_LEVEL, encoding="utf-8-sig")
    binned = assign_within_model_bins(df)
    overall = build_overall_metrics(binned)
    by_model = build_model_metrics(binned)
    trend_summary = build_trend_summary(overall, by_model)

    save_csv(overall, OUTPUT_ROOT / "overall_decile_metrics.csv")
    save_csv(by_model, OUTPUT_ROOT / "model_decile_metrics.csv")
    save_csv(trend_summary, OUTPUT_ROOT / "trend_summary.csv")

    draw_panel(overall)
    for metric, title, ylabel in METRICS:
        draw_metric_figure(overall, metric, title, ylabel)

    atomic_write_text(OUTPUT_ROOT / "step7_7_说明.md", build_summary_md(trend_summary))
    atomic_write_json(
        OUTPUT_ROOT / "step7_7_status.json",
        {
            "overall_ok": True,
            "input_item_level_found": True,
            "n_items": int(len(df)),
            "bin_count": BIN_COUNT,
            "overall_rows": int(len(overall)),
            "model_rows": int(len(by_model)),
            "figures_done": True,
            "errors": [],
        },
    )
    log("completed")
    print(f"Wrote outputs to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
