"""Step7_3c bootstrap CI for overthinking penalty.

This script tests whether the longest reasoning-length quintile is worse than
the best middle quintile. It uses cluster bootstrap by input_index so repeated
model answers to the same original input are resampled together.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "outputs" / "step7_analysis" / "step7_3_reasoning_length_quality" / "item_level.csv"
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_3c_bootstrap_overthinking_ci"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

BOOTSTRAP_N = 1000
RANDOM_SEED = 20260523
CLUSTER_UNIT = "input_index"
MID_QUINTILES = ["Q2", "Q3", "Q4"]
LONG_QUINTILE = "Q5"
OUTCOME_SCOPES = ["content", "reasoning"]
METRICS = {
    "CPCC": True,
    "strict_success_rate": True,
    "EFI": True,
    "F0_rate": False,
}

CI_FIELDS = [
    "outcome_scope",
    "metric",
    "higher_is_better",
    "observed_penalty",
    "ci_lower",
    "ci_upper",
    "bootstrap_mean",
    "bootstrap_sd",
    "p_one_sided_positive",
    "significant_positive_95",
    "best_mid_quintile",
    "observed_best_mid_value",
    "observed_long_value",
    "n_bootstrap",
    "cluster_unit",
    "random_seed",
]


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_3c {message}"
    print(line, flush=True)
    LIVE_CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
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


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    try:
        if not math.isfinite(float(value)):
            return ""
    except Exception:
        return ""
    return f"{float(value):.10f}"


def load_item_rows() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    df["cluster_id"] = pd.Categorical(df[CLUSTER_UNIT]).codes
    return df


def build_cluster_quintile_table(df: pd.DataFrame) -> pd.DataFrame:
    work = pd.DataFrame(
        {
            "cluster_id": df["cluster_id"],
            "model_length_quintile": df["model_length_quintile"],
            "n": 1,
        }
    )
    for scope in OUTCOME_SCOPES:
        d = df[f"{scope}_D"].astype(float)
        l = df[f"{scope}_L"].astype(float)
        s = df[f"{scope}_S"].astype(float)
        f = df[f"{scope}_F"].astype(float)
        work[f"{scope}_D_sum"] = d
        work[f"{scope}_LD_sum"] = l * d
        work[f"{scope}_SD_sum"] = s * d
        work[f"{scope}_F_sum"] = f
        work[f"{scope}_F0_sum"] = (f == 0).astype(float)
        work[f"{scope}_strict_sum"] = df[f"{scope}_strict_success"].astype(float)
    grouped = (
        work.groupby(["cluster_id", "model_length_quintile"], observed=True)
        .sum(numeric_only=True)
        .reset_index()
    )
    return grouped


def metric_value(table: pd.DataFrame, cluster_weights: np.ndarray, scope: str, quintile: str, metric: str) -> float:
    part = table[table["model_length_quintile"] == quintile]
    if part.empty:
        return float("nan")
    weights = cluster_weights[part["cluster_id"].to_numpy(dtype=int)]
    n = float(np.sum(weights * part["n"].to_numpy(dtype=float)))
    if n <= 0:
        return float("nan")
    if metric == "strict_success_rate":
        return float(np.sum(weights * part[f"{scope}_strict_sum"].to_numpy(dtype=float)) / n)
    if metric == "EFI":
        return float(np.sum(weights * part[f"{scope}_F_sum"].to_numpy(dtype=float)) / (2.0 * n))
    if metric == "F0_rate":
        return float(np.sum(weights * part[f"{scope}_F0_sum"].to_numpy(dtype=float)) / n)

    d_sum = float(np.sum(weights * part[f"{scope}_D_sum"].to_numpy(dtype=float)))
    if d_sum <= 0:
        return 0.0
    ld_sum = float(np.sum(weights * part[f"{scope}_LD_sum"].to_numpy(dtype=float)))
    sd_sum = float(np.sum(weights * part[f"{scope}_SD_sum"].to_numpy(dtype=float)))
    pdr = d_sum / n
    cla = ld_sum / (2.0 * d_sum)
    csq = sd_sum / (2.0 * d_sum)
    ccp = 0.0 if math.isclose(cla + csq, 0.0) else 2.0 * cla * csq / (cla + csq)
    return pdr * ccp


def penalty_for(table: pd.DataFrame, cluster_weights: np.ndarray, scope: str, metric: str, higher_is_better: bool) -> tuple[float, str, float, float]:
    mid_values = {
        quintile: metric_value(table, cluster_weights, scope, quintile, metric)
        for quintile in MID_QUINTILES
    }
    long_value = metric_value(table, cluster_weights, scope, LONG_QUINTILE, metric)
    if higher_is_better:
        best_mid_quintile = max(mid_values, key=lambda q: mid_values[q])
        best_mid_value = mid_values[best_mid_quintile]
        penalty = best_mid_value - long_value
    else:
        best_mid_quintile = min(mid_values, key=lambda q: mid_values[q])
        best_mid_value = mid_values[best_mid_quintile]
        penalty = long_value - best_mid_value
    return penalty, best_mid_quintile, best_mid_value, long_value


def bootstrap_ci(table: pd.DataFrame, n_clusters: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RANDOM_SEED)
    unit_weights = np.ones(n_clusters, dtype=float)
    specs = [
        (scope, metric, higher_is_better)
        for scope in OUTCOME_SCOPES
        for metric, higher_is_better in METRICS.items()
    ]

    observed: dict[tuple[str, str], tuple[float, str, float, float]] = {}
    for scope, metric, higher_is_better in specs:
        observed[(scope, metric)] = penalty_for(table, unit_weights, scope, metric, higher_is_better)

    boot_values: dict[tuple[str, str], list[float]] = {key: [] for key in observed}
    for iteration in range(BOOTSTRAP_N):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        weights = np.bincount(sampled, minlength=n_clusters).astype(float)
        for scope, metric, higher_is_better in specs:
            penalty, _mid_q, _mid_value, _long_value = penalty_for(table, weights, scope, metric, higher_is_better)
            boot_values[(scope, metric)].append(penalty)
        if (iteration + 1) % 100 == 0:
            log_progress(f"bootstrap {iteration + 1}/{BOOTSTRAP_N}")

    rows: list[dict[str, Any]] = []
    for scope, metric, higher_is_better in specs:
        key = (scope, metric)
        values = np.asarray(boot_values[key], dtype=float)
        observed_penalty, best_mid_q, best_mid_value, long_value = observed[key]
        ci_lower, ci_upper = np.percentile(values, [2.5, 97.5])
        p_one_sided = (1.0 + float(np.sum(values <= 0.0))) / (len(values) + 1.0)
        rows.append(
            {
                "outcome_scope": scope,
                "metric": metric,
                "higher_is_better": str(higher_is_better).lower(),
                "observed_penalty": fmt(observed_penalty),
                "ci_lower": fmt(float(ci_lower)),
                "ci_upper": fmt(float(ci_upper)),
                "bootstrap_mean": fmt(float(np.mean(values))),
                "bootstrap_sd": fmt(float(np.std(values, ddof=1))),
                "p_one_sided_positive": fmt(p_one_sided),
                "significant_positive_95": str(float(ci_lower) > 0.0).lower(),
                "best_mid_quintile": best_mid_q,
                "observed_best_mid_value": fmt(best_mid_value),
                "observed_long_value": fmt(long_value),
                "n_bootstrap": BOOTSTRAP_N,
                "cluster_unit": CLUSTER_UNIT,
                "random_seed": RANDOM_SEED,
            }
        )
    return rows


def write_figure(rows: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['outcome_scope']} {row['metric']}" for row in rows]
    y = np.arange(len(rows))
    observed = np.asarray([float(row["observed_penalty"]) for row in rows])
    lower = np.asarray([float(row["ci_lower"]) for row in rows])
    upper = np.asarray([float(row["ci_upper"]) for row in rows])
    xerr = np.vstack([observed - lower, upper - observed])
    colors = ["#1f77b4" if row["significant_positive_95"] == "true" else "#7f7f7f" for row in rows]

    fig, ax = plt.subplots(figsize=(9.0, 5.3), dpi=180)
    ax.errorbar(observed, y, xerr=xerr, fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3)
    ax.scatter(observed, y, c=colors, s=46, zorder=3)
    ax.axvline(0.0, color="#b00020", linewidth=1.1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Overthinking penalty with 95% bootstrap CI")
    ax.set_title("Cluster bootstrap by input_index")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    path = FIGURE_ROOT / "overthinking_penalty_ci.png"
    fig.savefig(path)
    plt.close(fig)
    return [str(path)]


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def build_summary(rows: list[dict[str, Any]], figure_paths: list[str]) -> str:
    display = [
        {
            "scope": row["outcome_scope"],
            "metric": row["metric"],
            "penalty": row["observed_penalty"],
            "ci": f"[{row['ci_lower']}, {row['ci_upper']}]",
            "p_one_sided": row["p_one_sided_positive"],
            "sig": row["significant_positive_95"],
            "best_mid": row["best_mid_quintile"],
            "best_mid_value": row["observed_best_mid_value"],
            "long_value": row["observed_long_value"],
        }
        for row in rows
    ]
    figure_lines = [f"- `{path}`" for path in figure_paths] if figure_paths else ["- figure generation skipped"]
    return "\n".join(
        [
            "# Step7_3c bootstrap CI for overthinking penalty",
            "",
            "## 口径",
            f"聚类单位：`{CLUSTER_UNIT}`。Bootstrap 次数：{BOOTSTRAP_N}。随机种子：{RANDOM_SEED}。",
            "对 higher-is-better 指标，penalty = max(Q2,Q3,Q4) - Q5。对 F0_rate，penalty = Q5 - min(Q2,Q3,Q4)。正值表示最长推理档比最佳中间档更差。",
            "",
            "## 结果",
            markdown_table(display, ["scope", "metric", "penalty", "ci", "p_one_sided", "sig", "best_mid", "best_mid_value", "long_value"]),
            "",
            "## 图文件",
            *figure_lines,
            "",
            "## 解释",
            "当 95% CI 下界大于 0 时，可以说存在显著 overthinking penalty（过度思考惩罚）。",
            "",
        ]
    )


def main() -> int:
    status: dict[str, Any] = {
        "overall_ok": False,
        "input_path": str(INPUT_PATH),
        "output_root": str(OUTPUT_ROOT),
        "bootstrap_n": BOOTSTRAP_N,
        "random_seed": RANDOM_SEED,
        "cluster_unit": CLUSTER_UNIT,
        "n_rows": 0,
        "n_clusters": 0,
        "outputs": [],
        "errors": [],
    }
    try:
        log_progress("started; loading item-level rows")
        df = load_item_rows()
        status["n_rows"] = int(len(df))
        n_clusters = int(df["cluster_id"].max()) + 1
        status["n_clusters"] = n_clusters
        table = build_cluster_quintile_table(df)
        log_progress(f"prepared cluster table with {len(table)} rows across {n_clusters} clusters")
        rows = bootstrap_ci(table, n_clusters)
        figure_paths = write_figure(rows)

        ci_path = OUTPUT_ROOT / "bootstrap_overthinking_ci.csv"
        atomic_write_csv(ci_path, rows, CI_FIELDS)
        status["outputs"].append(str(ci_path))

        summary_text = build_summary(rows, figure_paths)
        for path in [OUTPUT_ROOT / "summary.md", OUTPUT_ROOT / "step7_3c_说明.md"]:
            atomic_write_text(path, summary_text)
            status["outputs"].append(str(path))
        status["outputs"].extend(figure_paths)

        status_path = OUTPUT_ROOT / "step7_3c_status.json"
        status["outputs"].append(str(status_path))
        status["overall_ok"] = True
        log_progress(f"finished; wrote {len(status['outputs'])} output files")
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
        log_progress(f"failed: {exc}")
    finally:
        atomic_write_json(OUTPUT_ROOT / "step7_3c_status.json", status)
    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
