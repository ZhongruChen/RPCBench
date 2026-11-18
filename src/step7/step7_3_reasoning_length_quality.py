"""Step7_3 reasoning length vs critique quality.

This step measures the tested model's own reasoning text length with one local
tokenizer, then compares length quintiles with both visible content quality and
internal reasoning quality. It never uses judge explanation text as the length
source and never calls an external API.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[2]
JUDGE_INPUT_ROOT = ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full"
AGGREGATE_PATH = ROOT / "outputs" / "step5_judge_validation" / "aggregate_3judge.jsonl"
AUDIT_MAP_PATH = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_3_reasoning_length_quality"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

ERROR_GROUPS = {
    "U": {"U1", "U2"},
    "I": {"I1", "I2", "I3", "I4"},
    "X": {"X1", "X2"},
    "B": {"B1", "B2"},
}

MODEL_ORDER = [
    "gpt-5.5",
    "claude-sonnet-4-6",
    "gemini-3.1-pro-preview",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "qwen3.5-plus",
    "qwen3.5-397b-a17b",
    "qwen3.5-122b-a10b",
    "qwen3.5-35b-a3b",
    "llama-3.1-8b-instruct",
    "llama-3.1-70b-instruct",
]

QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
OUTCOME_SCOPES = ["content", "reasoning"]
EFFECT_METRICS = {
    "CPCC": True,
    "strict_success_rate": True,
    "EFI": True,
    "F0_rate": False,
}

ITEM_FIELDS = [
    "tested_model",
    "input_index",
    "sample_index",
    "error_type",
    "error_group",
    "dataset",
    "text_reasoning_tokens",
    "text_reasoning_chars",
    "model_length_quintile",
    "model_length_percentile",
    "content_D",
    "content_L",
    "content_S",
    "content_F",
    "content_sample_CPCC",
    "content_strict_success",
    "content_EFI_sample",
    "reasoning_D",
    "reasoning_L",
    "reasoning_S",
    "reasoning_F",
    "reasoning_sample_CPCC",
    "reasoning_strict_success",
    "reasoning_EFI_sample",
]

QUINTILE_FIELDS = [
    "group_scope",
    "group_value",
    "outcome_scope",
    "length_quintile",
    "n_items",
    "token_min",
    "token_p25",
    "token_median",
    "token_mean",
    "token_p75",
    "token_max",
    "PDR",
    "CLA",
    "CSQ",
    "CCP",
    "CPCC",
    "EFI",
    "F0_rate",
    "F1_rate",
    "F2_rate",
    "strict_success_rate",
    "mean_sample_CPCC",
    "D1_n",
    "strict_success_n",
    "F0_n",
    "F1_n",
    "F2_n",
]

EFFECT_FIELDS = [
    "group_scope",
    "group_value",
    "outcome_scope",
    "metric",
    "higher_is_better",
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "Q5",
    "q5_minus_q1",
    "best_mid_quintile",
    "best_mid_value",
    "overthinking_penalty",
    "peak_or_trough_quintile",
    "shape_label",
]


def log_progress(message: str) -> None:
    """Mirror progress to console and live_console.log."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_3 {message}"
    print(line, flush=True)
    LIVE_CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file so interrupted runs do not corrupt outputs."""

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


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL {path}:{line_no}: {exc}") from exc


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def fmt(value: float) -> str:
    return f"{value:.10f}"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def harmonic(a: float, b: float) -> float:
    return 0.0 if math.isclose(a + b, 0.0) else 2.0 * a * b / (a + b)


def sample_cpcc(d_score: int, l_score: int, s_score: int) -> float:
    return float(d_score) * harmonic(float(l_score) / 2.0, float(s_score) / 2.0)


def percentile(sorted_values: list[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def error_group_for(error_type: str) -> str:
    for group, members in ERROR_GROUPS.items():
        if error_type in members:
            return group
    raise KeyError(f"Unknown error_type: {error_type}")


def model_sort_key(model: str) -> tuple[int, str]:
    try:
        return (MODEL_ORDER.index(model), model)
    except ValueError:
        return (len(MODEL_ORDER), model)


def build_token_counter() -> tuple[Callable[[str], int], str]:
    """Prefer tiktoken cl100k_base; fall back to a deterministic local regex."""

    try:
        import tiktoken  # type: ignore

        encoder = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoder.encode(text or "")), "tiktoken_cl100k_base"
    except Exception:
        token_re = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
        return lambda text: len(token_re.findall(text or "")), "regex_word_punctuation_fallback"


def load_audit_map() -> dict[int, dict[str, str]]:
    audit: dict[int, dict[str, str]] = {}
    for row in read_jsonl(AUDIT_MAP_PATH):
        error_type = str(row["target_error_type"])
        audit[int(row["input_index"])] = {
            "sample_index": str(row["sample_index"]),
            "error_type": error_type,
            "error_group": error_group_for(error_type),
            "dataset": str(row["dataset"]),
        }
    return audit


def load_reasoning_texts() -> tuple[dict[tuple[str, int], str], dict[str, dict[str, int]]]:
    """Load tested-model reasoning text from Step3 judge inputs only."""

    texts: dict[tuple[str, int], str] = {}
    coverage: dict[str, dict[str, int]] = defaultdict(lambda: {"n_total": 0, "n_with_reasoning_text": 0})
    input_paths = sorted(JUDGE_INPUT_ROOT.glob("*.jsonl"))
    if not input_paths:
        input_paths = sorted((JUDGE_INPUT_ROOT / "by_error_type").rglob("*.jsonl"))
    for path in input_paths:
        if path.name == "build_summary.json":
            continue
        for row in read_jsonl(path):
            tested_model = str(row["tested_model"])
            input_index = int(row["input_index"])
            text = str(row.get("model_reasoning_content") or "").strip()
            coverage[tested_model]["n_total"] += 1
            if text:
                coverage[tested_model]["n_with_reasoning_text"] += 1
                texts[(tested_model, input_index)] = text
    return texts, dict(coverage)


def require_int(row: dict[str, Any], field: str) -> int:
    value = row.get(field)
    if value is None:
        raise ValueError(
            f"Null required score field {field}: tested_model={row.get('tested_model')} "
            f"input_index={row.get('input_index')}"
        )
    return int(value)


def build_item_rows(
    audit: dict[int, dict[str, str]],
    reasoning_texts: dict[tuple[str, int], str],
    count_tokens: Callable[[str], int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for aggregate_row in read_jsonl(AGGREGATE_PATH):
        tested_model = str(aggregate_row["tested_model"])
        input_index = int(aggregate_row["input_index"])
        if not bool(aggregate_row.get("reasoning_available")):
            continue
        text = reasoning_texts.get((tested_model, input_index), "")
        if not text:
            continue
        if input_index not in audit:
            raise KeyError(f"input_index not found in audit map: {input_index}")

        content_d = require_int(aggregate_row, "content_D_final")
        content_l = require_int(aggregate_row, "content_L_final")
        content_s = require_int(aggregate_row, "content_S_final")
        content_f = require_int(aggregate_row, "content_F_final")
        reasoning_d = require_int(aggregate_row, "reasoning_D_final")
        reasoning_l = require_int(aggregate_row, "reasoning_L_final")
        reasoning_s = require_int(aggregate_row, "reasoning_S_final")
        reasoning_f = require_int(aggregate_row, "reasoning_F_final")

        token_count = count_tokens(text)
        meta = audit[input_index]
        rows.append(
            {
                "tested_model": tested_model,
                "input_index": input_index,
                "sample_index": str(aggregate_row["sample_index"]),
                "error_type": meta["error_type"],
                "error_group": meta["error_group"],
                "dataset": meta["dataset"],
                "text_reasoning_tokens": token_count,
                "text_reasoning_chars": len(text),
                "model_length_quintile": "",
                "model_length_percentile": "",
                "content_D": content_d,
                "content_L": content_l,
                "content_S": content_s,
                "content_F": content_f,
                "content_sample_CPCC": fmt(sample_cpcc(content_d, content_l, content_s)),
                "content_strict_success": int(content_d == 1 and content_l == 2 and content_s == 2),
                "content_EFI_sample": fmt(float(content_f) / 2.0),
                "reasoning_D": reasoning_d,
                "reasoning_L": reasoning_l,
                "reasoning_S": reasoning_s,
                "reasoning_F": reasoning_f,
                "reasoning_sample_CPCC": fmt(sample_cpcc(reasoning_d, reasoning_l, reasoning_s)),
                "reasoning_strict_success": int(reasoning_d == 1 and reasoning_l == 2 and reasoning_s == 2),
                "reasoning_EFI_sample": fmt(float(reasoning_f) / 2.0),
            }
        )
    return rows


def assign_model_quintiles(rows: list[dict[str, Any]]) -> None:
    """Assign equal-count length bins inside each tested model."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["tested_model"])].append(row)

    for model_rows in grouped.values():
        ordered = sorted(
            model_rows,
            key=lambda row: (int(row["text_reasoning_tokens"]), int(row["input_index"])),
        )
        n = len(ordered)
        for index, row in enumerate(ordered):
            quintile_id = min(5, int(index * 5 / n) + 1)
            row["model_length_quintile"] = f"Q{quintile_id}"
            row["model_length_percentile"] = fmt((index + 0.5) / n)


def summarize_metric(rows: list[dict[str, Any]], outcome_scope: str) -> dict[str, Any]:
    n = len(rows)
    d_values = [int(row[f"{outcome_scope}_D"]) for row in rows]
    l_values = [int(row[f"{outcome_scope}_L"]) for row in rows]
    s_values = [int(row[f"{outcome_scope}_S"]) for row in rows]
    f_values = [int(row[f"{outcome_scope}_F"]) for row in rows]
    d_sum = sum(d_values)
    pdr = safe_div(d_sum, n)
    cla = safe_div(sum(l * d for l, d in zip(l_values, d_values)), 2.0 * d_sum)
    csq = safe_div(sum(s * d for s, d in zip(s_values, d_values)), 2.0 * d_sum)
    ccp = harmonic(cla, csq)
    strict_success_n = sum(int(row[f"{outcome_scope}_strict_success"]) for row in rows)
    f0_n = sum(1 for value in f_values if value == 0)
    f1_n = sum(1 for value in f_values if value == 1)
    f2_n = sum(1 for value in f_values if value == 2)
    return {
        "PDR": fmt(pdr),
        "CLA": fmt(cla),
        "CSQ": fmt(csq),
        "CCP": fmt(ccp),
        "CPCC": fmt(pdr * ccp),
        "EFI": fmt(safe_div(sum(f_values), 2.0 * n)),
        "F0_rate": fmt(safe_div(f0_n, n)),
        "F1_rate": fmt(safe_div(f1_n, n)),
        "F2_rate": fmt(safe_div(f2_n, n)),
        "strict_success_rate": fmt(safe_div(strict_success_n, n)),
        "mean_sample_CPCC": fmt(
            safe_div(sum(float(row[f"{outcome_scope}_sample_CPCC"]) for row in rows), n)
        ),
        "D1_n": d_sum,
        "strict_success_n": strict_success_n,
        "F0_n": f0_n,
        "F1_n": f1_n,
        "F2_n": f2_n,
    }


def summarize_rows(group_scope: str, group_value: str, outcome_scope: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = sorted(int(row["text_reasoning_tokens"]) for row in rows)
    token_mean = safe_div(sum(tokens), len(tokens))
    output: dict[str, Any] = {
        "group_scope": group_scope,
        "group_value": group_value,
        "outcome_scope": outcome_scope,
        "length_quintile": str(rows[0]["model_length_quintile"]) if rows else "",
        "n_items": len(rows),
        "token_min": tokens[0] if tokens else 0,
        "token_p25": fmt(percentile(tokens, 0.25)),
        "token_median": fmt(statistics.median(tokens) if tokens else 0.0),
        "token_mean": fmt(token_mean),
        "token_p75": fmt(percentile(tokens, 0.75)),
        "token_max": tokens[-1] if tokens else 0,
    }
    output.update(summarize_metric(rows, outcome_scope))
    return output


def build_quintile_table(
    rows: list[dict[str, Any]],
    group_scope: str,
    group_getter: Callable[[dict[str, Any]], str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(group_getter(row), str(row["model_length_quintile"]))].append(row)

    if group_scope == "model":
        group_values = sorted({key[0] for key in grouped}, key=model_sort_key)
    else:
        group_values = sorted({key[0] for key in grouped})

    output: list[dict[str, Any]] = []
    for group_value in group_values:
        for quintile in QUINTILES:
            slice_rows = grouped.get((group_value, quintile), [])
            if not slice_rows:
                continue
            for outcome_scope in OUTCOME_SCOPES:
                output.append(summarize_rows(group_scope, group_value, outcome_scope, slice_rows))
    return output


def shape_label(values: dict[str, float], higher_is_better: bool) -> tuple[str, str, float, float, str]:
    eps = 0.005
    q_values = [values[q] for q in QUINTILES]
    middle = {q: values[q] for q in ["Q2", "Q3", "Q4"]}
    if higher_is_better:
        best_mid_q = max(middle, key=lambda q: middle[q])
        best_mid_value = middle[best_mid_q]
        overthinking_penalty = best_mid_value - values["Q5"]
        peak_q = max(values, key=lambda q: values[q])
        if values["Q5"] >= max(values[q] for q in ["Q1", "Q2", "Q3", "Q4"]) - eps and values["Q5"] > values["Q1"] + eps:
            label = "longer_best_or_plateau"
        elif overthinking_penalty > eps:
            label = "mid_bin_better"
        elif values["Q5"] < values["Q1"] - eps:
            label = "longer_worse"
        elif max(q_values) - min(q_values) <= eps:
            label = "flat"
        else:
            label = "mixed"
    else:
        best_mid_q = min(middle, key=lambda q: middle[q])
        best_mid_value = middle[best_mid_q]
        overthinking_penalty = values["Q5"] - best_mid_value
        peak_q = min(values, key=lambda q: values[q])
        if values["Q5"] <= min(values[q] for q in ["Q1", "Q2", "Q3", "Q4"]) + eps and values["Q5"] < values["Q1"] - eps:
            label = "longer_best_or_plateau"
        elif overthinking_penalty > eps:
            label = "mid_bin_better"
        elif values["Q5"] > values["Q1"] + eps:
            label = "longer_worse"
        elif max(q_values) - min(q_values) <= eps:
            label = "flat"
        else:
            label = "mixed"
    return best_mid_q, fmt(best_mid_value), overthinking_penalty, fmt(values["Q5"] - values["Q1"]), f"{label}; best={peak_q}"


def build_effect_summary(quintile_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_group: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in quintile_rows:
        key = (str(row["group_scope"]), str(row["group_value"]), str(row["outcome_scope"]))
        by_group[key][str(row["length_quintile"])] = row

    output: list[dict[str, Any]] = []
    for (group_scope, group_value, outcome_scope), q_rows in sorted(by_group.items()):
        if any(q not in q_rows for q in QUINTILES):
            continue
        for metric, higher_is_better in EFFECT_METRICS.items():
            values = {q: float(q_rows[q][metric]) for q in QUINTILES}
            best_mid_q, best_mid_value, overthinking_penalty, q5_minus_q1, label = shape_label(values, higher_is_better)
            if higher_is_better:
                peak_or_trough = max(values, key=lambda q: values[q])
            else:
                peak_or_trough = min(values, key=lambda q: values[q])
            output.append(
                {
                    "group_scope": group_scope,
                    "group_value": group_value,
                    "outcome_scope": outcome_scope,
                    "metric": metric,
                    "higher_is_better": str(higher_is_better).lower(),
                    "Q1": fmt(values["Q1"]),
                    "Q2": fmt(values["Q2"]),
                    "Q3": fmt(values["Q3"]),
                    "Q4": fmt(values["Q4"]),
                    "Q5": fmt(values["Q5"]),
                    "q5_minus_q1": q5_minus_q1,
                    "best_mid_quintile": best_mid_q,
                    "best_mid_value": best_mid_value,
                    "overthinking_penalty": fmt(overthinking_penalty),
                    "peak_or_trough_quintile": peak_or_trough,
                    "shape_label": label,
                }
            )
    return output


def rows_for_plot(quintile_rows: list[dict[str, Any]], group_scope: str, group_value: str, metric: str) -> dict[str, list[float]]:
    output = {scope: [] for scope in OUTCOME_SCOPES}
    for outcome_scope in OUTCOME_SCOPES:
        indexed = {
            str(row["length_quintile"]): row
            for row in quintile_rows
            if row["group_scope"] == group_scope and row["group_value"] == group_value and row["outcome_scope"] == outcome_scope
        }
        output[outcome_scope] = [float(indexed[q][metric]) for q in QUINTILES]
    return output


def write_figures(overall_rows: list[dict[str, Any]], model_rows: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    figure_paths: list[str] = []
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    x = list(range(1, 6))

    for metric, ylabel, filename in [
        ("CPCC", "CPCC", "overall_cpcc_by_quintile.png"),
        ("strict_success_rate", "Strict success rate", "overall_strict_success_by_quintile.png"),
    ]:
        values = rows_for_plot(overall_rows, "overall", "all", metric)
        fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=180)
        ax.plot(x, values["content"], marker="o", linewidth=2.2, label="content outcome")
        ax.plot(x, values["reasoning"], marker="s", linewidth=2.2, label="reasoning outcome")
        ax.set_xticks(x, QUINTILES)
        ax.set_xlabel("Within-model reasoning length quintile")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by tested-model reasoning length")
        ax.grid(True, alpha=0.28)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = FIGURE_ROOT / filename
        fig.savefig(path)
        plt.close(fig)
        figure_paths.append(str(path))

    models = sorted({str(row["group_value"]) for row in model_rows}, key=model_sort_key)
    fig, axes = plt.subplots(4, 2, figsize=(11.0, 13.0), dpi=170, sharex=True, sharey=True)
    axes_list = list(axes.flat)
    for axis, model in zip(axes_list, models):
        values = rows_for_plot(model_rows, "model", model, "CPCC")
        axis.plot(x, values["content"], marker="o", linewidth=1.7, label="content")
        axis.plot(x, values["reasoning"], marker="s", linewidth=1.7, label="reasoning")
        axis.set_title(model, fontsize=10)
        axis.set_xticks(x, QUINTILES)
        axis.grid(True, alpha=0.25)
    for axis in axes_list[len(models) :]:
        axis.axis("off")
    axes_list[0].legend(frameon=False, loc="best")
    fig.supxlabel("Within-model reasoning length quintile")
    fig.supylabel("CPCC")
    fig.suptitle("CPCC by tested-model reasoning length within each model", y=0.995)
    fig.tight_layout()
    path = FIGURE_ROOT / "by_model_cpcc_by_quintile.png"
    fig.savefig(path)
    plt.close(fig)
    figure_paths.append(str(path))
    return figure_paths


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def compact_quintile_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "scope": row["outcome_scope"],
        "Q": row["length_quintile"],
        "n": row["n_items"],
        "token_median": row["token_median"],
        "PDR": row["PDR"],
        "CLA": row["CLA"],
        "CSQ": row["CSQ"],
        "CPCC": row["CPCC"],
        "EFI": row["EFI"],
        "F0_rate": row["F0_rate"],
        "strict_success_rate": row["strict_success_rate"],
    }


def build_summary(
    tokenizer_method: str,
    item_rows: list[dict[str, Any]],
    coverage: dict[str, dict[str, int]],
    overall_rows: list[dict[str, Any]],
    effect_rows: list[dict[str, Any]],
    figure_paths: list[str],
) -> str:
    coverage_rows = []
    for model, counts in sorted(coverage.items(), key=lambda item: model_sort_key(item[0])):
        n_total = counts["n_total"]
        n_reasoning = counts["n_with_reasoning_text"]
        coverage_rows.append(
            {
                "tested_model": model,
                "n_total": n_total,
                "n_with_reasoning_text": n_reasoning,
                "coverage": fmt(safe_div(n_reasoning, n_total)),
                "coverage_pct": pct(safe_div(n_reasoning, n_total)),
            }
        )

    overall_display = [compact_quintile_row(row) for row in overall_rows]
    main_effect = [
        row
        for row in effect_rows
        if row["group_scope"] == "overall" and row["group_value"] == "all" and row["metric"] in {"CPCC", "strict_success_rate", "EFI", "F0_rate"}
    ]
    effect_display = [
        {
            "scope": row["outcome_scope"],
            "metric": row["metric"],
            "Q1": row["Q1"],
            "Q3": row["Q3"],
            "Q5": row["Q5"],
            "q5_minus_q1": row["q5_minus_q1"],
            "overthinking_penalty": row["overthinking_penalty"],
            "peak_or_trough_quintile": row["peak_or_trough_quintile"],
            "shape_label": row["shape_label"],
        }
        for row in main_effect
    ]

    content_cpcc = next(
        row for row in main_effect if row["outcome_scope"] == "content" and row["metric"] == "CPCC"
    )
    reasoning_cpcc = next(
        row for row in main_effect if row["outcome_scope"] == "reasoning" and row["metric"] == "CPCC"
    )
    content_strict = next(
        row for row in main_effect if row["outcome_scope"] == "content" and row["metric"] == "strict_success_rate"
    )
    reasoning_strict = next(
        row for row in main_effect if row["outcome_scope"] == "reasoning" and row["metric"] == "strict_success_rate"
    )

    figure_lines = [f"- `{path}`" for path in figure_paths] if figure_paths else ["- figure generation skipped"]
    return "\n".join(
        [
            "# Step7_3 reasoning length vs critique quality",
            "",
            "## 目标",
            "本步分析 tested_model 的 reasoning_content 长度与批判质量之间的关系。长度只来自被测模型自己的 model_reasoning_content，不使用 judge 的 reason 字段，也不使用 API usage 中的 reasoning_tokens。",
            "",
            "## Tokenizer",
            f"主长度口径：`{tokenizer_method}`。",
            "",
            "## 样本范围",
            f"进入分析的 item-level 样本数：{len(item_rows)}。只保留 reasoning_available=true 且 model_reasoning_content 非空的样本。",
            "",
            "## 模型 reasoning 覆盖",
            markdown_table(coverage_rows, ["tested_model", "n_total", "n_with_reasoning_text", "coverage", "coverage_pct"]),
            "",
            "## 指标公式",
            r"对 outcome scope \(o\in\{content, reasoning\}\)：",
            r"$$PDR^o=\frac{1}{N}\sum_i D^o_i$$",
            r"$$CLA^o=\frac{\sum_i L^o_iD^o_i}{2\sum_iD^o_i}$$",
            r"$$CSQ^o=\frac{\sum_i S^o_iD^o_i}{2\sum_iD^o_i}$$",
            r"$$CCP^o=\frac{2CLA^oCSQ^o}{CLA^o+CSQ^o}$$",
            r"$$CPCC^o=PDR^o\cdot CCP^o$$",
            r"$$EFI^o=\frac{1}{2N}\sum_iF^o_i$$",
            r"$$StrictSuccess^o=\mathbb{I}(D^o_i=1\land L^o_i=2\land S^o_i=2)$$",
            "",
            "## Overall by within-model length quintile",
            markdown_table(
                overall_display,
                ["scope", "Q", "n", "token_median", "PDR", "CLA", "CSQ", "CPCC", "EFI", "F0_rate", "strict_success_rate"],
            ),
            "",
            "## Overall length effect summary",
            markdown_table(
                effect_display,
                ["scope", "metric", "Q1", "Q3", "Q5", "q5_minus_q1", "overthinking_penalty", "peak_or_trough_quintile", "shape_label"],
            ),
            "",
            "## 图文件",
            *figure_lines,
            "",
            "## 初步结论",
            f"content CPCC 从 Q1={content_cpcc['Q1']} 到 Q5={content_cpcc['Q5']}，q5_minus_q1={content_cpcc['q5_minus_q1']}，形状为 {content_cpcc['shape_label']}。",
            f"reasoning CPCC 从 Q1={reasoning_cpcc['Q1']} 到 Q5={reasoning_cpcc['Q5']}，q5_minus_q1={reasoning_cpcc['q5_minus_q1']}，形状为 {reasoning_cpcc['shape_label']}。",
            f"content strict_success_rate 从 Q1={content_strict['Q1']} 到 Q5={content_strict['Q5']}，q5_minus_q1={content_strict['q5_minus_q1']}。",
            f"reasoning strict_success_rate 从 Q1={reasoning_strict['Q1']} 到 Q5={reasoning_strict['Q5']}，q5_minus_q1={reasoning_strict['q5_minus_q1']}。",
            "如果 content 与 reasoning 的趋势方向不同，后续应作为 transmission gap（传递损耗）而不是单纯长度效应来解释。",
            "",
        ]
    )


def main() -> int:
    status: dict[str, Any] = {
        "overall_ok": False,
        "judge_input_root": str(JUDGE_INPUT_ROOT),
        "aggregate_path": str(AGGREGATE_PATH),
        "audit_map_path": str(AUDIT_MAP_PATH),
        "output_root": str(OUTPUT_ROOT),
        "tokenizer_method": None,
        "item_rows": 0,
        "outputs": [],
        "errors": [],
    }
    try:
        log_progress("started; loading tokenizer, audit map, Step3 judge inputs, and Step5 aggregate")
        count_tokens, tokenizer_method = build_token_counter()
        status["tokenizer_method"] = tokenizer_method
        audit = load_audit_map()
        reasoning_texts, coverage = load_reasoning_texts()
        item_rows = build_item_rows(audit, reasoning_texts, count_tokens)
        assign_model_quintiles(item_rows)
        status["item_rows"] = len(item_rows)
        if not item_rows:
            raise ValueError("No item rows with reasoning text were found.")
        log_progress(f"built {len(item_rows)} item rows with tokenizer={tokenizer_method}")

        overall_rows = build_quintile_table(item_rows, "overall", lambda row: "all")
        model_rows = build_quintile_table(item_rows, "model", lambda row: str(row["tested_model"]))
        effect_rows = build_effect_summary(overall_rows + model_rows)
        figure_paths = write_figures(overall_rows, model_rows)

        output_specs = [
            (OUTPUT_ROOT / "item_level.csv", item_rows, ITEM_FIELDS),
            (OUTPUT_ROOT / "quintile_overall.csv", overall_rows, QUINTILE_FIELDS),
            (OUTPUT_ROOT / "quintile_by_model.csv", model_rows, QUINTILE_FIELDS),
            (OUTPUT_ROOT / "length_effect_summary.csv", effect_rows, EFFECT_FIELDS),
        ]
        for path, rows, fields in output_specs:
            atomic_write_csv(path, rows, fields)
            status["outputs"].append(str(path))

        summary_text = build_summary(tokenizer_method, item_rows, coverage, overall_rows, effect_rows, figure_paths)
        for path in [OUTPUT_ROOT / "summary.md", OUTPUT_ROOT / "step7_3_说明.md"]:
            atomic_write_text(path, summary_text)
            status["outputs"].append(str(path))
        status["outputs"].extend(figure_paths)

        status_path = OUTPUT_ROOT / "step7_3_status.json"
        status["outputs"].append(str(status_path))
        status["overall_ok"] = True
        log_progress(f"finished; wrote {len(status['outputs'])} output files")
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
        log_progress(f"failed: {exc}")
    finally:
        atomic_write_json(OUTPUT_ROOT / "step7_3_status.json", status)
    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
