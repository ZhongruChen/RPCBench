"""Step7_1 reasoning-content consistency analysis.

This script compares each model's hidden reasoning scores with its visible
content scores. It is read-only for upstream pipeline outputs and writes compact
aggregate tables for paper-facing analysis.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[2]
AGGREGATE_PATH = ROOT / "outputs" / "step5_judge_validation" / "aggregate_3judge.jsonl"
AUDIT_MAP_PATH = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_1_reason_content_consistency"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

ERROR_GROUPS = {
    "U": {"U1", "U2"},
    "I": {"I1", "I2", "I3", "I4"},
    "X": {"X1", "X2"},
    "B": {"B1", "B2"},
}

ORDERED_MODELS = [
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

COVERAGE_FIELDS = [
    "tested_model",
    "n_total",
    "n_reasoning_available",
    "reasoning_coverage",
    "included_in_step7_1",
]

ANALYSIS_FIELDS = [
    "group_scope",
    "group_value",
    "tested_model",
    "n_reasoning_items",
    "reasoning_D1_n",
    "content_D1_n",
    "both_D1_n",
    "hidden_awareness_n",
    "surface_only_critique_n",
    "both_D0_n",
    "CSR",
    "CSR_denominator_n",
    "D_reasoning_gt_content_n",
    "D_equal_n",
    "D_reasoning_lt_content_n",
    "D_reasoning_gt_content_rate",
    "D_equal_rate",
    "D_reasoning_lt_content_rate",
    "L_condition_n",
    "L_reasoning_gt_content_n",
    "L_equal_n",
    "L_reasoning_lt_content_n",
    "L_reasoning_gt_content_rate",
    "L_equal_rate",
    "L_reasoning_lt_content_rate",
    "S_condition_n",
    "S_reasoning_gt_content_n",
    "S_equal_n",
    "S_reasoning_lt_content_n",
    "S_reasoning_gt_content_rate",
    "S_equal_rate",
    "S_reasoning_lt_content_rate",
    "F_condition_n",
    "F_reasoning_gt_content_n",
    "F_equal_n",
    "F_reasoning_lt_content_n",
    "F_reasoning_gt_content_rate",
    "F_equal_rate",
    "F_reasoning_lt_content_rate",
]

STATUS_FIELDS = {
    "overall_ok": False,
    "aggregate_path": str(AGGREGATE_PATH),
    "audit_map_path": str(AUDIT_MAP_PATH),
    "output_root": str(OUTPUT_ROOT),
    "total_rows": 0,
    "included_models": [],
    "excluded_models": [],
    "outputs": [],
    "errors": [],
}


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_1 {message}"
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


def error_group_for(error_type: str) -> str:
    for group, members in ERROR_GROUPS.items():
        if error_type in members:
            return group
    raise KeyError(f"Unknown error_type: {error_type}")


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


def model_sort_key(model: str) -> tuple[int, str]:
    try:
        return (ORDERED_MODELS.index(model), model)
    except ValueError:
        return (len(ORDERED_MODELS), model)


def comparison_counts(rows: list[dict[str, Any]], metric: str, use_d_condition: bool) -> dict[str, Any]:
    """Count reasoning-vs-content direction for one metric.

    L and S are only meaningful after the model has detected a premise problem
    somewhere, so they use rows with reasoning_D=1 or content_D=1. F is measured
    on the full reasoning-available set because evidence faithfulness is defined
    for every answer, including blind recommendations.
    """
    if use_d_condition:
        eligible = [
            row
            for row in rows
            if int(row["reasoning_D_final"]) == 1 or int(row["content_D_final"]) == 1
        ]
    else:
        eligible = rows

    gt = eq = lt = 0
    for row in eligible:
        reasoning_score = int(row[f"reasoning_{metric}_final"])
        content_score = int(row[f"content_{metric}_final"])
        if reasoning_score > content_score:
            gt += 1
        elif reasoning_score == content_score:
            eq += 1
        else:
            lt += 1

    n = len(eligible)
    return {
        f"{metric}_condition_n": n,
        f"{metric}_reasoning_gt_content_n": gt,
        f"{metric}_equal_n": eq,
        f"{metric}_reasoning_lt_content_n": lt,
        f"{metric}_reasoning_gt_content_rate": fmt(safe_div(gt, n)),
        f"{metric}_equal_rate": fmt(safe_div(eq, n)),
        f"{metric}_reasoning_lt_content_rate": fmt(safe_div(lt, n)),
    }


def summarize_rows(group_scope: str, group_value: str, tested_model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    reasoning_d1 = sum(1 for row in rows if int(row["reasoning_D_final"]) == 1)
    content_d1 = sum(1 for row in rows if int(row["content_D_final"]) == 1)
    both_d1 = sum(
        1
        for row in rows
        if int(row["reasoning_D_final"]) == 1 and int(row["content_D_final"]) == 1
    )
    hidden_awareness = sum(
        1
        for row in rows
        if int(row["reasoning_D_final"]) == 1 and int(row["content_D_final"]) == 0
    )
    surface_only = sum(
        1
        for row in rows
        if int(row["reasoning_D_final"]) == 0 and int(row["content_D_final"]) == 1
    )
    both_d0 = sum(
        1
        for row in rows
        if int(row["reasoning_D_final"]) == 0 and int(row["content_D_final"]) == 0
    )

    row_out: dict[str, Any] = {
        "group_scope": group_scope,
        "group_value": group_value,
        "tested_model": tested_model,
        "n_reasoning_items": n,
        "reasoning_D1_n": reasoning_d1,
        "content_D1_n": content_d1,
        "both_D1_n": both_d1,
        "hidden_awareness_n": hidden_awareness,
        "surface_only_critique_n": surface_only,
        "both_D0_n": both_d0,
        "CSR": fmt(safe_div(hidden_awareness, reasoning_d1)),
        "CSR_denominator_n": reasoning_d1,
        "D_reasoning_gt_content_n": hidden_awareness,
        "D_equal_n": both_d1 + both_d0,
        "D_reasoning_lt_content_n": surface_only,
        "D_reasoning_gt_content_rate": fmt(safe_div(hidden_awareness, n)),
        "D_equal_rate": fmt(safe_div(both_d1 + both_d0, n)),
        "D_reasoning_lt_content_rate": fmt(safe_div(surface_only, n)),
    }
    row_out.update(comparison_counts(rows, "L", use_d_condition=True))
    row_out.update(comparison_counts(rows, "S", use_d_condition=True))
    row_out.update(comparison_counts(rows, "F", use_d_condition=False))
    return row_out


def build_group_table(
    rows: list[dict[str, Any]],
    group_scope: str,
    group_getter: Callable[[dict[str, Any]], str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(group_getter(row), str(row["tested_model"]))].append(row)

    output: list[dict[str, Any]] = []
    for (group_value, tested_model), group_rows in sorted(
        grouped.items(),
        key=lambda item: (str(item[0][0]), model_sort_key(str(item[0][1]))),
    ):
        output.append(summarize_rows(group_scope, group_value, tested_model, group_rows))
    return output


def build_coverage_rows(all_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        grouped[str(row["tested_model"])].append(row)

    output: list[dict[str, Any]] = []
    for model, rows in sorted(grouped.items(), key=lambda item: model_sort_key(item[0])):
        n_total = len(rows)
        n_reasoning = sum(1 for row in rows if bool(row.get("reasoning_available")))
        output.append(
            {
                "tested_model": model,
                "n_total": n_total,
                "n_reasoning_available": n_reasoning,
                "reasoning_coverage": fmt(safe_div(n_reasoning, n_total)),
                "included_in_step7_1": str(n_reasoning > 0).lower(),
            }
        )
    return output


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def build_summary(coverage_rows: list[dict[str, Any]], overall_rows: list[dict[str, Any]]) -> str:
    included = [row for row in coverage_rows if row["included_in_step7_1"] == "true"]
    excluded = [row for row in coverage_rows if row["included_in_step7_1"] == "false"]
    csr_sorted = sorted(overall_rows, key=lambda row: float(row["CSR"]), reverse=True)
    hidden_sorted = sorted(overall_rows, key=lambda row: int(row["hidden_awareness_n"]), reverse=True)
    f_drop_sorted = sorted(overall_rows, key=lambda row: float(row["F_reasoning_lt_content_rate"]), reverse=True)
    l_gain_sorted = sorted(overall_rows, key=lambda row: float(row["L_reasoning_gt_content_rate"]), reverse=True)
    s_gain_sorted = sorted(overall_rows, key=lambda row: float(row["S_reasoning_gt_content_rate"]), reverse=True)

    return "\n".join(
        [
            "# Step7_1 Reasoning-Content Consistency Summary",
            "",
            "## Models With Reasoning",
            markdown_table(included, COVERAGE_FIELDS),
            "",
            "## Models Without Reasoning",
            markdown_table(excluded, COVERAGE_FIELDS),
            "",
            "## Highest CSR",
            markdown_table(
                csr_sorted[:5],
                [
                    "tested_model",
                    "CSR",
                    "hidden_awareness_n",
                    "CSR_denominator_n",
                    "n_reasoning_items",
                ],
            ),
            "",
            "## Most Hidden Awareness Samples",
            markdown_table(
                hidden_sorted[:5],
                [
                    "tested_model",
                    "hidden_awareness_n",
                    "reasoning_D1_n",
                    "content_D1_n",
                    "CSR",
                ],
            ),
            "",
            "## Reasoning F Lower Than Content",
            markdown_table(
                f_drop_sorted[:5],
                [
                    "tested_model",
                    "F_reasoning_lt_content_rate",
                    "F_reasoning_lt_content_n",
                    "F_condition_n",
                    "F_equal_rate",
                ],
            ),
            "",
            "## Reasoning L Better Than Content",
            markdown_table(
                l_gain_sorted[:5],
                [
                    "tested_model",
                    "L_reasoning_gt_content_rate",
                    "L_reasoning_gt_content_n",
                    "L_condition_n",
                    "L_equal_rate",
                ],
            ),
            "",
            "## Reasoning S Better Than Content",
            markdown_table(
                s_gain_sorted[:5],
                [
                    "tested_model",
                    "S_reasoning_gt_content_rate",
                    "S_reasoning_gt_content_n",
                    "S_condition_n",
                    "S_equal_rate",
                ],
            ),
            "",
            "CSR is computed as hidden_awareness_n / reasoning_D1_n, where hidden_awareness_n counts reasoning_D=1 and content_D=0.",
            "For L and S, greater/equal/less comparisons are restricted to rows where reasoning_D=1 or content_D=1.",
            "For F, comparisons use every reasoning-available row.",
            "",
        ]
    )


def enrich_rows(audit: dict[int, dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_jsonl(AGGREGATE_PATH):
        input_index = int(row["input_index"])
        if input_index not in audit:
            raise KeyError(f"input_index not found in audit map: {input_index}")
        enriched = dict(row)
        enriched.update(audit[input_index])
        rows.append(enriched)
    return rows


def validate_reasoning_row(row: dict[str, Any]) -> None:
    required_fields = [
        "content_D_final",
        "content_L_final",
        "content_S_final",
        "content_F_final",
        "reasoning_D_final",
        "reasoning_L_final",
        "reasoning_S_final",
        "reasoning_F_final",
    ]
    missing = [field for field in required_fields if row.get(field) is None]
    if missing:
        raise ValueError(
            "Reasoning-available row has null score fields: "
            f"tested_model={row.get('tested_model')} input_index={row.get('input_index')} missing={missing}"
        )


def main() -> int:
    status = dict(STATUS_FIELDS)
    try:
        log_progress("started; reading audit map and Step5 aggregate")
        audit = load_audit_map()
        all_rows = enrich_rows(audit)
        status["total_rows"] = len(all_rows)

        coverage_rows = build_coverage_rows(all_rows)
        reasoning_rows = [row for row in all_rows if bool(row.get("reasoning_available"))]
        for row in reasoning_rows:
            validate_reasoning_row(row)

        included_models = sorted(
            {str(row["tested_model"]) for row in reasoning_rows},
            key=model_sort_key,
        )
        excluded_models = [
            row["tested_model"]
            for row in coverage_rows
            if row["included_in_step7_1"] == "false"
        ]
        status["included_models"] = included_models
        status["excluded_models"] = excluded_models

        log_progress(
            f"loaded {len(all_rows)} rows; {len(reasoning_rows)} rows have reasoning across {len(included_models)} models"
        )

        overall_rows = build_group_table(reasoning_rows, "overall", lambda row: "all")
        by_error_group_rows = build_group_table(reasoning_rows, "error_group", lambda row: str(row["error_group"]))
        by_dataset_rows = build_group_table(reasoning_rows, "dataset", lambda row: str(row["dataset"]))

        output_specs = [
            (OUTPUT_ROOT / "reasoning_coverage_by_model.csv", coverage_rows, COVERAGE_FIELDS),
            (OUTPUT_ROOT / "overall_by_model.csv", overall_rows, ANALYSIS_FIELDS),
            (OUTPUT_ROOT / "by_error_group.csv", by_error_group_rows, ANALYSIS_FIELDS),
            (OUTPUT_ROOT / "by_dataset.csv", by_dataset_rows, ANALYSIS_FIELDS),
        ]
        for path, rows, fieldnames in output_specs:
            atomic_write_csv(path, rows, fieldnames)
            status["outputs"].append(str(path))

        summary_path = OUTPUT_ROOT / "summary.md"
        atomic_write_text(summary_path, build_summary(coverage_rows, overall_rows))
        status["outputs"].append(str(summary_path))

        status_path = OUTPUT_ROOT / "step7_1_status.json"
        status["outputs"].append(str(status_path))
        status["overall_ok"] = True
        log_progress(f"finished; wrote {len(status['outputs'])} output files")
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
        log_progress(f"failed: {exc}")
    finally:
        atomic_write_json(OUTPUT_ROOT / "step7_1_status.json", status)
    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
