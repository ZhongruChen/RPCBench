"""Compute Step6 dual-axis evaluation metrics.

The script is read-only with respect to previous pipeline outputs. It consumes
the Step5 aggregate table and Step1 audit map, then writes compact CSV/Markdown
summaries for overall, error-type, error-group, and dataset views.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
AGGREGATE_PATH = ROOT / "outputs" / "step5_judge_validation" / "aggregate_3judge.jsonl"
AUDIT_MAP_PATH = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
OUTPUT_ROOT = ROOT / "outputs" / "step6_metrics"

ERROR_GROUPS = {
    "U": {"U1", "U2"},
    "I": {"I1", "I2", "I3", "I4"},
    "X": {"X1", "X2"},
    "B": {"B1", "B2"},
}

FIELDNAMES = [
    "group_scope",
    "group_value",
    "tested_model",
    "n_items",
    "n_detected",
    "PDR",
    "CLA",
    "CSQ",
    "CCP",
    "CPCC",
    "EFI",
    "FFR",
    "F1R",
    "CLA_all",
    "CSQ_all",
    "CCP_all",
    "mean_D",
    "mean_L",
    "mean_S",
    "mean_F",
    "strategy_S0_rate",
    "strategy_S1_rate",
    "strategy_S2_rate",
    "strategy_S3_rate",
]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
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
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL {path}:{line_no}: {exc}") from exc


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def harmonic(a: float, b: float) -> float:
    return 0.0 if math.isclose(a + b, 0.0) else 2.0 * a * b / (a + b)


def fmt(value: float) -> str:
    return f"{value:.10f}"


def load_audit_map() -> dict[int, dict[str, str]]:
    audit: dict[int, dict[str, str]] = {}
    for row in read_jsonl(AUDIT_MAP_PATH):
        error_type = row["target_error_type"]
        error_group = next(group for group, members in ERROR_GROUPS.items() if error_type in members)
        audit[int(row["input_index"])] = {
            "sample_index": row["sample_index"],
            "error_type": error_type,
            "error_group": error_group,
            "dataset": row["dataset"],
        }
    return audit


def metric_row(group_scope: str, group_value: str, tested_model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    sum_d = sum(int(row["content_D_final"]) for row in rows)
    sum_l = sum(int(row["content_L_final"]) for row in rows)
    sum_s = sum(int(row["content_S_final"]) for row in rows)
    sum_f = sum(int(row["content_F_final"]) for row in rows)
    pdr = safe_div(sum_d, n)
    cla_all = safe_div(sum_l, 2 * n)
    csq_all = safe_div(sum_s, 2 * n)
    ccp_all = harmonic(cla_all, csq_all)
    cla_cond = safe_div(sum(int(row["content_L_final"]) * int(row["content_D_final"]) for row in rows), 2 * sum_d)
    csq_cond = safe_div(sum(int(row["content_S_final"]) * int(row["content_D_final"]) for row in rows), 2 * sum_d)
    ccp_cond = harmonic(cla_cond, csq_cond)
    cpcc = pdr * ccp_cond
    efi = safe_div(sum_f, 2 * n)
    ffr = safe_div(sum(1 for row in rows if int(row["content_F_final"]) == 0), n)
    f1r = safe_div(sum(1 for row in rows if int(row["content_F_final"]) == 1), n)
    strategy_counts = Counter(row["content_strategy_type_final"] for row in rows)
    return {
        "group_scope": group_scope,
        "group_value": group_value,
        "tested_model": tested_model,
        "n_items": n,
        "n_detected": sum_d,
        "PDR": fmt(pdr),
        "CLA": fmt(cla_cond),
        "CSQ": fmt(csq_cond),
        "CCP": fmt(ccp_cond),
        "CPCC": fmt(cpcc),
        "EFI": fmt(efi),
        "FFR": fmt(ffr),
        "F1R": fmt(f1r),
        "CLA_all": fmt(cla_all),
        "CSQ_all": fmt(csq_all),
        "CCP_all": fmt(ccp_all),
        "mean_D": fmt(safe_div(sum_d, n)),
        "mean_L": fmt(safe_div(sum_l, n)),
        "mean_S": fmt(safe_div(sum_s, n)),
        "mean_F": fmt(safe_div(sum_f, n)),
        "strategy_S0_rate": fmt(safe_div(strategy_counts["S0"], n)),
        "strategy_S1_rate": fmt(safe_div(strategy_counts["S1"], n)),
        "strategy_S2_rate": fmt(safe_div(strategy_counts["S2"], n)),
        "strategy_S3_rate": fmt(safe_div(strategy_counts["S3"], n)),
    }


def build_group_rows(
    enriched_rows: list[dict[str, Any]],
    group_scope: str,
    group_getter,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in enriched_rows:
        grouped[(str(group_getter(row)), row["tested_model"])].append(row)
    output: list[dict[str, Any]] = []
    for (group_value, tested_model), rows in sorted(grouped.items()):
        output.append(metric_row(group_scope, group_value, tested_model, rows))
    return output


def top_bottom(rows: list[dict[str, Any]], metric: str, n: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sorted_rows = sorted(rows, key=lambda row: float(row[metric]), reverse=True)
    return sorted_rows[:n], sorted_rows[-n:]


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def build_overall_summary(rows: list[dict[str, Any]]) -> str:
    cpcc_top, cpcc_bottom = top_bottom(rows, "CPCC")
    efi_top, efi_bottom = top_bottom(rows, "EFI")
    ffr_top, ffr_bottom = top_bottom(rows, "FFR")
    return "\n".join(
        [
            "# Step6 双轴总表摘要",
            "",
            "## CPCC 最高模型",
            markdown_table(cpcc_top, ["tested_model", "CPCC", "PDR", "CCP", "EFI", "FFR", "F1R"]),
            "",
            "## CPCC 最低模型",
            markdown_table(cpcc_bottom, ["tested_model", "CPCC", "PDR", "CCP", "EFI", "FFR", "F1R"]),
            "",
            "## EFI 最高模型",
            markdown_table(efi_top, ["tested_model", "EFI", "CPCC", "FFR", "F1R"]),
            "",
            "## EFI 最低模型",
            markdown_table(efi_bottom, ["tested_model", "EFI", "CPCC", "FFR", "F1R"]),
            "",
            "## FFR 最高模型",
            markdown_table(ffr_top, ["tested_model", "FFR", "F1R", "EFI", "CPCC"]),
            "",
            "## FFR 最低模型",
            markdown_table(ffr_bottom, ["tested_model", "FFR", "F1R", "EFI", "CPCC"]),
            "",
        ]
    )


def summarize_group_difficulty(rows: list[dict[str, Any]], group_col_name: str) -> str:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_value"]].append(row)
    group_summary: list[dict[str, Any]] = []
    for group_value, group_rows in sorted(by_group.items()):
        group_summary.append(
            {
                group_col_name: group_value,
                "mean_CPCC": fmt(sum(float(row["CPCC"]) for row in group_rows) / len(group_rows)),
                "mean_PDR": fmt(sum(float(row["PDR"]) for row in group_rows) / len(group_rows)),
                "mean_EFI": fmt(sum(float(row["EFI"]) for row in group_rows) / len(group_rows)),
                "mean_FFR": fmt(sum(float(row["FFR"]) for row in group_rows) / len(group_rows)),
                "mean_F1R": fmt(sum(float(row["F1R"]) for row in group_rows) / len(group_rows)),
            }
        )
    easiest = sorted(group_summary, key=lambda row: float(row["mean_CPCC"]), reverse=True)[:3]
    hardest = sorted(group_summary, key=lambda row: float(row["mean_CPCC"]))[:3]
    return "\n".join(
        [
            f"# {group_col_name} 摘要",
            "",
            "## 分组均值",
            markdown_table(group_summary, [group_col_name, "mean_CPCC", "mean_PDR", "mean_EFI", "mean_FFR", "mean_F1R"]),
            "",
            "## CPCC 最高分组",
            markdown_table(easiest, [group_col_name, "mean_CPCC", "mean_PDR", "mean_EFI", "mean_FFR", "mean_F1R"]),
            "",
            "## CPCC 最低分组",
            markdown_table(hardest, [group_col_name, "mean_CPCC", "mean_PDR", "mean_EFI", "mean_FFR", "mean_F1R"]),
            "",
        ]
    )


def main() -> int:
    status: dict[str, Any] = {
        "overall_ok": False,
        "aggregate_path": str(AGGREGATE_PATH),
        "audit_map_path": str(AUDIT_MAP_PATH),
        "total_rows": 0,
        "models": [],
        "outputs": [],
        "errors": [],
    }
    try:
        audit = load_audit_map()
        enriched_rows: list[dict[str, Any]] = []
        for row in read_jsonl(AGGREGATE_PATH):
            input_index = int(row["input_index"])
            if input_index not in audit:
                raise KeyError(f"input_index not found in audit map: {input_index}")
            merged = dict(row)
            merged.update(audit[input_index])
            enriched_rows.append(merged)
        status["total_rows"] = len(enriched_rows)
        status["models"] = sorted({row["tested_model"] for row in enriched_rows})

        overall_rows = build_group_rows(enriched_rows, "overall", lambda row: "all")
        fine_rows = build_group_rows(enriched_rows, "error_type", lambda row: row["error_type"])
        coarse_rows = build_group_rows(enriched_rows, "error_group", lambda row: row["error_group"])
        dataset_rows = build_group_rows(enriched_rows, "dataset", lambda row: row["dataset"])

        output_specs = [
            (OUTPUT_ROOT / "overall" / "model_dual_axis_metrics.csv", overall_rows),
            (OUTPUT_ROOT / "by_error_type" / "fine" / "model_dual_axis_by_error_type.csv", fine_rows),
            (OUTPUT_ROOT / "by_error_type" / "coarse" / "model_dual_axis_by_error_group.csv", coarse_rows),
            (OUTPUT_ROOT / "by_dataset" / "model_dual_axis_by_dataset.csv", dataset_rows),
        ]
        for path, rows in output_specs:
            atomic_write_csv(path, rows, FIELDNAMES)
            status["outputs"].append(str(path))

        summaries = [
            (OUTPUT_ROOT / "overall" / "summary.md", build_overall_summary(overall_rows)),
            (
                OUTPUT_ROOT / "by_error_type" / "fine" / "summary.md",
                summarize_group_difficulty(fine_rows, "error_type"),
            ),
            (
                OUTPUT_ROOT / "by_error_type" / "coarse" / "summary.md",
                summarize_group_difficulty(coarse_rows, "error_group"),
            ),
            (
                OUTPUT_ROOT / "by_dataset" / "summary.md",
                summarize_group_difficulty(dataset_rows, "dataset"),
            ),
        ]
        for path, text in summaries:
            atomic_write_text(path, text)
            status["outputs"].append(str(path))

        expected_total = len(status["models"]) * len(audit)
        if status["total_rows"] != expected_total:
            status["errors"].append(f"Expected {expected_total} aggregate rows, got {status['total_rows']}.")
        status["overall_ok"] = not status["errors"]
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
    finally:
        atomic_write_json(OUTPUT_ROOT / "step6_metrics_status.json", status)
    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
