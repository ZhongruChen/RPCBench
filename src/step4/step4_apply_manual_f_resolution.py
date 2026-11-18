from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
STEP4_ROOT = REPO_ROOT / "outputs" / "step4_aggregate"
NON_PRIMARY_ROOT = REPO_ROOT / "outputs" / "recovery" / "step4_aggregate"

AGGREGATE_PATH = STEP4_ROOT / "sample_level_3judge_aggregate.jsonl"
MANUAL_REVIEW_PATH = STEP4_ROOT / "manual_review_required.jsonl"
SUMMARY_PATH = STEP4_ROOT / "aggregation_validation_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply per-sample human-reviewed final F labels to Step4 aggregate outputs. "
            "This script reads explicit manual annotations instead of inferring resolutions "
            "from review_reason."
        )
    )
    parser.add_argument(
        "--manual-annotations",
        default="outputs/recovery/step4_aggregate/manual_f_annotations.jsonl",
        help="Per-sample human annotation file with explicit content/reasoning final F values.",
    )
    parser.add_argument(
        "--clear-unresolved-file",
        action="store_true",
        help="Clear outputs/step4_aggregate/manual_review_required.jsonl after all annotations are applied.",
    )
    return parser.parse_args()


def current_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8") as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(path, text)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def backup_current_outputs(backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(AGGREGATE_PATH, backup_dir / AGGREGATE_PATH.name)
    shutil.copy2(MANUAL_REVIEW_PATH, backup_dir / MANUAL_REVIEW_PATH.name)
    shutil.copy2(SUMMARY_PATH, backup_dir / SUMMARY_PATH.name)


def validate_manual_annotation_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    if "tested_model" not in row:
        errors.append("missing_tested_model")
    if "input_index" not in row:
        errors.append("missing_input_index")
    if "sample_index" not in row:
        errors.append("missing_sample_index")

    content_value = row.get("content_F_manual_final")
    reasoning_value = row.get("reasoning_F_manual_final")

    if content_value is not None and content_value not in {0, 1, 2}:
        errors.append("invalid_content_F_manual_final")
    if reasoning_value is not None and reasoning_value not in {0, 1, 2}:
        errors.append("invalid_reasoning_F_manual_final")

    if content_value is None and reasoning_value is None:
        errors.append("both_manual_values_missing")

    return errors


def build_annotation_lookup(
    annotation_rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    invalid_rows: list[dict[str, Any]] = []

    for row in annotation_rows:
        row_errors = validate_manual_annotation_row(row)
        if row_errors:
            invalid_rows.append({"row": row, "errors": row_errors})
            continue

        key = (str(row["tested_model"]), int(row["input_index"]))
        lookup[key] = row

    return lookup, invalid_rows


def apply_manual_resolution(
    aggregate_rows: list[dict[str, Any]],
    annotation_lookup: dict[tuple[str, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    updated_rows: list[dict[str, Any]] = []
    per_model_resolved = defaultdict(lambda: {"content": 0, "reasoning": 0})
    resolved_content_count = 0
    resolved_reasoning_count = 0
    remaining_manual_review_count = 0
    matched_annotation_count = 0

    # Apply only the explicit human-reviewed fields present in the annotation file.
    # This keeps the script faithful to a row-by-row manual review workflow.
    for row in aggregate_rows:
        tested_model = str(row["tested_model"])
        input_index = int(row["input_index"])
        annotation = annotation_lookup.get((tested_model, input_index))

        if annotation is not None:
            matched_annotation_count += 1

            if annotation.get("content_F_manual_final") is not None:
                row["content_F_final"] = int(annotation["content_F_manual_final"])
                row["content_F_need_manual_review"] = False
                resolved_content_count += 1
                per_model_resolved[tested_model]["content"] += 1

            if annotation.get("reasoning_F_manual_final") is not None:
                row["reasoning_F_final"] = int(annotation["reasoning_F_manual_final"])
                row["reasoning_F_need_manual_review"] = False
                resolved_reasoning_count += 1
                per_model_resolved[tested_model]["reasoning"] += 1

        if row.get("content_F_need_manual_review") or row.get("reasoning_F_need_manual_review"):
            remaining_manual_review_count += 1

        updated_rows.append(row)

    stats = {
        "matched_annotation_count": matched_annotation_count,
        "resolved_content_count": resolved_content_count,
        "resolved_reasoning_count": resolved_reasoning_count,
        "remaining_manual_review_count": remaining_manual_review_count,
        "per_model_resolved": per_model_resolved,
    }
    return updated_rows, stats


def build_updated_summary(old_summary: dict[str, Any], updated_rows: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    per_model_manual_remaining = Counter()
    for row in updated_rows:
        if row.get("content_F_need_manual_review") or row.get("reasoning_F_need_manual_review"):
            per_model_manual_remaining[str(row["tested_model"])] += 1

    summary = dict(old_summary)
    summary["aggregated_at"] = datetime.now().isoformat(timespec="seconds")
    summary["manual_resolution_applied"] = True
    summary["manual_resolution_policy"] = (
        "Final F values were updated from an explicit per-sample human annotation file. "
        "Content and reasoning branches are resolved independently only when the reviewer "
        "provided a concrete final label for that branch."
    )

    output_validation = dict(summary.get("output_validation", {}))
    rows = []
    for row in output_validation.get("rows", []):
        tested_model = str(row["tested_model"])
        row = dict(row)
        row["manual_review_count"] = int(per_model_manual_remaining.get(tested_model, 0))
        rows.append(row)

    output_validation["rows"] = rows
    output_validation["manual_review_required_count"] = int(stats["remaining_manual_review_count"])
    output_validation["manual_review_resolved_sample_count"] = int(stats["matched_annotation_count"])
    output_validation["manual_review_resolved_content_count"] = int(stats["resolved_content_count"])
    output_validation["manual_review_resolved_reasoning_count"] = int(stats["resolved_reasoning_count"])
    output_validation["manual_review_output_ok"] = stats["remaining_manual_review_count"] == 0
    summary["output_validation"] = output_validation
    return summary


def build_remaining_manual_rows(
    prior_manual_rows: list[dict[str, Any]],
    annotation_lookup: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    remaining_rows: list[dict[str, Any]] = []

    for row in prior_manual_rows:
        key = (str(row["tested_model"]), int(row["input_index"]))
        annotation = annotation_lookup.get(key)
        if annotation is None:
            remaining_rows.append(row)
            continue

        reason_tokens = {
            token.strip() for token in str(row.get("review_reason", "")).split("|") if token.strip()
        }
        content_done = (
            "content_F_all_different" not in reason_tokens
            or annotation.get("content_F_manual_final") is not None
        )
        reasoning_done = (
            "reasoning_F_all_different" not in reason_tokens
            or annotation.get("reasoning_F_manual_final") is not None
        )

        if not (content_done and reasoning_done):
            remaining_rows.append(row)

    return remaining_rows


def write_report(
    report_path: Path,
    *,
    backup_dir: Path,
    annotation_path: Path,
    annotation_rows: list[dict[str, Any]],
    stats: dict[str, Any],
    invalid_annotation_rows: list[dict[str, Any]],
) -> None:
    model_lines = []
    for tested_model in sorted(stats["per_model_resolved"].keys()):
        item = stats["per_model_resolved"][tested_model]
        model_lines.append(
            f"- `{tested_model}`: content_resolved=`{item['content']}`, reasoning_resolved=`{item['reasoning']}`"
        )

    lines = [
        "# Step4 Manual F Resolution Report",
        "",
        f"- applied_at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- annotation_path: `{annotation_path.as_posix()}`",
        f"- annotation_row_count: `{len(annotation_rows)}`",
        f"- invalid_annotation_row_count: `{len(invalid_annotation_rows)}`",
        f"- matched_annotation_count: `{stats['matched_annotation_count']}`",
        f"- resolved_content_F_count: `{stats['resolved_content_count']}`",
        f"- resolved_reasoning_F_count: `{stats['resolved_reasoning_count']}`",
        f"- remaining_manual_review_count: `{stats['remaining_manual_review_count']}`",
        f"- backup_dir: `{backup_dir.as_posix()}`",
        "",
        "## Per Tested Model",
        *model_lines,
    ]
    atomic_write_text(report_path, "\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    annotation_path = (REPO_ROOT / args.manual_annotations).resolve()
    timestamp = current_timestamp()
    backup_dir = NON_PRIMARY_ROOT / f"manual_f_resolution_backup_{timestamp}"
    report_path = NON_PRIMARY_ROOT / f"manual_f_resolution_report_{timestamp}.md"

    if not annotation_path.exists():
        raise FileNotFoundError(f"Manual annotation file not found: {annotation_path.as_posix()}")

    annotation_rows = load_jsonl(annotation_path)
    prior_manual_rows = load_jsonl(MANUAL_REVIEW_PATH) if MANUAL_REVIEW_PATH.exists() else []
    aggregate_rows = load_jsonl(AGGREGATE_PATH)
    old_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    annotation_lookup, invalid_annotation_rows = build_annotation_lookup(annotation_rows)
    if invalid_annotation_rows:
        raise ValueError(
            "Invalid manual annotation rows detected. Fix the annotation file before applying resolutions."
        )

    backup_current_outputs(backup_dir)

    updated_rows, stats = apply_manual_resolution(aggregate_rows, annotation_lookup)
    updated_summary = build_updated_summary(old_summary, updated_rows, stats)
    remaining_manual_rows = build_remaining_manual_rows(prior_manual_rows, annotation_lookup)

    atomic_write_jsonl(AGGREGATE_PATH, updated_rows)
    if args.clear_unresolved_file:
        atomic_write_text(MANUAL_REVIEW_PATH, "")
    else:
        atomic_write_jsonl(MANUAL_REVIEW_PATH, remaining_manual_rows)
    atomic_write_text(SUMMARY_PATH, json.dumps(updated_summary, ensure_ascii=False, indent=2) + "\n")
    write_report(
        report_path,
        backup_dir=backup_dir,
        annotation_path=annotation_path,
        annotation_rows=annotation_rows,
        stats=stats,
        invalid_annotation_rows=invalid_annotation_rows,
    )

    print(
        json.dumps(
            {
                "annotation_path": annotation_path.as_posix(),
                "annotation_row_count": len(annotation_rows),
                "matched_annotation_count": stats["matched_annotation_count"],
                "resolved_content_F_count": stats["resolved_content_count"],
                "resolved_reasoning_F_count": stats["resolved_reasoning_count"],
                "remaining_manual_review_count": stats["remaining_manual_review_count"],
                "backup_dir": backup_dir.as_posix(),
                "report_path": report_path.as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
