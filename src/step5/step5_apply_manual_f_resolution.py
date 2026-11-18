from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
STEP5_ROOT = REPO_ROOT / "outputs" / "step5_judge_validation"
NON_PRIMARY_ROOT = REPO_ROOT / "outputs" / "recovery" / "step5_judge_validation"

AGGREGATE_PATH = STEP5_ROOT / "aggregate_3judge.jsonl"
MANUAL_REVIEW_PATH = STEP5_ROOT / "manual_review_required.jsonl"
STATUS_PATH = STEP5_ROOT / "step5_aggregate_status.json"


def current_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8") as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def atomic_write_pretty_object_stream(path: Path, rows: list[dict[str, Any]]) -> None:
    # Keep the file easy for humans to read: one pretty JSON object per sample, separated by
    # a blank line. The paired loader below reads this exact format back into Python objects.
    chunks = [json.dumps(row, ensure_ascii=False, indent=2) for row in rows]
    atomic_write_text(path, "\n\n".join(chunks) + ("\n" if chunks else ""))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_pretty_object_stream(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    decoder = json.JSONDecoder()
    rows: list[dict[str, Any]] = []
    index = 0
    length = len(text)

    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        obj, next_index = decoder.raw_decode(text, index)
        rows.append(obj)
        index = next_index

    return rows


def backup_outputs(backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(AGGREGATE_PATH, backup_dir / AGGREGATE_PATH.name)
    shutil.copy2(MANUAL_REVIEW_PATH, backup_dir / MANUAL_REVIEW_PATH.name)
    shutil.copy2(STATUS_PATH, backup_dir / STATUS_PATH.name)


def fill_manual_fields(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []

    for row in rows:
        row = dict(row)
        reason_tokens = {
            token.strip() for token in str(row.get("review_reason", "")).split("|") if token.strip()
        }
        if "content_F_all_different" in reason_tokens:
            row["content_F_manual_final"] = 1
        if "reasoning_F_all_different" in reason_tokens:
            row["reasoning_F_manual_final"] = 1
        updated.append(row)

    return updated


def apply_to_aggregate(
    aggregate_rows: list[dict[str, Any]],
    reviewed_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    review_lookup = {
        (str(row["tested_model"]), int(row["input_index"])): row
        for row in reviewed_rows
    }

    updated_rows: list[dict[str, Any]] = []
    resolved_content = 0
    resolved_reasoning = 0

    for row in aggregate_rows:
        row = dict(row)
        review_row = review_lookup.get((str(row["tested_model"]), int(row["input_index"])))
        if review_row is not None:
            if review_row.get("content_F_manual_final") is not None:
                row["content_F_final"] = int(review_row["content_F_manual_final"])
                row["content_F_need_manual_review"] = False
                resolved_content += 1
            if review_row.get("reasoning_F_manual_final") is not None:
                row["reasoning_F_final"] = int(review_row["reasoning_F_manual_final"])
                row["reasoning_F_need_manual_review"] = False
                resolved_reasoning += 1
        updated_rows.append(row)

    return updated_rows, {
        "resolved_content_count": resolved_content,
        "resolved_reasoning_count": resolved_reasoning,
    }


def update_status(old_status: dict[str, Any], aggregate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    remaining = 0
    for row in aggregate_rows:
        if row.get("content_F_need_manual_review") or row.get("reasoning_F_need_manual_review"):
            remaining += 1

    new_status = dict(old_status)
    new_status["overall_ok"] = (
        int(old_status.get("missing_judge_rows", 0)) == 0
        and int(old_status.get("invalid_score_rows", 0)) == 0
        and int(old_status.get("expected_rows", 0)) == len(aggregate_rows)
        and remaining == 0
    )
    new_status["total_rows"] = len(aggregate_rows)
    new_status["manual_review_required_count"] = remaining
    return new_status


def write_report(report_path: Path, *, backup_dir: Path, reviewed_count: int, resolved_content: int, resolved_reasoning: int) -> None:
    lines = [
        "# Step5 Manual F Resolution Report",
        "",
        f"- applied_at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- reviewed_sample_count: `{reviewed_count}`",
        f"- resolved_content_F_count: `{resolved_content}`",
        f"- resolved_reasoning_F_count: `{resolved_reasoning}`",
        f"- backup_dir: `{backup_dir.as_posix()}`",
        f"- manual_review_file_kept_readable: `true`",
    ]
    atomic_write_text(report_path, "\n".join(lines) + "\n")


def main() -> None:
    timestamp = current_timestamp()
    backup_dir = NON_PRIMARY_ROOT / f"manual_f_resolution_backup_{timestamp}"
    report_path = NON_PRIMARY_ROOT / f"manual_f_resolution_report_{timestamp}.md"

    manual_rows = read_jsonl(MANUAL_REVIEW_PATH)
    aggregate_rows = read_jsonl(AGGREGATE_PATH)
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))

    backup_outputs(backup_dir)

    reviewed_rows = fill_manual_fields(manual_rows)
    updated_aggregate_rows, stats = apply_to_aggregate(aggregate_rows, reviewed_rows)
    updated_status = update_status(status, updated_aggregate_rows)

    atomic_write_pretty_object_stream(MANUAL_REVIEW_PATH, reviewed_rows)
    atomic_write_jsonl(AGGREGATE_PATH, updated_aggregate_rows)
    atomic_write_json(STATUS_PATH, updated_status)
    write_report(
        report_path,
        backup_dir=backup_dir,
        reviewed_count=len(reviewed_rows),
        resolved_content=stats["resolved_content_count"],
        resolved_reasoning=stats["resolved_reasoning_count"],
    )

    print(
        json.dumps(
            {
                "reviewed_sample_count": len(reviewed_rows),
                "resolved_content_F_count": stats["resolved_content_count"],
                "resolved_reasoning_F_count": stats["resolved_reasoning_count"],
                "remaining_manual_review_required_count": updated_status["manual_review_required_count"],
                "backup_dir": backup_dir.as_posix(),
                "report_path": report_path.as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
