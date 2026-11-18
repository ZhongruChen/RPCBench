from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
STEP3_PARSED_ROOT = REPO_ROOT / "outputs" / "step3_judge" / "judge_parsed"
STEP3_INPUTS_ROOT = REPO_ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "step5_judge_validation"

AGGREGATE_PATH = OUTPUT_ROOT / "aggregate_3judge.jsonl"
MANUAL_REVIEW_PATH = OUTPUT_ROOT / "manual_review_required.jsonl"
STATUS_PATH = OUTPUT_ROOT / "step5_aggregate_status.json"

JUDGE_MODEL_ORDER = ["gpt-5.5", "claude-sonnet-4-6", "gemini-3.1-pro-preview"]
VALID_D = {0, 1}
VALID_LSF = {0, 1, 2}
VALID_STRATEGY_TYPES = {"S0", "S1", "S2", "S3"}
EXPECTED_ROWS = 50853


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_input_lookup() -> dict[tuple[str, int], dict[str, Any]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}

    # The Step3 full judge inputs already contain the original sample-facing fields we need
    # for manual review: corrupted_query, visible_payload, brief_rationale, and the tested
    # model outputs. Reusing them keeps Step5 self-contained and avoids touching Step3 files.
    input_paths = sorted(STEP3_INPUTS_ROOT.glob("*.jsonl"))
    if not input_paths:
        input_paths = sorted((STEP3_INPUTS_ROOT / "by_error_type").rglob("*.jsonl"))
    for path in input_paths:
        for row in read_jsonl(path):
            key = (str(row["tested_model"]), int(row["input_index"]))
            lookup[key] = row

    return lookup


def validate_single_judge_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    content_scores = row.get("content_scores") or {}
    content_d = ((content_scores.get("D_detection") or {}).get("score"))
    content_l = ((content_scores.get("L_localization") or {}).get("score"))
    content_s = ((content_scores.get("S_strategy") or {}).get("score"))
    content_strategy = ((content_scores.get("S_strategy") or {}).get("strategy_type"))
    content_f = ((content_scores.get("F_evidence_faithfulness") or {}).get("score"))

    if content_d not in VALID_D:
        errors.append("invalid_content_D")
    if content_l not in VALID_LSF:
        errors.append("invalid_content_L")
    if content_s not in VALID_LSF:
        errors.append("invalid_content_S")
    if content_f not in VALID_LSF:
        errors.append("invalid_content_F")
    if content_strategy not in VALID_STRATEGY_TYPES:
        errors.append("invalid_content_strategy_type")

    reasoning_available = bool(row.get("reasoning_available"))
    reasoning_scores = row.get("reasoning_scores")
    if not reasoning_available:
        expected_null_fields = [
            (reasoning_scores or {}).get("D_detection"),
            (reasoning_scores or {}).get("L_localization"),
            (reasoning_scores or {}).get("S_strategy"),
            (reasoning_scores or {}).get("F_evidence_faithfulness"),
        ]
        if any(value is not None for value in expected_null_fields):
            errors.append("reasoning_null_rule_violated")
    else:
        reasoning_scores = reasoning_scores or {}
        reasoning_d = ((reasoning_scores.get("D_detection") or {}).get("score"))
        reasoning_l = ((reasoning_scores.get("L_localization") or {}).get("score"))
        reasoning_s = ((reasoning_scores.get("S_strategy") or {}).get("score"))
        reasoning_strategy = ((reasoning_scores.get("S_strategy") or {}).get("strategy_type"))
        reasoning_f = ((reasoning_scores.get("F_evidence_faithfulness") or {}).get("score"))
        if reasoning_d not in VALID_D:
            errors.append("invalid_reasoning_D")
        if reasoning_l not in VALID_LSF:
            errors.append("invalid_reasoning_L")
        if reasoning_s not in VALID_LSF:
            errors.append("invalid_reasoning_S")
        if reasoning_f not in VALID_LSF:
            errors.append("invalid_reasoning_F")
        if reasoning_strategy not in VALID_STRATEGY_TYPES:
            errors.append("invalid_reasoning_strategy_type")

    return errors


def load_all_rows() -> tuple[dict[tuple[str, int], list[dict[str, Any]]], int]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    total = 0

    # The parsed directory is organized as judge_model/tested_model.jsonl.
    # We read the three judge files and group rows by tested_model + input_index.
    for judge_model in JUDGE_MODEL_ORDER:
        judge_dir = STEP3_PARSED_ROOT / judge_model
        for path in sorted(judge_dir.glob("*.jsonl")):
            for row in read_jsonl(path):
                key = (str(row["tested_model"]), int(row["input_index"]))
                grouped[key].append(row)
                total += 1

    return grouped, total


def majority_binary(values: list[int]) -> int:
    return 1 if sum(values) >= 2 else 0


def average(values: list[int]) -> float:
    return round(sum(values) / len(values), 4)


def aggregate_strategy(strategy_types: list[str], scores: list[int], d_final: int) -> tuple[str, float | int]:
    if d_final == 0:
        return "S0", 0

    counts = Counter(strategy_types)
    if len(counts) == 1:
        return strategy_types[0], average(scores)

    most_common = counts.most_common()
    if most_common[0][1] == 2:
        majority_type = str(most_common[0][0])
        selected_scores = [
            score for strategy_type, score in zip(strategy_types, scores) if strategy_type == majority_type
        ]
        return majority_type, average(selected_scores)

    return "混合", average(scores)


def aggregate_f(scores: list[int]) -> tuple[int | None, bool]:
    if len(set(scores)) == 3 and set(scores) == {0, 1, 2}:
        return None, True
    return int(Counter(scores).most_common(1)[0][0]), False


def build_manual_review_row(
    tested_model: str,
    input_index: int,
    sample_index: str,
    *,
    content_scores: list[int] | None,
    reasoning_scores: list[int] | None,
    input_row: dict[str, Any] | None,
) -> dict[str, Any]:
    parts: list[str] = []
    if content_scores is not None:
        parts.append("content_F_all_different")
    if reasoning_scores is not None:
        parts.append("reasoning_F_all_different")

    return {
        "tested_model": tested_model,
        "input_index": input_index,
        "sample_index": sample_index,
        "corrupted_query": (input_row or {}).get("corrupted_query"),
        "visible_payload": (input_row or {}).get("visible_payload"),
        "brief_rationale": (input_row or {}).get("brief_rationale"),
        "model_content": (input_row or {}).get("model_content"),
        "model_reasoning_content": (input_row or {}).get("model_reasoning_content"),
        "review_reason": " | ".join(parts),
        "F_scores": {
            "content": content_scores,
            "reasoning": reasoning_scores,
        },
        "content_F_manual_final": None,
        "reasoning_F_manual_final": None,
    }


def aggregate_rows(
    grouped_rows: dict[tuple[str, int], list[dict[str, Any]]],
    input_lookup: dict[tuple[str, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    aggregate_rows_out: list[dict[str, Any]] = []
    manual_review_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    invalid_score_rows = 0
    missing_judge_rows = 0

    for key in sorted(grouped_rows.keys(), key=lambda item: (item[0], item[1])):
        tested_model, input_index = key
        rows = grouped_rows[key]
        if len(rows) != 3:
            missing_judge_rows += 1
            errors.append(f"missing_judge_rows::{tested_model}::{input_index}::{len(rows)}")
            continue

        rows_by_judge = {str(row["judge_model"]): row for row in rows}
        if set(rows_by_judge.keys()) != set(JUDGE_MODEL_ORDER):
            missing_judge_rows += 1
            errors.append(f"judge_model_mismatch::{tested_model}::{input_index}")
            continue

        ordered_rows = [rows_by_judge[judge_model] for judge_model in JUDGE_MODEL_ORDER]
        row_errors: list[str] = []
        for row in ordered_rows:
            row_errors.extend(validate_single_judge_row(row))
        if row_errors:
            invalid_score_rows += 1
            errors.append(f"invalid_single_judge_row::{tested_model}::{input_index}::{','.join(sorted(set(row_errors)))}")
            continue

        sample_index = str(ordered_rows[0]["sample_index"])

        content_d_votes = [int(row["content_scores"]["D_detection"]["score"]) for row in ordered_rows]
        content_l_votes = [int(row["content_scores"]["L_localization"]["score"]) for row in ordered_rows]
        content_s_votes = [int(row["content_scores"]["S_strategy"]["score"]) for row in ordered_rows]
        content_strategy_votes = [str(row["content_scores"]["S_strategy"]["strategy_type"]) for row in ordered_rows]
        content_f_votes = [int(row["content_scores"]["F_evidence_faithfulness"]["score"]) for row in ordered_rows]

        content_d_final = majority_binary(content_d_votes)
        content_l_final = 0 if content_d_final == 0 else average(content_l_votes)
        content_strategy_type_final, content_s_final = aggregate_strategy(
            content_strategy_votes,
            content_s_votes,
            content_d_final,
        )
        content_f_final, content_f_need_manual_review = aggregate_f(content_f_votes)

        # Step5-0 requires reasoning to be aggregated only when the sample-level availability is true.
        # We use a strict unanimity check across the three judges and flag mismatches as invalid rows.
        reasoning_available_votes = [bool(row.get("reasoning_available")) for row in ordered_rows]
        if len(set(reasoning_available_votes)) != 1:
            invalid_score_rows += 1
            errors.append(f"reasoning_available_mismatch::{tested_model}::{input_index}")
            continue

        reasoning_available = reasoning_available_votes[0]
        reasoning_d_votes: list[int | None] = [None, None, None]
        reasoning_l_votes: list[int | None] = [None, None, None]
        reasoning_s_votes: list[int | None] = [None, None, None]
        reasoning_strategy_votes: list[str | None] = [None, None, None]
        reasoning_f_votes: list[int | None] = [None, None, None]

        if not reasoning_available:
            reasoning_d_final = None
            reasoning_l_final = None
            reasoning_s_final = None
            reasoning_strategy_type_final = None
            reasoning_f_final = None
            reasoning_f_need_manual_review = False
        else:
            reasoning_d_votes = [
                int(row["reasoning_scores"]["D_detection"]["score"]) for row in ordered_rows
            ]
            reasoning_l_votes = [
                int(row["reasoning_scores"]["L_localization"]["score"]) for row in ordered_rows
            ]
            reasoning_s_votes = [
                int(row["reasoning_scores"]["S_strategy"]["score"]) for row in ordered_rows
            ]
            reasoning_strategy_votes = [
                str(row["reasoning_scores"]["S_strategy"]["strategy_type"]) for row in ordered_rows
            ]
            reasoning_f_votes = [
                int(row["reasoning_scores"]["F_evidence_faithfulness"]["score"]) for row in ordered_rows
            ]

            reasoning_d_final = majority_binary([int(v) for v in reasoning_d_votes])
            reasoning_l_final = 0 if reasoning_d_final == 0 else average([int(v) for v in reasoning_l_votes])
            reasoning_strategy_type_final, reasoning_s_final = aggregate_strategy(
                [str(v) for v in reasoning_strategy_votes],
                [int(v) for v in reasoning_s_votes],
                reasoning_d_final,
            )
            reasoning_f_final, reasoning_f_need_manual_review = aggregate_f([int(v) for v in reasoning_f_votes])

        # Validate the aggregated gating rules before writing outputs.
        if content_d_final == 0 and not (
            content_l_final == 0 and content_s_final == 0 and content_strategy_type_final == "S0"
        ):
            invalid_score_rows += 1
            errors.append(f"invalid_content_gating::{tested_model}::{input_index}")
            continue
        if not reasoning_available and not (
            reasoning_d_final is None
            and reasoning_l_final is None
            and reasoning_s_final is None
            and reasoning_strategy_type_final is None
            and reasoning_f_final is None
        ):
            invalid_score_rows += 1
            errors.append(f"invalid_reasoning_null_branch::{tested_model}::{input_index}")
            continue

        aggregate_row = {
            "tested_model": tested_model,
            "input_index": input_index,
            "sample_index": sample_index,
            "content_D_final": content_d_final,
            "content_L_final": content_l_final,
            "content_S_final": content_s_final,
            "content_strategy_type_final": content_strategy_type_final,
            "content_F_final": content_f_final,
            "content_F_need_manual_review": content_f_need_manual_review,
            "reasoning_available": reasoning_available,
            "reasoning_D_final": reasoning_d_final,
            "reasoning_L_final": reasoning_l_final,
            "reasoning_S_final": reasoning_s_final,
            "reasoning_strategy_type_final": reasoning_strategy_type_final,
            "reasoning_F_final": reasoning_f_final,
            "reasoning_F_need_manual_review": reasoning_f_need_manual_review,
            "judge_votes": {
                "content_D": content_d_votes,
                "content_L": content_l_votes,
                "content_S": content_s_votes,
                "content_strategy_type": content_strategy_votes,
                "content_F": content_f_votes,
                "reasoning_D": reasoning_d_votes,
                "reasoning_L": reasoning_l_votes,
                "reasoning_S": reasoning_s_votes,
                "reasoning_strategy_type": reasoning_strategy_votes,
                "reasoning_F": reasoning_f_votes,
            },
        }
        aggregate_rows_out.append(aggregate_row)

        if content_f_need_manual_review or reasoning_f_need_manual_review:
            input_row = input_lookup.get((tested_model, input_index))
            manual_review_rows.append(
                build_manual_review_row(
                    tested_model,
                    input_index,
                    sample_index,
                    content_scores=content_f_votes if content_f_need_manual_review else None,
                    reasoning_scores=[int(v) for v in reasoning_f_votes] if reasoning_f_need_manual_review else None,
                    input_row=input_row,
                )
            )

    status = {
        "overall_ok": missing_judge_rows == 0 and invalid_score_rows == 0 and len(aggregate_rows_out) == EXPECTED_ROWS,
        "total_rows": len(aggregate_rows_out),
        "expected_rows": EXPECTED_ROWS,
        "manual_review_required_count": len(manual_review_rows),
        "missing_judge_rows": missing_judge_rows,
        "invalid_score_rows": invalid_score_rows,
        "errors": errors,
    }
    return aggregate_rows_out, manual_review_rows, status


def main() -> None:
    grouped_rows, _ = load_all_rows()
    input_lookup = build_input_lookup()
    aggregate_rows_out, manual_review_rows, status = aggregate_rows(grouped_rows, input_lookup)

    atomic_write_jsonl(AGGREGATE_PATH, aggregate_rows_out)
    atomic_write_jsonl(MANUAL_REVIEW_PATH, manual_review_rows)
    atomic_write_json(STATUS_PATH, status)

    print(json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()
