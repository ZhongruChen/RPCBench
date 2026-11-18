from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Running this file from src/step4 makes Python resolve imports from src/step4 by
# default. Add src explicitly so the shared step3 package remains importable.
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from step3._step3_common import (
    REPO_ROOT,
    TESTED_MODEL_ORDER,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    current_timestamp,
    ensure_directory,
    load_judge_models_config,
    load_judge_runtime_config,
    log_progress,
    normalize_reasoning_content,
    read_full_judge_inputs_for_model,
    read_jsonl,
)


VALID_D_SCORES = {0, 1}
VALID_LSF_SCORES = {0, 1, 2}
VALID_STRATEGY_TYPES = {"S0", "S1", "S2", "S3"}
EXPECTED_COUNT_PER_TESTED_MODEL = 4623


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate three independent Step3 judge scores into sample-level final scores."
    )
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.example.yaml")
    parser.add_argument("--output-root", default="outputs/step4_aggregate")
    return parser.parse_args()


def round_average(values: list[int]) -> float:
    return round(sum(values) / len(values), 4)


def validate_single_judge_row_for_step4(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    content_scores = row.get("content_scores") or {}
    content_d = ((content_scores.get("D_detection") or {}).get("score"))
    content_l = ((content_scores.get("L_localization") or {}).get("score"))
    content_s = ((content_scores.get("S_strategy") or {}).get("score"))
    content_strategy_type = ((content_scores.get("S_strategy") or {}).get("strategy_type"))
    content_f = ((content_scores.get("F_evidence_faithfulness") or {}).get("score"))

    if content_d not in VALID_D_SCORES:
        errors.append("invalid_content_D")
    if content_l not in VALID_LSF_SCORES:
        errors.append("invalid_content_L")
    if content_s not in VALID_LSF_SCORES:
        errors.append("invalid_content_S")
    if content_f not in VALID_LSF_SCORES:
        errors.append("invalid_content_F")
    if content_strategy_type not in VALID_STRATEGY_TYPES:
        errors.append("invalid_content_strategy_type")

    reasoning_available = bool(row.get("reasoning_available"))
    reasoning_scores = row.get("reasoning_scores") or {}
    if not reasoning_available:
        for field_name in [
            "D_detection",
            "L_localization",
            "S_strategy",
            "F_evidence_faithfulness",
        ]:
            if reasoning_scores.get(field_name) is not None:
                errors.append("reasoning_null_rule_violated")
                break
    else:
        reasoning_d = ((reasoning_scores.get("D_detection") or {}).get("score"))
        reasoning_l = ((reasoning_scores.get("L_localization") or {}).get("score"))
        reasoning_s = ((reasoning_scores.get("S_strategy") or {}).get("score"))
        reasoning_strategy_type = ((reasoning_scores.get("S_strategy") or {}).get("strategy_type"))
        reasoning_f = ((reasoning_scores.get("F_evidence_faithfulness") or {}).get("score"))
        if reasoning_d not in VALID_D_SCORES:
            errors.append("invalid_reasoning_D")
        if reasoning_l not in VALID_LSF_SCORES:
            errors.append("invalid_reasoning_L")
        if reasoning_s not in VALID_LSF_SCORES:
            errors.append("invalid_reasoning_S")
        if reasoning_f not in VALID_LSF_SCORES:
            errors.append("invalid_reasoning_F")
        if reasoning_strategy_type not in VALID_STRATEGY_TYPES:
            errors.append("invalid_reasoning_strategy_type")

    return errors


def majority_binary(values: list[int]) -> int:
    return 1 if sum(values) >= 2 else 0


def majority_binary_available(values: list[int]) -> int:
    # When one judge declined to score reasoning even though reasoning text exists, aggregate using
    # the available votes only. A strict majority keeps 2-way ties conservative.
    return 1 if sum(values) > (len(values) / 2.0) else 0


def aggregate_strategy(strategy_types: list[str], scores: list[int], *, d_final: int) -> tuple[str | None, float | int]:
    if d_final == 0:
        return "S0", 0
    counts = Counter(strategy_types)
    if len(counts) == 1:
        return strategy_types[0], round_average(scores)
    most_common = counts.most_common()
    if most_common[0][1] == 2:
        majority_type = most_common[0][0]
        selected_scores = [score for strategy_type, score in zip(strategy_types, scores) if strategy_type == majority_type]
        return majority_type, round_average(selected_scores)
    return "multi", round_average(scores)


def aggregate_f(scores: list[int]) -> tuple[int | None, bool]:
    counts = Counter(scores)
    if len(counts) == 3 and set(scores) == {0, 1, 2}:
        return None, True
    majority_score, _ = counts.most_common(1)[0]
    return int(majority_score), False


def aggregate_f_available(scores: list[int]) -> tuple[int | None, bool]:
    counts = Counter(scores)
    if len(scores) == 3 and len(counts) == 3 and set(scores) == {0, 1, 2}:
        return None, True
    if len(scores) == 2 and len(counts) == 2:
        return None, True
    majority_score, _ = counts.most_common(1)[0]
    return int(majority_score), False


def aggregate_reasoning_branch(
    rows_in_judge_order: list[dict[str, Any]],
    *,
    reasoning_available: bool,
) -> dict[str, Any]:
    if not reasoning_available:
        return {
            "reasoning_available": False,
            "reasoning_D_final": None,
            "reasoning_L_final": None,
            "reasoning_S_final": None,
            "reasoning_strategy_type_final": None,
            "reasoning_F_final": None,
            "reasoning_F_need_manual_review": False,
            "reasoning_votes": {
                "reasoning_D": [None, None, None],
                "reasoning_L": [None, None, None],
                "reasoning_S": [None, None, None],
                "reasoning_strategy_type": [None, None, None],
                "reasoning_F": [None, None, None],
            },
        }

    reasoning_d_votes_full: list[int | None] = []
    reasoning_l_votes_full: list[int | None] = []
    reasoning_s_votes_full: list[int | None] = []
    reasoning_strategy_votes_full: list[str | None] = []
    reasoning_f_votes_full: list[int | None] = []
    available_reasoning_rows: list[dict[str, Any]] = []
    for row in rows_in_judge_order:
        if row.get("reasoning_available"):
            available_reasoning_rows.append(row)
            reasoning_d_votes_full.append(int(row["reasoning_scores"]["D_detection"]["score"]))
            reasoning_l_votes_full.append(int(row["reasoning_scores"]["L_localization"]["score"]))
            reasoning_s_votes_full.append(int(row["reasoning_scores"]["S_strategy"]["score"]))
            reasoning_strategy_votes_full.append(str(row["reasoning_scores"]["S_strategy"]["strategy_type"]))
            reasoning_f_votes_full.append(int(row["reasoning_scores"]["F_evidence_faithfulness"]["score"]))
        else:
            reasoning_d_votes_full.append(None)
            reasoning_l_votes_full.append(None)
            reasoning_s_votes_full.append(None)
            reasoning_strategy_votes_full.append(None)
            reasoning_f_votes_full.append(None)

    available_reasoning_d_votes = [int(value) for value in reasoning_d_votes_full if value is not None]
    available_reasoning_l_votes = [int(value) for value in reasoning_l_votes_full if value is not None]
    available_reasoning_s_votes = [int(value) for value in reasoning_s_votes_full if value is not None]
    available_reasoning_strategy_votes = [str(value) for value in reasoning_strategy_votes_full if value is not None]
    available_reasoning_f_votes = [int(value) for value in reasoning_f_votes_full if value is not None]

    reasoning_d_final = majority_binary_available(available_reasoning_d_votes)
    reasoning_l_final: float | int | None = (
        0 if reasoning_d_final == 0 else round_average(available_reasoning_l_votes)
    )
    reasoning_strategy_type_final, reasoning_s_final = aggregate_strategy(
        available_reasoning_strategy_votes,
        available_reasoning_s_votes,
        d_final=reasoning_d_final,
    )
    reasoning_f_final, reasoning_f_need_manual_review = aggregate_f_available(available_reasoning_f_votes)

    return {
        "reasoning_available": True,
        "reasoning_D_final": reasoning_d_final,
        "reasoning_L_final": reasoning_l_final,
        "reasoning_S_final": reasoning_s_final,
        "reasoning_strategy_type_final": reasoning_strategy_type_final,
        "reasoning_F_final": reasoning_f_final,
        "reasoning_F_need_manual_review": reasoning_f_need_manual_review,
        "reasoning_votes": {
            "reasoning_D": reasoning_d_votes_full,
            "reasoning_L": reasoning_l_votes_full,
            "reasoning_S": reasoning_s_votes_full,
            "reasoning_strategy_type": reasoning_strategy_votes_full,
            "reasoning_F": reasoning_f_votes_full,
        },
        "reasoning_available_vote_count": len(available_reasoning_rows),
    }


def load_judge_parsed_rows(
    *,
    output_root: Path,
    judge_model_name: str,
    tested_model: str,
) -> dict[tuple[str, int], dict[str, Any]]:
    parsed_path = output_root / "judge_parsed" / judge_model_name / f"{tested_model}.jsonl"
    rows = read_jsonl(parsed_path)
    return {
        (str(row.get("sample_index")), int(row.get("input_index"))): row
        for row in rows
    }


def build_manual_review_row(
    *,
    input_row: dict[str, Any],
    review_reason_parts: list[str],
    content_f_scores: list[int],
    reasoning_f_scores: list[int] | None,
    judge_ids: list[str],
) -> dict[str, Any]:
    manual_row = {
        "tested_model": input_row["tested_model"],
        "input_index": int(input_row["input_index"]),
        "sample_index": input_row["sample_index"],
        "corrupted_query": input_row.get("corrupted_query"),
        "brief_rationale": input_row.get("brief_rationale"),
        "model_content": input_row.get("model_content"),
        "model_reasoning_content": input_row.get("model_reasoning_content"),
        "review_reason": " | ".join(review_reason_parts),
        "judge_ids": judge_ids,
        "F_scores": {
            "content": content_f_scores,
            "reasoning": reasoning_f_scores,
        },
        "content_F_scores": content_f_scores,
        "reasoning_F_scores": reasoning_f_scores,
    }
    return manual_row


def main() -> None:
    args = parse_args()
    runtime = load_judge_runtime_config(Path(args.runtime_config))
    judge_models = load_judge_models_config(Path(args.judge_models_config))
    step3_output_root = Path(runtime.output_root)
    output_root = REPO_ROOT / args.output_root
    ensure_directory(output_root)

    log_progress(
        "Step4 aggregation starting: auditing Step3 parsed rows and building 3-judge aggregate outputs.",
        live_console_path=Path(runtime.live_console_log),
    )

    judge_id_order = [judge.judge_id for judge in judge_models]
    judge_model_name_by_id = {judge.judge_id: judge.model_name for judge in judge_models}
    parsed_rows_by_judge_and_model: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = {}
    precheck_rows: list[dict[str, Any]] = []
    input_rows_by_tested_model: dict[str, list[dict[str, Any]]] = {}

    for tested_model in runtime.tested_model_names:
        input_rows = read_full_judge_inputs_for_model(
            step3_output_root / "judge_inputs" / "full", tested_model
        )
        input_rows_by_tested_model[tested_model] = input_rows
        row = {
            "tested_model": tested_model,
            "input_count": len(input_rows),
            "input_count_ok": len(input_rows) == EXPECTED_COUNT_PER_TESTED_MODEL,
            "judge_presence_ok": True,
            "invalid_single_judge_row_count": 0,
            "reasoning_available_mismatch_count": 0,
        }
        precheck_rows.append(row)

    for judge in judge_models:
        for tested_model in runtime.tested_model_names:
            parsed_rows_by_judge_and_model[(judge.judge_id, tested_model)] = load_judge_parsed_rows(
                output_root=step3_output_root,
                judge_model_name=judge.model_name,
                tested_model=tested_model,
            )

    aggregate_rows: list[dict[str, Any]] = []
    manual_review_rows: list[dict[str, Any]] = []
    precheck_issue_count = 0
    content_manual_review_count = 0
    reasoning_manual_review_count = 0

    precheck_row_by_model = {row["tested_model"]: row for row in precheck_rows}

    for tested_model in runtime.tested_model_names:
        for input_row in input_rows_by_tested_model[tested_model]:
            key = (str(input_row["sample_index"]), int(input_row["input_index"]))
            judge_rows_in_order: list[dict[str, Any]] = []
            missing_judges: list[str] = []
            invalid_judges: list[dict[str, Any]] = []
            for judge_id in judge_id_order:
                judge_row = parsed_rows_by_judge_and_model[(judge_id, tested_model)].get(key)
                if judge_row is None:
                    missing_judges.append(judge_id)
                    continue
                row_errors = validate_single_judge_row_for_step4(judge_row)
                if row_errors:
                    invalid_judges.append({"judge_id": judge_id, "errors": row_errors})
                judge_rows_in_order.append(judge_row)

            model_precheck = precheck_row_by_model[tested_model]
            if missing_judges:
                model_precheck["judge_presence_ok"] = False
                precheck_issue_count += 1
                continue
            if invalid_judges:
                model_precheck["invalid_single_judge_row_count"] += len(invalid_judges)
                precheck_issue_count += len(invalid_judges)
                continue

            reasoning_available_votes = [bool(row.get("reasoning_available")) for row in judge_rows_in_order]
            if len(set(reasoning_available_votes)) != 1:
                model_precheck["reasoning_available_mismatch_count"] += 1
            reasoning_available = normalize_reasoning_content(input_row.get("model_reasoning_content")) is not None

            content_d_votes = [int(row["content_scores"]["D_detection"]["score"]) for row in judge_rows_in_order]
            content_l_votes = [int(row["content_scores"]["L_localization"]["score"]) for row in judge_rows_in_order]
            content_s_votes = [int(row["content_scores"]["S_strategy"]["score"]) for row in judge_rows_in_order]
            content_strategy_votes = [str(row["content_scores"]["S_strategy"]["strategy_type"]) for row in judge_rows_in_order]
            content_f_votes = [int(row["content_scores"]["F_evidence_faithfulness"]["score"]) for row in judge_rows_in_order]

            content_d_final = majority_binary(content_d_votes)
            content_l_final: float | int = 0 if content_d_final == 0 else round_average(content_l_votes)
            content_strategy_type_final, content_s_final = aggregate_strategy(
                content_strategy_votes,
                content_s_votes,
                d_final=content_d_final,
            )
            content_f_final, content_f_need_manual_review = aggregate_f(content_f_votes)

            reasoning_aggregate = aggregate_reasoning_branch(
                judge_rows_in_order,
                reasoning_available=reasoning_available,
            )

            aggregate_row = {
                "tested_model": tested_model,
                "input_index": int(input_row["input_index"]),
                "sample_index": input_row["sample_index"],
                "content_D_final": content_d_final,
                "content_L_final": content_l_final,
                "content_S_final": content_s_final,
                "content_strategy_type_final": content_strategy_type_final,
                "content_F_final": content_f_final,
                "content_F_need_manual_review": content_f_need_manual_review,
                "reasoning_available": reasoning_aggregate["reasoning_available"],
                "reasoning_D_final": reasoning_aggregate["reasoning_D_final"],
                "reasoning_L_final": reasoning_aggregate["reasoning_L_final"],
                "reasoning_S_final": reasoning_aggregate["reasoning_S_final"],
                "reasoning_strategy_type_final": reasoning_aggregate["reasoning_strategy_type_final"],
                "reasoning_F_final": reasoning_aggregate["reasoning_F_final"],
                "reasoning_F_need_manual_review": reasoning_aggregate["reasoning_F_need_manual_review"],
                "judge_votes": {
                    "content_D": content_d_votes,
                    "content_L": content_l_votes,
                    "content_S": content_s_votes,
                    "content_strategy_type": content_strategy_votes,
                    "content_F": content_f_votes,
                    "reasoning_D": reasoning_aggregate["reasoning_votes"]["reasoning_D"],
                    "reasoning_L": reasoning_aggregate["reasoning_votes"]["reasoning_L"],
                    "reasoning_S": reasoning_aggregate["reasoning_votes"]["reasoning_S"],
                    "reasoning_strategy_type": reasoning_aggregate["reasoning_votes"]["reasoning_strategy_type"],
                    "reasoning_F": reasoning_aggregate["reasoning_votes"]["reasoning_F"],
                },
            }
            aggregate_rows.append(aggregate_row)

            review_reason_parts: list[str] = []
            reasoning_f_scores_for_manual: list[int] | None = None
            if content_f_need_manual_review:
                review_reason_parts.append("content_F_all_different")
                content_manual_review_count += 1
            if reasoning_aggregate["reasoning_F_need_manual_review"]:
                review_reason_parts.append("reasoning_F_all_different")
                reasoning_manual_review_count += 1
                reasoning_f_scores_for_manual = reasoning_aggregate["reasoning_votes"]["reasoning_F"]

            if review_reason_parts:
                manual_review_rows.append(
                    build_manual_review_row(
                        input_row=input_row,
                        review_reason_parts=review_reason_parts,
                        content_f_scores=content_f_votes,
                        reasoning_f_scores=reasoning_f_scores_for_manual,
                        judge_ids=judge_id_order,
                    )
                )

    aggregate_rows.sort(
        key=lambda row: (TESTED_MODEL_ORDER.index(row["tested_model"]), int(row["input_index"]))
    )
    manual_review_rows.sort(
        key=lambda row: (TESTED_MODEL_ORDER.index(row["tested_model"]), int(row["input_index"]))
    )

    aggregate_count_by_model = Counter(row["tested_model"] for row in aggregate_rows)
    manual_review_count_by_model = Counter(row["tested_model"] for row in manual_review_rows)

    output_checks: list[dict[str, Any]] = []
    output_issue_count = 0
    for tested_model in runtime.tested_model_names:
        aggregate_count = aggregate_count_by_model.get(tested_model, 0)
        aggregate_count_ok = aggregate_count == EXPECTED_COUNT_PER_TESTED_MODEL
        if not aggregate_count_ok:
            output_issue_count += 1
        output_checks.append(
            {
                "tested_model": tested_model,
                "aggregate_count": aggregate_count,
                "aggregate_count_ok": aggregate_count_ok,
                "manual_review_count": manual_review_count_by_model.get(tested_model, 0),
            }
        )

    expected_manual_review_count = content_manual_review_count + sum(
        1
        for row in aggregate_rows
        if (not row["content_F_need_manual_review"]) and row["reasoning_F_need_manual_review"]
    )
    manual_review_output_ok = len(manual_review_rows) == expected_manual_review_count
    if not manual_review_output_ok:
        output_issue_count += 1

    overall_ok = precheck_issue_count == 0 and output_issue_count == 0

    summary = {
        "aggregated_at": current_timestamp(),
        "overall_ok": overall_ok,
        "expected_count_per_tested_model": EXPECTED_COUNT_PER_TESTED_MODEL,
        "judge_count_per_sample": len(judge_models),
        "pre_aggregation_audit_passed": precheck_issue_count == 0,
        "pre_aggregation_audit": {
            "rows": precheck_rows,
            "issue_count": precheck_issue_count,
        },
        "output_validation": {
            "rows": output_checks,
            "issue_count": output_issue_count,
            "sample_level_aggregate_count": len(aggregate_rows),
            "manual_review_required_count": len(manual_review_rows),
            "manual_review_output_ok": manual_review_output_ok,
            "content_F_all_different_count": content_manual_review_count,
            "reasoning_F_all_different_count": reasoning_manual_review_count,
        },
    }

    atomic_write_jsonl(output_root / "sample_level_3judge_aggregate.jsonl", aggregate_rows)
    atomic_write_jsonl(output_root / "manual_review_required.jsonl", manual_review_rows)
    atomic_write_json(output_root / "aggregation_validation_summary.json", summary)

    report_lines = [
        "# Step4 Aggregate Summary",
        "",
        f"- aggregated_at: `{summary['aggregated_at']}`",
        f"- overall_ok: `{overall_ok}`",
        f"- pre_aggregation_audit_passed: `{summary['pre_aggregation_audit_passed']}`",
        f"- sample_level_aggregate_count: `{len(aggregate_rows)}`",
        f"- manual_review_required_count: `{len(manual_review_rows)}`",
        "",
        "## Pre-Aggregation Audit",
        "",
    ]
    for row in precheck_rows:
        report_lines.append(f"- `{row['tested_model']}`")
        report_lines.append(f"  input_count=`{row['input_count']}` input_count_ok=`{row['input_count_ok']}`")
        report_lines.append(f"  judge_presence_ok=`{row['judge_presence_ok']}`")
        report_lines.append(
            f"  invalid_single_judge_row_count=`{row['invalid_single_judge_row_count']}` "
            f"reasoning_available_mismatch_count=`{row['reasoning_available_mismatch_count']}`"
        )
    report_lines.extend(["", "## Output Validation", ""])
    for row in output_checks:
        report_lines.append(
            f"- `{row['tested_model']}` aggregate_count=`{row['aggregate_count']}` "
            f"aggregate_count_ok=`{row['aggregate_count_ok']}` manual_review_count=`{row['manual_review_count']}`"
        )
    atomic_write_text(output_root / "step4_aggregate_说明.md", "\n".join(report_lines) + "\n")

    log_progress(
        f"Step4 aggregation finished overall_ok={overall_ok} aggregate_rows={len(aggregate_rows)} "
        f"manual_review_rows={len(manual_review_rows)}.",
        live_console_path=Path(runtime.live_console_log),
    )


if __name__ == "__main__":
    main()
