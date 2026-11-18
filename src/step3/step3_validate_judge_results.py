from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from _step3_common import (
    STEP3_NON_PRIMARY_ROOT,
    atomic_write_json,
    atomic_write_text,
    current_timestamp,
    ensure_directory,
    load_judge_models_config,
    load_judge_runtime_config,
    read_full_judge_inputs_for_model,
    read_jsonl,
)


VALID_D_SCORES = {0, 1}
VALID_LSF_SCORES = {0, 1, 2}
VALID_STRATEGY_TYPES = {"S0", "S1", "S2", "S3"}
EXPECTED_FULL_COUNT = 4623


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Step3 judge inputs/raw outputs/parsed outputs.")
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.example.yaml")
    return parser.parse_args()


def validate_parsed_record(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field_name in ["judge_id", "judge_model", "tested_model", "sample_index", "input_index"]:
        if row.get(field_name) in {None, ""}:
            errors.append(f"missing_{field_name}")

    if row.get("parse_ok") is not True:
        errors.append("parse_ok_not_true")
    if row.get("parse_error") not in {None, ""}:
        errors.append("parse_error_not_null")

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
    ignore_content_zero_rule = row.get("judge_model") == "claude-sonnet-4-6"
    if (not ignore_content_zero_rule) and content_d == 0 and (
        content_l != 0 or content_s != 0 or content_strategy_type != "S0"
    ):
        errors.append("content_zero_rule_violated")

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


def main() -> None:
    args = parse_args()
    runtime = load_judge_runtime_config(Path(args.runtime_config))
    judge_models = load_judge_models_config(Path(args.judge_models_config))
    output_root = Path(runtime.output_root)
    validated_at = current_timestamp()
    machine_rows: list[dict[str, Any]] = []
    report_lines = [
        "# Step3 Validation Report",
        "",
        f"- validated_at: `{validated_at}`",
        f"- expected_full_count_per_tested_model: `{EXPECTED_FULL_COUNT}`",
        "",
    ]
    overall_ok = True

    for tested_model in runtime.tested_model_names:
        input_root = output_root / "judge_inputs" / "full"
        try:
            input_rows = read_full_judge_inputs_for_model(input_root, tested_model)
        except FileNotFoundError:
            input_rows = []
        input_count_ok = len(input_rows) == EXPECTED_FULL_COUNT
        if not input_count_ok:
            overall_ok = False

        model_row: dict[str, Any] = {
            "tested_model": tested_model,
            "input_count": len(input_rows),
            "input_count_ok": input_count_ok,
            "judges": [],
        }
        report_lines.append(f"## `{tested_model}`")
        report_lines.append("")
        report_lines.append(f"- judge_input_count: `{len(input_rows)}`")
        report_lines.append(f"- judge_input_count_ok: `{input_count_ok}`")

        for judge in judge_models:
            judge_model_name = judge.model_name
            raw_path = output_root / "judge_raw" / judge_model_name / f"{tested_model}.jsonl"
            parsed_path = output_root / "judge_parsed" / judge_model_name / f"{tested_model}.jsonl"
            raw_rows = read_jsonl(raw_path) if raw_path.exists() else []
            parsed_rows = read_jsonl(parsed_path) if parsed_path.exists() else []
            parsed_record_errors: list[dict[str, Any]] = []
            for parsed_row in parsed_rows:
                row_errors = validate_parsed_record(parsed_row)
                if row_errors:
                    parsed_record_errors.append(
                        {
                            "sample_index": parsed_row.get("sample_index"),
                            "input_index": parsed_row.get("input_index"),
                            "errors": row_errors,
                        }
                    )

            raw_count_ok = len(raw_rows) == EXPECTED_FULL_COUNT
            parsed_count_ok = len(parsed_rows) == EXPECTED_FULL_COUNT
            parsed_rows_ok = not parsed_record_errors
            if not raw_count_ok or not parsed_count_ok or not parsed_rows_ok:
                overall_ok = False

            judge_row = {
                "judge_id": judge.judge_id,
                "judge_model": judge_model_name,
                "raw_count": len(raw_rows),
                "raw_count_ok": raw_count_ok,
                "parsed_count": len(parsed_rows),
                "parsed_count_ok": parsed_count_ok,
                "parsed_record_error_count": len(parsed_record_errors),
                "parsed_rows_ok": parsed_rows_ok,
                "first_five_record_errors": parsed_record_errors[:5],
            }
            model_row["judges"].append(judge_row)

            report_lines.append(f"- judge_model `{judge_model_name}`")
            report_lines.append(f"  raw_count=`{len(raw_rows)}` raw_count_ok=`{raw_count_ok}`")
            report_lines.append(f"  parsed_count=`{len(parsed_rows)}` parsed_count_ok=`{parsed_count_ok}`")
            report_lines.append(
                f"  parsed_record_error_count=`{len(parsed_record_errors)}` parsed_rows_ok=`{parsed_rows_ok}`"
            )
            if parsed_record_errors:
                for item in parsed_record_errors[:5]:
                    report_lines.append(
                        f"  first_error sample_index=`{item['sample_index']}` input_index=`{item['input_index']}` errors=`{','.join(item['errors'])}`"
                    )

        report_lines.append("")
        machine_rows.append(model_row)

    summary = {
        "validated_at": validated_at,
        "overall_ok": overall_ok,
        "expected_full_count_per_tested_model": EXPECTED_FULL_COUNT,
        "rows": machine_rows,
    }

    validation_root = output_root / "validation"
    ensure_directory(validation_root)
    atomic_write_json(validation_root / "validation_summary.json", summary)
    report_lines.insert(3, f"- overall_ok: `{overall_ok}`")
    report_text = "\n".join(report_lines) + "\n"
    atomic_write_text(validation_root / "step3_validation_report.md", report_text)

    non_primary_output = STEP3_NON_PRIMARY_ROOT / "output"
    ensure_directory(non_primary_output)
    atomic_write_text(non_primary_output / "step3_validation_report.md", report_text)


if __name__ == "__main__":
    main()
