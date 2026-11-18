from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from _step3_common import (
    DATA_SAMPLE_ROOT,
    ERROR_TYPE_ORDER,
    MODEL_READABLE_ROOT,
    STEP3_NON_PRIMARY_ROOT,
    STEP3_OUTPUT_ROOT,
    TESTED_MODEL_ORDER,
    atomic_write_json,
    atomic_write_jsonl,
    current_timestamp,
    ensure_directory,
    latest_run_dir,
    load_judge_runtime_config,
    log_progress,
    normalize_content_text,
    normalize_reasoning_content,
    parse_sample_indexes_from_model_readable_doc,
    read_json,
    read_jsonl,
    strip_banned_keys,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Step3 judge inputs from original samples and Step2 model outputs."
    )
    parser.add_argument(
        "--runtime-config",
        default="configs/judge_runtime.yaml",
        help="Path to configs/judge_runtime.yaml.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "smoke_step3", "both"],
        default="both",
        help="Which input sets to build.",
    )
    return parser.parse_args()


def load_sample_rows_by_index() -> dict[str, dict[str, Any]]:
    sample_rows_by_index: dict[str, dict[str, Any]] = {}
    for error_type in ERROR_TYPE_ORDER:
        path = DATA_SAMPLE_ROOT / error_type / "merged_true_samples_full.jsonl"
        for row in read_jsonl(path):
            sample_index = str(row["sample_index"])
            sample_rows_by_index[sample_index] = row
    return sample_rows_by_index


def load_audit_rows(runtime_config_path: Path) -> list[dict[str, Any]]:
    runtime = load_judge_runtime_config(runtime_config_path)
    audit_rows = read_jsonl(Path(runtime.step1_audit_map_path))
    return sorted(audit_rows, key=lambda row: int(row["input_index"]))


def verify_step2_paths(runtime_config_path: Path) -> dict[str, dict[str, Path]]:
    runtime = load_judge_runtime_config(runtime_config_path)
    step2_root = Path(runtime.step2_output_root)
    missing_paths: list[str] = []
    discovered: dict[str, dict[str, Path]] = {}
    for tested_model in runtime.tested_model_names:
        discovered[tested_model] = {}
        for error_type in ERROR_TYPE_ORDER:
            expected_dir = step2_root / error_type / tested_model / "runs"
            if not expected_dir.exists():
                missing_paths.append(str(expected_dir))
                continue
            try:
                run_dir = latest_run_dir(error_type, tested_model, step2_root=step2_root)
            except FileNotFoundError:
                missing_paths.append(str(expected_dir))
                continue
            responses_path = run_dir / "responses.jsonl"
            progress_path = run_dir / "progress.json"
            if not responses_path.exists() or not progress_path.exists():
                missing_paths.append(str(run_dir))
                continue
            progress = read_json(progress_path)
            if int(progress.get("successful_record_count", -1)) != int(progress.get("total_prompt_count", -2)):
                raise RuntimeError(
                    f"Step2 run is not fully completed for tested_model={tested_model}, "
                    f"error_type={error_type}. Latest run dir: {run_dir}"
                )
            discovered[tested_model][error_type] = run_dir
    if missing_paths:
        missing_text = "\n".join(f"- {item}" for item in missing_paths)
        raise RuntimeError(
            "Unable to determine the complete Step2 result layout. Missing expected paths:\n"
            f"{missing_text}"
        )
    return discovered


def load_step2_response_maps(runtime_config_path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    run_dirs = verify_step2_paths(runtime_config_path)
    response_maps: dict[str, dict[int, dict[str, Any]]] = {}
    for tested_model, error_runs in run_dirs.items():
        response_map: dict[int, dict[str, Any]] = {}
        for error_type, run_dir in error_runs.items():
            response_rows = read_jsonl(run_dir / "responses.jsonl")
            for row in response_rows:
                input_index = int(row["input_index"])
                response_map[input_index] = row
        response_maps[tested_model] = response_map
    return response_maps


def sanitize_visible_payload(sample_row: dict[str, Any], banned_keys: set[str]) -> dict[str, Any]:
    visible_payload = sample_row.get("visible_payload", {})
    return strip_banned_keys(visible_payload, banned_keys)


def build_full_inputs(runtime_config_path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    runtime = load_judge_runtime_config(runtime_config_path)
    sample_rows_by_index = load_sample_rows_by_index()
    audit_rows = load_audit_rows(runtime_config_path)
    response_maps = load_step2_response_maps(runtime_config_path)
    banned_keys = set(runtime.banned_visible_payload_keys)

    per_model_rows: dict[str, list[dict[str, Any]]] = {}
    per_model_error_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for tested_model in runtime.tested_model_names:
        merged_rows: list[dict[str, Any]] = []
        per_error_type: dict[str, list[dict[str, Any]]] = {error_type: [] for error_type in ERROR_TYPE_ORDER}
        response_map = response_maps[tested_model]

        for audit_row in audit_rows:
            input_index = int(audit_row["input_index"])
            sample_index = str(audit_row["sample_index"])
            error_type = str(audit_row["target_error_type"])
            sample_row = sample_rows_by_index.get(sample_index)
            response_row = response_map.get(input_index)
            if sample_row is None:
                raise RuntimeError(f"Sample row missing for sample_index={sample_index}")
            if response_row is None:
                raise RuntimeError(
                    f"Step2 response missing for tested_model={tested_model}, input_index={input_index}, "
                    f"sample_index={sample_index}"
                )

            judge_input_row = {
                "input_index": input_index,
                "sample_index": sample_index,
                "tested_model": tested_model,
                "corrupted_query": sample_row["generated_queries"]["corrupted_query"],
                "visible_payload": sanitize_visible_payload(sample_row, banned_keys),
                "brief_rationale": sample_row["generated_queries"]["brief_rationale"],
                "model_content": normalize_content_text(response_row.get("content")),
                "model_reasoning_content": normalize_reasoning_content(response_row.get("reasoning_content")),
            }
            merged_rows.append(judge_input_row)
            per_error_type[error_type].append(judge_input_row)

        per_model_rows[tested_model] = merged_rows
        per_model_error_rows[tested_model] = per_error_type
        summary_rows.append(
            {
                "tested_model": tested_model,
                "full_input_count": len(merged_rows),
                "error_type_counts": {key: len(value) for key, value in per_error_type.items()},
            }
        )

    output_root = STEP3_OUTPUT_ROOT / "judge_inputs" / "full"
    ensure_directory(output_root)
    by_error_type_root = output_root / "by_error_type"
    ensure_directory(by_error_type_root)

    for tested_model, rows in per_model_rows.items():
        atomic_write_jsonl(output_root / f"{tested_model}.jsonl", rows)
        for error_type, error_rows in per_model_error_rows[tested_model].items():
            atomic_write_jsonl(by_error_type_root / error_type / f"{tested_model}.jsonl", error_rows)

    summary = {
        "built_at": current_timestamp(),
        "tested_model_count": len(runtime.tested_model_names),
        "per_model": summary_rows,
    }
    atomic_write_json(output_root / "build_summary.json", summary)
    return per_model_rows, summary


def build_smoke_inputs(
    runtime_config_path: Path,
    per_model_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    runtime = load_judge_runtime_config(runtime_config_path)
    output_root = STEP3_OUTPUT_ROOT / "judge_inputs" / "smoke_step3"
    ensure_directory(output_root)
    by_model_root = output_root / "by_tested_model"
    ensure_directory(by_model_root)

    combined_rows: list[dict[str, Any]] = []
    smoke_summary_rows: list[dict[str, Any]] = []

    for source_doc in runtime.smoke_source_docs:
        doc_path = Path(source_doc)
        tested_model = doc_path.name.replace("_人审样本摘录.md", "")
        if tested_model not in per_model_rows:
            raise RuntimeError(
                f"Smoke source doc {doc_path} resolves to tested_model={tested_model}, "
                "but no full judge input rows were built for it."
            )
        sample_indexes = parse_sample_indexes_from_model_readable_doc(doc_path)
        rows_by_sample_index = {
            row["sample_index"]: row for row in per_model_rows[tested_model]
        }
        selected_rows: list[dict[str, Any]] = []
        for sample_index in sample_indexes:
            if sample_index not in rows_by_sample_index:
                raise RuntimeError(
                    f"Smoke sample_index={sample_index} from {doc_path} was not found in built full inputs."
                )
            selected_rows.append(rows_by_sample_index[sample_index])

        atomic_write_jsonl(by_model_root / f"{tested_model}.jsonl", selected_rows)
        combined_rows.extend(selected_rows)
        smoke_summary_rows.append(
            {
                "tested_model": tested_model,
                "source_doc": str(doc_path),
                "sample_count": len(selected_rows),
            }
        )

    atomic_write_jsonl(output_root / "smoke_step3_combined.jsonl", combined_rows)
    summary = {
        "built_at": current_timestamp(),
        "combined_count": len(combined_rows),
        "per_source_model": smoke_summary_rows,
    }
    atomic_write_json(output_root / "smoke_step3_summary.json", summary)
    return summary


def write_setup_report(full_summary: dict[str, Any], smoke_summary: dict[str, Any] | None) -> None:
    ensure_directory(STEP3_NON_PRIMARY_ROOT)
    lines = [
        "# Step3 Setup Report",
        "",
        f"- built_at: `{current_timestamp()}`",
        f"- full_tested_model_count: `{full_summary['tested_model_count']}`",
    ]
    for row in full_summary["per_model"]:
        lines.append(f"- full_input_count/{row['tested_model']}: `{row['full_input_count']}`")
    if smoke_summary is not None:
        lines.append(f"- smoke_combined_count: `{smoke_summary['combined_count']}`")
        for row in smoke_summary["per_source_model"]:
            lines.append(f"- smoke/{row['tested_model']}: `{row['sample_count']}`")
    report_path = STEP3_NON_PRIMARY_ROOT / "step3_setup_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    runtime_config_path = Path(args.runtime_config)
    runtime = load_judge_runtime_config(runtime_config_path)
    live_console_path = Path(runtime.live_console_log)

    log_progress("Step3 builder started: verifying Step2 layout and constructing judge inputs.", live_console_path=live_console_path)
    per_model_rows, full_summary = build_full_inputs(runtime_config_path)
    smoke_summary: dict[str, Any] | None = None

    if args.mode in {"smoke_step3", "both"}:
        smoke_summary = build_smoke_inputs(runtime_config_path, per_model_rows)
    write_setup_report(full_summary, smoke_summary)
    log_progress(
        f"Step3 builder finished: built full inputs for {len(per_model_rows)} tested models.",
        live_console_path=live_console_path,
    )


if __name__ == "__main__":
    main()
