from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from urllib import error as urllib_error

from _step3_common import (
    DEFAULT_JUDGE_IDS,
    ERROR_TYPE_ORDER,
    STEP3_OUTPUT_ROOT,
    TESTED_MODEL_ORDER,
    append_jsonl,
    atomic_write_json,
    current_timestamp,
    ensure_directory,
    extract_finish_reason,
    extract_response_text,
    extract_usage,
    load_judge_models_config,
    load_judge_runtime_config,
    log_progress,
    normalize_content_text,
    read_json,
    read_jsonl,
    render_judge_prompt,
    request_chat_completion,
    set_process_log_path,
    write_yaml_compatible,
    JudgeModelConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare or run Step3 judge processes."
    )
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.local.yaml")
    parser.add_argument("--mode", choices=["full", "smoke_step3"], default="full")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--combo-config", help="Path to a prepared api_config.json for one combo.")
    return parser.parse_args()


def sanitize_combo_api_payload(
    judge_config: JudgeModelConfig,
    *,
    mode: str,
    tested_model: str | None,
    error_type: str | None,
    input_jsonl_path: Path,
    output_dir: Path,
    prompt_path: Path,
    runtime_request_timeout_seconds: int,
    runtime_max_retries: int,
) -> dict[str, Any]:
    return {
        "judge_id": judge_config.judge_id,
        "judge_display_name": judge_config.display_name,
        "mode": mode,
        "tested_model": tested_model,
        "error_type": error_type,
        "input_jsonl_path": str(input_jsonl_path),
        "output_dir": str(output_dir),
        "prompt_path": str(prompt_path),
        "chat_completions_url": judge_config.chat_completions_url,
        "model_name": judge_config.model_name,
        "api_key": judge_config.api_key,
        "api_key_header_name": judge_config.api_key_header_name,
        "api_key_prefix": judge_config.api_key_prefix,
        "temperature": judge_config.temperature,
        "max_tokens": judge_config.max_tokens,
        "timeout_seconds": judge_config.timeout_seconds or runtime_request_timeout_seconds,
        "max_retries": judge_config.max_retries or runtime_max_retries,
        "retry_backoff_seconds": judge_config.retry_backoff_seconds,
        "request_interval_seconds": judge_config.request_interval_seconds,
    }


def prepare_smoke_configs(
    runtime_config_path: Path,
    judge_models_config_path: Path,
) -> dict[str, Any]:
    runtime = load_judge_runtime_config(runtime_config_path)
    judge_models = load_judge_models_config(judge_models_config_path)
    prompt_path = Path(runtime.prompt_path)
    input_jsonl_path = Path(runtime.output_root) / "judge_inputs" / "smoke_step3" / "smoke_step3_combined.jsonl"

    config_count = 0
    judge_rows: list[dict[str, Any]] = []
    for judge_config in judge_models:
        output_dir = Path(runtime.output_root) / "judge_runs" / "smoke_step3" / judge_config.judge_id
        combo_dir = Path(runtime.output_root) / "config_matrix" / "smoke_step3" / judge_config.judge_id
        ensure_directory(combo_dir)
        ensure_directory(output_dir / "runs")
        ensure_directory(output_dir / "live_logs")
        payload = sanitize_combo_api_payload(
            judge_config,
            mode="smoke_step3",
            tested_model=None,
            error_type=None,
            input_jsonl_path=input_jsonl_path,
            output_dir=output_dir,
            prompt_path=prompt_path,
            runtime_request_timeout_seconds=runtime.request_timeout_seconds,
            runtime_max_retries=runtime.max_retries,
        )
        write_yaml_compatible(combo_dir / "api_config.json", payload)
        config_count += 1
        judge_rows.append(
            {
                "judge_id": judge_config.judge_id,
                "combo_config_path": str(combo_dir / "api_config.json"),
                "input_jsonl_path": str(input_jsonl_path),
                "output_dir": str(output_dir),
            }
        )

    manifest = {
        "prepared_at": current_timestamp(),
        "mode": "smoke_step3",
        "config_count": config_count,
        "rows": judge_rows,
    }
    atomic_write_json(Path(runtime.output_root) / "config_matrix" / "smoke_step3_manifest.json", manifest)
    return manifest


def prepare_full_configs(
    runtime_config_path: Path,
    judge_models_config_path: Path,
) -> dict[str, Any]:
    runtime = load_judge_runtime_config(runtime_config_path)
    judge_models = load_judge_models_config(judge_models_config_path)
    prompt_path = Path(runtime.prompt_path)
    config_rows: list[dict[str, Any]] = []
    config_count = 0

    for error_type in ERROR_TYPE_ORDER:
        for tested_model in runtime.tested_model_names:
            input_jsonl_path = (
                Path(runtime.output_root) / "judge_inputs" / "full" / "by_error_type" / error_type / f"{tested_model}.jsonl"
            )
            for judge_config in judge_models:
                combo_dir = (
                    Path(runtime.output_root)
                    / "config_matrix"
                    / "full"
                    / error_type
                    / judge_config.judge_id
                    / tested_model
                )
                output_dir = (
                    Path(runtime.output_root)
                    / "judge_runs"
                    / "full"
                    / error_type
                    / judge_config.judge_id
                    / tested_model
                )
                ensure_directory(combo_dir)
                ensure_directory(output_dir / "runs")
                ensure_directory(output_dir / "live_logs")
                payload = sanitize_combo_api_payload(
                    judge_config,
                    mode="full",
                    tested_model=tested_model,
                    error_type=error_type,
                    input_jsonl_path=input_jsonl_path,
                    output_dir=output_dir,
                    prompt_path=prompt_path,
                    runtime_request_timeout_seconds=runtime.request_timeout_seconds,
                    runtime_max_retries=runtime.max_retries,
                )
                write_yaml_compatible(combo_dir / "api_config.json", payload)
                config_rows.append(
                    {
                        "judge_id": judge_config.judge_id,
                        "tested_model": tested_model,
                        "error_type": error_type,
                        "combo_config_path": str(combo_dir / "api_config.json"),
                    }
                )
                config_count += 1

    manifest = {
        "prepared_at": current_timestamp(),
        "mode": "full",
        "config_count": config_count,
        "rows": config_rows,
    }
    atomic_write_json(Path(runtime.output_root) / "config_matrix" / "full_manifest.json", manifest)
    return manifest


def load_existing_outcome_state(raw_output_path: Path) -> tuple[set[tuple[str, int]], dict[tuple[str, int], bool], int | None]:
    """Return latest success/failure state per sample key for resume-safe reruns."""
    if not raw_output_path.exists():
        return set(), {}, None
    latest_outcome_by_key: dict[tuple[str, int], bool] = {}
    last_input_index: int | None = None
    for row in read_jsonl(raw_output_path):
        key = (str(row.get("sample_index")), int(row.get("input_index")))
        latest_outcome_by_key[key] = bool(row.get("error") is None and row.get("raw_response") is not None)
        try:
            last_input_index = int(row.get("input_index"))
        except Exception:  # noqa: BLE001
            pass
    completed_keys = {key for key, is_success in latest_outcome_by_key.items() if is_success}
    return completed_keys, latest_outcome_by_key, last_input_index


def run_one_combo(combo_config_path: Path) -> None:
    combo = read_json(combo_config_path)
    raw_output_path = Path(combo["output_dir"]) / "raw_responses.jsonl"
    progress_path = Path(combo["output_dir"]) / "progress.json"
    input_snapshot_path = Path(combo["output_dir"]) / "input_snapshot.json"
    error_log_path = Path(combo["output_dir"]) / "error_records.jsonl"
    live_log_path = Path(combo["output_dir"]) / "live_logs" / "live.log"
    set_process_log_path(live_log_path)
    ensure_directory(raw_output_path.parent)

    input_rows = read_jsonl(Path(combo["input_jsonl_path"]))
    atomic_write_json(
        input_snapshot_path,
        {
            "captured_at": current_timestamp(),
            "judge_id": combo.get("judge_id"),
            "judge_model": combo.get("model_name"),
            "mode": combo.get("mode"),
            "tested_model": combo.get("tested_model"),
            "error_type": combo.get("error_type"),
            "input_jsonl_path": combo.get("input_jsonl_path"),
            "total_input_count": len(input_rows),
        },
    )
    prompt_template = Path(combo["prompt_path"]).read_text(encoding="utf-8-sig")
    completed_keys, latest_outcome_by_key, last_input_index = load_existing_outcome_state(raw_output_path)

    judge_config = JudgeModelConfig(
        judge_id=combo["judge_id"],
        display_name=combo.get("judge_display_name", combo["judge_id"]),
        chat_completions_url=combo.get("chat_completions_url", ""),
        model_name=combo.get("model_name", ""),
        api_key=combo.get("api_key", ""),
        api_key_header_name=combo.get("api_key_header_name", "Authorization"),
        api_key_prefix=combo.get("api_key_prefix", "Bearer "),
        temperature=combo.get("temperature"),
        max_tokens=combo.get("max_tokens"),
        timeout_seconds=int(combo.get("timeout_seconds", 180)),
        max_retries=int(combo.get("max_retries", 3)),
        retry_backoff_seconds=float(combo.get("retry_backoff_seconds", 3.0)),
        request_interval_seconds=float(combo.get("request_interval_seconds", 0.0)),
    )

    pending_count = sum(
        1
        for row in input_rows
        if (str(row["sample_index"]), int(row["input_index"])) not in completed_keys
    )
    log_progress(
        f"Step3 judge runner starting judge_id={judge_config.judge_id} mode={combo['mode']} "
        f"pending={pending_count} total={len(input_rows)}.",
        live_console_path=Path(combo.get("live_console_log", STEP3_OUTPUT_ROOT.parent / "live_console.log")),
    )

    completed_now = 0
    for row in input_rows:
        key = (str(row["sample_index"]), int(row["input_index"]))
        if key in completed_keys:
            continue

        prompt_text = render_judge_prompt(prompt_template, row)
        record: dict[str, Any] = {
            "judge_id": judge_config.judge_id,
            "judge_model": judge_config.model_name,
            "tested_model": row.get("tested_model"),
            "input_index": int(row["input_index"]),
            "sample_index": row["sample_index"],
            "raw_response": None,
            "raw_api_response": None,
            "usage": None,
            "finish_reason": None,
            "error": None,
            "status_code": None,
            "completed_at": None,
        }

        for attempt in range(1, judge_config.max_retries + 1):
            try:
                status_code, raw_api_response = request_chat_completion(judge_config, prompt_text)
                raw_response = extract_response_text(raw_api_response)
                if raw_response is None:
                    raise RuntimeError("Judge response did not contain assistant text content.")
                record.update(
                    {
                        "raw_response": raw_response,
                        "raw_api_response": raw_api_response,
                        "usage": extract_usage(raw_api_response),
                        "finish_reason": extract_finish_reason(raw_api_response),
                        "status_code": status_code,
                        # A later successful retry must clear any earlier attempt error.
                        "error": None,
                        "completed_at": current_timestamp(),
                    }
                )
                break
            except Exception as exc:
                record.update(
                    {
                        "error": f"{type(exc).__name__}: {exc}",
                        "completed_at": current_timestamp(),
                    }
                )
                if attempt >= judge_config.max_retries:
                    append_jsonl(error_log_path, record)
                    break
                time.sleep(judge_config.retry_backoff_seconds)

        append_jsonl(raw_output_path, record)
        latest_outcome_by_key[key] = bool(record["error"] is None and record["raw_response"] is not None)
        last_input_index = int(row["input_index"])
        completed_now += 1
        successful_record_count = sum(1 for is_success in latest_outcome_by_key.values() if is_success)
        failed_record_count_latest_view = sum(1 for is_success in latest_outcome_by_key.values() if not is_success)
        atomic_write_json(
            progress_path,
            {
                "updated_at": current_timestamp(),
                "judge_id": judge_config.judge_id,
                "judge_model": judge_config.model_name,
                "mode": combo["mode"],
                "tested_model": combo.get("tested_model"),
                "error_type": combo.get("error_type"),
                "total_input_count": len(input_rows),
                "completed_now": completed_now,
                "pending_count_at_start": pending_count,
                "completed_with_resume": len(completed_keys) + completed_now,
                "successful_record_count": successful_record_count,
                "failed_record_count_latest_view": failed_record_count_latest_view,
                "last_input_index": last_input_index,
            },
        )
        log_progress(
            f"Step3 judge progress judge_id={judge_config.judge_id} tested_model={row.get('tested_model')} "
            f"input_index={row['input_index']} success={record['error'] is None}.",
            live_console_path=Path(combo.get("live_console_log", STEP3_OUTPUT_ROOT.parent / "live_console.log")),
        )
        if judge_config.request_interval_seconds > 0:
            time.sleep(judge_config.request_interval_seconds)


def main() -> None:
    args = parse_args()
    runtime_config_path = Path(args.runtime_config)
    judge_models_config_path = Path(args.judge_models_config)
    runtime = load_judge_runtime_config(runtime_config_path)
    live_console_path = Path(runtime.live_console_log)

    if args.prepare_only:
        if args.mode == "smoke_step3":
            manifest = prepare_smoke_configs(runtime_config_path, judge_models_config_path)
        else:
            manifest = prepare_full_configs(runtime_config_path, judge_models_config_path)
        log_progress(
            f"Prepared Step3 config matrix mode={args.mode} config_count={manifest['config_count']}.",
            live_console_path=live_console_path,
        )
        return

    if not args.combo_config:
        raise RuntimeError("`--combo-config` is required unless `--prepare-only` is used.")
    run_one_combo(Path(args.combo_config))


if __name__ == "__main__":
    main()
