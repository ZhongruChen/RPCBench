from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from _runner_common import (
    ERROR_TYPE_ORDER,
    MODEL_NAME_ORDER,
    STEP1_INPUT_ROOT,
    STEP2_OUTPUT_ROOT,
    append_jsonl,
    atomic_write_json,
    build_request_body,
    build_run_id,
    current_timestamp,
    default_error_type_model_config_path,
    default_error_type_model_root,
    ensure_directory,
    estimate_pending_runtime_seconds,
    extract_finish_reason,
    extract_reasoning_content,
    extract_reasoning_content_from_think_tags,
    extract_response_content,
    format_seconds,
    is_successful_record,
    load_existing_result_state,
    load_runner_config,
    log_progress,
    read_jsonl,
    request_chat_completion,
    set_process_log_path,
    slugify_name,
    summarize_error,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one error-type and one model folder batch against an OpenAI-compatible API."
    )
    parser.add_argument("--error-type", required=True, choices=ERROR_TYPE_ORDER)
    parser.add_argument("--model-name", required=True, choices=MODEL_NAME_ORDER)
    parser.add_argument("--config", default=None, help="Path to runner config JSON.")
    parser.add_argument(
        "--config-root",
        default=None,
        help="Root directory containing <error_type>/<model_name>/api_config.json. "
        "Default: outputs/step2_runner/<error_type>/<model_name>/api_config.json",
    )
    parser.add_argument("--run-name", required=True, help="Logical run name, usually experiment round name.")
    parser.add_argument(
        "--input-root",
        default=str(STEP1_INPUT_ROOT),
        help="Root directory containing per-error-type Step1 prompt files.",
    )
    parser.add_argument(
        "--output-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory for step2 model matrix folders.",
    )
    parser.add_argument(
        "--live-log",
        default=None,
        help="Optional per-process live log path. "
        "Default: outputs/step2_runner/<error_type>/<model_name>/live_logs/<run_name>.log",
    )
    parser.add_argument("--max-requests", type=int, default=None, help="Optional cap after resume filtering.")
    parser.add_argument("--start-input-index", type=int, default=None)
    parser.add_argument("--end-input-index", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call the API. Still exercise resume, serialization and progress writing.",
    )
    parser.add_argument(
        "--force-rerun-success",
        action="store_true",
        help="Rerun requests even if a successful record already exists.",
    )
    return parser.parse_args()


def select_pending_prompts(
    *,
    prompts: list[dict[str, Any]],
    latest_records: dict[int, dict[str, Any]],
    max_requests: int | None,
    start_input_index: int | None,
    end_input_index: int | None,
    force_rerun_success: bool,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for prompt in prompts:
        input_index = int(prompt["input_index"])
        if start_input_index is not None and input_index < start_input_index:
            continue
        if end_input_index is not None and input_index > end_input_index:
            continue
        previous_record = latest_records.get(input_index)
        if previous_record and is_successful_record(previous_record) and not force_rerun_success:
            continue
        selected.append(prompt)
        if max_requests is not None and len(selected) >= max_requests:
            break
    return selected


def build_progress_payload(
    *,
    run_name: str,
    run_id: str,
    error_type: str,
    model_name: str,
    total_prompt_count: int,
    pending_count: int,
    success_count: int,
    latest_records: dict[int, dict[str, Any]],
    completed_this_invocation: int,
    failed_this_invocation: int,
    last_input_index: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    successful_indices = [index for index, record in latest_records.items() if is_successful_record(record)]
    failed_indices = [index for index, record in latest_records.items() if not is_successful_record(record)]
    return {
        "run_name": run_name,
        "run_id": run_id,
        "error_type": error_type,
        "model_name": model_name,
        "updated_at": current_timestamp(),
        "dry_run": dry_run,
        "total_prompt_count": total_prompt_count,
        "pending_count_at_start": pending_count,
        "successful_record_count": len(successful_indices),
        "failed_record_count_latest_view": len(failed_indices),
        "success_count_before_invocation": success_count,
        "completed_this_invocation": completed_this_invocation,
        "failed_this_invocation": failed_this_invocation,
        "last_input_index": last_input_index,
    }


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    config_root = Path(args.config_root) if args.config_root else None

    model_root_dir = default_error_type_model_root(args.error_type, args.model_name, output_root)
    ensure_directory(model_root_dir)
    ensure_directory(model_root_dir / "live_logs")
    ensure_directory(model_root_dir / "runs")

    if args.live_log:
        live_log_path = Path(args.live_log)
    else:
        live_log_path = model_root_dir / "live_logs" / f"{slugify_name(args.run_name)}.log"
    set_process_log_path(live_log_path)

    if args.config:
        config_path = Path(args.config)
    else:
        config_path = default_error_type_model_config_path(args.error_type, args.model_name, config_root)
    config = load_runner_config(config_path)
    if not args.dry_run:
        if not config.chat_completions_url.strip():
            raise RuntimeError(f"`chat_completions_url` is empty in config: {config_path}")
        if not config.model_name.strip():
            raise RuntimeError(f"`model_name` is empty in config: {config_path}")

    input_path = input_root / args.error_type / "recllm_prompts.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing prompt file: {input_path}")

    run_output_dir = model_root_dir / "runs" / args.run_name
    ensure_directory(run_output_dir)
    response_path = run_output_dir / "responses.jsonl"
    progress_path = run_output_dir / "progress.json"
    config_snapshot_path = run_output_dir / "run_config.json"
    input_snapshot_path = run_output_dir / "input_snapshot.json"

    prompts = read_jsonl(input_path)
    latest_records, attempt_counts = load_existing_result_state(response_path)
    previous_success_count = sum(1 for record in latest_records.values() if is_successful_record(record))
    pending_prompts = select_pending_prompts(
        prompts=prompts,
        latest_records=latest_records,
        max_requests=args.max_requests,
        start_input_index=args.start_input_index,
        end_input_index=args.end_input_index,
        force_rerun_success=args.force_rerun_success,
    )

    estimated_seconds = estimate_pending_runtime_seconds(
        pending_count=len(pending_prompts),
        timeout_seconds=config.timeout_seconds,
        request_interval_seconds=config.request_interval_seconds,
        dry_run=args.dry_run,
    )
    log_progress(
        f"Runner starting error_type={args.error_type}, model_name={args.model_name}, pending={len(pending_prompts)}, "
        f"estimated_runtime={format_seconds(estimated_seconds)}, dry_run={args.dry_run}."
    )

    run_id = build_run_id(args.run_name, args.error_type, args.model_name)
    config_snapshot = {
        "run_name": args.run_name,
        "run_id": run_id,
        "error_type": args.error_type,
        "model_name_directory": args.model_name,
        "created_at": current_timestamp(),
        "input_path": str(input_path),
        "response_path": str(response_path),
        "config_path": str(config_path),
        "live_log_path": str(live_log_path),
        "config": asdict(config),
        "cli": {
            "max_requests": args.max_requests,
            "start_input_index": args.start_input_index,
            "end_input_index": args.end_input_index,
            "dry_run": args.dry_run,
            "force_rerun_success": args.force_rerun_success,
        },
    }
    atomic_write_json(config_snapshot_path, config_snapshot)
    atomic_write_json(
        input_snapshot_path,
        {
            "error_type": args.error_type,
            "model_name_directory": args.model_name,
            "input_path": str(input_path),
            "total_prompt_count": len(prompts),
            "pending_prompt_count": len(pending_prompts),
            "updated_at": current_timestamp(),
        },
    )

    completed_this_invocation = 0
    failed_this_invocation = 0
    last_input_index: int | None = None

    for position, prompt_record in enumerate(pending_prompts, start=1):
        input_index = int(prompt_record["input_index"])
        last_input_index = input_index
        messages = prompt_record["messages"]
        request_body = build_request_body(config, messages)
        started_at = current_timestamp()
        monotonic_start = time.perf_counter()
        attempt_number = attempt_counts.get(input_index, 0) + 1

        if args.dry_run:
            raw_response = {
                "choices": [
                    {
                        "message": {
                            "content": "[DRY RUN] No external API call was executed.",
                        },
                        "finish_reason": "dry_run",
                    }
                ],
                "usage": None,
            }
            status_code = 0
            error_message = None
        else:
            raw_response = None
            status_code = None
            error_message = None
            for retry_index in range(config.max_retries):
                try:
                    status_code, raw_response = request_chat_completion(
                        config=config,
                        body=request_body,
                        require_api_key=True,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    error_message = summarize_error(exc)
                    if retry_index >= config.max_retries - 1:
                        break
                    sleep_seconds = config.retry_backoff_seconds * (retry_index + 1)
                    log_progress(
                        f"Retrying error_type={args.error_type}, model_name={args.model_name}, input_index={input_index}, "
                        f"retry={retry_index + 1}/{config.max_retries - 1}, sleep={sleep_seconds}s, error={error_message}"
                    )
                    time.sleep(sleep_seconds)

        latency_seconds = round(time.perf_counter() - monotonic_start, 4)
        completed_at = current_timestamp()

        content = extract_response_content(raw_response) if raw_response else None
        reasoning_content = extract_reasoning_content(raw_response) if raw_response else None
        reasoning_content_extracted = extract_reasoning_content_from_think_tags(content)
        finish_reason = extract_finish_reason(raw_response) if raw_response else None
        usage = raw_response.get("usage") if isinstance(raw_response, dict) else None

        if error_message is None:
            completed_this_invocation += 1
        else:
            failed_this_invocation += 1

        result_record = {
            "run_name": args.run_name,
            "run_id": run_id,
            "error_type": args.error_type,
            "model_name_directory": args.model_name,
            "input_index": input_index,
            "attempt_number": attempt_number,
            "model_name": config.model_name,
            "is_thinking_model": config.is_thinking_model,
            "messages_sent": messages,
            "request_body": request_body,
            "started_at": started_at,
            "completed_at": completed_at,
            "latency_seconds": latency_seconds,
            "status_code": status_code,
            "raw_api_response": raw_response,
            "content": content,
            "reasoning_content": reasoning_content,
            "reasoning_content_extracted": reasoning_content_extracted,
            "finish_reason": finish_reason,
            "usage": usage,
            "error": error_message,
        }
        append_jsonl(response_path, result_record)
        latest_records[input_index] = result_record
        attempt_counts[input_index] = attempt_number

        progress_payload = build_progress_payload(
            run_name=args.run_name,
            run_id=run_id,
            error_type=args.error_type,
            model_name=args.model_name,
            total_prompt_count=len(prompts),
            pending_count=len(pending_prompts),
            success_count=previous_success_count,
            latest_records=latest_records,
            completed_this_invocation=completed_this_invocation,
            failed_this_invocation=failed_this_invocation,
            last_input_index=last_input_index,
            dry_run=args.dry_run,
        )
        atomic_write_json(progress_path, progress_payload)

        log_progress(
            f"Runner progress error_type={args.error_type} model_name={args.model_name} "
            f"{position}/{len(pending_prompts)} input_index={input_index} "
            f"success={error_message is None} latency={latency_seconds}s"
        )

        if not args.dry_run and config.request_interval_seconds > 0 and position < len(pending_prompts):
            time.sleep(config.request_interval_seconds)

    log_progress(
        f"Runner finished error_type={args.error_type}, model_name={args.model_name}, "
        f"completed_this_invocation={completed_this_invocation}, failed_this_invocation={failed_this_invocation}."
    )


if __name__ == "__main__":
    main()
