from __future__ import annotations

import argparse
import concurrent.futures
import time
from pathlib import Path
from typing import Any

from _runner_common import (
    ERROR_TYPE_ORDER,
    MODEL_NAME_ORDER,
    STEP2_OUTPUT_ROOT,
    atomic_write_json,
    append_jsonl,
    build_request_body,
    current_timestamp,
    default_error_type_model_config_path,
    ensure_directory,
    extract_finish_reason,
    extract_reasoning_content,
    extract_response_content,
    load_runner_config,
    log_progress,
    request_chat_completion,
    set_process_log_path,
    slugify_name,
    summarize_error,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal API connectivity ping matrix without consuming formal evaluation samples."
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--model-names",
        required=True,
        help="Comma-separated model directory names.",
    )
    parser.add_argument(
        "--error-types",
        default="all",
        help="Comma-separated error types, or `all`.",
    )
    parser.add_argument(
        "--config-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory containing <error_type>/<model_name>/api_config.json.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[2] / "outputs" / "recovery" / "step2_runner" / "connectivity"),
        help="Directory for ping logs and summaries.",
    )
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--request-timeout-note", default="Minimal connectivity ping with synthetic messages.")
    return parser.parse_args()


def normalize_error_types(raw_value: str) -> list[str]:
    if raw_value.strip().lower() == "all":
        return ERROR_TYPE_ORDER
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in ERROR_TYPE_ORDER]
    if invalid:
        raise ValueError(f"Invalid error types: {invalid}")
    return requested


def normalize_model_names(raw_value: str) -> list[str]:
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in MODEL_NAME_ORDER]
    if invalid:
        raise ValueError(f"Invalid model names: {invalid}")
    return requested


def build_ping_messages() -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You are a connectivity probe. Reply briefly in plain text.",
        },
        {
            "role": "user",
            "content": "Return exactly one short sentence that says the API call succeeded.",
        },
    ]


def build_ping_body(config: Any) -> dict[str, Any]:
    body = build_request_body(config, build_ping_messages())
    # 探活请求只需要极短输出，避免把正式样本或长回复拉进来。
    body["max_tokens"] = min(int(config.max_tokens or 64), 64)
    body["temperature"] = 0.0
    return body


def run_single_ping(
    *,
    error_type: str,
    model_name: str,
    config_root: Path,
) -> dict[str, Any]:
    config_path = default_error_type_model_config_path(error_type, model_name, config_root)
    config = load_runner_config(config_path)
    request_body = build_ping_body(config)
    started_at = current_timestamp()
    monotonic_start = time.perf_counter()
    raw_response: dict[str, Any] | None = None
    status_code: int | None = None
    error_message: str | None = None
    try:
        status_code, raw_response = request_chat_completion(
            config=config,
            body=request_body,
            require_api_key=True,
        )
    except Exception as exc:  # noqa: BLE001
        error_message = summarize_error(exc)
    latency_seconds = round(time.perf_counter() - monotonic_start, 4)
    completed_at = current_timestamp()
    content = extract_response_content(raw_response) if raw_response else None
    reasoning_content = extract_reasoning_content(raw_response) if raw_response else None
    finish_reason = extract_finish_reason(raw_response) if raw_response else None
    usage = raw_response.get("usage") if isinstance(raw_response, dict) else None
    return {
        "run_name": args.run_name,
        "error_type": error_type,
        "model_name": model_name,
        "config_path": str(config_path),
        "started_at": started_at,
        "completed_at": completed_at,
        "latency_seconds": latency_seconds,
        "status_code": status_code,
        "content": content,
        "reasoning_content": reasoning_content,
        "finish_reason": finish_reason,
        "usage": usage,
        "error": error_message,
    }


def main() -> None:
    global args
    args = parse_args()
    error_types = normalize_error_types(args.error_types)
    model_names = normalize_model_names(args.model_names)
    config_root = Path(args.config_root).resolve()
    output_root = Path(args.output_root).resolve()
    run_root = output_root / slugify_name(args.run_name)
    ensure_directory(run_root)
    set_process_log_path(run_root / "connectivity_ping.log")
    result_path = run_root / "connectivity_results.jsonl"
    summary_path = run_root / "connectivity_summary.json"

    jobs = [(error_type, model_name) for error_type in error_types for model_name in model_names]
    log_progress(
        f"Connectivity ping starting run_name={args.run_name}, job_count={len(jobs)}, "
        f"max_workers={args.max_workers}."
    )
    log_progress(args.request_timeout_note)

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.max_workers, 1)) as executor:
        future_map = {
            executor.submit(
                run_single_ping,
                error_type=error_type,
                model_name=model_name,
                config_root=config_root,
            ): (error_type, model_name)
            for error_type, model_name in jobs
        }
        for completed_count, future in enumerate(concurrent.futures.as_completed(future_map), start=1):
            error_type, model_name = future_map[future]
            result = future.result()
            results.append(result)
            append_jsonl(result_path, result)
            log_progress(
                f"Connectivity ping progress {completed_count}/{len(jobs)} "
                f"error_type={error_type} model_name={model_name} "
                f"success={result['error'] in (None, '', {})} latency={result['latency_seconds']}s"
            )

    success_count = sum(1 for result in results if result["error"] in (None, "", {}))
    error_count = len(results) - success_count
    summary = {
        "run_name": args.run_name,
        "updated_at": current_timestamp(),
        "job_count": len(results),
        "success_count": success_count,
        "error_count": error_count,
        "all_passed": error_count == 0,
        "results_path": str(result_path),
        "models": model_names,
        "error_types": error_types,
    }
    atomic_write_json(summary_path, summary)
    log_progress(
        f"Connectivity ping finished run_name={args.run_name}, success_count={success_count}, error_count={error_count}."
    )
    if error_count > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
