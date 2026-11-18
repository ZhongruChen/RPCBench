from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from _step3_common import (
    ERROR_TYPE_ORDER,
    atomic_write_json,
    current_timestamp,
    load_judge_models_config,
    load_judge_runtime_config,
    log_progress,
    read_json,
    write_yaml_compatible,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
STEP3_KEY_ROOT = REPO_ROOT / "key" / "step3_judges"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply Step3 judge key tables to the per-combo config matrix."
    )
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.local.yaml")
    parser.add_argument("--judge-ids", default="all", help="Comma-separated judge ids, or `all`.")
    return parser.parse_args()


def normalize_judge_ids(raw_value: str, valid_ids: list[str]) -> list[str]:
    if raw_value.strip().lower() == "all":
        return valid_ids
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in valid_ids]
    if invalid:
        raise ValueError(f"Invalid judge ids: {invalid}")
    return requested


def main() -> None:
    args = parse_args()
    runtime = load_judge_runtime_config(Path(args.runtime_config))
    judge_models = load_judge_models_config(Path(args.judge_models_config))
    live_console_path = Path(runtime.live_console_log)
    selected_judge_ids = normalize_judge_ids(args.judge_ids, [judge.judge_id for judge in judge_models])

    applied_rows: list[dict[str, Any]] = []
    for judge in judge_models:
        if judge.judge_id not in selected_judge_ids:
            continue
        key_table_path = STEP3_KEY_ROOT / f"{judge.model_name}.json"
        if not key_table_path.exists():
            raise FileNotFoundError(
                f"Key table not found for judge_id={judge.judge_id}, model_name={judge.model_name}: {key_table_path}"
            )
        key_table = json.loads(key_table_path.read_text(encoding="utf-8"))
        key_map = key_table.get("api_keys_by_tested_model") or {}
        # Allow the per-judge key table to override runtime-facing API settings.
        # This keeps URL / auth / timeout changes localized to one judge table
        # without forcing a global edit in judge_models.local.yaml first.
        judge_display_name = str(key_table.get("display_name") or judge.display_name)
        judge_chat_url = str(key_table.get("chat_completions_url") or judge.chat_completions_url)
        judge_model_name = str(key_table.get("model_name") or judge.model_name)
        judge_api_key_header_name = str(key_table.get("api_key_header_name") or judge.api_key_header_name)
        judge_api_key_prefix = str(key_table.get("api_key_prefix") or judge.api_key_prefix)
        judge_temperature = key_table.get("temperature", judge.temperature)
        judge_max_tokens = key_table.get("max_tokens", judge.max_tokens)
        judge_timeout_seconds = key_table.get("timeout_seconds", judge.timeout_seconds)
        judge_max_retries = key_table.get("max_retries", judge.max_retries)
        judge_retry_backoff_seconds = key_table.get("retry_backoff_seconds", judge.retry_backoff_seconds)
        judge_request_interval_seconds = key_table.get(
            "request_interval_seconds", judge.request_interval_seconds
        )

        for tested_model in runtime.tested_model_names:
            if tested_model not in key_map:
                raise RuntimeError(
                    f"Key table {key_table_path} is missing tested_model={tested_model}."
                )
            for error_type in ERROR_TYPE_ORDER:
                api_key = str((key_map[tested_model] or {}).get(error_type) or "").strip()
                if not api_key:
                    raise RuntimeError(
                        f"Key table {key_table_path} has empty api_key for tested_model={tested_model}, error_type={error_type}."
                    )
                combo_config_path = (
                    Path(runtime.output_root)
                    / "config_matrix"
                    / "full"
                    / error_type
                    / judge.judge_id
                    / tested_model
                    / "api_config.json"
                )
                combo_config = read_json(combo_config_path)
                combo_config["judge_id"] = judge.judge_id
                combo_config["judge_display_name"] = judge_display_name
                combo_config["chat_completions_url"] = judge_chat_url
                combo_config["model_name"] = judge_model_name
                combo_config["api_key"] = api_key
                combo_config["api_key_header_name"] = judge_api_key_header_name
                combo_config["api_key_prefix"] = judge_api_key_prefix
                combo_config["temperature"] = judge_temperature
                combo_config["max_tokens"] = judge_max_tokens
                combo_config["timeout_seconds"] = judge_timeout_seconds
                combo_config["max_retries"] = judge_max_retries
                combo_config["retry_backoff_seconds"] = judge_retry_backoff_seconds
                combo_config["request_interval_seconds"] = judge_request_interval_seconds
                combo_config["live_console_log"] = runtime.live_console_log
                write_yaml_compatible(combo_config_path, combo_config)
                applied_rows.append(
                    {
                        "judge_id": judge.judge_id,
                        "judge_model": judge.model_name,
                        "tested_model": tested_model,
                        "error_type": error_type,
                        "combo_config_path": str(combo_config_path),
                    }
                )

    summary = {
        "applied_at": current_timestamp(),
        "selected_judge_ids": selected_judge_ids,
        "applied_count": len(applied_rows),
        "rows": applied_rows,
    }
    summary_path = Path(runtime.output_root) / "config_matrix" / "applied_key_tables_summary.json"
    atomic_write_json(summary_path, summary)
    log_progress(
        f"Applied Step3 judge key tables judge_ids={selected_judge_ids} applied_count={len(applied_rows)}.",
        live_console_path=live_console_path,
    )


if __name__ == "__main__":
    main()
