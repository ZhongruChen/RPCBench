from __future__ import annotations

import argparse
from pathlib import Path

from _runner_common import (
    ERROR_TYPE_ORDER,
    MODEL_NAME_ORDER,
    REPO_ROOT,
    STEP2_OUTPUT_ROOT,
    atomic_write_json,
    default_error_type_model_root,
    ensure_directory,
    read_json,
)


DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "runner_config.example.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the step2 error_type x model_name folder matrix and api_config.json templates."
    )
    parser.add_argument(
        "--output-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory where <error_type>/<model_name>/... will be scaffolded.",
    )
    parser.add_argument(
        "--template",
        default=str(DEFAULT_TEMPLATE_PATH),
        help="Template config JSON used only for non-sensitive defaults.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing api_config.json files. Default keeps existing files unchanged.",
    )
    return parser.parse_args()


def build_config_payload(template_raw: dict[str, object], model_name: str) -> dict[str, object]:
    return {
        "chat_completions_url": "",
        "model_name": model_name,
        "api_key": "",
        "api_key_header_name": str(template_raw.get("api_key_header_name", "Authorization")).strip() or "Authorization",
        "api_key_prefix": str(template_raw.get("api_key_prefix", "Bearer ")),
        "timeout_seconds": int(template_raw.get("timeout_seconds", 180)),
        "max_retries": 3,
        "retry_backoff_seconds": 3.0,
        "is_thinking_model": False,
        "temperature": template_raw.get("temperature", 1.0),
        "max_tokens": 6000,
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    template_path = Path(args.template).resolve()
    template_raw = read_json(template_path)

    created_config_count = 0
    kept_existing_config_count = 0
    created_model_dir_count = 0

    for error_type in ERROR_TYPE_ORDER:
        for model_name in MODEL_NAME_ORDER:
            model_root = default_error_type_model_root(error_type, model_name, output_root)
            config_path = model_root / "api_config.json"
            ensure_directory(model_root / "live_logs")
            ensure_directory(model_root / "runs")
            created_model_dir_count += 1

            if config_path.exists() and not args.overwrite:
                kept_existing_config_count += 1
                continue

            payload = build_config_payload(template_raw, model_name)
            atomic_write_json(config_path, payload)
            created_config_count += 1

    manifest = {
        "output_root": str(output_root),
        "template_path": str(template_path),
        "error_type_count": len(ERROR_TYPE_ORDER),
        "model_name_count": len(MODEL_NAME_ORDER),
        "matrix_folder_count": created_model_dir_count,
        "created_config_count": created_config_count,
        "kept_existing_config_count": kept_existing_config_count,
        "error_types": ERROR_TYPE_ORDER,
        "model_names": MODEL_NAME_ORDER,
    }
    atomic_write_json(output_root / "matrix_manifest.json", manifest)


if __name__ == "__main__":
    main()
