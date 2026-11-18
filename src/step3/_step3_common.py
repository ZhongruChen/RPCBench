from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import request as urllib_request


# Step3 scripts now live under `src/step3`, so resolve the project root by walking up to the
# repository directory instead of assuming the script sits directly under `src`.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_SAMPLE_ROOT = REPO_ROOT / "benchmark_data" / "full"
STEP1_INPUT_ROOT = REPO_ROOT / "outputs" / "step1_recllm_inputs"
STEP2_OUTPUT_ROOT = REPO_ROOT / "outputs" / "step2_runner"
STEP3_OUTPUT_ROOT = REPO_ROOT / "outputs" / "step3_judge"
STEP3_NON_PRIMARY_ROOT = REPO_ROOT / "outputs" / "recovery" / "step3_judge"
MODEL_READABLE_ROOT = REPO_ROOT / "outputs" / "recovery" / "model_readable_samples"
DEFAULT_LIVE_CONSOLE_LOG = REPO_ROOT / "outputs" / "logs" / "step3_live_console.log"

ERROR_TYPE_ORDER = ["U1", "U2", "I1", "I2", "I3", "I4", "X1", "X2", "B1", "B2"]
TESTED_MODEL_ORDER = [
    "gpt-5.5",
    "claude-sonnet-4-6",
    "gemini-3.1-pro-preview",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "qwen3.5-plus",
    "qwen3.5-397b-a17b",
    "qwen3.5-122b-a10b",
    "qwen3.5-35b-a3b",
    "llama-3.1-8b-instruct",
    "llama-3.1-70b-instruct",
]
DEFAULT_JUDGE_IDS = ["judge_1", "judge_2", "judge_3"]
JUDGE_EMPTY_REASONING_VALUES = {"", "(empty)", "none", "null"}
SAMPLE_INDEX_PATTERN = re.compile(r"- sample_index: `([^`]+)`")


@dataclass
class JudgeModelConfig:
    judge_id: str
    display_name: str
    chat_completions_url: str
    model_name: str
    api_key: str
    api_key_header_name: str = "Authorization"
    api_key_prefix: str = "Bearer "
    temperature: float | None = 0.0
    max_tokens: int | None = 4000
    timeout_seconds: int = 180
    max_retries: int = 3
    retry_backoff_seconds: float = 3.0
    request_interval_seconds: float = 0.0


@dataclass
class JudgeRuntimeConfig:
    prompt_path: str
    step1_audit_map_path: str
    step2_output_root: str
    output_root: str
    live_console_log: str
    tested_model_names: list[str]
    smoke_source_docs: list[str]
    banned_visible_payload_keys: list[str]
    request_timeout_seconds: int = 180
    max_retries: int = 3


CURRENT_PROCESS_LOG: Path | None = None


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_full_judge_input_paths(input_root: Path, tested_model: str) -> list[Path]:
    """Return either one merged file or the ten released error-type shards."""

    merged_path = input_root / f"{tested_model}.jsonl"
    if merged_path.exists():
        return [merged_path]

    # The public release stores model responses as durable per-error-type shards so
    # interrupted API runs remain reusable and no second 1 GB merged copy is needed.
    shard_paths = [
        input_root / "by_error_type" / error_type / f"{tested_model}.jsonl"
        for error_type in ERROR_TYPE_ORDER
    ]
    return [path for path in shard_paths if path.exists()]


def read_full_judge_inputs_for_model(input_root: Path, tested_model: str) -> list[dict[str, Any]]:
    paths = find_full_judge_input_paths(input_root, tested_model)
    if not paths:
        raise FileNotFoundError(f"No full judge inputs found for {tested_model} under {input_root}")
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    rows.sort(key=lambda row: int(row["input_index"]))
    return rows


def set_process_log_path(path: Path | None) -> None:
    global CURRENT_PROCESS_LOG
    CURRENT_PROCESS_LOG = path


def _append_log_line(path: Path, line: str) -> None:
    ensure_directory(path.parent)
    last_error: Exception | None = None
    for _ in range(5):
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            return
        except PermissionError as exc:  # pragma: no cover - transient on Windows.
            last_error = exc
            time.sleep(0.2)
    if last_error is not None:
        raise last_error


def log_progress(message: str, *, live_console_path: Path | None = None) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    target_live_log = live_console_path or DEFAULT_LIVE_CONSOLE_LOG
    _append_log_line(target_live_log, line)
    if CURRENT_PROCESS_LOG is not None and CURRENT_PROCESS_LOG != target_live_log:
        _append_log_line(CURRENT_PROCESS_LOG, line)


def atomic_write_text(path: Path, text: str) -> None:
    ensure_directory(path.parent)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_directory(path.parent)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def read_json(path: Path) -> Any:
    return json.loads(read_text(path))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse JSONL line {line_number} in {path}") from exc
    return rows


def read_yaml_or_json(path: Path) -> Any:
    text = read_text(path).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except Exception as exc:  # pragma: no cover - fallback path.
            raise RuntimeError(
                f"Config file {path} is not valid JSON, and PyYAML is unavailable."
            ) from exc
        return yaml.safe_load(text)


def write_yaml_compatible(path: Path, payload: Any) -> None:
    # JSON is valid YAML, so this keeps the file human-editable without adding a hard
    # dependency on PyYAML for later reads.
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def load_judge_models_config(path: Path) -> list[JudgeModelConfig]:
    raw = read_yaml_or_json(path)
    judge_rows = raw.get("judges", [])
    return [JudgeModelConfig(**row) for row in judge_rows]


def load_judge_runtime_config(path: Path) -> JudgeRuntimeConfig:
    raw = read_yaml_or_json(path)
    # Ignore pre-release keys that looked configurable but were never consumed.
    for legacy_key in ["data_sample_root", "benchmark_data_root", "non_primary_root", "max_parallel_judges"]:
        raw.pop(legacy_key, None)
    return JudgeRuntimeConfig(**raw)


def current_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def latest_run_dir(error_type: str, model_name: str, *, step2_root: Path) -> Path:
    base = step2_root / error_type / model_name / "runs"
    dirs = [path for path in base.iterdir() if path.is_dir()]
    if not dirs:
        raise FileNotFoundError(f"No run directories found under {base}")

    def version_key(path: Path) -> tuple[int, str]:
        name = path.name
        if "_v" in name:
            suffix = name.rsplit("_v", 1)[-1]
            if suffix.isdigit():
                return int(suffix), name
        return 1, name

    dirs.sort(key=version_key)
    return dirs[-1]


def normalize_reasoning_content(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.lower() in JUDGE_EMPTY_REASONING_VALUES:
            return None
        return normalized or None
    normalized = str(value).strip()
    if normalized.lower() in JUDGE_EMPTY_REASONING_VALUES:
        return None
    return normalized or None


def normalize_content_text(value: Any) -> str:
    if value is None:
        return "(empty)"
    text = str(value).replace("\r\n", "\n").strip()
    return text or "(empty)"


def strip_banned_keys(value: Any, banned_keys: set[str]) -> Any:
    # Judge-visible payload should not leak dataset/source metadata, so remove the
    # banned keys recursively wherever they appear.
    if isinstance(value, dict):
        return {
            key: strip_banned_keys(subvalue, banned_keys)
            for key, subvalue in value.items()
            if key not in banned_keys
        }
    if isinstance(value, list):
        return [strip_banned_keys(item, banned_keys) for item in value]
    return value


def render_judge_prompt(template: str, record: dict[str, Any]) -> str:
    replacements = {
        "corrupted_query": normalize_content_text(record.get("corrupted_query")),
        "visible_payload": json.dumps(record.get("visible_payload"), ensure_ascii=False, indent=2),
        "brief_rationale": normalize_content_text(record.get("brief_rationale")),
        "model_content": normalize_content_text(record.get("model_content")),
        "model_reasoning_content": (
            json.dumps(record.get("model_reasoning_content"), ensure_ascii=False)
            if record.get("model_reasoning_content") is None
            else normalize_content_text(record.get("model_reasoning_content"))
        ),
    }
    prompt_text = template
    for field_name, replacement in replacements.items():
        prompt_text = prompt_text.replace(f"{{{{{field_name}}}}}", replacement)
    return prompt_text


def normalize_chat_completions_url(url: str) -> str:
    normalized = (url or "").strip().rstrip("/")
    if not normalized:
        return normalized
    if normalized.endswith("/chat/completions"):
        return normalized
    if normalized.endswith("/v1"):
        return f"{normalized}/chat/completions"
    return normalized


def build_request_headers(config: JudgeModelConfig) -> dict[str, str]:
    api_key = (config.api_key or "").strip()
    if not api_key:
        raise RuntimeError(f"`api_key` is empty for {config.judge_id}.")
    return {
        "Content-Type": "application/json",
        "Accept": "application/json",
        config.api_key_header_name: f"{config.api_key_prefix}{api_key}",
    }


def build_request_body(config: JudgeModelConfig, prompt_text: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": config.model_name,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    if config.temperature is not None:
        body["temperature"] = config.temperature
    if config.max_tokens is not None:
        body["max_tokens"] = config.max_tokens
    return body


def request_chat_completion(
    config: JudgeModelConfig,
    prompt_text: str,
) -> tuple[int, dict[str, Any]]:
    headers = build_request_headers(config)
    body = build_request_body(config, prompt_text)
    request_url = normalize_chat_completions_url(config.chat_completions_url)
    if not request_url:
        raise RuntimeError(f"`chat_completions_url` is empty for {config.judge_id}.")
    if not config.model_name.strip():
        raise RuntimeError(f"`model_name` is empty for {config.judge_id}.")

    request = urllib_request.Request(
        url=request_url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib_request.urlopen(request, timeout=config.timeout_seconds) as response:
        status_code = getattr(response, "status", 200)
        payload = json.loads(response.read().decode("utf-8"))
        return status_code, payload


def flatten_message_content(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    text_parts.append(item["content"])
        return "".join(text_parts) if text_parts else None
    return str(content)


def extract_response_text(raw_response: dict[str, Any]) -> str | None:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0] or {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    candidates = [
        message.get("content"),
        first_choice.get("content") if isinstance(first_choice, dict) else None,
        raw_response.get("content"),
        raw_response.get("output_text"),
    ]
    for candidate in candidates:
        flattened = flatten_message_content(candidate)
        if flattened:
            return flattened
    return None


def extract_finish_reason(raw_response: dict[str, Any]) -> str | None:
    choices = raw_response.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0] or {}
        if isinstance(first_choice, dict):
            finish_reason = first_choice.get("finish_reason")
            if finish_reason is not None:
                return str(finish_reason)
    return None


def extract_usage(raw_response: dict[str, Any]) -> dict[str, Any] | None:
    usage = raw_response.get("usage")
    return usage if isinstance(usage, dict) else None


def extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fenced_match:
        return fenced_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object detected in raw_response.")
    return text[start : end + 1]


def parse_sample_indexes_from_model_readable_doc(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    return SAMPLE_INDEX_PATTERN.findall(text)
