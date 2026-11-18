from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request


REPO_ROOT = Path(__file__).resolve().parents[2]
STEP1_INPUT_ROOT = REPO_ROOT / "outputs" / "step1_recllm_inputs"
STEP2_OUTPUT_ROOT = REPO_ROOT / "outputs" / "step2_runner"
DEFAULT_LIVE_CONSOLE_LOG = REPO_ROOT / "live_console.log"
CURRENT_PROCESS_LOG: Path | None = None
ERROR_TYPE_ORDER = ["U1", "U2", "I1", "I2", "I3", "I4", "X1", "X2", "B1", "B2"]
# step2 所有启动器共享的模型顺序（model order，模型顺序）。
MODEL_NAME_ORDER = [
    "gpt-5.5",
    "claude-sonnet-4-6",
    "gemini-3.1-pro-preview",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "qwen3.5-plus",
    "qwen3.5-397b-a17b",
    "qwen3.5-122b-a10b",
    "qwen3.5-35b-a3b",
    "llama-3.1-70b-instruct",
    "llama-3.1-8b-instruct",
]


@dataclass
class RunnerConfig:
    chat_completions_url: str
    model_name: str
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_key_header_name: str = "Authorization"
    api_key_prefix: str = "Bearer "
    timeout_seconds: int = 120
    max_retries: int = 3
    retry_backoff_seconds: float = 3.0
    request_interval_seconds: float = 0.0
    is_thinking_model: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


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
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.2)
    if last_error is not None:
        raise last_error


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    # 无论当前是否写入独立日志，都额外同步到根目录 live_console.log，方便统一盯进度。
    _append_log_line(DEFAULT_LIVE_CONSOLE_LOG, line)
    if CURRENT_PROCESS_LOG is not None and CURRENT_PROCESS_LOG != DEFAULT_LIVE_CONSOLE_LOG:
        _append_log_line(CURRENT_PROCESS_LOG, line)


def atomic_write_text(path: Path, text: str) -> None:
    ensure_directory(path.parent)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def load_runner_config(path: Path) -> RunnerConfig:
    raw = read_json(path)
    return RunnerConfig(**raw)


def default_error_type_model_root(
    error_type: str,
    model_name: str,
    output_root: Path | None = None,
) -> Path:
    root = output_root or STEP2_OUTPUT_ROOT
    return root / error_type / model_name


def default_error_type_model_config_path(
    error_type: str,
    model_name: str,
    config_root: Path | None = None,
) -> Path:
    root = config_root or STEP2_OUTPUT_ROOT
    return root / error_type / model_name / "api_config.json"


def current_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    slug = slug.strip("._-")
    return slug or "run"


def normalize_chat_completions_url(url: str) -> str:
    normalized = url.strip().rstrip("/")
    # 允许配置里只填 base URL（基础地址），这里统一补成真正的 chat/completions 接口。
    if normalized.endswith("/chat/completions"):
        return normalized
    if normalized.endswith("/v1"):
        return f"{normalized}/chat/completions"
    return normalized


def build_request_body(config: RunnerConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": config.model_name,
        "messages": messages,
    }
    if config.temperature is not None:
        body["temperature"] = config.temperature
    if config.top_p is not None:
        body["top_p"] = config.top_p
    if config.max_tokens is not None:
        body["max_tokens"] = config.max_tokens
    body.update(config.extra_body)
    return body


def build_request_headers(config: RunnerConfig, *, require_api_key: bool) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        **config.extra_headers,
    }
    api_key = (config.api_key or "").strip()
    if not api_key and config.api_key_env:
        api_key = os.getenv(config.api_key_env, "")
    if require_api_key and not api_key:
        if config.api_key_env:
            raise RuntimeError(
                f"Both `api_key` and environment variable `{config.api_key_env}` are empty or missing."
            )
        raise RuntimeError("`api_key` is empty and no `api_key_env` fallback was provided.")
    if api_key:
        headers[config.api_key_header_name] = f"{config.api_key_prefix}{api_key}"
    return headers


def request_chat_completion(config: RunnerConfig, body: dict[str, Any], *, require_api_key: bool) -> tuple[int, dict[str, Any]]:
    headers = build_request_headers(config, require_api_key=require_api_key)
    request_data = json.dumps(body).encode("utf-8")
    request_url = normalize_chat_completions_url(config.chat_completions_url)
    request = urllib_request.Request(
        url=request_url,
        data=request_data,
        headers=headers,
        method="POST",
    )
    with urllib_request.urlopen(request, timeout=config.timeout_seconds) as response:
        status_code = getattr(response, "status", 200)
        response_text = response.read().decode("utf-8")
        response_json = json.loads(response_text)
        return status_code, response_json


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
                continue
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", ""))
            if item_type in {"text", "output_text"} and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            elif isinstance(item.get("content"), str):
                text_parts.append(item["content"])
        return "".join(text_parts) if text_parts else None
    return str(content)


def extract_reasoning_content(raw_response: dict[str, Any]) -> str | None:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0] or {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    candidates = [
        message.get("reasoning_content"),
        first_choice.get("reasoning_content") if isinstance(first_choice, dict) else None,
        raw_response.get("reasoning_content"),
        message.get("reasoning"),
    ]
    for candidate in candidates:
        flattened = flatten_message_content(candidate)
        if flattened:
            return flattened
    return None


def extract_response_content(raw_response: dict[str, Any]) -> str | None:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0] or {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    return flatten_message_content(message.get("content"))


def extract_finish_reason(raw_response: dict[str, Any]) -> str | None:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0] or {}
    if isinstance(first_choice, dict):
        finish_reason = first_choice.get("finish_reason")
        return None if finish_reason is None else str(finish_reason)
    return None


def extract_reasoning_content_from_think_tags(content: str | None) -> str | None:
    if not content:
        return None
    matches = re.findall(r"<think>(.*?)</think>", content, flags=re.IGNORECASE | re.DOTALL)
    if not matches:
        return None
    extracted = "\n\n".join(match.strip() for match in matches if match.strip())
    return extracted or None


def summarize_error(exc: Exception) -> str:
    if isinstance(exc, urllib_error.HTTPError):
        try:
            body = exc.read().decode("utf-8")
        except Exception:
            body = ""
        return f"HTTPError {exc.code}: {body or exc.reason}"
    if isinstance(exc, urllib_error.URLError):
        return f"URLError: {exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def load_existing_result_state(path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, int]]:
    latest_by_input_index: dict[int, dict[str, Any]] = {}
    attempt_counts: dict[int, int] = {}
    if not path.exists():
        return latest_by_input_index, attempt_counts
    for record in read_jsonl(path):
        input_index = int(record["input_index"])
        latest_by_input_index[input_index] = record
        attempt_counts[input_index] = attempt_counts.get(input_index, 0) + 1
    return latest_by_input_index, attempt_counts


def is_successful_record(record: dict[str, Any]) -> bool:
    return record.get("error") in (None, "", {})


def build_run_id(run_name: str, error_type: str, model_name: str) -> str:
    return (
        f"{slugify_name(run_name)}__{error_type}__{slugify_name(model_name)}__"
        f"{uuid.uuid4().hex[:10]}"
    )


def estimate_pending_runtime_seconds(
    pending_count: int,
    timeout_seconds: int,
    request_interval_seconds: float,
    dry_run: bool,
) -> float:
    if dry_run:
        return pending_count * 0.02
    per_request = min(max(timeout_seconds, 1), 8) + max(request_interval_seconds, 0.0)
    return pending_count * per_request


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60
    return f"{hours:.1f}h"
