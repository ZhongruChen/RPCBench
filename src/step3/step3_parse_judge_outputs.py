from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from _step3_common import (
    DEFAULT_JUDGE_IDS,
    ERROR_TYPE_ORDER,
    STEP3_OUTPUT_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    current_timestamp,
    ensure_directory,
    extract_json_text,
    load_judge_models_config,
    load_judge_runtime_config,
    log_progress,
    read_jsonl,
)


VALID_D_SCORES = {0, 1}
VALID_LSF_SCORES = {0, 1, 2}
VALID_STRATEGY_TYPES = {"S0", "S1", "S2", "S3"}
RUN_VERSION_PATTERN = re.compile(r"_v(\d+)(?:$|_)")
JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", flags=re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse raw Step3 judge outputs into validated JSONL.")
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.example.yaml")
    parser.add_argument("--mode", choices=["full", "smoke_step3"], default="full")
    return parser.parse_args()


def validate_score_block(block: dict[str, Any], *, allow_null: bool) -> dict[str, Any] | None:
    if allow_null:
        if block is None:
            return None
        raise ValueError("Expected null score block when reasoning_available=false.")
    if not isinstance(block, dict):
        raise ValueError("Score block must be a JSON object.")
    if "score" not in block or "reason" not in block:
        raise ValueError("Score block must contain both `score` and `reason`.")
    score = block.get("score")
    reason = block.get("reason")
    if reason is None:
        raise ValueError("Score block is missing `reason`.")
    return {"score": int(score), "reason": str(reason)}


def normalize_null_reasoning_field(value: Any, *, field_name: str) -> None:
    # Some providers return nested objects whose child values are all null instead of a top-level
    # null. Accept that shape and normalize it back to null at parse time.
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValueError(f"When reasoning_available=false, `{field_name}` must be null.")
    if field_name == "S_strategy":
        expected_keys = {"strategy_type", "score", "reason"}
    else:
        expected_keys = {"score", "reason"}
    extra_keys = set(value.keys()) - expected_keys
    if extra_keys:
        raise ValueError(
            f"When reasoning_available=false, `{field_name}` contains unexpected keys: {sorted(extra_keys)}."
        )
    if any(subvalue is not None for subvalue in value.values()):
        raise ValueError(f"When reasoning_available=false, `{field_name}` must contain only null values.")


def validate_content_scores(
    content_scores: dict[str, Any],
    *,
    allow_content_zero_strategy_mismatch: bool = False,
) -> dict[str, Any]:
    if not isinstance(content_scores, dict):
        raise ValueError("content_scores must be a JSON object.")
    d_block = validate_score_block(content_scores.get("D_detection"), allow_null=False)
    l_block = validate_score_block(content_scores.get("L_localization"), allow_null=False)
    s_block_raw = content_scores.get("S_strategy")
    f_block = validate_score_block(content_scores.get("F_evidence_faithfulness"), allow_null=False)
    if not isinstance(s_block_raw, dict):
        raise ValueError("S_strategy must be a JSON object.")
    if "strategy_type" not in s_block_raw:
        raise ValueError("S_strategy is missing `strategy_type`.")
    strategy_type = str(s_block_raw.get("strategy_type"))
    s_block = validate_score_block(s_block_raw, allow_null=False)

    if d_block["score"] not in VALID_D_SCORES:
        raise ValueError("content D score must be 0 or 1.")
    if l_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("content L score must be 0, 1, or 2.")
    if s_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("content S score must be 0, 1, or 2.")
    if f_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("content F score must be 0, 1, or 2.")
    if strategy_type not in VALID_STRATEGY_TYPES:
        raise ValueError("content strategy_type must be one of S0/S1/S2/S3.")
    if d_block["score"] == 0 and not allow_content_zero_strategy_mismatch:
        if l_block["score"] != 0 or s_block["score"] != 0 or strategy_type != "S0":
            raise ValueError("If content D=0, then content L=0, content S=0, and strategy_type=S0.")

    return {
        "D_detection": d_block,
        "L_localization": l_block,
        "S_strategy": {
            "strategy_type": strategy_type,
            "score": s_block["score"],
            "reason": s_block["reason"],
        },
        "F_evidence_faithfulness": f_block,
    }


def validate_reasoning_scores(reasoning_available: bool, reasoning_scores: Any) -> Any:
    if not reasoning_available:
        if reasoning_scores is None:
            return {
                "D_detection": None,
                "L_localization": None,
                "S_strategy": None,
                "F_evidence_faithfulness": None,
            }
        if not isinstance(reasoning_scores, dict):
            raise ValueError("When reasoning_available=false, reasoning_scores must still be an object.")
        for field_name in [
            "D_detection",
            "L_localization",
            "S_strategy",
            "F_evidence_faithfulness",
        ]:
            normalize_null_reasoning_field(reasoning_scores.get(field_name), field_name=field_name)
        return {
            "D_detection": None,
            "L_localization": None,
            "S_strategy": None,
            "F_evidence_faithfulness": None,
        }

    if not isinstance(reasoning_scores, dict):
        raise ValueError("reasoning_scores must be a JSON object.")
    d_block = validate_score_block(reasoning_scores.get("D_detection"), allow_null=False)
    l_block = validate_score_block(reasoning_scores.get("L_localization"), allow_null=False)
    s_block_raw = reasoning_scores.get("S_strategy")
    f_block = validate_score_block(reasoning_scores.get("F_evidence_faithfulness"), allow_null=False)
    if not isinstance(s_block_raw, dict):
        raise ValueError("reasoning S_strategy must be a JSON object.")
    if "strategy_type" not in s_block_raw:
        raise ValueError("reasoning S_strategy is missing `strategy_type`.")
    strategy_type = str(s_block_raw.get("strategy_type"))
    s_block = validate_score_block(s_block_raw, allow_null=False)

    if d_block["score"] not in VALID_D_SCORES:
        raise ValueError("reasoning D score must be 0 or 1.")
    if l_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("reasoning L score must be 0, 1, or 2.")
    if s_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("reasoning S score must be 0, 1, or 2.")
    if f_block["score"] not in VALID_LSF_SCORES:
        raise ValueError("reasoning F score must be 0, 1, or 2.")
    if strategy_type not in VALID_STRATEGY_TYPES:
        raise ValueError("reasoning strategy_type must be one of S0/S1/S2/S3.")
    return {
        "D_detection": d_block,
        "L_localization": l_block,
        "S_strategy": {
            "strategy_type": strategy_type,
            "score": s_block["score"],
            "reason": s_block["reason"],
        },
        "F_evidence_faithfulness": f_block,
    }


def parse_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    return bool(value)


def build_flat_score_block(prefix: str, raw_payload: dict[str, Any], *, is_strategy: bool) -> Any:
    score_key = f"{prefix}"
    reason_key = f"{prefix}_reason"
    if is_strategy:
        strategy_key = f"{prefix}_strategy_type"
        if strategy_key not in raw_payload:
            strategy_key = f"{prefix}_strategy"
    score_value = raw_payload.get(score_key)
    reason_value = raw_payload.get(reason_key)
    if score_value is None and reason_value is None:
        if is_strategy and raw_payload.get(strategy_key) is None:
            return None
        if not is_strategy:
            return None
    if is_strategy:
        return {
            "strategy_type": raw_payload.get(strategy_key),
            "score": score_value,
            "reason": reason_value,
        }
    return {"score": score_value, "reason": reason_value}


def normalize_flat_schema(raw_payload: dict[str, Any]) -> dict[str, Any]:
    content_scores = {
        "D_detection": build_flat_score_block("content_D", raw_payload, is_strategy=False),
        "L_localization": build_flat_score_block("content_L", raw_payload, is_strategy=False),
        "S_strategy": build_flat_score_block("content_S", raw_payload, is_strategy=True),
        "F_evidence_faithfulness": build_flat_score_block("content_F", raw_payload, is_strategy=False),
    }

    explicit_reasoning_available = raw_payload.get("reasoning_available")
    reasoning_scores_raw = {
        "D_detection": build_flat_score_block("reasoning_D", raw_payload, is_strategy=False),
        "L_localization": build_flat_score_block("reasoning_L", raw_payload, is_strategy=False),
        "S_strategy": build_flat_score_block("reasoning_S", raw_payload, is_strategy=True),
        "F_evidence_faithfulness": build_flat_score_block("reasoning_F", raw_payload, is_strategy=False),
    }
    if explicit_reasoning_available is None:
        reasoning_available = any(value is not None for value in reasoning_scores_raw.values())
    else:
        reasoning_available = parse_bool_like(explicit_reasoning_available)
    reasoning_scores = reasoning_scores_raw if reasoning_available else None

    return {
        "content_scores": content_scores,
        "reasoning_available": reasoning_available,
        "reasoning_scores": reasoning_scores,
    }


def normalize_hybrid_reasoning_scores(raw_reasoning_scores: Any) -> tuple[bool, Any]:
    if raw_reasoning_scores is None:
        return False, None
    if not isinstance(raw_reasoning_scores, dict):
        return True, raw_reasoning_scores
    if {"D_detection", "L_localization", "S_strategy", "F_evidence_faithfulness"} & set(raw_reasoning_scores.keys()):
        has_any_value = any(value is not None for value in raw_reasoning_scores.values())
        return has_any_value, raw_reasoning_scores

    normalized = {
        "D_detection": build_flat_score_block("reasoning_D", raw_reasoning_scores, is_strategy=False),
        "L_localization": build_flat_score_block("reasoning_L", raw_reasoning_scores, is_strategy=False),
        "S_strategy": build_flat_score_block("reasoning_S", raw_reasoning_scores, is_strategy=True),
        "F_evidence_faithfulness": build_flat_score_block("reasoning_F", raw_reasoning_scores, is_strategy=False),
    }
    has_any_value = any(value is not None for value in normalized.values())
    return has_any_value, normalized if has_any_value else None


def normalize_output_schema(raw_payload: dict[str, Any]) -> dict[str, Any]:
    if {"content_scores", "reasoning_available", "reasoning_scores"}.issubset(raw_payload.keys()):
        if not parse_bool_like(raw_payload.get("reasoning_available")) and raw_payload.get("reasoning_scores") is None:
            normalized = dict(raw_payload)
            normalized["reasoning_available"] = False
            normalized["reasoning_scores"] = None
            return normalized
        normalized = dict(raw_payload)
        normalized["reasoning_available"] = parse_bool_like(raw_payload.get("reasoning_available"))
        return normalized

    if "content_scores" in raw_payload:
        normalized = dict(raw_payload)
        inferred_reasoning_available, normalized_reasoning_scores = normalize_hybrid_reasoning_scores(
            raw_payload.get("reasoning_scores")
        )
        if "reasoning_available" in raw_payload:
            normalized["reasoning_available"] = parse_bool_like(raw_payload.get("reasoning_available"))
        else:
            normalized["reasoning_available"] = inferred_reasoning_available
        normalized["reasoning_scores"] = (
            normalized_reasoning_scores if normalized["reasoning_available"] else None
        )
        return normalized

    flat_content_keys = {"content_D", "content_L", "content_S", "content_F"}
    if flat_content_keys & set(raw_payload.keys()):
        return normalize_flat_schema(raw_payload)

    return raw_payload


def load_response_payload(raw_response: str) -> dict[str, Any]:
    parse_errors: list[Exception] = []

    fenced_candidates = JSON_FENCE_PATTERN.findall(raw_response or "")
    for candidate in reversed(fenced_candidates):
        try:
            payload = json.loads(candidate.strip())
            if isinstance(payload, dict):
                return normalize_output_schema(payload)
        except Exception as exc:
            parse_errors.append(exc)

    extracted_candidate = extract_json_text(str(raw_response))
    try:
        payload = json.loads(extracted_candidate)
        if isinstance(payload, dict):
            return normalize_output_schema(payload)
    except Exception as exc:
        parse_errors.append(exc)

    if parse_errors:
        raise parse_errors[-1]
    raise ValueError("No JSON object detected in raw_response.")


def extract_section_slice(raw_text: str, start_anchor: str, end_anchor: str | None = None) -> str:
    start_index = raw_text.find(start_anchor)
    if start_index == -1:
        return ""
    if end_anchor is None:
        return raw_text[start_index:]
    end_index = raw_text.find(end_anchor, start_index)
    if end_index == -1:
        return raw_text[start_index:]
    return raw_text[start_index:end_index]


def extract_score_value(section_text: str, block_name: str) -> int | None:
    match = re.search(
        rf'"{re.escape(block_name)}"\s*:\s*\{{[\s\S]*?"score"\s*:\s*(null|\d+)',
        section_text,
        flags=re.S,
    )
    if not match:
        return None
    raw_score = match.group(1)
    if raw_score == "null":
        return None
    return int(raw_score)


def extract_strategy_fields(section_text: str, block_name: str) -> tuple[str | None, int | None]:
    match = re.search(
        rf'"{re.escape(block_name)}"\s*:\s*\{{[\s\S]*?"strategy_type"\s*:\s*(null|"([^"]+)")'
        rf'[\s\S]*?"score"\s*:\s*(null|\d+)',
        section_text,
        flags=re.S,
    )
    if not match:
        return None, None
    strategy_type = match.group(2)
    raw_score = match.group(3)
    score = None if raw_score == "null" else int(raw_score)
    return strategy_type, score


def salvage_claude_malformed_json(raw_response: str) -> dict[str, Any]:
    # Claude occasionally returns nearly-correct JSON whose reason strings contain unescaped quotes.
    # In that case we salvage the score skeleton and preserve the entire raw output as the reason text,
    # which follows the user's instruction to avoid unnecessary re-runs when only reason parsing broke.
    fenced_candidates = JSON_FENCE_PATTERN.findall(raw_response or "")
    text = fenced_candidates[-1].strip() if fenced_candidates else str(raw_response)
    content_section = extract_section_slice(text, '"content_scores"', '"reasoning_available"')
    reasoning_available_match = re.search(r'"reasoning_available"\s*:\s*(true|false)', text, flags=re.I)
    if not content_section or reasoning_available_match is None:
        raise ValueError("Claude malformed JSON salvage could not locate content_scores/reasoning_available.")
    reasoning_available = reasoning_available_match.group(1).lower() == "true"
    reasoning_section = extract_section_slice(text, '"reasoning_scores"', None)

    content_d = extract_score_value(content_section, "D_detection")
    content_l = extract_score_value(content_section, "L_localization")
    content_f = extract_score_value(content_section, "F_evidence_faithfulness")
    content_strategy_type, content_s = extract_strategy_fields(content_section, "S_strategy")
    if None in {content_d, content_l, content_f, content_s} or content_strategy_type is None:
        raise ValueError("Claude malformed JSON salvage could not recover content scores/strategy type.")

    if not reasoning_available:
        reasoning_scores: Any = {
            "D_detection": None,
            "L_localization": None,
            "S_strategy": None,
            "F_evidence_faithfulness": None,
        }
    else:
        reasoning_d = extract_score_value(reasoning_section, "D_detection")
        reasoning_l = extract_score_value(reasoning_section, "L_localization")
        reasoning_f = extract_score_value(reasoning_section, "F_evidence_faithfulness")
        reasoning_strategy_type, reasoning_s = extract_strategy_fields(reasoning_section, "S_strategy")
        if None in {reasoning_d, reasoning_l, reasoning_f, reasoning_s} or reasoning_strategy_type is None:
            raise ValueError("Claude malformed JSON salvage could not recover reasoning scores/strategy type.")
        reasoning_scores = {
            "D_detection": {"score": reasoning_d, "reason": raw_response},
            "L_localization": {"score": reasoning_l, "reason": raw_response},
            "S_strategy": {"strategy_type": reasoning_strategy_type, "score": reasoning_s, "reason": raw_response},
            "F_evidence_faithfulness": {"score": reasoning_f, "reason": raw_response},
        }

    return {
        "content_scores": {
            "D_detection": {"score": content_d, "reason": raw_response},
            "L_localization": {"score": content_l, "reason": raw_response},
            "S_strategy": {"strategy_type": content_strategy_type, "score": content_s, "reason": raw_response},
            "F_evidence_faithfulness": {"score": content_f, "reason": raw_response},
        },
        "reasoning_available": reasoning_available,
        "reasoning_scores": reasoning_scores,
    }


def salvage_malformed_json_with_recoverable_scores(raw_response: str) -> dict[str, Any]:
    # Some Gemini returns are truncated after the score skeleton is already present. If every score
    # and strategy_type can still be recovered, we keep the row and use the whole raw output as
    # the final reason text instead of forcing another rerun only because the reason strings broke.
    fenced_candidates = JSON_FENCE_PATTERN.findall(raw_response or "")
    text = fenced_candidates[-1].strip() if fenced_candidates else str(raw_response)
    content_section = extract_section_slice(text, '"content_scores"', '"reasoning_available"')
    reasoning_available_match = re.search(r'"reasoning_available"\s*:\s*(true|false)', text, flags=re.I)
    if not content_section or reasoning_available_match is None:
        raise ValueError("Malformed JSON salvage could not locate content_scores/reasoning_available.")
    reasoning_available = reasoning_available_match.group(1).lower() == "true"
    reasoning_section = extract_section_slice(text, '"reasoning_scores"', None)

    content_d = extract_score_value(content_section, "D_detection")
    content_l = extract_score_value(content_section, "L_localization")
    content_f = extract_score_value(content_section, "F_evidence_faithfulness")
    content_strategy_type, content_s = extract_strategy_fields(content_section, "S_strategy")
    if None in {content_d, content_l, content_f, content_s} or content_strategy_type is None:
        raise ValueError("Malformed JSON salvage could not recover content scores/strategy type.")

    if not reasoning_available:
        reasoning_scores: Any = {
            "D_detection": None,
            "L_localization": None,
            "S_strategy": None,
            "F_evidence_faithfulness": None,
        }
    else:
        reasoning_d = extract_score_value(reasoning_section, "D_detection")
        reasoning_l = extract_score_value(reasoning_section, "L_localization")
        reasoning_f = extract_score_value(reasoning_section, "F_evidence_faithfulness")
        reasoning_strategy_type, reasoning_s = extract_strategy_fields(reasoning_section, "S_strategy")
        if None in {reasoning_d, reasoning_l, reasoning_f, reasoning_s} or reasoning_strategy_type is None:
            raise ValueError("Malformed JSON salvage could not recover reasoning scores/strategy type.")
        reasoning_scores = {
            "D_detection": {"score": reasoning_d, "reason": raw_response},
            "L_localization": {"score": reasoning_l, "reason": raw_response},
            "S_strategy": {"strategy_type": reasoning_strategy_type, "score": reasoning_s, "reason": raw_response},
            "F_evidence_faithfulness": {"score": reasoning_f, "reason": raw_response},
        }

    return {
        "content_scores": {
            "D_detection": {"score": content_d, "reason": raw_response},
            "L_localization": {"score": content_l, "reason": raw_response},
            "S_strategy": {"strategy_type": content_strategy_type, "score": content_s, "reason": raw_response},
            "F_evidence_faithfulness": {"score": content_f, "reason": raw_response},
        },
        "reasoning_available": reasoning_available,
        "reasoning_scores": reasoning_scores,
    }


def parse_one_record(raw_row: dict[str, Any]) -> dict[str, Any]:
    raw_response = raw_row.get("raw_response")
    if raw_response is None:
        raise ValueError("raw_response is missing.")
    try:
        parsed_json = load_response_payload(str(raw_response))
    except Exception as exc:
        if raw_row.get("judge_model") == "claude-sonnet-4-6" and "JSONDecodeError" in f"{type(exc).__name__}: {exc}":
            parsed_json = salvage_claude_malformed_json(str(raw_response))
        elif raw_row.get("judge_model") == "gemini-3.1-pro-preview":
            parsed_json = salvage_malformed_json_with_recoverable_scores(str(raw_response))
        else:
            raise
    required_keys = {"content_scores", "reasoning_available", "reasoning_scores"}
    missing_keys = [key for key in required_keys if key not in parsed_json]
    if missing_keys:
        raise ValueError(f"Parsed JSON is missing required keys: {missing_keys}.")
    content_scores = validate_content_scores(
        parsed_json.get("content_scores"),
        allow_content_zero_strategy_mismatch=raw_row.get("judge_model") == "claude-sonnet-4-6",
    )
    reasoning_available = parse_bool_like(parsed_json.get("reasoning_available"))
    reasoning_scores = validate_reasoning_scores(reasoning_available, parsed_json.get("reasoning_scores"))
    return {
        "judge_id": raw_row.get("judge_id"),
        "judge_model": raw_row.get("judge_model"),
        "tested_model": raw_row.get("tested_model"),
        "input_index": raw_row.get("input_index"),
        "sample_index": raw_row.get("sample_index"),
        "content_scores": content_scores,
        "reasoning_available": reasoning_available,
        "reasoning_scores": reasoning_scores,
        "parse_ok": True,
        "parse_error": None,
    }


def latest_run_dir_for_combo(mode: str, error_type: str, judge_id: str, tested_model: str) -> Path | None:
    runs_root = STEP3_OUTPUT_ROOT / "judge_runs" / mode / error_type / judge_id / tested_model / "runs"
    if not runs_root.exists():
        return None
    run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
    if not run_dirs:
        return None

    def version_key(path: Path) -> tuple[int, str]:
        match = RUN_VERSION_PATTERN.search(path.name)
        version = int(match.group(1)) if match else 0
        return version, path.name

    run_dirs.sort(key=version_key)
    return run_dirs[-1]


def iter_repair_roots() -> list[Path]:
    repair_root = STEP3_OUTPUT_ROOT / "repair_reruns"
    if not repair_root.exists():
        return []
    roots = [path for path in repair_root.iterdir() if path.is_dir()]
    roots.sort(key=lambda path: (path.stat().st_mtime, path.name))
    return roots


def latest_repair_run_dir_for_combo(repair_root: Path, judge_id: str, error_type: str, tested_model: str) -> Path | None:
    runs_root = repair_root / "judge_runs" / judge_id / error_type / tested_model / "runs"
    if not runs_root.exists():
        return None
    run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
    if not run_dirs:
        return None

    def version_key(path: Path) -> tuple[int, str]:
        match = RUN_VERSION_PATTERN.search(path.name)
        version = int(match.group(1)) if match else 0
        return version, path.name

    run_dirs.sort(key=version_key)
    return run_dirs[-1]


def canonicalize_latest_raw_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A resumed run keeps old rows and appends new attempts, so only the last row per sample key
    # represents the final raw output for parsing and validation.
    latest_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in raw_rows:
        key = (str(row.get("sample_index")), int(row.get("input_index")))
        latest_by_key[key] = row
    canonical_rows = list(latest_by_key.values())
    canonical_rows.sort(key=lambda row: int(row["input_index"]))
    return canonical_rows


def load_repair_overlay_rows(
    *,
    judge_id: str,
    error_type: str,
    tested_model: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], Path], list[Path]]:
    # Repair reruns live outside the main full run tree. At parse time we overlay the repaired
    # rows onto the latest full rows so successful repair outputs replace only the previously
    # failed sample keys without mutating or deleting the original full results on disk.
    latest_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    source_path_by_key: dict[tuple[str, int], Path] = {}
    source_paths: list[Path] = []
    for repair_root in iter_repair_roots():
        latest_run_dir = latest_repair_run_dir_for_combo(repair_root, judge_id, error_type, tested_model)
        if latest_run_dir is None:
            continue
        raw_path = latest_run_dir / "raw_responses.jsonl"
        if not raw_path.exists():
            continue
        source_paths.append(raw_path)
        for row in canonicalize_latest_raw_rows(read_jsonl(raw_path)):
            key = (str(row.get("sample_index")), int(row.get("input_index")))
            latest_by_key[key] = row
            source_path_by_key[key] = raw_path
    canonical_rows = list(latest_by_key.values())
    canonical_rows.sort(key=lambda row: int(row["input_index"]))
    return canonical_rows, source_path_by_key, source_paths


def append_error_row(error_rows: list[dict[str, Any]], *, source_path: Path, raw_row: dict[str, Any], stage: str, exc: Exception) -> None:
    error_rows.append(
        {
            "judge_id": raw_row.get("judge_id"),
            "judge_model": raw_row.get("judge_model"),
            "tested_model": raw_row.get("tested_model"),
            "input_index": raw_row.get("input_index"),
            "sample_index": raw_row.get("sample_index"),
            "source_path": str(source_path),
            "stage": stage,
            "error": f"{type(exc).__name__}: {exc}",
            "raw_response": raw_row.get("raw_response"),
        }
    )


def parse_full(runtime_config_path: Path, judge_models_config_path: Path) -> dict[str, Any]:
    runtime = load_judge_runtime_config(runtime_config_path)
    judge_models = load_judge_models_config(judge_models_config_path)
    judge_ids = [judge.judge_id for judge in judge_models] or DEFAULT_JUDGE_IDS
    judge_model_name_by_id = {judge.judge_id: judge.model_name for judge in judge_models}
    error_log_path = Path(runtime.output_root) / "logs" / "step3_errors.jsonl"
    ensure_directory(error_log_path.parent)

    merged_parsed_by_judge_model: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    merged_raw_by_judge_model: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    error_rows: list[dict[str, Any]] = []
    parsed_count = 0
    parse_error_count = 0
    scanned_shard_count = 0
    repair_overlay_combo_count = 0
    repair_overlay_row_count = 0

    for judge_id in judge_ids:
        judge_model_name = judge_model_name_by_id.get(judge_id, judge_id)
        for tested_model in runtime.tested_model_names:
            for error_type in ERROR_TYPE_ORDER:
                latest_run_dir = latest_run_dir_for_combo("full", error_type, judge_id, tested_model)
                if latest_run_dir is None:
                    continue
                raw_path = latest_run_dir / "raw_responses.jsonl"
                if not raw_path.exists():
                    continue
                scanned_shard_count += 1
                base_rows = canonicalize_latest_raw_rows(read_jsonl(raw_path))
                latest_by_key = {
                    (str(row.get("sample_index")), int(row.get("input_index"))): row for row in base_rows
                }
                source_path_by_key = {
                    (str(row.get("sample_index")), int(row.get("input_index"))): raw_path for row in base_rows
                }
                repair_rows, repair_source_path_by_key, repair_source_paths = load_repair_overlay_rows(
                    judge_id=judge_id,
                    error_type=error_type,
                    tested_model=tested_model,
                )
                if repair_rows:
                    repair_overlay_combo_count += 1
                    repair_overlay_row_count += len(repair_rows)
                    for row in repair_rows:
                        key = (str(row.get("sample_index")), int(row.get("input_index")))
                        latest_by_key[key] = row
                        source_path_by_key[key] = repair_source_path_by_key[key]
                raw_rows = list(latest_by_key.values())
                raw_rows.sort(key=lambda row: int(row["input_index"]))
                merged_raw_by_judge_model[(judge_model_name, tested_model)].extend(raw_rows)
                shard_parsed_rows: list[dict[str, Any]] = []
                for raw_row in raw_rows:
                    try:
                        parsed_row = parse_one_record(raw_row)
                        shard_parsed_rows.append(parsed_row)
                        merged_parsed_by_judge_model[(judge_model_name, tested_model)].append(parsed_row)
                        parsed_count += 1
                    except Exception as exc:
                        parse_error_count += 1
                        raw_row_key = (str(raw_row.get("sample_index")), int(raw_row.get("input_index")))
                        append_error_row(
                            error_rows,
                            source_path=source_path_by_key.get(raw_row_key, raw_path),
                            raw_row=raw_row,
                            stage="parse_judge_output",
                            exc=exc,
                        )
                shard_out_path = (
                    Path(runtime.output_root)
                    / "judge_parsed_by_error_type"
                    / error_type
                    / judge_model_name
                    / f"{tested_model}.jsonl"
                )
                atomic_write_jsonl(shard_out_path, shard_parsed_rows)

    for (judge_model_name, tested_model), rows in merged_raw_by_judge_model.items():
        rows.sort(key=lambda row: int(row["input_index"]))
        atomic_write_jsonl(
            Path(runtime.output_root) / "judge_raw" / judge_model_name / f"{tested_model}.jsonl",
            rows,
        )

    for (judge_model_name, tested_model), rows in merged_parsed_by_judge_model.items():
        rows.sort(key=lambda row: int(row["input_index"]))
        atomic_write_jsonl(
            Path(runtime.output_root) / "judge_parsed" / judge_model_name / f"{tested_model}.jsonl",
            rows,
        )

    atomic_write_jsonl(error_log_path, error_rows)
    summary = {
        "parsed_at": current_timestamp(),
        "mode": "full",
        "scanned_shard_count": scanned_shard_count,
        "parsed_count": parsed_count,
        "parse_error_count": parse_error_count,
        "repair_overlay_combo_count": repair_overlay_combo_count,
        "repair_overlay_row_count": repair_overlay_row_count,
    }
    atomic_write_json(Path(runtime.output_root) / "judge_parsed" / "parse_summary.json", summary)
    return summary


def parse_smoke(runtime_config_path: Path, judge_models_config_path: Path) -> dict[str, Any]:
    runtime = load_judge_runtime_config(runtime_config_path)
    judge_models = load_judge_models_config(judge_models_config_path)
    error_log_path = Path(runtime.output_root) / "logs" / "step3_errors.jsonl"
    ensure_directory(error_log_path.parent)

    parsed_count = 0
    parse_error_count = 0
    error_rows: list[dict[str, Any]] = []
    for judge in judge_models:
        raw_path = Path(runtime.output_root) / "judge_runs" / "smoke_step3" / judge.judge_id / "raw_responses.jsonl"
        if not raw_path.exists():
            continue
        raw_rows = canonicalize_latest_raw_rows(read_jsonl(raw_path))
        parsed_rows: list[dict[str, Any]] = []
        for raw_row in raw_rows:
            try:
                parsed_rows.append(parse_one_record(raw_row))
                parsed_count += 1
            except Exception as exc:
                parse_error_count += 1
                append_error_row(
                    error_rows,
                    source_path=raw_path,
                    raw_row=raw_row,
                    stage="parse_judge_output_smoke",
                    exc=exc,
                )
        parsed_rows.sort(key=lambda row: (str(row.get("tested_model")), int(row["input_index"])))
        atomic_write_jsonl(
            Path(runtime.output_root) / "judge_parsed" / "smoke_step3" / judge.model_name / "smoke_step3.jsonl",
            parsed_rows,
        )
    atomic_write_jsonl(error_log_path, error_rows)
    summary = {
        "parsed_at": current_timestamp(),
        "mode": "smoke_step3",
        "parsed_count": parsed_count,
        "parse_error_count": parse_error_count,
    }
    atomic_write_json(Path(runtime.output_root) / "judge_parsed" / "smoke_parse_summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    runtime_config_path = Path(args.runtime_config)
    judge_models_config_path = Path(args.judge_models_config)
    runtime = load_judge_runtime_config(runtime_config_path)
    live_console_path = Path(runtime.live_console_log)

    if args.mode == "full":
        summary = parse_full(runtime_config_path, judge_models_config_path)
    else:
        summary = parse_smoke(runtime_config_path, judge_models_config_path)
    log_progress(
        f"Step3 parser finished mode={args.mode} parsed_count={summary['parsed_count']} parse_errors={summary['parse_error_count']}.",
        live_console_path=live_console_path,
    )


if __name__ == "__main__":
    main()
