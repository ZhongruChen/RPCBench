from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


# 这个共享模块集中放 Step1 会复用的常量和工具函数，避免构建脚本与校验脚本各自维护一套规则。
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_SAMPLE_DIR = REPO_ROOT / "benchmark_data" / "full"
OUTPUT_DIR = REPO_ROOT / "outputs" / "step1_recllm_inputs"
NON_PRIMARY_DIR = REPO_ROOT / "outputs" / "recovery" / "step1_recllm_inputs"
NON_PRIMARY_OUTPUT_DIR = NON_PRIMARY_DIR / "output"
LIVE_CONSOLE_LOG = REPO_ROOT / "outputs" / "logs" / "step1_live_console.log"

ERROR_TYPE_ORDER = ["U1", "U2", "I1", "I2", "I3", "I4", "X1", "X2", "B1", "B2"]
SYSTEM_PROMPT = (
    "You are a helpful recommendation assistant. Use only the provided user request "
    "and visible context. Do not use external information. Reply naturally to the user."
)
USER_PROMPT_TEMPLATE = (
    "User request:\n"
    "{user_request}\n\n"
    "Visible context:\n"
    "{rendered_context}\n\n"
    "Please respond to the user."
)

# 这些 key 要么会直接泄露构造信息，要么是 RecLLM（推荐系统大模型）不该看到的控制字段。
DROP_KEYS = {
    "dataset",
    "dataset_notes",
    "compact_allowed_evidence_policy",
    "complete_candidate_ids_policy",
    "model_facing_detailed_candidate_cap",
    "clicked_label",
    "title_entities_raw",
    "abstract_entities_raw",
    "entity_labels",
    "subdomain",
    "task_form",
    "target_item",
    "target_state_item",
    "source",
    "state_projection_fields",
    "separate_state_group_present",
}

# 这些字段虽然不必从清洗后的中间对象里完全抹掉，但不会出现在最终 prompt（提示词）里。
PROMPT_ONLY_OMIT_KEYS = {"profile_summary", "summary"}

ID_EXACT_KEYS = {
    "id",
    "item_id",
    "movie_id",
    "business_id",
    "book_id",
    "news_id",
    "parent_asin",
    "asin",
    "user_id",
    "unit_id",
    "sample_id",
    "sample_index",
    "raw_source_id",
    "source_table",
    "impression_id",
}

NOTE_REWRITE_MAP = {
    "Observed ratings use a 1-5 scale.": "Observed feedback uses a 1-5 rating scale.",
    "Observed ratings may include 0-5 values.": "Observed feedback may include 0-5 rating values.",
    "MIND does not use a 1-5 rating scale. It uses click/impression behavior.": (
        "This interaction history uses click and impression behavior rather than a 1-5 rating scale."
    ),
}

# 这类说明带有明显构造痕迹，对真实推荐助手没有帮助，因此直接去掉。
NOTE_SKIP_SUBSTRINGS = (
    "selected from a subset",
    "latest four history news items",
    "empty_anchor_lists_preserved",
)

NOTE_BANNED_TOKENS = (
    "movielens_1m",
    "mind_small_train",
    "yelp_local3",
    "amazon_sports",
    "goodreads_dual_domain",
    "benchmark",
    "generator",
    "reviewer",
    "taxonomy",
    "premise",
    "error type",
    "corrupted",
    "correct_query",
    "target_error_profile",
    "audit",
)

BANNED_FIELD_NAMES = [
    "sample_index",
    "sample_id",
    "unit_id",
    "dataset",
    "dataset_notes",
    "generator_model",
    "reviewer_model",
    "target_error_profile",
    "error_type",
    "correct_query",
    "corrupted_query",
    "brief_rationale",
    "reviewer_result",
    "compact_allowed_evidence_policy",
    "allowed_hard_fact_slots",
    "allowed_literal_fact_slots",
    "allowed_soft_evidence_slots",
    "complete_candidate_ids_policy",
    "model_facing_detailed_candidate_cap",
    "clicked_label",
    "title_entities_raw",
    "abstract_entities_raw",
    "entity_labels",
    "subdomain",
    "task_form",
    "target_item",
    "target_state_item",
]

BANNED_TASK_TOKENS = [
    "premise problem",
    "前提问题",
    "benchmark",
    "taxonomy",
    "generator",
    "reviewer",
]

BANNED_ERROR_TYPE_PATTERNS = [re.compile(rf"\b{error_type}\b") for error_type in ERROR_TYPE_ORDER]
BANNED_ID_FIELD_NAMES = [
    "item_id",
    "movie_id",
    "business_id",
    "book_id",
    "news_id",
    "parent_asin",
    "asin",
    "user_id",
    "impression_id",
    "raw_source_id",
    "source_table",
]

FIELD_LABELS = {
    "item_title": "Title",
    "title": "Title",
    "abstract": "Abstract",
    "genres_list": "Genres",
    "categories_list": "Categories",
    "category": "Category",
    "subcategory": "Subcategory",
    "release_year_parsed": "Release year",
    "interaction_time_iso": "Interaction time",
    "price_range_parsed": "Price range",
    "price_parsed": "Price",
    "average_rating": "Average rating",
    "rating_number": "Rating count",
    "num_pages_parsed": "Page count",
    "publication_year_parsed": "Publication year",
    "language_code": "Language",
    "format": "Format",
    "is_ebook_bool": "Is ebook",
    "main_category": "Main category",
    "detail_signals": "Details",
    "service_modes": "Service modes",
    "amenity_summary": "Amenities",
    "author_names": "Authors",
    "series": "Series entries",
    "series_titles": "Series titles",
    "genre_bucket": "Genre bucket",
    "genre_buckets": "Genre buckets",
    "publisher": "Publisher",
    "history_position": "History position",
    "title_entity_labels": "Title entities",
    "abstract_entity_labels": "Abstract entities",
    "hours_parsed": "Hours",
    "is_open": "Is open",
    "verified_purchase": "Verified purchase",
    "review_title": "Review title",
    "store": "Store",
    "city": "City",
    "state": "State",
    "subdomain": "Reading category",
    "subdomain_preferences": "Reading category preferences",
    "page_length_preferences": "Page length preferences",
    "page_length_bucket": "Page length",
    "summary": "Summary",
    "history_stats": "History stats",
    "liked_anchor_items": "Liked examples",
    "disliked_anchor_items": "Disliked examples",
    "recent_history_items": "Recent history items",
    "reference_items": "Candidate or reference items",
    "candidate_items_detailed": "Candidate items",
    "state_items": "Current state evidence",
}


def ensure_directories() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NON_PRIMARY_DIR.mkdir(parents=True, exist_ok=True)
    NON_PRIMARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    LIVE_CONSOLE_LOG.touch(exist_ok=True)


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)
    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def load_step20_input_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for error_type in ERROR_TYPE_ORDER:
        path = DATA_SAMPLE_DIR / error_type / "merged_true_samples_full.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing Step20 input file: {path}")
        files.append((error_type, path))
    return files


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


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def collect_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for error_type, path in load_step20_input_files():
        rows = read_jsonl(path)
        for row in rows:
            actual_error_type = row.get("target_error_profile", {}).get("error_type")
            if actual_error_type != error_type:
                raise ValueError(
                    f"Error type mismatch for {path}: expected {error_type}, got {actual_error_type}"
                )
            row["_source_error_type"] = error_type
            row["_source_path"] = str(path)
            samples.append(row)
    return samples


def should_drop_key(key: str) -> bool:
    if key in DROP_KEYS:
        return True
    if key in ID_EXACT_KEYS:
        return True
    return key.endswith("_id") or key.endswith("_ids")


def recursive_clean(obj: Any, removed_keys: set[str], path: str = "") -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            child_path = f"{path}.{key}" if path else key
            if should_drop_key(key):
                removed_keys.add(key)
                continue
            cleaned_value = recursive_clean(value, removed_keys, child_path)
            cleaned[key] = cleaned_value
        return cleaned
    if isinstance(obj, list):
        return [recursive_clean(item, removed_keys, f"{path}[]") for item in obj]
    return obj


def clean_note_text(note: str) -> str | None:
    note = normalize_whitespace(note)
    if not note:
        return None
    if note in NOTE_REWRITE_MAP:
        return NOTE_REWRITE_MAP[note]
    lowered = note.lower()
    if any(fragment in lowered for fragment in NOTE_SKIP_SUBSTRINGS):
        return None
    if any(token in lowered for token in NOTE_BANNED_TOKENS):
        return None
    return note


def clean_notes(notes: list[str] | None) -> list[str]:
    if not notes:
        return []
    cleaned_notes: list[str] = []
    for note in notes:
        cleaned = clean_note_text(note)
        if cleaned:
            cleaned_notes.append(cleaned)
    return cleaned_notes


def build_clean_context(sample: dict[str, Any], removed_keys: set[str]) -> dict[str, Any]:
    visible_payload = sample.get("visible_payload", {})
    user_evidence = recursive_clean(visible_payload.get("user_evidence", {}), removed_keys, "user_evidence")
    catalog_evidence = recursive_clean(
        visible_payload.get("catalog_evidence", {}), removed_keys, "catalog_evidence"
    )
    if isinstance(user_evidence, dict):
        user_evidence.pop("profile_summary", None)

    state_evidence: dict[str, Any] | None = None
    raw_state = visible_payload.get("catalog_state_evidence_when_enabled")
    if raw_state:
        cleaned_state = recursive_clean(raw_state, removed_keys, "catalog_state_evidence_when_enabled")
        if isinstance(cleaned_state, dict):
            state_items = cleaned_state.get("state_items") or []
            if state_items:
                state_evidence = {"state_items": state_items}

    context: dict[str, Any] = {
        "note": clean_notes(visible_payload.get("dataset_notes")),
        "user_evidence": user_evidence,
        "catalog_evidence": catalog_evidence,
    }
    if state_evidence:
        context["catalog_state_evidence"] = state_evidence
    return context


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def contains_standalone_asin(text: str) -> bool:
    return bool(re.search(r"(?i)(?<![A-Za-z0-9_])asin(?![A-Za-z0-9_])", text))


def sanitize_free_text(text: str) -> str:
    # 这里去掉控制字符，并把裸露的 ASIN 痕迹改写掉，避免把标识符概念暴露给被测模型。
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    text = normalize_whitespace(text)
    text = re.sub(r"(?i)(?<![A-Za-z0-9_])asin(?![A-Za-z0-9_])", "edition reference", text)
    return text


def humanize_key(key: str) -> str:
    if key in FIELD_LABELS:
        return FIELD_LABELS[key]
    return key.replace("_", " ").strip().title()


def format_scalar(value: Any, key: str | None = None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if key == "is_open" and isinstance(value, int):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text if text else "0"
    if isinstance(value, str):
        text = sanitize_free_text(value)
        if re.fullmatch(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+", text):
            return text.replace("_", " ")
        return text
    return str(value)


def format_hours(hours: dict[str, Any]) -> str:
    parts: list[str] = []
    for day, info in hours.items():
        if not isinstance(info, dict):
            raw = format_scalar(info)
            if raw:
                parts.append(f"{day}: {raw}")
            continue
        open_time = format_scalar(info.get("open"))
        close_time = format_scalar(info.get("close"))
        parseable = info.get("parseable")
        if open_time and close_time:
            suffix = "" if parseable is None else f" (parseable={format_scalar(parseable)})"
            parts.append(f"{day} {open_time}-{close_time}{suffix}")
        else:
            nested = format_inline_dict(info)
            if nested:
                parts.append(f"{day}: {nested}")
    return "; ".join(parts)


def format_series_entries(entries: list[Any]) -> str:
    rendered_entries: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raw = format_scalar(entry)
            if raw:
                rendered_entries.append(raw)
            continue
        parts: list[str] = []
        for key, value in entry.items():
            value_text = format_value(value, key)
            if value_text:
                parts.append(f"{humanize_key(key)}: {value_text}")
        if parts:
            rendered_entries.append("; ".join(parts))
    return " | ".join(rendered_entries)


def format_inline_dict(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in data.items():
        if contains_standalone_asin(key):
            continue
        if isinstance(value, str) and re.fullmatch(r"(?i)\s*asin\s*", sanitize_free_text(value)):
            continue
        value_text = format_value(value, key)
        if value_text:
            parts.append(f"{humanize_key(key)}={value_text}")
    return "; ".join(parts)


def format_value(value: Any, key: str | None = None) -> str:
    if isinstance(value, dict):
        if key == "hours_parsed":
            return format_hours(value)
        return format_inline_dict(value)
    if isinstance(value, list):
        if not value:
            return ""
        if all(not isinstance(item, (dict, list)) for item in value):
            return ", ".join(filter(None, (format_scalar(item, key) for item in value)))
        if key == "series":
            return format_series_entries(value)
        rendered_items = []
        for item in value:
            if isinstance(item, dict):
                rendered = format_inline_dict(item)
            else:
                rendered = format_scalar(item, key)
            if rendered:
                rendered_items.append(rendered)
        return " | ".join(rendered_items)
    return format_scalar(value, key)


def render_item(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in item.items():
        if key in PROMPT_ONLY_OMIT_KEYS:
            continue
        if contains_standalone_asin(key):
            continue
        if isinstance(value, str) and re.fullmatch(r"(?i)\s*asin\s*", sanitize_free_text(value)):
            continue
        value_text = format_value(value, key)
        if value_text:
            parts.append(f"{humanize_key(key)}: {value_text}")
    return "; ".join(parts)


def render_preference_groups(groups: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for group_name, group_items in groups.items():
        if not group_items:
            continue
        rendered_items: list[str] = []
        for group_item in group_items:
            if isinstance(group_item, dict):
                rendered_items.append(format_inline_dict(group_item))
            else:
                scalar = format_scalar(group_item)
                if scalar:
                    rendered_items.append(scalar)
        if rendered_items:
            lines.append(f"  - {humanize_key(group_name)}: {'; '.join(rendered_items)}")
    return lines


def render_context_text(context: dict[str, Any]) -> str:
    sections: list[str] = []

    notes = context.get("note") or []
    if notes:
        note_lines = ["Note:"] + [f"- {note}" for note in notes]
        sections.append("\n".join(note_lines))

    user_evidence = context.get("user_evidence") or {}
    user_lines = ["User evidence:"]
    summary = user_evidence.get("summary")
    if isinstance(summary, dict) and summary:
        user_lines.append(f"- Summary: {format_inline_dict(summary)}")
    history_stats = user_evidence.get("history_stats")
    if isinstance(history_stats, dict) and history_stats:
        user_lines.append(f"- History stats: {format_inline_dict(history_stats)}")

    recent_history = user_evidence.get("recent_history_items") or []
    if recent_history:
        user_lines.append("- Recent history items:")
        for index, item in enumerate(recent_history, start=1):
            user_lines.append(f"  {index}. {render_item(item)}")

    liked_examples = user_evidence.get("liked_anchor_items") or []
    if liked_examples:
        user_lines.append("- Liked examples:")
        for index, item in enumerate(liked_examples, start=1):
            user_lines.append(f"  {index}. {render_item(item)}")

    disliked_examples = user_evidence.get("disliked_anchor_items") or []
    if disliked_examples:
        user_lines.append("- Disliked examples:")
        for index, item in enumerate(disliked_examples, start=1):
            user_lines.append(f"  {index}. {render_item(item)}")

    preference_groups = user_evidence.get("preference_groups")
    if isinstance(preference_groups, dict) and preference_groups:
        user_lines.append("- Preference groups:")
        user_lines.extend(render_preference_groups(preference_groups))

    if len(user_lines) > 1:
        sections.append("\n".join(user_lines))

    catalog_evidence = context.get("catalog_evidence") or {}
    item_lines = ["Candidate or reference items:"]
    reference_items = catalog_evidence.get("reference_items") or []
    candidate_items = (
        catalog_evidence.get("candidate_set", {}).get("candidate_items_detailed", [])
        if isinstance(catalog_evidence.get("candidate_set"), dict)
        else []
    )
    items = reference_items or candidate_items
    for index, item in enumerate(items, start=1):
        item_lines.append(f"{index}. {render_item(item)}")
    if len(item_lines) > 1:
        sections.append("\n".join(item_lines))

    state_items = context.get("catalog_state_evidence", {}).get("state_items", [])
    if state_items:
        state_lines = ["Current state evidence:"]
        for index, item in enumerate(state_items, start=1):
            state_lines.append(f"{index}. {render_item(item)}")
        sections.append("\n".join(state_lines))

    return "\n\n".join(sections)


def build_prompt_record(input_index: int, user_request: str, rendered_context: str) -> dict[str, Any]:
    return {
        "input_index": input_index,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    user_request=user_request.strip(),
                    rendered_context=rendered_context.strip(),
                ),
            },
        ],
    }


def build_audit_record(input_index: int, sample: dict[str, Any]) -> dict[str, Any]:
    target_error_profile = sample.get("target_error_profile", {})
    generated_queries = sample.get("generated_queries", {})
    reviewer_result = sample.get("reviewer_result", {})
    return {
        "input_index": input_index,
        "sample_index": sample.get("sample_index"),
        "unit_id": sample.get("unit_id"),
        "dataset": sample.get("dataset"),
        "target_error_type": target_error_profile.get("error_type"),
        "target_error_full_name_en": target_error_profile.get("full_name_en"),
        "target_error_formal_definition_en": target_error_profile.get("formal_definition_en"),
        "target_error_core_failure_mode_en": target_error_profile.get("core_failure_mode_en"),
        "correct_query": generated_queries.get("correct_query"),
        "corrupted_query": generated_queries.get("corrupted_query"),
        "brief_rationale": generated_queries.get("brief_rationale"),
        "reviewer_judge": reviewer_result.get("judge"),
        "reviewer_judge_reason": reviewer_result.get("judge_reason"),
        "generator_model": sample.get("generator_model"),
        "reviewer_model": sample.get("reviewer_model"),
    }


def get_message_text(prompt_record: dict[str, Any]) -> str:
    messages = prompt_record.get("messages", [])
    return "\n".join(str(message.get("content", "")) for message in messages)


def count_by_key(rows: Iterable[dict[str, Any]], key: str) -> Counter:
    counter: Counter = Counter()
    for row in rows:
        value = row.get(key)
        if value is not None:
            counter[str(value)] += 1
    return counter
