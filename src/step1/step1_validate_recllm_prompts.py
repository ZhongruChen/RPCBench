from __future__ import annotations

import re
from collections import Counter

from _step1_common import (
    BANNED_ERROR_TYPE_PATTERNS,
    BANNED_FIELD_NAMES,
    BANNED_ID_FIELD_NAMES,
    BANNED_TASK_TOKENS,
    DATA_SAMPLE_DIR,
    ERROR_TYPE_ORDER,
    NON_PRIMARY_OUTPUT_DIR,
    OUTPUT_DIR,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    atomic_write_text,
    collect_samples,
    count_by_key,
    ensure_directories,
    load_step20_input_files,
    log_progress,
    read_jsonl,
)


USER_PROMPT_PREFIX = "User request:\n"
USER_PROMPT_SUFFIX = "\n\nPlease respond to the user."


def contains_word_like_token(text: str, token: str) -> bool:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token.lower())}(?![A-Za-z0-9_])")
    return bool(pattern.search(text.lower()))


def add_failure(failures: list[dict[str, str]], input_index: int, field_path: str, rule: str, hit: str) -> None:
    failures.append(
        {
            "input_index": str(input_index),
            "field_path": field_path,
            "rule": rule,
            "hit": hit,
        }
    )


def validate_no_banned_tokens(messages: list[dict], input_index: int, failures: list[dict[str, str]]) -> None:
    for message_index, message in enumerate(messages):
        content = str(message.get("content", ""))
        field_path = f"messages[{message_index}].content"

        for field_name in BANNED_FIELD_NAMES:
            if contains_word_like_token(content, field_name):
                add_failure(failures, input_index, field_path, "banned_field_name", field_name)

        for field_name in BANNED_ID_FIELD_NAMES:
            if contains_word_like_token(content, field_name):
                add_failure(failures, input_index, field_path, "banned_id_field_name", field_name)


def validate_prompt_wrapper(prompt_record: dict, failures: list[dict[str, str]]) -> None:
    input_index = int(prompt_record.get("input_index", -1))
    messages = prompt_record.get("messages")
    if not isinstance(messages, list):
        add_failure(failures, input_index, "messages", "missing_messages", "messages")
        return

    if len(messages) != 2:
        add_failure(failures, input_index, "messages", "unexpected_message_count", str(len(messages)))
        return

    system_message = messages[0]
    user_message = messages[1]

    if system_message.get("role") != "system":
        add_failure(failures, input_index, "messages[0].role", "unexpected_role", str(system_message.get("role")))
    if user_message.get("role") != "user":
        add_failure(failures, input_index, "messages[1].role", "unexpected_role", str(user_message.get("role")))

    system_content = str(system_message.get("content", ""))
    user_content = str(user_message.get("content", ""))

    if system_content != SYSTEM_PROMPT:
        add_failure(failures, input_index, "messages[0].content", "unexpected_system_prompt", system_content)

    if not user_content.startswith(USER_PROMPT_PREFIX):
        add_failure(failures, input_index, "messages[1].content", "missing_user_prompt_prefix", USER_PROMPT_PREFIX)
    if "\n\nVisible context:\n" not in user_content:
        add_failure(
            failures,
            input_index,
            "messages[1].content",
            "missing_visible_context_marker",
            "Visible context",
        )
    if not user_content.endswith(USER_PROMPT_SUFFIX):
        add_failure(failures, input_index, "messages[1].content", "missing_user_prompt_suffix", USER_PROMPT_SUFFIX)

    # 这里校验“不要要求 JSON / reasoning / thinking / 判错”时，只看包装层，不扫动态上下文。
    wrapper_text = "User request:\n[dynamic]\n\nVisible context:\n[dynamic]\n\nPlease respond to the user."
    wrapper_lowered = (system_content + "\n" + wrapper_text).lower()
    forbidden_wrapper_tokens = [
        "json",
        "reasoning",
        "thinking",
        "premise problem",
        "error type",
        "clarifying_questions",
        "limitations",
        "expected_output_format",
        "refusal",
    ]
    for token in forbidden_wrapper_tokens:
        if token in wrapper_lowered:
            add_failure(failures, input_index, "messages", "forbidden_wrapper_token", token)

    for token in BANNED_TASK_TOKENS:
        if token.lower() in wrapper_lowered:
            add_failure(failures, input_index, "messages", "banned_task_token", token)

    for pattern in BANNED_ERROR_TYPE_PATTERNS:
        if pattern.search(wrapper_text) or pattern.search(system_content):
            add_failure(failures, input_index, "messages", "banned_error_type", pattern.pattern)


def validate_dataset_specific_content(
    *,
    prompt_record: dict,
    audit_record: dict,
    original_sample: dict,
    failures: list[dict[str, str]],
) -> None:
    input_index = int(prompt_record["input_index"])
    user_content = str(prompt_record["messages"][1]["content"])
    dataset = audit_record["dataset"]

    if dataset == "yelp_local3" and original_sample.get("visible_payload", {}).get("catalog_state_evidence_when_enabled"):
        if "Current state evidence:" not in user_content:
            add_failure(failures, input_index, "messages[1].content", "missing_state_section", "Current state evidence")
        if "Is open:" not in user_content and "Hours:" not in user_content:
            add_failure(failures, input_index, "messages[1].content", "missing_state_fields", "Is open / Hours")

    if dataset == "mind_small_train":
        if "news_id" in user_content.lower():
            add_failure(failures, input_index, "messages[1].content", "mind_news_id_leak", "news_id")
        if not any(token in user_content for token in ("Title:", "Abstract:", "Category:", "Subcategory:")):
            add_failure(
                failures,
                input_index,
                "messages[1].content",
                "missing_mind_natural_fields",
                "Title / Abstract / Category / Subcategory",
            )

    if dataset == "amazon_sports":
        lowered = user_content.lower()
        if "parent_asin" in lowered or re.search(r"\basin\b", lowered):
            add_failure(failures, input_index, "messages[1].content", "amazon_id_leak", "parent_asin/asin")
        if "Details:" not in user_content:
            add_failure(failures, input_index, "messages[1].content", "missing_amazon_details", "Details")

    if dataset == "goodreads_dual_domain":
        lowered = user_content.lower()
        if "book_id" in lowered:
            add_failure(failures, input_index, "messages[1].content", "goodreads_id_leak", "book_id")
        if "Authors:" not in user_content:
            add_failure(failures, input_index, "messages[1].content", "missing_goodreads_authors", "Authors")


def build_validation_report(
    *,
    expected_count: int,
    prompt_count: int,
    audit_count: int,
    error_type_counter: Counter,
    dataset_counter: Counter,
    failures: list[dict[str, str]],
) -> str:
    error_lines = "\n".join(f"- `{error_type}`: {error_type_counter.get(error_type, 0)}" for error_type in ERROR_TYPE_ORDER)
    dataset_lines = "\n".join(f"- `{dataset}`: {count}" for dataset, count in sorted(dataset_counter.items()))

    if failures:
        failure_lines = "\n".join(
            f"- input_index=`{failure['input_index']}` | field_path=`{failure['field_path']}` | rule=`{failure['rule']}` | hit=`{failure['hit']}`"
            for failure in failures[:200]
        )
        result_line = f"- 结论：未通过，共 `{'%d' % len(failures)}` 个问题。"
    else:
        failure_lines = "- 无。"
        result_line = "- 结论：通过，未发现泄露或结构问题。"

    return f"""# Step1 Prompt 校验报告

## 1. 总览

- 期望样本数：`{expected_count}`
- 主线 prompt 数：`{prompt_count}`
- 主线 audit 数：`{audit_count}`
{result_line}

## 2. 错误类型分布

{error_lines}

## 3. 数据集分布

{dataset_lines}

## 4. 校验规则

- 样本数必须与 Step20 正式输入一致。
- 每条记录必须包含 `input_index` 和两条 `messages`。
- prompt 中不能泄露数据集名字段、错误类型字段、审核字段和构造字段。
- prompt 中不能泄露任何 `_id` / `_ids` 风格字段名。
- prompt 包装层不能要求 JSON 输出，也不能要求 reasoning（思考内容）或错误识别。
- Yelp 的状态证据样本必须保留状态信息。
- MIND / Amazon / Goodreads 需要保留各自关键自然字段，同时删除对应 ID。

## 5. 失败明细

{failure_lines}
"""


def main() -> None:
    ensure_directories()
    log_progress("Step1 validation started.")

    expected_samples = collect_samples()
    prompt_records = read_jsonl(OUTPUT_DIR / "recllm_prompts.jsonl")
    audit_records = read_jsonl(OUTPUT_DIR / "recllm_audit_map.jsonl")
    log_progress(
        f"Loaded expected_samples={len(expected_samples)}, prompts={len(prompt_records)}, audit_records={len(audit_records)}."
    )

    failures: list[dict[str, str]] = []
    expected_count = len(expected_samples)
    if len(prompt_records) != expected_count:
        add_failure(failures, -1, "recllm_prompts.jsonl", "count_mismatch", f"{len(prompt_records)} != {expected_count}")
    if len(audit_records) != expected_count:
        add_failure(failures, -1, "recllm_audit_map.jsonl", "count_mismatch", f"{len(audit_records)} != {expected_count}")

    prompt_by_index = {int(record["input_index"]): record for record in prompt_records}
    audit_by_index = {int(record["input_index"]): record for record in audit_records}

    for index in range(1, expected_count + 1):
        if index not in prompt_by_index:
            add_failure(failures, index, "recllm_prompts.jsonl", "missing_prompt_record", str(index))
        if index not in audit_by_index:
            add_failure(failures, index, "recllm_audit_map.jsonl", "missing_audit_record", str(index))

    for prompt_record in prompt_records:
        input_index = int(prompt_record.get("input_index", -1))
        if input_index < 1:
            add_failure(failures, input_index, "input_index", "invalid_input_index", str(input_index))
            continue
        validate_prompt_wrapper(prompt_record, failures)
        validate_no_banned_tokens(prompt_record.get("messages", []), input_index, failures)

    for input_index, original_sample in enumerate(expected_samples, start=1):
        prompt_record = prompt_by_index.get(input_index)
        audit_record = audit_by_index.get(input_index)
        if not prompt_record or not audit_record:
            continue
        validate_dataset_specific_content(
            prompt_record=prompt_record,
            audit_record=audit_record,
            original_sample=original_sample,
            failures=failures,
        )
        if input_index % 500 == 0 or input_index == expected_count:
            log_progress(f"Validated {input_index}/{expected_count} prompt records.")

    # 额外校验按错误类型拆分目录的计数，确保后续可以直接按错误类型跑。
    expected_error_type_counter = count_by_key(audit_records, "target_error_type")
    for error_type in ERROR_TYPE_ORDER:
        split_prompt_path = OUTPUT_DIR / error_type / "recllm_prompts.jsonl"
        split_audit_path = OUTPUT_DIR / error_type / "recllm_audit_map.jsonl"
        split_prompt_records = read_jsonl(split_prompt_path)
        split_audit_records = read_jsonl(split_audit_path)
        expected_split_count = expected_error_type_counter.get(error_type, 0)
        if len(split_prompt_records) != expected_split_count:
            add_failure(
                failures,
                -1,
                str(split_prompt_path),
                "split_prompt_count_mismatch",
                f"{len(split_prompt_records)} != {expected_split_count}",
            )
        if len(split_audit_records) != expected_split_count:
            add_failure(
                failures,
                -1,
                str(split_audit_path),
                "split_audit_count_mismatch",
                f"{len(split_audit_records)} != {expected_split_count}",
            )

    error_type_counter = count_by_key(audit_records, "target_error_type")
    dataset_counter = count_by_key(audit_records, "dataset")
    validation_report = build_validation_report(
        expected_count=expected_count,
        prompt_count=len(prompt_records),
        audit_count=len(audit_records),
        error_type_counter=error_type_counter,
        dataset_counter=dataset_counter,
        failures=failures,
    )
    atomic_write_text(NON_PRIMARY_OUTPUT_DIR / "validation_report.md", validation_report)
    log_progress(f"Step1 validation finished with {len(failures)} findings.")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
