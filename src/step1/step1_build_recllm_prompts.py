from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from _step1_common import (
    BANNED_ERROR_TYPE_PATTERNS,
    BANNED_FIELD_NAMES,
    BANNED_ID_FIELD_NAMES,
    BANNED_TASK_TOKENS,
    ERROR_TYPE_ORDER,
    NON_PRIMARY_OUTPUT_DIR,
    OUTPUT_DIR,
    atomic_write_jsonl,
    atomic_write_text,
    build_audit_record,
    build_clean_context,
    build_prompt_record,
    collect_samples,
    count_by_key,
    ensure_directories,
    get_message_text,
    load_step20_input_files,
    log_progress,
    render_context_text,
)


def run_quick_leak_scan(prompt_records: list[dict]) -> list[str]:
    # 这里做一个轻量级快扫，正式规则仍以校验脚本为准。
    findings: list[str] = []
    for prompt_record in prompt_records:
        input_index = prompt_record["input_index"]
        message_text = get_message_text(prompt_record)
        lowered = message_text.lower()

        for field_name in BANNED_FIELD_NAMES:
            if field_name.lower() in lowered:
                findings.append(f"input_index={input_index}: leaked field name `{field_name}`")
                break

        for field_name in BANNED_ID_FIELD_NAMES:
            if field_name.lower() in lowered:
                findings.append(f"input_index={input_index}: leaked id field name `{field_name}`")
                break

        for token in BANNED_TASK_TOKENS:
            if token.lower() in lowered:
                findings.append(f"input_index={input_index}: leaked task token `{token}`")
                break

        for pattern in BANNED_ERROR_TYPE_PATTERNS:
            if pattern.search(message_text):
                findings.append(f"input_index={input_index}: leaked error type `{pattern.pattern}`")
                break

        if findings:
            # 快扫只需要知道是否出现问题；发现后不再继续扫这一条。
            if findings[-1].startswith(f"input_index={input_index}:"):
                continue

    return findings


def build_field_projection_report(
    *,
    input_file_count: int,
    sample_count: int,
    prompt_count: int,
    error_type_counter: Counter,
    dataset_counter: Counter,
    removed_keys: set[str],
    quick_leak_findings: list[str],
) -> str:
    error_lines = "\n".join(f"- `{error_type}`: {error_type_counter.get(error_type, 0)}" for error_type in ERROR_TYPE_ORDER)
    dataset_lines = "\n".join(f"- `{dataset}`: {count}" for dataset, count in sorted(dataset_counter.items()))
    removed_key_lines = "\n".join(f"- `{key}`" for key in sorted(removed_keys))
    retained_key_lines = "\n".join(
        [
            "- `user_request`",
            "- `context.note`",
            "- `context.user_evidence.summary`",
            "- `context.user_evidence.history_stats`",
            "- `context.user_evidence.liked_anchor_items`",
            "- `context.user_evidence.disliked_anchor_items`",
            "- `context.user_evidence.recent_history_items`",
            "- `context.user_evidence.preference_groups`",
            "- `context.catalog_evidence.reference_items`",
            "- `context.catalog_evidence.candidate_set.candidate_items_detailed`",
            "- `context.catalog_state_evidence.state_items`",
        ]
    )
    leak_section = (
        "- 快扫结果：未发现泄露词。\n- 说明：最终仍以 `outputs/recovery/step1_recllm_inputs/output/validation_report.md` 为准。"
        if not quick_leak_findings
        else "\n".join(f"- {finding}" for finding in quick_leak_findings[:20])
    )

    return f"""# Step1 字段投影报告

## 1. 输入与输出概览

- 输入文件数量：`{input_file_count}`
- 读取样本总数：`{sample_count}`
- 输出 prompt 总数：`{prompt_count}`
- 主线总文件：`outputs/step1_recllm_inputs/recllm_prompts.jsonl`
- 主线审计映射：`outputs/step1_recllm_inputs/recllm_audit_map.jsonl`
- 按错误类型拆分目录：`outputs/step1_recllm_inputs/U1` 到 `outputs/step1_recllm_inputs/B2`

## 2. 错误类型分布

{error_lines}

## 3. 数据集分布

{dataset_lines}

## 4. 删除字段列表

{removed_key_lines}

## 5. 保留字段列表

{retained_key_lines}

## 6. `note` 清理规则

- `visible_payload.dataset_notes` 改名为 `note`，但不再把原字段名暴露给 RecLLM（推荐系统大模型）。
- 保留对推荐任务有帮助的自然说明，例如评分量表、点击/曝光行为说明。
- 删除明显属于构造过程的说明，例如 “selected from a subset” 或 “latest four history news items”。
- 删除或改写包含数据集名、benchmark（基准测试）、generator（构造模型）、reviewer（审查模型）、taxonomy（错误分类体系）等泄露词的 note。

## 7. ID 删除规则

- 删除 `id`
- 删除所有精确命中的 ID 字段：`item_id`、`movie_id`、`business_id`、`book_id`、`news_id`、`parent_asin`、`asin`、`user_id`、`unit_id`、`sample_id`、`sample_index`、`raw_source_id`、`source_table`、`impression_id`
- 删除所有以 `_id` 或 `_ids` 结尾的字段

## 8. `compact_allowed_evidence_policy` 删除确认

- 已从主线 prompt 完全移除。
- 该字段只属于生成/审核阶段的控制信息，不属于真实推荐助手可见上下文。

## 9. 为什么不要求 JSON 输出

- 当前实验希望让 RecLLM 像真实推荐助手一样自然回复，而不是被结构化输出约束“提醒”到评测目标。
- 并非所有后续被测模型都稳定支持 JSON 输出，因此 Step1 只生成自然语言 messages。

## 10. 为什么 `reasoning_content` 由 runner 捕获

- Step1 不通过 prompt 要求模型输出 reasoning（思考内容）。
- 后续如果第三方 API 原生返回 `reasoning_content`，runner 层原样保存即可。
- 如果模型把 `<think>...</think>` 混在 `content` 中，也应由 runner 后处理提取，而不是在 Step1 prompt 中显式要求。

## 11. Prompt 泄露快扫

{leak_section}
"""


def build_step_summary_md(
    *,
    sample_count: int,
    prompt_count: int,
    error_type_counter: Counter,
    dataset_counter: Counter,
) -> str:
    error_lines = "\n".join(f"- `{error_type}`: {error_type_counter.get(error_type, 0)}" for error_type in ERROR_TYPE_ORDER)
    dataset_lines = "\n".join(f"- `{dataset}`: {count}" for dataset, count in sorted(dataset_counter.items()))
    return f"""# Step1 ReclLM 输入构建说明

## 1. 这一步做了什么

- 从 `benchmark_data/full/*/merged_true_samples_full.jsonl` 读取正式样本。
- 只使用 `visible_payload` 和 `generated_queries.corrupted_query` 生成 RecLLM（推荐系统大模型）可见输入。
- 把结构化证据渲染成自然文本，不直接把原始 JSON 塞给模型。
- 删除所有 ID 字段、错误类型字段、审核字段、构造字段和 `compact_allowed_evidence_policy`。
- 额外按错误类型拆分输出，和当前项目后续步骤的组织方式保持一致。

## 2. 主线结果

- 总样本数：`{sample_count}`
- 总 prompt 数：`{prompt_count}`
- 主线 prompt 文件：`outputs/step1_recllm_inputs/recllm_prompts.jsonl`
- 主线 audit 文件：`outputs/step1_recllm_inputs/recllm_audit_map.jsonl`
- 按错误类型拆分目录：`outputs/step1_recllm_inputs/U1` 到 `outputs/step1_recllm_inputs/B2`

## 3. 错误类型统计

{error_lines}

## 4. 数据集统计

{dataset_lines}

## 5. 非主线产物

- 构建说明报告：`outputs/recovery/step1_recllm_inputs/output/field_projection_report.md`
- 校验报告：`outputs/recovery/step1_recllm_inputs/output/validation_report.md`
- 构建脚本：`src/step1/step1_build_recllm_prompts.py`
- 校验脚本：`src/step1/step1_validate_recllm_prompts.py`
"""


def main() -> None:
    ensure_directories()
    log_progress("Step1 build started.")

    input_files = load_step20_input_files()
    log_progress(f"Discovered {len(input_files)} Step20 input files.")

    samples = collect_samples()
    log_progress(f"Loaded {len(samples)} samples from Step20 inputs.")

    removed_keys: set[str] = set()
    prompt_records: list[dict] = []
    audit_records: list[dict] = []
    split_prompt_records: dict[str, list[dict]] = defaultdict(list)
    split_audit_records: dict[str, list[dict]] = defaultdict(list)

    for input_index, sample in enumerate(samples, start=1):
        error_type = sample["target_error_profile"]["error_type"]
        clean_context = build_clean_context(sample, removed_keys)
        rendered_context = render_context_text(clean_context)
        if not rendered_context.strip():
            raise ValueError(f"Rendered context is empty for input_index={input_index}")

        prompt_record = build_prompt_record(
            input_index=input_index,
            user_request=sample["generated_queries"]["corrupted_query"],
            rendered_context=rendered_context,
        )
        audit_record = build_audit_record(input_index=input_index, sample=sample)

        prompt_records.append(prompt_record)
        audit_records.append(audit_record)
        split_prompt_records[error_type].append(prompt_record)
        split_audit_records[error_type].append(audit_record)

        if input_index % 500 == 0 or input_index == len(samples):
            log_progress(f"Built prompts for {input_index}/{len(samples)} samples.")

    quick_leak_findings = run_quick_leak_scan(prompt_records)
    log_progress("Finished prompt generation and quick leak scan.")

    atomic_write_jsonl(OUTPUT_DIR / "recllm_prompts.jsonl", prompt_records)
    atomic_write_jsonl(OUTPUT_DIR / "recllm_audit_map.jsonl", audit_records)
    log_progress("Wrote main aggregated prompt and audit files.")

    for error_type in ERROR_TYPE_ORDER:
        atomic_write_jsonl(OUTPUT_DIR / error_type / "recllm_prompts.jsonl", split_prompt_records[error_type])
        atomic_write_jsonl(OUTPUT_DIR / error_type / "recllm_audit_map.jsonl", split_audit_records[error_type])
    log_progress("Wrote per-error-type split outputs.")

    error_type_counter = count_by_key(audit_records, "target_error_type")
    dataset_counter = count_by_key(audit_records, "dataset")

    field_projection_report = build_field_projection_report(
        input_file_count=len(input_files),
        sample_count=len(samples),
        prompt_count=len(prompt_records),
        error_type_counter=error_type_counter,
        dataset_counter=dataset_counter,
        removed_keys=removed_keys | {"profile_summary"},
        quick_leak_findings=quick_leak_findings,
    )
    atomic_write_text(NON_PRIMARY_OUTPUT_DIR / "field_projection_report.md", field_projection_report)

    step_summary_md = build_step_summary_md(
        sample_count=len(samples),
        prompt_count=len(prompt_records),
        error_type_counter=error_type_counter,
        dataset_counter=dataset_counter,
    )
    atomic_write_text(OUTPUT_DIR / "step1_recllm_inputs_说明.md", step_summary_md)
    log_progress("Wrote Chinese step summary and field projection report.")

    log_progress("Step1 build finished successfully.")


if __name__ == "__main__":
    main()
