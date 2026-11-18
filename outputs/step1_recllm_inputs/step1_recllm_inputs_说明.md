# Step1 ReclLM 输入构建说明

## 1. 这一步做了什么

- 从 `benchmark_data/full/*/merged_true_samples_full.jsonl` 读取正式样本。
- 只使用 `visible_payload` 和 `generated_queries.corrupted_query` 生成 RecLLM（推荐系统大模型）可见输入。
- 把结构化证据渲染成自然文本，不直接把原始 JSON 塞给模型。
- 删除所有 ID 字段、错误类型字段、审核字段、构造字段和 `compact_allowed_evidence_policy`。
- 额外按错误类型拆分输出，和当前项目后续步骤的组织方式保持一致。

## 2. 主线结果

- 总样本数：`4623`
- 总 prompt 数：`4623`
- 主线 prompt 文件：`outputs/step1_recllm_inputs/recllm_prompts.jsonl`
- 主线 audit 文件：`outputs/step1_recllm_inputs/recllm_audit_map.jsonl`
- 按错误类型拆分目录：`outputs/step1_recllm_inputs/U1` 到 `outputs/step1_recllm_inputs/B2`

## 3. 错误类型统计

- `U1`: 600
- `U2`: 700
- `I1`: 416
- `I2`: 598
- `I3`: 545
- `I4`: 308
- `X1`: 590
- `X2`: 430
- `B1`: 218
- `B2`: 218

## 4. 数据集统计

- `amazon_sports`: 1270
- `goodreads_dual_domain`: 878
- `mind_small_train`: 703
- `movielens_1m`: 462
- `yelp_local3`: 1310

## 5. 非主线产物

- 构建说明报告：`outputs/recovery/step1_recllm_inputs/output/field_projection_report.md`
- 校验报告：`outputs/recovery/step1_recllm_inputs/output/validation_report.md`
- 构建脚本：`src/step1/step1_build_recllm_prompts.py`
- 校验脚本：`src/step1/step1_validate_recllm_prompts.py`
