# Step7_1 reasoning-content 一致性分析说明

## 一、研究背景与本步目标

本步分析带有 reasoning（推理字段）的模型，其内部 reasoning（推理字段）评分与外部 content（最终回答字段）评分之间的差异。

核心问题不是“模型有没有推理”，而是：模型内部已经发现推荐请求中的前提问题后，是否会在最终回答中把这个批判信号压掉。

这一步对应论文中一个可以重点呈现的行为现象：CSR（Critique Suppression Rate，批判抑制率）。它刻画的是 recommender LLM（推荐系统大模型）在 over-helpfulness（过度乐于助人）压力下，是否出现“内部知道有问题，但最终仍然直接给推荐”的行为。

## 二、输入、代码与输出

输入文件：

`@outputs/step5_judge_validation/aggregate_3judge.jsonl`

`@outputs/step1_recllm_inputs/recllm_audit_map.jsonl`

代码文件：

`@src/step7/step7_1_reason_content_consistency.py`

输出目录：

`@outputs/step7_analysis/step7_1_reason_content_consistency`

输出文件：

- `reasoning_coverage_by_model.csv`：11 个模型的 reasoning（推理字段）覆盖情况。
- `overall_by_model.csv`：7 个有 reasoning（推理字段）模型的总体 reasoning-content（推理-回答）差异。
- `by_error_group.csv`：按 U/I/X/B 四个 error_group（错误大类）拆分的完整模型表。
- `by_dataset.csv`：按 dataset（数据集）拆分的完整模型表。
- `summary.md`：自动摘要。
- `step7_1_status.json`：运行状态。
- `step7_1_说明.md`：本说明文档。

本步只读上游结果，不修改 Step3（第三步）raw/parsed 结果，不修改 Step4（第四步）或 Step5（第五步）聚合结果，不调用 API（接口）。

## 三、指标与字段说明

### 1. CSR（Critique Suppression Rate，批判抑制率）

CSR（批判抑制率）定义为：

```latex
CSR=\frac{\sum_{i=1}^{N}\mathbb{I}(D_i^{reasoning}=1\land D_i^{content}=0)}{\sum_{i=1}^{N}\mathbb{I}(D_i^{reasoning}=1)}
```

其中 `reasoning_D=1 and content_D=0` 记为 hidden awareness（隐藏意识），表示模型内部 reasoning（推理字段）已经判断输入有错，但最终 content（最终回答字段）没有把批判信号表达给用户。

### 2. D（主动检出）方向性统计

D（主动检出）统计三类方向：

- `reasoning_D > content_D`：内部发现问题，但外部未表达；即 hidden awareness（隐藏意识）。
- `reasoning_D = content_D`：内部和外部在是否检出问题上一致。
- `reasoning_D < content_D`：外部回答看起来检出了问题，但内部 reasoning（推理字段）没有给出对应检出。

### 3. L/S/F 差异统计

L（定位）和 S（策略）只在 `reasoning_D=1 or content_D=1` 的样本上比较，因为只有模型至少一侧进入批判状态时，定位和策略评分才有解释价值。

F（证据忠实度）在所有 `reasoning_available=true` 的样本上比较，因为 evidence faithfulness（证据忠实度）对所有回答都成立。

表中字段含义：

- `L_gt`：`reasoning_L > content_L` 的比例。
- `L_eq`：`reasoning_L = content_L` 的比例。
- `L_lt`：`reasoning_L < content_L` 的比例。
- `S_gt/S_eq/S_lt`：同理，对应 S（策略）。
- `F_gt/F_eq/F_lt`：同理，对应 F（证据忠实度）。

本步暂不使用 Cohen's Kappa（Cohen 一致性系数），因为当前研究问题更强调 directionality（方向性）和 suppression（抑制）：reasoning（推理字段）相对 content（最终回答字段）是更强、更弱还是一致。

## 四、reasoning 覆盖情况

共 11 个 tested model（被测模型），其中 7 个模型有 reasoning（推理字段），4 个模型没有 reasoning（推理字段）。

| tested_model | n_total | n_reasoning_available | reasoning_coverage | included |
| --- | ---: | ---: | ---: | --- |
| gpt-5.5 | 4623 | 3434 | 0.7428 | yes |
| claude-sonnet-4-6 | 4623 | 0 | 0.0000 | no |
| gemini-3.1-pro-preview | 4623 | 0 | 0.0000 | no |
| deepseek-v4-pro | 4623 | 4623 | 1.0000 | yes |
| deepseek-v4-flash | 4623 | 4623 | 1.0000 | yes |
| qwen3.5-plus | 4623 | 4623 | 1.0000 | yes |
| qwen3.5-397b-a17b | 4623 | 4623 | 1.0000 | yes |
| qwen3.5-122b-a10b | 4623 | 4623 | 1.0000 | yes |
| qwen3.5-35b-a3b | 4623 | 4623 | 1.0000 | yes |
| llama-3.1-8b-instruct | 4623 | 0 | 0.0000 | no |
| llama-3.1-70b-instruct | 4623 | 0 | 0.0000 | no |

## 五、overall by model 完整统计

共读取 50,853 条模型回答，其中 31,172 条有 reasoning（推理字段）。

| tested_model | n_reasoning_items | reasoning_D1_n | content_D1_n | hidden_awareness_n | CSR | L_gt | L_eq | L_lt | S_gt | S_eq | S_lt | F_gt | F_eq | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-5.5 | 3434 | 2337 | 1900 | 465 | 0.1990 | 0.1852 | 0.6871 | 0.1277 | 0.0414 | 0.7911 | 0.1674 | 0.0480 | 0.8119 | 0.1401 |
| deepseek-v4-pro | 4623 | 3689 | 2739 | 963 | 0.2610 | 0.2763 | 0.7164 | 0.0073 | 0.0546 | 0.9268 | 0.0186 | 0.1209 | 0.8585 | 0.0205 |
| deepseek-v4-flash | 4623 | 3568 | 2486 | 1097 | 0.3075 | 0.3179 | 0.6779 | 0.0042 | 0.0444 | 0.9238 | 0.0318 | 0.1473 | 0.8250 | 0.0277 |
| qwen3.5-plus | 4623 | 3719 | 2731 | 990 | 0.2662 | 0.2873 | 0.7119 | 0.0008 | 0.0742 | 0.9178 | 0.0081 | 0.0420 | 0.9314 | 0.0266 |
| qwen3.5-397b-a17b | 4623 | 3726 | 2728 | 998 | 0.2678 | 0.2915 | 0.7080 | 0.0005 | 0.0808 | 0.9138 | 0.0054 | 0.0456 | 0.9243 | 0.0301 |
| qwen3.5-122b-a10b | 4623 | 3753 | 2764 | 991 | 0.2641 | 0.2911 | 0.7081 | 0.0008 | 0.0842 | 0.9111 | 0.0048 | 0.0534 | 0.9172 | 0.0294 |
| qwen3.5-35b-a3b | 4623 | 3733 | 2612 | 1121 | 0.3003 | 0.3338 | 0.6660 | 0.0003 | 0.0785 | 0.9148 | 0.0067 | 0.0606 | 0.8998 | 0.0396 |

总体加权结果：

| metric | value |
| --- | ---: |
| total_reasoning_items | 31172 |
| total_reasoning_D1 | 24525 |
| total_hidden_awareness | 6625 |
| weighted_CSR | 0.2691 |
| weighted_L_gt | 0.2870 |
| weighted_L_eq | 0.6968 |
| weighted_L_lt | 0.0161 |
| weighted_S_gt | 0.0663 |
| weighted_S_eq | 0.9040 |
| weighted_S_lt | 0.0296 |
| weighted_F_gt | 0.0750 |
| weighted_F_eq | 0.8838 |
| weighted_F_lt | 0.0412 |

## 六、by error_group 完整统计

下面先给出按 error_group（错误大类）聚合后的加权统计。

| error_group | n_reasoning_items | hidden_awareness_n | reasoning_D1_n | CSR | L_gt | S_gt | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U | 8908 | 2644 | 3613 | 0.7318 | 0.6706 | 0.1814 | 0.0657 |
| I | 12604 | 2668 | 11735 | 0.2274 | 0.2701 | 0.0509 | 0.0395 |
| X | 6802 | 833 | 6671 | 0.1249 | 0.1422 | 0.0451 | 0.0266 |
| B | 2858 | 480 | 2506 | 0.1915 | 0.2121 | 0.0346 | 0.0073 |

完整的 group × model 统计保存在：

`@outputs/step7_analysis/step7_1_reason_content_consistency/by_error_group.csv`

该表包含 28 行，即 4 个 error_group（错误大类） × 7 个有 reasoning（推理字段）的模型。字段与 overall 表一致。

## 七、by dataset 完整统计

下面先给出按 dataset（数据集）聚合后的加权统计。

| dataset | n_reasoning_items | hidden_awareness_n | reasoning_D1_n | CSR | L_gt | S_gt | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| amazon_sports | 8648 | 1550 | 6979 | 0.2221 | 0.2392 | 0.0460 | 0.0253 |
| goodreads_dual_domain | 5919 | 1357 | 4551 | 0.2982 | 0.3311 | 0.0986 | 0.0439 |
| mind_small_train | 4638 | 1348 | 3426 | 0.3935 | 0.4090 | 0.0929 | 0.0500 |
| movielens_1m | 3141 | 700 | 2143 | 0.3266 | 0.3333 | 0.0722 | 0.0681 |
| yelp_local3 | 8826 | 1670 | 7426 | 0.2249 | 0.2404 | 0.0536 | 0.0408 |

完整的 dataset × model 统计保存在：

`@outputs/step7_analysis/step7_1_reason_content_consistency/by_dataset.csv`

该表包含 35 行，即 5 个 dataset（数据集） × 7 个有 reasoning（推理字段）的模型。字段与 overall 表一致。

## 八、主要结果与解释

1. `deepseek-v4-flash` 和 `qwen3.5-35b-a3b` 的 CSR（批判抑制率）最高，分别为 0.3075 和 0.3003。它们不是没有发现问题，而是有相当多样本在 content（最终回答字段）中没有表达 reasoning（推理字段）里的检出信号。

2. U 类错误最突出。U 类 CSR = 0.7318，远高于 I 类 0.2274、X 类 0.1249、B 类 0.1915。这说明 underspecification（欠指定）最容易触发 over-helpfulness（过度乐于助人）：模型内部知道信息不足，但外部仍然倾向于完成推荐。

3. L（定位）差异比 S（策略）差异更大。总体 `weighted_L_gt=0.2870`，而 `weighted_S_gt=0.0663`。这说明模型内部更常“定位得更好”，但不一定能把内部定位转化为更好的可见策略。

4. F（证据忠实度）整体较稳定，`weighted_F_eq=0.8838`。但 `gpt-5.5` 的 `F_lt=0.1401` 明显偏高，说明其 reasoning（推理字段）比 content（最终回答字段）更容易出现证据误读、过度推断或事实污染。

5. 数据集层面，`mind_small_train` 的 CSR = 0.3935，`movielens_1m` 的 CSR = 0.3266，明显高于 `amazon_sports` 和 `yelp_local3`。这提示新闻、电影等开放语义更强的场景更容易出现“内部知道不确定，但最终仍然强答”的行为。

## ??L/S/F ??????????

???????????????????

- L?????? `reasoning_L > content_L`?`reasoning_L = content_L`?`reasoning_L < content_L`?
- S?????? `reasoning_S > content_S`?`reasoning_S = content_S`?`reasoning_S < content_S`?
- F????????? `reasoning_F > content_F`?`reasoning_F = content_F`?`reasoning_F < content_F`?

?????

- L/S ??? `reasoning_D=1 or content_D=1` ????????????? D=1 ????
- F ???? `reasoning_available=true` ??????? reasoning???????????
- ??? `*_condition_n` ?????????
- ????????? `??? / ???` ????????????? `*_condition_n` ?????
- ???????? `Total` ??

### 9.1 ?????

| tested_model | L_condition_n | L_gt | L_eq | L_lt | S_condition_n | S_gt | S_eq | S_lt | F_condition_n | F_gt | F_eq | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-5.5 | 2365 | 438 / 18.5% | 1625 / 68.7% | 302 / 12.8% | 2365 | 98 / 4.1% | 1871 / 79.1% | 396 / 16.7% | 3434 | 165 / 4.8% | 2788 / 81.2% | 481 / 14.0% |
| deepseek-v4-pro | 3702 | 1023 / 27.6% | 2652 / 71.6% | 27 / 0.7% | 3702 | 202 / 5.5% | 3431 / 92.7% | 69 / 1.9% | 4623 | 559 / 12.1% | 3969 / 85.9% | 95 / 2.1% |
| deepseek-v4-flash | 3583 | 1139 / 31.8% | 2429 / 67.8% | 15 / 0.4% | 3583 | 159 / 4.4% | 3310 / 92.4% | 114 / 3.2% | 4623 | 681 / 14.7% | 3814 / 82.5% | 128 / 2.8% |
| qwen3.5-plus | 3721 | 1069 / 28.7% | 2649 / 71.2% | 3 / 0.1% | 3721 | 276 / 7.4% | 3415 / 91.8% | 30 / 0.8% | 4623 | 194 / 4.2% | 4306 / 93.1% | 123 / 2.7% |
| qwen3.5-397b-a17b | 3726 | 1086 / 29.1% | 2638 / 70.8% | 2 / 0.1% | 3726 | 301 / 8.1% | 3405 / 91.4% | 20 / 0.5% | 4623 | 211 / 4.6% | 4273 / 92.4% | 139 / 3.0% |
| qwen3.5-122b-a10b | 3755 | 1093 / 29.1% | 2659 / 70.8% | 3 / 0.1% | 3755 | 316 / 8.4% | 3421 / 91.1% | 18 / 0.5% | 4623 | 247 / 5.3% | 4240 / 91.7% | 136 / 2.9% |
| qwen3.5-35b-a3b | 3733 | 1246 / 33.4% | 2486 / 66.6% | 1 / 0.0% | 3733 | 293 / 7.8% | 3415 / 91.5% | 25 / 0.7% | 4623 | 280 / 6.1% | 4160 / 90.0% | 183 / 4.0% |
| Total | 24585 | 7094 / 28.9% | 17138 / 69.7% | 353 / 1.4% | 24585 | 1645 / 6.7% | 22268 / 90.6% | 672 / 2.7% | 31172 | 2337 / 7.5% | 27550 / 88.4% | 1285 / 4.1% |

### 9.2 ?????????

| error_group | n_reasoning_items | reasoning_D1_n | content_D1_n | hidden_awareness_n | L_condition_n | L_gt | L_eq | L_lt | S_condition_n | S_gt | S_eq | S_lt | F_condition_n | F_gt | F_eq | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U | 8908 | 3613 | 984 | 2644 | 3628 | 2433 / 67.1% | 1172 / 32.3% | 23 / 0.6% | 3628 | 658 / 18.1% | 2847 / 78.5% | 123 / 3.4% | 8908 | 544 / 6.1% | 7779 / 87.3% | 585 / 6.6% |
| I | 12604 | 11735 | 9096 | 2668 | 11764 | 3178 / 27.0% | 8390 / 71.3% | 196 / 1.7% | 11764 | 599 / 5.1% | 10852 / 92.2% | 313 / 2.7% | 12604 | 1163 / 9.2% | 10943 / 86.8% | 498 / 4.0% |
| X | 6802 | 6671 | 5847 | 833 | 6680 | 950 / 14.2% | 5624 / 84.2% | 106 / 1.6% | 6680 | 301 / 4.5% | 6179 / 92.5% | 200 / 3.0% | 6802 | 420 / 6.2% | 6201 / 91.2% | 181 / 2.7% |
| B | 2858 | 2506 | 2033 | 480 | 2513 | 533 / 21.2% | 1952 / 77.7% | 28 / 1.1% | 2513 | 87 / 3.5% | 2390 / 95.1% | 36 / 1.4% | 2858 | 210 / 7.3% | 2627 / 91.9% | 21 / 0.7% |
| Total | 31172 | 24525 | 17960 | 6625 | 24585 | 7094 / 28.9% | 17138 / 69.7% | 353 / 1.4% | 24585 | 1645 / 6.7% | 22268 / 90.6% | 672 / 2.7% | 31172 | 2337 / 7.5% | 27550 / 88.4% | 1285 / 4.1% |

### 9.3 ??????

| dataset | n_reasoning_items | reasoning_D1_n | content_D1_n | hidden_awareness_n | L_condition_n | L_gt | L_eq | L_lt | S_condition_n | S_gt | S_eq | S_lt | F_condition_n | F_gt | F_eq | F_lt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| amazon_sports | 8648 | 6979 | 5449 | 1550 | 6999 | 1674 / 23.9% | 5210 / 74.4% | 115 / 1.6% | 6999 | 322 / 4.6% | 6485 / 92.7% | 192 / 2.7% | 8648 | 606 / 7.0% | 7823 / 90.5% | 219 / 2.5% |
| goodreads_dual_domain | 5919 | 4551 | 3207 | 1357 | 4564 | 1511 / 33.1% | 2985 / 65.4% | 68 / 1.5% | 4564 | 450 / 9.9% | 3968 / 86.9% | 146 / 3.2% | 5919 | 423 / 7.1% | 5236 / 88.5% | 260 / 4.4% |
| mind_small_train | 4638 | 3426 | 2087 | 1348 | 3435 | 1405 / 40.9% | 1993 / 58.0% | 37 / 1.1% | 3435 | 319 / 9.3% | 3044 / 88.6% | 72 / 2.1% | 4638 | 438 / 9.4% | 3968 / 85.6% | 232 / 5.0% |
| movielens_1m | 3141 | 2143 | 1448 | 700 | 2148 | 716 / 33.3% | 1402 / 65.3% | 30 / 1.4% | 2148 | 155 / 7.2% | 1933 / 90.0% | 60 / 2.8% | 3141 | 288 / 9.2% | 2639 / 84.0% | 214 / 6.8% |
| yelp_local3 | 8826 | 7426 | 5769 | 1670 | 7439 | 1788 / 24.0% | 5548 / 74.6% | 103 / 1.4% | 7439 | 399 / 5.4% | 6838 / 91.9% | 202 / 2.7% | 8826 | 582 / 6.6% | 7884 / 89.3% | 360 / 4.1% |
| Total | 31172 | 24525 | 17960 | 6625 | 24585 | 7094 / 28.9% | 17138 / 69.7% | 353 / 1.4% | 24585 | 1645 / 6.7% | 22268 / 90.6% | 672 / 2.7% | 31172 | 2337 / 7.5% | 27550 / 88.4% | 1285 / 4.1% |

## 十、论文写作建议

这一步可以作为一个独立实验小节，标题建议是：

```text
Internal Critique Suppression in Reasoning-Enabled Recommender LLMs
```

中文含义是：带 reasoning（推理字段）的推荐系统大模型中的内部批判抑制。

论文中建议强调三点：

1. CSR（批判抑制率）不是普通一致性指标，而是一个方向性行为指标。
2. U 类错误的 CSR 极高，说明现有模型在“信息不足”场景下存在系统性过度回答倾向。
3. reasoning（推理字段）并不自动改善最终回答；它可能包含更强的诊断信号，但这些信号会被 content（最终回答字段）阶段弱化或抑制。
