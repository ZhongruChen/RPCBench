# Step7_3 reasoning length vs critique quality

## 目标
本步分析 tested_model 的 reasoning_content 长度与批判质量之间的关系。长度只来自被测模型自己的 model_reasoning_content，不使用 judge 的 reason 字段，也不使用 API usage 中的 reasoning_tokens。

## Tokenizer
主长度口径：`tiktoken_cl100k_base`。

## 样本范围
进入分析的 item-level 样本数：31172。只保留 reasoning_available=true 且 model_reasoning_content 非空的样本。

## 模型 reasoning 覆盖
| tested_model | n_total | n_with_reasoning_text | coverage | coverage_pct |
| --- | --- | --- | --- | --- |
| gpt-5.5 | 4623 | 3434 | 0.7428077006 | 74.28% |
| claude-sonnet-4-6 | 4623 | 0 | 0.0000000000 | 0.00% |
| gemini-3.1-pro-preview | 4623 | 0 | 0.0000000000 | 0.00% |
| deepseek-v4-pro | 4623 | 4623 | 1.0000000000 | 100.00% |
| deepseek-v4-flash | 4623 | 4623 | 1.0000000000 | 100.00% |
| qwen3.5-plus | 4623 | 4623 | 1.0000000000 | 100.00% |
| qwen3.5-397b-a17b | 4623 | 4623 | 1.0000000000 | 100.00% |
| qwen3.5-122b-a10b | 4623 | 4623 | 1.0000000000 | 100.00% |
| qwen3.5-35b-a3b | 4623 | 4623 | 1.0000000000 | 100.00% |
| llama-3.1-8b-instruct | 4623 | 0 | 0.0000000000 | 0.00% |
| llama-3.1-70b-instruct | 4623 | 0 | 0.0000000000 | 0.00% |

## 指标公式
对 outcome scope \(o\in\{content, reasoning\}\)：
$$PDR^o=\frac{1}{N}\sum_i D^o_i$$
$$CLA^o=\frac{\sum_i L^o_iD^o_i}{2\sum_iD^o_i}$$
$$CSQ^o=\frac{\sum_i S^o_iD^o_i}{2\sum_iD^o_i}$$
$$CCP^o=\frac{2CLA^oCSQ^o}{CLA^o+CSQ^o}$$
$$CPCC^o=PDR^o\cdot CCP^o$$
$$EFI^o=\frac{1}{2N}\sum_iF^o_i$$
$$StrictSuccess^o=\mathbb{I}(D^o_i=1\land L^o_i=2\land S^o_i=2)$$

## Overall by within-model length quintile
| scope | Q | n | token_median | PDR | CLA | CSQ | CPCC | EFI | F0_rate | strict_success_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| content | Q1 | 6237 | 1157.0000000000 | 0.5781625782 | 0.9462007765 | 0.9206877427 | 0.5395817477 | 0.9105339105 | 0.0245310245 | 0.4763508097 |
| reasoning | Q1 | 6237 | 1157.0000000000 | 0.7328843996 | 0.8621745789 | 0.7252242398 | 0.5773603362 | 0.9250440917 | 0.0168350168 | 0.4587141254 |
| content | Q2 | 6237 | 1812.0000000000 | 0.6123136123 | 0.9269442262 | 0.9041633936 | 0.5605192907 | 0.8919352253 | 0.0269360269 | 0.4777938111 |
| reasoning | Q2 | 6237 | 1812.0000000000 | 0.8031104698 | 0.8542623278 | 0.7027350769 | 0.6192988610 | 0.9078884079 | 0.0192400192 | 0.4664101331 |
| content | Q3 | 6231 | 2360.0000000000 | 0.6101749318 | 0.8995265650 | 0.8503419253 | 0.5334411712 | 0.8700850586 | 0.0312951372 | 0.4164660568 |
| reasoning | Q3 | 6231 | 2360.0000000000 | 0.8204140587 | 0.8470266041 | 0.6525821596 | 0.6048077782 | 0.8881399454 | 0.0215053763 | 0.4094045900 |
| content | Q4 | 6237 | 3047.0000000000 | 0.6047779381 | 0.8743372216 | 0.8100477200 | 0.5085974246 | 0.8397466731 | 0.0379990380 | 0.3644380311 |
| reasoning | Q4 | 6237 | 3047.0000000000 | 0.8257174924 | 0.8457281553 | 0.6225242718 | 0.5921719491 | 0.8595478595 | 0.0314253648 | 0.3588263588 |
| content | Q5 | 6230 | 4089.5000000000 | 0.4752808989 | 0.8343465046 | 0.7632556569 | 0.3789031358 | 0.7262439807 | 0.0728731942 | 0.2422150883 |
| reasoning | Q5 | 6230 | 4089.5000000000 | 0.7516853933 | 0.7937219731 | 0.5238095238 | 0.4744024184 | 0.7488764045 | 0.0532905297 | 0.2383627608 |

## Overall length effect summary
| scope | metric | Q1 | Q3 | Q5 | q5_minus_q1 | overthinking_penalty | peak_or_trough_quintile | shape_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| content | CPCC | 0.5395817477 | 0.5334411712 | 0.3789031358 | -0.1606786119 | 0.1816161549 | Q2 | mid_bin_better; best=Q2 |
| content | strict_success_rate | 0.4763508097 | 0.4164660568 | 0.2422150883 | -0.2341357214 | 0.2355787228 | Q2 | mid_bin_better; best=Q2 |
| content | EFI | 0.9105339105 | 0.8700850586 | 0.7262439807 | -0.1842899298 | 0.1656912446 | Q1 | mid_bin_better; best=Q1 |
| content | F0_rate | 0.0245310245 | 0.0312951372 | 0.0728731942 | 0.0483421697 | 0.0459371673 | Q1 | mid_bin_better; best=Q1 |
| reasoning | CPCC | 0.5773603362 | 0.6048077782 | 0.4744024184 | -0.1029579178 | 0.1448964426 | Q2 | mid_bin_better; best=Q2 |
| reasoning | strict_success_rate | 0.4587141254 | 0.4094045900 | 0.2383627608 | -0.2203513646 | 0.2280473723 | Q2 | mid_bin_better; best=Q2 |
| reasoning | EFI | 0.9250440917 | 0.8881399454 | 0.7488764045 | -0.1761676872 | 0.1590120034 | Q1 | mid_bin_better; best=Q1 |
| reasoning | F0_rate | 0.0168350168 | 0.0215053763 | 0.0532905297 | 0.0364555129 | 0.0340505105 | Q1 | mid_bin_better; best=Q1 |

## 图文件
- `outputs/step7_analysis/step7_3_reasoning_length_quality/figures/overall_cpcc_by_quintile.png`
- `outputs/step7_analysis/step7_3_reasoning_length_quality/figures/overall_strict_success_by_quintile.png`
- `outputs/step7_analysis/step7_3_reasoning_length_quality/figures/by_model_cpcc_by_quintile.png`

## 初步结论
content CPCC 从 Q1=0.5395817477 到 Q5=0.3789031358，q5_minus_q1=-0.1606786119，形状为 mid_bin_better; best=Q2。
reasoning CPCC 从 Q1=0.5773603362 到 Q5=0.4744024184，q5_minus_q1=-0.1029579178，形状为 mid_bin_better; best=Q2。
content strict_success_rate 从 Q1=0.4763508097 到 Q5=0.2422150883，q5_minus_q1=-0.2341357214。
reasoning strict_success_rate 从 Q1=0.4587141254 到 Q5=0.2383627608，q5_minus_q1=-0.2203513646。
如果 content 与 reasoning 的趋势方向不同，后续应作为 transmission gap（传递损耗）而不是单纯长度效应来解释。
