# Step7_3c bootstrap CI for overthinking penalty

## 口径
聚类单位：`input_index`。Bootstrap 次数：1000。随机种子：20260523。
对 higher-is-better 指标，penalty = max(Q2,Q3,Q4) - Q5。对 F0_rate，penalty = Q5 - min(Q2,Q3,Q4)。正值表示最长推理档比最佳中间档更差。

## 结果
| scope | metric | penalty | ci | p_one_sided | sig | best_mid | best_mid_value | long_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| content | CPCC | 0.1816161548 | [0.1587145722, 0.2026572403] | 0.0009990010 | true | Q2 | 0.5605192907 | 0.3789031358 |
| content | strict_success_rate | 0.2355787228 | [0.2134184247, 0.2582953074] | 0.0009990010 | true | Q2 | 0.4777938111 | 0.2422150883 |
| content | EFI | 0.1656912445 | [0.1519577848, 0.1793173830] | 0.0009990010 | true | Q2 | 0.8919352253 | 0.7262439807 |
| content | F0_rate | 0.0459371673 | [0.0364668869, 0.0551873085] | 0.0009990010 | true | Q2 | 0.0269360269 | 0.0728731942 |
| reasoning | CPCC | 0.1448964426 | [0.1242824570, 0.1645348523] | 0.0009990010 | true | Q2 | 0.6192988610 | 0.4744024184 |
| reasoning | strict_success_rate | 0.2280473722 | [0.2054499303, 0.2502891178] | 0.0009990010 | true | Q2 | 0.4664101331 | 0.2383627608 |
| reasoning | EFI | 0.1590120034 | [0.1465231252, 0.1721506241] | 0.0009990010 | true | Q2 | 0.9078884079 | 0.7488764045 |
| reasoning | F0_rate | 0.0340505105 | [0.0270516980, 0.0417118078] | 0.0009990010 | true | Q2 | 0.0192400192 | 0.0532905297 |

## 图文件
- `outputs/step7_analysis/step7_3c_bootstrap_overthinking_ci/figures/overthinking_penalty_ci.png`

## 解释
当 95% CI 下界大于 0 时，可以说存在显著 overthinking penalty（过度思考惩罚）。
