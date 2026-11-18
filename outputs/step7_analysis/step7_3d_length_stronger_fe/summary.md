# Step7_3d stronger fixed-effect length model

## 模型
本步在基础固定效应上加入输入长度控制：
$$Outcome_i=f(\log(1+reasoningTokens_i))+ModelFE+ErrorTypeFE+DatasetFE+\log(1+queryTokens_i)+\log(1+payloadTokens_i)+\epsilon_i$$
query/payload token 口径：`tiktoken_cl100k_base`。
预测曲线仍使用 average marginal prediction（平均边际预测）。

## Joint test for reasoning length spline
| scope | outcome | model | joint_p | fit | converged |
| --- | --- | --- | --- | --- | --- |
| content | CPCC | ols | 0.0000000000 | 0.5246143612 | true |
| content | DetectSuccess | logit | 0.0000000010 | 0.4192570885 | true |
| content | CritiqueSuccess | logit | 0.0000000000 | 0.3795410101 | true |
| reasoning | CPCC | ols | 0.0000000094 | 0.5195328155 | true |
| reasoning | DetectSuccess | logit | 0.0000000000 | 0.3964848531 | true |
| reasoning | CritiqueSuccess | logit | 0.0000000000 | 0.3741661297 | true |

## Adjusted curve effects
| scope | outcome | q20 | q60 | q95 | peak_tokens | mid_peak_minus_long | shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| content | CPCC | 0.5176620220 | 0.5092827683 | 0.4463906532 | 416.1242007802 | 0.0771070810 | mid_range_peak |
| content | DetectSuccess | 0.5464213404 | 0.5878610983 | 0.6046885416 | 4416.8797040362 | -0.0162285306 | longer_best_or_plateau |
| content | CritiqueSuccess | 0.4993133804 | 0.4259067088 | 0.2344582752 | 183.5832420973 | 0.2648551052 | mid_range_peak |
| reasoning | CPCC | 0.4963354339 | 0.5339732263 | 0.5250210794 | 4053.5534656680 | 0.0089619598 | mid_range_peak |
| reasoning | DetectSuccess | 0.5825581489 | 0.8108222632 | 0.8964700551 | 5023.8160533084 | -0.0388857626 | longer_best_or_plateau |
| reasoning | CritiqueSuccess | 0.4807388000 | 0.4212401605 | 0.2392955429 | 259.1810654614 | 0.2425868423 | mid_range_peak |

## Stronger vs basic FE comparison
| outcome_scope | outcome | basic_mid_peak_minus_long | strong_mid_peak_minus_long | delta_strong_minus_basic | basic_curve_shape | strong_curve_shape |
| --- | --- | --- | --- | --- | --- | --- |
| content | CPCC | 0.0786261490 | 0.0771070810 | -0.0015190680 | mid_range_peak | mid_range_peak |
| content | DetectSuccess | -0.0147257036 | -0.0162285306 | -0.0015028270 | longer_best_or_plateau | longer_best_or_plateau |
| content | CritiqueSuccess | 0.2579466671 | 0.2648551052 | 0.0069084381 | mid_range_peak | mid_range_peak |
| reasoning | CPCC | 0.0117309677 | 0.0089619598 | -0.0027690079 | mid_range_peak | mid_range_peak |
| reasoning | DetectSuccess | -0.0361912616 | -0.0388857626 | -0.0026945010 | longer_best_or_plateau | longer_best_or_plateau |
| reasoning | CritiqueSuccess | 0.2376817326 | 0.2425868423 | 0.0049051097 | mid_range_peak | mid_range_peak |

## Figures
- `outputs/step7_analysis/step7_3d_length_stronger_fe/figures/strong_adjusted_cpcc_curve.png`
- `outputs/step7_analysis/step7_3d_length_stronger_fe/figures/strong_adjusted_detectsuccess_curve.png`
- `outputs/step7_analysis/step7_3d_length_stronger_fe/figures/strong_adjusted_critiquesuccess_curve.png`
