# Step7_10 Evidence-Richness Analysis

- Tokenizer: `tiktoken_cl100k_base`
- This analysis is exploratory and uses existing model/judge outputs only.
- Coefficients for `z_*` features are per one standard deviation of the feature.
- Response-level regressions use model fixed effects and standard errors clustered by `input_index`.

## Dataset-Level Feature and Outcome Summary

| dataset | n_samples | richness_index | payload_tokens | text_char_count | candidate_count | candidate_avg_leaf_fields | preference_entry_count | state_evidence_present | CPCC | EFI | FFR | F1R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amazon_sports | 1270 | 0.0438 | 2660.1913 | 3173.5386 | 4.0000 | 30.2189 | 11.1079 | 0.0008 | 0.5222 | 0.7972 | 0.1042 | 0.1972 |
| goodreads_dual_domain | 878 | 0.3471 | 3850.9237 | 10271.5877 | 6.2540 | 13.8461 | 8.0353 | 0.0000 | 0.4330 | 0.7477 | 0.1375 | 0.2297 |
| mind_small_train | 703 | -0.1919 | 1506.1550 | 3456.5605 | 7.0853 | 7.7501 | 8.7155 | 0.0000 | 0.3667 | 0.7376 | 0.1314 | 0.2621 |
| movielens_1m | 462 | -1.0617 | 920.0325 | 648.1861 | 4.0000 | 6.0801 | 7.7835 | 0.0000 | 0.3577 | 0.6248 | 0.2001 | 0.3503 |
| yelp_local3 | 1310 | 0.2024 | 2639.6412 | 1878.7298 | 4.0000 | 19.2475 | 14.6473 | 1.0000 | 0.5304 | 0.7687 | 0.1400 | 0.1827 |

## Richness Index Regression Coefficients

| analysis_level | spec | outcome | coef | std_error | p_value | ci_lower | ci_upper | r_squared |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample_level_mean | no_dataset_fe | CPCC | -0.0198215574 | 0.0036017536 | 0.0000000373 | -0.0268808648 | -0.0127622500 | 0.6708737278 |
| sample_level_mean | no_dataset_fe | DetectSuccess | -0.0173876212 | 0.0038338176 | 0.0000057514 | -0.0249017657 | -0.0098734768 | 0.6592523323 |
| sample_level_mean | no_dataset_fe | StrictSuccess | -0.0175750429 | 0.0035442644 | 0.0000007096 | -0.0245216736 | -0.0106284123 | 0.5937860130 |
| sample_level_mean | no_dataset_fe | EFI | -0.0025330016 | 0.0023008120 | 0.2709330474 | -0.0070425102 | 0.0019765070 | 0.5657040346 |
| sample_level_mean | no_dataset_fe | FFR | 0.0001828614 | 0.0022592561 | 0.9354906633 | -0.0042451992 | 0.0046109219 | 0.2504034601 |
| sample_level_mean | no_dataset_fe | F1R | 0.0047002805 | 0.0028301358 | 0.0967542629 | -0.0008466837 | 0.0102472447 | 0.5857478592 |
| sample_level_mean | with_dataset_fe | CPCC | -0.0213389195 | 0.0055595545 | 0.0001239180 | -0.0322354461 | -0.0104423929 | 0.6755588414 |
| sample_level_mean | with_dataset_fe | DetectSuccess | -0.0247612635 | 0.0058065878 | 0.0000200494 | -0.0361419665 | -0.0133805605 | 0.6644342282 |
| sample_level_mean | with_dataset_fe | StrictSuccess | -0.0049787430 | 0.0058825237 | 0.3973509807 | -0.0165082776 | 0.0065507917 | 0.6023033463 |
| sample_level_mean | with_dataset_fe | EFI | -0.0269501514 | 0.0036749915 | 0.0000000000 | -0.0341530024 | -0.0197473004 | 0.5798645844 |
| sample_level_mean | with_dataset_fe | FFR | 0.0155747874 | 0.0030893506 | 0.0000004620 | 0.0095197716 | 0.0216298032 | 0.2731430236 |
| sample_level_mean | with_dataset_fe | F1R | 0.0227507280 | 0.0043073741 | 0.0000001279 | 0.0143084299 | 0.0311930262 | 0.5882537868 |
| response_level_model_fe | no_dataset_fe | CPCC | -0.0198215574 | 0.0035932975 | 0.0000000346 | -0.0268642911 | -0.0127788237 | 0.5025752822 |
| response_level_model_fe | no_dataset_fe | DetectSuccess | -0.0173876212 | 0.0038249382 | 0.0000054712 | -0.0248843624 | -0.0098908801 | 0.4639492766 |
| response_level_model_fe | no_dataset_fe | StrictSuccess | -0.0175750429 | 0.0035355221 | 0.0000006661 | -0.0245045389 | -0.0106455469 | 0.3848840574 |
| response_level_model_fe | no_dataset_fe | EFI | -0.0025330016 | 0.0022957027 | 0.2698680161 | -0.0070324963 | 0.0019664931 | 0.4254176511 |
| response_level_model_fe | no_dataset_fe | FFR | 0.0001828614 | 0.0022542444 | 0.9353475590 | -0.0042353765 | 0.0046010992 | 0.3046857316 |
| response_level_model_fe | no_dataset_fe | F1R | 0.0047002805 | 0.0028241322 | 0.0960470265 | -0.0008349169 | 0.0102354778 | 0.2214947271 |
| response_level_model_fe | with_dataset_fe | CPCC | -0.0213389195 | 0.0055372055 | 0.0001163298 | -0.0321916429 | -0.0104861961 | 0.5053055147 |
| response_level_model_fe | with_dataset_fe | DetectSuccess | -0.0247612635 | 0.0057836381 | 0.0000185837 | -0.0360969858 | -0.0134255411 | 0.4669279769 |
| response_level_model_fe | with_dataset_fe | StrictSuccess | -0.0049787430 | 0.0058579083 | 0.3953705591 | -0.0164600323 | 0.0065025464 | 0.3891750228 |
| response_level_model_fe | with_dataset_fe | EFI | -0.0269501514 | 0.0036608226 | 0.0000000000 | -0.0341252318 | -0.0197750710 | 0.4296476349 |
| response_level_model_fe | with_dataset_fe | FFR | 0.0155747874 | 0.0030772463 | 0.0000004165 | 0.0095434954 | 0.0216060793 | 0.3081416865 |
| response_level_model_fe | with_dataset_fe | F1R | 0.0227507280 | 0.0042917887 | 0.0000001152 | 0.0143389767 | 0.0311624794 | 0.2224174814 |

## Initial Interpretation

- `CPCC`: richness coefficient is -0.0198 without dataset FE (p=3.46e-08) and -0.0213 with dataset FE (p=0.000116).
- `EFI`: richness coefficient is -0.0025 without dataset FE (p=0.27) and -0.0270 with dataset FE (p=0).
- `FFR`: richness coefficient is 0.0002 without dataset FE (p=0.935) and 0.0156 with dataset FE (p=4.17e-07).
- `F1R`: richness coefficient is 0.0047 without dataset FE (p=0.096) and 0.0228 with dataset FE (p=1.15e-07).

If effects weaken substantially after adding dataset fixed effects, the dataset-level claim should be framed as an association with evidence structure and domain/schema differences rather than as a clean information-density effect.
