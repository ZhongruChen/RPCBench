# Paper-to-Artifact Mapping

This table maps the released benchmark pipeline and analyses to their code, outputs, and primary inputs.

| Paper component | Canonical code | Canonical output | Primary input |
|---|---|---|---|
| Full benchmark statistics | `tools/validate_release.py` | `benchmark_data/full/` | ten benchmark JSONL files |
| Tested-model prompt construction | `src/step1/step1_build_recllm_prompts.py` | `outputs/step1_recllm_inputs/recllm_prompts.jsonl` | complete benchmark |
| Tested-model inference | `src/step2_runner/` | `outputs/step3_judge/judge_inputs/full/by_error_type/` | rendered prompts |
| Three-judge evaluation | `src/step3/`, `prompts/judge_prompt.txt` | numeric votes retained in Step 4/5 aggregate | judge-input shards |
| Main aggregation-stage audit | `src/step4/step4_aggregate_3judge_scores.py` | `outputs/step4_aggregate/sample_level_3judge_aggregate.jsonl` | fresh parsed judge rows |
| Canonical metric input | Step 5 validation stage | `outputs/step5_judge_validation/aggregate_3judge.jsonl` | Step 4/5 validation chain |
| Overall model results | `src/step6/step6_dual_axis_metrics.py` | `outputs/step6_metrics/overall/model_dual_axis_metrics.csv` | canonical metric input |
| CPCC–EFI figure | `src/step6/step6_plot_dual_axis.py` | `outputs/step6_metrics/overall/dual_axis_scatter.pdf` | overall model metrics |
| Error-group results | `src/step6/step6_dual_axis_metrics.py` | `outputs/step6_metrics/by_error_type/coarse/model_dual_axis_by_error_group.csv` | canonical metric input |
| Dataset appendix results | `src/step6/step6_dual_axis_metrics.py` | `outputs/step6_metrics/by_dataset/model_dual_axis_by_dataset.csv` | canonical metric input |
| Critique suppression / CSR | `src/step7/step7_1_reason_content_consistency.py` | `outputs/step7_analysis/step7_1_reason_content_consistency/` | canonical metric input |
| Reasoning-length item foundation | `src/step7/step7_3_reasoning_length_quality.py` | `outputs/step7_analysis/step7_3_reasoning_length_quality/item_level.csv` | aggregate, audit map, model reasoning text |
| Bootstrap overthinking penalty | `src/step7/step7_3c_bootstrap_overthinking_ci.py` | `outputs/step7_analysis/step7_3c_bootstrap_overthinking_ci/bootstrap_overthinking_ci.csv` | Step 7.3 item-level data |
| Stronger fixed-effect curves | `src/step7/step7_3d_length_stronger_fe.py`, `step7_3d_plot_combined_curves.py` | `outputs/step7_analysis/step7_3d_length_stronger_fe/figures/strong_adjusted_outcomes_panel.pdf` | Step 7.3 plus input lengths |
| Within-model decile figure | `src/step7/step7_7_within_model_decile_trends.py` | `outputs/step7_analysis/step7_7_within_model_decile_trends/figures/within_model_decile_trends_panel.pdf` | Step 7.3 item-level data |
| Evidence-richness regression | `src/step7/step7_10_evidence_richness.py` | `outputs/step7_analysis/step7_10_evidence_richness/regression_results.csv` | aggregate, audit map, visible payload |
