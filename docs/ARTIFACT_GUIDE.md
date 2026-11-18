# Artifact Guide

## Canonical

Canonical files are the exact release inputs or outputs used by the main metric and adopted-analysis pipeline:

- complete benchmark under `benchmark_data/full/`;
- tested-model and judge prompts under `prompts/`;
- active pipeline code under `src/`;
- all rendered inputs under `outputs/step1_recllm_inputs/`;
- all 50,853 tested-model response/judge-input records under `outputs/step3_judge/judge_inputs/full/by_error_type/`;
- canonical metric input `outputs/step5_judge_validation/aggregate_3judge.jsonl`;
- main outputs under `outputs/step6_metrics/`;
- adopted analysis code and outputs listed in `PAPER_MAPPING.md`.

## Supporting and audit artifacts

Supporting files document or verify canonical work but are not independent benchmark versions:

- runtime and example configurations;
- Step 2/3 build manifests and validation summaries;
- `outputs/step4_aggregate/`, the adjacent aggregation-stage audit copy; its D/L/S/F final values match Step 5 exactly, while 137 final strategy-label encodings differ after validation;
- fine-grained metric tables not printed directly in the paper;
- `supporting_basic_fe_effects.csv`, retained only so the final stronger fixed-effect script can reproduce its comparison table;
- `ARTIFACT_MANIFEST.csv` and release-validation tools.

## Unavailable historical material

The artifact does not contain:

- redistributable copies of all upstream raw datasets;
- the complete raw normalization and early benchmark-generation workspace;
- historical raw natural-language judge completions;
- full per-judge parsed reason records used to create the historical aggregate;
- the historical completed human-verification annotation sheet and detailed agreement outputs;

The release therefore supports complete benchmark inspection, model-response inspection, metric recomputation from the aggregate, and fresh API reruns, but not a raw historical replay of every upstream stage.

## File-level index

`ARTIFACT_MANIFEST.csv` classifies every released file and records its size and SHA-256 checksum. This is the authoritative per-file index.
