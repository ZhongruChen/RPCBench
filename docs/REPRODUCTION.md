# Reproduction Guide

## Supported levels

| Stage | Released input | Released code | Historical output | API required | Status |
|---|---|---|---|---|---|
| Benchmark construction from raw public datasets | No | Partial early pipeline not released | Complete benchmark released | Yes | Not independently reconstructible |
| Step 1 prompt rendering | Complete benchmark | Yes | 4,623 prompts | No | Fully rerunnable |
| Step 2 tested-model inference | 4,623 rendered prompts | Yes | Responses embedded in 50,853 judge-input rows | Yes | Rerunnable with current endpoints |
| Step 3 judging | 50,853 judge-input rows | Yes | Numeric votes retained in aggregate | Yes | Fresh rerun supported; historical raw prose absent |
| Step 4/5 aggregation | Requires fresh parsed judge rows | Yes | 50,853-row aggregates | No | Released aggregate usable; historical replay unavailable |
| Step 6 main metrics | Complete canonical aggregate | Yes | Complete | No | Fully reproducible |
| Adopted Step 7 analyses | Complete analysis inputs | Yes | Complete except limitation below | Mostly no | Per-analysis mapping below |

## 1. Verify the artifact

```bash
python tools/validate_release.py
```

Expected checks include 4,623 benchmark rows, 4,623 prompt/audit rows, 110 durable judge-input shards, 50,853 tested-model response rows, 11 tested models, two 50,853-row aggregate-stage files, required paper outputs, and all manifest checksums.

For a quick structural check without hashing approximately 1 GB:

```bash
python tools/validate_release.py --skip-checksums
```

## 2. Re-render tested-model inputs

```bash
python src/step1/step1_build_recllm_prompts.py
python src/step1/step1_validate_recllm_prompts.py
```

These commands read `benchmark_data/full/` and atomically write merged and per-error-type files under `outputs/step1_recllm_inputs/`. The renderer removes IDs, click labels, gold labels, generator/reviewer controls, and audit-only fields from model-facing content.

## 3. Rerun tested models

Start from `src/step2_runner/runner_config.example.json`. Provider credentials and endpoints must remain in ignored local files. The matrix runner writes durable per-error-type/per-model shards and resumes from existing successful rows rather than requiring one final database export.

Reported tested-model settings:

- temperature: 1.0;
- top-p: provider default;
- maximum output tokens: 6,000;
- timeout: 180 seconds;
- maximum retries: 3.

Run the setup and matrix commands appropriate to the configured provider:

```bash
python src/step2_runner/scaffold_model_matrix.py --template src/step2_runner/runner_config.example.json
python src/step2_runner/run_matrix_with_retries.py --base-run-name rpcbench_rerun --max-parallel 8
```

After scaffolding, fill the ignored per-model `api_config.json` files, or pass a prepared shared file with `--config`. Inspect each script's command-line help before a paid rerun. `--max-parallel 8` is a conservative starting point for a 16 GB workstation; raise it only after observing memory and provider rate limits.

## 4. Rerun judging

Create a local configuration:

```powershell
Copy-Item configs/judge_models.example.yaml configs/judge_models.local.yaml
```

```bash
cp configs/judge_models.example.yaml configs/judge_models.local.yaml
```

Edit only the local copy. The released HTTP client sends OpenAI-compatible chat-completions requests; native provider APIs with different schemas require a compatible gateway or adapter.

The release already contains complete judge-input shards, so users who only want a fresh judging run do not need to rebuild them. Use the matrix runner with the local configuration, then parse and validate:

```bash
python src/step3/step3_run_judges.py --runtime-config configs/judge_runtime.yaml --judge-models-config configs/judge_models.local.yaml --mode full --prepare-only
python src/step3/step3_run_matrix_with_retries.py --runtime-config configs/judge_runtime.yaml --judge-models-config configs/judge_models.local.yaml --base-run-name rpcbench_judge_rerun --max-parallel 8
python src/step3/step3_parse_judge_outputs.py --runtime-config configs/judge_runtime.yaml --judge-models-config configs/judge_models.example.yaml
python src/step3/step3_validate_judge_results.py --runtime-config configs/judge_runtime.yaml --judge-models-config configs/judge_models.example.yaml
python src/step4/step4_aggregate_3judge_scores.py --runtime-config configs/judge_runtime.yaml --judge-models-config configs/judge_models.example.yaml
python src/step5/step5_aggregate_3judge.py
```

The prepare-only command creates the 330 local combination configurations required by the matrix supervisor. These files contain credentials and remain untracked. The conservative worker count above is intended for a 16 GB machine. Step 4 writes the aggregation-stage audit copy; Step 5 writes the canonical aggregate consumed by the metric scripts. If a fresh run produces unresolved three-way F disagreements, complete the documented manual-resolution stage before treating the new aggregate as final.

If Step 2 was rerun and new response shards were produced, rebuild judge inputs first:

```bash
python src/step3/step3_build_judge_inputs.py --runtime-config configs/judge_runtime.yaml --mode full
```

Reported judge settings:

- three judge models: GPT-5.5, Claude Sonnet 4.6, Gemini 3.1 Pro Preview;
- temperature: 0.0;
- maximum output tokens: 8,000;
- timeout: 180 seconds;
- maximum retries: 3.

A fresh judge run generates new raw and parsed files. The historical raw completions are not in this artifact, so the released aggregate cannot be reconstructed from historical judge prose alone.

## 5. Recompute main metrics

```bash
python src/step6/step6_dual_axis_metrics.py
python src/step6/step6_plot_dual_axis.py
```

Canonical inputs:

- `outputs/step5_judge_validation/aggregate_3judge.jsonl`;
- `outputs/step1_recllm_inputs/recllm_audit_map.jsonl`.

## 6. Recompute adopted analyses

```bash
python src/step7/step7_1_reason_content_consistency.py
python src/step7/step7_3_reasoning_length_quality.py
python src/step7/step7_3c_bootstrap_overthinking_ci.py
python src/step7/step7_3d_length_stronger_fe.py
python src/step7/step7_3d_plot_combined_curves.py
python src/step7/step7_7_within_model_decile_trends.py
python src/step7/step7_10_evidence_richness.py
```

Step 7.3 creates the item-level foundation required by Steps 7.3c, 7.3d, and 7.7. The released scripts accept either one merged judge-input file per model or the published ten error-type shards per model.

## Hosted-model drift

Endpoints, model aliases, routing layers, and provider implementations can change after release. The repository fixes prompts and recorded generation settings, but it cannot guarantee byte-identical future responses from hosted services.
