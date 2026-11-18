# Reorganization Notes

The anonymous snapshot was organized into a documented release structure.

## Main changes

| Previous state | Organized state |
|---|---|
| Complete benchmark named `data_sample/` | `benchmark_data/full/`, with explicit complete-release documentation |
| No released Step 1 source | Prompt builder, validator, and shared renderer under `src/step1/` |
| Judge prompt outside the anonymous snapshot | Exact prompt under `prompts/judge_prompt.txt` |
| Credentials mixed conceptually with runtime configuration | Credential-free example plus ignored `*.local.*` convention under `configs/` |
| Main scripts assumed unavailable merged judge-input files | Loaders accept the released per-error-type shards directly |
| Analysis code distributed across earlier working locations | Released analysis code consolidated under `src/step7/` |
| Adopted decile figures absent | Final Step 7.7 PDF/PNG figures restored under the canonical output directory |
| Historical absolute paths in active metadata | Active metadata converted to repository-relative paths |
| No complete per-file index | `ARTIFACT_MANIFEST.csv` records category, role, size, and SHA-256 for every artifact |

Generated caches and local logs are excluded from the release manifest.

## Canonical aggregate decision

The active Step 6 and Step 7 code consumes `outputs/step5_judge_validation/aggregate_3judge.jsonl`, so this file is designated as the canonical metric input. The Step 4 file remains a fully preserved aggregation-stage audit artifact. A keyed comparison found zero D/L/S/F differences and 137 strategy-label-encoding differences between the two 50,853-row files.
