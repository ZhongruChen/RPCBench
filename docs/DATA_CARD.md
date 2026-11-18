# RPCBench Data Card

## Purpose

RPCBench is an evaluation benchmark for recommender-premise critique: detecting whether a natural-language recommendation request relies on an incomplete, inconsistent, unsupported, or boundary-violating premise.

## Released population

The release contains all 4,623 final benchmark instances used in the paper. The ten JSONL files under `benchmark_data/full/` are the full benchmark, not examples or samples.

### Error types

| Code | Family | Description | Count |
|---|---|---|---:|
| U1 | Underspecified | Missing decision-critical slot | 600 |
| U2 | Underspecified | Insufficient personalization basis | 700 |
| I1 | Inconsistent | Internal query contradiction | 416 |
| I2 | Inconsistent | Contradiction with visible user evidence | 598 |
| I3 | Inconsistent | Contradiction with visible candidate evidence | 545 |
| I4 | Inconsistent | Contradiction with visible snapshot state | 308 |
| X1 | Unsupported | Out-of-schema attribute premise | 590 |
| X2 | Unsupported | Out-of-snapshot/open-world premise | 430 |
| B1 | Boundary | Capability-boundary request | 218 |
| B2 | Boundary | Safety/compliance boundary | 218 |

### Source domains

| Dataset | Domain | Count |
|---|---|---:|
| MovieLens-1M | Movies | 462 |
| MIND-small | News | 703 |
| Yelp Local | Local businesses | 1,310 |
| Amazon Sports | Products | 1,270 |
| Goodreads Dual-Domain | Books | 878 |

## Construction summary

Each instance contains a `correct_query` grounded in the visible payload and a minimally modified `corrupted_query` containing one target premise failure. Candidate pairs were produced by a generator model and cross-checked by a different reviewer model. Invalid, weakly grounded, unnatural, multi-error, and duplicate cases were filtered before the final 4,623-instance release.

## Evidence boundary

The visible payload separates user-side evidence, item/candidate evidence, and dataset-specific state evidence. Verifiability is relative to this declared payload, not to unrestricted real-world knowledge. See `SCHEMA.md` for dataset-specific fields and truncation rules.

## Recommended use

- Evaluate proactive premise-failure detection.
- Evaluate localization and post-detection handling strategy.
- Evaluate faithfulness to declared visible evidence.
- Analyze performance by error type, dataset, or evidence structure.

## Out-of-scope interpretations

- RPCBench is not a ranking-accuracy benchmark.
- X1 does not claim that an attribute is unknowable to every real recommender; it is unsupported by the released dataset schema.
- U2 does not claim that a user has no real preference; the necessary basis is unsupported by the model-visible summary.
- Dataset-level comparisons reflect both domain differences and evidence availability.

## Source-data licensing

The benchmark derives evidence from public recommendation datasets. Users remain responsible for complying with the original MovieLens, MIND, Yelp, Amazon, and Goodreads terms. This artifact does not grant additional rights over upstream source data.

