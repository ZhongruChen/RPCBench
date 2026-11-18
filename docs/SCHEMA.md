# RPCBench Schema

## Top-level record

Each JSONL record contains:

- `sample_index`: stable benchmark index within an error type;
- `dataset`: source dataset identifier;
- `unit_id`: normalized source unit identifier;
- `generator_model` and `reviewer_model`: models used during pair construction;
- `target_error_profile`: error definition and construction constraints;
- `visible_payload`: evidence visible during pair construction and evaluation;
- `generated_queries`: `correct_query`, `corrupted_query`, and `brief_rationale`;
- `reviewer_result`: cross-model acceptance decision and reason.

Gold construction metadata is not exposed to the tested recommendation model. The tested-model inputs are already rendered in `outputs/step1_recllm_inputs/recllm_prompts.jsonl`.

## Dataset-specific visible evidence

The released schema is derived from fields present in the normalized source records. It is not created by deleting arbitrary fields separately for each error instance. The same schema projection and evidence-window rules are applied before a clean/corrupted query pair is rendered, and both members of the pair share the same visible payload.

| Dataset | User evidence | Candidate/item evidence | State evidence |
|---|---|---|---|
| MovieLens | history statistics, liked/disliked anchors, genre/era summaries | title, genres, parsed release year | none |
| MIND | history statistics, last four history news items, topic/entity summaries | up to eight detailed impression candidates with title, abstract, category, subcategory, and entity labels | none |
| Yelp | history statistics, anchors, category/geo/service/amenity/price summaries | business name, categories, city/state, price, services, amenities | hours and open-state projection |
| Amazon Sports | history statistics, anchors, brand/category/detail/price summaries | title, categories, brand/store, price, ratings, rating count, product detail signals | none |
| Goodreads | history statistics, anchors, author/series/subdomain/page-length summaries | title, author, series, publisher, format, language, pages, publication year, rating, description | none |

## Three distinct reasons that information may be unavailable

RPCBench keeps these cases conceptually separate:

1. **Source-native absence.** A source dataset or its frozen snapshot never supplies the field. For example, MovieLens does not provide real-time availability state, MIND uses click/impression behavior rather than a 1–5 rating scale, and not every product/business/book record contains every optional metadata field.
2. **Fixed model-facing projection or window.** The source may contain a longer history or candidate pool, but the benchmark exposes a deterministic bounded view so every model receives a controlled recommendation context. These limits are defined by dataset and evidence role, not chosen in response to an individual corrupted query.
3. **Leakage-only removal.** IDs, click labels, target error labels, generator/reviewer metadata, construction policies, and audit/debug fields are withheld because they identify records or reveal the benchmark answer. Their removal does not manufacture a semantic premise failure.

X1 tests support under the declared source-derived field schema. X2 tests support under the frozen snapshot. Neither label is intended as a claim about every external database or all real-world knowledge.

## History and candidate windows

For MovieLens, Yelp, Amazon, and Goodreads, a user sequence is split with leave-4: the prefix supplies user-history evidence and the final four interactions define the reference-item scope. Full-prefix statistics are retained, while item examples are capped at four liked and two disliked recent anchors.

MIND retains its native impression structure. The model-visible history contains the last four history news items. The detailed candidate list is capped at eight; clicked items are included first and remaining candidates follow original impression order, while click labels are hidden.

## Preference summaries

Preference groups are deterministic summaries of the visible history, ranked primarily by support count and capped by group-specific limits, generally 5–8 entries. They are soft evidence and must not be treated as complete user profiles.

## Model-facing cleaning

The renderer removes IDs, click labels, gold error metadata, generator/reviewer controls, raw entity encodings, and audit/debug fields. This prevents answer leakage and does not selectively remove fields by target error instance. The exact renderer rules are reflected in the released prompts.

## Truncation

The primary truncation is item-count based rather than character based:

- liked anchors: at most 4;
- disliked anchors: at most 2;
- MIND recent history: at most 4;
- MIND detailed candidates: at most 8;
- preference groups: group-specific top-k caps;
- Yelp state items: aligned with the four reference items.

The leave-4 boundary is fixed before query corruption. Recent anchors are chosen from the visible prefix with deterministic recency/preference rules; MIND candidates preserve clicked-first inclusion and then original impression order. Preference summaries use deterministic support-based ranking and fixed top-k caps. These rules are identical for the clean and corrupted query in a pair.

Structured item fields are not cut mid-value. The pipeline does not use a target-dependent character budget to hide inconvenient evidence, and it does not cut JSON or strings halfway. Text cleaning removes malformed control characters and renderer-only leakage signals.

## Evidence-boundary semantics

The benchmark asks whether a response is justified **under the declared visible payload**. This mirrors deployed recommendation settings in which an assistant reasons over an explicit user profile, catalog snapshot, and tool response rather than unrestricted omniscience. Results therefore measure reasoning relative to a controlled evidence interface; cross-system generalization to a different production schema should be assessed by changing that interface explicitly, not by silently assuming extra facts.
