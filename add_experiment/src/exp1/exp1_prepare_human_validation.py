"""Stratify and sample records for the two-annotator human validation study."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ERROR_ORDER = ("B1", "B2", "I1", "I2", "I3", "I4", "U1", "U2", "X1", "X2")


def error_type(record: dict) -> str:
    return record["sample_index"].split("-", 1)[0]


def proportional_quotas(counts: Counter, total: int) -> dict[str, int]:
    population = sum(counts.values())
    exact = {key: total * counts[key] / population for key in ERROR_ORDER}
    quotas = {key: int(exact[key]) for key in ERROR_ORDER}
    remaining = total - sum(quotas.values())
    priority = sorted(ERROR_ORDER, key=lambda k: (exact[k] - quotas[k], -ERROR_ORDER.index(k)), reverse=True)
    for key in priority[:remaining]:
        quotas[key] += 1
    return quotas


def balanced_model_quotas(models: list[str], total: int, rng: random.Random) -> dict[str, int]:
    base, extra = divmod(total, len(models))
    shuffled = models[:]
    rng.shuffle(shuffled)
    return {model: base + int(model in set(shuffled[:extra])) for model in models}


def select(
    records: list[dict], total: int, seed: int,
    fixed_type_quota: dict[str, int] | None = None,
    fixed_model_quota: dict[str, int] | None = None,
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    type_counts = Counter(error_type(r) for r in records)
    type_quota = fixed_type_quota or proportional_quotas(type_counts, total)
    models = sorted({r["tested_model"] for r in records})
    model_quota = fixed_model_quota or balanced_model_quotas(models, total, rng)
    if set(type_quota) != set(ERROR_ORDER) or sum(type_quota.values()) != total:
        raise ValueError("Error-type quotas must cover all ten types and sum to sample size")
    if set(model_quota) != set(models) or sum(model_quota.values()) != total:
        raise ValueError("Model quotas must cover the population models and sum to sample size")

    pools: dict[tuple[str, str], list[tuple[float, dict]]] = defaultdict(list)
    for record in records:
        pools[(error_type(record), record["tested_model"])].append((rng.random(), record))
    for pool in pools.values():
        pool.sort(key=lambda pair: pair[0], reverse=True)

    selected: list[dict] = []
    used_type = Counter()
    used_model = Counter()
    used_cell = Counter()
    while len(selected) < total:
        eligible = []
        for (etype, model), pool in pools.items():
            if pool and used_type[etype] < type_quota[etype] and used_model[model] < model_quota[model]:
                eligible.append((used_cell[(etype, model)], pool[-1][0], etype, model))
        if not eligible:
            raise RuntimeError("The requested marginal quotas are infeasible for this population")
        _, _, etype, model = min(eligible)
        _, record = pools[(etype, model)].pop()
        selected.append(record)
        used_type[etype] += 1
        used_model[model] += 1
        used_cell[(etype, model)] += 1

    selected.sort(key=lambda r: (ERROR_ORDER.index(error_type(r)), r["input_index"], r["tested_model"]))
    manifest = {
        "seed": seed,
        "population_size": len(records),
        "sample_size": len(selected),
        "error_type_population_counts": dict(sorted(type_counts.items())),
        "error_type_sample_quotas": dict(sorted(type_quota.items())),
        "model_sample_quotas": dict(sorted(model_quota.items())),
        "unique_key": ["input_index", "sample_index", "tested_model"],
    }
    return selected, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="sample_level_3judge_aggregate.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="selection manifest JSON")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--reference-annotation", type=Path,
        help="Optional existing annotation JSON whose exact type/model margins should be reproduced",
    )
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as handle:
        population = [json.loads(line) for line in handle if line.strip()]
    fixed_type_quota = fixed_model_quota = None
    if args.reference_annotation:
        reference = json.loads(args.reference_annotation.read_text(encoding="utf-8"))["records"]
        if len(reference) != args.sample_size:
            raise ValueError("Reference annotation size differs from --sample-size")
        fixed_type_quota = dict(Counter(r["sample_metadata"]["target_error_type"] for r in reference))
        fixed_model_quota = dict(Counter(r["tested_model"] for r in reference))
    selected, metadata = select(
        population, args.sample_size, args.seed, fixed_type_quota, fixed_model_quota
    )
    output = {
        "sampling_metadata": metadata,
        "selected_records": [
            {
                "annotation_id": index,
                "input_index": r["input_index"],
                "sample_index": r["sample_index"],
                "tested_model": r["tested_model"],
                "target_error_type": error_type(r),
            }
            for index, r in enumerate(selected, 1)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
