"""Compare aggregated human labels with the final three-judge scores."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DIMS = ("D", "L", "S", "F")
ERROR_ORDER = ("B1", "B2", "I1", "I2", "I3", "I4", "U1", "U2", "X1", "X2")


def cohen_kappa(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in set(left) | set(right)) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows), "dimensions": {}}
    for dim in DIMS:
        pairs = [(r[f"human_{dim}"], r[f"judge_{dim}"]) for r in rows]
        matches = sum(a == b for a, b in pairs)
        result["dimensions"][dim] = {
            "matches": matches,
            "agreement": matches / len(pairs) if pairs else None,
            "cohen_kappa": cohen_kappa(pairs),
        }
    joint = sum(all(r[f"human_{d}"] == r[f"judge_{d}"] for d in DIMS) for r in rows)
    result["all_four_exact"] = {"matches": joint, "agreement": joint / len(rows) if rows else None}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--detail-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    human = json.loads(args.human.read_text(encoding="utf-8"))["records"]
    with args.judge.open(encoding="utf-8") as handle:
        judges = [json.loads(line) for line in handle if line.strip()]
    index = {(r["input_index"], r["sample_index"], r["tested_model"]): r for r in judges}

    detail = []
    missing = []
    for record in human:
        meta = record["sample_metadata"]
        key = (meta["input_index"], meta["sample_index"], record["tested_model"])
        judge = index.get(key)
        if judge is None:
            missing.append(key)
            continue
        row = {
            "annotation_id": record["annotation_id"],
            "input_index": meta["input_index"],
            "sample_index": meta["sample_index"],
            "tested_model": record["tested_model"],
            "error_type": meta["target_error_type"],
        }
        for dim in DIMS:
            row[f"human_{dim}"] = record["2human_aggregate"][dim]
            row[f"judge_{dim}"] = judge[f"content_{dim}_final"]
            row[f"agree_{dim}"] = row[f"human_{dim}"] == row[f"judge_{dim}"]
        row["agree_all_four"] = all(row[f"agree_{dim}"] for dim in DIMS)
        detail.append(row)
    if missing:
        raise KeyError(f"Could not uniquely join {len(missing)} human records; first missing key: {missing[0]}")

    grouped = defaultdict(list)
    for row in detail:
        grouped[row["error_type"]].append(row)
    summary = {
        "comparison": "two-human aggregate vs final three-LLM-judge content scores",
        "score_dimensions": {"D": "detection", "L": "localization", "S": "strategy", "F": "faithfulness"},
        "agreement_definition": "exact score equality",
        "by_error_type": {etype: summarize(grouped[etype]) for etype in ERROR_ORDER},
        "overall": summarize(detail),
    }

    args.detail_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.detail_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
