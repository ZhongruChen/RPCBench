"""Attach three-judge votes and final aggregate scores to the 500 human records."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DIMS = ("D", "L", "S", "F")


def record_key(record: dict) -> tuple[int, str, str]:
    """Return the sample-model key shared by human and judge artifacts."""
    metadata = record["sample_metadata"]
    return int(metadata["input_index"]), metadata["sample_index"], record["tested_model"]


def judge_key(record: dict) -> tuple[int, str, str]:
    """Return the sample-model key from a three-judge aggregate row."""
    return int(record["input_index"]), record["sample_index"], record["tested_model"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.human.read_text(encoding="utf-8"))
    records = payload["records"]
    targets = {record_key(record) for record in records}
    matched: dict[tuple[int, str, str], dict] = {}

    # Stream the larger aggregate file and retain only the 500 requested rows.
    with args.judge.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            judge = json.loads(line)
            key = judge_key(judge)
            if key in targets:
                if key in matched:
                    raise RuntimeError(f"Duplicate judge aggregate for {key}")
                matched[key] = judge

    missing = targets - matched.keys()
    if missing:
        raise RuntimeError(f"Missing {len(missing)} judge aggregates; first missing key: {next(iter(missing))}")

    for record in records:
        judge = matched[record_key(record)]
        votes = judge["judge_votes"]
        record["three_judges"] = {dim: votes[f"content_{dim}"] for dim in DIMS}
        record["aggregated_scores"] = {dim: judge[f"content_{dim}_final"] for dim in DIMS}

    # Write a complete temporary file before atomically publishing the result.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
