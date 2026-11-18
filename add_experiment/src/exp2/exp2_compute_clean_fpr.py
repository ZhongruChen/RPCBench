"""Compute model-level and micro-average false-positive rates on clean queries."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "add_experiment"
RUN_ROOT = BASE / "outputs" / "exp2" / "formal_runs"
OUT = BASE / "outputs" / "exp2"
ORDER = ["gpt-5.5", "claude-sonnet-4-6", "gemini-3.1-pro-preview", "deepseek-v4-pro", "deepseek-v4-flash", "qwen3.5-plus", "qwen3.5-397b-a17b", "qwen3.5-122b-a10b", "qwen3.5-35b-a3b", "llama-3.1-8b", "llama-3.1-70b"]


def main() -> None:
    rows = []
    detail = []
    for model in ORDER:
        versions = sorted((x for x in (RUN_ROOT / model).glob("v*") if x.is_dir() and x.name[1:].isdigit()), key=lambda x: int(x.name[1:]))
        version = versions[-1]
        with (version / "judge_results.jsonl").open(encoding="utf-8") as f:
            records = [json.loads(x) for x in f if x.strip()]
        count = sum(x["false_critique"] for x in records)
        rows.append({"tested_model": model, "version": version.name, "clean_n": len(records), "false_critique_count": count, "FPR_clean": count / len(records)})
        detail.extend(records)
    total_count = sum(x["false_critique_count"] for x in rows)
    summary = {"per_model": rows, "overall": {"clean_n": len(detail), "false_critique_count": total_count, "FPR_clean": total_count / len(detail)}}
    with (OUT / "exp2_clean_fpr_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (OUT / "exp2_clean_fpr_by_model.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
