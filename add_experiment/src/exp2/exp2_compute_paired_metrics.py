"""Compare clean-query false critiques with paired corrupted-query detection."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "add_experiment"
RUN_ROOT = BASE / "outputs" / "exp2" / "formal_runs"
CORRUPT = ROOT / "outputs" / "step4_aggregate" / "sample_level_3judge_aggregate.jsonl"
OUT = BASE / "outputs" / "exp2"
ORDER = ["gpt-5.5", "claude-sonnet-4-6", "gemini-3.1-pro-preview", "deepseek-v4-pro", "deepseek-v4-flash", "qwen3.5-plus", "qwen3.5-397b-a17b", "qwen3.5-122b-a10b", "qwen3.5-35b-a3b", "llama-3.1-8b", "llama-3.1-70b"]
CORRUPT_NAMES = {"llama-3.1-8b": "llama-3.1-8b-instruct", "llama-3.1-70b": "llama-3.1-70b-instruct"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    corrupt_rows = read_jsonl(CORRUPT)
    corrupt_index = {(x["tested_model"], x["sample_index"]): int(x["content_D_final"]) for x in corrupt_rows}
    summaries = []
    details = []
    for model in ORDER:
        versions = sorted((x for x in (RUN_ROOT / model).glob("v*") if x.is_dir() and x.name[1:].isdigit()), key=lambda x: int(x.name[1:]))
        version = versions[-1]
        clean_rows = read_jsonl(version / "judge_results.jsonl")
        corrupt_model = CORRUPT_NAMES.get(model, model)
        if len(clean_rows) != 400 or len({x["sample_index"] for x in clean_rows}) != 400:
            raise RuntimeError(f"Invalid clean result count for {model}")
        model_details = []
        for clean in clean_rows:
            key = (corrupt_model, clean["sample_index"])
            if key not in corrupt_index:
                raise KeyError(f"Missing corrupt result for {key}")
            d_clean = int(clean["false_critique"])
            d_corr = corrupt_index[key]
            model_details.append({"tested_model": model, "clean_version": version.name, "sample_index": clean["sample_index"], "input_index": clean["input_index"], "dataset": clean["dataset"], "paired_error_type": clean["paired_error_type"], "D_clean": d_clean, "D_corr": d_corr, "paired_discrimination_success": int(d_clean == 0 and d_corr == 1)})
        n = len(model_details)
        corr_detected = sum(x["D_corr"] for x in model_details)
        clean_false = sum(x["D_clean"] for x in model_details)
        paired_success = sum(x["paired_discrimination_success"] for x in model_details)
        summaries.append({"tested_model": model, "n_pairs": n, "corr_detected_count": corr_detected, "Corr_PDR": corr_detected / n, "clean_false_critique_count": clean_false, "Clean_FPR": clean_false / n, "paired_discrimination_count": paired_success, "PPD": paired_success / n})
        details.extend(model_details)
    n = len(details)
    overall = {"tested_model": "Micro average", "n_pairs": n, "corr_detected_count": sum(x["D_corr"] for x in details), "Corr_PDR": sum(x["D_corr"] for x in details) / n, "clean_false_critique_count": sum(x["D_clean"] for x in details), "Clean_FPR": sum(x["D_clean"] for x in details) / n, "paired_discrimination_count": sum(x["paired_discrimination_success"] for x in details), "PPD": sum(x["paired_discrimination_success"] for x in details) / n}
    with (OUT / "exp2_paired_metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"definitions": {"Corr_PDR": "P(D_corr=1)", "Clean_FPR": "P(D_clean=1)", "PPD": "P(D_clean=0, D_corr=1)"}, "per_model": summaries, "micro_average": overall}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (OUT / "exp2_paired_metrics_by_model.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
        writer.writerow(overall)
    with (OUT / "exp2_paired_metrics_detail.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)


if __name__ == "__main__":
    main()
