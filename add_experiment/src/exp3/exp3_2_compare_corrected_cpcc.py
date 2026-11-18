"""Compare corrected same-basis CPCC rankings with instance-level CPCC."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from exp3_2_compute_instance_cpcc import ranks, spearman


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "add_experiment" / "outputs" / "exp3" / "exp3_2_instance_cpcc" / "4623_full"
SOURCE = BASE / "exp3_2_4623_overall_model_metrics.csv"


def main() -> None:
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    corrected = {x["tested_model"]: float(x["same_basis_CPCC_diagnostic"]) for x in rows}
    icpcc = {x["tested_model"]: float(x["iCPCC"]) for x in rows}
    original = {x["tested_model"]: float(x["Original_CPCC_reported_unchanged"]) for x in rows}
    corrected_rank = ranks(corrected)
    icpcc_rank = ranks(icpcc)
    original_rank = ranks(original)
    results = []
    for model in corrected:
        results.append({"corrected_CPCC_rank": corrected_rank[model], "tested_model": model, "N": 4623, "Original_CPCC_reported": original[model], "Original_CPCC_rank": original_rank[model], "corrected_same_basis_CPCC": corrected[model], "iCPCC": icpcc[model], "iCPCC_rank": icpcc_rank[model], "corrected_CPCC_minus_iCPCC": corrected[model] - icpcc[model]})
    results.sort(key=lambda x: (x["corrected_CPCC_rank"], x["tested_model"]))
    original_order = [x[0] for x in sorted(original.items(), key=lambda x: (-x[1], x[0]))]
    corrected_order = [x[0] for x in sorted(corrected.items(), key=lambda x: (-x[1], x[0]))]
    comparison = {"spearman_corrected_CPCC_iCPCC": spearman(corrected, icpcc), "spearman_original_reported_CPCC_corrected_CPCC": spearman(original, corrected), "original_best_model": original_order[0], "corrected_best_model": corrected_order[0], "best_model_changed": original_order[0] != corrected_order[0], "original_top3": original_order[:3], "corrected_top3": corrected_order[:3], "top3_membership_unchanged": set(original_order[:3]) == set(corrected_order[:3]), "original_bottom3": original_order[-3:], "corrected_bottom3": corrected_order[-3:], "bottom3_membership_unchanged": set(original_order[-3:]) == set(corrected_order[-3:]), "original_order": original_order, "corrected_order": corrected_order}
    with (BASE / "exp3_2_corrected_cpcc_model_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (BASE / "exp3_2_corrected_cpcc_comparison.json").open("w", encoding="utf-8") as f:
        json.dump({"results": results, "comparison": comparison}, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
