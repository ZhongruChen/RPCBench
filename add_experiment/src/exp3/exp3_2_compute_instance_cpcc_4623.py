"""Compute the 4,623-record instance-level CPCC reporting tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from exp3_2_compute_instance_cpcc import COARSE, ROOT, harmonic, metrics, ranks, read_jsonl, spearman, write_csv


SOURCE = ROOT / "outputs" / "step4_aggregate" / "sample_level_3judge_aggregate.jsonl"
AUDIT = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
ORIGINAL_METRICS = ROOT / "outputs" / "step6_metrics" / "overall" / "model_dual_axis_metrics.csv"
OUT = ROOT / "add_experiment" / "outputs" / "exp3" / "exp3_2_instance_cpcc" / "4623_full"


def main() -> None:
    audit = {x["sample_index"]: x for x in read_jsonl(AUDIT)}
    grouped = defaultdict(list)
    for row in read_jsonl(SOURCE):
        item = dict(row)
        item["error_type"] = audit[row["sample_index"]]["target_error_type"]
        item["error_group"] = next(k for k, v in COARSE.items() if item["error_type"] in v)
        grouped[row["tested_model"]].append(item)
    with ORIGINAL_METRICS.open(encoding="utf-8-sig", newline="") as f:
        reported = {x["tested_model"]: float(x["CPCC"]) for x in csv.DictReader(f)}
    overall = []
    fine = []
    coarse = []
    for model, rows in grouped.items():
        if len(rows) != 4623 or len({x["sample_index"] for x in rows}) != 4623:
            raise RuntimeError(f"Invalid N for {model}")
        row = metrics(model, rows, "overall", "all")
        row["same_basis_CPCC_diagnostic"] = row.pop("CPCC")
        row["Original_CPCC_reported_unchanged"] = reported[model]
        row["reported_CPCC_minus_iCPCC"] = reported[model] - row["iCPCC"]
        row["same_basis_CPCC_minus_iCPCC"] = row["same_basis_CPCC_diagnostic"] - row["iCPCC"]
        overall.append(row)
        for error_type in sorted({x["error_type"] for x in rows}):
            fine.append(metrics(model, [x for x in rows if x["error_type"] == error_type], "fine_error_type", error_type))
        for error_group in COARSE:
            coarse.append(metrics(model, [x for x in rows if x["error_group"] == error_group], "coarse_error_group", error_group))
    reported_ranks = ranks(reported)
    icpcc_values = {x["tested_model"]: x["iCPCC"] for x in overall}
    icpcc_ranks = ranks(icpcc_values)
    for row in overall:
        model = row["tested_model"]
        row["Original_CPCC_rank"] = reported_ranks[model]
        row["iCPCC_rank"] = icpcc_ranks[model]
        row["rank_change"] = icpcc_ranks[model] - reported_ranks[model]
    overall.sort(key=lambda x: (x["iCPCC_rank"], x["tested_model"]))
    fine.sort(key=lambda x: (x["group_value"], -x["iCPCC"], x["tested_model"]))
    coarse.sort(key=lambda x: (x["group_value"], -x["iCPCC"], x["tested_model"]))
    group_summary = []
    for scope, rows in (("fine_error_type", fine), ("coarse_error_group", coarse)):
        for group in sorted({x["group_value"] for x in rows}):
            items = [x for x in rows if x["group_value"] == group]
            group_summary.append({"group_scope": scope, "group_value": group, "model_count": len(items), "mean_same_basis_CPCC": sum(x["CPCC"] for x in items) / len(items), "mean_iCPCC": sum(x["iCPCC"] for x in items) / len(items), "CPCC_minus_iCPCC": sum(x["CPCC"] - x["iCPCC"] for x in items) / len(items), "mean_StrictJointSuccess": sum(x["StrictJointSuccess"] for x in items) / len(items)})
    rho = spearman(reported, icpcc_values)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "exp3_2_4623_overall_model_metrics.csv", overall)
    write_csv(OUT / "exp3_2_4623_fine_error_type_by_model.csv", fine)
    write_csv(OUT / "exp3_2_4623_coarse_error_group_by_model.csv", coarse)
    write_csv(OUT / "exp3_2_4623_error_group_summary.csv", group_summary)
    with (OUT / "exp3_2_4623_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"N_per_model": 4623, "CPCC_status": "original reported CPCC retained unchanged", "spearman_reported_CPCC_iCPCC": rho, "overall": overall, "error_group_summary": group_summary}, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
