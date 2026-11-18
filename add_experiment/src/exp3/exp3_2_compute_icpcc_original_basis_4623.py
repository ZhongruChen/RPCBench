"""Recompute iCPCC on the exact numeric basis used by the reported CPCC."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from exp3_2_compute_instance_cpcc import COARSE, ROOT, harmonic, ranks, read_jsonl, spearman, write_csv


SOURCE = ROOT / "outputs" / "step4_aggregate" / "sample_level_3judge_aggregate.jsonl"
AUDIT = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
ORIGINAL = ROOT / "outputs" / "step6_metrics" / "overall" / "model_dual_axis_metrics.csv"
OUT = ROOT / "add_experiment" / "outputs" / "exp3" / "exp3_2_instance_cpcc" / "original_basis_4623"


def metric(model: str, rows: list[dict], scope: str, group: str) -> dict:
    n = len(rows)
    d = [int(x["content_D_final"]) for x in rows]
    l = [int(x["content_L_final"]) for x in rows]
    s = [int(x["content_S_final"]) for x in rows]
    sum_d = sum(d)
    cla = 0.0 if sum_d == 0 else sum(x * y for x, y in zip(d, l)) / (2 * sum_d)
    csq = 0.0 if sum_d == 0 else sum(x * y for x, y in zip(d, s)) / (2 * sum_d)
    cpcc = (sum_d / n) * harmonic(cla, csq)
    instance = [x * harmonic(y / 2, z / 2) for x, y, z in zip(d, l, s)]
    strict = sum(int(x == 1 and y == 2 and z == 2) for x, y, z in zip(d, l, s))
    return {"group_scope": scope, "group_value": group, "tested_model": model, "N": n, "PDR": sum_d / n, "CLA": cla, "CSQ": csq, "CPCC_recomputed_original_basis": cpcc, "iCPCC_original_basis": sum(instance) / n, "CPCC_minus_iCPCC": cpcc - sum(instance) / n, "inequality_holds": sum(instance) / n <= cpcc + 1e-12, "strict_joint_success_count": strict, "StrictJointSuccess": strict / n}


def main() -> None:
    audit = {x["sample_index"]: x for x in read_jsonl(AUDIT)}
    grouped = defaultdict(list)
    fractional_l = 0
    fractional_s = 0
    for row in read_jsonl(SOURCE):
        item = dict(row)
        item["error_type"] = audit[row["sample_index"]]["target_error_type"]
        item["error_group"] = next(k for k, v in COARSE.items() if item["error_type"] in v)
        grouped[row["tested_model"]].append(item)
        fractional_l += int(float(row["content_L_final"]) != int(row["content_L_final"]))
        fractional_s += int(float(row["content_S_final"]) != int(row["content_S_final"]))
    with ORIGINAL.open(encoding="utf-8-sig", newline="") as f:
        reported = {x["tested_model"]: float(x["CPCC"]) for x in csv.DictReader(f)}
    overall = []
    fine = []
    coarse = []
    for model, rows in grouped.items():
        if len(rows) != 4623:
            raise RuntimeError(f"Invalid N for {model}")
        item = metric(model, rows, "overall", "all")
        item["CPCC_reported"] = reported[model]
        item["recomputed_minus_reported"] = item["CPCC_recomputed_original_basis"] - reported[model]
        overall.append(item)
        for error_type in sorted({x["error_type"] for x in rows}):
            fine.append(metric(model, [x for x in rows if x["error_type"] == error_type], "fine_error_type", error_type))
        for error_group in COARSE:
            coarse.append(metric(model, [x for x in rows if x["error_group"] == error_group], "coarse_error_group", error_group))
    cpcc = {x["tested_model"]: x["CPCC_reported"] for x in overall}
    icpcc = {x["tested_model"]: x["iCPCC_original_basis"] for x in overall}
    cpcc_rank = ranks(cpcc)
    icpcc_rank = ranks(icpcc)
    for row in overall:
        model = row["tested_model"]
        row["CPCC_rank"] = cpcc_rank[model]
        row["iCPCC_rank"] = icpcc_rank[model]
        row["rank_change"] = icpcc_rank[model] - cpcc_rank[model]
    overall.sort(key=lambda x: (x["iCPCC_rank"], x["tested_model"]))
    fine.sort(key=lambda x: (x["group_value"], -x["iCPCC_original_basis"], x["tested_model"]))
    coarse.sort(key=lambda x: (x["group_value"], -x["iCPCC_original_basis"], x["tested_model"]))
    all_rows = overall + fine + coarse
    violations = [x for x in all_rows if not x["inequality_holds"]]
    max_reproduction_error = max(abs(x["recomputed_minus_reported"]) for x in overall)
    if violations or max_reproduction_error > 1e-9:
        raise RuntimeError(f"Audit failed: violations={len(violations)}, reproduction_error={max_reproduction_error}")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "exp3_2_original_basis_overall.csv", overall)
    write_csv(OUT / "exp3_2_original_basis_fine_error_type.csv", fine)
    write_csv(OUT / "exp3_2_original_basis_coarse_error_group.csv", coarse)
    with (OUT / "exp3_2_original_basis_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"N_per_model": 4623, "input_rule": "D=int(D_final), L=int(L_final), S=int(S_final), identical to original Step 6 CPCC implementation", "fractional_aggregate_counts_across_50853_rows": {"L": fractional_l, "S": fractional_s}, "CPCC_reproduction_max_absolute_error": max_reproduction_error, "inequality_rows_checked": len(all_rows), "inequality_violation_count": len(violations), "spearman_CPCC_iCPCC": spearman(cpcc, icpcc), "overall": overall}, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
