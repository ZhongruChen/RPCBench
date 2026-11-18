from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
LIVE_LOG = ROOT / "live_console.log"
EXPECTED_BY_ERROR = {
    "B1": 218,
    "B2": 218,
    "I1": 416,
    "I2": 598,
    "I3": 545,
    "I4": 308,
    "U1": 600,
    "U2": 700,
    "X1": 590,
    "X2": 430,
}
EXPECTED_TOTAL = 4623
EXPECTED_MODELS = 11
EXPECTED_SAMPLE_MODEL_ROWS = 50853
EXPECTED_EMPTY_QUERY_PAIRS = {
    "U1-417",
    "U1-422",
    "U1-434",
    "U1-469",
    "U2-442",
    "U2-447",
    "U2-509",
}

# Runtime logs, local credentials, editor history, and the manifest itself are
# intentionally outside the release inventory.
EXCLUDED_TOP_LEVEL_DIRECTORIES = {".git", ".specstory"}
EXCLUDED_DIRECTORY_NAMES = {"__pycache__"}
EXCLUDED_FILENAMES = {
    "ARTIFACT_MANIFEST.csv",
    "live_console.log",
    "tested_models_api.json",
    "judge_model_api.json",
    "qwen_parallel_api.json",
    "api_config.json",
    "judge_models.local.yaml",
}


def log_progress(message: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] release-validation {message}"
    print(line, flush=True)
    with LIVE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Parse JSONL incrementally so validation stays below the 16 GB memory budget."""

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            yield row


def count_jsonl(path: Path) -> int:
    return sum(1 for _ in iter_jsonl(path))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_release_files() -> set[str]:
    """Return every retained release file that must appear in the manifest."""

    discovered: set[str] = set()
    for current_root, directory_names, file_names in os.walk(ROOT):
        current = Path(current_root)
        if current == ROOT:
            directory_names[:] = [
                name for name in directory_names if name not in EXCLUDED_TOP_LEVEL_DIRECTORIES
            ]
        directory_names[:] = [
            name for name in directory_names if name not in EXCLUDED_DIRECTORY_NAMES
        ]
        # Runtime logs are useful locally but are intentionally excluded from the release.
        if current == ROOT / "outputs":
            directory_names[:] = [name for name in directory_names if name != "logs"]
        for file_name in file_names:
            if file_name in EXCLUDED_FILENAMES or file_name.endswith(".pyc"):
                continue
            path = current / file_name
            discovered.add(path.relative_to(ROOT).as_posix())
    return discovered


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_benchmark(errors: list[str]) -> None:
    observed_total = 0
    sample_indices: set[str] = set()
    empty_query_pairs: set[str] = set()
    for error_type, expected in EXPECTED_BY_ERROR.items():
        path = ROOT / "benchmark_data" / "full" / error_type / "merged_true_samples_full.jsonl"
        require(path.exists(), f"Missing benchmark file: {path.relative_to(ROOT)}", errors)
        if not path.exists():
            continue
        observed = 0
        for row in iter_jsonl(path):
            observed += 1
            sample_index = str(row.get("sample_index") or "")
            sample_indices.add(sample_index)
            generated_queries = row.get("generated_queries") or {}
            if not str(generated_queries.get("correct_query") or "").strip() or not str(
                generated_queries.get("corrupted_query") or ""
            ).strip():
                empty_query_pairs.add(sample_index)
        require(observed == expected, f"{error_type}: expected {expected}, found {observed}", errors)
        observed_total += observed
    require(observed_total == EXPECTED_TOTAL, f"Benchmark total: expected 4623, found {observed_total}", errors)
    require(len(sample_indices) == EXPECTED_TOTAL, f"Unique sample indices: expected 4623, found {len(sample_indices)}", errors)
    require(
        empty_query_pairs == EXPECTED_EMPTY_QUERY_PAIRS,
        f"Empty query-pair set differs: {sorted(empty_query_pairs)}",
        errors,
    )
    log_progress(f"benchmark rows={observed_total}")


def validate_rendered_inputs(errors: list[str]) -> None:
    for name in ["recllm_prompts.jsonl", "recllm_audit_map.jsonl"]:
        path = ROOT / "outputs" / "step1_recllm_inputs" / name
        require(path.exists(), f"Missing rendered-input artifact: {path.relative_to(ROOT)}", errors)
        if path.exists():
            observed = count_jsonl(path)
            require(observed == EXPECTED_TOTAL, f"{name}: expected 4623, found {observed}", errors)
    log_progress("rendered inputs checked")


def validate_model_records(errors: list[str]) -> None:
    root = ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full" / "by_error_type"
    paths = sorted(root.rglob("*.jsonl")) if root.exists() else []
    require(len(paths) == 110, f"Judge-input shards: expected 110, found {len(paths)}", errors)
    total = 0
    by_model: Counter[str] = Counter()
    for path in paths:
        observed = 0
        for row in iter_jsonl(path):
            observed += 1
            by_model[str(row.get("tested_model") or path.stem)] += 1
        total += observed
    require(total == EXPECTED_SAMPLE_MODEL_ROWS, f"Model records: expected 50853, found {total}", errors)
    require(len(by_model) == EXPECTED_MODELS, f"Tested models: expected 11, found {len(by_model)}", errors)
    for model, observed in sorted(by_model.items()):
        require(observed == EXPECTED_TOTAL, f"{model}: expected 4623 records, found {observed}", errors)
    log_progress(f"tested-model records={total} models={len(by_model)}")


def validate_aggregates(errors: list[str]) -> None:
    step4_path = ROOT / "outputs" / "step4_aggregate" / "sample_level_3judge_aggregate.jsonl"
    step5_path = ROOT / "outputs" / "step5_judge_validation" / "aggregate_3judge.jsonl"
    for path in [step4_path, step5_path]:
        require(path.exists(), f"Missing aggregate: {path.relative_to(ROOT)}", errors)
        if path.exists():
            observed = count_jsonl(path)
            require(observed == EXPECTED_SAMPLE_MODEL_ROWS, f"{path.name}: expected 50853, found {observed}", errors)
    if step5_path.exists():
        vote_rows = 0
        for row in iter_jsonl(step5_path):
            content_d_votes = (row.get("judge_votes") or {}).get("content_D")
            if isinstance(content_d_votes, list) and len(content_d_votes) == 3:
                vote_rows += 1
        require(
            vote_rows == EXPECTED_SAMPLE_MODEL_ROWS,
            f"Rows with three judge votes: expected 50853, found {vote_rows}",
            errors,
        )
    log_progress("aggregates checked")


def validate_required_outputs(errors: list[str]) -> None:
    required = [
        "prompts/recommender_prompt.md",
        "prompts/judge_prompt.txt",
        "configs/judge_models.example.yaml",
        "outputs/step6_metrics/overall/model_dual_axis_metrics.csv",
        "outputs/step7_analysis/step7_1_reason_content_consistency/overall_by_model.csv",
        "outputs/step7_analysis/step7_3_reasoning_length_quality/item_level.csv",
        "outputs/step7_analysis/step7_3c_bootstrap_overthinking_ci/bootstrap_overthinking_ci.csv",
        "outputs/step7_analysis/step7_3d_length_stronger_fe/figures/strong_adjusted_outcomes_panel.pdf",
        "outputs/step7_analysis/step7_7_within_model_decile_trends/figures/within_model_decile_trends_panel.pdf",
        "outputs/step7_analysis/step7_10_evidence_richness/regression_results.csv",
        "add_experiment/outputs/exp1/exp1_human_validation_500_with_judges.json",
        "add_experiment/outputs/exp1/exp1_human_vs_judge_by_error_type.json",
        "add_experiment/outputs/exp2/exp2_clean_fpr_summary.json",
        "add_experiment/outputs/exp2/exp2_paired_metrics_summary.json",
        "add_experiment/outputs/exp3/exp3_2_instance_cpcc/4623_full/exp3_2_corrected_cpcc_comparison.json",
        "add_experiment/outputs/exp3/exp3_2_instance_cpcc/original_basis_4623/exp3_2_original_basis_summary.json",
    ]
    for relative in required:
        require((ROOT / relative).exists(), f"Missing required artifact: {relative}", errors)
    log_progress("paper outputs checked")


def validate_manifest(errors: list[str], skip_checksums: bool) -> None:
    manifest_path = ROOT / "ARTIFACT_MANIFEST.csv"
    require(manifest_path.exists(), "Missing ARTIFACT_MANIFEST.csv", errors)
    if not manifest_path.exists():
        return
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(bool(rows), "Artifact manifest is empty", errors)
    manifest_paths = [str(row.get("path") or "") for row in rows]
    require(
        len(manifest_paths) == len(set(manifest_paths)),
        "Artifact manifest contains duplicate paths",
        errors,
    )
    retained_paths = discover_release_files()
    listed_paths = set(manifest_paths)
    for relative in sorted(retained_paths - listed_paths):
        errors.append(f"Retained release file is missing from manifest: {relative}")
    for relative in sorted(listed_paths - retained_paths):
        errors.append(f"Manifest points outside the retained release files: {relative}")
    for index, row in enumerate(rows, start=1):
        relative = str(row.get("path") or "")
        path = ROOT / relative
        if not path.exists():
            errors.append(f"Manifest row {index} points to missing file: {relative}")
            continue
        expected_size = int(row["size_bytes"])
        require(path.stat().st_size == expected_size, f"Size mismatch: {relative}", errors)
        if not skip_checksums:
            require(sha256(path) == row["sha256"], f"SHA-256 mismatch: {relative}", errors)
        if index % 25 == 0 or index == len(rows):
            log_progress(f"manifest files={index}/{len(rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the RPCBench anonymous release.")
    parser.add_argument("--skip-checksums", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    errors: list[str] = []
    log_progress(f"start skip_checksums={args.skip_checksums}")
    validate_benchmark(errors)
    validate_rendered_inputs(errors)
    validate_model_records(errors)
    validate_aggregates(errors)
    validate_required_outputs(errors)
    validate_manifest(errors, args.skip_checksums)
    if errors:
        log_progress(f"FAILED errors={len(errors)}")
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    log_progress("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
