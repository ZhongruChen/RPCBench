from __future__ import annotations

import csv
import hashlib
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "ARTIFACT_MANIFEST.csv"
LIVE_LOG = ROOT / "live_console.log"
# Editor history and runtime-only directories are not part of the anonymous release.
SKIP_DIRS = {".git", ".specstory", ".venv", "__pycache__"}
SKIP_NAMES = {"ARTIFACT_MANIFEST.csv", "live_console.log"}


def log_progress(message: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] manifest {message}"
    print(line, flush=True)
    with LIVE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def released_files() -> list[Path]:
    """List stable release files while excluding caches, credentials, and the manifest itself."""

    paths: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if relative.parts[:2] == ("outputs", "logs"):
            continue
        if path.name in SKIP_NAMES or path.suffix == ".pyc":
            continue
        if ".local." in path.name:
            continue
        paths.append(path)
    return sorted(paths, key=lambda item: item.relative_to(ROOT).as_posix())


def classify(relative_path: str) -> tuple[str, str]:
    """Assign each file a functional category and its role in the paper release."""

    if relative_path.startswith("benchmark_data/full/"):
        return "benchmark", "canonical"
    if relative_path.startswith("prompts/"):
        return "prompt", "canonical"
    if relative_path.startswith("configs/"):
        return "configuration", "supporting"
    if relative_path.startswith("docs/") or relative_path.endswith("README.md"):
        return "documentation", "supporting"
    if relative_path.startswith("src/step1/"):
        return "prompt_rendering_code", "canonical"
    if relative_path.startswith("src/step2_runner/"):
        return "tested_model_code", "canonical"
    if relative_path.startswith("src/step3/"):
        return "judge_code", "canonical"
    if relative_path.startswith("src/step4/"):
        return "aggregation_code", "canonical"
    if relative_path.startswith("src/step5/"):
        return "validation_code", "canonical_or_supporting"
    if relative_path.startswith("src/step6/"):
        return "metric_code", "canonical"
    if relative_path.startswith("src/step7/"):
        return "paper_analysis_code", "canonical"
    if relative_path.startswith("outputs/step1_recllm_inputs/"):
        return "rendered_input", "canonical"
    if relative_path.startswith("outputs/step3_judge/judge_inputs/"):
        return "tested_model_response_and_judge_input", "canonical"
    if relative_path.startswith("outputs/step3_judge/"):
        return "judge_metadata", "supporting"
    if relative_path.startswith("outputs/step4_aggregate/"):
        return "aggregation_artifact", "supporting_audit"
    if relative_path.startswith("outputs/step5_judge_validation/aggregate_3judge.jsonl"):
        return "sample_level_aggregate", "canonical"
    if relative_path.startswith("outputs/step5_judge_validation/"):
        return "validation_artifact", "supporting"
    if relative_path.startswith("outputs/step6_metrics/"):
        return "main_metric_output", "canonical"
    if relative_path.startswith("outputs/step7_analysis/"):
        return "paper_analysis_output", "canonical_or_supporting"
    if relative_path.startswith("tools/"):
        return "release_tool", "supporting"
    return "repository_metadata", "supporting"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    files = released_files()
    total_bytes = sum(path.stat().st_size for path in files)
    log_progress(f"start files={len(files)} bytes={total_bytes}")
    rows: list[dict[str, str | int]] = []
    processed_bytes = 0
    for index, path in enumerate(files, start=1):
        relative = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        category, release_role = classify(relative)
        rows.append(
            {
                "path": relative,
                "size_bytes": size,
                "sha256": sha256(path),
                "category": category,
                "release_role": release_role,
            }
        )
        processed_bytes += size
        if index % 25 == 0 or index == len(files):
            log_progress(
                f"hashed={index}/{len(files)} bytes={processed_bytes}/{total_bytes}"
            )

    # Replace the old manifest only after every file has been hashed successfully.
    with NamedTemporaryFile(
        "w", delete=False, dir=ROOT, encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "size_bytes", "sha256", "category", "release_role"],
        )
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(handle.name)
    os.replace(temporary_path, OUTPUT_PATH)
    log_progress(f"complete output={OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
