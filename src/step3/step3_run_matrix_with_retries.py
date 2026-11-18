from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from _step3_common import (
    ERROR_TYPE_ORDER,
    REPO_ROOT,
    TESTED_MODEL_ORDER,
    atomic_write_json,
    current_timestamp,
    ensure_directory,
    load_judge_models_config,
    load_judge_runtime_config,
    log_progress,
    read_json,
    read_jsonl,
    set_process_log_path,
)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass
class ManagedJudgeJob:
    judge_id: str
    judge_model: str
    tested_model: str
    error_type: str
    version_index: int = 1
    retries_used: int = 0
    status: str = "queued"
    active_run_name: str | None = None
    last_failure_kind: str | None = None
    last_failure_message: str | None = None
    total_input_count: int | None = None
    successful_record_count: int = 0
    failed_record_count_latest_view: int = 0
    last_input_index: int | None = None
    versions: list[dict[str, Any]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Supervise Step3 judge matrix runs with resume-safe versioned retries "
            "and memory-aware parallel launching."
        )
    )
    parser.add_argument("--runtime-config", default="configs/judge_runtime.yaml")
    parser.add_argument("--judge-models-config", default="configs/judge_models.local.yaml")
    parser.add_argument("--base-run-name", required=True)
    parser.add_argument("--judge-ids", default="all", help="Comma-separated judge ids, or `all`.")
    parser.add_argument("--tested-models", default="all", help="Comma-separated tested models, or `all`.")
    parser.add_argument("--error-types", default="all", help="Comma-separated error types, or `all`.")
    parser.add_argument("--runner-script", default="src/step3/step3_run_judges.py")
    parser.add_argument("--max-parallel", type=int, default=220)
    parser.add_argument("--poll-interval-seconds", type=float, default=30.0)
    parser.add_argument("--memory-threshold-percent", type=float, default=95.0)
    parser.add_argument("--retry-limit", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume-status-path",
        help=(
            "Optional matrix_status.json or paused snapshot to resume from. "
            "Queued jobs are resumed as-is; previously running jobs are resumed "
            "in a new version so their last partial run is never overwritten."
        ),
    )
    parser.add_argument(
        "--requeue-waiting-user",
        action="store_true",
        help=(
            "Requeue jobs currently marked waiting_user. Use together with a higher "
            "retry_limit when you intentionally want more retry rounds."
        ),
    )
    return parser.parse_args()


def slugify_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    normalized = re.sub(r"_+", "_", normalized).strip("_.")
    return normalized or "run"


def normalize_judge_ids(raw_value: str, valid_ids: list[str]) -> list[str]:
    if raw_value.strip().lower() == "all":
        return valid_ids
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in valid_ids]
    if invalid:
        raise ValueError(f"Invalid judge ids: {invalid}")
    return requested


def normalize_tested_models(raw_value: str, valid_models: list[str]) -> list[str]:
    if raw_value.strip().lower() == "all":
        return valid_models
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in valid_models]
    if invalid:
        raise ValueError(f"Invalid tested models: {invalid}")
    return requested


def normalize_error_types(raw_value: str) -> list[str]:
    if raw_value.strip().lower() == "all":
        return ERROR_TYPE_ORDER
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in ERROR_TYPE_ORDER]
    if invalid:
        raise ValueError(f"Invalid error types: {invalid}")
    return requested


def get_system_memory_snapshot() -> dict[str, float]:
    if sys.platform == "win32":
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        total_bytes = int(status.ullTotalPhys)
        available_bytes = int(status.ullAvailPhys)
        load_percent = float(status.dwMemoryLoad)
    else:
        # Linux exposes available memory directly. Other POSIX systems fall back
        # to sysconf and disable the pressure guard when availability is unknown.
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                key, _, raw_value = line.partition(":")
                if raw_value.strip():
                    values[key] = int(raw_value.strip().split()[0]) * 1024
            total_bytes = values.get("MemTotal", 0)
            available_bytes = values.get("MemAvailable", values.get("MemFree", 0))
        else:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            total_bytes = int(os.sysconf("SC_PHYS_PAGES")) * page_size
            available_bytes = 0
        load_percent = (
            100.0 * (total_bytes - available_bytes) / total_bytes
            if total_bytes and available_bytes
            else 0.0
        )
    total_gb = total_bytes / (1024**3)
    available_gb = available_bytes / (1024**3)
    used_gb = total_gb - available_gb
    return {
        "memory_load_percent": load_percent,
        "total_physical_gb": round(total_gb, 3),
        "used_physical_gb": round(used_gb, 3),
        "available_physical_gb": round(available_gb, 3),
    }


def versioned_run_name(base_run_name: str, version_index: int) -> str:
    return f"{slugify_name(base_run_name)}_v{version_index}"


def clone_retry_state(previous_run_dir: Path, next_run_dir: Path) -> None:
    """Seed a retry version with previous raw/progress snapshots without deleting history."""
    ensure_directory(next_run_dir)
    for filename in ("raw_responses.jsonl", "progress.json", "input_snapshot.json"):
        source_path = previous_run_dir / filename
        target_path = next_run_dir / filename
        if source_path.exists():
            shutil.copy2(source_path, target_path)


def read_progress_snapshot(run_dir: Path) -> dict[str, Any] | None:
    progress_path = run_dir / "progress.json"
    if not progress_path.exists():
        return None
    try:
        payload = read_json(progress_path)
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def read_latest_outcome_metrics(run_dir: Path) -> dict[str, Any]:
    raw_output_path = run_dir / "raw_responses.jsonl"
    latest_outcome_by_key: dict[tuple[str, int], bool] = {}
    last_input_index: int | None = None
    if raw_output_path.exists():
        for row in read_jsonl(raw_output_path):
            key = (str(row.get("sample_index")), int(row.get("input_index")))
            latest_outcome_by_key[key] = bool(row.get("error") is None and row.get("raw_response") is not None)
            try:
                last_input_index = int(row.get("input_index"))
            except Exception:  # noqa: BLE001
                pass
    successful_record_count = sum(1 for is_success in latest_outcome_by_key.values() if is_success)
    failed_record_count_latest_view = sum(1 for is_success in latest_outcome_by_key.values() if not is_success)
    return {
        "successful_record_count": successful_record_count,
        "failed_record_count_latest_view": failed_record_count_latest_view,
        "last_input_index": last_input_index,
    }


def build_child_command(runner_script: Path, combo_config_path: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(runner_script),
        "--mode",
        "full",
        "--combo-config",
        str(combo_config_path),
    ]


def evaluate_run_outcome(run_dir: Path, return_code: int) -> tuple[bool, str, str, dict[str, Any]]:
    progress = read_progress_snapshot(run_dir)
    metrics = read_latest_outcome_metrics(run_dir)
    metrics["run_dir"] = str(run_dir)
    metrics["total_input_count"] = None
    if progress is not None:
        metrics["total_input_count"] = progress.get("total_input_count")
    else:
        input_snapshot_path = run_dir / "input_snapshot.json"
        if input_snapshot_path.exists():
            try:
                input_snapshot = read_json(input_snapshot_path)
                metrics["total_input_count"] = input_snapshot.get("total_input_count")
            except Exception:  # noqa: BLE001
                pass

    if return_code != 0:
        return False, "child_process_nonzero", f"Child runner exited with return_code={return_code}.", metrics
    if metrics["total_input_count"] is None:
        return False, "missing_total_input_count", "Run finished but total_input_count is missing.", metrics
    if (
        int(metrics["successful_record_count"]) == int(metrics["total_input_count"])
        and int(metrics["failed_record_count_latest_view"]) == 0
    ):
        return True, "success", "All inputs completed successfully.", metrics
    return (
        False,
        "incomplete_or_request_error",
        (
            "Run finished without covering every input successfully. "
            f"successful_record_count={metrics['successful_record_count']}, "
            f"total_input_count={metrics['total_input_count']}, "
            f"failed_record_count_latest_view={metrics['failed_record_count_latest_view']}."
        ),
        metrics,
    )


def combo_root_from_runtime(runtime_output_root: Path, job: ManagedJudgeJob) -> Path:
    return runtime_output_root / "judge_runs" / "full" / job.error_type / job.judge_id / job.tested_model


def base_combo_config_path(runtime_output_root: Path, job: ManagedJudgeJob) -> Path:
    return (
        runtime_output_root
        / "config_matrix"
        / "full"
        / job.error_type
        / job.judge_id
        / job.tested_model
        / "api_config.json"
    )


def refresh_job_progress(job: ManagedJudgeJob, runtime_output_root: Path) -> None:
    if not job.active_run_name:
        return
    run_dir = combo_root_from_runtime(runtime_output_root, job) / "runs" / job.active_run_name
    progress = read_progress_snapshot(run_dir)
    metrics = read_latest_outcome_metrics(run_dir)
    if progress is not None and progress.get("total_input_count") is not None:
        job.total_input_count = int(progress["total_input_count"])
    job.successful_record_count = int(metrics["successful_record_count"])
    job.failed_record_count_latest_view = int(metrics["failed_record_count_latest_view"])
    job.last_input_index = metrics["last_input_index"]


def should_include_job(
    *,
    job_payload: dict[str, Any],
    selected_judge_ids: list[str],
    selected_tested_models: list[str],
    selected_error_types: list[str],
) -> bool:
    return (
        str(job_payload.get("judge_id")) in selected_judge_ids
        and str(job_payload.get("tested_model")) in selected_tested_models
        and str(job_payload.get("error_type")) in selected_error_types
    )


def load_jobs_from_existing_status(
    *,
    status_path: Path,
    selected_judge_ids: list[str],
    selected_tested_models: list[str],
    selected_error_types: list[str],
    requeue_waiting_user: bool,
    live_console_path: Path,
) -> tuple[list[ManagedJudgeJob], list[ManagedJudgeJob]]:
    payload = read_json(status_path)
    raw_jobs = payload.get("jobs") or []
    jobs: list[ManagedJudgeJob] = []
    queue: list[ManagedJudgeJob] = []

    for item in raw_jobs:
        if not should_include_job(
            job_payload=item,
            selected_judge_ids=selected_judge_ids,
            selected_tested_models=selected_tested_models,
            selected_error_types=selected_error_types,
        ):
            continue

        versions = list(item.get("versions") or [])
        status = str(item.get("status") or "queued")
        version_index = int(item.get("version_index") or 1)
        retries_used = int(item.get("retries_used") or 0)

        # If the previous supervisor was interrupted while a child was running,
        # resume in a brand-new version seeded from the latest on-disk state.
        # This guarantees we never overwrite that partial run directory.
        if status == "running":
            version_index += 1
            status = "queued"

        if status == "waiting_user" and requeue_waiting_user:
            status = "queued"

        job = ManagedJudgeJob(
            judge_id=str(item.get("judge_id")),
            judge_model=str(item.get("judge_model")),
            tested_model=str(item.get("tested_model")),
            error_type=str(item.get("error_type")),
            version_index=version_index,
            retries_used=retries_used,
            status=status,
            active_run_name=item.get("active_run_name"),
            last_failure_kind=item.get("last_failure_kind"),
            last_failure_message=item.get("last_failure_message"),
            total_input_count=item.get("total_input_count"),
            successful_record_count=int(item.get("successful_record_count") or 0),
            failed_record_count_latest_view=int(item.get("failed_record_count_latest_view") or 0),
            last_input_index=item.get("last_input_index"),
            versions=versions,
        )
        jobs.append(job)
        if job.status == "queued":
            queue.append(job)

    log_progress(
        f"Loaded resume state from {status_path}, selected_jobs={len(jobs)}, queued_jobs={len(queue)}, "
        f"requeue_waiting_user={requeue_waiting_user}.",
        live_console_path=live_console_path,
    )
    return jobs, queue


def launch_job(
    *,
    job: ManagedJudgeJob,
    runtime_output_root: Path,
    runner_script: Path,
    live_console_path: Path,
    base_run_name: str,
    dry_run: bool,
) -> dict[str, Any]:
    combo_root = combo_root_from_runtime(runtime_output_root, job)
    ensure_directory(combo_root / "runs")
    ensure_directory(combo_root / "live_logs")

    run_name = versioned_run_name(base_run_name, job.version_index)
    run_dir = combo_root / "runs" / run_name
    if job.version_index > 1:
        previous_run_dir = combo_root / "runs" / versioned_run_name(base_run_name, job.version_index - 1)
        clone_retry_state(previous_run_dir, run_dir)
    else:
        ensure_directory(run_dir)

    base_config = read_json(base_combo_config_path(runtime_output_root, job))
    base_config["output_dir"] = str(run_dir)
    base_config["live_console_log"] = str(live_console_path)
    run_config_dir = base_combo_config_path(runtime_output_root, job).parent / "run_configs"
    ensure_directory(run_config_dir)
    run_config_path = run_config_dir / f"{run_name}.json"
    atomic_write_json(run_config_path, base_config)

    stdout_path = run_dir / "runner_stdout.log"
    stdout_handle = stdout_path.open("a", encoding="utf-8")
    if dry_run:
        process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", "import time; time.sleep(1)"],
            stdout=stdout_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    else:
        process = subprocess.Popen(  # noqa: S603
            build_child_command(runner_script, run_config_path),
            cwd=str(REPO_ROOT),
            stdout=stdout_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

    job.status = "running"
    job.active_run_name = run_name
    job.versions.append(
        {
            "run_name": run_name,
            "version_index": job.version_index,
            "started_at": current_timestamp(),
            "state_seeded_from_previous_version": job.version_index > 1,
            "run_config_path": str(run_config_path),
        }
    )
    log_progress(
        f"Started Step3 managed child judge_id={job.judge_id}, tested_model={job.tested_model}, "
        f"error_type={job.error_type}, run_name={run_name}, version_index={job.version_index}, pid={process.pid}.",
        live_console_path=live_console_path,
    )
    return {
        "job": job,
        "process": process,
        "stdout_handle": stdout_handle,
        "run_name": run_name,
        "version_index": job.version_index,
        "started_at": current_timestamp(),
    }


def maybe_launch_jobs(
    *,
    queue: list[ManagedJudgeJob],
    running_entries: list[dict[str, Any]],
    runtime_output_root: Path,
    runner_script: Path,
    live_console_path: Path,
    args: argparse.Namespace,
) -> None:
    max_parallel = max(args.max_parallel, 1)
    while queue and len(running_entries) < max_parallel:
        memory_snapshot = get_system_memory_snapshot()
        if memory_snapshot["memory_load_percent"] >= args.memory_threshold_percent and running_entries:
            log_progress(
                f"Step3 launch paused because system memory reached {memory_snapshot['memory_load_percent']:.1f}% "
                f"(threshold={args.memory_threshold_percent:.1f}%).",
                live_console_path=live_console_path,
            )
            break
        job = queue.pop(0)
        running_entries.append(
            launch_job(
                job=job,
                runtime_output_root=runtime_output_root,
                runner_script=runner_script,
                live_console_path=live_console_path,
                base_run_name=args.base_run_name,
                dry_run=args.dry_run,
            )
        )


def build_status_payload(
    *,
    base_run_name: str,
    jobs: list[ManagedJudgeJob],
    running_entries: list[dict[str, Any]],
    queue_size: int,
    memory_snapshot: dict[str, float],
) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    for job in jobs:
        status_counts[job.status] = status_counts.get(job.status, 0) + 1
    total_input_count = sum(job.total_input_count or 0 for job in jobs)
    successful_record_count = sum(job.successful_record_count for job in jobs)
    failed_record_count_latest_view = sum(job.failed_record_count_latest_view for job in jobs)
    return {
        "base_run_name": base_run_name,
        "updated_at": current_timestamp(),
        "memory_snapshot": memory_snapshot,
        "job_status_counts": status_counts,
        "queue_size": queue_size,
        "running_job_count": len(running_entries),
        "total_input_count_sum": total_input_count,
        "successful_record_count_sum": successful_record_count,
        "failed_record_count_latest_view_sum": failed_record_count_latest_view,
        "jobs": [
            {
                "judge_id": job.judge_id,
                "judge_model": job.judge_model,
                "tested_model": job.tested_model,
                "error_type": job.error_type,
                "version_index": job.version_index,
                "retries_used": job.retries_used,
                "status": job.status,
                "active_run_name": job.active_run_name,
                "last_failure_kind": job.last_failure_kind,
                "last_failure_message": job.last_failure_message,
                "total_input_count": job.total_input_count,
                "successful_record_count": job.successful_record_count,
                "failed_record_count_latest_view": job.failed_record_count_latest_view,
                "last_input_index": job.last_input_index,
                "versions": job.versions,
            }
            for job in jobs
        ],
        "running_jobs": [
            {
                "judge_id": entry["job"].judge_id,
                "tested_model": entry["job"].tested_model,
                "error_type": entry["job"].error_type,
                "pid": entry["process"].pid,
                "run_name": entry["run_name"],
                "version_index": entry["version_index"],
                "started_at": entry["started_at"],
            }
            for entry in running_entries
        ],
    }


def main() -> None:
    args = parse_args()
    runtime = load_judge_runtime_config(Path(args.runtime_config))
    judge_models = load_judge_models_config(Path(args.judge_models_config))
    live_console_path = Path(runtime.live_console_log)
    runtime_output_root = Path(runtime.output_root)
    runner_script = Path(args.runner_script).resolve()

    selected_judge_ids = normalize_judge_ids(args.judge_ids, [judge.judge_id for judge in judge_models])
    selected_tested_models = normalize_tested_models(args.tested_models, runtime.tested_model_names or TESTED_MODEL_ORDER)
    selected_error_types = normalize_error_types(args.error_types)
    judge_model_map = {judge.judge_id: judge.model_name for judge in judge_models}

    supervisor_root = runtime_output_root / "_launcher_logs" / slugify_name(args.base_run_name)
    ensure_directory(supervisor_root)
    set_process_log_path(supervisor_root / "matrix_supervisor.log")
    status_path = supervisor_root / "matrix_status.json"

    if args.resume_status_path:
        jobs, queue = load_jobs_from_existing_status(
            status_path=Path(args.resume_status_path),
            selected_judge_ids=selected_judge_ids,
            selected_tested_models=selected_tested_models,
            selected_error_types=selected_error_types,
            requeue_waiting_user=args.requeue_waiting_user,
            live_console_path=live_console_path,
        )
    else:
        jobs = [
            ManagedJudgeJob(
                judge_id=judge_id,
                judge_model=judge_model_map[judge_id],
                tested_model=tested_model,
                error_type=error_type,
            )
            for judge_id in selected_judge_ids
            for tested_model in selected_tested_models
            for error_type in selected_error_types
        ]
        queue = list(jobs)

    running_entries: list[dict[str, Any]] = []

    log_progress(
        f"Step3 managed matrix run starting base_run_name={args.base_run_name}, job_count={len(jobs)}, "
        f"judge_ids={selected_judge_ids}, max_parallel={args.max_parallel}, "
        f"retry_limit={args.retry_limit}, memory_threshold_percent={args.memory_threshold_percent:.1f}.",
        live_console_path=live_console_path,
    )
    if not args.dry_run:
        log_progress(
            "Estimated wall time is likely several hours for 220 active combos; progress will be tracked in live_console.log.",
            live_console_path=live_console_path,
        )

    while queue or running_entries:
        maybe_launch_jobs(
            queue=queue,
            running_entries=running_entries,
            runtime_output_root=runtime_output_root,
            runner_script=runner_script,
            live_console_path=live_console_path,
            args=args,
        )

        next_running_entries: list[dict[str, Any]] = []
        for entry in running_entries:
            job = entry["job"]
            process = entry["process"]
            return_code = process.poll()
            if return_code is None:
                refresh_job_progress(job, runtime_output_root)
                next_running_entries.append(entry)
                continue

            stdout_handle = entry["stdout_handle"]
            stdout_handle.close()

            refresh_job_progress(job, runtime_output_root)
            run_dir = combo_root_from_runtime(runtime_output_root, job) / "runs" / entry["run_name"]
            success, failure_kind, failure_message, metrics = evaluate_run_outcome(run_dir, int(return_code))
            job.total_input_count = int(metrics["total_input_count"] or job.total_input_count or 0)
            job.successful_record_count = int(metrics["successful_record_count"])
            job.failed_record_count_latest_view = int(metrics["failed_record_count_latest_view"])
            job.last_input_index = metrics["last_input_index"]

            version_record = job.versions[-1]
            version_record["completed_at"] = current_timestamp()
            version_record["return_code"] = int(return_code)
            version_record["success"] = success
            version_record["failure_kind"] = None if success else failure_kind
            version_record["failure_message"] = None if success else failure_message
            version_record["successful_record_count"] = job.successful_record_count
            version_record["failed_record_count_latest_view"] = job.failed_record_count_latest_view
            version_record["last_input_index"] = job.last_input_index

            if success:
                job.status = "completed"
                job.last_failure_kind = None
                job.last_failure_message = None
                log_progress(
                    f"Step3 managed child completed judge_id={job.judge_id}, tested_model={job.tested_model}, "
                    f"error_type={job.error_type}, run_name={entry['run_name']}, success_count={job.successful_record_count}.",
                    live_console_path=live_console_path,
                )
                continue

            job.last_failure_kind = failure_kind
            job.last_failure_message = failure_message
            if job.retries_used < args.retry_limit:
                job.retries_used += 1
                job.version_index += 1
                job.status = "queued"
                queue.append(job)
                log_progress(
                    f"Step3 managed child scheduled retry judge_id={job.judge_id}, tested_model={job.tested_model}, "
                    f"error_type={job.error_type}, previous_run_name={entry['run_name']}, "
                    f"next_run_name={versioned_run_name(args.base_run_name, job.version_index)}, "
                    f"retry={job.retries_used}/{args.retry_limit}, reason={failure_kind}.",
                    live_console_path=live_console_path,
                )
            else:
                job.status = "waiting_user"
                log_progress(
                    f"Step3 managed child exhausted retries judge_id={job.judge_id}, tested_model={job.tested_model}, "
                    f"error_type={job.error_type}, run_name={entry['run_name']}, reason={failure_kind}. Waiting for user instruction.",
                    live_console_path=live_console_path,
                )

        running_entries = next_running_entries

        for job in jobs:
            if job.status == "running":
                refresh_job_progress(job, runtime_output_root)

        memory_snapshot = get_system_memory_snapshot()
        atomic_write_json(
            status_path,
            build_status_payload(
                base_run_name=args.base_run_name,
                jobs=jobs,
                running_entries=running_entries,
                queue_size=len(queue),
                memory_snapshot=memory_snapshot,
            ),
        )

        total_input_count = sum(job.total_input_count or 0 for job in jobs)
        successful_record_count = sum(job.successful_record_count for job in jobs)
        failed_record_count_latest_view = sum(job.failed_record_count_latest_view for job in jobs)
        waiting_user_count = sum(1 for job in jobs if job.status == "waiting_user")
        completed_count = sum(1 for job in jobs if job.status == "completed")
        log_progress(
            f"Step3 supervisor heartbeat base_run_name={args.base_run_name}, queued={len(queue)}, "
            f"running={len(running_entries)}, completed={completed_count}, waiting_user={waiting_user_count}, "
            f"request_progress={successful_record_count}/{total_input_count}, "
            f"failed_latest={failed_record_count_latest_view}, "
            f"memory={memory_snapshot['memory_load_percent']:.1f}% "
            f"(used={memory_snapshot['used_physical_gb']:.2f}GB, avail={memory_snapshot['available_physical_gb']:.2f}GB).",
            live_console_path=live_console_path,
        )

        if queue or running_entries:
            time.sleep(max(args.poll_interval_seconds, 5.0))

    waiting_user_count = sum(1 for job in jobs if job.status == "waiting_user")
    completed_count = sum(1 for job in jobs if job.status == "completed")
    log_progress(
        f"Step3 managed matrix run finished base_run_name={args.base_run_name}, "
        f"completed={completed_count}, waiting_user={waiting_user_count}.",
        live_console_path=live_console_path,
    )
    if waiting_user_count > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
