from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from _runner_common import (
    ERROR_TYPE_ORDER,
    MODEL_NAME_ORDER,
    STEP2_OUTPUT_ROOT,
    atomic_write_json,
    current_timestamp,
    default_error_type_model_config_path,
    default_error_type_model_root,
    ensure_directory,
    log_progress,
    read_json,
    set_process_log_path,
    slugify_name,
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
class ManagedJob:
    error_type: str
    model_name: str
    version_index: int = 1
    retries_used: int = 0
    status: str = "queued"
    active_run_name: str | None = None
    last_failure_kind: str | None = None
    last_failure_message: str | None = None
    total_prompt_count: int | None = None
    successful_record_count: int = 0
    failed_record_count_latest_view: int = 0
    last_input_index: int | None = None
    versions: list[dict[str, Any]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Supervise a matrix run with per-job retries, versioned reruns, "
            "memory heartbeats and per-process isolation."
        )
    )
    parser.add_argument("--base-run-name", required=True, help="Logical run family name. Versions become <base>_v1, <base>_v2, ...")
    parser.add_argument("--config", default=None, help="Optional shared config JSON for every child process.")
    parser.add_argument(
        "--config-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory containing <error_type>/<model_name>/api_config.json.",
    )
    parser.add_argument(
        "--error-types",
        default="all",
        help="Comma-separated error types, or `all`.",
    )
    parser.add_argument(
        "--model-names",
        default="all",
        help="Comma-separated model directory names, or `all`.",
    )
    parser.add_argument(
        "--runner-script",
        default=str(Path(__file__).resolve().parent / "run_error_type_batch.py"),
        help="Path to the single error_type x model_name runner.",
    )
    parser.add_argument(
        "--output-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory for step2 model matrix folders.",
    )
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--start-input-index", type=int, default=None)
    parser.add_argument("--end-input-index", type=int, default=None)
    parser.add_argument("--max-parallel", type=int, default=40)
    parser.add_argument("--poll-interval-seconds", type=float, default=30.0)
    parser.add_argument("--memory-threshold-percent", type=float, default=95.0)
    parser.add_argument("--retry-limit", type=int, default=3, help="Maximum reruns after the first failed attempt.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-rerun-success", action="store_true")
    return parser.parse_args()


def normalize_error_types(raw_value: str) -> list[str]:
    if raw_value.strip().lower() == "all":
        return ERROR_TYPE_ORDER
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in ERROR_TYPE_ORDER]
    if invalid:
        raise ValueError(f"Invalid error types: {invalid}")
    return requested


def normalize_model_names(raw_value: str) -> list[str]:
    if raw_value.strip().lower() == "all":
        return MODEL_NAME_ORDER
    requested = [token.strip() for token in raw_value.split(",") if token.strip()]
    invalid = [token for token in requested if token not in MODEL_NAME_ORDER]
    if invalid:
        raise ValueError(f"Invalid model names: {invalid}")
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


def build_child_command(
    *,
    runner_script: Path,
    output_root: Path,
    config_root: Path,
    error_type: str,
    model_name: str,
    run_name: str,
    live_log_path: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        str(runner_script),
        "--error-type",
        error_type,
        "--model-name",
        model_name,
        "--run-name",
        run_name,
        "--output-root",
        str(output_root),
        "--live-log",
        str(live_log_path),
    ]
    if args.config:
        command.extend(["--config", args.config])
    else:
        command.extend(["--config-root", str(config_root)])
    if args.max_requests is not None:
        command.extend(["--max-requests", str(args.max_requests)])
    if args.start_input_index is not None:
        command.extend(["--start-input-index", str(args.start_input_index)])
    if args.end_input_index is not None:
        command.extend(["--end-input-index", str(args.end_input_index)])
    if args.dry_run:
        command.append("--dry-run")
    if args.force_rerun_success:
        command.append("--force-rerun-success")
    return command


def clone_retry_state(previous_run_dir: Path, next_run_dir: Path) -> None:
    ensure_directory(next_run_dir)
    # 只复制续跑真正需要的结构化状态文件，避免覆盖旧版本，也避免把旧 stdout 混进新版本。
    for filename in ("responses.jsonl", "progress.json", "input_snapshot.json"):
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
    if not isinstance(payload, dict):
        return None
    return payload


def evaluate_run_outcome(run_dir: Path, return_code: int) -> tuple[bool, str, str, dict[str, Any]]:
    progress = read_progress_snapshot(run_dir)
    metrics = {
        "run_dir": str(run_dir),
        "total_prompt_count": None,
        "successful_record_count": 0,
        "failed_record_count_latest_view": 0,
        "last_input_index": None,
    }
    if progress is not None:
        metrics["total_prompt_count"] = progress.get("total_prompt_count")
        metrics["successful_record_count"] = int(progress.get("successful_record_count", 0) or 0)
        metrics["failed_record_count_latest_view"] = int(progress.get("failed_record_count_latest_view", 0) or 0)
        metrics["last_input_index"] = progress.get("last_input_index")
    if return_code != 0:
        return False, "child_process_nonzero", f"Child runner exited with return_code={return_code}.", metrics
    if progress is None:
        return False, "missing_progress", "Child runner finished but progress.json is missing or unreadable.", metrics
    total_prompt_count = metrics["total_prompt_count"]
    successful_record_count = metrics["successful_record_count"]
    failed_latest = metrics["failed_record_count_latest_view"]
    if total_prompt_count is None:
        return False, "missing_total_prompt_count", "progress.json is missing total_prompt_count.", metrics
    if successful_record_count == int(total_prompt_count) and failed_latest == 0:
        return True, "success", "All prompts completed successfully.", metrics
    return (
        False,
        "incomplete_or_request_error",
        (
            "The child run finished without covering every prompt successfully. "
            f"successful_record_count={successful_record_count}, total_prompt_count={total_prompt_count}, "
            f"failed_record_count_latest_view={failed_latest}."
        ),
        metrics,
    )


def build_status_payload(
    *,
    base_run_name: str,
    jobs: list[ManagedJob],
    running_entries: list[dict[str, Any]],
    queue_size: int,
    memory_snapshot: dict[str, float],
) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    for job in jobs:
        status_counts[job.status] = status_counts.get(job.status, 0) + 1
    total_prompt_count = sum(job.total_prompt_count or 0 for job in jobs)
    successful_record_count = sum(job.successful_record_count for job in jobs)
    failed_record_count_latest_view = sum(job.failed_record_count_latest_view for job in jobs)
    return {
        "base_run_name": base_run_name,
        "updated_at": current_timestamp(),
        "memory_snapshot": memory_snapshot,
        "job_status_counts": status_counts,
        "queue_size": queue_size,
        "running_job_count": len(running_entries),
        "total_prompt_count_sum": total_prompt_count,
        "successful_record_count_sum": successful_record_count,
        "failed_record_count_latest_view_sum": failed_record_count_latest_view,
        "jobs": [
            {
                "error_type": job.error_type,
                "model_name": job.model_name,
                "version_index": job.version_index,
                "retries_used": job.retries_used,
                "status": job.status,
                "active_run_name": job.active_run_name,
                "last_failure_kind": job.last_failure_kind,
                "last_failure_message": job.last_failure_message,
                "total_prompt_count": job.total_prompt_count,
                "successful_record_count": job.successful_record_count,
                "failed_record_count_latest_view": job.failed_record_count_latest_view,
                "last_input_index": job.last_input_index,
                "versions": job.versions,
            }
            for job in jobs
        ],
        "running_jobs": [
            {
                "error_type": entry["job"].error_type,
                "model_name": entry["job"].model_name,
                "pid": entry["process"].pid,
                "run_name": entry["run_name"],
                "version_index": entry["version_index"],
                "started_at": entry["started_at"],
            }
            for entry in running_entries
        ],
    }


def refresh_job_progress(job: ManagedJob, output_root: Path) -> None:
    run_name = job.active_run_name or versioned_run_name(job.active_run_name or "", job.version_index)
    run_dir = default_error_type_model_root(job.error_type, job.model_name, output_root) / "runs" / run_name
    progress = read_progress_snapshot(run_dir)
    if progress is None:
        return
    job.total_prompt_count = int(progress.get("total_prompt_count", job.total_prompt_count or 0) or 0)
    job.successful_record_count = int(progress.get("successful_record_count", job.successful_record_count) or 0)
    job.failed_record_count_latest_view = int(
        progress.get("failed_record_count_latest_view", job.failed_record_count_latest_view) or 0
    )
    last_input_index = progress.get("last_input_index")
    job.last_input_index = int(last_input_index) if isinstance(last_input_index, int) else job.last_input_index


def launch_job(
    *,
    job: ManagedJob,
    runner_script: Path,
    output_root: Path,
    config_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    model_root = default_error_type_model_root(job.error_type, job.model_name, output_root)
    ensure_directory(model_root / "live_logs")
    ensure_directory(model_root / "runs")

    run_name = versioned_run_name(args.base_run_name, job.version_index)
    run_dir = model_root / "runs" / run_name
    if job.version_index > 1:
        previous_run_name = versioned_run_name(args.base_run_name, job.version_index - 1)
        previous_run_dir = model_root / "runs" / previous_run_name
        clone_retry_state(previous_run_dir, run_dir)
    else:
        ensure_directory(run_dir)

    live_log_path = model_root / "live_logs" / f"{run_name}.log"
    stdout_path = run_dir / "runner_stdout.log"
    command = build_child_command(
        runner_script=runner_script,
        output_root=output_root,
        config_root=config_root,
        error_type=job.error_type,
        model_name=job.model_name,
        run_name=run_name,
        live_log_path=live_log_path,
        args=args,
    )

    stdout_handle = stdout_path.open("a", encoding="utf-8")
    process = subprocess.Popen(  # noqa: S603
        command,
        cwd=str(Path(__file__).resolve().parents[2]),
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
        }
    )
    log_progress(
        f"Started managed child error_type={job.error_type}, model_name={job.model_name}, "
        f"run_name={run_name}, version_index={job.version_index}, pid={process.pid}."
    )
    return {
        "job": job,
        "process": process,
        "stdout_handle": stdout_handle,
        "started_at": current_timestamp(),
        "run_name": run_name,
        "version_index": job.version_index,
    }


def maybe_launch_jobs(
    *,
    queue: list[ManagedJob],
    running_entries: list[dict[str, Any]],
    runner_script: Path,
    output_root: Path,
    config_root: Path,
    args: argparse.Namespace,
) -> None:
    max_parallel = max(args.max_parallel, 1)
    while queue and len(running_entries) < max_parallel:
        memory_snapshot = get_system_memory_snapshot()
        memory_load = memory_snapshot["memory_load_percent"]
        if memory_load >= args.memory_threshold_percent and running_entries:
            log_progress(
                f"Launch paused because system memory reached {memory_load:.1f}% "
                f"(threshold={args.memory_threshold_percent:.1f}%)."
            )
            break
        job = queue.pop(0)
        running_entries.append(
            launch_job(
                job=job,
                runner_script=runner_script,
                output_root=output_root,
                config_root=config_root,
                args=args,
            )
        )


def main() -> None:
    args = parse_args()
    error_types = normalize_error_types(args.error_types)
    model_names = normalize_model_names(args.model_names)
    runner_script = Path(args.runner_script).resolve()
    output_root = Path(args.output_root).resolve()
    config_root = Path(args.config_root).resolve()

    supervisor_root = output_root / "_launcher_logs" / slugify_name(args.base_run_name)
    ensure_directory(supervisor_root)
    set_process_log_path(supervisor_root / "matrix_supervisor.log")
    status_path = supervisor_root / "matrix_status.json"

    jobs: list[ManagedJob] = [
        ManagedJob(error_type=error_type, model_name=model_name)
        for error_type in error_types
        for model_name in model_names
    ]
    queue: list[ManagedJob] = list(jobs)
    running_entries: list[dict[str, Any]] = []

    log_progress(
        f"Managed matrix run starting base_run_name={args.base_run_name}, job_count={len(jobs)}, "
        f"max_parallel={args.max_parallel}, retry_limit={args.retry_limit}, "
        f"memory_threshold_percent={args.memory_threshold_percent:.1f}."
    )
    if not args.dry_run:
        estimated_messages = "Estimated wall time is roughly 14-18 hours based on the recent 40-process smoke averages."
        log_progress(estimated_messages)

    while queue or running_entries:
        maybe_launch_jobs(
            queue=queue,
            running_entries=running_entries,
            runner_script=runner_script,
            output_root=output_root,
            config_root=config_root,
            args=args,
        )

        next_running_entries: list[dict[str, Any]] = []
        for entry in running_entries:
            job = entry["job"]
            process = entry["process"]
            return_code = process.poll()
            if return_code is None:
                refresh_job_progress(job, output_root)
                next_running_entries.append(entry)
                continue

            stdout_handle = entry["stdout_handle"]
            assert hasattr(stdout_handle, "close")
            stdout_handle.close()

            refresh_job_progress(job, output_root)
            run_dir = default_error_type_model_root(job.error_type, job.model_name, output_root) / "runs" / entry["run_name"]
            success, failure_kind, failure_message, metrics = evaluate_run_outcome(run_dir, return_code)
            job.total_prompt_count = int(metrics["total_prompt_count"] or job.total_prompt_count or 0)
            job.successful_record_count = int(metrics["successful_record_count"])
            job.failed_record_count_latest_view = int(metrics["failed_record_count_latest_view"])
            last_input_index = metrics["last_input_index"]
            job.last_input_index = int(last_input_index) if isinstance(last_input_index, int) else job.last_input_index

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
                    f"Managed child completed error_type={job.error_type}, model_name={job.model_name}, "
                    f"run_name={entry['run_name']}, success_count={job.successful_record_count}."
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
                    f"Managed child scheduled retry error_type={job.error_type}, model_name={job.model_name}, "
                    f"previous_run_name={entry['run_name']}, next_run_name={versioned_run_name(args.base_run_name, job.version_index)}, "
                    f"retry={job.retries_used}/{args.retry_limit}, reason={failure_kind}."
                )
            else:
                job.status = "waiting_user"
                log_progress(
                    f"Managed child exhausted retries error_type={job.error_type}, model_name={job.model_name}, "
                    f"run_name={entry['run_name']}, reason={failure_kind}. Waiting for user instruction."
                )

        running_entries = next_running_entries

        memory_snapshot = get_system_memory_snapshot()
        for job in jobs:
            if job.status == "running":
                refresh_job_progress(job, output_root)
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
        total_prompt_count = sum(job.total_prompt_count or 0 for job in jobs)
        successful_record_count = sum(job.successful_record_count for job in jobs)
        failed_record_count_latest_view = sum(job.failed_record_count_latest_view for job in jobs)
        waiting_user_count = sum(1 for job in jobs if job.status == "waiting_user")
        completed_count = sum(1 for job in jobs if job.status == "completed")
        log_progress(
            f"Supervisor heartbeat base_run_name={args.base_run_name}, queued={len(queue)}, "
            f"running={len(running_entries)}, completed={completed_count}, waiting_user={waiting_user_count}, "
            f"request_progress={successful_record_count}/{total_prompt_count}, "
            f"failed_latest={failed_record_count_latest_view}, "
            f"memory={memory_snapshot['memory_load_percent']:.1f}% "
            f"(used={memory_snapshot['used_physical_gb']:.2f}GB, avail={memory_snapshot['available_physical_gb']:.2f}GB)."
        )

        if queue or running_entries:
            time.sleep(max(args.poll_interval_seconds, 5.0))

    waiting_user_count = sum(1 for job in jobs if job.status == "waiting_user")
    completed_count = sum(1 for job in jobs if job.status == "completed")
    log_progress(
        f"Managed matrix run finished base_run_name={args.base_run_name}, completed={completed_count}, "
        f"waiting_user={waiting_user_count}."
    )
    if waiting_user_count > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
