from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from _runner_common import (
    ERROR_TYPE_ORDER,
    MODEL_NAME_ORDER,
    STEP2_OUTPUT_ROOT,
    atomic_write_json,
    default_error_type_model_config_path,
    default_error_type_model_root,
    ensure_directory,
    log_progress,
    set_process_log_path,
    slugify_name,
)


@dataclass
class MatrixJob:
    error_type: str
    model_name: str
    command: list[str]
    output_dir: Path
    stdout_path: Path
    live_log_path: Path
    config_path: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch one child runner per error_type x model_name pair for parallel execution."
    )
    parser.add_argument("--config", default=None, help="Optional shared config JSON for every child process.")
    parser.add_argument(
        "--config-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory containing <error_type>/<model_name>/api_config.json.",
    )
    parser.add_argument("--run-name", required=True, help="Logical run name used by every child process.")
    parser.add_argument(
        "--error-types",
        default="all",
        help="Comma-separated error types, or `all` for every error type.",
    )
    parser.add_argument(
        "--model-names",
        default="all",
        help="Comma-separated model folder names, or `all` for every selected model.",
    )
    parser.add_argument(
        "--runner-script",
        default=str(Path(__file__).resolve().parent / "run_error_type_batch.py"),
        help="Path to the single error_type x model_name runner script.",
    )
    parser.add_argument(
        "--output-root",
        default=str(STEP2_OUTPUT_ROOT),
        help="Root directory for step2 model matrix folders.",
    )
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--start-input-index", type=int, default=None)
    parser.add_argument("--end-input-index", type=int, default=None)
    parser.add_argument("--max-parallel", type=int, default=None, help="Optional process cap. Default launches all.")
    parser.add_argument("--poll-interval-seconds", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-rerun-success", action="store_true")
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Only print child commands. Do not start processes.",
    )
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


def build_status_payload(
    *,
    run_name: str,
    total_jobs: int,
    queued_jobs: list[MatrixJob],
    running_jobs: list[dict[str, object]],
    completed_jobs: list[dict[str, object]],
    failed_jobs: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "run_name": run_name,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_job_count": total_jobs,
        "queued_job_count": len(queued_jobs),
        "running_job_count": len(running_jobs),
        "completed_job_count": len(completed_jobs),
        "failed_job_count": len(failed_jobs),
        "queued_jobs": [
            {"error_type": job.error_type, "model_name": job.model_name}
            for job in queued_jobs
        ],
        "running_jobs": [
            {
                "error_type": str(item["error_type"]),
                "model_name": str(item["model_name"]),
                "pid": int(item["pid"]),
                "started_at": str(item["started_at"]),
            }
            for item in running_jobs
        ],
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
    }


def main() -> None:
    args = parse_args()
    error_types = normalize_error_types(args.error_types)
    model_names = normalize_model_names(args.model_names)
    runner_script = Path(args.runner_script).resolve()
    output_root = Path(args.output_root).resolve()
    config_root = Path(args.config_root).resolve()

    launcher_root = output_root / "_launcher_logs" / slugify_name(args.run_name)
    ensure_directory(launcher_root)
    set_process_log_path(launcher_root / "matrix_launcher.log")
    status_path = launcher_root / "matrix_status.json"

    jobs: list[MatrixJob] = []
    for error_type in error_types:
        for model_name in model_names:
            model_root = default_error_type_model_root(error_type, model_name, output_root)
            run_output_dir = model_root / "runs" / args.run_name
            ensure_directory(model_root / "live_logs")
            ensure_directory(model_root / "runs")
            live_log_path = model_root / "live_logs" / f"{slugify_name(args.run_name)}.log"
            stdout_path = run_output_dir / "runner_stdout.log"
            config_path = None if args.config else default_error_type_model_config_path(error_type, model_name, config_root)

            command = [
                sys.executable,
                "-u",
                str(runner_script),
                "--error-type",
                error_type,
                "--model-name",
                model_name,
                "--run-name",
                args.run_name,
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

            jobs.append(
                MatrixJob(
                    error_type=error_type,
                    model_name=model_name,
                    command=command,
                    output_dir=run_output_dir,
                    stdout_path=stdout_path,
                    live_log_path=live_log_path,
                    config_path=config_path,
                )
            )

    for job in jobs:
        log_progress("Launch command: " + " ".join(job.command))

    atomic_write_json(
        status_path,
        build_status_payload(
            run_name=args.run_name,
            total_jobs=len(jobs),
            queued_jobs=jobs,
            running_jobs=[],
            completed_jobs=[],
            failed_jobs=[],
        ),
    )

    if args.print_only:
        log_progress("Print-only mode enabled. No child processes were started.")
        return

    queue: list[MatrixJob] = list(jobs)
    running: list[dict[str, object]] = []
    completed: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    max_parallel = args.max_parallel if args.max_parallel and args.max_parallel > 0 else None

    while queue or running:
        while queue and (max_parallel is None or len(running) < max_parallel):
            job = queue.pop(0)
            ensure_directory(job.output_dir)
            stdout_handle = job.stdout_path.open("a", encoding="utf-8")
            process = subprocess.Popen(  # noqa: S603
                job.command,
                cwd=str(Path(__file__).resolve().parents[2]),
                stdout=stdout_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            running.append(
                {
                    "error_type": job.error_type,
                    "model_name": job.model_name,
                    "pid": process.pid,
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "process": process,
                    "stdout_handle": stdout_handle,
                }
            )
            log_progress(
                f"Started child runner error_type={job.error_type}, model_name={job.model_name}, pid={process.pid}."
            )

        next_running: list[dict[str, object]] = []
        for item in running:
            process = item["process"]
            assert isinstance(process, subprocess.Popen)
            return_code = process.poll()
            if return_code is None:
                next_running.append(item)
                continue

            stdout_handle = item["stdout_handle"]
            assert hasattr(stdout_handle, "close")
            stdout_handle.close()

            result = {
                "error_type": str(item["error_type"]),
                "model_name": str(item["model_name"]),
                "pid": int(item["pid"]),
                "started_at": str(item["started_at"]),
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "return_code": int(return_code),
            }
            completed.append(result)
            log_progress(
                f"Child runner finished error_type={result['error_type']}, model_name={result['model_name']}, "
                f"pid={result['pid']}, return_code={return_code}."
            )
            if return_code != 0:
                failed.append(result)

        running = next_running
        atomic_write_json(
            status_path,
            build_status_payload(
                run_name=args.run_name,
                total_jobs=len(jobs),
                queued_jobs=queue,
                running_jobs=running,
                completed_jobs=completed,
                failed_jobs=failed,
            ),
        )

        if queue or running:
            log_progress(
                f"Matrix heartbeat run_name={args.run_name}, queued={len(queue)}, "
                f"running={len(running)}, completed={len(completed)}, failed={len(failed)}."
            )
            time.sleep(max(args.poll_interval_seconds, 0.5))

    if failed:
        raise SystemExit(f"Some child runners failed: {failed}")


if __name__ == "__main__":
    main()
