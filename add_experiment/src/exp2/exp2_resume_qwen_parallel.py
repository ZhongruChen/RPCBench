"""Resume the two Qwen clean-control runs across additional API workers."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import time
from pathlib import Path

from exp2_run_clean_control import BASE, INPUT, RUN_ROOT, TESTED_CONFIG, atomic_json, call_with_retries, load_json, log, read_jsonl, slug


PARALLEL_CONFIG = BASE / "qwen_parallel_api.json"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_worker(model: str, worker_id: str, config: dict, records: list[dict], path: Path) -> dict:
    rows = read_jsonl(path)
    done = {x["sample_index"] for x in rows}
    try:
        for record in records:
            if record["sample_index"] in done:
                continue
            started = time.perf_counter()
            raw, content, reasoning, attempts = call_with_retries(config, record["messages"], f"parallel model={model} worker={worker_id} sample={record['sample_index']}")
            row = {"selection_index": record["selection_index"], "input_index": record["input_index"], "sample_index": record["sample_index"], "dataset": record["dataset"], "paired_error_type": record["paired_error_type"], "tested_model": model, "content": content, "reasoning_content": reasoning, "attempts": attempts, "latency_seconds": round(time.perf_counter() - started, 3), "usage": raw.get("usage"), "parallel_worker_id": worker_id}
            rows.append(row)
            write_jsonl(path, rows)
            done.add(record["sample_index"])
        return {"worker_id": worker_id, "state": "complete", "count": len(done)}
    except Exception as error:
        return {"worker_id": worker_id, "state": "stopped_after_retries", "count": len(done), "error": str(error)[:800]}


def run_group(group: dict, primary: dict, records: list[dict]) -> dict:
    model = group["model_name"]
    model_root = RUN_ROOT / slug(model)
    versions = sorted((p for p in model_root.glob("v*") if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    previous = versions[-1]
    current = model_root / f"v{int(previous.name[1:]) + 1}"
    current.mkdir()
    prior_path = previous / "tested_results.jsonl"
    prior_rows = read_jsonl(prior_path)
    shutil.copy2(prior_path, current / "tested_results_prior.jsonl")
    done = {x["sample_index"] for x in prior_rows}
    missing = [x for x in records if x["sample_index"] not in done]
    worker_configs = [("worker_1", primary)]
    for item in group["additional_workers"]:
        config = dict(primary)
        config["chat_completions_url"] = item["chat_completions_url"]
        config["api_key"] = item["api_key"]
        worker_configs.append((item["worker_id"], config))
    assignments = {worker_id: missing[i::len(worker_configs)] for i, (worker_id, _) in enumerate(worker_configs)}
    atomic_json(current / "assignment_manifest.json", {"model": model, "version": current.name, "previous_version": previous.name, "prior_count": len(prior_rows), "missing_count": len(missing), "assignments": {k: [x["sample_index"] for x in v] for k, v in assignments.items()}})
    atomic_json(current / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tested_model": model, "stage": "parallel_tested", "tested_success_count": len(prior_rows), "judge_success_count": 0, "target_count": 400, "state": "running", "error": None})
    log(f"parallel group started model={model} version={current.name} prior={len(prior_rows)} missing={len(missing)} workers=10")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(run_worker, model, worker_id, config, assignments[worker_id], current / f"{worker_id}.jsonl") for worker_id, config in worker_configs]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    merged = list(prior_rows)
    for worker_id, _ in worker_configs:
        merged.extend(read_jsonl(current / f"{worker_id}.jsonl"))
    unique = {x["sample_index"]: x for x in merged}
    merged = sorted(unique.values(), key=lambda x: x["selection_index"])
    write_jsonl(current / "tested_results.jsonl", merged)
    complete = len(merged) == 400 and all(x["state"] == "complete" for x in results)
    state = "clean_complete_pending_judge" if complete else "stopped_after_retries"
    errors = [x for x in results if x["state"] != "complete"]
    atomic_json(current / "worker_summary.json", {"model": model, "results": sorted(results, key=lambda x: x["worker_id"])})
    atomic_json(current / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tested_model": model, "stage": "tested" if complete else "stopped", "tested_success_count": len(merged), "judge_success_count": 0, "target_count": 400, "state": state, "error": errors or None})
    log(f"parallel group finished model={model} version={current.name} tested={len(merged)} state={state}")
    return {"model": model, "version": current.name, "tested": len(merged), "state": state, "errors": errors}


def main() -> None:
    records = load_json(INPUT)["records"]
    primary = {x["model_name"]: x for x in load_json(TESTED_CONFIG)["models"]}
    groups = load_json(PARALLEL_CONFIG)["groups"]
    if any(len(x["additional_workers"]) != 9 or any(not w["api_key"].strip() for w in x["additional_workers"]) for x in groups):
        raise RuntimeError("Every group requires nine filled additional workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda g: run_group(g, primary[g["model_name"]], records), groups))
    atomic_json(RUN_ROOT / "qwen_parallel_summary.json", {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "results": results})


if __name__ == "__main__":
    main()
