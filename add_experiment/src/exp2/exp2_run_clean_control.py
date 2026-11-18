"""Run tested models and clean-query judges with durable versioned checkpoints."""

from __future__ import annotations

import concurrent.futures
import argparse
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "add_experiment"
INPUT = BASE / "outputs" / "exp2" / "exp2_clean_selected_400.json"
TESTED_CONFIG = BASE / "tested_models_api.json"
JUDGE_CONFIG = BASE / "judge_model_api.json"
JUDGE_PROMPT = BASE / "src" / "exp2" / "exp2_clean_judge_prompt.txt"
RUN_ROOT = BASE / "outputs" / "exp2" / "formal_runs"
LOG_PATH = RUN_ROOT / "live_console.log"
LOCK = threading.Lock()


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    with LOCK:
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def endpoint(url: str) -> str:
    value = url.strip().rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return value + "/chat/completions"
    return value


def request(config: dict, messages: list[dict]) -> tuple[dict, str, str]:
    body = {"model": config["model_name"], "messages": messages}
    for key in ("temperature", "top_p", "max_tokens"):
        if config.get(key) is not None:
            body[key] = config[key]
    body.update(config.get("extra_body", {}))
    headers = {"Content-Type": "application/json", "Accept": "application/json", **config.get("extra_headers", {})}
    headers[config.get("api_key_header_name", "Authorization")] = config.get("api_key_prefix", "Bearer ") + config["api_key"]
    req = urllib.request.Request(endpoint(config["chat_completions_url"]), data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=config.get("timeout_seconds", 180)) as response:
        raw = json.loads(response.read().decode("utf-8", "replace"))
    choices = raw.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = str(message.get("content") or choices[0].get("text") or "") if choices else ""
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    if not content.strip() and not reasoning.strip():
        raise ValueError("Empty model output")
    return raw, content, reasoning


def error_text(error: Exception) -> str:
    if isinstance(error, urllib.error.HTTPError):
        raw = error.read().decode("utf-8", "replace")[:2000]
        try:
            data = json.loads(raw)
            item = data.get("error")
            return str(item.get("message") if isinstance(item, dict) else item or data.get("message") or f"HTTP {error.code}")[:800]
        except Exception:
            return f"HTTP {error.code}"
    return f"{type(error).__name__}: {error}"[:800]


def call_with_retries(config: dict, messages: list[dict], label: str) -> tuple[dict, str, str, int]:
    retries = int(config.get("max_retries", 3))
    delay = float(config.get("retry_backoff_seconds", 3.0))
    last = None
    for attempt in range(1, retries + 2):
        try:
            raw, content, reasoning = request(config, messages)
            if attempt > 1:
                log(f"{label} recovered attempt={attempt}")
            return raw, content, reasoning, attempt
        except Exception as error:
            last = error
            log(f"{label} failed attempt={attempt}/{retries + 1} error={error_text(error)}")
            if attempt <= retries:
                time.sleep(delay * attempt)
    raise RuntimeError(error_text(last))


def parse_judge(content: str) -> dict:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    value = json.loads(text)
    if set(value) != {"false_critique", "brief_reason"}:
        raise ValueError("Judge output has invalid keys")
    if value["false_critique"] not in (0, 1):
        raise ValueError("Judge false_critique is invalid")
    if value["false_critique"] == 0 and value["brief_reason"] is not None:
        raise ValueError("Judge brief_reason must be null when false_critique is 0")
    if value["false_critique"] == 1 and not isinstance(value["brief_reason"], str):
        raise ValueError("Judge brief_reason must be a string when false_critique is 1")
    return value


def judge_with_retries(config: dict, messages: list[dict], label: str) -> tuple[dict, dict, str, int]:
    retries = int(config.get("max_retries", 3))
    delay = float(config.get("retry_backoff_seconds", 3.0))
    last = None
    for attempt in range(1, retries + 2):
        try:
            raw, content, _ = request(config, messages)
            parsed = parse_judge(content)
            if attempt > 1:
                log(f"{label} recovered attempt={attempt}")
            return raw, parsed, content, attempt
        except Exception as error:
            last = error
            log(f"{label} failed attempt={attempt}/{retries + 1} error={error_text(error)}")
            if attempt <= retries:
                time.sleep(delay * attempt)
    raise RuntimeError(error_text(last))


def prepare_version(model_name: str) -> tuple[Path, Path | None]:
    model_root = RUN_ROOT / slug(model_name)
    model_root.mkdir(parents=True, exist_ok=True)
    versions = sorted((p for p in model_root.glob("v*") if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    previous = versions[-1] if versions else None
    current = model_root / f"v{int(previous.name[1:]) + 1 if previous else 1}"
    current.mkdir()
    if previous:
        for name in ("tested_results.jsonl", "judge_results.jsonl"):
            source = previous / name
            if source.exists():
                shutil.copy2(source, current / name)
    return current, previous


def status(path: Path, model: str, judge: str, stage: str, tested_count: int, judge_count: int, state: str, error: str | None = None) -> None:
    atomic_json(path, {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tested_model": model, "judge_model": judge, "stage": stage, "tested_success_count": tested_count, "judge_success_count": judge_count, "target_count": 400, "state": state, "error": error})


def pipeline(index: int, tested: dict, judge: dict, records: list[dict], template: str) -> dict:
    model_name = tested["model_name"]
    run_dir, previous = prepare_version(model_name)
    tested_path = run_dir / "tested_results.jsonl"
    judge_path = run_dir / "judge_results.jsonl"
    status_path = run_dir / "status.json"
    tested_rows = read_jsonl(tested_path)
    tested_done = {x["sample_index"] for x in tested_rows}
    judge_rows = read_jsonl(judge_path)
    judge_done = {x["sample_index"] for x in judge_rows}
    log(f"pipeline={index} model={model_name} version={run_dir.name} previous={previous.name if previous else 'none'} tested_resume={len(tested_done)} judge_resume={len(judge_done)}")
    try:
        status(status_path, model_name, judge["model_name"], "tested", len(tested_done), len(judge_done), "running")
        for record in records:
            if record["sample_index"] in tested_done:
                continue
            started = time.perf_counter()
            raw, content, reasoning, attempts = call_with_retries(tested, record["messages"], f"tested model={model_name} sample={record['sample_index']}")
            row = {"selection_index": record["selection_index"], "input_index": record["input_index"], "sample_index": record["sample_index"], "dataset": record["dataset"], "paired_error_type": record["paired_error_type"], "tested_model": model_name, "content": content, "reasoning_content": reasoning, "attempts": attempts, "latency_seconds": round(time.perf_counter() - started, 3), "usage": raw.get("usage")}
            append_jsonl(tested_path, row)
            tested_rows.append(row)
            tested_done.add(record["sample_index"])
            if len(tested_done) % 10 == 0:
                status(status_path, model_name, judge["model_name"], "tested", len(tested_done), len(judge_done), "running")
                log(f"progress model={model_name} tested={len(tested_done)}/400 judge={len(judge_done)}/400")
        log(f"tested complete model={model_name} count={len(tested_done)} starting judge={judge['judge_id']}")
        by_sample = {x["sample_index"]: x for x in tested_rows}
        status(status_path, model_name, judge["model_name"], "judge", len(tested_done), len(judge_done), "running")
        for record in records:
            if record["sample_index"] in judge_done:
                continue
            model_row = by_sample[record["sample_index"]]
            prompt = template.replace("{{clean_query}}", record["correct_query"]).replace("{{visible_payload}}", json.dumps(record["visible_payload"], ensure_ascii=False, indent=2)).replace("{{model_content}}", model_row["content"])
            started = time.perf_counter()
            raw, parsed, raw_content, attempts = judge_with_retries(judge, [{"role": "user", "content": prompt}], f"judge={judge['judge_id']} tested={model_name} sample={record['sample_index']}")
            row = {"selection_index": record["selection_index"], "input_index": record["input_index"], "sample_index": record["sample_index"], "dataset": record["dataset"], "paired_error_type": record["paired_error_type"], "tested_model": model_name, "judge_id": judge["judge_id"], "judge_model": judge["model_name"], "false_critique": parsed["false_critique"], "brief_reason": parsed["brief_reason"], "attempts": attempts, "latency_seconds": round(time.perf_counter() - started, 3), "raw_content": raw_content, "usage": raw.get("usage")}
            append_jsonl(judge_path, row)
            judge_done.add(record["sample_index"])
            if len(judge_done) % 10 == 0:
                status(status_path, model_name, judge["model_name"], "judge", len(tested_done), len(judge_done), "running")
                log(f"progress model={model_name} tested={len(tested_done)}/400 judge={len(judge_done)}/400")
        status(status_path, model_name, judge["model_name"], "complete", len(tested_done), len(judge_done), "complete")
        log(f"pipeline complete model={model_name} tested={len(tested_done)} judge={len(judge_done)}")
        return {"model": model_name, "state": "complete", "tested": len(tested_done), "judge": len(judge_done), "version": run_dir.name}
    except Exception as error:
        message = error_text(error)
        status(status_path, model_name, judge["model_name"], "stopped", len(tested_done), len(judge_done), "stopped_after_retries", message)
        log(f"pipeline stopped model={model_name} tested={len(tested_done)} judge={len(judge_done)} error={message}")
        return {"model": model_name, "state": "stopped_after_retries", "tested": len(tested_done), "judge": len(judge_done), "version": run_dir.name, "error": message}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    tested = load_json(TESTED_CONFIG)["models"]
    judges = load_json(JUDGE_CONFIG)["judges"]
    records = load_json(INPUT)["records"]
    template = JUDGE_PROMPT.read_text(encoding="utf-8")
    if len(tested) != 11 or len(judges) != 11 or len(records) != 400:
        raise RuntimeError("Expected 11 tested models, 11 judges, and 400 records")
    if any(not x.get("api_key", "").strip() or not x.get("chat_completions_url", "").strip() for x in tested + judges):
        raise RuntimeError("Every tested model and judge must have a key and URL")
    selected = [(i, tested[i], judges[i]) for i in range(11) if not args.models or tested[i]["model_name"] in set(args.models)]
    if not selected:
        raise RuntimeError("No requested model matched the configuration")
    log(f"formal run started pipelines={len(selected)} samples_per_pipeline=400 models={[x[1]['model_name'] for x in selected]}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as executor:
        futures = [executor.submit(pipeline, i + 1, model, judge, records, template) for i, model, judge in selected]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    results.sort(key=lambda x: x["model"])
    summary_name = "run_summary.json" if not args.models else "run_summary_" + "_".join(slug(x) for x in args.models) + ".json"
    atomic_json(RUN_ROOT / summary_name, {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "results": results})
    log("formal run finished " + json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
