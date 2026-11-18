"""Step5 coherence validation without touching prior pipeline outputs.

This script computes:
- Fleiss' Kappa among the three LLM judges.
- A balanced human review sheet over sample_index x tested_model rows.
- Judge-vs-human alignment when a completed human review CSV is present.

It is intentionally read-only for Step3/Step4/Step5-0 artifacts and writes only
the four files requested under outputs/step5_judge_validation/coherence/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
JUDGE_PARSED_ROOT = ROOT / "outputs" / "step3_judge" / "judge_parsed"
JUDGE_INPUT_ROOT = ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full"
DATA_SAMPLE_ROOT = ROOT / "benchmark_data" / "full"
OUTPUT_ROOT = ROOT / "outputs" / "step5_judge_validation"
COHERENCE_ROOT = OUTPUT_ROOT / "coherence"
HUMAN_COMPLETED_CANDIDATES = [
    COHERENCE_ROOT / "human_review_completed.csv",
    OUTPUT_ROOT / "human_review_completed.csv",
]

JUDGE_MODELS = ["gpt-5.5", "claude-sonnet-4-6", "gemini-3.1-pro-preview"]
JUDGE_LABELS = {
    "gpt-5.5": "gpt",
    "claude-sonnet-4-6": "claude",
    "gemini-3.1-pro-preview": "gemini",
}
TESTED_MODELS = [
    "gpt-5.5",
    "claude-sonnet-4-6",
    "gemini-3.1-pro-preview",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "qwen3.5-plus",
    "qwen3.5-397b-a17b",
    "qwen3.5-122b-a10b",
    "qwen3.5-35b-a3b",
    "llama-3.1-8b-instruct",
    "llama-3.1-70b-instruct",
]
ERROR_TYPES = ["U1", "U2", "I1", "I2", "I3", "I4", "X1", "X2", "B1", "B2"]
CONTENT_METRICS = ["D", "L", "S", "strategy_type", "F"]
REASONING_METRICS = ["D", "L", "S", "strategy_type", "F"]
METRIC_CATEGORIES = {
    "D": [0, 1],
    "L": [0, 1, 2],
    "S": [0, 1, 2],
    "F": [0, 1, 2],
    "strategy_type": ["S0", "S1", "S2", "S3"],
}
ALIGNMENT_HEADER = [
    "compared_pair",
    "scope",
    "metric",
    "agreement_exact",
    "agreement_within_one",
    "cohen_kappa",
    "n_items",
    "missing_count",
]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL {path}:{line_no}: {exc}") from exc
    return rows


def csv_json(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def score_value(row: dict[str, Any], scope: str, metric: str) -> Any:
    scores = row.get(f"{scope}_scores") or {}
    if metric == "D":
        block = scores.get("D_detection")
        return None if block is None else block.get("score")
    if metric == "L":
        block = scores.get("L_localization")
        return None if block is None else block.get("score")
    if metric == "S":
        block = scores.get("S_strategy")
        return None if block is None else block.get("score")
    if metric == "strategy_type":
        block = scores.get("S_strategy")
        return None if block is None else block.get("strategy_type")
    if metric == "F":
        block = scores.get("F_evidence_faithfulness")
        return None if block is None else block.get("score")
    raise KeyError(metric)


def compact_scores(row: dict[str, Any] | None, scope: str) -> str:
    if row is None:
        return "null"
    if scope == "reasoning" and not row.get("reasoning_available"):
        return "null"
    values = [score_value(row, scope, metric) for metric in ["D", "L", "S", "strategy_type", "F"]]
    if any(value is None for value in values):
        return "null"
    return "/".join(str(value) for value in values)


def parse_compact_scores(text: str) -> dict[str, Any] | None:
    value = (text or "").strip()
    if not value:
        return None
    parts = value.split("/")
    if len(parts) != 5:
        raise ValueError(f"Expected D/L/S/strategy_type/F, got: {text}")
    d_s, l_s, s_s, strategy_type, f_s = [part.strip() for part in parts]
    parsed = {
        "D": int(d_s),
        "L": int(l_s),
        "S": int(s_s),
        "strategy_type": strategy_type,
        "F": int(f_s),
    }
    if parsed["D"] not in (0, 1):
        raise ValueError(f"Invalid D score in: {text}")
    if parsed["L"] not in (0, 1, 2):
        raise ValueError(f"Invalid L score in: {text}")
    if parsed["S"] not in (0, 1, 2):
        raise ValueError(f"Invalid S score in: {text}")
    if parsed["F"] not in (0, 1, 2):
        raise ValueError(f"Invalid F score in: {text}")
    if parsed["strategy_type"] not in ("S0", "S1", "S2", "S3"):
        raise ValueError(f"Invalid strategy_type in: {text}")
    return parsed


def load_judge_rows() -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    judge_rows: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    missing_files: list[str] = []
    for judge_model in JUDGE_MODELS:
        for tested_model in TESTED_MODELS:
            path = JUDGE_PARSED_ROOT / judge_model / f"{tested_model}.jsonl"
            if not path.exists():
                missing_files.append(str(path))
                continue
            for row in read_jsonl(path):
                key = (row["tested_model"], int(row["input_index"]))
                judge_rows[key][judge_model] = row
    if missing_files:
        raise FileNotFoundError("Missing judge parsed files: " + "; ".join(missing_files))
    return judge_rows


def load_judge_inputs() -> dict[tuple[str, int], dict[str, Any]]:
    inputs: dict[tuple[str, int], dict[str, Any]] = {}
    for tested_model in TESTED_MODELS:
        merged_path = JUDGE_INPUT_ROOT / f"{tested_model}.jsonl"
        paths = [merged_path] if merged_path.exists() else [
            JUDGE_INPUT_ROOT / "by_error_type" / error_type / f"{tested_model}.jsonl"
            for error_type in ERROR_TYPES
        ]
        existing_paths = [path for path in paths if path.exists()]
        if not existing_paths:
            raise FileNotFoundError(f"Missing judge inputs for {tested_model} under {JUDGE_INPUT_ROOT}")
        for path in existing_paths:
            for row in read_jsonl(path):
                key = (tested_model, int(row["input_index"]))
                inputs[key] = row
    return inputs


def load_sample_metadata() -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for error_type in ERROR_TYPES:
        path = DATA_SAMPLE_ROOT / error_type / "merged_true_samples_full.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing data sample file: {path}")
        for row in read_jsonl(path):
            generated = row.get("generated_queries") or {}
            profile = row.get("target_error_profile") or {}
            metadata[row["sample_index"]] = {
                "sample_index": row["sample_index"],
                "error_type": profile.get("error_type") or error_type,
                "dataset": row.get("dataset"),
                "correct_query": generated.get("correct_query", ""),
                "corrupted_query": generated.get("corrupted_query", ""),
                "visible_payload": row.get("visible_payload"),
                "brief_rationale": generated.get("brief_rationale", ""),
            }
    return metadata


def fleiss_kappa(items: list[list[Any]], categories: list[Any]) -> float | None:
    if not items:
        return None
    n_judges = len(items[0])
    if n_judges <= 1:
        return None
    p_values: list[float] = []
    category_totals = Counter()
    for ratings in items:
        counts = Counter(ratings)
        category_totals.update(ratings)
        p_i = sum(count * count for count in counts.values()) - n_judges
        p_i /= n_judges * (n_judges - 1)
        p_values.append(p_i)
    p_bar = sum(p_values) / len(p_values)
    total_ratings = len(items) * n_judges
    p_e = sum((category_totals.get(category, 0) / total_ratings) ** 2 for category in categories)
    if math.isclose(1.0 - p_e, 0.0):
        return None
    return (p_bar - p_e) / (1.0 - p_e)


def compute_fleiss_rows(judge_rows: dict[tuple[str, int], dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope, metrics in [("content", CONTENT_METRICS), ("reasoning", REASONING_METRICS)]:
        for metric in metrics:
            ratings_for_items: list[list[Any]] = []
            missing_count = 0
            for per_judge in judge_rows.values():
                if scope == "reasoning" and not any(row.get("reasoning_available") for row in per_judge.values()):
                    continue
                ratings: list[Any] = []
                missing = False
                for judge_model in JUDGE_MODELS:
                    row = per_judge.get(judge_model)
                    if row is None:
                        missing = True
                        break
                    value = score_value(row, scope, metric)
                    if value is None:
                        missing = True
                        break
                    ratings.append(value)
                if missing:
                    missing_count += 1
                    continue
                ratings_for_items.append(ratings)
            kappa = fleiss_kappa(ratings_for_items, METRIC_CATEGORIES[metric])
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n_items": len(ratings_for_items),
                    "n_judges": len(JUDGE_MODELS),
                    "fleiss_kappa": "" if kappa is None else f"{kappa:.10f}",
                    "missing_count": missing_count,
                }
            )
    return rows


def allocate_cells(cells: list[tuple[str, str]], target_n: int, rng: random.Random) -> dict[tuple[str, str], int]:
    shuffled = list(cells)
    rng.shuffle(shuffled)
    base = target_n // len(cells)
    remainder = target_n % len(cells)
    allocation = {cell: base for cell in cells}
    for cell in shuffled[:remainder]:
        allocation[cell] += 1
    return allocation


def choose_from_cell(
    candidates: list[tuple[str, int, str]],
    wanted: int,
    model_counts: Counter,
    rng: random.Random,
) -> list[tuple[str, int, str]]:
    by_model: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for candidate in candidates:
        by_model[candidate[2]].append(candidate)
    for rows in by_model.values():
        rng.shuffle(rows)

    selected: list[tuple[str, int, str]] = []
    used: set[tuple[str, int, str]] = set()
    model_order = list(TESTED_MODELS)
    while len(selected) < wanted and len(used) < len(candidates):
        available_models = [model for model in model_order if by_model.get(model)]
        if not available_models:
            break
        min_count = min(model_counts[model] for model in available_models)
        least_used = [model for model in available_models if model_counts[model] == min_count]
        chosen_model = rng.choice(least_used)
        candidate = by_model[chosen_model].pop()
        if candidate in used:
            continue
        selected.append(candidate)
        used.add(candidate)
        model_counts[chosen_model] += 1
    return selected


def sample_human_rows(
    target_n: int,
    random_seed: int,
    judge_rows: dict[tuple[str, int], dict[str, dict[str, Any]]],
    judge_inputs: dict[tuple[str, int], dict[str, Any]],
    sample_metadata: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    rng = random.Random(random_seed)
    cell_candidates: dict[tuple[str, str], list[tuple[str, int, str]]] = defaultdict(list)
    error_to_cells: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for key, input_row in judge_inputs.items():
        tested_model, input_index = key
        sample_index = input_row["sample_index"]
        meta = sample_metadata.get(sample_index)
        if not meta:
            continue
        cell = (meta["error_type"], meta["dataset"])
        cell_candidates[cell].append((sample_index, input_index, tested_model))
        error_to_cells[meta["error_type"]].add(cell)

    cells = sorted(cell_candidates)
    if not cells:
        raise ValueError("No non-empty error_type x dataset cells found for sampling.")
    allocation = allocate_cells(cells, target_n, rng)

    selected: list[tuple[str, int, str]] = []
    selected_set: set[tuple[str, int, str]] = set()
    model_counts: Counter = Counter()
    shortfalls_by_error: Counter = Counter()

    for cell in cells:
        picked = choose_from_cell(cell_candidates[cell], allocation[cell], model_counts, rng)
        for candidate in picked:
            selected.append(candidate)
            selected_set.add(candidate)
        if len(picked) < allocation[cell]:
            shortfalls_by_error[cell[0]] += allocation[cell] - len(picked)

    # Fill any rare shortfalls from the same error type first, then globally.
    for error_type, shortfall in list(shortfalls_by_error.items()):
        if shortfall <= 0:
            continue
        pool: list[tuple[str, int, str]] = []
        for cell in sorted(error_to_cells[error_type]):
            pool.extend([candidate for candidate in cell_candidates[cell] if candidate not in selected_set])
        picked = choose_from_cell(pool, shortfall, model_counts, rng)
        for candidate in picked:
            selected.append(candidate)
            selected_set.add(candidate)

    if len(selected) < target_n:
        pool = [
            candidate
            for candidates in cell_candidates.values()
            for candidate in candidates
            if candidate not in selected_set
        ]
        picked = choose_from_cell(pool, target_n - len(selected), model_counts, rng)
        selected.extend(picked)
        selected_set.update(picked)

    selected = selected[:target_n]
    rows: list[dict[str, Any]] = []
    for idx, (sample_index, input_index, tested_model) in enumerate(selected, 1):
        input_row = judge_inputs[(tested_model, input_index)]
        meta = sample_metadata[sample_index]
        per_judge = judge_rows[(tested_model, input_index)]
        row: dict[str, Any] = {
            "human_review_id": f"HR-{idx:04d}",
            "tested_model": tested_model,
            "input_index": input_index,
            "sample_index": sample_index,
            "error_type": meta["error_type"],
            "dataset": meta["dataset"],
            "corrupted_query": meta["corrupted_query"],
            "correct_query": meta["correct_query"],
            "visible_payload": csv_json(meta["visible_payload"]),
            "brief_rationale": meta["brief_rationale"],
            "model_content": input_row.get("model_content") or "",
            "model_reasoning_content": input_row.get("model_reasoning_content") or "",
            "reasoning_available": bool(input_row.get("model_reasoning_content")),
            "人工_content": "",
            "人工_reasoning": "",
            "人工备注": "",
        }
        for judge_model, label in JUDGE_LABELS.items():
            row[f"{label}_judge_content"] = compact_scores(per_judge.get(judge_model), "content")
            row[f"{label}_judge_reasoning"] = compact_scores(per_judge.get(judge_model), "reasoning")
        rows.append(row)

    warnings: list[str] = []
    covered_cells = {(row["error_type"], row["dataset"]) for row in rows}
    missing_cells = [cell for cell in cells if cell not in covered_cells]
    if missing_cells:
        warnings.append(f"Human sheet did not cover cells: {missing_cells}")
    return rows, warnings


def cohen_kappa(pairs: list[tuple[Any, Any]], categories: list[Any]) -> float | None:
    if not pairs:
        return None
    n_items = len(pairs)
    observed = sum(1 for left, right in pairs if left == right) / n_items
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    expected = sum((left_counts[cat] / n_items) * (right_counts[cat] / n_items) for cat in categories)
    if math.isclose(1.0 - expected, 0.0):
        return None
    return (observed - expected) / (1.0 - expected)


def compute_pair_alignment(
    sheet_rows: list[dict[str, str]],
    judge_label: str,
    scope: str,
    metric: str,
) -> dict[str, Any]:
    human_col = "人工_content" if scope == "content" else "人工_reasoning"
    judge_col = f"{judge_label}_judge_{scope}"
    pairs: list[tuple[Any, Any]] = []
    within_one_hits = 0
    missing_count = 0
    for row in sheet_rows:
        try:
            human = parse_compact_scores(row.get(human_col, ""))
            judge = parse_compact_scores(row.get(judge_col, ""))
        except ValueError as exc:
            raise ValueError(f"Invalid compact score at human_review_id={row.get('human_review_id')}: {exc}") from exc
        if human is None or judge is None:
            missing_count += 1
            continue
        human_value = human[metric]
        judge_value = judge[metric]
        pairs.append((judge_value, human_value))
        if metric in ("L", "S", "F") and abs(int(judge_value) - int(human_value)) <= 1:
            within_one_hits += 1
    exact_hits = sum(1 for judge_value, human_value in pairs if judge_value == human_value)
    n_items = len(pairs)
    kappa = cohen_kappa(pairs, METRIC_CATEGORIES[metric])
    return {
        "compared_pair": f"{judge_label}_judge_vs_human",
        "scope": scope,
        "metric": metric,
        "agreement_exact": "" if n_items == 0 else f"{exact_hits / n_items:.10f}",
        "agreement_within_one": "" if metric not in ("L", "S", "F") or n_items == 0 else f"{within_one_hits / n_items:.10f}",
        "cohen_kappa": "" if kappa is None else f"{kappa:.10f}",
        "n_items": n_items,
        "missing_count": missing_count,
    }


def average_alignment_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["compared_pair"] == "average_judges_vs_human":
            continue
        grouped[(row["scope"], row["metric"])].append(row)
    averages: list[dict[str, Any]] = []
    for (scope, metric), group in sorted(grouped.items()):
        def avg_numeric(field: str) -> str:
            values = [float(row[field]) for row in group if str(row.get(field, "")).strip()]
            return "" if not values else f"{sum(values) / len(values):.10f}"

        averages.append(
            {
                "compared_pair": "average_judges_vs_human",
                "scope": scope,
                "metric": metric,
                "agreement_exact": avg_numeric("agreement_exact"),
                "agreement_within_one": "" if metric not in ("L", "S", "F") else avg_numeric("agreement_within_one"),
                "cohen_kappa": avg_numeric("cohen_kappa"),
                "n_items": "" if not group else f"{sum(int(row['n_items']) for row in group) / len(group):.10f}",
                "missing_count": "" if not group else f"{sum(int(row['missing_count']) for row in group) / len(group):.10f}",
            }
        )
    return averages


def compute_human_alignment(completed_path: Path) -> list[dict[str, Any]]:
    with completed_path.open("r", encoding="utf-8-sig", newline="") as f:
        sheet_rows = list(csv.DictReader(f))
    rows: list[dict[str, Any]] = []
    for judge_label in ["gpt", "claude", "gemini"]:
        for scope in ["content", "reasoning"]:
            for metric in CONTENT_METRICS:
                rows.append(compute_pair_alignment(sheet_rows, judge_label, scope, metric))
    rows.extend(average_alignment_rows(rows))
    return rows


def validate_human_sheet(rows: list[dict[str, Any]], sample_metadata: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    ids = [row["human_review_id"] for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("human_review_id is not unique.")
    expected_cells = {
        (meta["error_type"], meta["dataset"])
        for meta in sample_metadata.values()
    }
    actual_cells = {(row["error_type"], row["dataset"]) for row in rows}
    missing_cells = sorted(expected_cells - actual_cells)
    if missing_cells:
        errors.append(f"Missing error_type x dataset cells in human_review_sheet: {missing_cells}")
    model_counts = Counter(row["tested_model"] for row in rows)
    if model_counts and max(model_counts.values()) - min(model_counts.values()) > 2:
        errors.append(f"Tested model sample counts are not sufficiently balanced: {dict(model_counts)}")
    required = {
        "corrupted_query",
        "correct_query",
        "visible_payload",
        "brief_rationale",
        "model_content",
        "model_reasoning_content",
        "gpt_judge_content",
        "claude_judge_content",
        "gemini_judge_content",
        "gpt_judge_reasoning",
        "claude_judge_reasoning",
        "gemini_judge_reasoning",
        "人工_content",
        "人工_reasoning",
        "人工备注",
    }
    missing_columns = required - set(rows[0].keys() if rows else [])
    if missing_columns:
        errors.append(f"Missing human_review_sheet columns: {sorted(missing_columns)}")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step5 coherence validation.")
    parser.add_argument("--target-n", type=int, default=200)
    parser.add_argument("--random-seed", type=int, default=20260522)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    COHERENCE_ROOT.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "overall_ok": False,
        "target_n": args.target_n,
        "sampled_n": 0,
        "fleiss_kappa_done": False,
        "human_review_sheet_done": False,
        "human_alignment_done": False,
        "human_completed_file_found": False,
        "errors": [],
    }

    fleiss_path = COHERENCE_ROOT / "fleiss_kappa.csv"
    sheet_path = COHERENCE_ROOT / "human_review_sheet.csv"
    alignment_path = COHERENCE_ROOT / "judge_vs_human_alignment.csv"
    status_path = COHERENCE_ROOT / "step5_status.json"

    try:
        judge_rows = load_judge_rows()
        judge_inputs = load_judge_inputs()
        sample_metadata = load_sample_metadata()

        fleiss_rows = compute_fleiss_rows(judge_rows)
        atomic_write_csv(
            fleiss_path,
            fleiss_rows,
            ["scope", "metric", "n_items", "n_judges", "fleiss_kappa", "missing_count"],
        )
        status["fleiss_kappa_done"] = True

        sheet_rows, sampling_warnings = sample_human_rows(
            target_n=args.target_n,
            random_seed=args.random_seed,
            judge_rows=judge_rows,
            judge_inputs=judge_inputs,
            sample_metadata=sample_metadata,
        )
        sheet_header = [
            "human_review_id",
            "tested_model",
            "input_index",
            "sample_index",
            "error_type",
            "dataset",
            "corrupted_query",
            "correct_query",
            "visible_payload",
            "brief_rationale",
            "model_content",
            "model_reasoning_content",
            "reasoning_available",
            "gpt_judge_content",
            "claude_judge_content",
            "gemini_judge_content",
            "gpt_judge_reasoning",
            "claude_judge_reasoning",
            "gemini_judge_reasoning",
            "人工_content",
            "人工_reasoning",
            "人工备注",
        ]
        atomic_write_csv(sheet_path, sheet_rows, sheet_header)
        status["sampled_n"] = len(sheet_rows)
        status["human_review_sheet_done"] = True
        status["errors"].extend(sampling_warnings)
        status["errors"].extend(validate_human_sheet(sheet_rows, sample_metadata))

        completed_path = next((path for path in HUMAN_COMPLETED_CANDIDATES if path.exists()), None)
        if completed_path is not None:
            status["human_completed_file_found"] = True
            alignment_rows = compute_human_alignment(completed_path)
            atomic_write_csv(alignment_path, alignment_rows, ALIGNMENT_HEADER)
            status["human_alignment_done"] = True
        else:
            atomic_write_csv(alignment_path, [], ALIGNMENT_HEADER)

        status["overall_ok"] = len(status["errors"]) == 0
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
    finally:
        atomic_write_json(status_path, status)

    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
