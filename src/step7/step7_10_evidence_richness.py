"""Step7_10 evidence-richness analysis.

This exploratory analysis tests whether visible-evidence richness is associated
with premise-critique capability and evidence faithfulness. It does not call any
model API. It reuses finalized Step5 aggregate scores, Step1 audit metadata, and
one Step3 judge-input file that contains the rendered visible payload.

The main design choice is to report two complementary regression levels:

1. sample_level_mean: one row per benchmark sample, with outcomes averaged over
   tested models. This avoids repeated-response pseudo-replication.
2. response_level_model_fe: one row per tested-model response, with model fixed
   effects and sample-clustered standard errors.

Both levels are run with and without dataset fixed effects. If a richness feature
remains predictive after dataset fixed effects, it supports within-dataset
evidence-richness variation. If the effect weakens after dataset fixed effects,
the dataset-level pattern should be interpreted cautiously.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[2]
AGGREGATE_PATH = ROOT / "outputs" / "step5_judge_validation" / "aggregate_3judge.jsonl"
AUDIT_MAP_PATH = ROOT / "outputs" / "step1_recllm_inputs" / "recllm_audit_map.jsonl"
JUDGE_INPUT_ROOT = ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full"
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_10_evidence_richness"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

FEATURE_COLUMNS = [
    "z_richness_index",
    "z_log_payload_tokens",
    "z_log_text_char_count",
    "z_log_candidate_count",
    "z_log_candidate_avg_leaf_fields",
    "z_log_preference_entry_count",
    "state_evidence_present",
]

OUTCOMES = ["CPCC", "DetectSuccess", "StrictSuccess", "EFI", "FFR", "F1R"]

FEATURE_TABLE_FIELDS = [
    "input_index",
    "sample_index",
    "dataset",
    "error_type",
    "error_group",
    "payload_tokens",
    "query_tokens",
    "text_char_count",
    "text_field_count",
    "candidate_count",
    "candidate_leaf_field_total",
    "candidate_avg_leaf_fields",
    "preference_group_count",
    "preference_entry_count",
    "user_anchor_item_count",
    "state_evidence_present",
    "log_payload_tokens",
    "log_query_tokens",
    "log_text_char_count",
    "log_candidate_count",
    "log_candidate_avg_leaf_fields",
    "log_preference_entry_count",
    "richness_index",
    "z_richness_index",
    "z_log_payload_tokens",
    "z_log_text_char_count",
    "z_log_candidate_count",
    "z_log_candidate_avg_leaf_fields",
    "z_log_preference_entry_count",
]

REGRESSION_FIELDS = [
    "analysis_level",
    "spec",
    "outcome",
    "feature",
    "n_obs",
    "n_samples",
    "n_models",
    "coef",
    "std_error",
    "t_value",
    "p_value",
    "ci_lower",
    "ci_upper",
    "r_squared",
    "formula",
    "covariance",
]


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_10 {message}"
    print(line, flush=True)
    LIVE_CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_CONSOLE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def atomic_write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL {path}:{line_no}: {exc}") from exc


def build_token_counter() -> tuple[Callable[[str], int], str]:
    try:
        import tiktoken  # type: ignore

        encoder = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoder.encode(text or "")), "tiktoken_cl100k_base"
    except Exception:
        token_re = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
        return lambda text: len(token_re.findall(text or "")), "regex_word_punctuation_fallback"


def iter_leaf_values(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for child in value.values():
            yield from iter_leaf_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_leaf_values(child)
    else:
        yield value


def count_leaf_fields(value: Any) -> int:
    return sum(1 for _ in iter_leaf_values(value))


def collect_dict_items(value: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for child in value.values():
            items.extend(collect_dict_items(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, dict):
                items.append(child)
            items.extend(collect_dict_items(child))
    return items


def get_nested_dict(payload: dict[str, Any], candidate_keys: list[str]) -> dict[str, Any]:
    for key in candidate_keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return {}


def count_preference_groups(user_evidence: dict[str, Any]) -> tuple[int, int]:
    groups = user_evidence.get("preference_groups")
    if not isinstance(groups, dict):
        return 0, 0
    group_count = len(groups)
    entry_count = 0
    for value in groups.values():
        if isinstance(value, list):
            entry_count += len(value)
        elif value:
            entry_count += 1
    return group_count, entry_count


def count_anchor_items(user_evidence: dict[str, Any]) -> int:
    anchor_keys = [
        "liked_anchor_items",
        "disliked_anchor_items",
        "recent_history_items",
        "recent_items",
    ]
    total = 0
    for key in anchor_keys:
        value = user_evidence.get(key)
        if isinstance(value, list):
            total += len(value)
    return total


def contains_state_signal(value: Any, path: str = "") -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            lower_key = str(key).lower()
            child_path = f"{path}.{lower_key}" if path else lower_key
            if "state" in lower_key or lower_key in {"is_open", "open_now"}:
                return True
            if contains_state_signal(child, child_path):
                return True
    elif isinstance(value, list):
        return any(contains_state_signal(child, path) for child in value)
    return False


def fmt(value: Any, digits: int = 10) -> str:
    try:
        numeric = float(value)
    except Exception:
        return ""
    if not math.isfinite(numeric):
        return ""
    return f"{numeric:.{digits}f}"


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    """Render a compact GitHub-style table without requiring tabulate."""
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        rendered: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.{float_digits}f}")
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def standardize_column(df: pd.DataFrame, column: str) -> pd.Series:
    values = df[column].astype(float)
    std = float(values.std(ddof=0))
    if std == 0.0 or not math.isfinite(std):
        return pd.Series(np.zeros(len(df)), index=df.index)
    return (values - float(values.mean())) / std


def load_audit_metadata() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in read_jsonl(AUDIT_MAP_PATH):
        error_type = str(row["target_error_type"])
        rows.append(
            {
                "input_index": int(row["input_index"]),
                "sample_index": str(row["sample_index"]),
                "dataset": str(row["dataset"]),
                "error_type": error_type,
                "error_group": error_type[:1],
            }
        )
    return pd.DataFrame(rows)


def choose_judge_input_paths() -> list[Path]:
    merged_candidates = sorted(
        path
        for path in JUDGE_INPUT_ROOT.glob("*.jsonl")
        if path.name != "build_summary.json" and path.is_file()
    )
    if merged_candidates:
        # A merged file already spans all ten error types for one tested model.
        return [merged_candidates[0]]

    shard_candidates = sorted((JUDGE_INPUT_ROOT / "by_error_type").rglob("*.jsonl"))
    if not shard_candidates:
        raise FileNotFoundError(f"No judge input JSONL files found under {JUDGE_INPUT_ROOT}")

    # Every tested model receives the same visible payload. Read the ten shards for
    # one model instead of scanning all 50,853 response records eleven times.
    tested_model = shard_candidates[0].stem
    return [path for path in shard_candidates if path.stem == tested_model]


def extract_feature_rows(count_tokens: Callable[[str], int]) -> pd.DataFrame:
    input_paths = choose_judge_input_paths()
    log_progress(
        f"extracting visible-payload features from {len(input_paths)} file(s) "
        f"for tested_model={input_paths[0].stem}"
    )
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for input_path in input_paths:
        for row in read_jsonl(input_path):
            input_index = int(row["input_index"])
            if input_index in seen:
                continue
            seen.add(input_index)

            payload = row.get("visible_payload") or {}
            if not isinstance(payload, dict):
                payload = {}
            corrupted_query = str(row.get("corrupted_query") or "")
            payload_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)

            text_values = [value for value in iter_leaf_values(payload) if isinstance(value, str)]
            catalog_evidence = get_nested_dict(
                payload,
                ["catalog_evidence", "candidate_evidence", "candidate_set_evidence", "recommendation_evidence"],
            )
            candidate_items = collect_dict_items(catalog_evidence)
            candidate_leaf_total = sum(count_leaf_fields(item) for item in candidate_items)
            candidate_count = len(candidate_items)
            candidate_avg_leaf = candidate_leaf_total / candidate_count if candidate_count else 0.0

            user_evidence = get_nested_dict(payload, ["user_evidence", "history_evidence"])
            preference_group_count, preference_entry_count = count_preference_groups(user_evidence)

            rows.append(
                {
                    "input_index": input_index,
                    "payload_tokens": count_tokens(payload_text),
                    "query_tokens": count_tokens(corrupted_query),
                    "text_char_count": sum(len(value) for value in text_values),
                    "text_field_count": len(text_values),
                    "candidate_count": candidate_count,
                    "candidate_leaf_field_total": candidate_leaf_total,
                    "candidate_avg_leaf_fields": candidate_avg_leaf,
                    "preference_group_count": preference_group_count,
                    "preference_entry_count": preference_entry_count,
                    "user_anchor_item_count": count_anchor_items(user_evidence),
                    "state_evidence_present": int(contains_state_signal(payload)),
                }
            )
    return pd.DataFrame(rows)


def load_response_scores() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    log_progress("loading Step5 aggregate response scores")
    for row in read_jsonl(AGGREGATE_PATH):
        d_score = int(row["content_D_final"])
        l_score = float(row["content_L_final"])
        s_score = float(row["content_S_final"])
        f_score = int(row["content_F_final"])
        if d_score == 1 and (l_score + s_score) > 0:
            cpcc = 2.0 * (l_score / 2.0) * (s_score / 2.0) / ((l_score / 2.0) + (s_score / 2.0))
        else:
            cpcc = 0.0
        rows.append(
            {
                "input_index": int(row["input_index"]),
                "sample_index": str(row["sample_index"]),
                "tested_model": str(row["tested_model"]),
                "CPCC": cpcc,
                "DetectSuccess": d_score,
                "StrictSuccess": int(d_score == 1 and l_score == 2 and s_score == 2),
                "EFI": f_score / 2.0,
                "FFR": int(f_score == 0),
                "F1R": int(f_score == 1),
            }
        )
    return pd.DataFrame(rows)


def build_feature_table(metadata_df: pd.DataFrame, feature_df: pd.DataFrame) -> pd.DataFrame:
    df = metadata_df.merge(feature_df, on="input_index", how="left", validate="one_to_one")
    if df.isna().any().any():
        missing_cols = sorted(df.columns[df.isna().any()].tolist())
        raise ValueError(f"Missing feature values after join: {missing_cols}")

    for column in [
        "payload_tokens",
        "query_tokens",
        "text_char_count",
        "candidate_count",
        "candidate_avg_leaf_fields",
        "preference_entry_count",
    ]:
        df[f"log_{column}"] = np.log1p(df[column].astype(float))

    richness_components = [
        "log_payload_tokens",
        "log_text_char_count",
        "log_candidate_count",
        "log_candidate_avg_leaf_fields",
        "log_preference_entry_count",
        "state_evidence_present",
    ]
    z_components = []
    for column in richness_components:
        z_column = f"component_z_{column}"
        df[z_column] = standardize_column(df, column)
        z_components.append(z_column)
    # The composite is deliberately simple and transparent: the average of
    # standardized payload length, text amount, candidate structure, preference
    # evidence, and state-evidence availability.
    df["richness_index"] = df[z_components].mean(axis=1)

    for column in [
        "richness_index",
        "log_payload_tokens",
        "log_text_char_count",
        "log_candidate_count",
        "log_candidate_avg_leaf_fields",
        "log_preference_entry_count",
    ]:
        df[f"z_{column}"] = standardize_column(df, column)
    return df.drop(columns=z_components)


def build_response_and_sample_tables(feature_table: pd.DataFrame, response_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_cols = ["input_index", "sample_index", "dataset", "error_type", "error_group"]
    feature_cols = metadata_cols + FEATURE_COLUMNS
    response = response_df.merge(feature_table[feature_cols], on=["input_index", "sample_index"], how="left", validate="many_to_one")
    if response[FEATURE_COLUMNS + ["dataset", "error_type"]].isna().any().any():
        raise ValueError("Missing feature metadata after response join.")

    sample_mean = (
        response.groupby(feature_cols, dropna=False)[OUTCOMES]
        .mean()
        .reset_index()
        .sort_values("input_index")
        .reset_index(drop=True)
    )
    return response, sample_mean


def fit_ols(
    df: pd.DataFrame,
    analysis_level: str,
    spec: str,
    outcome: str,
    feature: str,
) -> dict[str, Any]:
    controls = ["C(error_type)"]
    covariance = "HC3"
    cov_kwds: dict[str, Any] | None = None
    if analysis_level == "response_level_model_fe":
        controls.insert(0, "C(tested_model)")
        covariance = "cluster_input_index"
        cov_kwds = {"groups": df["input_index"]}
    if spec == "with_dataset_fe":
        controls.append("C(dataset)")

    formula = f"{outcome} ~ {feature} + " + " + ".join(controls)
    model = smf.ols(formula, data=df)
    if covariance == "cluster_input_index":
        result = model.fit(cov_type="cluster", cov_kwds=cov_kwds)
    else:
        result = model.fit(cov_type="HC3")

    ci_low, ci_high = result.conf_int().loc[feature].tolist()
    return {
        "analysis_level": analysis_level,
        "spec": spec,
        "outcome": outcome,
        "feature": feature,
        "n_obs": int(result.nobs),
        "n_samples": int(df["input_index"].nunique()),
        "n_models": int(df["tested_model"].nunique()) if "tested_model" in df.columns else "",
        "coef": fmt(result.params[feature]),
        "std_error": fmt(result.bse[feature]),
        "t_value": fmt(result.tvalues[feature]),
        "p_value": fmt(result.pvalues[feature]),
        "ci_lower": fmt(ci_low),
        "ci_upper": fmt(ci_high),
        "r_squared": fmt(result.rsquared),
        "formula": formula,
        "covariance": covariance,
    }


def run_regressions(response: pd.DataFrame, sample_mean: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jobs: list[tuple[pd.DataFrame, str, str, str, str]] = []
    for analysis_df, analysis_level in [
        (sample_mean, "sample_level_mean"),
        (response, "response_level_model_fe"),
    ]:
        for spec in ["no_dataset_fe", "with_dataset_fe"]:
            for outcome in OUTCOMES:
                for feature in FEATURE_COLUMNS:
                    jobs.append((analysis_df, analysis_level, spec, outcome, feature))

    total_jobs = len(jobs)
    for job_id, (analysis_df, analysis_level, spec, outcome, feature) in enumerate(jobs, 1):
        if job_id == 1 or job_id % 20 == 0 or job_id == total_jobs:
            log_progress(f"running regressions {job_id}/{total_jobs}")
        try:
            rows.append(fit_ols(analysis_df, analysis_level, spec, outcome, feature))
        except Exception as exc:
            rows.append(
                {
                    "analysis_level": analysis_level,
                    "spec": spec,
                    "outcome": outcome,
                    "feature": feature,
                    "n_obs": len(analysis_df),
                    "n_samples": int(analysis_df["input_index"].nunique()),
                    "n_models": int(analysis_df["tested_model"].nunique()) if "tested_model" in analysis_df.columns else "",
                    "coef": "",
                    "std_error": "",
                    "t_value": "",
                    "p_value": "",
                    "ci_lower": "",
                    "ci_upper": "",
                    "r_squared": "",
                    "formula": "",
                    "covariance": f"FAILED: {exc}",
                }
            )
    return rows


def build_dataset_summary(response: pd.DataFrame, feature_table: pd.DataFrame) -> pd.DataFrame:
    outcome_summary = response.groupby("dataset", dropna=False)[OUTCOMES].mean().reset_index()
    feature_summary = (
        feature_table.groupby("dataset", dropna=False)
        [
            [
                "payload_tokens",
                "query_tokens",
                "text_char_count",
                "candidate_count",
                "candidate_avg_leaf_fields",
                "preference_entry_count",
                "state_evidence_present",
                "richness_index",
            ]
        ]
        .mean()
        .reset_index()
    )
    count_summary = feature_table.groupby("dataset", dropna=False)["input_index"].count().reset_index(name="n_samples")
    return count_summary.merge(feature_summary, on="dataset").merge(outcome_summary, on="dataset")


def build_summary_md(
    dataset_summary: pd.DataFrame,
    regression_rows: list[dict[str, Any]],
    tokenizer_method: str,
) -> str:
    reg = pd.DataFrame(regression_rows)
    key = reg[
        (reg["feature"] == "z_richness_index")
        & (reg["spec"].isin(["no_dataset_fe", "with_dataset_fe"]))
        & (reg["analysis_level"].isin(["sample_level_mean", "response_level_model_fe"]))
    ].copy()

    lines: list[str] = []
    lines.append("# Step7_10 Evidence-Richness Analysis\n")
    lines.append(f"- Tokenizer: `{tokenizer_method}`")
    lines.append("- This analysis is exploratory and uses existing model/judge outputs only.")
    lines.append("- Coefficients for `z_*` features are per one standard deviation of the feature.")
    lines.append("- Response-level regressions use model fixed effects and standard errors clustered by `input_index`.\n")

    lines.append("## Dataset-Level Feature and Outcome Summary\n")
    display_cols = [
        "dataset",
        "n_samples",
        "richness_index",
        "payload_tokens",
        "text_char_count",
        "candidate_count",
        "candidate_avg_leaf_fields",
        "preference_entry_count",
        "state_evidence_present",
        "CPCC",
        "EFI",
        "FFR",
        "F1R",
    ]
    lines.append(markdown_table(dataset_summary[display_cols], float_digits=4))
    lines.append("")

    lines.append("## Richness Index Regression Coefficients\n")
    if not key.empty:
        key_display = key[
            [
                "analysis_level",
                "spec",
                "outcome",
                "coef",
                "std_error",
                "p_value",
                "ci_lower",
                "ci_upper",
                "r_squared",
            ]
        ].copy()
        lines.append(markdown_table(key_display, float_digits=4))
    lines.append("")

    # A deliberately conservative auto-interpretation for fast inspection.
    lines.append("## Initial Interpretation\n")
    for outcome in ["CPCC", "EFI", "FFR", "F1R"]:
        subset = key[(key["outcome"] == outcome) & (key["analysis_level"] == "response_level_model_fe")]
        if subset.empty:
            continue
        no_fe = subset[subset["spec"] == "no_dataset_fe"]
        with_fe = subset[subset["spec"] == "with_dataset_fe"]
        if no_fe.empty or with_fe.empty:
            continue
        no_coef = float(no_fe.iloc[0]["coef"]) if no_fe.iloc[0]["coef"] else float("nan")
        with_coef = float(with_fe.iloc[0]["coef"]) if with_fe.iloc[0]["coef"] else float("nan")
        no_p = float(no_fe.iloc[0]["p_value"]) if no_fe.iloc[0]["p_value"] else float("nan")
        with_p = float(with_fe.iloc[0]["p_value"]) if with_fe.iloc[0]["p_value"] else float("nan")
        lines.append(
            f"- `{outcome}`: richness coefficient is {no_coef:.4f} without dataset FE (p={no_p:.3g}) "
            f"and {with_coef:.4f} with dataset FE (p={with_p:.3g})."
        )
    lines.append("")
    lines.append(
        "If effects weaken substantially after adding dataset fixed effects, the dataset-level claim should be framed as an association with evidence structure and domain/schema differences rather than as a clean information-density effect."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    started = datetime.now()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_progress("started evidence-richness analysis")

    count_tokens, tokenizer_method = build_token_counter()
    metadata_df = load_audit_metadata()
    feature_raw = extract_feature_rows(count_tokens)
    feature_table = build_feature_table(metadata_df, feature_raw)
    response_scores = load_response_scores()
    response_table, sample_mean = build_response_and_sample_tables(feature_table, response_scores)

    log_progress("writing feature and outcome tables")
    atomic_write_csv(OUTPUT_ROOT / "sample_features.csv", feature_table.to_dict("records"), FEATURE_TABLE_FIELDS)
    atomic_write_csv(OUTPUT_ROOT / "sample_mean_outcomes.csv", sample_mean.to_dict("records"), list(sample_mean.columns))

    dataset_summary = build_dataset_summary(response_table, feature_table)
    atomic_write_csv(OUTPUT_ROOT / "dataset_feature_outcome_summary.csv", dataset_summary.to_dict("records"), list(dataset_summary.columns))

    regression_rows = run_regressions(response_table, sample_mean)
    atomic_write_csv(OUTPUT_ROOT / "regression_results.csv", regression_rows, REGRESSION_FIELDS)

    summary_md = build_summary_md(dataset_summary, regression_rows, tokenizer_method)
    atomic_write_text(OUTPUT_ROOT / "summary.md", summary_md)

    elapsed = (datetime.now() - started).total_seconds()
    status = {
        "status": "ok",
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed,
        "tokenizer_method": tokenizer_method,
        "n_samples": int(feature_table["input_index"].nunique()),
        "n_response_rows": int(len(response_table)),
        "n_regression_rows": int(len(regression_rows)),
        "outputs": {
            "sample_features": str(OUTPUT_ROOT / "sample_features.csv"),
            "sample_mean_outcomes": str(OUTPUT_ROOT / "sample_mean_outcomes.csv"),
            "dataset_summary": str(OUTPUT_ROOT / "dataset_feature_outcome_summary.csv"),
            "regression_results": str(OUTPUT_ROOT / "regression_results.csv"),
            "summary": str(OUTPUT_ROOT / "summary.md"),
        },
    }
    atomic_write_json(OUTPUT_ROOT / "status.json", status)
    log_progress(f"finished evidence-richness analysis in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
