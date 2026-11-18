"""Step7_3d stronger fixed-effect models with input length controls.

This stronger version adds corrupted query length and visible payload length to
the basic FE model:

Outcome = f(log(1 + reasoning_tokens)) + ModelFE + ErrorTypeFE + DatasetFE
          + log(1 + corrupted_query_tokens) + log(1 + visible_payload_tokens) + e.

The reasoning length is still the tested model's own reasoning text length from
Step7_3 item_level.csv. Query/payload lengths are computed locally from Step3
judge inputs with the same cl100k tokenizer when available.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
ITEM_LEVEL_PATH = ROOT / "outputs" / "step7_analysis" / "step7_3_reasoning_length_quality" / "item_level.csv"
JUDGE_INPUT_ROOT = ROOT / "outputs" / "step3_judge" / "judge_inputs" / "full"
BASIC_EFFECT_PATH = (
    ROOT
    / "outputs"
    / "step7_analysis"
    / "step7_3d_length_stronger_fe"
    / "supporting_basic_fe_effects.csv"
)
OUTPUT_ROOT = ROOT / "outputs" / "step7_analysis" / "step7_3d_length_stronger_fe"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
LIVE_CONSOLE_LOG = ROOT / "live_console.log"

OUTCOME_SCOPES = ["content", "reasoning"]
OUTCOMES = [
    ("CPCC", "ols"),
    ("DetectSuccess", "logit"),
    ("CritiqueSuccess", "logit"),
]
PREDICTION_GRID_N = 101

MODEL_SUMMARY_FIELDS = [
    "outcome_scope",
    "outcome",
    "model_type",
    "n_items",
    "formula",
    "length_terms",
    "length_joint_test_stat",
    "length_joint_test_pvalue",
    "pseudo_or_r2",
    "converged",
    "aic",
    "bic",
    "warnings",
]

PREDICTION_FIELDS = [
    "outcome_scope",
    "outcome",
    "model_type",
    "grid_id",
    "log_tokens",
    "approx_tokens",
    "predicted",
    "ci_lower",
    "ci_upper",
]

EFFECT_FIELDS = [
    "outcome_scope",
    "outcome",
    "model_type",
    "q20_pred",
    "q40_pred",
    "q60_pred",
    "q80_pred",
    "q95_pred",
    "peak_grid_id",
    "peak_approx_tokens",
    "peak_pred",
    "long_minus_short",
    "mid_peak_minus_long",
    "curve_shape",
]

COMPARISON_FIELDS = [
    "outcome_scope",
    "outcome",
    "basic_mid_peak_minus_long",
    "strong_mid_peak_minus_long",
    "delta_strong_minus_basic",
    "basic_curve_shape",
    "strong_curve_shape",
]


def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Step7_3d {message}"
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


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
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


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL {path}:{line_no}: {exc}") from exc


def fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    try:
        if not math.isfinite(float(value)):
            return ""
    except Exception:
        return ""
    return f"{float(value):.10f}"


def build_token_counter() -> tuple[Callable[[str], int], str]:
    try:
        import tiktoken  # type: ignore

        encoder = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoder.encode(text or "")), "tiktoken_cl100k_base"
    except Exception:
        token_re = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
        return lambda text: len(token_re.findall(text or "")), "regex_word_punctuation_fallback"


def load_input_lengths(count_tokens: Callable[[str], int]) -> pd.DataFrame:
    rows_by_input: dict[int, dict[str, Any]] = {}
    input_paths = sorted(JUDGE_INPUT_ROOT.glob("*.jsonl"))
    if not input_paths:
        input_paths = sorted((JUDGE_INPUT_ROOT / "by_error_type").rglob("*.jsonl"))
    for path in input_paths:
        if path.name == "build_summary.json":
            continue
        for row in read_jsonl(path):
            input_index = int(row["input_index"])
            if input_index in rows_by_input:
                continue
            visible_payload_text = json.dumps(row.get("visible_payload", {}), ensure_ascii=False, sort_keys=True)
            corrupted_query = str(row.get("corrupted_query") or "")
            rows_by_input[input_index] = {
                "input_index": input_index,
                "corrupted_query_tokens": count_tokens(corrupted_query),
                "visible_payload_tokens": count_tokens(visible_payload_text),
            }
    return pd.DataFrame(rows_by_input.values())


def load_data() -> tuple[pd.DataFrame, str]:
    count_tokens, tokenizer_method = build_token_counter()
    item_df = pd.read_csv(ITEM_LEVEL_PATH, encoding="utf-8-sig")
    length_df = load_input_lengths(count_tokens)
    df = item_df.merge(length_df, on="input_index", how="left", validate="many_to_one")
    if df[["corrupted_query_tokens", "visible_payload_tokens"]].isna().any().any():
        missing = int(df["corrupted_query_tokens"].isna().sum())
        raise ValueError(f"Missing input length controls for {missing} item rows.")
    df["log_tokens"] = np.log1p(df["text_reasoning_tokens"].astype(float))
    df["log_corrupted_query_tokens"] = np.log1p(df["corrupted_query_tokens"].astype(float))
    df["log_visible_payload_tokens"] = np.log1p(df["visible_payload_tokens"].astype(float))
    for scope in OUTCOME_SCOPES:
        df[f"{scope}_DetectSuccess"] = df[f"{scope}_D"].astype(int)
        df[f"{scope}_CritiqueSuccess"] = df[f"{scope}_strict_success"].astype(int)
        df[f"{scope}_CPCC"] = df[f"{scope}_sample_CPCC"].astype(float)
    for column in ["tested_model", "error_type", "dataset"]:
        df[column] = df[column].astype("category")
    return df, tokenizer_method


def formula_for(scope: str, outcome_name: str) -> str:
    return (
        f"{scope}_{outcome_name} ~ cr(log_tokens, df=4, constraints='center') "
        "+ C(tested_model) + C(error_type) + C(dataset) "
        "+ log_corrupted_query_tokens + log_visible_payload_tokens"
    )


def get_length_terms(param_names: list[str]) -> list[str]:
    return [name for name in param_names if name.startswith("cr(log_tokens")]


def joint_test(result: Any, length_terms: list[str]) -> tuple[float | None, float | None]:
    if not length_terms:
        return None, None
    param_names = list(result.params.index)
    term_indexes = [param_names.index(term) for term in length_terms]
    beta = np.asarray(result.params)[term_indexes]
    cov = np.asarray(result.cov_params())
    cov_sub = cov[np.ix_(term_indexes, term_indexes)]
    statistic = float(beta.T @ np.linalg.pinv(cov_sub) @ beta)
    pvalue = float(stats.chi2.sf(statistic, len(term_indexes)))
    return statistic, pvalue


def fit_model(df: pd.DataFrame, model_type: str, formula: str) -> tuple[Any, list[str], str, Any]:
    y, x = patsy.dmatrices(formula, data=df, return_type="dataframe")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if model_type == "ols":
            result = sm.OLS(y.iloc[:, 0], x).fit(cov_type="HC1")
        else:
            result = sm.GLM(y.iloc[:, 0], x, family=sm.families.Binomial()).fit(maxiter=300, cov_type="HC1")
        warning_text = " | ".join(sorted({str(item.message) for item in caught}))
    return result, get_length_terms(list(result.params.index)), warning_text, x.design_info


def pseudo_or_r2(result: Any, model_type: str) -> float | None:
    if model_type == "ols":
        return float(getattr(result, "rsquared", np.nan))
    llf = getattr(result, "llf", None)
    llnull = getattr(result, "llnull", None)
    if llf is None or llnull in (None, 0):
        return None
    return float(1.0 - float(llf) / float(llnull))


def prediction_frame(
    result: Any,
    formula: str,
    design_info: Any,
    df: pd.DataFrame,
    scope: str,
    outcome: str,
    model_type: str,
) -> list[dict[str, Any]]:
    log_min = float(df["log_tokens"].quantile(0.01))
    log_max = float(df["log_tokens"].quantile(0.99))
    log_values = np.linspace(log_min, log_max, PREDICTION_GRID_N)
    cov = np.asarray(result.cov_params())
    z = stats.norm.ppf(0.975)
    marginal = df[
        [
            "tested_model",
            "error_type",
            "dataset",
            "log_corrupted_query_tokens",
            "log_visible_payload_tokens",
        ]
    ].copy()
    marginal["weight"] = 1.0 / len(marginal)
    rows: list[dict[str, Any]] = []
    for idx, log_value in enumerate(log_values):
        grid = marginal.copy()
        grid["log_tokens"] = log_value
        x_new = patsy.build_design_matrices([design_info], grid, return_type="dataframe")[0]
        x_new = x_new.reindex(columns=result.params.index, fill_value=0.0)
        x_array = np.asarray(x_new, dtype=float)
        weights = np.asarray(grid["weight"], dtype=float)
        linear = np.asarray(x_new @ result.params, dtype=float)
        if model_type == "logit":
            prob = 1.0 / (1.0 + np.exp(-linear))
            pred = float(np.sum(weights * prob))
            gradient = np.sum((weights * prob * (1.0 - prob))[:, None] * x_array, axis=0)
            se = float(np.sqrt(max(gradient @ cov @ gradient.T, 0.0)))
            lower = max(0.0, pred - z * se)
            upper = min(1.0, pred + z * se)
        else:
            pred = float(np.sum(weights * linear))
            gradient = np.sum(weights[:, None] * x_array, axis=0)
            se = float(np.sqrt(max(gradient @ cov @ gradient.T, 0.0)))
            lower = pred - z * se
            upper = pred + z * se
        rows.append(
            {
                "outcome_scope": scope,
                "outcome": outcome,
                "model_type": model_type,
                "grid_id": idx,
                "log_tokens": fmt(log_value),
                "approx_tokens": fmt(math.expm1(float(log_value))),
                "predicted": fmt(pred),
                "ci_lower": fmt(lower),
                "ci_upper": fmt(upper),
            }
        )
    return rows


def curve_effect(prediction_rows: list[dict[str, Any]], scope: str, outcome: str, model_type: str) -> dict[str, Any]:
    values = [float(row["predicted"]) for row in prediction_rows]
    tokens = [float(row["approx_tokens"]) for row in prediction_rows]
    n = len(values)

    def at_frac(frac: float) -> float:
        return values[min(n - 1, max(0, round((n - 1) * frac)))]

    q20 = at_frac(0.20)
    q40 = at_frac(0.40)
    q60 = at_frac(0.60)
    q80 = at_frac(0.80)
    q95 = at_frac(0.95)
    peak_idx = int(np.argmax(values))
    middle_idx = list(range(round((n - 1) * 0.20), round((n - 1) * 0.80) + 1))
    mid_peak = max(values[idx] for idx in middle_idx)
    long_minus_short = q95 - q20
    mid_peak_minus_long = mid_peak - q95
    eps = 0.005
    if q95 > q20 + eps and mid_peak_minus_long <= eps:
        shape = "longer_best_or_plateau"
    elif mid_peak_minus_long > eps:
        shape = "mid_range_peak"
    elif q95 < q20 - eps:
        shape = "longer_worse"
    else:
        shape = "flat_or_mixed"
    return {
        "outcome_scope": scope,
        "outcome": outcome,
        "model_type": model_type,
        "q20_pred": fmt(q20),
        "q40_pred": fmt(q40),
        "q60_pred": fmt(q60),
        "q80_pred": fmt(q80),
        "q95_pred": fmt(q95),
        "peak_grid_id": peak_idx,
        "peak_approx_tokens": fmt(tokens[peak_idx]),
        "peak_pred": fmt(values[peak_idx]),
        "long_minus_short": fmt(long_minus_short),
        "mid_peak_minus_long": fmt(mid_peak_minus_long),
        "curve_shape": shape,
    }


def compare_with_basic(strong_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not BASIC_EFFECT_PATH.exists():
        return []
    basic = pd.read_csv(BASIC_EFFECT_PATH, encoding="utf-8-sig")
    basic_map = {
        (row["outcome_scope"], row["outcome"]): row
        for row in basic.to_dict("records")
    }
    output: list[dict[str, Any]] = []
    for row in strong_rows:
        key = (row["outcome_scope"], row["outcome"])
        if key not in basic_map:
            continue
        basic_row = basic_map[key]
        basic_penalty = float(basic_row["mid_peak_minus_long"])
        strong_penalty = float(row["mid_peak_minus_long"])
        output.append(
            {
                "outcome_scope": row["outcome_scope"],
                "outcome": row["outcome"],
                "basic_mid_peak_minus_long": fmt(basic_penalty),
                "strong_mid_peak_minus_long": fmt(strong_penalty),
                "delta_strong_minus_basic": fmt(strong_penalty - basic_penalty),
                "basic_curve_shape": basic_row["curve_shape"],
                "strong_curve_shape": row["curve_shape"],
            }
        )
    return output


def write_figures(prediction_rows: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for outcome in ["CPCC", "DetectSuccess", "CritiqueSuccess"]:
        rows = [row for row in prediction_rows if row["outcome"] == outcome]
        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
        for scope, marker in [("content", "o"), ("reasoning", "s")]:
            scoped = [row for row in rows if row["outcome_scope"] == scope]
            x = [float(row["approx_tokens"]) for row in scoped]
            y = [float(row["predicted"]) for row in scoped]
            lower = [float(row["ci_lower"]) for row in scoped]
            upper = [float(row["ci_upper"]) for row in scoped]
            ax.plot(x, y, linewidth=2.0, marker=marker, markevery=20, label=scope)
            ax.fill_between(x, lower, upper, alpha=0.14)
        ax.set_xscale("log")
        ax.set_xlabel("Tested-model reasoning tokens, log scale")
        ax.set_ylabel(f"Adjusted {outcome}")
        ax.set_title(f"Stronger FE adjusted length effect: {outcome}")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = FIGURE_ROOT / f"strong_adjusted_{outcome.lower()}_curve.png"
        fig.savefig(path)
        plt.close(fig)
        outputs.append(str(path))
    return outputs


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def build_summary(
    tokenizer_method: str,
    model_rows: list[dict[str, Any]],
    effect_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    figure_paths: list[str],
) -> str:
    model_display = [
        {
            "scope": row["outcome_scope"],
            "outcome": row["outcome"],
            "model": row["model_type"],
            "joint_p": row["length_joint_test_pvalue"],
            "fit": row["pseudo_or_r2"],
            "converged": row["converged"],
        }
        for row in model_rows
    ]
    effect_display = [
        {
            "scope": row["outcome_scope"],
            "outcome": row["outcome"],
            "q20": row["q20_pred"],
            "q60": row["q60_pred"],
            "q95": row["q95_pred"],
            "peak_tokens": row["peak_approx_tokens"],
            "mid_peak_minus_long": row["mid_peak_minus_long"],
            "shape": row["curve_shape"],
        }
        for row in effect_rows
    ]
    figure_lines = [f"- `{path}`" for path in figure_paths] if figure_paths else ["- figure generation skipped"]
    return "\n".join(
        [
            "# Step7_3d stronger fixed-effect length model",
            "",
            "## 模型",
            r"本步在基础固定效应上加入输入长度控制：",
            r"$$Outcome_i=f(\log(1+reasoningTokens_i))+ModelFE+ErrorTypeFE+DatasetFE+\log(1+queryTokens_i)+\log(1+payloadTokens_i)+\epsilon_i$$",
            f"query/payload token 口径：`{tokenizer_method}`。",
            "预测曲线仍使用 average marginal prediction（平均边际预测）。",
            "",
            "## Joint test for reasoning length spline",
            markdown_table(model_display, ["scope", "outcome", "model", "joint_p", "fit", "converged"]),
            "",
            "## Adjusted curve effects",
            markdown_table(effect_display, ["scope", "outcome", "q20", "q60", "q95", "peak_tokens", "mid_peak_minus_long", "shape"]),
            "",
            "## Stronger vs basic FE comparison",
            markdown_table(comparison_rows, ["outcome_scope", "outcome", "basic_mid_peak_minus_long", "strong_mid_peak_minus_long", "delta_strong_minus_basic", "basic_curve_shape", "strong_curve_shape"]),
            "",
            "## Figures",
            *figure_lines,
            "",
        ]
    )


def main() -> int:
    status: dict[str, Any] = {
        "overall_ok": False,
        "item_level_path": str(ITEM_LEVEL_PATH),
        "judge_input_root": str(JUDGE_INPUT_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "tokenizer_method": None,
        "n_items": 0,
        "outputs": [],
        "errors": [],
    }
    try:
        log_progress("started; loading item rows and computing input length controls")
        df, tokenizer_method = load_data()
        status["tokenizer_method"] = tokenizer_method
        status["n_items"] = int(len(df))
        log_progress(f"loaded {len(df)} rows with tokenizer={tokenizer_method}; fitting 6 stronger FE models")

        model_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        effect_rows: list[dict[str, Any]] = []
        for scope in OUTCOME_SCOPES:
            for outcome, model_type in OUTCOMES:
                formula = formula_for(scope, outcome)
                log_progress(f"fitting {scope} {outcome} ({model_type})")
                result, length_terms, warning_text, design_info = fit_model(df, model_type, formula)
                stat, pvalue = joint_test(result, length_terms)
                converged = getattr(result, "converged", getattr(result, "mle_retvals", {}).get("converged", True))
                row = {
                    "outcome_scope": scope,
                    "outcome": outcome,
                    "model_type": model_type,
                    "n_items": len(df),
                    "formula": formula,
                    "length_terms": ";".join(length_terms),
                    "length_joint_test_stat": fmt(stat),
                    "length_joint_test_pvalue": fmt(pvalue),
                    "pseudo_or_r2": fmt(pseudo_or_r2(result, model_type)),
                    "converged": str(bool(converged)).lower(),
                    "aic": fmt(getattr(result, "aic", None)),
                    "bic": fmt(getattr(result, "bic", None)),
                    "warnings": warning_text,
                }
                model_rows.append(row)
                current_predictions = prediction_frame(result, formula, design_info, df, scope, outcome, model_type)
                prediction_rows.extend(current_predictions)
                effect_rows.append(curve_effect(current_predictions, scope, outcome, model_type))

        comparison_rows = compare_with_basic(effect_rows)
        figure_paths = write_figures(prediction_rows)

        output_specs = [
            (OUTPUT_ROOT / "item_level_with_input_lengths.csv", df.to_dict("records"), list(df.columns)),
            (OUTPUT_ROOT / "model_summary.csv", model_rows, MODEL_SUMMARY_FIELDS),
            (OUTPUT_ROOT / "adjusted_prediction_grid.csv", prediction_rows, PREDICTION_FIELDS),
            (OUTPUT_ROOT / "adjusted_curve_effects.csv", effect_rows, EFFECT_FIELDS),
            (OUTPUT_ROOT / "strong_vs_basic_comparison.csv", comparison_rows, COMPARISON_FIELDS),
        ]
        for path, rows, fields in output_specs:
            atomic_write_csv(path, rows, fields)
            status["outputs"].append(str(path))

        summary_text = build_summary(tokenizer_method, model_rows, effect_rows, comparison_rows, figure_paths)
        for path in [OUTPUT_ROOT / "summary.md", OUTPUT_ROOT / "step7_3d_说明.md"]:
            atomic_write_text(path, summary_text)
            status["outputs"].append(str(path))
        status["outputs"].extend(figure_paths)

        status_path = OUTPUT_ROOT / "step7_3d_status.json"
        status["outputs"].append(str(status_path))
        status["overall_ok"] = True
        log_progress(f"finished; wrote {len(status['outputs'])} output files")
    except Exception as exc:
        status["errors"].append(str(exc))
        status["overall_ok"] = False
        log_progress(f"failed: {exc}")
    finally:
        atomic_write_json(OUTPUT_ROOT / "step7_3d_status.json", status)
    return 0 if status["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
