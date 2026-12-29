"""Honest reporting utilities for QEP feature ablation and ML bake-off."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _best_model_for_feature_set(
    target_results: dict[str, dict[str, dict[str, Any]]],
    feature_set: str,
) -> tuple[str, dict[str, Any]] | tuple[None, None]:
    models = target_results.get(feature_set, {})
    best_name: str | None = None
    best_metrics: dict[str, Any] | None = None
    for name, metrics in models.items():
        if name == "quantile_gbrt":
            continue
        if best_metrics is None or metrics["mae_ms"] < best_metrics["mae_ms"]:
            best_name = name
            best_metrics = metrics
    return best_name, best_metrics


def compute_honest_findings(
    results: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    """Evaluate hypotheses honestly on held-out test metrics without spin.

    For each target (e.g. p50_ms, p95_ms), checks:
      - Does Set C (tonellotto_plus_flatness) beat Set B (tonellotto_2011)?
      - Does best GBRT (lightgbm / xgboost) beat RidgeCV?
      - Head-to-head LightGBM vs XGBoost comparison.
      - Quantile 80% coverage vs nominal 80%.
    """
    findings: dict[str, dict[str, Any]] = {}

    for target, target_results in results.items():
        set_b_model, set_b_metrics = _best_model_for_feature_set(
            target_results, "tonellotto_2011"
        )
        set_c_model, set_c_metrics = _best_model_for_feature_set(
            target_results, "tonellotto_plus_flatness"
        )
        set_cfg_model, set_cfg_metrics = _best_model_for_feature_set(
            target_results, "tonellotto_plus_config"
        )

        if set_cfg_metrics and set_c_metrics:
            flat_beats_mae = set_c_metrics["mae_ms"] < set_cfg_metrics["mae_ms"]
            flat_beats_rho = set_c_metrics["spearman_rho"] > set_cfg_metrics["spearman_rho"]
            flatness_summary = {
                "config_only_best_model": set_cfg_model,
                "config_only_mae_ms": set_cfg_metrics["mae_ms"],
                "config_only_spearman_rho": set_cfg_metrics["spearman_rho"],
                "plus_flatness_best_model": set_c_model,
                "plus_flatness_mae_ms": set_c_metrics["mae_ms"],
                "plus_flatness_spearman_rho": set_c_metrics["spearman_rho"],
                "mae_delta_ms": round(set_c_metrics["mae_ms"] - set_cfg_metrics["mae_ms"], 4),
                "rho_delta": round(
                    set_c_metrics["spearman_rho"] - set_cfg_metrics["spearman_rho"], 4
                ),
                "beats_config_only_on_mae": bool(flat_beats_mae),
                "beats_config_only_on_spearman": bool(flat_beats_rho),
                "verdict": (
                    "Score flatness alone beats config-only on both MAE and Spearman rho."
                    if (flat_beats_mae and flat_beats_rho)
                    else (
                        "Score flatness alone improves only one metric over config-only (mixed)."
                        if (flat_beats_mae or flat_beats_rho)
                        else "Score flatness alone did NOT beat config-only on held-out test."
                    )
                ),
            }
        else:
            flatness_summary = {
                "verdict": "Insufficient results to isolate score flatness vs config-only.",
            }

        if set_b_metrics and set_c_metrics:
            c_beats_b_mae = set_c_metrics["mae_ms"] < set_b_metrics["mae_ms"]
            c_beats_b_rho = set_c_metrics["spearman_rho"] > set_b_metrics["spearman_rho"]
            set_c_summary = {
                "set_b_best_model": set_b_model,
                "set_b_mae_ms": set_b_metrics["mae_ms"],
                "set_b_spearman_rho": set_b_metrics["spearman_rho"],
                "set_c_best_model": set_c_model,
                "set_c_mae_ms": set_c_metrics["mae_ms"],
                "set_c_spearman_rho": set_c_metrics["spearman_rho"],
                "beats_set_b_on_mae": bool(c_beats_b_mae),
                "beats_set_b_on_spearman": bool(c_beats_b_rho),
                "verdict": (
                    "Set C beats Set B on both MAE and Spearman rho."
                    if (c_beats_b_mae and c_beats_b_rho)
                    else (
                        "Set C improves only one metric over Set B (mixed result)."
                        if (c_beats_b_mae or c_beats_b_rho)
                        else "Set C did NOT beat Set B on held-out test metrics."
                    )
                ),
            }
        else:
            set_c_summary = {
                "beats_set_b_on_mae": False,
                "beats_set_b_on_spearman": False,
                "verdict": "Insufficient feature set results to compare Set C vs Set B.",
            }

        set_c_models = target_results.get("tonellotto_plus_flatness", {})
        ridge_metrics = set_c_models.get("ridge")
        lgbm_metrics = set_c_models.get("lightgbm")
        xgb_metrics = set_c_models.get("xgboost")

        gbrt_candidates: list[tuple[str, dict[str, Any]]] = []
        if lgbm_metrics:
            gbrt_candidates.append(("lightgbm", lgbm_metrics))
        if xgb_metrics:
            gbrt_candidates.append(("xgboost", xgb_metrics))

        if ridge_metrics and gbrt_candidates:
            best_gbrt_name, best_gbrt_metrics = min(
                gbrt_candidates, key=lambda pair: pair[1]["mae_ms"]
            )
            gbrt_beats_ridge_mae = best_gbrt_metrics["mae_ms"] < ridge_metrics["mae_ms"]
            gbrt_beats_ridge_rho = (
                best_gbrt_metrics["spearman_rho"] > ridge_metrics["spearman_rho"]
            )
            gbrt_vs_ridge = {
                "ridge_mae_ms": ridge_metrics["mae_ms"],
                "ridge_spearman_rho": ridge_metrics["spearman_rho"],
                "best_gbrt_model": best_gbrt_name,
                "best_gbrt_mae_ms": best_gbrt_metrics["mae_ms"],
                "best_gbrt_spearman_rho": best_gbrt_metrics["spearman_rho"],
                "beats_ridge_on_mae": bool(gbrt_beats_ridge_mae),
                "beats_ridge_on_spearman": bool(gbrt_beats_ridge_rho),
                "verdict": (
                    f"{best_gbrt_name} beats RidgeCV on both MAE and Spearman rho."
                    if (gbrt_beats_ridge_mae and gbrt_beats_ridge_rho)
                    else (
                        f"{best_gbrt_name} improves only one metric over RidgeCV (mixed result)."
                        if (gbrt_beats_ridge_mae or gbrt_beats_ridge_rho)
                        else f"GBRT ({best_gbrt_name}) did NOT beat RidgeCV on held-out test metrics."
                    )
                ),
            }
        else:
            gbrt_vs_ridge = {
                "beats_ridge_on_mae": False,
                "beats_ridge_on_spearman": False,
                "verdict": "Insufficient model results to compare GBRT vs RidgeCV.",
            }

        if lgbm_metrics and xgb_metrics:
            winner = (
                "lightgbm"
                if lgbm_metrics["mae_ms"] <= xgb_metrics["mae_ms"]
                else "xgboost"
            )
            lgbm_vs_xgb: dict[str, Any] = {
                "winner_by_mae": winner,
                "lightgbm_mae_ms": lgbm_metrics["mae_ms"],
                "xgboost_mae_ms": xgb_metrics["mae_ms"],
                "lightgbm_spearman_rho": lgbm_metrics["spearman_rho"],
                "xgboost_spearman_rho": xgb_metrics["spearman_rho"],
            }
        else:
            lgbm_vs_xgb = {"winner_by_mae": None}

        quantile_metrics = set_c_models.get("quantile_gbrt")
        coverage_summary = (
            quantile_metrics.get("coverage_80_pct") if quantile_metrics else None
        )

        findings[target] = {
            "set_c_vs_set_b": set_c_summary,
            "flatness_isolated": flatness_summary,
            "gbrt_vs_ridge": gbrt_vs_ridge,
            "lightgbm_vs_xgboost": lgbm_vs_xgb,
            "quantile_coverage_80_pct": coverage_summary,
        }

    return findings


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render an honest Markdown ablation & bake-off report."""
    lines: list[str] = [
        "# HypoES QEP Feature Ablation & ML Bake-Off Report",
        "",
        f"- **Dataset:** `{report.get('dataset', 'unknown')}`",
        f"- **Split (query-disjoint by `query_id`):** "
        f"train={report['splits']['train_rows']} rows ({report['splits']['train_queries']} queries), "
        f"val={report['splits']['val_rows']} rows ({report['splits']['val_queries']} queries), "
        f"test={report['splits']['test_rows']} rows ({report['splits']['test_queries']} queries)",
        f"- **Seed:** `{report.get('seed', 42)}`",
        f"- **Median query latency (test):** `{report.get('median_query_ms', 0.0):.4f} ms`",
        "",
        "> Held-out `test` split was evaluated once after hyperparameter selection on `val`.",
        "",
    ]

    results = report.get("results", {})
    findings = report.get("honest_findings", {})

    for target, target_results in results.items():
        lines.extend(
            [
                f"## Target: `log1p({target})` (errors reported in ms)",
                "",
                "| Feature Set | Model | MAE (ms) | MAPE (%) | Spearman rho | R^2 | Coverage 80% (%) | Predict (µs) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for feature_set, models in target_results.items():
            for model_name, metrics in models.items():
                cov = metrics.get("coverage_80_pct")
                cov_str = f"{cov:.2f}" if cov is not None else "—"
                pred_us = metrics.get("median_predict_us")
                pred_str = f"{pred_us:.2f}" if pred_us is not None else "—"
                lines.append(
                    f"| `{feature_set}` | `{model_name}` "
                    f"| {metrics['mae_ms']:.4f} "
                    f"| {metrics['mape_pct']:.2f} "
                    f"| {metrics['spearman_rho']:.4f} "
                    f"| {metrics['r2']:.4f} "
                    f"| {cov_str} "
                    f"| {pred_str} |"
                )

        lines.append("")
        target_finding = findings.get(target, {})
        lines.extend(
            [
                f"### Honest Findings — `{target}`",
                f"- **Set C vs. Set B:** {target_finding.get('set_c_vs_set_b', {}).get('verdict', 'N/A')}",
                f"- **Score flatness isolated (Set C vs. Set B+config):** {target_finding.get('flatness_isolated', {}).get('verdict', 'N/A')}",
                f"- **GBRT vs. RidgeCV:** {target_finding.get('gbrt_vs_ridge', {}).get('verdict', 'N/A')}",
            ]
        )
        winner = target_finding.get("lightgbm_vs_xgboost", {}).get("winner_by_mae")
        if winner:
            lines.append(f"- **LightGBM vs. XGBoost (MAE):** `{winner}` won head-to-head on `test`.")
        cov80 = target_finding.get("quantile_coverage_80_pct")
        if cov80 is not None:
            lines.append(
                f"- **Quantile GBRT 80% interval coverage:** `{cov80:.2f}%` (nominal target: `80.00%`)."
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report(
    report: dict[str, Any],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write model_report.json and ablation_table.md into out_dir."""
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / "model_report.json"
    md_path = output_path / "ablation_table.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
    return json_path, md_path
