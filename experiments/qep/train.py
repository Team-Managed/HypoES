"""Query-disjoint split and 4-model QEP latency bake-off pipeline.

Targets (both evaluated in log1p space, reported back in ms):
  - log1p(p50_ms)
  - log1p(p95_ms)

Models compared across Feature Sets A (df_only), B (tonellotto_2011), and
C (tonellotto_plus_flatness):
  1. mean_baseline
  2. df_linear_baseline (OLS on Set A)
  3. ridge (StandardScaler + RidgeCV)
  4. lightgbm (LGBMRegressor tuned on val)
  5. xgboost (XGBRegressor tuned on val)
  6. quantile_gbrt (LightGBM quantile p10/p50/p90, reporting 80% coverage)

Invariant: held-out test split is touched ONCE after tuning on val.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from experiments.qep.features import (
    FEATURE_SETS,
    SET_A_FEATURES,
    CorpusIndexStats,
    extract_features,
)
from experiments.qep.report import compute_honest_findings, write_report

TARGETS: tuple[str, ...] = ("p50_ms", "p95_ms")
DEFAULT_SEED = 42


def split_by_query_id(
    rows: list[dict[str, Any]],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into train/val/test strictly by query_id (zero leakage).

    All index configs and query modes sharing a query_id stay in the same split.
    """
    total_frac = train_frac + val_frac + test_frac
    if not math.isclose(total_frac, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}")
    if train_frac <= 0 or val_frac <= 0 or test_frac <= 0:
        raise ValueError("All split fractions must be strictly positive")

    unique_qids = sorted({str(row["query_id"]) for row in rows})
    if len(unique_qids) < 3:
        raise ValueError(
            f"Need at least 3 unique query_ids for a 3-way split, got {len(unique_qids)}"
        )

    rng = random.Random(seed)
    rng.shuffle(unique_qids)

    n_total = len(unique_qids)
    n_train = max(1, int(round(n_total * train_frac)))
    n_val = max(1, int(round(n_total * val_frac)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    train_qids = set(unique_qids[:n_train])
    val_qids = set(unique_qids[n_train : n_train + n_val])
    test_qids = set(unique_qids[n_train + n_val :])

    train_rows = [r for r in rows if str(r["query_id"]) in train_qids]
    val_rows = [r for r in rows if str(r["query_id"]) in val_qids]
    test_rows = [r for r in rows if str(r["query_id"]) in test_qids]
    return train_rows, val_rows, test_rows


def _load_labels_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def _load_corpus_documents(path: str | Path) -> list[tuple[str, str]]:
    """Load corpus documents from JSONL ({_id|id|doc_id, title, text})."""
    docs: list[tuple[str, str]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            doc_id = str(obj.get("_id") or obj.get("id") or obj.get("doc_id"))
            title = str(obj.get("title", ""))
            text = str(obj.get("text", ""))
            docs.append((doc_id, f"{title} {text}".strip()))
    return docs


def _build_feature_rows(
    label_records: list[dict[str, Any]],
    corpus_stats: CorpusIndexStats,
    index_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    indices_meta = index_metrics.get("indices", {}) if index_metrics else {}
    rows: list[dict[str, Any]] = []

    for rec in label_records:
        idx_name = rec.get("index_name", "")
        idx_meta = indices_meta.get(idx_name, {})
        cardinality = int(idx_meta.get("doc_count", corpus_stats.doc_count))
        num_segments = int(rec.get("num_segments", idx_meta.get("segment_count", 1)))

        mode_str = str(rec.get("mode", "bm25_only"))
        feats = extract_features(
            query_text=str(rec.get("query_text", "")),
            corpus_stats=corpus_stats,
            doc_values_enabled=bool(rec.get("doc_values", True)),
            norms_enabled=bool(rec.get("norms", True)),
            index_options=str(rec.get("index_options", "positions")),
            num_segments=num_segments,
            top_k=int(rec.get("top_k", 10)),
            cardinality=cardinality,
            requires_sort=(mode_str == "bm25_plus_sort"),
            requires_agg=(mode_str == "bm25_plus_agg"),
            feature_set="tonellotto_plus_flatness",
        )
        row: dict[str, Any] = {
            "query_id": str(rec["query_id"]),
            "index_name": idx_name,
            "mode": str(rec.get("mode", "bm25_only")),
            "p50_ms": float(rec["p50_ms"]),
            "p95_ms": float(rec["p95_ms"]),
        }
        row.update(feats)
        rows.append(row)

    return rows


def _compute_regression_metrics(
    y_true_ms: Any,
    y_pred_ms: Any,
) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, r2_score

    y_true = np.asarray(y_true_ms, dtype=float)
    y_pred = np.clip(np.asarray(y_pred_ms, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    denom = np.maximum(np.abs(y_true), 1e-6)
    mape = float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0

    rho_val = spearmanr(y_true, y_pred).statistic
    rho = float(rho_val) if rho_val is not None and math.isfinite(float(rho_val)) else 0.0

    return {
        "mae_ms": round(mae, 6),
        "mape_pct": round(mape, 4),
        "spearman_rho": round(rho, 6),
        "r2": round(r2, 6),
    }


def _measure_predict_us(predict_fn: Any, x_test: Any) -> float:
    """Measure median per-row inference latency in microseconds."""
    import numpy as np

    n_rows = len(x_test)
    if n_rows == 0:
        return 0.0
    timings_us: list[float] = []
    # Run 5 timed repeats to stabilize median measurement.
    for _ in range(5):
        t0 = time.perf_counter_ns()
        predict_fn(x_test)
        elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
        timings_us.append(elapsed_us / n_rows)
    return round(float(np.median(timings_us)), 4)


def run_bakeoff(
    labels_path: str | Path,
    corpus_path: str | Path,
    out_dir: str | Path,
    dataset: str = "unknown",
    index_metrics_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run the full QEP ablation and 4-model bake-off pipeline."""
    import joblib
    import lightgbm as lgb
    import numpy as np
    import xgboost as xgb
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    output_path = Path(out_dir)
    models_dir = output_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    docs = _load_corpus_documents(corpus_path)
    corpus_stats = CorpusIndexStats.from_documents(docs)
    label_records = _load_labels_jsonl(labels_path)
    index_metrics = (
        json.loads(Path(index_metrics_path).read_text(encoding="utf-8"))
        if index_metrics_path
        else None
    )

    rows = _build_feature_rows(label_records, corpus_stats, index_metrics=index_metrics)
    train_rows, val_rows, test_rows = split_by_query_id(rows, seed=seed)

    results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    median_query_ms = float(np.median([r["p50_ms"] for r in test_rows]))

    def _matrix(split_rows: list[dict[str, Any]], cols: tuple[str, ...]) -> Any:
        return np.asarray([[r[c] for c in cols] for r in split_rows], dtype=float)

    for target in TARGETS:
        y_train_ms = np.asarray([r[target] for r in train_rows], dtype=float)
        y_val_ms = np.asarray([r[target] for r in val_rows], dtype=float)
        y_test_ms = np.asarray([r[target] for r in test_rows], dtype=float)

        y_train_log = np.log1p(np.clip(y_train_ms, 0.0, None))
        y_val_log = np.log1p(np.clip(y_val_ms, 0.0, None))

        target_results: dict[str, dict[str, dict[str, Any]]] = {}

        for feature_set_name, feature_cols in FEATURE_SETS.items():
            print(
                f"[qep] Training target={target} | feature_set={feature_set_name} "
                f"({len(feature_cols)} features, train={len(train_rows)}, "
                f"val={len(val_rows)}, test={len(test_rows)})",
                flush=True,
            )
            x_train = _matrix(train_rows, feature_cols)
            x_val = _matrix(val_rows, feature_cols)
            x_test = _matrix(test_rows, feature_cols)

            set_results: dict[str, dict[str, Any]] = {}

            # 1. Mean baseline
            train_mean_log = float(np.mean(y_train_log))
            mean_pred_fn = lambda x, m=train_mean_log: np.full(len(x), m, dtype=float)
            mean_pred_ms = np.expm1(np.clip(mean_pred_fn(x_test), 0.0, None))
            set_results["mean_baseline"] = {
                **_compute_regression_metrics(y_test_ms, mean_pred_ms),
                "median_predict_us": _measure_predict_us(mean_pred_fn, x_test),
                "coverage_80_pct": None,
            }

            # 2. DF-only linear regression baseline (always on Set A)
            x_train_df = _matrix(train_rows, SET_A_FEATURES)
            x_test_df = _matrix(test_rows, SET_A_FEATURES)
            df_lin = LinearRegression()
            df_lin.fit(x_train_df, y_train_log)
            df_pred_ms = np.expm1(np.clip(df_lin.predict(x_test_df), 0.0, None))
            set_results["df_linear_baseline"] = {
                **_compute_regression_metrics(y_test_ms, df_pred_ms),
                "median_predict_us": _measure_predict_us(df_lin.predict, x_test_df),
                "coverage_80_pct": None,
            }

            # 3. RidgeCV (StandardScaler + RidgeCV)
            ridge = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-3, 3, 25)),
            )
            ridge.fit(x_train, y_train_log)
            ridge_pred_ms = np.expm1(np.clip(ridge.predict(x_test), 0.0, None))
            set_results["ridge"] = {
                **_compute_regression_metrics(y_test_ms, ridge_pred_ms),
                "median_predict_us": _measure_predict_us(ridge.predict, x_test),
                "coverage_80_pct": None,
            }
            joblib.dump(
                ridge, models_dir / f"{target}_{feature_set_name}_ridge.joblib"
            )

            # 4. LightGBM (tuned strictly on val; test evaluated once)
            lgbm_grid = [
                {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 10},
                {"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20},
                {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5},
            ]
            best_lgbm = None
            best_lgbm_val_mae = float("inf")
            for params in lgbm_grid:
                model = lgb.LGBMRegressor(
                    random_state=seed,
                    verbose=-1,
                    **params,
                )
                model.fit(x_train, y_train_log)
                val_pred_ms = np.expm1(np.clip(model.predict(x_val), 0.0, None))
                val_mae = float(np.mean(np.abs(y_val_ms - val_pred_ms)))
                if val_mae < best_lgbm_val_mae:
                    best_lgbm_val_mae = val_mae
                    best_lgbm = model

            assert best_lgbm is not None
            lgbm_pred_ms = np.expm1(np.clip(best_lgbm.predict(x_test), 0.0, None))
            set_results["lightgbm"] = {
                **_compute_regression_metrics(y_test_ms, lgbm_pred_ms),
                "median_predict_us": _measure_predict_us(best_lgbm.predict, x_test),
                "coverage_80_pct": None,
            }
            joblib.dump(
                best_lgbm, models_dir / f"{target}_{feature_set_name}_lightgbm.joblib"
            )

            # 5. XGBoost (tuned strictly on val; test evaluated once)
            xgb_grid = [
                {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
                {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8},
                {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 2, "subsample": 1.0},
            ]
            best_xgb = None
            best_xgb_val_mae = float("inf")
            for params in xgb_grid:
                model = xgb.XGBRegressor(
                    random_state=seed,
                    verbosity=0,
                    n_jobs=1,
                    **params,
                )
                model.fit(x_train, y_train_log)
                val_pred_ms = np.expm1(np.clip(model.predict(x_val), 0.0, None))
                val_mae = float(np.mean(np.abs(y_val_ms - val_pred_ms)))
                if val_mae < best_xgb_val_mae:
                    best_xgb_val_mae = val_mae
                    best_xgb = model

            assert best_xgb is not None
            xgb_pred_ms = np.expm1(np.clip(best_xgb.predict(x_test), 0.0, None))
            set_results["xgboost"] = {
                **_compute_regression_metrics(y_test_ms, xgb_pred_ms),
                "median_predict_us": _measure_predict_us(best_xgb.predict, x_test),
                "coverage_80_pct": None,
            }
            joblib.dump(
                best_xgb, models_dir / f"{target}_{feature_set_name}_xgboost.joblib"
            )

            # 6. Quantile GBRT (p10 / p50 / p90) with 80% interval coverage
            q_models: dict[str, Any] = {}
            for alpha_key, alpha in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
                q_model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=alpha,
                    n_estimators=150,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=10,
                    random_state=seed,
                    verbose=-1,
                )
                q_model.fit(x_train, y_train_log)
                q_models[alpha_key] = q_model

            p10_ms = np.expm1(np.clip(q_models["p10"].predict(x_test), 0.0, None))
            p50_ms = np.expm1(np.clip(q_models["p50"].predict(x_test), 0.0, None))
            p90_ms = np.expm1(np.clip(q_models["p90"].predict(x_test), 0.0, None))
            coverage_80 = float(
                np.mean((y_test_ms >= p10_ms) & (y_test_ms <= p90_ms)) * 100.0
            )
            set_results["quantile_gbrt"] = {
                **_compute_regression_metrics(y_test_ms, p50_ms),
                "median_predict_us": _measure_predict_us(q_models["p50"].predict, x_test),
                "coverage_80_pct": round(coverage_80, 2),
            }
            print(
                f"[qep] Done target={target} | {feature_set_name} | "
                f"ridge_mae={set_results['ridge']['mae_ms']:.3f}ms "
                f"lgbm_mae={set_results['lightgbm']['mae_ms']:.3f}ms "
                f"xgb_mae={set_results['xgboost']['mae_ms']:.3f}ms "
                f"cov80={coverage_80:.1f}%",
                flush=True,
            )
            joblib.dump(
                q_models,
                models_dir / f"{target}_{feature_set_name}_quantile_gbrt.joblib",
            )

            target_results[feature_set_name] = set_results

        results[target] = target_results

    report: dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "targets": list(TARGETS),
        "splits": {
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "train_queries": len({r["query_id"] for r in train_rows}),
            "val_queries": len({r["query_id"] for r in val_rows}),
            "test_queries": len({r["query_id"] for r in test_rows}),
        },
        "median_query_ms": round(median_query_ms, 6),
        "results": results,
        "honest_findings": compute_honest_findings(results),
    }

    write_report(report, output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train, ablate, and report HypoES QEP latency models."
    )
    parser.add_argument("--labels", required=True, help="Path to labels.jsonl")
    parser.add_argument("--corpus", required=True, help="Path to BEIR corpus JSONL")
    parser.add_argument("--out", required=True, help="Output directory for report and models")
    parser.add_argument("--dataset", default="unknown", help="Dataset name (e.g. fiqa, nfcorpus)")
    parser.add_argument("--index-metrics", default=None, help="Optional path to index_metrics.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    report = run_bakeoff(
        labels_path=args.labels,
        corpus_path=args.corpus,
        out_dir=args.out,
        dataset=args.dataset,
        index_metrics_path=args.index_metrics,
        seed=args.seed,
    )
    print(json.dumps(report["honest_findings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
