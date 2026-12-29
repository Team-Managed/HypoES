# Spec 06 — QEP Feature Ablation, ML Bake-Off & Benchmark Report

## Goal
Test empirically whether Tonellotto, Macdonald & Ounis (2011) query-efficiency features — and Karl-Gustav Kallasmaa's **score-flatness** feature — predict real Lucene **block-max MaxScore** BM25 latency without executing the query, and compare HypoES's estimates against real lab ES benchmarks.

## User / Caller Outcomes
- Run one reproducible pipeline over `fiqa` (primary) and `nfcorpus` (OOD check) to produce:
  - Feature ablation table: **Set A (`df`-only)** vs. **Set B (Tonellotto 2011)** vs. **Set C (Tonellotto + Score Flatness + config flags)**.
  - **Primary targets (both):** `log1p(p50_ms)` (typical latency) **and** `log1p(p95_ms)` (tail latency — what matters most in production). Reports errors back in ms.
  - **Model bake-off:** **Mean/DF-only Baseline** → **Ridge Regression** → **LightGBM** vs. **XGBoost** (compared head-to-head!) → **Quantile GBRT (`p10`/`p50`/`p90`)**.
  - Honest evaluation report (`model_report.json` + `ablation_table.md`) plus saved `joblib` artifacts for simple inline v1 prediction.
  - Real vs. predicted comparison wired into `compare_to_benchmark`.

## Inputs & Outputs
- **Inputs:** `labels.jsonl`, `index_metrics.json`, and term statistics from Spec 05.
- **Outputs:** `model_report.json` (`spearman_rho`, `mae_ms`, `mape_pct`, `r2`, `coverage_80_pct`, `median_predict_us` vs. `median_query_ms`), `ablation_table.md`, and saved `joblib` model files.

## Invariants & Edge Cases
- Strict **query-disjoint `70/15/15` split** keyed on `query_id` — paired `dv_on`/`dv_off` rows for a query never span train and test.
- Held-out `test` split is touched **once** after hyperparameter selection on `val`.
- Score-flatness features handle 1-term queries and identical term `maxScore` values without `NaN` or divide-by-zero errors.
- Honest reporting: if Set C fails to beat Set B or GBRT fails to beat Ridge, report that finding directly without tuning on the test split.

## Out of Scope
- Dedicated v2 inference engine (caching, OOD abstain gate, ONNX, atomic swap/rollback).
- Drift-triggered retraining loop (CFPT / TabAutoDrift).
- Frontend / Demo UI (last phase).

## Dependencies
- Spec 04 (MCP `compare_to_benchmark` consumer), Spec 05 (`labels.jsonl` + `index_metrics.json`).
