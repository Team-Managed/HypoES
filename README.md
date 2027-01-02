# HypoES

**Hypothetical indexes for Elasticsearch** — estimate the storage, indexing, and latency impact of mapping changes before paying the cost of rebuilding an index.

> **Status:** v1 Core implemented with verified Elasticsearch 9.0.0 benchmarks on both `NFCorpus` and `FiQA`, plus blind cross-database `ResMLP` vs. `FT-Transformer` evaluation. Next phases: HNSW support, multi-dataset training, Phase 2 (v2 Inference Engine), and Phase 3 (Frontend UI).

## Problem

Evaluating mapping changes in Elasticsearch is expensive and risky:

- **No in-place toggles:** Changing `doc_values`, `norms`, or `index_options` requires creating a new index and reindexing the entire corpus.
- **No production experimentation:** Stability SLAs and data privacy prevent running speculative benchmarks on live clusters.
- **No planner to inject virtual stats into:** Unlike PostgreSQL (HypoPG) or MySQL ([VIDEX](https://www.vldb.org/pvldb/vol18/p5231-zhang.pdf)), Elasticsearch has query rewrites, clause-cost heuristics (`matchCost()`), dynamic pruning (block-max MaxScore), and an optimizer in ES|QL—but for lexical Query DSL/Lucene search, there is no general-purpose cost-based planner to intercept with virtual index statistics.

## How It Works

Instead of intercepting a cost-based query planner, HypoES separates virtual configuration state from estimation:

1. **Virtual Index Registry** — stores proposed mapping diffs (`doc_values`, `norms`, `index_options`) without modifying Elasticsearch.
2. **Read-Only Stats Collector** — enforces `GET`-only requests to produce an immutable `snapshot.json`.
3. **Hybrid Estimator** — combines analytical Lucene bounds, lab sampling, and ML query-efficiency prediction with explicit uncertainty ranges.
4. **Read-Only MCP Server (`stdio`)** — exposes 4 read-only tools via `mcp 2.x` `MCPServer` so LLM agents can run what-if checks with zero cluster write access.

See the editable diagrams in [docs/hypoes-architecture.excalidraw](docs/hypoes-architecture.excalidraw) and [docs/hypoes-ml-pipeline.excalidraw](docs/hypoes-ml-pipeline.excalidraw).

## Costs Measured

Unlike PostgreSQL/MySQL's abstract unitless planner score, HypoES estimates and benchmarks **concrete physical costs**:

- **Storage cost (bytes):** disk space added or removed by `doc_values`, `norms`, and `index_options`.
- **Indexing cost (`docs/sec`):** write overhead and ingest throughput impact of building extra index structures.
- **Search latency cost (`p50` / `p95` / `p99` ms):** real wall-clock execution time across `bm25_only`, `bm25_plus_sort`, and `bm25_plus_agg` queries.

## v1 Design Summary

- **Stack:** Python 3.11 (CLI + `mcp 2.x` `MCPServer` `stdio` server + inline `joblib` models; no separate FastAPI server in v1).
- **Config knobs:** `doc_values` (`true` / `false`) on structured fields; `norms` (`true` / `false`) and `index_options` (`docs` | `freqs` | `positions`) on analyzed `text` fields.
- **Search type:** Lexical BM25 full-text search (vector/kNN and `index.sort` are deferred).
- **Datasets (real BEIR + derived metadata only, no synthetic fields):**
  - `FiQA` (57,638 docs, pooled `train+dev+test` queries) — primary ML benchmark
  - `NFCorpus` (3,633 docs, short medical keyword queries) — fast check & out-of-domain validation
  - Derived fields: `title_len`, `text_len`, `doc_len_bucket`, `has_numbers`
- **Benchmarking (isolated Elasticsearch 9.x via Docker/Podman):** Full 12-index Cartesian grid (`doc_values` × `norms` × `index_options`) across `bm25_only`, `bm25_plus_sort`, and `bm25_plus_agg`. Warm latency labels measured with `time.perf_counter_ns()`; `profile: true` runs in a separate pass.
- **ML evaluation (model bake-off):** Rather than guessing one model upfront, all candidates compete on the exact same query-disjoint `70/15/15` split and dual primary targets (`log1p(p50_ms)` and `log1p(p95_ms)`). Feature ablation progresses from `df`-only → [Tonellotto et al. 2011](https://www.dcs.gla.ac.uk/~craigm/publications/tonellotto2011predictors.pdf) → + score flatness & config flags across Baseline → Ridge → LightGBM vs. XGBoost → Quantile GBRT (`p10`/`p50`/`p90`), scored on Spearman ρ, MAE/MAPE (ms), R², 80% interval coverage, and inference time (`µs`).

## Roadmap

1. **Phase 1 — v1 Core:** Lab ES 9.x + BEIR loader → `GET`-only snapshot collector → Registry, Estimator & Rules → `MCPServer` (`stdio`) → 12-index benchmark → ML bake-off.
2. **Phase 2 — v2 Inference Engine:** Dedicated FastAPI serving runtime (OOD gating, LRU cache, batch prediction, atomic swap/rollback).
3. **Phase 3 — Frontend / Demo UI:** Thin read-only visualization layer (last phase).

## Preliminary Results (`NFCorpus`, Elasticsearch 9.0.0)

Captured on a single-node isolated ES 9.0.0 container (3,633 docs, real 2-word median medical keyword queries, `26,022` measured rows, strict query-disjoint `70/15/15` split).

### Storage Estimation (`base = 5.68 MiB`, `9 / 11` within `[low, high]` band)

| Change vs. Baseline | Actual Δ | % of Index | Predicted `[Low, High]` | In Band? | Capability Trade-Off |
| :--- | ---: | ---: | :---: | :---: | :--- |
| `doc_values: true → false` | `-7.0 KiB` | `-0.1%` | `[-9.7, -5.2] KiB` | **YES** | breaks sort/agg |
| `norms: true → false` | `-11.7 KiB` | `-0.2%` | `[-8.3, -6.0] KiB` | NO | disables BM25 length norm |
| `index_options: positions → freqs` | `-1,014.0 KiB` | `-17.4%` | `[-2.80 MiB, -832.5 KiB]` | **YES** | breaks phrase queries |
| `index_options: positions → docs` | `-1.18 MiB` | `-20.7%` | `[-3.79 MiB, -1.08 MiB]` | **YES** | disables TF & phrase scoring |
| Combined `io_docs` / `io_freqs` (6 configs) | `-1.01` to `-1.23 MiB` | `-17.6%` to `-21.6%` | within bounds | **6 / 6 YES** | per flags above |

### Predicted vs. Actual Latency (`test` = 3,901 rows / 485 unseen queries, `LightGBM`)

| Index | Mode | n | Actual `p50` | Pred `p50` | Δ | Actual `p95` | Pred `p95` | Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dv1_n1_io_docs` | `bm25_only` | 485 | 7.44 ms | 7.77 ms | +0.34 ms | 9.11 ms | 9.46 ms | +0.35 ms |
| `dv1_n1_io_docs` | `bm25_plus_agg` | 485 | 4.57 ms | 5.02 ms | +0.45 ms | 5.17 ms | 6.03 ms | +0.86 ms |
| `dv1_n1_io_docs` | `bm25_plus_sort` | 485 | 7.40 ms | 8.06 ms | +0.66 ms | 8.84 ms | 9.87 ms | +1.02 ms |
| `dv1_n1_io_freqs` | `bm25_only` | 485 | 5.39 ms | 5.50 ms | +0.11 ms | 6.47 ms | 6.85 ms | +0.38 ms |
| `dv1_n1_io_freqs` | `bm25_plus_agg` | 485 | 13.58 ms | 13.77 ms | +0.20 ms | 15.95 ms | 16.86 ms | +0.91 ms |
| `dv1_n1_io_freqs` | `bm25_plus_sort` | 485 | 8.95 ms | 9.64 ms | +0.69 ms | 10.81 ms | 11.36 ms | +0.54 ms |
| `dv1_n1_io_positions` | `bm25_only` | 485 | 9.48 ms | 9.71 ms | +0.23 ms | 11.16 ms | 11.40 ms | +0.24 ms |
| `dv1_n1_io_positions` | `bm25_plus_agg` | 21 | 18.63 ms | 19.17 ms | +0.54 ms | 21.50 ms | 23.75 ms | +2.25 ms |
| `dv1_n1_io_positions` | `bm25_plus_sort` | 485 | 9.16 ms | 9.38 ms | +0.22 ms | 10.73 ms | 10.82 ms | +0.09 ms |

- **Overall held-out test metrics (`tonellotto_plus_config` / `flatness`):** `p50` Spearman **`0.7447`**, `R² = 0.4739`, MAE `2.31 ms`, 80% coverage **`78.70%`**; `p95` Spearman **`0.7014`**, `R² = 0.1776`, MAE `3.60 ms`, 80% coverage **`79.08%`**.
- **Inference speedup:** `1.38–2.67 µs` per query vs. `8,066 µs` median real query (**~3,000×–5,800× faster**).
- **Honest finding:** Workload + index-config flags (`requires_sort`, `requires_agg`, `doc_values`, `norms`, `index_options`) drove the **`0.34 → 0.745` ρ** jump; **score flatness isolated** did not improve `p50` (`2.319` vs `2.309 ms`) and gave only `+0.0006` ρ on `p95` at 3.6k docs.

### Offline Block-Max MaxScore Simulation (`block_size=128`, `top_k=10`, zero ES required)

| Config | Queries | Blocks Skipped | Block Skip % | Docs Scored / Total | Doc Prune % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline (norms=True, positions)` | 3,237 | `606 / 55,677` | `1.1%` | `6,203,309 / 6,306,107` | `1.6%` |
| `norms_off (norms=False, positions)` | 3,237 | `586 / 55,677` | `1.1%` | `6,207,915 / 6,306,107` | `1.6%` |
| `io_docs (norms=True, docs)` | 3,237 | `636 / 55,677` | `1.1%` | `6,198,218 / 6,306,107` | `1.7%` |
| `norms_off+io_docs` | 3,237 | `1,184 / 55,677` | `2.1%` | `5,949,488 / 6,306,107` | `5.7%` |

- **Why this explains the ML ablation:** At `3,633` docs with Lucene's 128-doc block size, dynamic pruning only skips `~1.1%` of blocks — explaining why `score flatness` barely moved latency on `NFCorpus`.

## `FiQA` Replication & Cross-Database Results (Elasticsearch 9.0.0)

Captured on the same ES 9.0.0 container (`57,638` docs, 12-index grid, `9,600` measured rows across 400 queries, query-disjoint split: train=`6,720`, val=`1,440`, test=`1,440`, median `p50` = `12.50 ms`).

- **Storage estimation (zero-shot, no ML training):** **`9 / 11` within `[low, high]` band** (`base = 49.38 MiB`). All 8 `io_docs` / `io_freqs` configs were in band (`-8.46` to `-11.21 MiB`), plus `dv0_n0_io_positions` (`-242.9 KiB` actual vs `-211.1 KiB` mid). The 2 misses (`dv0_n1_io_positions`, `dv1_n0_io_positions`) had different segment merge counts than the baseline.
- **In-domain latency (`LightGBM`, unseen queries):**
  - `p50` (`tonellotto_plus_config`): `MAE = 3.72 ms`, **`ρ = 0.7215`**, **`R² = 0.4606`**, `cov80 = 75.21%` (`12.4–22.5 µs/query`).
  - `p95` (`tonellotto_plus_flatness`): `MAE = 4.69 ms`, **`ρ = 0.6953`**, **`R² = 0.4041`**, `cov80 = 75.28%`.
  - Score flatness isolated remained null on `p50` and added only `+0.0004` ρ on `p95`.

### Blind Cross-Database Test (`ResMLP` vs. `FT-Transformer`, scale-invariant ratios)

Trained on **1 database only**, tested blind on the **other database** (pure NumPy implementations verified by finite-difference gradient checks: `ResMLP max_err = 5.19e-11`, `FT-Transformer max_err = 7.76e-09`).

| Direction | Target / Mode | `ResMLP` MAE | `FT-T` MAE | `ResMLP` ρ | `FT-T` ρ | `ResMLP` cov80 | `FT-T` cov80 | `ResMLP` µs/q | `FT-T` µs/q |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA → NFCorpus` | `p50` zero-shot | **4.69 ms** | 8.16 ms | **0.187** | 0.092 | **52.0%** | 31.5% | **12.2** | 98.1 |
| `FiQA → NFCorpus` | `p50` few-shot (30q) | **3.57 ms** | 4.04 ms | **0.187** | 0.092 | **66.7%** | 59.3% | **12.2** | 98.1 |
| `FiQA → NFCorpus` | `p95` zero-shot | **6.11 ms** | 10.28 ms | **0.174** | 0.040 | **57.1%** | 41.0% | **10.2** | 74.8 |
| `FiQA → NFCorpus` | `p95` few-shot (30q) | **5.07 ms** | 5.94 ms | **0.174** | 0.040 | **69.0%** | 58.1% | **10.2** | 74.8 |
| `NFCorpus → FiQA` | `p50` zero-shot | **5.45 ms** | 5.76 ms | 0.179 | **0.182** | **76.7%** | 56.3% | **7.1** | 67.9 |
| `NFCorpus → FiQA` | `p95` zero-shot | **6.67 ms** | 7.32 ms | **0.176** | 0.119 | **79.8%** | 55.7% | **9.1** | 91.2 |

- **`ResMLP` (`p10/p50/p90` pinball loss) won** across accuracy, coverage, and speed (`6–10×` faster than `FT-Transformer`), and also beat `Ridge`, `LightGBM`, `XGBoost`, and `MLPRegressor` on `FiQA → NFCorpus` few-shot.
- **`FT-Transformer` `[CLS]` attention** independently highlighted the same dominant features (`index_options`, `requires_agg`, `requires_sort`, `query_len`).
- **Ratio calibration (`actual / predicted` on 30 probe queries)** cut `FiQA → NFCorpus` `FT-T` `p50` MAE from `8.16 → 4.04 ms` without overshoot on `NFCorpus → FiQA` (`ratio = 1.03`).

## Repository Structure (After v1 Implementation)

```text
HypoES/
├── README.md
├── pyproject.toml                       # Python 3.11 deps & pytest config
├── docker-compose.yml                   # Isolated single-node Elasticsearch 9.x lab
├── docs/
│   ├── hld.md                           # High-Level Design
│   ├── lld.md                           # Low-Level Design
│   ├── feature-engineering.md           # Offline BM25 feature formulas & edge cases
│   ├── tickets.md                       # Real-data-first build order & ticket index
│   ├── hypoes-architecture.excalidraw   # System architecture diagram
│   └── hypoes-ml-pipeline.excalidraw    # ML pipeline diagram
├── specs/                               # Per-feature specifications (01-06)
├── hypoes/                              # Core package (v1)
│   ├── __init__.py
│   ├── __main__.py
│   ├── registry.py                      # Virtual Index Registry (diffs + SHA-256 IDs)
│   ├── snapshot.py                      # Immutable Snapshot schema & atomic save/load
│   ├── collector.py                     # Strict GET-only ES metadata & stats collector
│   ├── estimator.py                     # Analytical doc_values/norms/index_options bounds
│   ├── rules.py                         # Deterministic rule_based_v1 recommendation layer
│   ├── mcp_server.py                    # 4-tool read-only MCPServer (stdio)
│   └── cli.py                           # CLI: snapshot, evaluate, serve-mcp
├── experiments/                         # Lab benchmarking & ML bake-off
│   ├── beir_loader/                     # Streaming BEIR loader + 4 derived fields
│   │   ├── loader.py                    # FiQA (pooled), NFCorpus
│   │   └── indexer.py                   # Guardrailed bulk indexer (hypoes_lab_*)
│   ├── benchmark/                       # Isolated ES 9.x runner
│   │   ├── grid.py                      # 12-index Cartesian config matrix
│   │   └── runner.py                    # Warm ns timing labels + separate profile pass
│   ├── qep/                             # Query efficiency prediction (BM25 / MaxScore)
│   │   ├── features.py                  # Sets A (df), B (Tonellotto), C (+ flatness)
│   │   ├── train.py                     # Query-disjoint split + Ridge/LGBM/XGB/Quantile
│   │   └── report.py                    # model_report.json & ablation_table.md
│   └── simulator/                       # Offline Lucene-style Block-Max MaxScore sim
│       └── block_max.py                 # blocks_skipped & docs_scored across configs
├── snapshots/                           # Captured immutable ES snapshots (gitignored)
├── artifacts/                           # Labels, profiles, metrics, joblib models (gitignored)
├── tests/                               # Unit tests for core & ML invariants
│   ├── test_registry.py
│   ├── test_collector.py
│   ├── test_estimator.py
│   ├── test_rules.py
│   ├── test_mcp_server.py
│   ├── test_beir_guardrail.py
│   └── test_qep.py
└── .scratch/hypoes-v1/issues/           # Local tracer-bullet tickets (gitignored)
```

## Documentation

| Document | Purpose |
| :--- | :--- |
| [docs/hld.md](docs/hld.md) | High-Level Design and architectural positioning |
| [docs/lld.md](docs/lld.md) | Module contracts, schemas, formulas, and safety guards |
| [docs/feature-engineering.md](docs/feature-engineering.md) | Offline BM25 feature formulas, Sets A/B/C, and edge cases |
| [docs/tickets.md](docs/tickets.md) | Ordered build plan (real-data-first, zero fixtures) |
| [specs/](specs/) | Focused specs for each v1 feature |
| [.scratch/hypoes-v1/issues/](.scratch/hypoes-v1/issues/) | Actionable tickets with acceptance criteria and dependencies |

## Limitations

- **WAND vs. Block-Max MaxScore:** Predictor correlations in [Tonellotto, Macdonald & Ounis (2011)](https://www.dcs.gla.ac.uk/~craigm/publications/tonellotto2011predictors.pdf) were validated on WAND dynamic pruning. Modern Elasticsearch/Lucene uses block-max MaxScore, so feature strength is empirically re-validated rather than assumed to transfer.
- **Uncertainty:** Estimates return ranges/intervals alongside explicit limitations. Segment merge amplification, GC cliffs, and cold OS page-cache effects may require a physical build to measure reliably.
- **Decision layer:** v1 uses deterministic rules (`rule_based_v1`), not reinforcement learning.
- **Single-corpus cross-DB transfer:** Even the best model (`ResMLP`) achieved negative `R²` (`-0.04` to `-0.12`) and weak ranking (`ρ ≈ 0.18`) when trained on only 1 database and evaluated blind on another. Generalizing across unfamiliar databases/engines requires pooling multiple diverse corpora and workloads (plus conformal calibration).

## References

- Zhang et al., *VIDEX: Disaggregated Virtual Index Execution for Cloud-Native Databases*, PVLDB Vol. 18 — [PDF](https://www.vldb.org/pvldb/vol18/p5231-zhang.pdf)
- Tonellotto, Macdonald & Ounis (2011), *Query Efficiency Prediction for Dynamic Pruning* — [PDF](https://www.dcs.gla.ac.uk/~craigm/publications/tonellotto2011predictors.pdf)
- Gorishniy et al. (NeurIPS 2021), *Revisiting Deep Learning Models for Tabular Data* — [arXiv:2106.11959](https://arxiv.org/abs/2106.11959)
- Hilprecht & Binnig (PVLDB 2022), *Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction* — [PDF](https://www.vldb.org/pvldb/vol15/p2361-hilprecht.pdf)
