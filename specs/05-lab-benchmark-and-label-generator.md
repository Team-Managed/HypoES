# Spec 05 — Isolated Lab Benchmark & Latency Label Generator

## Goal
Stand up a single isolated **Elasticsearch 9.x** lab instance (Docker Compose), ingest tiered BEIR datasets using streaming bulk writes, and generate clean, high-resolution `(query_features, measured_latency_ms)` ground-truth labels and index metrics — because BEIR does not include query execution times.

## User / Caller Outcomes
- Smoke-test end-to-end on **BEIR `SciFact`** (5,183 docs) in minutes.
- Collect primary ML training/evaluation data on **BEIR `FiQA`** (57,638 docs, pooling `train+dev+test` queries since latency labels don't need `qrels`).
- Collect out-of-domain sanity-check data on **BEIR `NFCorpus`** (3,633 docs), with optional subsampled `MS MARCO` slice if `FiQA` stays too flat in RAM.
- Inspect real `doc_values`, `norms`, and `index_options` size, ingest throughput, and Lucene `profile: true` breakdowns.

## Inputs & Outputs
- **Inputs:** BEIR dataset key, **full Cartesian grid** (`doc_values` [2] × `norms` [2] × `index_options` [3] = **12 indexes per dataset**) to capture interaction effects, lab ES URL.
- **Query modes timed per index:** `bm25_only`, `bm25_plus_sort`, and `bm25_plus_agg`.
- **Outputs:**
  - `manifest.json` (documents derived metadata: `title_len`, `text_len`, `doc_len_bucket`, `has_numbers` — zero synthetic fields)
  - `index_metrics.json` (ingest rate, store size, segment count, per-field bytes)
  - `labels.jsonl` (repeated warm runs timed via `time.perf_counter_ns()`)
  - `profiles.jsonl` (separate `profile: true` pass)
  - `env_manifest.json` (ES/Lucene version, CPU, RAM, JVM heap, OS)

## Invariants & Edge Cases
- Bulk writer refuses non-localhost hosts (unless `--allow-remote-lab` is passed) and refuses any index name not prefixed with `hypoes_lab_`.
- Corpus ingestion uses streaming generators (`streaming_bulk`), never loading the entire corpus into RAM.
- Warmup runs (`N_warmup = 3`) are discarded before timing `R = 10` warm runs with `time.perf_counter_ns()` (because ES `took` is integer ms).
- `profile: true` runs in a **separate** pass so profiling overhead never pollutes `labels.jsonl`.

## Out of Scope
- Benchmarking against production clusters.
- High-QPS multi-node distributed load generation.

## Dependencies
- Spec 03 (snapshot capture on paired lab indexes).
