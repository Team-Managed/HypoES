# HypoES v1 — Build Order (Real-Data First, Zero Fixtures)

Reordered so every step runs against **real BEIR data and a real isolated Elasticsearch 9.x index** from day one — no hand-written `snapshot.json` fixtures.

1. **Step 01 — Lab ES 9.x + Real BEIR Ingestion** *(no blockers)*
   - Spec: [05-lab-benchmark-and-label-generator.md](../specs/05-lab-benchmark-and-label-generator.md) *(infra & ingestion slice)*
   - Delivers: `docker-compose.yml` (ES 9.x) + streaming BEIR loader (`nfcorpus` fast short-query check → `fiqa` primary) with 4 real derived metadata fields (`title_len`, `text_len`, `doc_len_bucket`, `has_numbers`).
2. **Step 02 — Real Read-Only ES Snapshot Collector (`GET`-only)** *(blocked by 01)*
   - Spec: [03-readonly-es-snapshot-collector.md](../specs/03-readonly-es-snapshot-collector.md)
   - Ticket: [03-capture-readonly-es-snapshot.md](../.scratch/hypoes-v1/issues/03-capture-readonly-es-snapshot.md)
   - Delivers: Real `snapshots/<snapshot_id>.json` captured straight from your running `hypoes_lab_*` ES 9.x index.
3. **Step 03 — Virtual Index What-If Evaluation (`doc_values`, `norms`, `index_options`)** *(blocked by 02)*
   - Specs: [01-virtual-index-what-if.md](../specs/01-virtual-index-what-if.md) + [02-text-index-knobs.md](../specs/02-text-index-knobs.md)
   - Tickets: [01-evaluate-doc-values-from-snapshot.md](../.scratch/hypoes-v1/issues/01-evaluate-doc-values-from-snapshot.md) + [02-evaluate-norms-and-index-options.md](../.scratch/hypoes-v1/issues/02-evaluate-norms-and-index-options.md)
   - Delivers: `hypoes evaluate` running directly against the **real** `snapshot.json` from Step 02.
4. **Step 04 — 4-Tool Read-Only MCP Server (`stdio` via `FastMCP`)** *(blocked by 03)*
   - Spec: [04-readonly-mcp-server.md](../specs/04-readonly-mcp-server.md)
   - Ticket: [04-expose-readonly-mcp-server.md](../.scratch/hypoes-v1/issues/04-expose-readonly-mcp-server.md)
5. **Step 05 — 12-Index Cartesian Benchmark & Latency Labels** *(blocked by 01, 02)*
   - Spec: [05-lab-benchmark-and-label-generator.md](../specs/05-lab-benchmark-and-label-generator.md)
   - Ticket: [05-benchmark-scifact-and-fiqa-in-lab-es.md](../.scratch/hypoes-v1/issues/05-benchmark-scifact-and-fiqa-in-lab-es.md)
   - Delivers: `index_metrics.json`, `labels.jsonl` (`time.perf_counter_ns()` warm runs), separate `profiles.jsonl`, `env_manifest.json`.
6. **Step 06 — QEP Feature Ablation & ML Bake-Off** *(blocked by 04, 05)*
   - Spec: [06-qep-feature-ablation-and-ml-bakeoff.md](../specs/06-qep-feature-ablation-and-ml-bakeoff.md)
   - Ticket: [06-train-and-ablate-qep-models.md](../.scratch/hypoes-v1/issues/06-train-and-ablate-qep-models.md)
   - Delivers: Feature Sets A/B/C, Ridge vs. LightGBM vs. XGBoost vs. Quantile GBRT (`p10/p50/p90`), `ablation_table.md`, `model_report.json`.

**Later phases (not started):**
- Phase 2 — v2 Inference Engine (designed after Step 06).
- Phase 3 — Frontend / Demo UI (strictly last phase).
