# HypoES — High-Level Design (HLD)

> **Thesis:** Elasticsearch has no general-purpose cost-based query planner to intercept like PostgreSQL (HypoPG) or MySQL (VIDEX). HypoES replaces *optimizer interception* with **read-only corpus/index statistics + a lightweight Virtual Index Registry + hybrid estimation (analytical, sampling, and query-efficiency regression)** to evaluate candidate index configurations—starting narrowly with `doc_values` (structured fields) plus `norms` / `index_options` (text fields) on lexical/BM25 search—without building every full candidate index.

---

## 1. Architectural Positioning: HypoPG vs. VIDEX vs. HypoES

| Dimension | PostgreSQL HypoPG | MySQL VIDEX | **HypoES (This Design)** |
| :--- | :--- | :--- | :--- |
| **Target Engine** | PostgreSQL | MySQL (InnoDB) | Elasticsearch / Apache Lucene |
| **Optimizer** | Cost-based planner | Cost-based optimizer | **None** (direct execution over Lucene structures) |
| **Mechanism** | Virtual index entries injected into planner | Disaggregated stat server intercepting optimizer requests | Disaggregated Virtual Index Registry + **independent hybrid estimator** |
| **Fidelity Model** | Exact native planner cost | Exact native optimizer plan | **Estimated delta + uncertainty bounds** (validated against real ES builds) |
| **Write Risk** | Zero on prod data | Isolated / read-only stats | **Zero production writes** (enforced by read-only client / offline snapshots) |

**Core design constraint:** Because HypoES cannot reuse an engine cost model, **honest uncertainty communication and empirical validation** are first-class architectural components—not afterthoughts.

### Why This Project Is Needed (Specifically)
1. **Mapping changes in Elasticsearch are not free toggles — they require full reindexing.** You cannot flip `doc_values`, `norms`, or `index_options` in place on an existing index. Every "what if?" experiment means provisioning a new index, paying double storage during cutover, burning hours of CPU/disk I/O to reindex, and swapping aliases.
2. **Production clusters block direct experimentation.** Stability SLAs, noisy-neighbor risk, and data privacy prevent teams from spinning up speculative benchmark indexes on live traffic (the exact constraint highlighted by VIDEX).
3. **Database precedents (`HypoPG`, `VIDEX`) cannot be ported to Elasticsearch.** Both work by feeding virtual index stats into a cost-based query optimizer. Elasticsearch does have query rewrites, clause-cost heuristics (`matchCost()`), dynamic pruning (block-max MaxScore), and a logical/physical optimizer in ES|QL—**but for lexical Query DSL/Lucene search, it has no general-purpose cost-based planner you can inject virtual index statistics into.**
4. **LLM agents need a safe, read-only guardrail before touching infra.** As teams adopt agentic workflows around Elasticsearch, giving an agent a read-only MCP what-if estimator—with honest uncertainty bounds and zero write tools—lets it reason about trade-offs (`storage` vs. `sort/agg` vs. `BM25 scoring`) without risking a real cluster.

---

## 2. Scope & Non-Goals

### In Scope (v1 Proof of Concept)
- **Two tight configuration areas (v1):**
  1. **`doc_values` (`true` ↔ `false`)** on structured fields (`keyword`, `integer`/`long`, `float`/`double`, `date`, `boolean`) — drives storage, ingest overhead, JVM heap risk, and sort/filter/agg impact.
  2. **`norms` (`true` ↔ `false`) & `index_options` (`docs` | `freqs` | `positions`)** on analyzed `text` fields — tiny mapping knobs that directly shift inverted-index size, BM25 length normalization, phrase-query capability, and query-time scoring cost.
- **Search type:** Lexical / full-text **BM25 keyword search** over inverted indexes, paired with sorting, filtering, and aggregations on `doc_values` fields.
- **Benchmark datasets:** BEIR **`SciFact`** (fast smoke test, ~5.2k docs), **`FiQA`** (primary ML benchmark, ~57.6k docs — pooling train/dev/test queries since latency prediction doesn't require `qrels`), and **`NFCorpus`** (out-of-domain sanity check, ~3.6k docs). All queries run as plain lexical BM25 keyword queries.
- **Virtual Index Registry (Python v1, Go-portable):** Stores base mapping snapshot + hypothetical `doc_values`, `norms`, and `index_options` diffs with zero cluster mutations. Kept decoupled from ML code so it can be ported to a Go sidecar binary if ever needed in production.
- **Hybrid Estimation Engine:** Analytical formulas + optional representative sampling + regression-based query efficiency predictor (Tonellotto et al. features adapted for Lucene's **block-max MaxScore**).
- **Agent-Callable Interface (MCP Server):** Read-only **MCP server** exposing 4 tools (`list_snapshots`, `register_virtual_change`, `evaluate_candidate`, `compare_to_benchmark`) with a simple, explicitly labeled **rule-based decision layer**. No write tools exist.
- **Validation Harness:** Isolated ES benchmark runner comparing estimates vs. full physical builds.

### Explicitly Out of Scope (Deferred to Future Work)
- `index.sort` (index sorting) — second configuration area.
- Vector / kNN / HNSW index evaluation.
- Workload drift detection (Indexer++-style transformer trend detection).
- Label-free stale-data detection & refresh loop (CFPT/TabAutoDrift → retrain → validate on held-out recent queries → swap with rollback).
- RL-based candidate index strategy selection (requires a real reward signal and training loop; v1 uses a rule-based layer).

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Callers["Caller Layer (Read-Only)"]
        CLI["CLI / Demo UI"]
        Agent["LLM Agent (Tool Call)"]
    end

    subgraph Control["Control & Virtual State (Python v1)"]
        API["Read-Only MCP Server & Rule Layer"]
        REG["Virtual Index Registry\n(Base Mapping + Hypothetical Diffs)"]
    end

    subgraph Data["Read-Only Stats & Snapshot Plane"]
        COL["ES Read-Only Stats Collector"]
        SNAP[("Immutable Stats Snapshot\n(JSON)")]
        PROD[("Target ES Index\n(Read-Only Access)")]
    end

    subgraph Engine["Hybrid Estimation Engine"]
        ANA["1. Analytical Estimator\n(Lucene Doc Values Storage & Mem)"]
        SMP["2. Sampling Estimator\n(Representative Subset Index)"]
        QEP["3. Query Efficiency Predictor\n(Regression on Term Stats)"]
        AGG["Uncertainty & Confidence\nAggregator"]
    end

    subgraph Bench["Isolated Validation Plane (Offline / Lab)"]
        ISO[("Isolated Benchmark ES\n(Scratch / Full Builds)")]
        HAR["Benchmark Harness\n(BEIR SciFact / NFCorpus)"]
    end

    CLI --> API
    Agent -->|"what-if(field, doc_values)"| API
    API --> REG
    API --> AGG
    PROD -.->|"GET _mapping, _stats,\n_segments, _field_caps"| COL
    COL --> SNAP
    SNAP --> ANA
    SNAP --> QEP
    REG -->|"Config Diff"| ANA
    REG -->|"Config Diff"| SMP
    REG -->|"Config Diff"| QEP
    SMP -->|"Small Sample Build"| ISO
    ANA --> AGG
    SMP --> AGG
    QEP --> AGG
    HAR --> ISO
    HAR -->|"Measured (Latency, Size,\nThroughput) Ground Truth"| QEP
    HAR -->|"Error & Calibration Report"| AGG
```

### Architectural Invariants
1. **No Write Path to Production:** The `ES Read-Only Stats Collector` is constructed solely with read-only HTTP methods (`GET`) and metadata endpoints—no index-creation or mapping-update client is wired into `Control` or `Engine`.
2. **Immutable Snapshots:** Every evaluation references a timestamped `snapshot_id`. Concurrent writes on the live index cannot silently skew comparisons between candidate configs.
3. **Isolated Scratch Execution:** Both sampling builds and full ground-truth benchmarks run exclusively against an isolated lab/scratch cluster or isolated test index prefix, never touching production indexes.
4. **Uncertainty Always Included:** The estimator **never** returns a bare scalar prediction. Every output carries an interval/range, method tag, assumptions, and explicit limitations.

---

## 4. Core Request Flow ("What If?")

```mermaid
sequenceDiagram
    participant U as User / LLM Agent
    participant API as MCP Server (Read-Only)
    participant REG as Virtual Index Registry
    participant SNAP as Stats Snapshot Store
    participant EST as Hybrid Estimator
    participant ISO as Isolated Sample ES (Optional)

    U->>API: Evaluate { base_index, field: "year", doc_values: true }
    API->>REG: RegisterCandidate(base_index, diff)
    REG-->>API: candidate_id (no ES mutation!)
    API->>SNAP: Load snapshot_id for base_index
    SNAP-->>API: doc_count, segments, field cardinality, term stats
    API->>EST: Estimate(snapshot, diff, mode="fast|sampled")
    EST->>EST: Run Analytical Storage/Memory Model
    EST->>EST: Run Query Efficiency Regression (BM25 + pruning features)
    opt mode == "sampled"
        EST->>ISO: Ingest N% sample with candidate mapping
        ISO-->>EST: Measured sample size, ingest rate, agg/sort delta
        EST->>EST: Extrapolate + flag non-linearities
    end
    EST-->>API: Estimate { delta_size, delta_latency, confidence, limitations }
    API-->>U: Structured JSON + rule-based recommendation
```

---

## 5. Component Design

### 5.1 Virtual Index Registry (Python v1)
A minimal, disaggregated config holder inspired by VIDEX's separation of virtual state from the database engine. Implemented in Python for v1 velocity with zero ML imports, so it stays cleanly portable to a standalone Go binary later if deployed as a production sidecar.

- **Responsibilities:**
  - Store immutable base index mappings imported from a snapshot.
  - Register hypothetical candidates as small typed diffs (e.g., `field: "published_year", prop: "doc_values", from: false, to: true`).
  - Provide reproducible `candidate_id` hashes so benchmark results and estimates map 1:1.
  - **Explicitly zero ES write dependencies.**
- **Core Operations:**
  - `ImportBaseMapping(index, snapshotID, mappingJSON)`
  - `RegisterCandidate(baseIndex, []FieldDiff) -> candidateID`
  - `GetCandidate(candidateID) -> (BaseMapping, []FieldDiff, EffectiveMapping)`
  - `ListCandidates(baseIndex)`
- **Storage:** In-memory with optional JSON/SQLite local persistence for reproducible demo runs.

### 5.2 Read-Only ES Stats Collector
Extracts the minimal inputs required without scanning raw documents on the hot path:
- `GET /{index}/_mapping` — current field types and `doc_values` settings.
- `GET /{index}/_stats` — doc count, deleted docs, store size, fielddata/memory stats, indexing/search timing counters.
- `GET /{index}/_segments` — segment count, sizes, memory overhead per structure.
- `GET /{index}/_field_caps` — aggregatable/searchable capabilities.
- **Cardinality & Distribution Aggs (on-demand, read-only, bounded):** `cardinality` (HLL++), `value_count`, `missing` count, min/max/avg byte length for `keyword` fields.
- **Term Statistics (for BM25 query efficiency prediction):** `doc_freq`, term-level upper-bound BM25 contribution (`maxScore`), and score distribution quantiles collected offline during snapshot preparation or from an isolated replica.

### 5.3 Hybrid Estimation Engine

#### Tier 1 — Analytical Estimator (`doc_values` Storage & Memory)
Models Lucene's columnar disk layouts from field type, doc count $N$, non-null density $d$, cardinality $C$, and average value width $w$:

- **Numeric / Date / Boolean (`NumericDocValues`):**
  - Tracks bit-packed delta/GCD compression per block relative to value range and cardinality.
  - Emits **best-case (tightly clustered / low range)** to **worst-case (uniform / high-entropy)** byte estimates rather than a single false-precision number.
- **Keyword (`SortedDocValues` / `SortedSetDocValues`):**
  - Splits into **term dictionary (FST / prefix-compressed sorted unique values, scales with $C \cdot w$)** + **ordinal array (scales with $N \cdot \lceil \log_2(C) \rceil$ bits, plus multi-value overhead)**.
- **Indexing Overhead & Query Impact:**
  - Models incremental write amplification (additional columnar flush files + merge I/O).
  - Contrasts `doc_values: false` (un-aggregatable/unsortable, or forced onto heap `fielddata` for text/supported fields) vs `doc_values: true` (OS page-cache-backed disk column store; low JVM heap, predictable sort/agg access).

#### Tier 2 — Sampling Estimator
- Draws a deterministic, representative sample (e.g., 5%, 10%, 25% of documents — keeping query/field distributions intact).
- Ingests the sample into an **isolated** scratch index under both baseline and candidate `doc_values` configs.
- Measures actual delta in:
  - Bytes/doc (accounting for Lucene compression that pure math misses).
  - Indexing throughput (docs/sec).
  - Sort, filter, and aggregation latency.
- **Extrapolation caveats (explicitly emitted):** Small samples have fewer segments and often fit entirely in RAM/OS page cache, so merge amplification and cache-miss latency at full scale are non-linear.

#### Tier 3 — Query Efficiency Predictor (Regression)
Grounded in **Tonellotto, Macdonald & Ounis (2011)**, adapted for **Lucene's block-max MaxScore** dynamic pruning:

- **Per-query input features (computed from term stats, without executing the query):**
  1. `sum_df`, `max_df`, `min_df` — posting list sizes.
  2. `max_score` per term and `sum_max_score` — upper-bound BM25 contributions.
  3. **Score distribution / variance** — how peaked vs. flat the scores are across matching documents.
  4. **Term `maxScore` flatness / dispersion** *(key insight from Karl-Gustav Kallasmaa)* — when every query term has a similar `maxScore`, nothing gets pruned early; the top-$k$ threshold climbs slowly and Lucene must score most of the posting lists. Capturing the gap/ratio between top term `maxScore` and remaining terms directly targets the slow tail!
  5. **Top-$k$ historical overlap/contribution** — how often a term helps documents enter the top-$k$ when evaluated independently.
  6. **Config/workload flags** — `doc_values` enabled on queried sort/agg/filter field, number of segments, top-$k$ size.
- **Model choice (v1):** Deliberately simple, interpretable regression (Ridge / Linear / GBRT baseline) trained on historical `(query_features, actual_measured_latency_ms)` pairs from the benchmark corpus.
- **Critical research caveat (WAND → block-max MaxScore):** Tonellotto et al. validated predictor correlations on **WAND** dynamic pruning. Current Elasticsearch/Lucene uses **block-max MaxScore**. HypoES treats those literature features as *hypotheses to re-validate empirically* against real Lucene execution times, reporting $R^2$, Spearman rank correlation ($\rho$), and MAE/MAPE on held-out queries.

### 5.4 Agent-Callable Interface (MCP Server) & Rule Layer
Exposes a minimal, read-only **MCP server** (`list_snapshots`, `register_virtual_change`, `evaluate_candidate`, `compare_to_benchmark`) so any LLM agent (Claude, Cursor, Elastic Agent Builder, custom workflows) can safely explore what-if scenarios **without cluster write privileges** — no write tool even exists on the server.

**Tool Call (`evaluate_candidate` / `POST /v1/evaluate` equivalent):**
```json
{
  "base_index": "beir_scifact_v1",
  "snapshot_id": "snap_2026_12_29_001",
  "changes": [
    { "field": "year", "setting": "doc_values", "value": true }
  ],
  "workload_profile": {
    "queries_sample_id": "scifact_dev_bm25",
    "requires_sort": true,
    "requires_agg": true,
    "top_k": 10
  },
  "mode": "hybrid"
}
```

**Response:**
```json
{
  "candidate_id": "cand_7f3a9c",
  "read_only": true,
  "predictions": {
    "index_size_delta_bytes": { "low": 18200, "mid": 24500, "high": 33100 },
    "indexing_throughput_delta_pct": { "low": -6.5, "mid": -3.2, "high": -1.1 },
    "query_latency_p95_delta_ms": { "low": -4.2, "mid": -2.1, "high": 0.4 },
    "jvm_heap_risk": "low (off-heap OS page cache via doc_values)"
  },
  "method": "analytical+regression",
  "confidence": "medium",
  "recommendation": {
    "action": "benchmark_recommended",
    "rule_triggered": "doc_values_required_for_sort_agg_with_low_size_overhead"
  },
  "assumptions": [
    "Static snapshot; concurrent writes not modeled",
    "BM25 lexical queries evaluated against block-max MaxScore"
  ],
  "limitations": [
    "Segment merge spikes and cold OS page-cache effects require physical build validation"
  ]
}
```

> **Note:** The `recommendation` block is an explicitly labeled **rule-based decision layer**, not a learned RL policy.

---

## 6. Lucene Internals: What Is Predictable vs. Not

| Aspect | Lucene Structure | Analytical? | Sampling? | Needs Full Build? |
| :--- | :--- | :---: | :---: | :--- |
| **`doc_values` byte size** (`numeric`/`date`) | `NumericDocValues` (bit-packed/GCD) | High (bounds) | Very High | Only for exact compression ratio |
| **`doc_values` byte size** (`keyword`) | FST dict + ordinal array | Medium–High | Very High | Exact prefix-compression & multi-value skew |
| **Sort / agg capability & heap risk** | Columnar store vs `fielddata` | Exact | — | No |
| **Indexing throughput overhead** | Extra flush & merge writes | Low–Medium | Medium | **Yes** for merge-heavy write bursts |
| **BM25 lexical latency & scoring cost** | Inverted index (`norms`, `index_options`) + block-max MaxScore | Medium (QEP) | High | **Yes** for exact tail (`p99`) |
| **OS page-cache / GC cliff** | Memory-mapped files + JVM heap | No | Poor (fits in RAM) | **Yes** (scale-dependent) |

---

## 7. Evaluation Plan & Metrics

### Datasets (BEIR — Tiered by Purpose)
- **Smoke test (fast iteration):** `SciFact` (5,183 docs, 300 test queries) — validates the Go registry, collector, and benchmark harness end-to-end in minutes.
- **Primary ML benchmark:** `FiQA` (57,638 docs, 648 test queries + pooled `train`/`dev` queries — query latency measurement does **not** require `qrels`, giving a far larger sample for ML training while keeping a strict query-disjoint held-out test split).
- **Out-of-domain sanity check:** `NFCorpus` (3,633 docs, 323 test queries) — checks whether feature findings transfer to biomedical term skew.
- **Scale fallback (if needed):** If `FiQA` still shows minimal latency variance in RAM, evaluate on a subsampled slice of `MS MARCO` (e.g., 250k–500k docs) or report the in-RAM limit honestly as a finding.
- **Derived metadata fields** (100% computed from real BEIR text — no synthetic fields): `title_len` (`integer`), `text_len` (`integer`), `doc_len_bucket` (`keyword`), and `has_numbers` (`boolean`). Clearly documented as derived metadata in reports.

### Training Label Generation & Timing Protocol
BEIR provides **documents and queries only**—it does **not** ship with query execution times. The isolated benchmark harness generates the `(query_features, measured_latency_ms)` training dataset directly on the lab ES instance under each config (`doc_values: false` vs. `true`):
- **High-resolution timing:** Use client-side monotonic nanosecond timing (`time.perf_counter_ns()`) across repeated **warm** runs (discarding cold warmup runs), because Elasticsearch's `took` field is integer milliseconds and too coarse for 5k–57k doc indexes.
- **Separate profiling pass:** Run `profile: true` in a **separate** pass to inspect Lucene nanosecond breakdowns and block-max MaxScore behavior—never mix `profile: true` into latency label collection, because profiling adds execution overhead.
- **Strict isolation:** Labels are always generated against the isolated lab ES instance; query-disjoint splits (`70%` train / `15%` val / `15%` held-out test) prevent leakage across `doc_values` configs.

### Comparison Matrix
Compare three strategies across the exact same isolated ES index & hardware:
1. **Analytical only** (milliseconds, zero extra index builds)
2. **Sampling-based** (e.g., 10% and 25% scratch index builds)
3. **Full-build benchmark** (ground truth — 100% dataset)

### Metrics Tracked
| Metric | Measurement | Primary Question |
| :--- | :--- | :--- |
| **Query latency (`p50`, `p95`, `p99`)** | Warm & cold runs, fixed concurrency | Do predicted deltas & query ranks match real ES? |
| **Search throughput** | Queries/sec (QPS) | Does `doc_values` impact concurrent reads? |
| **Indexing throughput** | Docs/sec during bulk ingest | How large is the `doc_values` write penalty? |
| **Index size** | Total + per-field `doc_values` bytes | How close are analytical & sample extrapolations? |
| **Evaluation time** | Wall-clock time per candidate | **Speedup vs. full-build benchmarking** |
| **Resource usage** | CPU, JVM heap, OS RSS | Verify heap vs. page-cache trade-off |

---

## 8. Safety, Reproducibility & Limitations

- **Read-only by construction:** Collector and registry cannot mutate production indexes.
- **Controlled benchmarks:** Fixed ES version, single shard vs. multi-shard clearly recorded, forced refresh/merge policy documented, warm vs. cold runs separated.
- **Explicit error reporting:** Estimation errors are published alongside correlation scores—negative results (e.g., *"exact `p99` cannot be predicted reliably without a physical build"*) are valid research findings.
- **WAND vs. Block-Max MaxScore:** Every QEP evaluation explicitly validates whether Tonellotto et al.'s features retain predictive power under Lucene's actual pruning algorithm.

---

## 9. Proposed Minimal Repository Layout (Python-Only v1)

```text
HypoES/
├── docs/
│   ├── hld.md                        # Finalized HLD
│   ├── lld.md                        # Finalized LLD
│   ├── hypoes-architecture.excalidraw
│   └── hypoes-ml-pipeline.excalidraw
├── hypoes/
│   ├── registry.py                   # Virtual Index Registry — base mapping + diffs
│   ├── snapshot.py                   # Immutable snapshot load/save
│   ├── collector.py                  # Strict GET-only ES metadata & stats collector
│   ├── estimator.py                  # Analytical doc_values/norms/index_options estimator
│   ├── rules.py                      # Deterministic rule-based recommendation layer
│   ├── mcp_server.py                 # Read-only MCP server (4 tools, zero writes)
│   └── cli.py                        # CLI entry point (snapshot, evaluate, serve-mcp)
├── experiments/
│   ├── beir_loader/                  # SciFact / FiQA / NFCorpus loader (streaming bulk)
│   ├── benchmark/                    # Isolated lab ES runner & latency label generator
│   └── qep/                          # Tonellotto + score-flatness ML bake-off
└── tests/                            # Unit tests for registry, collector, estimator, rules, qep
```

---

## 10. Open Design Decisions (Before Implementation)

1. **Language choice:** Locked to **Python-only v1** (clean module boundary so the Registry/Collector remain Go-portable).
2. **Primary BEIR dataset:** Locked to **`SciFact`** (smoke test) → **`FiQA`** (primary ML benchmark, pooled splits) → **`NFCorpus`** (out-of-domain check).
3. **Structured fields for `doc_values`:** Locked — natural derived fields only (`title_len`, `text_len`, `doc_len_bucket`, `has_numbers`); no synthetic `year` field.
4. **Local Elasticsearch version & runtime:** Locked — **Elasticsearch 9.x** via Docker Compose (isolated single-node lab instance).
5. **Frontend / Demo UI:** Deferred for discussion (keeping CLI + MCP server as the core v1 interfaces).
