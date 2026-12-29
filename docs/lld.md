# HypoES — Low-Level Design (LLD)

Companion to [hypoes-hld.md](file:///C:/Users/Tyra/.gemini/antigravity/brain/fec7c9ce-9236-4e4e-922d-1be6f8af0307/hypoes-hld.md). Covers exact module contracts, data models, algorithms, safety guardrails, and test cases across all **7 modules** (4 Go, 3 Python).

---

## Module Map (Python-Only v1)

| # | Module | Responsibility |
| :- | :--- | :--- |
| **LLD 1** | `hypoes/registry.py` | Virtual Index Registry — base mapping + validated `doc_values`, `norms` & `index_options` diffs (zero ML imports, Go-portable) |
| **LLD 2** | `hypoes/snapshot.py` & `hypoes/collector.py` | Immutable snapshot store + strict `GET`-only ES metadata collector |
| **LLD 3** | `hypoes/estimator.py` | Analytical `doc_values`, `norms` & `index_options` storage/memory estimator + uncertainty bands |
| **LLD 4** | `hypoes/rules.py`, `hypoes/mcp_server.py` & `hypoes/cli.py` | Deterministic rule engine, read-only **MCP server** (4 tools) & CLI |
| **LLD 5** | `experiments/beir_loader` | Tiered BEIR loader (`SciFact`, `FiQA`, `NFCorpus`) + streaming bulk + derived metadata |
| **LLD 6** | `experiments/benchmark` | Isolated lab ES harness, nanosecond latency labels & separate `profile` pass |
| **LLD 7** | `experiments/qep` | Feature sets A/B/C, query-disjoint split, 4-model bake-off & quantile intervals |

---

## LLD 1 — Virtual Index Registry (`internal/registry`, Go)

### Data Models
```go
type FieldMapping struct {
    Type         string `json:"type"`                    // keyword, integer, long, float, double, date, boolean, text
    DocValues    *bool  `json:"doc_values,omitempty"`    // nil = ES default (true for non-text, unsupported for text)
    Norms        *bool  `json:"norms,omitempty"`         // text fields only (true by default; stores BM25 length norms)
    IndexOptions string `json:"index_options,omitempty"` // text/keyword: "docs", "freqs", "positions", "offsets"
    Index        *bool  `json:"index,omitempty"`
}

type FieldDiff struct {
    Field   string `json:"field"`
    Setting string `json:"setting"` // v1: "doc_values", "norms", or "index_options"
    From    any    `json:"from"`    // bool for doc_values/norms; string for index_options
    To      any    `json:"to"`
}

type Candidate struct {
    ID               string                  `json:"candidate_id"` // "cand_" + first 12 hex of SHA-256
    BaseIndex        string                  `json:"base_index"`
    SnapshotID       string                  `json:"snapshot_id"`
    Diffs            []FieldDiff             `json:"diffs"`
    EffectiveMapping map[string]FieldMapping `json:"effective_mapping"`
    CreatedAt        time.Time               `json:"created_at"`
}
```

### Interface & Invariants
- `ImportBaseMapping(index, snapshotID string, fields map[string]FieldMapping) error`
- `RegisterCandidate(baseIndex, snapshotID string, diffs []FieldDiff) (Candidate, error)`
- `GetCandidate(id string) (Candidate, bool)`
- `ListCandidates(baseIndex string) []Candidate`

**Validation rules (fail loudly):**
1. `diff.Setting` must be one of `"doc_values"`, `"norms"`, or `"index_options"` (v1 scope).
2. `diff.Field` must exist in `baseIndex` mapping.
3. Setting/type compatibility:
   - `"doc_values"`: reject `field.Type == "text"` (ES does not support `doc_values` on analyzed `text`). Value must be `bool`.
   - `"norms"`: allow only on `text` fields (`bool`).
   - `"index_options"`: allow `"docs"`, `"freqs"`, `"positions"` (v1; `"offsets"` deferred).
4. Reject duplicate `(field, setting)` entries in a single candidate diff list.
5. **Deterministic ID:** Sort diffs by `Field` ascending, JSON-encode `(baseIndex, snapshotID, sortedDiffs)`, SHA-256 → `"cand_" + hex[:12]`. Re-registering the same diff is idempotent.
6. **Thread safety & persistence:** `sync.RWMutex` around in-memory maps; optional atomic JSON snapshot save (`write temp → os.Rename`).
7. **Zero ES dependency:** Package imports **no** ES HTTP client.

---

## LLD 2 — Snapshot Store & Read-Only ES Collector (`internal/snapshot`, `internal/collector`, Go)

### Snapshot Schema (`snapshots/<snapshot_id>.json`)
```go
type FieldStats struct {
    Type           string  `json:"type"`
    DocValues      bool    `json:"doc_values"`
    NonNullCount   int64   `json:"non_null_count"`
    MissingCount   int64   `json:"missing_count"`
    Cardinality    int64   `json:"cardinality"`      // HLL++ estimate
    AvgByteLen     float64 `json:"avg_byte_len"`     // keyword only
    MinNumeric     float64 `json:"min_numeric"`      // numeric/date only
    MaxNumeric     float64 `json:"max_numeric"`      // numeric/date only
    MultiValRatio  float64 `json:"multi_val_ratio"`  // avg values per doc (>= 1.0)
}

type Snapshot struct {
    SnapshotID      string                `json:"snapshot_id"`
    IndexName       string                `json:"index_name"`
    CreatedAt       time.Time             `json:"created_at"`
    ESVersion       string                `json:"es_version"`
    DocCount        int64                 `json:"doc_count"`
    DeletedDocCount int64                 `json:"deleted_doc_count"`
    StoreSizeBytes  int64                 `json:"store_size_bytes"`
    SegmentCount    int                   `json:"segment_count"`
    Fields          map[string]FieldStats `json:"fields"`
}
```

### Read-Only Enforcement (Collector)
```go
// ReadOnlyHTTPClient wraps *http.Client and rejects any non-GET method at runtime.
func (c *ReadOnlyHTTPClient) Do(req *http.Request) (*http.Response, error) {
    if req.Method != http.MethodGet {
        return nil, fmt.Errorf("hypoes read-only guard: blocked %s %s", req.Method, req.URL.Path)
    }
    return c.client.Do(req)
}
```

### Endpoints Called (All `GET`)
| Endpoint | Data Extracted |
| :--- | :--- |
| `GET /` | `es_version` |
| `GET /{index}/_mapping` | Field types & current `doc_values` setting |
| `GET /{index}/_stats` | `docs.count`, `docs.deleted`, `store.size_in_bytes`, `segments.count` |
| `GET /{index}/_segments` | Per-segment doc count & memory breakdown |
| `GET /{index}/_field_caps?fields=*` | `aggregatable` / `searchable` flags |
| `GET /{index}/_search` *(size: 0, read-only aggs)* | `cardinality`, `value_count`, `missing`, numeric `stats` (`min`/`max`) |

> Note: Keep aggregation queries bounded (e.g., `precision_threshold` for HLL++) and record `created_at` so snapshots remain reproducible even under concurrent writes.

---

## LLD 3 — Analytical `doc_values` Estimator (`internal/estimator`, Go)

### Output Struct
```go
type RangeEstimate struct {
    Low  float64 `json:"low"`
    Mid  float64 `json:"mid"`
    High float64 `json:"high"`
    Unit string  `json:"unit"` // "bytes", "pct", "ms"
}

type EstimateResult struct {
    CandidateID        string        `json:"candidate_id"`
    SizeDelta          RangeEstimate `json:"index_size_delta_bytes"`
    IngestDeltaPct     RangeEstimate `json:"indexing_throughput_delta_pct"`
    LatencyP95DeltaMs  *RangeEstimate `json:"query_latency_p95_delta_ms,omitempty"`
    JVMHeapRisk        string        `json:"jvm_heap_risk"`
    Method             string        `json:"method"`     // "analytical" | "analytical+qep"
    Confidence         string        `json:"confidence"` // "high" | "medium" | "low"
    Assumptions        []string      `json:"assumptions"`
    Limitations        []string      `json:"limitations"`
}
```

### Core Storage Formulas (Per Changed Field)
Let `n = NonNullCount`, `C = max(Cardinality, 1)`, `mv = max(MultiValRatio, 1.0)`.  
Sign is `+1` for `doc_values: false → true`, `-1` for `true → false`.

1. **Numeric / Date / Boolean (`NumericDocValues`):**
   - `rangeBits = ceil(log2(max(MaxNumeric - MinNumeric, 1) + 1))`
   - `cardBits  = ceil(log2(C + 1))`
   - `bitsPerVal = min(rangeBits, cardBits)` (boolean fixed to `1` bit)
   - `low  = n * mv * (bitsPerVal * 0.65) / 8` *(strong GCD/delta/constant-block compression)*
   - `mid  = n * mv * (bitsPerVal * 1.00) / 8` *(standard bit-packed)*
   - `high = n * mv * (bitsPerVal * 1.25) / 8 + segmentOverhead` *(header + missing bitset + skew)*
2. **Keyword (`SortedDocValues` / `SortedSetDocValues`):**
   - Term dictionary (FST/prefix-compressed): `dictLow = C * avgLen * 0.4`, `dictMid = C * avgLen * 0.7`, `dictHigh = C * avgLen * 1.1`
   - Ordinals array: `ordBits = ceil(log2(max(C, 2)))`, `ordBytes = n * mv * ordBits / 8`
   - Total band: `dict + ordBytes` (+ `~10–25%` overhead when `mv > 1.0`)
3. **Text-field `norms` & `index_options` (inverted index):**
   - `norms: true → false`: removes 1 byte/doc per segment (plus small header) for length-norm storage; disables BM25 field-length normalization (flag explicitly as a **relevance-affecting** change!).
   - `index_options` (`positions → freqs → docs`): removing `positions` drops posting position streams (often the largest inverted-index component on long text) and breaks phrase/proximity queries; removing `freqs` drops term-frequency streams and disables TF-based BM25 scoring. Emit wide bounds (`low`/`mid`/`high`) scaled by `total_tokens` & `avg_doc_len` until calibrated by sampling.
4. **Indexing Throughput Delta:**
   - Conservative heuristic band labeled `"low"` confidence until calibrated by sampling: `[-6.5%, -3.2%, -1.1%]` per added `doc_values` field weighted by `(estimatedFieldBytes / storeSizeBytes)`.
5. **Always include limitations:** Segment merge spikes, exact Lucene compression ratios, and cold OS page-cache cliffs cannot be predicted analytically alone.

---

## LLD 4 — Read-Only MCP Server, Rule Engine & CLI (`hypoes/rules.py`, `hypoes/mcp_server.py`, `hypoes/cli.py`)

### MCP Tools Exposed (Strictly Read-Only — Zero Write Tools)
| Tool Name | Purpose |
| :--- | :--- |
| `list_snapshots()` | Lists available immutable ES stats snapshots |
| `register_virtual_change(base_index, snapshot_id, field, setting, value)` | Records a hypothetical `doc_values` / `norms` / `index_options` diff (zero ES writes) |
| `evaluate_candidate(candidate_id, requires_sort, requires_agg, top_k, mode)` | Runs estimator + rule engine, returns JSON with uncertainty bounds & limitations |
| `compare_to_benchmark(candidate_id)` | Returns predicted vs. actual lab ES metrics if a benchmark run exists |

### Deterministic Rule Engine (`decision_layer: "rule_based_v1"`)
Evaluated in strict priority order:
1. If any changed field is `text` with setting `"doc_values"` → `action: "reject"`, rule: `"text_field_doc_values_unsupported"`.
2. If `setting == "norms"` and `to == False` → add relevance warning: `"disables_bm25_length_norm"`.
3. If `setting == "index_options"` drops `"positions"` → add capability warning: `"disables_phrase_proximity_queries"`.
4. If `doc_values: true` and `(requires_sort || requires_agg)` and `size_delta.high / store_size_bytes <= 0.15` → `action: "benchmark_recommended"`, rule: `"doc_values_required_low_overhead"`.
5. If `doc_values: true` and `size_delta.high / store_size_bytes > 0.15` → `action: "review_cardinality"`, rule: `"doc_values_high_storage_overhead"`.
6. If `doc_values: false` and `(requires_sort || requires_agg)` → `action: "warn_not_recommended"`, rule: `"removing_doc_values_breaks_sort_agg"`.
7. Otherwise → `action: "safe_candidate_to_benchmark"`, rule: `"default_verify_with_benchmark"`.

### CLI Subcommands (`hypoes/cli.py`)
- `python -m hypoes snapshot --es http://localhost:9200 --index hypoes_lab_fiqa_dv_off --out snapshots/`
- `python -m hypoes evaluate --snapshot snapshots/snap_001.json --field text_len --setting doc_values --value true --sort --agg`
- `python -m hypoes serve-mcp --snapshots snapshots/`

---

## LLD 5 — BEIR Loader & Derived Metadata (`experiments/beir_loader/`, Python)

### Datasets (Tiered)
| Dataset Key | Docs | Role | Queries Used |
| :--- | :---: | :--- | :--- |
| `scifact` | 5,183 | Smoke test | `test` (300) + `train` pooled |
| `fiqa` | 57,638 | **Primary ML benchmark** | `train + dev + test` pooled (no `qrels` needed for latency) |
| `nfcorpus` | 3,633 | Out-of-domain sanity check | `train + dev + test` pooled |
| `msmarco_slice` | 250k–500k *(optional)* | Scale fallback if `fiqa` fits too flatly in RAM | Subsampled dev/train queries |

### Derived Metadata Fields (100% Derived from Real BEIR Text — No Synthetic Fields)
- `title_len` (`integer`): token count of document title.
- `text_len` (`integer`): token count of document body.
- `doc_len_bucket` (`keyword`): `"short" | "medium" | "long"`.
- `has_numbers` (`boolean`): whether document text contains numeric digits.

### Safety Guardrail (Bulk Indexer)
- Refuses to write unless **both**:
  1. Target ES host is `localhost` / `127.0.0.1` (unless `--allow-remote-lab` flag is passed explicitly).
  2. Index name starts with `hypoes_lab_`.

---

## LLD 6 — Isolated Benchmark & Label-Generation Harness (`experiments/benchmark/`, Python)

### Paired Index Creation
For a dataset `d`, create two isolated indexes with identical `number_of_shards: 1`, `number_of_replicas: 0`, and identical derived metadata:
- `hypoes_lab_{d}_dv_off`: metadata fields have `"doc_values": false`
- `hypoes_lab_{d}_dv_on`: metadata fields have `"doc_values": true`

### Timing & Label Protocol
1. **Indexing metrics (`index_metrics.json`):** bulk ingest with fixed batch size (`500` docs), record `ingest_sec`, `docs_per_sec`, `force_refresh`, `store_size_bytes`, `segment_count`, and per-field memory/disk stats from `/_stats` + `/_segments`.
2. **Warmup:** execute `N_warmup = 3` passes per query (discarded).
3. **Latency label collection (`labels.jsonl`):**
   - For each query × config (`dv_off`, `dv_on`) × query mode (`bm25_only`, `bm25_plus_sort`, `bm25_plus_agg` where supported):
   - Execute `R = 10` warm runs using `time.perf_counter_ns()`.
   - Record raw list `latencies_ms`, `p50_ms`, `p95_ms`, `p99_ms`, `total_hits`, `es_took_ms` (for comparison showing why `took` is too coarse).
4. **Separate profiling pass (`profiles.jsonl`):**
   - Run **once** with `"profile": true` to capture Lucene `Scorer`/collector breakdowns and verify block-max MaxScore behavior.
   - **Never** mix profiling timings into `labels.jsonl`.
5. **Environment manifest (`env_manifest.json`):** ES version, Lucene version, CPU count, RAM, JVM heap, OS.

---

## LLD 7 — Feature Extractor, ML Bake-Off & Uncertainty Evaluator (`experiments/qep/`, Python)

### Feature Sets (for Ablation Study)
- **Set A (`df_only`):** `query_len`, `sum_df`, `max_df`, `min_df`, `df_ratio_max_min`.
- **Set B (`tonellotto_2011`):** Set A + `sum_max_score`, `max_term_max_score`, `min_term_max_score`, `mean_score_var`, `mean_topk_overlap`.
- **Set C (`tonellotto_plus_flatness`):** Set B +
  - `max_score_cv = std(max_scores) / (mean(max_scores) + 1e-9)` *(score flatness — Kallasmaa hypothesis)*
  - `top1_top2_ratio = top1_max_score / (top2_max_score + 1e-9)`
  - `max_score_range_norm = (max(max_scores) - min(max_scores)) / (sum(max_scores) + 1e-9)`
  - Config/index features: `doc_values_enabled` (`0`/`1`), `norms_enabled` (`0`/`1`), `index_options_ord` (`docs=0, freqs=1, positions=2`), `num_segments`, `top_k`, `log_cardinality`.

### Leakage-Free Split
- Split strictly by **`query_id`** (`70%` train / `15%` val / `15%` held-out test, fixed seed `42`).
- Both `dv_on` and `dv_off` rows for a given `query_id` stay in the **same** split.
- Test split is evaluated **once** after hyperparameters are frozen on `val`.

### 4-Model Bake-Off (Target: `log1p(p50_ms)` and `p95_ms`)
1. **Baseline:** Mean predictor & DF-only linear regression.
2. **Ridge Regression:** `StandardScaler` + `RidgeCV` (mirrors Tonellotto et al. linear style).
3. **GBRT (LightGBM / XGBoost):** shallow regularized trees tuned on `val` (captures non-linear `high df + flat maxScore` interaction).
4. **Quantile GBRT (`α ∈ {0.1, 0.5, 0.9}`):** outputs `(p10, p50, p90)` prediction intervals directly.

### Metrics & Acceptance Report (`model_report.json` + `ablation_table.md`)
- `spearman_rho` (ranking slow vs. fast queries)
- `mae_ms`, `mape_pct`, `r2`
- `coverage_80_pct` (fraction of held-out test queries with `p10 <= actual <= p90`)
- `median_predict_us` vs. `median_query_ms` (proves prediction is much cheaper than execution!)
- **Honest failure check:** If Set C fails to beat Set B, or GBRT fails to beat Ridge on held-out queries, report that directly in `ablation_table.md`.

---

## Testing Strategy (Minimum Viable Verification)
- **Go unit tests:**
  - `internal/registry`: deterministic ID hashing, rejects `text` fields, rejects non-`doc_values` settings, thread-safe concurrent access.
  - `internal/collector`: `ReadOnlyHTTPClient` rejects `POST`/`PUT`/`DELETE` requests loudly.
  - `internal/estimator`: monotonic bounds (`low <= mid <= high`), sign flip (`false→true` vs `true→false`), zero/edge cardinality handling.
  - `internal/agentapi`: all 5 rule branches, JSON contract validation, `read_only: true` invariant.
- **Python unit tests:**
  - `beir_loader`: guardrail refuses non-`hypoes_lab_` index name.
  - `qep`: zero `query_id` overlap across `train`/`val`/`test`; score-flatness edge cases (1-term query, identical term scores).
- **End-to-end smoke test:** `scifact` ingest → `hypoes snapshot` → `hypoes evaluate` → compare analytical estimate vs. actual `dv_on - dv_off` index size in lab ES.
