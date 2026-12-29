# Spec 03 — Read-Only Elasticsearch Snapshot Collector

## Goal
Capture an immutable, timestamped `snapshot.json` from a live Elasticsearch 9.x index without **any** possibility of mutating cluster state.

## User / Caller Outcomes
- Point `hypoes snapshot` at an ES 9.x URL and index name to export mappings, doc counts, store size, segment counts, field capabilities, and bounded cardinality/range statistics.
- Reuse that single `snapshot.json` offline for reproducible what-if evaluations, immune to concurrent writes on the live index.

## Inputs & Outputs
- **Input:** ES base URL, index name, output directory.
- **Output:** Atomically written `snapshots/<snapshot_id>.json` conforming to the Snapshot schema consumed by Specs 01–02.

## Invariants & Edge Cases
- `ReadOnlyHTTPClient` enforces `method == "GET"` at runtime; `POST`, `PUT`, `PATCH`, and `DELETE` raise loudly before any network call.
- Atomic write (`write temp -> rename`) prevents partial/corrupted snapshots.
- Bounded read-only aggregations (e.g., HLL++ `precision_threshold`) avoid unbounded cluster load.
- Records `es_version`, `created_at`, `doc_count`, `deleted_doc_count`, `store_size_bytes`, and `segment_count`.
- QEP term stats (`df`, `idf`, analytical BM25 `maxScore`) are computed offline from the corpus + read-only ES `_stats` (true no-execution prediction).

## Out of Scope
- Creating, updating, or deleting indexes or mappings.
- Continuous streaming stats scraping / multi-cluster fleet management.

## Dependencies
- Spec 01 (snapshot schema contract).
