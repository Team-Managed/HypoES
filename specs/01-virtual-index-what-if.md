# Spec 01 — Virtual Index `doc_values` What-If Evaluation

## Goal
Let a user (or downstream MCP tool) ask *"What would happen if I changed `doc_values` on a structured field?"* using an immutable local `snapshot.json` — with **zero** Elasticsearch connection and **zero** cluster writes.

## User / Caller Outcomes
- Register a hypothetical `doc_values` diff against a base mapping snapshot and receive a deterministic `candidate_id`.
- Get analytical `{low, mid, high}` storage delta bounds, JVM heap vs. OS page-cache risk, and heuristic indexing-throughput delta.
- Get a deterministic `rule_based_v1` recommendation alongside explicit `assumptions`, `limitations`, and `"read_only": true`.

## Inputs & Outputs
- **Input:** `snapshot.json` path, `field` name, `setting = "doc_values"`, `value` (`true`/`false`), workload flags (`requires_sort`, `requires_agg`).
- **Output (JSON):** `candidate_id`, `read_only: true`, `index_size_delta_bytes`, `indexing_throughput_delta_pct`, `jvm_heap_risk`, `method: "analytical"`, `confidence`, `recommendation`, `assumptions`, `limitations`.

## Invariants & Edge Cases
- Same `(base_index, snapshot_id, sorted_diffs)` always produces the same SHA-256 `candidate_id`.
- Reject `doc_values` on `text` fields (unsupported in Elasticsearch), unknown fields, and duplicate `(field, setting)` entries.
- Bounds stay monotonic (`low <= mid <= high`) for `cardinality == 0`, `non_null == 0`, `boolean`, `numeric`/`date`, `keyword`, and `multi_val_ratio > 1`.
- Sign flips cleanly between `false -> true` and `true -> false`.
- `hypoes/registry.py` imports no Elasticsearch or ML libraries.

## Out of Scope
- Live ES connections (Spec 03).
- `norms` / `index_options` (Spec 02).
- ML latency predictions (Spec 06).
- `index.sort` and vector/kNN indexes.

## Dependencies
- None.
