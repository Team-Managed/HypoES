# Spec 02 — Text-Field `norms` & `index_options` What-If Evaluation

## Goal
Extend the virtual index registry, analytical estimator, and rule engine to evaluate two tiny inverted-index knobs on analyzed `text` fields — `norms` and `index_options` — because they directly shift inverted-index storage and BM25 scoring cost.

## User / Caller Outcomes
- Test disabling/enabling `norms` (`true`/`false`) on a `text` field and see size delta (`~1 byte/doc` per segment + overhead) plus an explicit BM25 length-normalization warning.
- Test changing `index_options` (`docs` | `freqs` | `positions`) and see size-delta bounds plus capability warnings when dropping `positions` or `freqs`.

## Inputs & Outputs
- **Input:** Same `evaluate` contract as Spec 01, with `setting` in `{"norms", "index_options"}`.
- **Output (JSON):** Same envelope as Spec 01, plus structured `warnings` (e.g., `disables_bm25_length_norm`, `disables_phrase_proximity_queries`, `disables_bm25_term_freq`).

## Invariants & Edge Cases
- `norms` accepts `bool` on `text` fields only; rejects non-`text` fields loudly.
- `index_options` accepts strictly `{"docs", "freqs", "positions"}` in v1 (`"offsets"` rejected as out of scope).
- Disabling `norms` always emits `disables_bm25_length_norm`.
- Moving away from `positions` always emits `disables_phrase_proximity_queries`.
- Moving to `docs` always emits `disables_bm25_term_freq`.
- Monotonic bounds (`low <= mid <= high`) and `"read_only": true`.

## Out of Scope
- Custom analyzers, stemmers, stopword lists, or `offsets`.
- Full exact posting-list compression prediction (requires sampling / physical build).

## Dependencies
- Spec 01.
