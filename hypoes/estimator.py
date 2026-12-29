"""Analytical estimator for doc_values, norms, and index_options changes."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from hypoes.registry import Candidate, FieldDiff
from hypoes.rules import Recommendation, evaluate_rules
from hypoes.snapshot import FieldStats, Snapshot

NUMERIC_DATE_TYPES: frozenset[str] = frozenset(
    {
        "integer",
        "long",
        "short",
        "byte",
        "unsigned_long",
        "float",
        "double",
        "half_float",
        "scaled_float",
        "date",
        "date_nanos",
    }
)

_INDEX_OPTIONS_BYTES_PER_TOKEN: dict[str, tuple[float, float, float]] = {
    "docs": (0.0, 0.0, 0.0),
    "freqs": (0.30, 0.65, 1.10),
    "positions": (1.20, 2.50, 4.20),
}

_DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Segment merge spikes cannot be predicted analytically alone.",
    "Exact Lucene compression ratios depend on actual value ordering and codecs.",
    "Cold OS page-cache cliffs and concurrent GC pressure are not modeled.",
)


class RangeEstimate(BaseModel):
    """Monotonic uncertainty interval ``low <= mid <= high``."""

    low: float
    mid: float
    high: float
    unit: str


class EstimateResult(BaseModel):
    """Result envelope returned by ``estimate_candidate``."""

    candidate_id: str
    read_only: bool = True
    index_size_delta_bytes: RangeEstimate
    indexing_throughput_delta_pct: RangeEstimate
    query_latency_p95_delta_ms: RangeEstimate | None = None
    jvm_heap_risk: str
    method: str = "analytical"
    confidence: str
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommendation: Recommendation | None = None


def _signed_band(
    low: float,
    mid: float,
    high: float,
    sign: float,
) -> tuple[float, float, float]:
    """Apply ``sign`` while preserving monotonic ordering ``low <= mid <= high``."""
    ordered = sorted((low, mid, high))
    if sign >= 0:
        return (ordered[0] * sign, ordered[1] * sign, ordered[2] * sign)
    return (-ordered[2], -ordered[1], -ordered[0])


def _estimate_doc_values_delta(
    diff: FieldDiff,
    stats: FieldStats,
    segment_count: int,
) -> tuple[tuple[float, float, float], list[str]]:
    assumptions: list[str] = []
    from_dv = bool(diff.from_val) if diff.from_val is not None else stats.doc_values
    to_dv = bool(diff.to_val)
    if from_dv == to_dv:
        return (0.0, 0.0, 0.0), [f"{diff.field}: doc_values already {to_dv}; zero delta."]

    sign = 1.0 if (not from_dv and to_dv) else -1.0
    n = max(stats.non_null_count, 0)
    if n == 0:
        return (0.0, 0.0, 0.0), [f"{diff.field}: non_null_count is 0; zero storage delta."]

    cardinality = max(stats.cardinality, 1)
    mv = max(stats.multi_val_ratio, 1.0)
    seg_overhead = max(segment_count, 1) * 64.0

    if stats.type == "boolean":
        bits_per_val = 1.0
        low = n * mv * (bits_per_val * 0.65) / 8.0
        mid = n * mv * (bits_per_val * 1.00) / 8.0
        high = n * mv * (bits_per_val * 1.25) / 8.0 + seg_overhead
        assumptions.append(f"{diff.field}: boolean NumericDocValues modeled at 1 bit/value.")
    elif stats.type in NUMERIC_DATE_TYPES:
        span = max(stats.max_numeric - stats.min_numeric, 1.0)
        range_bits = math.ceil(math.log2(span + 1.0))
        card_bits = math.ceil(math.log2(cardinality + 1.0))
        bits_per_val = max(1, min(range_bits, card_bits))
        low = n * mv * (bits_per_val * 0.65) / 8.0
        mid = n * mv * (bits_per_val * 1.00) / 8.0
        high = n * mv * (bits_per_val * 1.25) / 8.0 + seg_overhead
        assumptions.append(
            f"{diff.field}: {stats.type} NumericDocValues using {bits_per_val} bits/value "
            f"(min(range={range_bits}, card={card_bits}))."
        )
    elif stats.type == "keyword":
        avg_len = max(stats.avg_byte_len, 1.0)
        dict_low = cardinality * avg_len * 0.4
        dict_mid = cardinality * avg_len * 0.7
        dict_high = cardinality * avg_len * 1.1
        ord_bits = math.ceil(math.log2(max(cardinality, 2)))
        ord_bytes = n * mv * ord_bits / 8.0
        mv_low = 1.0 if mv <= 1.0 else 1.10
        mv_mid = 1.0 if mv <= 1.0 else 1.175
        mv_high = 1.0 if mv <= 1.0 else 1.25
        low = (dict_low + ord_bytes) * mv_low
        mid = (dict_mid + ord_bytes) * mv_mid
        high = (dict_high + ord_bytes) * mv_high + seg_overhead
        assumptions.append(
            f"{diff.field}: keyword SortedDocValues FST dictionary + {ord_bits}-bit ordinals "
            f"(multi_val_ratio={mv:.2f})."
        )
    else:
        card_bits = max(1, math.ceil(math.log2(cardinality + 1.0)))
        low = n * mv * (card_bits * 0.65) / 8.0
        mid = n * mv * (card_bits * 1.00) / 8.0
        high = n * mv * (card_bits * 1.25) / 8.0 + seg_overhead
        assumptions.append(
            f"{diff.field}: generic doc_values estimate for type '{stats.type}' "
            f"using {card_bits} bits/value."
        )

    return _signed_band(low, mid, high, sign), assumptions


def _estimate_norms_delta(
    diff: FieldDiff,
    stats: FieldStats,
    doc_count: int,
    segment_count: int,
) -> tuple[tuple[float, float, float], list[str], list[str]]:
    assumptions: list[str] = []
    warnings: list[str] = []

    from_norms = (
        bool(diff.from_val)
        if diff.from_val is not None
        else (stats.norms if stats.norms is not None else True)
    )
    to_norms = bool(diff.to_val)

    if not to_norms:
        warnings.append("disables_bm25_length_norm")

    if from_norms == to_norms:
        return (0.0, 0.0, 0.0), [f"{diff.field}: norms already {to_norms}; zero delta."], warnings

    sign = 1.0 if (not from_norms and to_norms) else -1.0
    effective_docs = max(doc_count, stats.non_null_count, 0)
    if effective_docs == 0:
        return (0.0, 0.0, 0.0), [f"{diff.field}: doc_count is 0; zero norms delta."], warnings

    seg_overhead = max(segment_count, 1) * 32.0
    low = effective_docs * 0.85
    mid = effective_docs * 1.00
    high = effective_docs * 1.15 + seg_overhead
    assumptions.append(
        f"{diff.field}: norms modeled at ~1 byte/doc across {max(segment_count, 1)} segment(s)."
    )
    return _signed_band(low, mid, high, sign), assumptions, warnings


def _estimate_index_options_delta(
    diff: FieldDiff,
    stats: FieldStats,
) -> tuple[tuple[float, float, float], list[str], list[str]]:
    assumptions: list[str] = []
    warnings: list[str] = []

    default_opt = "positions" if stats.type == "text" else "docs"
    from_opt = str(diff.from_val) if diff.from_val is not None else (stats.index_options or default_opt)
    to_opt = str(diff.to_val)

    if from_opt == "positions" and to_opt != "positions":
        warnings.append("disables_phrase_proximity_queries")
    if to_opt == "docs":
        warnings.append("disables_bm25_term_freq")

    if from_opt == to_opt:
        return (0.0, 0.0, 0.0), [f"{diff.field}: index_options already '{to_opt}'; zero delta."], warnings

    tokens = float(stats.total_tokens) if stats.total_tokens > 0 else float(max(stats.non_null_count, 0)) * max(stats.avg_doc_len, 1.0)
    if tokens <= 0.0:
        return (0.0, 0.0, 0.0), [f"{diff.field}: zero estimated tokens; zero index_options delta."], warnings

    from_bpt = _INDEX_OPTIONS_BYTES_PER_TOKEN[from_opt]
    to_bpt = _INDEX_OPTIONS_BYTES_PER_TOKEN[to_opt]
    diff_low = to_bpt[0] - from_bpt[0]
    diff_mid = to_bpt[1] - from_bpt[1]
    diff_high = to_bpt[2] - from_bpt[2]

    raw_low = tokens * diff_low
    raw_mid = tokens * diff_mid
    raw_high = tokens * diff_high
    ordered = sorted((raw_low, raw_mid, raw_high))
    assumptions.append(
        f"{diff.field}: index_options '{from_opt}' -> '{to_opt}' scaled by {tokens:.0f} tokens "
        f"(wide bounds pending sampling)."
    )
    return (ordered[0], ordered[1], ordered[2]), assumptions, warnings


def estimate_candidate(
    snapshot: Snapshot,
    candidate: Candidate,
    requires_sort: bool = False,
    requires_agg: bool = False,
    top_k: int = 10,
) -> EstimateResult:
    """Compute analytical storage, heap-risk, and throughput estimates for a candidate."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative.")

    total_low = 0.0
    total_mid = 0.0
    total_high = 0.0

    added_dv_weight = 0.0
    removed_dv_weight = 0.0
    has_index_options = False
    has_keyword_or_mv_or_norms = False

    warnings: list[str] = []
    assumptions: list[str] = []
    store_size = max(snapshot.store_size_bytes, 1)

    for diff in candidate.diffs:
        stats = snapshot.fields.get(diff.field)
        if stats is None:
            raise ValueError(
                f"Field {diff.field!r} not found in snapshot {snapshot.snapshot_id!r}."
            )

        if diff.setting == "doc_values":
            (d_low, d_mid, d_high), field_assumptions = _estimate_doc_values_delta(
                diff, stats, snapshot.segment_count
            )
            assumptions.extend(field_assumptions)
            if stats.type == "keyword" or stats.multi_val_ratio > 1.0:
                has_keyword_or_mv_or_norms = True
            if d_high > 0:
                added_dv_weight += min(max(d_high / store_size, 0.05), 1.0)
            elif d_low < 0:
                removed_dv_weight += min(max(abs(d_low) / store_size, 0.05), 1.0)

        elif diff.setting == "norms":
            has_keyword_or_mv_or_norms = True
            (d_low, d_mid, d_high), field_assumptions, field_warnings = _estimate_norms_delta(
                diff, stats, snapshot.doc_count, snapshot.segment_count
            )
            assumptions.extend(field_assumptions)
            for w in field_warnings:
                if w not in warnings:
                    warnings.append(w)

        elif diff.setting == "index_options":
            has_index_options = True
            (d_low, d_mid, d_high), field_assumptions, field_warnings = _estimate_index_options_delta(
                diff, stats
            )
            assumptions.extend(field_assumptions)
            for w in field_warnings:
                if w not in warnings:
                    warnings.append(w)
        else:
            raise ValueError(f"Unsupported diff setting {diff.setting!r}.")

        total_low += d_low
        total_mid += d_mid
        total_high += d_high

    ordered_size = sorted((total_low, total_mid, total_high))
    size_delta = RangeEstimate(
        low=ordered_size[0],
        mid=ordered_size[1],
        high=ordered_size[2],
        unit="bytes",
    )

    net_dv_weight = added_dv_weight - removed_dv_weight
    if net_dv_weight > 0:
        ingest_low = -6.5 * net_dv_weight
        ingest_mid = -3.2 * net_dv_weight
        ingest_high = -1.1 * net_dv_weight
    elif net_dv_weight < 0:
        abs_w = abs(net_dv_weight)
        ingest_low = 1.1 * abs_w
        ingest_mid = 3.2 * abs_w
        ingest_high = 6.5 * abs_w
    else:
        ingest_low, ingest_mid, ingest_high = 0.0, 0.0, 0.0

    ordered_ingest = sorted((ingest_low, ingest_mid, ingest_high))
    ingest_delta = RangeEstimate(
        low=ordered_ingest[0],
        mid=ordered_ingest[1],
        high=ordered_ingest[2],
        unit="pct",
    )

    ratio = abs(size_delta.high) / store_size
    if ratio > 0.35:
        jvm_heap_risk = "high"
    elif ratio > 0.15:
        jvm_heap_risk = "medium"
    else:
        jvm_heap_risk = "low"

    if has_index_options or snapshot.store_size_bytes == 0:
        confidence = "low"
    elif has_keyword_or_mv_or_norms:
        confidence = "medium"
    else:
        confidence = "high"

    assumptions.append(
        "doc_values reside in OS page cache (off-heap); indexing throughput band is heuristic."
    )

    recommendation = evaluate_rules(
        snapshot=snapshot,
        candidate=candidate,
        size_delta=size_delta,
        warnings=warnings,
        requires_sort=requires_sort,
        requires_agg=requires_agg,
    )

    return EstimateResult(
        candidate_id=candidate.candidate_id,
        read_only=True,
        index_size_delta_bytes=size_delta,
        indexing_throughput_delta_pct=ingest_delta,
        query_latency_p95_delta_ms=None,
        jvm_heap_risk=jvm_heap_risk,
        method="analytical",
        confidence=confidence,
        warnings=warnings,
        assumptions=assumptions,
        limitations=list(_DEFAULT_LIMITATIONS),
        recommendation=recommendation,
    )
