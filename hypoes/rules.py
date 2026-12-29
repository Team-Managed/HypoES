"""Deterministic rule engine for HypoES what-if recommendations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from hypoes.registry import Candidate
from hypoes.snapshot import Snapshot

if TYPE_CHECKING:
    from hypoes.estimator import RangeEstimate

HIGH_STORAGE_OVERHEAD_RATIO = 0.15


class Recommendation(BaseModel):
    """Rule-based recommendation emitted alongside an analytical estimate."""

    action: str
    rule_triggered: str
    decision_layer: str = "rule_based_v1"
    reasons: list[str] = Field(default_factory=list)


def evaluate_rules(
    snapshot: Snapshot,
    candidate: Candidate,
    size_delta: RangeEstimate,
    warnings: list[str],
    requires_sort: bool = False,
    requires_agg: bool = False,
) -> Recommendation:
    """Evaluate deterministic v1 rules in strict priority order."""
    reasons: list[str] = list(warnings)

    # Rule 1: text fields never support doc_values in Elasticsearch.
    for diff in candidate.diffs:
        field_stats = snapshot.fields.get(diff.field)
        if (
            field_stats is not None
            and field_stats.type == "text"
            and diff.setting == "doc_values"
        ):
            reasons.append(
                f"Field '{diff.field}' has type 'text', which does not support doc_values."
            )
            return Recommendation(
                action="reject",
                rule_triggered="text_field_doc_values_unsupported",
                reasons=reasons,
            )

    store_size = max(snapshot.store_size_bytes, 1)
    overhead_ratio = size_delta.high / store_size

    enabling_doc_values = any(
        d.setting == "doc_values" and d.to_val is True for d in candidate.diffs
    )
    disabling_doc_values = any(
        d.setting == "doc_values" and d.to_val is False for d in candidate.diffs
    )

    # Rule 2/3 (warning accumulation already reflected in `reasons`).

    # Rule 4: doc_values enabled, sort/agg required, overhead <= 15%.
    if enabling_doc_values and (requires_sort or requires_agg) and overhead_ratio <= HIGH_STORAGE_OVERHEAD_RATIO:
        reasons.append(
            f"Estimated upper storage overhead ({overhead_ratio:.1%}) is within the "
            f"{HIGH_STORAGE_OVERHEAD_RATIO:.0%} threshold for sort/agg workloads."
        )
        return Recommendation(
            action="benchmark_recommended",
            rule_triggered="doc_values_required_low_overhead",
            reasons=reasons,
        )

    # Rule 5: doc_values enabled with overhead > 15%.
    if enabling_doc_values and overhead_ratio > HIGH_STORAGE_OVERHEAD_RATIO:
        reasons.append(
            f"Estimated upper storage overhead ({overhead_ratio:.1%}) exceeds the "
            f"{HIGH_STORAGE_OVERHEAD_RATIO:.0%} threshold."
        )
        return Recommendation(
            action="review_cardinality",
            rule_triggered="doc_values_high_storage_overhead",
            reasons=reasons,
        )

    # Rule 6: disabling doc_values when sort or agg is required.
    if disabling_doc_values and (requires_sort or requires_agg):
        reasons.append(
            "Disabling doc_values breaks sorting and aggregations on structured fields."
        )
        return Recommendation(
            action="warn_not_recommended",
            rule_triggered="removing_doc_values_breaks_sort_agg",
            reasons=reasons,
        )

    # Rule 7: default fallback.
    reasons.append("Validate analytical bounds with an isolated lab benchmark before changing production.")
    return Recommendation(
        action="safe_candidate_to_benchmark",
        rule_triggered="default_verify_with_benchmark",
        reasons=reasons,
    )
