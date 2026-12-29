"""Unit tests for hypoes.rules."""

from __future__ import annotations

from datetime import datetime, timezone

from hypoes.estimator import RangeEstimate
from hypoes.registry import Candidate, FieldDiff, FieldMapping
from hypoes.rules import evaluate_rules
from hypoes.snapshot import FieldStats, Snapshot


def _snap(store_size_bytes: int = 10_000_000) -> Snapshot:
    return Snapshot(
        snapshot_id="snap_r",
        index_name="hypoes_lab_fiqa",
        created_at=datetime.now(timezone.utc),
        es_version="9.0.1",
        doc_count=1000,
        deleted_doc_count=0,
        store_size_bytes=store_size_bytes,
        segment_count=1,
        fields={
            "title": FieldStats(
                type="text",
                doc_values=False,
                non_null_count=1000,
                missing_count=0,
                cardinality=0,
                norms=True,
                index_options="positions",
            ),
            "text_len": FieldStats(
                type="integer",
                doc_values=False,
                non_null_count=1000,
                missing_count=0,
                cardinality=100,
            ),
        },
    )


def _cand(field: str, setting: str, from_val: bool | str, to_val: bool | str) -> Candidate:
    return Candidate(
        candidate_id="cand_000000000000",
        base_index="hypoes_lab_fiqa",
        snapshot_id="snap_r",
        diffs=[FieldDiff(field=field, setting=setting, from_val=from_val, to_val=to_val)],
        effective_mapping={"title": FieldMapping(type="text"), "text_len": FieldMapping(type="integer")},
        created_at=datetime.now(timezone.utc),
    )


def test_rule_rejects_text_doc_values() -> None:
    rec = evaluate_rules(
        _snap(),
        _cand("title", "doc_values", False, True),
        RangeEstimate(low=0.0, mid=0.0, high=0.0, unit="bytes"),
        warnings=[],
    )
    assert rec.action == "reject"
    assert rec.rule_triggered == "text_field_doc_values_unsupported"
    assert rec.decision_layer == "rule_based_v1"


def test_rule_low_overhead_sort_agg() -> None:
    rec = evaluate_rules(
        _snap(10_000_000),
        _cand("text_len", "doc_values", False, True),
        RangeEstimate(low=500.0, mid=800.0, high=1000.0, unit="bytes"),
        warnings=[],
        requires_sort=True,
    )
    assert rec.action == "benchmark_recommended"
    assert rec.rule_triggered == "doc_values_required_low_overhead"


def test_rule_high_storage_overhead() -> None:
    rec = evaluate_rules(
        _snap(10_000),
        _cand("text_len", "doc_values", False, True),
        RangeEstimate(low=1000.0, mid=1500.0, high=2000.0, unit="bytes"),
        warnings=[],
        requires_agg=True,
    )
    assert rec.action == "review_cardinality"
    assert rec.rule_triggered == "doc_values_high_storage_overhead"


def test_rule_warn_removing_doc_values_with_sort_agg() -> None:
    rec = evaluate_rules(
        _snap(),
        _cand("text_len", "doc_values", True, False),
        RangeEstimate(low=-1000.0, mid=-800.0, high=-500.0, unit="bytes"),
        warnings=[],
        requires_sort=True,
    )
    assert rec.action == "warn_not_recommended"
    assert rec.rule_triggered == "removing_doc_values_breaks_sort_agg"


def test_rule_default_preserves_warnings() -> None:
    rec = evaluate_rules(
        _snap(),
        _cand("title", "norms", True, False),
        RangeEstimate(low=-1100.0, mid=-1000.0, high=-850.0, unit="bytes"),
        warnings=["disables_bm25_length_norm"],
    )
    assert rec.action == "safe_candidate_to_benchmark"
    assert rec.rule_triggered == "default_verify_with_benchmark"
    assert "disables_bm25_length_norm" in rec.reasons
