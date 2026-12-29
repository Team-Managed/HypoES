"""Unit tests for hypoes.estimator."""

from __future__ import annotations

from datetime import datetime, timezone

from hypoes.estimator import estimate_candidate
from hypoes.registry import FieldDiff, FieldMapping, VirtualIndexRegistry
from hypoes.snapshot import FieldStats, Snapshot


def _build_snapshot() -> Snapshot:
    return Snapshot(
        snapshot_id="snap_test",
        index_name="hypoes_lab_fiqa",
        created_at=datetime.now(timezone.utc),
        es_version="9.0.1",
        doc_count=57638,
        deleted_doc_count=0,
        store_size_bytes=50_000_000,
        segment_count=5,
        fields={
            "text_len": FieldStats(
                type="integer",
                doc_values=False,
                non_null_count=57638,
                missing_count=0,
                cardinality=900,
                min_numeric=1.0,
                max_numeric=2000.0,
            ),
            "has_numbers": FieldStats(
                type="boolean",
                doc_values=False,
                non_null_count=57638,
                missing_count=0,
                cardinality=2,
            ),
            "doc_len_bucket": FieldStats(
                type="keyword",
                doc_values=False,
                non_null_count=57638,
                missing_count=0,
                cardinality=3,
                avg_byte_len=6.0,
                multi_val_ratio=1.5,
            ),
            "empty_num": FieldStats(
                type="integer",
                doc_values=False,
                non_null_count=0,
                missing_count=57638,
                cardinality=0,
            ),
            "title": FieldStats(
                type="text",
                doc_values=False,
                non_null_count=57638,
                missing_count=0,
                cardinality=0,
                avg_doc_len=12.0,
                total_tokens=691656,
                norms=True,
                index_options="positions",
            ),
        },
    )


def _registry_for(snap: Snapshot) -> VirtualIndexRegistry:
    reg = VirtualIndexRegistry()
    reg.import_base_mapping(
        snap.index_name,
        snap.snapshot_id,
        {
            name: FieldMapping(
                type=fs.type,
                doc_values=fs.doc_values if fs.type != "text" else None,
                norms=fs.norms,
                index_options=fs.index_options,
            )
            for name, fs in snap.fields.items()
        },
    )
    return reg


def test_doc_values_monotonic_and_sign_flip() -> None:
    snap = _build_snapshot()
    reg = _registry_for(snap)

    c_on = reg.register_candidate(
        snap.index_name,
        snap.snapshot_id,
        [FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=True)],
    )
    c_off = reg.register_candidate(
        snap.index_name,
        snap.snapshot_id,
        [FieldDiff(field="text_len", setting="doc_values", from_val=True, to_val=False)],
    )

    res_on = estimate_candidate(snap, c_on, requires_sort=True)
    res_off = estimate_candidate(snap, c_off, requires_sort=True)

    assert res_on.read_only is True
    assert res_off.read_only is True

    d_on = res_on.index_size_delta_bytes
    d_off = res_off.index_size_delta_bytes
    assert d_on.low <= d_on.mid <= d_on.high
    assert d_off.low <= d_off.mid <= d_off.high
    assert d_on.low > 0
    assert d_off.high < 0
    assert abs(d_on.mid + d_off.mid) < 1e-6


def test_zero_cardinality_and_boolean_and_keyword_multival() -> None:
    snap = _build_snapshot()
    reg = _registry_for(snap)

    for field_name in ("empty_num", "has_numbers", "doc_len_bucket"):
        cand = reg.register_candidate(
            snap.index_name,
            snap.snapshot_id,
            [FieldDiff(field=field_name, setting="doc_values", from_val=False, to_val=True)],
        )
        res = estimate_candidate(snap, cand)
        d = res.index_size_delta_bytes
        assert d.low <= d.mid <= d.high
        assert res.indexing_throughput_delta_pct.low <= res.indexing_throughput_delta_pct.mid <= res.indexing_throughput_delta_pct.high
        if field_name == "empty_num":
            assert d.low == 0.0 and d.high == 0.0
        else:
            assert d.mid > 0.0


def test_norms_disable_emits_warning_and_negative_delta() -> None:
    snap = _build_snapshot()
    reg = _registry_for(snap)
    cand = reg.register_candidate(
        snap.index_name,
        snap.snapshot_id,
        [FieldDiff(field="title", setting="norms", from_val=True, to_val=False)],
    )
    res = estimate_candidate(snap, cand)
    assert "disables_bm25_length_norm" in res.warnings
    assert res.index_size_delta_bytes.low <= res.index_size_delta_bytes.mid <= res.index_size_delta_bytes.high
    assert res.index_size_delta_bytes.mid < 0
    assert res.index_size_delta_bytes.mid == -float(snap.doc_count)


def test_index_options_drop_positions_and_docs_warnings() -> None:
    snap = _build_snapshot()
    reg = _registry_for(snap)

    c_freqs = reg.register_candidate(
        snap.index_name,
        snap.snapshot_id,
        [FieldDiff(field="title", setting="index_options", from_val="positions", to_val="freqs")],
    )
    res_freqs = estimate_candidate(snap, c_freqs)
    assert "disables_phrase_proximity_queries" in res_freqs.warnings
    assert "disables_bm25_term_freq" not in res_freqs.warnings
    assert res_freqs.index_size_delta_bytes.low <= res_freqs.index_size_delta_bytes.mid <= res_freqs.index_size_delta_bytes.high
    assert res_freqs.index_size_delta_bytes.high < 0
    assert res_freqs.confidence == "low"

    c_docs = reg.register_candidate(
        snap.index_name,
        snap.snapshot_id,
        [FieldDiff(field="title", setting="index_options", from_val="positions", to_val="docs")],
    )
    res_docs = estimate_candidate(snap, c_docs)
    assert "disables_phrase_proximity_queries" in res_docs.warnings
    assert "disables_bm25_term_freq" in res_docs.warnings
    assert res_docs.index_size_delta_bytes.mid < res_freqs.index_size_delta_bytes.mid
