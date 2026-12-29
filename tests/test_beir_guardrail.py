"""Tests for BEIR bulk indexer guardrails and derived metadata extraction."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from experiments.beir_loader.indexer import (
    INDEX_PREFIX,
    bulk_index_documents,
    iter_bulk_actions,
    validate_es_target,
    write_manifest,
)
from experiments.beir_loader.loader import (
    DERIVED_METADATA_FIELDS,
    DOC_LEN_MEDIUM_MAX,
    DOC_LEN_SHORT_MAX,
    SUPPORTED_DATASETS,
    compute_derived_metadata,
    get_dataset_splits,
    iter_corpus,
    iter_queries,
)


def test_supported_datasets_include_required_tiers() -> None:
    assert "scifact" in SUPPORTED_DATASETS
    assert "fiqa" in SUPPORTED_DATASETS
    assert "nfcorpus" in SUPPORTED_DATASETS
    assert get_dataset_splits("fiqa") == ("train", "dev", "test")
    assert get_dataset_splits("nfcorpus") == ("train", "dev", "test")
    assert "test" in get_dataset_splits("scifact")


def test_guardrail_refuses_remote_hosts_by_default() -> None:
    for remote_url in (
        "http://prod-es.example.com:9200",
        "https://cluster.internal:9200",
        "http://10.0.1.5:9200",
    ):
        with pytest.raises(PermissionError, match="non-localhost"):
            validate_es_target(remote_url, f"{INDEX_PREFIX}scifact_dv1_n1_io_positions")


def test_guardrail_allows_remote_host_only_with_explicit_flag() -> None:
    validate_es_target(
        "https://remote-lab.example.com:9200",
        f"{INDEX_PREFIX}fiqa_dv0_n1_io_freqs",
        allow_remote_lab=True,
    )


def test_guardrail_allows_localhost_variants() -> None:
    for local_url in (
        "http://localhost:9200",
        "http://127.0.0.1:9200",
        "http://[::1]:9200",
    ):
        validate_es_target(local_url, f"{INDEX_PREFIX}nfcorpus_dv1_n0_io_docs")


def test_guardrail_refuses_non_lab_index_names() -> None:
    for bad_index in ("", "fiqa", "prod_fiqa", "hypoes_fiqa", "LAB_hypoes_lab_fiqa"):
        with pytest.raises(ValueError, match=INDEX_PREFIX):
            validate_es_target("http://127.0.0.1:9200", bad_index)


def test_guardrail_rejects_invalid_url_scheme_and_missing_host() -> None:
    with pytest.raises(ValueError, match="scheme"):
        validate_es_target("ftp://localhost:9200", f"{INDEX_PREFIX}scifact")
    with pytest.raises(ValueError, match="hostname"):
        validate_es_target("http://:9200", f"{INDEX_PREFIX}scifact")


def test_bulk_index_documents_checks_guardrails_before_es_import() -> None:
    with pytest.raises(PermissionError, match="non-localhost"):
        bulk_index_documents(
            es_url="http://prod.example.com:9200",
            index_name=f"{INDEX_PREFIX}fiqa",
            docs=[],
        )

    with pytest.raises(ValueError, match=INDEX_PREFIX):
        bulk_index_documents(
            es_url="http://127.0.0.1:9200",
            index_name="production_docs",
            docs=[],
        )


def test_derived_metadata_exact_fields_and_no_synthetic_fields() -> None:
    meta = compute_derived_metadata(
        title="Q3 Earnings Report",
        text="Revenue grew 14 percent in 2025 across all regions.",
    )
    assert set(meta.keys()) == {
        "title_len",
        "text_len",
        "doc_len_bucket",
        "has_numbers",
    }
    assert meta["title_len"] == 3
    assert meta["text_len"] == 9
    assert meta["doc_len_bucket"] == "short"
    assert meta["has_numbers"] is True
    assert "synthetic_year" not in meta
    assert "synthetic_year" not in DERIVED_METADATA_FIELDS


def test_derived_metadata_edge_cases() -> None:
    empty = compute_derived_metadata("", "")
    assert empty == {
        "title_len": 0,
        "text_len": 0,
        "doc_len_bucket": "short",
        "has_numbers": False,
    }

    whitespace = compute_derived_metadata("   \t\n  ", "   \n ")
    assert whitespace == {
        "title_len": 0,
        "text_len": 0,
        "doc_len_bucket": "short",
        "has_numbers": False,
    }

    # Digits only in title must not set has_numbers (derived from document text)
    title_only_digit = compute_derived_metadata("Study 2024", "alpha beta gamma")
    assert title_only_digit["has_numbers"] is False

    # Bucket boundary checks
    short_text = " ".join(["tok"] * DOC_LEN_SHORT_MAX)
    med_low_text = " ".join(["tok"] * (DOC_LEN_SHORT_MAX + 1))
    med_high_text = " ".join(["tok"] * DOC_LEN_MEDIUM_MAX)
    long_text = " ".join(["tok"] * (DOC_LEN_MEDIUM_MAX + 1))

    assert compute_derived_metadata("t", short_text)["doc_len_bucket"] == "short"
    assert compute_derived_metadata("t", med_low_text)["doc_len_bucket"] == "medium"
    assert compute_derived_metadata("t", med_high_text)["doc_len_bucket"] == "medium"
    assert compute_derived_metadata("t", long_text)["doc_len_bucket"] == "long"


def test_iter_corpus_streams_and_computes_metadata(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    rows = [
        {"_id": "d1", "title": "Alpha Beta", "text": "Contains 42 tokens."},
        {"_id": "d2", "title": "", "text": "No digits here at all"},
    ]
    corpus_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    gen = iter_corpus(tmp_path)
    assert inspect.isgenerator(gen)

    docs = list(gen)
    assert len(docs) == 2
    assert docs[0]["doc_id"] == "d1"
    assert docs[0]["title_len"] == 2
    assert docs[0]["text_len"] == 3
    assert docs[0]["has_numbers"] is True
    assert docs[1]["doc_id"] == "d2"
    assert docs[1]["has_numbers"] is False

    actions_gen = iter_bulk_actions(docs, f"{INDEX_PREFIX}scifact")
    assert inspect.isgenerator(actions_gen)
    actions = list(actions_gen)
    assert actions[0]["_index"] == f"{INDEX_PREFIX}scifact"
    assert actions[0]["_id"] == "d1"


def test_iter_queries_pools_unique_splits(tmp_path: Path) -> None:
    queries_file = tmp_path / "queries.jsonl"
    qrows = [
        {"_id": "q1", "text": "first query"},
        {"_id": "q2", "text": "second query"},
        {"_id": "q3", "text": "unused query"},
    ]
    queries_file.write_text("\n".join(json.dumps(r) for r in qrows) + "\n", encoding="utf-8")

    qrels_dir = tmp_path / "qrels"
    qrels_dir.mkdir()
    (qrels_dir / "train.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    (qrels_dir / "dev.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td2\t1\nq2\td2\t1\n", encoding="utf-8"
    )

    gen = iter_queries(tmp_path, dataset="fiqa")
    assert inspect.isgenerator(gen)

    queries = list(gen)
    assert [q["query_id"] for q in queries] == ["q1", "q2"]
    assert queries[0]["split"] == "train"
    assert queries[1]["split"] == "dev"


def test_write_manifest_documents_four_derived_fields(tmp_path: Path) -> None:
    manifest_path = write_manifest(
        output_path=tmp_path / "manifest.json",
        dataset="scifact",
        index_name=f"{INDEX_PREFIX}scifact_dv1_n1_io_positions",
        doc_count=5183,
        es_url="http://127.0.0.1:9200",
        chunk_size=500,
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["dataset"] == "scifact"
    assert data["doc_count"] == 5183
    assert data["streaming_bulk"] is True
    assert data["contains_synthetic_fields"] is False
    assert set(data["derived_metadata_fields"].keys()) == {
        "title_len",
        "text_len",
        "doc_len_bucket",
        "has_numbers",
    }
    assert "synthetic_year" not in json.dumps(data)
