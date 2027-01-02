"""Unit tests for the offline Block-Max MaxScore simulator."""

from __future__ import annotations

from collections import defaultdict
import pytest

from experiments.simulator.block_max import (
    BlockMaxIndex,
    _bm25_idf,
    _bm25_score,
    compare_query_configs,
)


def _exhaustive_topk(
    docs: list[tuple[str, str]],
    query_text: str,
    *,
    top_k: int,
    norms: bool = True,
    index_options: str = "positions",
) -> tuple[str, ...]:
    idx = BlockMaxIndex.from_documents(docs, block_size=128)
    terms = list(dict.fromkeys(query_text.lower().split()))
    scores: dict[int, float] = defaultdict(float)
    for term in terms:
        postings = idx.raw_postings.get(term, [])
        idf = _bm25_idf(idx.doc_count, len(postings))
        for doc_ord, tf in postings:
            scores[doc_ord] += _bm25_score(
                idf,
                tf,
                idx.doc_lens[doc_ord],
                idx.avg_doc_len,
                idx.k1,
                idx.b,
                norms=norms,
                index_options=index_options,
            )
    ranked = sorted(scores.items(), key=lambda kv: (kv[1], -kv[0]), reverse=True)[:top_k]
    return tuple(idx.doc_ids[d] for d, _ in ranked)


def test_simulator_matches_exhaustive_topk_and_skips_blocks() -> None:
    docs: list[tuple[str, str]] = []
    # 500 filler docs with weak single occurrence of "alpha"
    for i in range(500):
        docs.append((f"d{i}", "alpha " + " ".join(["noise"] * 30)))
    # 15 short high-impact docs repeating "alpha"
    for i in range(500, 515):
        docs.append((f"d{i}", "alpha alpha alpha alpha"))

    index = BlockMaxIndex.from_documents(docs, block_size=16)
    res = index.simulate_query("alpha", top_k=5, norms=True, index_options="positions")
    expected = _exhaustive_topk(docs, "alpha", top_k=5, norms=True, index_options="positions")

    assert res.top_doc_ids == expected
    assert res.blocks_skipped > 0
    assert res.docs_skipped > 0
    assert res.docs_scored + res.docs_skipped == res.docs_total_postings
    assert res.blocks_scored + res.blocks_skipped == res.blocks_total
    assert 0.0 < res.pruning_ratio < 1.0


def test_flat_scores_prune_fewer_blocks_than_peaked_scores() -> None:
    docs: list[tuple[str, str]] = []
    for i in range(400):
        docs.append((f"d{i}", "alpha " + " ".join(["filler"] * 25)))
    for i in range(400, 412):
        docs.append((f"d{i}", "alpha alpha alpha alpha alpha"))

    index = BlockMaxIndex.from_documents(docs, block_size=16)
    peaked = index.simulate_query("alpha", top_k=5, norms=True, index_options="positions")
    flat = index.simulate_query("alpha", top_k=5, norms=False, index_options="docs")

    # Dropping norms + TF flattens every doc to the exact same BM25 score.
    assert peaked.pruning_ratio >= flat.pruning_ratio
    assert flat.blocks_skipped <= peaked.blocks_skipped


def test_edge_cases_empty_and_oov_queries() -> None:
    index = BlockMaxIndex.from_documents([("d1", "hello world")], block_size=4)
    empty = index.simulate_query("", top_k=5)
    oov = index.simulate_query("nonexistent_token", top_k=5)

    assert empty.docs_scored == 0
    assert empty.top_doc_ids == ()
    assert oov.docs_scored == 0
    assert oov.pruning_ratio == 0.0


def test_invalid_inputs_fail_loudly() -> None:
    index = BlockMaxIndex.from_documents([("d1", "hello")], block_size=4)
    with pytest.raises(ValueError, match="top_k"):
        index.simulate_query("hello", top_k=0)
    with pytest.raises(ValueError, match="index_options"):
        index.simulate_query("hello", index_options="offsets")
    with pytest.raises(ValueError, match="block_size"):
        BlockMaxIndex.from_documents([("d1", "hello")], block_size=0)


def test_compare_query_configs_returns_all_four_configs() -> None:
    docs = [(f"d{i}", f"term{i % 5} shared token") for i in range(60)]
    index = BlockMaxIndex.from_documents(docs, block_size=16)
    summary = compare_query_configs(index, {"q1": "term1 shared"}, top_k=5)
    assert len(summary) == 4
    assert {row["config"] for row in summary} == {
        "baseline (norms=True, positions)",
        "norms_off (norms=False, positions)",
        "io_docs (norms=True, docs)",
        "norms_off+io_docs",
    }
