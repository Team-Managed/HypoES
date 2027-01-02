"""Lightweight offline Lucene-style Block-Max MaxScore simulator.

Simulates Document-at-a-Time (DAAT) top-k evaluation with block-level upper
bounds (default block_size=128, matching Lucene's ForUtil.BLOCK_SIZE) so users
can inspect how toggling ``norms`` or ``index_options`` shifts:
  - per-block max BM25 impact scores
  - ``blocks_skipped`` / ``blocks_scored``
  - ``docs_skipped`` / ``docs_scored``
  - ``pruning_ratio``

without rebuilding any index in Elasticsearch.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from experiments.qep.features import DEFAULT_BM25_B, DEFAULT_BM25_K1, EPS, tokenize

DEFAULT_BLOCK_SIZE = 128


@dataclass(frozen=True)
class PostingBlock:
    """Single block of postings for a term with its precomputed max BM25 score."""

    block_id: int
    start_doc_ord: int
    end_doc_ord: int
    max_score: float
    entries: tuple[tuple[int, float], ...]  # sorted (doc_ord, bm25_score)


@dataclass(frozen=True)
class SimulationResult:
    """Hardware-independent execution work counts for one simulated query."""

    query_text: str
    top_k: int
    norms: bool
    index_options: str
    blocks_total: int
    blocks_scored: int
    blocks_skipped: int
    docs_total_postings: int
    docs_scored: int
    docs_skipped: int
    pruning_ratio: float
    final_threshold: float
    top_doc_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "query_text": self.query_text,
            "top_k": self.top_k,
            "norms": self.norms,
            "index_options": self.index_options,
            "blocks_total": self.blocks_total,
            "blocks_scored": self.blocks_scored,
            "blocks_skipped": self.blocks_skipped,
            "docs_total_postings": self.docs_total_postings,
            "docs_scored": self.docs_scored,
            "docs_skipped": self.docs_skipped,
            "pruning_ratio": round(self.pruning_ratio, 6),
            "final_threshold": round(self.final_threshold, 6),
            "top_doc_ids": list(self.top_doc_ids),
        }


def _bm25_idf(doc_count: int, df: int) -> float:
    if doc_count <= 0 or df <= 0:
        return 0.0
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def _bm25_score(
    idf: float,
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    k1: float,
    b: float,
    *,
    norms: bool,
    index_options: str,
) -> float:
    eff_tf = 1 if index_options == "docs" else tf
    eff_b = b if norms else 0.0
    denom = eff_tf + k1 * (1.0 - eff_b + eff_b * (doc_len / max(avg_doc_len, EPS)))
    return idf * (eff_tf * (k1 + 1.0)) / max(denom, EPS)


class BlockMaxIndex:
    """In-memory blocked inverted index for hypothetical BM25 pruning simulation."""

    def __init__(
        self,
        doc_ids: list[str],
        raw_postings: dict[str, list[tuple[int, int]]],
        doc_lens: list[int],
        avg_doc_len: float,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.doc_ids = doc_ids
        self.doc_count = len(doc_ids)
        self.raw_postings = raw_postings
        self.doc_lens = doc_lens
        self.avg_doc_len = avg_doc_len
        self.block_size = block_size
        self.k1 = k1
        self.b = b
        self._block_cache: dict[tuple[bool, str], dict[str, tuple[PostingBlock, ...]]] = {}

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[tuple[str, str]],
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> BlockMaxIndex:
        """Build raw postings from (doc_id, text) pairs."""
        doc_ids: list[str] = []
        doc_lens: list[int] = []
        raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        total_len = 0

        for doc_ord, (doc_id, text) in enumerate(documents):
            tokens = tokenize(text)
            doc_len = len(tokens)
            doc_ids.append(str(doc_id))
            doc_lens.append(doc_len)
            total_len += doc_len
            if doc_len == 0:
                continue
            for term, tf in Counter(tokens).items():
                raw_postings[term].append((doc_ord, int(tf)))

        avg_doc_len = (total_len / len(doc_ids)) if doc_ids else 0.0
        return cls(
            doc_ids=doc_ids,
            raw_postings=dict(raw_postings),
            doc_lens=doc_lens,
            avg_doc_len=avg_doc_len,
            block_size=block_size,
            k1=k1,
            b=b,
        )

    def _build_term_blocks(
        self,
        term: str,
        *,
        norms: bool,
        index_options: str,
    ) -> tuple[PostingBlock, ...]:
        postings = self.raw_postings.get(term)
        if not postings:
            return ()
        idf = _bm25_idf(self.doc_count, len(postings))
        scored: list[tuple[int, float]] = [
            (
                doc_ord,
                _bm25_score(
                    idf,
                    tf,
                    self.doc_lens[doc_ord],
                    self.avg_doc_len,
                    self.k1,
                    self.b,
                    norms=norms,
                    index_options=index_options,
                ),
            )
            for doc_ord, tf in postings
        ]

        blocks: list[PostingBlock] = []
        for idx, start in enumerate(range(0, len(scored), self.block_size)):
            chunk = tuple(scored[start : start + self.block_size])
            max_sc = max(score for _, score in chunk)
            blocks.append(
                PostingBlock(
                    block_id=idx,
                    start_doc_ord=chunk[0][0],
                    end_doc_ord=chunk[-1][0],
                    max_score=max_sc,
                    entries=chunk,
                )
            )
        return tuple(blocks)

    def get_blocks(
        self,
        term: str,
        *,
        norms: bool = True,
        index_options: str = "positions",
    ) -> tuple[PostingBlock, ...]:
        if index_options not in ("docs", "freqs", "positions"):
            raise ValueError(f"Unsupported index_options: {index_options!r}")
        key = (bool(norms), index_options)
        cache = self._block_cache.setdefault(key, {})
        if term not in cache:
            cache[term] = self._build_term_blocks(
                term, norms=bool(norms), index_options=index_options
            )
        return cache[term]

    def simulate_query(
        self,
        query_text: str,
        *,
        top_k: int = 10,
        norms: bool = True,
        index_options: str = "positions",
    ) -> SimulationResult:
        """Simulate exact-result DAAT Block-Max MaxScore top-k pruning.

        Terms are ordered by descending global maxScore (MaxScore essential /
        non-essential partitioning intuition). Within each block window of size
        ``block_size`` over document ordinals, any block group whose sum of
        available block upper bounds cannot beat the current top-k threshold
        is skipped entirely.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        terms = list(dict.fromkeys(tokenize(query_text)))
        if not terms or self.doc_count == 0:
            return SimulationResult(
                query_text=query_text,
                top_k=top_k,
                norms=bool(norms),
                index_options=index_options,
                blocks_total=0,
                blocks_scored=0,
                blocks_skipped=0,
                docs_total_postings=0,
                docs_scored=0,
                docs_skipped=0,
                pruning_ratio=0.0,
                final_threshold=0.0,
                top_doc_ids=(),
            )

        term_blocks = [
            self.get_blocks(t, norms=norms, index_options=index_options) for t in terms
        ]
        term_blocks = [bs for bs in term_blocks if bs]
        if not term_blocks:
            return SimulationResult(
                query_text=query_text,
                top_k=top_k,
                norms=bool(norms),
                index_options=index_options,
                blocks_total=0,
                blocks_scored=0,
                blocks_skipped=0,
                docs_total_postings=0,
                docs_scored=0,
                docs_skipped=0,
                pruning_ratio=0.0,
                final_threshold=0.0,
                top_doc_ids=(),
            )

        # Order terms by descending term max score (MaxScore style).
        term_blocks.sort(key=lambda bs: max(b.max_score for b in bs), reverse=True)

        blocks_total = sum(len(bs) for bs in term_blocks)
        docs_total_postings = sum(len(b.entries) for bs in term_blocks for b in bs)

        # Map each posting block to its doc-id window bucket (aligned to block_size).
        window_map: dict[int, list[PostingBlock]] = defaultdict(list)
        for bs in term_blocks:
            for block in bs:
                win_start = block.start_doc_ord // self.block_size
                win_end = block.end_doc_ord // self.block_size
                for win_id in range(win_start, win_end + 1):
                    window_map[win_id].append(block)

        # Process windows using MaxScore upper-bound pruning:
        # evaluate highest-upper-bound windows first so the top-k threshold climbs
        # realistically (mirroring impactful block-max ordering).
        ordered_windows = sorted(
            window_map.items(),
            key=lambda kv: sum(b.max_score for b in kv[1]),
            reverse=True,
        )

        # Min-heap of (score, -doc_ord) so ties break deterministically by smaller doc_ord.
        heap: list[tuple[float, int]] = []
        threshold = 0.0
        scored_block_keys: set[tuple[int, int]] = set()
        docs_scored = 0
        window_doc_seen: set[int] = set()

        for win_id, win_blocks in ordered_windows:
            win_lo = win_id * self.block_size
            win_hi = win_lo + self.block_size - 1
            # Deduplicate block upper bounds within window.
            unique_upper: dict[int, float] = {}
            for blk in win_blocks:
                key_id = id(blk)
                if key_id not in unique_upper:
                    unique_upper[key_id] = blk.max_score
            window_upper = sum(unique_upper.values())

            if len(heap) >= top_k and window_upper <= threshold + EPS:
                continue

            doc_scores: dict[int, float] = defaultdict(float)
            for blk in win_blocks:
                scored_block_keys.add((win_id, id(blk)))
                for doc_ord, sc in blk.entries:
                    if win_lo <= doc_ord <= win_hi:
                        doc_scores[doc_ord] += sc
                        docs_scored += 1

            for doc_ord, total_sc in doc_scores.items():
                if doc_ord in window_doc_seen:
                    continue
                window_doc_seen.add(doc_ord)
                if len(heap) < top_k:
                    heapq.heappush(heap, (total_sc, -doc_ord))
                    if len(heap) == top_k:
                        threshold = heap[0][0]
                elif total_sc > threshold or (
                    math.isclose(total_sc, threshold, rel_tol=0.0, abs_tol=EPS)
                    and -doc_ord > heap[0][1]
                ):
                    heapq.heapreplace(heap, (total_sc, -doc_ord))
                    threshold = heap[0][0]

        # Count distinct blocks touched vs skipped.
        distinct_scored_blocks = {blk_id for _, blk_id in scored_block_keys}
        blocks_scored = min(len(distinct_scored_blocks), blocks_total)
        blocks_skipped = max(blocks_total - blocks_scored, 0)
        docs_skipped = max(docs_total_postings - docs_scored, 0)
        pruning_ratio = (
            docs_skipped / docs_total_postings if docs_total_postings > 0 else 0.0
        )

        ranked = sorted(heap, key=lambda pair: (pair[0], pair[1]), reverse=True)
        top_doc_ids = tuple(self.doc_ids[-neg_ord] for _, neg_ord in ranked)

        return SimulationResult(
            query_text=query_text,
            top_k=top_k,
            norms=bool(norms),
            index_options=index_options,
            blocks_total=blocks_total,
            blocks_scored=blocks_scored,
            blocks_skipped=blocks_skipped,
            docs_total_postings=docs_total_postings,
            docs_scored=docs_scored,
            docs_skipped=docs_skipped,
            pruning_ratio=pruning_ratio,
            final_threshold=threshold,
            top_doc_ids=top_doc_ids,
        )


def compare_query_configs(
    index: BlockMaxIndex,
    queries: Mapping[str, str],
    *,
    top_k: int = 10,
    configs: tuple[tuple[str, bool, str], ...] = (
        ("baseline (norms=True, positions)", True, "positions"),
        ("norms_off (norms=False, positions)", False, "positions"),
        ("io_docs (norms=True, docs)", True, "docs"),
        ("norms_off+io_docs", False, "docs"),
    ),
) -> list[dict[str, object]]:
    """Compare simulated pruning work across hypothetical BM25 configs."""
    summary: list[dict[str, object]] = []
    for label, norms, io in configs:
        total_blocks = 0
        skipped_blocks = 0
        total_docs = 0
        scored_docs = 0
        for qtext in queries.values():
            res = index.simulate_query(
                qtext, top_k=top_k, norms=norms, index_options=io
            )
            total_blocks += res.blocks_total
            skipped_blocks += res.blocks_skipped
            total_docs += res.docs_total_postings
            scored_docs += res.docs_scored
        summary.append(
            {
                "config": label,
                "norms": norms,
                "index_options": io,
                "queries": len(queries),
                "blocks_total": total_blocks,
                "blocks_skipped": skipped_blocks,
                "block_skip_pct": round(
                    (skipped_blocks / total_blocks * 100.0) if total_blocks else 0.0, 2
                ),
                "docs_total_postings": total_docs,
                "docs_scored": scored_docs,
                "doc_prune_pct": round(
                    ((total_docs - scored_docs) / total_docs * 100.0) if total_docs else 0.0,
                    2,
                ),
            }
        )
    return summary


def _load_corpus(path: str | Path) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = str(obj.get("_id") or obj.get("id") or obj.get("doc_id"))
            text = f"{obj.get('title', '')} {obj.get('text', '')}".strip()
            docs.append((doc_id, text))
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate Lucene Block-Max MaxScore pruning across hypothetical configs."
    )
    parser.add_argument("--corpus", required=True, help="Path to BEIR corpus.jsonl")
    parser.add_argument("--queries", required=True, help="Path to {query_id: text} JSON")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on queries (0=all)")
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args(argv)

    docs = _load_corpus(args.corpus)
    index = BlockMaxIndex.from_documents(docs, block_size=args.block_size)
    raw_queries: dict[str, str] = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    if args.limit > 0:
        raw_queries = dict(list(raw_queries.items())[: args.limit])

    summary = compare_query_configs(index, raw_queries, top_k=args.top_k)

    print(f"# Block-Max MaxScore Simulation (block_size={args.block_size}, top_k={args.top_k})")
    print("| Config | Queries | Blocks Skipped | Block Skip % | Docs Scored / Total | Doc Prune % |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary:
        print(
            f"| {row['config']} | {row['queries']} | {row['blocks_skipped']} / {row['blocks_total']} "
            f"| {row['block_skip_pct']:.1f}% | {row['docs_scored']} / {row['docs_total_postings']} "
            f"| {row['doc_prune_pct']:.1f}% |"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
