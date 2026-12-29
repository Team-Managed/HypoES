"""Offline analytical BM25 term stats and QEP Feature Sets A, B, and C.

Zero query execution is performed: all term statistics (df, idf, maxScore,
score variance, top-k posting overlap) are computed offline from tokenized
corpus documents.

Feature Sets:
  - Set A (df_only):
      query_len, sum_df, max_df, min_df, df_ratio_max_min
  - Set B (tonellotto_2011):
      Set A + sum_max_score, max_term_max_score, min_term_max_score,
              mean_score_var, mean_topk_overlap
  - Set C (tonellotto_plus_flatness):
      Set B + max_score_cv, top1_top2_ratio, max_score_range_norm,
              doc_values_enabled, norms_enabled, index_options_ord,
              num_segments, top_k, log_cardinality
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from experiments.benchmark.grid import INDEX_OPTIONS_ORDER

EPS = 1e-9
DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.75
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

SET_A_FEATURES: tuple[str, ...] = (
    "query_len",
    "sum_df",
    "max_df",
    "min_df",
    "df_ratio_max_min",
)

SET_B_FEATURES: tuple[str, ...] = SET_A_FEATURES + (
    "sum_max_score",
    "max_term_max_score",
    "min_term_max_score",
    "mean_score_var",
    "mean_topk_overlap",
)

CONFIG_ONLY_FEATURES: tuple[str, ...] = (
    "doc_values_enabled",
    "norms_enabled",
    "index_options_ord",
    "num_segments",
    "top_k",
    "log_cardinality",
    "requires_sort",
    "requires_agg",
)

SET_B_CONFIG_FEATURES: tuple[str, ...] = SET_B_FEATURES + CONFIG_ONLY_FEATURES

SET_C_FEATURES: tuple[str, ...] = SET_B_CONFIG_FEATURES + (
    "max_score_cv",
    "top1_top2_ratio",
    "max_score_range_norm",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "df_only": SET_A_FEATURES,
    "tonellotto_2011": SET_B_FEATURES,
    "tonellotto_plus_config": SET_B_CONFIG_FEATURES,
    "tonellotto_plus_flatness": SET_C_FEATURES,
}


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer matching standard BM25 analysis."""
    if not text:
        return []
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class TermStats:
    """Offline BM25 statistics for a single corpus term."""

    df: int
    idf: float
    max_score: float
    score_var: float
    topk_doc_ids: frozenset[str] = field(default_factory=frozenset)


def _bm25_idf(doc_count: int, df: int) -> float:
    """Standard Lucene BM25 IDF."""
    if doc_count <= 0 or df <= 0:
        return 0.0
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def _bm25_tf_score(
    idf: float,
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    k1: float,
    b: float,
) -> float:
    denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_doc_len, EPS)))
    return idf * (tf * (k1 + 1.0)) / max(denom, EPS)


class CorpusIndexStats:
    """Offline analytical term statistics computed from a tokenized corpus."""

    def __init__(
        self,
        doc_count: int,
        avg_doc_len: float,
        term_stats: Mapping[str, TermStats],
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        top_k_posting: int = 10,
    ) -> None:
        self.doc_count = int(doc_count)
        self.avg_doc_len = float(avg_doc_len)
        self.term_stats: dict[str, TermStats] = dict(term_stats)
        self.k1 = float(k1)
        self.b = float(b)
        self.top_k_posting = int(top_k_posting)

    def get_term(self, term: str) -> TermStats:
        """Return TermStats for a term (zeroed safe defaults if OOV)."""
        return self.term_stats.get(
            term,
            TermStats(df=0, idf=0.0, max_score=0.0, score_var=0.0, topk_doc_ids=frozenset()),
        )

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[tuple[str, str]],
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        top_k_posting: int = 10,
    ) -> CorpusIndexStats:
        """Build offline BM25 term stats from an iterable of (doc_id, text) pairs."""
        # Postings map: term -> list of (doc_id, tf, doc_len)
        postings: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        doc_count = 0
        total_len = 0

        for doc_id, text in documents:
            tokens = tokenize(text)
            doc_len = len(tokens)
            doc_count += 1
            total_len += doc_len
            if doc_len == 0:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                postings[term].append((str(doc_id), int(tf), doc_len))

        avg_doc_len = (total_len / doc_count) if doc_count > 0 else 0.0
        term_stats: dict[str, TermStats] = {}

        for term, term_postings in postings.items():
            df = len(term_postings)
            idf = _bm25_idf(doc_count, df)
            scores: list[float] = []
            scored_docs: list[tuple[float, str]] = []

            for doc_id, tf, doc_len in term_postings:
                score = _bm25_tf_score(idf, tf, doc_len, avg_doc_len, k1, b)
                scores.append(score)
                scored_docs.append((score, doc_id))

            max_score = max(scores) if scores else 0.0
            if len(scores) > 1:
                mean_score = sum(scores) / len(scores)
                score_var = sum((s - mean_score) ** 2 for s in scores) / len(scores)
            else:
                score_var = 0.0

            if top_k_posting > 0 and scored_docs:
                top_pairs = heapq.nlargest(top_k_posting, scored_docs, key=lambda x: x[0])
                topk_doc_ids = frozenset(doc_id for _, doc_id in top_pairs)
            else:
                topk_doc_ids = frozenset()

            term_stats[term] = TermStats(
                df=df,
                idf=idf,
                max_score=max_score,
                score_var=score_var,
                topk_doc_ids=topk_doc_ids,
            )

        return cls(
            doc_count=doc_count,
            avg_doc_len=avg_doc_len,
            term_stats=term_stats,
            k1=k1,
            b=b,
            top_k_posting=top_k_posting,
        )


def _mean_pairwise_jaccard(sets: list[frozenset[str]]) -> float:
    if len(sets) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(len(sets)):
        a = sets[i]
        for j in range(i + 1, len(sets)):
            b = sets[j]
            union_size = len(a | b)
            jaccard = (len(a & b) / union_size) if union_size > 0 else 0.0
            total += jaccard
            pairs += 1
    return total / pairs if pairs > 0 else 0.0


def extract_score_flatness(max_scores: list[float]) -> dict[str, float]:
    """Compute score-flatness features safely for any term count or tie pattern.

    Handles:
      - empty list -> all zeros
      - 1-term query -> max_score_cv=0.0, top1_top2_ratio=1.0, max_score_range_norm=0.0
      - identical maxScores -> max_score_cv=0.0, max_score_range_norm=0.0,
                               top1_top2_ratio=1.0 (or 0.0 if all scores are 0)
    """
    if not max_scores:
        return {
            "max_score_cv": 0.0,
            "top1_top2_ratio": 0.0,
            "max_score_range_norm": 0.0,
        }

    cleaned = [float(s) if math.isfinite(s) and s >= 0.0 else 0.0 for s in max_scores]
    n = len(cleaned)
    sum_scores = sum(cleaned)
    mean_score = sum_scores / n

    if n == 1:
        return {
            "max_score_cv": 0.0,
            "top1_top2_ratio": 1.0,
            "max_score_range_norm": 0.0,
        }

    lo = min(cleaned)
    hi = max(cleaned)
    if math.isclose(hi, lo, rel_tol=0.0, abs_tol=EPS):
        return {
            "max_score_cv": 0.0,
            "top1_top2_ratio": 1.0 if hi > 0.0 else 0.0,
            "max_score_range_norm": 0.0,
        }

    variance = sum((s - mean_score) ** 2 for s in cleaned) / n
    std_score = math.sqrt(variance)
    sorted_desc = sorted(cleaned, reverse=True)

    max_score_cv = std_score / (mean_score + EPS)
    top1_top2_ratio = sorted_desc[0] / (sorted_desc[1] + EPS)
    max_score_range_norm = (hi - lo) / (sum_scores + EPS)

    return {
        "max_score_cv": float(max_score_cv),
        "top1_top2_ratio": float(top1_top2_ratio),
        "max_score_range_norm": float(max_score_range_norm),
    }


def _sanitize_features(features: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in features.items():
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite feature value for {key!r}: {val!r}")
        out[key] = val
    return out


def extract_features(
    query_text: str,
    corpus_stats: CorpusIndexStats,
    *,
    doc_values_enabled: bool = True,
    norms_enabled: bool = True,
    index_options: str = "positions",
    num_segments: int = 1,
    top_k: int = 10,
    cardinality: int = 0,
    requires_sort: bool = False,
    requires_agg: bool = False,
    feature_set: str = "tonellotto_plus_flatness",
) -> dict[str, float]:
    """Extract offline QEP features for a (query, index_config) pair."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"feature_set must be one of {tuple(FEATURE_SETS.keys())}, got {feature_set!r}"
        )
    if index_options not in INDEX_OPTIONS_ORDER:
        raise ValueError(
            f"index_options must be one of {tuple(INDEX_OPTIONS_ORDER.keys())}, got {index_options!r}"
        )

    tokens = tokenize(query_text)
    query_len = len(tokens)
    stats = [corpus_stats.get_term(t) for t in tokens]

    dfs = [s.df for s in stats]
    max_scores = [s.max_score for s in stats]
    score_vars = [s.score_var for s in stats]
    topk_sets = [s.topk_doc_ids for s in stats]

    # Set A: df_only
    if dfs:
        sum_df = float(sum(dfs))
        max_df = float(max(dfs))
        min_df = float(min(dfs))
        if max_df == 0.0 and min_df == 0.0:
            df_ratio_max_min = 0.0
        elif max_df == min_df:
            df_ratio_max_min = 1.0
        else:
            df_ratio_max_min = max_df / (min_df + EPS)
    else:
        sum_df = 0.0
        max_df = 0.0
        min_df = 0.0
        df_ratio_max_min = 0.0

    all_features: dict[str, float] = {
        "query_len": float(query_len),
        "sum_df": sum_df,
        "max_df": max_df,
        "min_df": min_df,
        "df_ratio_max_min": df_ratio_max_min,
    }

    # Set B: tonellotto_2011
    if max_scores:
        sum_max_score = float(sum(max_scores))
        max_term_max_score = float(max(max_scores))
        min_term_max_score = float(min(max_scores))
        mean_score_var = float(sum(score_vars) / len(score_vars))
    else:
        sum_max_score = 0.0
        max_term_max_score = 0.0
        min_term_max_score = 0.0
        mean_score_var = 0.0

    all_features.update(
        {
            "sum_max_score": sum_max_score,
            "max_term_max_score": max_term_max_score,
            "min_term_max_score": min_term_max_score,
            "mean_score_var": mean_score_var,
            "mean_topk_overlap": float(_mean_pairwise_jaccard(topk_sets)),
        }
    )

    # Set C: tonellotto_plus_flatness
    flatness = extract_score_flatness(max_scores)
    all_features.update(flatness)
    all_features.update(
        {
            "doc_values_enabled": 1.0 if doc_values_enabled else 0.0,
            "norms_enabled": 1.0 if norms_enabled else 0.0,
            "index_options_ord": float(INDEX_OPTIONS_ORDER[index_options]),
            "num_segments": float(max(num_segments, 0)),
            "top_k": float(max(top_k, 0)),
            "log_cardinality": math.log1p(max(int(cardinality), 0)),
            "requires_sort": 1.0 if requires_sort else 0.0,
            "requires_agg": 1.0 if requires_agg else 0.0,
        }
    )

    selected_keys = FEATURE_SETS[feature_set]
    return _sanitize_features({k: all_features[k] for k in selected_keys})
