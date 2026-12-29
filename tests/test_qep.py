"""Unit tests for the 12-index grid, QEP features, query-disjoint split, and honest reporting."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from experiments.benchmark.grid import (
    DERIVED_FIELDS,
    DOC_VALUES_OPTIONS,
    INDEX_OPTIONS_VALUES,
    NORMS_OPTIONS,
    TEXT_FIELDS,
    build_mapping,
    generate_grid,
)
from experiments.qep.features import (
    FEATURE_SETS,
    SET_A_FEATURES,
    SET_B_FEATURES,
    SET_C_FEATURES,
    CorpusIndexStats,
    extract_features,
    extract_score_flatness,
)
from experiments.qep.report import compute_honest_findings, write_report
from experiments.qep.train import split_by_query_id

_INDEX_NAME_RE = re.compile(
    r"^hypoes_lab_fiqa_dv[01]_n[01]_io_(docs|freqs|positions)$"
)


def test_grid_is_complete_12_index_cartesian_product() -> None:
    grid = generate_grid("fiqa")
    assert len(grid) == 12

    names = [cfg.index_name for cfg in grid]
    assert len(set(names)) == 12
    for name in names:
        assert _INDEX_NAME_RE.match(name), f"Unexpected index name: {name}"

    combos = {(cfg.doc_values, cfg.norms, cfg.index_options) for cfg in grid}
    expected = {
        (dv, norms, io)
        for dv in DOC_VALUES_OPTIONS
        for norms in NORMS_OPTIONS
        for io in INDEX_OPTIONS_VALUES
    }
    assert combos == expected


def test_mapping_uses_real_fields_and_no_synthetic_year() -> None:
    grid = generate_grid("nfcorpus")
    for cfg in grid:
        mapping = build_mapping(cfg)
        props = mapping["mappings"]["properties"]

        assert "synthetic_year" not in json.dumps(mapping)
        assert "synthetic_year" not in cfg.index_name

        for field_name in TEXT_FIELDS:
            assert props[field_name] == {
                "type": "text",
                "norms": cfg.norms,
                "index_options": cfg.index_options,
            }

        for field_name, field_type in DERIVED_FIELDS.items():
            assert props[field_name] == {
                "type": field_type,
                "doc_values": cfg.doc_values,
            }

        assert mapping["settings"] == {
            "number_of_shards": 1,
            "number_of_replicas": 0,
        }


def test_no_synthetic_year_in_owned_modules() -> None:
    owned_files = [
        Path("experiments/benchmark/grid.py"),
        Path("experiments/benchmark/runner.py"),
        Path("experiments/qep/features.py"),
        Path("experiments/qep/train.py"),
        Path("experiments/qep/report.py"),
    ]
    for path in owned_files:
        text = path.read_text(encoding="utf-8")
        assert "synthetic_year" not in text, f"Found synthetic_year in {path}"


def test_split_by_query_id_has_zero_leakage() -> None:
    grid = generate_grid("fiqa")
    rows: list[dict[str, object]] = []
    for q_idx in range(40):
        qid = f"q_{q_idx:03d}"
        for cfg in grid:
            rows.append(
                {
                    "query_id": qid,
                    "index_name": cfg.index_name,
                    "doc_values": cfg.doc_values,
                    "p50_ms": 1.0 + q_idx * 0.05,
                    "p95_ms": 2.0 + q_idx * 0.08,
                }
            )

    train_rows, val_rows, test_rows = split_by_query_id(
        rows, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42
    )

    train_qids = {str(r["query_id"]) for r in train_rows}
    val_qids = {str(r["query_id"]) for r in val_rows}
    test_qids = {str(r["query_id"]) for r in test_rows}

    assert len(train_qids & val_qids) == 0
    assert len(train_qids & test_qids) == 0
    assert len(val_qids & test_qids) == 0
    assert train_qids | val_qids | test_qids == {f"q_{i:03d}" for i in range(40)}

    # Every query keeps all 12 index configs inside its assigned split.
    for split in (train_rows, val_rows, test_rows):
        counts: dict[str, int] = {}
        for r in split:
            qid = str(r["query_id"])
            counts[qid] = counts.get(qid, 0) + 1
        assert all(c == 12 for c in counts.values())

    # Deterministic under the same seed.
    t2, v2, te2 = split_by_query_id(rows, seed=42)
    assert [r["query_id"] for r in t2] == [r["query_id"] for r in train_rows]
    assert [r["query_id"] for r in v2] == [r["query_id"] for r in val_rows]
    assert [r["query_id"] for r in te2] == [r["query_id"] for r in test_rows]


def test_score_flatness_edge_cases() -> None:
    # Empty query
    empty = extract_score_flatness([])
    assert empty == {
        "max_score_cv": 0.0,
        "top1_top2_ratio": 0.0,
        "max_score_range_norm": 0.0,
    }

    # Single-term query
    one_term = extract_score_flatness([3.75])
    assert one_term == {
        "max_score_cv": 0.0,
        "top1_top2_ratio": 1.0,
        "max_score_range_norm": 0.0,
    }

    # Identical non-zero scores across multiple terms
    identical = extract_score_flatness([2.5, 2.5, 2.5, 2.5])
    assert identical == {
        "max_score_cv": 0.0,
        "top1_top2_ratio": 1.0,
        "max_score_range_norm": 0.0,
    }

    # All-zero scores
    zeros = extract_score_flatness([0.0, 0.0, 0.0])
    assert zeros == {
        "max_score_cv": 0.0,
        "top1_top2_ratio": 0.0,
        "max_score_range_norm": 0.0,
    }

    # Skewed scores should be strictly finite and non-trivial
    skewed = extract_score_flatness([10.0, 2.0, 1.0])
    assert all(math.isfinite(v) for v in skewed.values())
    assert skewed["max_score_cv"] > 0.0
    assert skewed["top1_top2_ratio"] > 4.0
    assert 0.0 < skewed["max_score_range_norm"] < 1.0


def test_feature_sets_and_end_to_end_extraction() -> None:
    docs = [
        ("d1", "elasticsearch lucene bm25 maxscore block max"),
        ("d2", "elasticsearch search latency quantile prediction"),
        ("d3", "alpha beta gamma"),
        ("d4", "alpha beta delta"),
    ]
    corpus_stats = CorpusIndexStats.from_documents(docs, top_k_posting=2)

    assert set(SET_A_FEATURES).issubset(SET_B_FEATURES)
    assert set(SET_B_FEATURES).issubset(SET_C_FEATURES)

    # 1-term query extraction
    one_feats = extract_features(
        "elasticsearch",
        corpus_stats,
        doc_values_enabled=False,
        norms_enabled=True,
        index_options="freqs",
        num_segments=3,
        top_k=10,
        cardinality=4,
        feature_set="tonellotto_plus_flatness",
    )
    assert set(one_feats.keys()) == set(FEATURE_SETS["tonellotto_plus_flatness"])
    assert all(math.isfinite(v) for v in one_feats.values())
    assert one_feats["query_len"] == 1.0
    assert one_feats["max_score_cv"] == 0.0
    assert one_feats["top1_top2_ratio"] == 1.0
    assert one_feats["mean_topk_overlap"] == 0.0
    assert one_feats["doc_values_enabled"] == 0.0
    assert one_feats["norms_enabled"] == 1.0
    assert one_feats["index_options_ord"] == 1.0

    # Identical-score multi-term query ("alpha" and "beta" appear identically in d3, d4)
    same_feats = extract_features(
        "alpha beta",
        corpus_stats,
        feature_set="tonellotto_plus_flatness",
    )
    assert all(math.isfinite(v) for v in same_feats.values())
    assert same_feats["max_score_cv"] == 0.0
    assert same_feats["max_score_range_norm"] == 0.0
    assert same_feats["top1_top2_ratio"] == 1.0
    assert same_feats["mean_topk_overlap"] == 1.0

    # Empty / OOV query
    oov_feats = extract_features(
        "nonexistenttokenxyz",
        corpus_stats,
        feature_set="tonellotto_plus_flatness",
    )
    assert all(math.isfinite(v) for v in oov_feats.values())
    assert oov_feats["sum_df"] == 0.0
    assert oov_feats["df_ratio_max_min"] == 0.0


def test_report_states_negative_results_honestly(tmp_path: Path) -> None:
    results = {
        "p50_ms": {
            "df_only": {
                "mean_baseline": {"mae_ms": 2.0, "mape_pct": 50.0, "spearman_rho": 0.0, "r2": 0.0, "median_predict_us": 0.5, "coverage_80_pct": None},
            },
            "tonellotto_2011": {
                "ridge": {"mae_ms": 1.0, "mape_pct": 20.0, "spearman_rho": 0.80, "r2": 0.65, "median_predict_us": 1.0, "coverage_80_pct": None},
            },
            "tonellotto_plus_flatness": {
                "ridge": {"mae_ms": 1.1, "mape_pct": 22.0, "spearman_rho": 0.78, "r2": 0.62, "median_predict_us": 1.2, "coverage_80_pct": None},
                "lightgbm": {"mae_ms": 1.2, "mape_pct": 24.0, "spearman_rho": 0.75, "r2": 0.60, "median_predict_us": 5.0, "coverage_80_pct": None},
                "xgboost": {"mae_ms": 1.3, "mape_pct": 26.0, "spearman_rho": 0.73, "r2": 0.58, "median_predict_us": 4.5, "coverage_80_pct": None},
                "quantile_gbrt": {"mae_ms": 1.25, "mape_pct": 25.0, "spearman_rho": 0.74, "r2": 0.59, "median_predict_us": 5.5, "coverage_80_pct": 78.5},
            },
        }
    }
    findings = compute_honest_findings(results)
    assert findings["p50_ms"]["set_c_vs_set_b"]["beats_set_b_on_mae"] is False
    assert findings["p50_ms"]["set_c_vs_set_b"]["beats_set_b_on_spearman"] is False
    assert "did NOT beat Set B" in findings["p50_ms"]["set_c_vs_set_b"]["verdict"]
    assert findings["p50_ms"]["gbrt_vs_ridge"]["beats_ridge_on_mae"] is False
    assert "did NOT beat RidgeCV" in findings["p50_ms"]["gbrt_vs_ridge"]["verdict"]
    assert findings["p50_ms"]["lightgbm_vs_xgboost"]["winner_by_mae"] == "lightgbm"

    report = {
        "dataset": "fiqa",
        "seed": 42,
        "splits": {
            "train_rows": 70,
            "val_rows": 15,
            "test_rows": 15,
            "train_queries": 7,
            "val_queries": 2,
            "test_queries": 2,
        },
        "median_query_ms": 4.2,
        "results": results,
        "honest_findings": findings,
    }
    json_path, md_path = write_report(report, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "did NOT beat Set B" in md_text
    assert "did NOT beat RidgeCV" in md_text
    assert "78.50%" in md_text
