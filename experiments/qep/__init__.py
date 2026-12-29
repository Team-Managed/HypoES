"""Query Execution Plan (QEP) feature extraction, ablation, ML bake-off, and reporting."""

from experiments.qep.features import (
    FEATURE_SETS,
    SET_A_FEATURES,
    SET_B_FEATURES,
    SET_C_FEATURES,
    CorpusIndexStats,
    TermStats,
    extract_features,
    extract_score_flatness,
    tokenize,
)
from experiments.qep.report import compute_honest_findings, render_ablation_markdown, write_report

__all__ = [
    "FEATURE_SETS",
    "SET_A_FEATURES",
    "SET_B_FEATURES",
    "SET_C_FEATURES",
    "CorpusIndexStats",
    "TermStats",
    "compute_honest_findings",
    "extract_features",
    "extract_score_flatness",
    "render_ablation_markdown",
    "tokenize",
    "write_report",
]
