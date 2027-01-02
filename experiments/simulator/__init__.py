"""Lightweight offline Lucene-style Block-Max MaxScore simulator."""

from __future__ import annotations

from experiments.simulator.block_max import (
    DEFAULT_BLOCK_SIZE,
    BlockMaxIndex,
    SimulationResult,
    compare_query_configs,
)

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "BlockMaxIndex",
    "SimulationResult",
    "compare_query_configs",
]
