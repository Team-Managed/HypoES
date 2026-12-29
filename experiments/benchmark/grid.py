"""12-index Cartesian grid and mapping builder for HypoES lab benchmarks.

Generates the full Cartesian product of:
  doc_values    in [True, False]
  norms         in [True, False]
  index_options in ["docs", "freqs", "positions"]

Index naming convention:
  hypoes_lab_{dataset}_dv{0|1}_n{0|1}_io_{docs|freqs|positions}
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

DOC_VALUES_OPTIONS: tuple[bool, ...] = (True, False)
NORMS_OPTIONS: tuple[bool, ...] = (True, False)
INDEX_OPTIONS_VALUES: tuple[str, ...] = ("docs", "freqs", "positions")
INDEX_OPTIONS_ORDER: dict[str, int] = {
    "docs": 0,
    "freqs": 1,
    "positions": 2,
}

TEXT_FIELDS: tuple[str, ...] = ("title", "text")
DERIVED_FIELDS: dict[str, str] = {
    "title_len": "integer",
    "text_len": "integer",
    "doc_len_bucket": "keyword",
    "has_numbers": "boolean",
}


@dataclass(frozen=True)
class IndexConfig:
    """Single configuration point in the 12-index benchmark grid."""

    dataset: str
    doc_values: bool
    norms: bool
    index_options: str

    def __post_init__(self) -> None:
        if not self.dataset or not self.dataset.strip():
            raise ValueError("dataset must be a non-empty string")
        if self.index_options not in INDEX_OPTIONS_ORDER:
            raise ValueError(
                f"index_options must be one of {INDEX_OPTIONS_VALUES}, got {self.index_options!r}"
            )

    @property
    def index_name(self) -> str:
        dv = 1 if self.doc_values else 0
        n = 1 if self.norms else 0
        return f"hypoes_lab_{self.dataset}_dv{dv}_n{n}_io_{self.index_options}"

    @property
    def index_options_ord(self) -> int:
        return INDEX_OPTIONS_ORDER[self.index_options]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "index_name": self.index_name,
            "doc_values": self.doc_values,
            "norms": self.norms,
            "index_options": self.index_options,
            "index_options_ord": self.index_options_ord,
        }


def generate_grid(dataset: str) -> list[IndexConfig]:
    """Return the full 12-index Cartesian grid for a BEIR dataset key."""
    return [
        IndexConfig(
            dataset=dataset,
            doc_values=dv,
            norms=norms,
            index_options=io,
        )
        for dv, norms, io in product(
            DOC_VALUES_OPTIONS,
            NORMS_OPTIONS,
            INDEX_OPTIONS_VALUES,
        )
    ]


def build_mapping(
    config: IndexConfig,
    number_of_shards: int = 1,
    number_of_replicas: int = 0,
) -> dict[str, Any]:
    """Build Elasticsearch 9.x index settings and mappings for an IndexConfig.

    Includes only real BEIR text fields (title, text) and the 4 derived
    metadata fields computed from real document text (title_len, text_len,
    doc_len_bucket, has_numbers).
    """
    properties: dict[str, dict[str, Any]] = {}

    for field_name in TEXT_FIELDS:
        properties[field_name] = {
            "type": "text",
            "norms": config.norms,
            "index_options": config.index_options,
        }

    for field_name, field_type in DERIVED_FIELDS.items():
        properties[field_name] = {
            "type": field_type,
            "doc_values": config.doc_values,
        }

    return {
        "settings": {
            "number_of_shards": number_of_shards,
            "number_of_replicas": number_of_replicas,
        },
        "mappings": {
            "properties": properties,
        },
    }
