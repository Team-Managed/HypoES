"""Immutable Elasticsearch snapshot schema and atomic local persistence."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel


class FieldStats(BaseModel):
    """Per-field statistics captured in an immutable index snapshot."""

    type: str
    doc_values: bool
    non_null_count: int
    missing_count: int
    cardinality: int
    avg_byte_len: float = 0.0
    min_numeric: float = 0.0
    max_numeric: float = 0.0
    multi_val_ratio: float = 1.0
    avg_doc_len: float = 0.0
    total_tokens: int = 0
    norms: bool | None = None
    index_options: str | None = None


class Snapshot(BaseModel):
    """Immutable point-in-time snapshot of an Elasticsearch index."""

    snapshot_id: str
    index_name: str
    created_at: datetime
    es_version: str
    doc_count: int
    deleted_doc_count: int
    store_size_bytes: int
    segment_count: int
    fields: dict[str, FieldStats]


def save_snapshot(snapshot: Snapshot, directory: str | Path) -> Path:
    """Atomically write ``snapshot`` as ``<directory>/<snapshot_id>.json``."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{snapshot.snapshot_id}.json"

    payload = snapshot.model_dump_json(indent=2)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_dir),
        prefix=f".{snapshot.snapshot_id}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return target


def load_snapshot(path: str | Path) -> Snapshot:
    """Load and validate a snapshot JSON file."""
    source = Path(path)
    return Snapshot.model_validate_json(source.read_text(encoding="utf-8"))


def list_snapshots(directory: str | Path) -> list[Path]:
    """Return sorted ``*.json`` snapshot paths in ``directory``."""
    target = Path(directory)
    if not target.exists():
        return []
    return sorted(p for p in target.iterdir() if p.is_file() and p.suffix == ".json")
