"""Virtual Index Registry — zero ES/HTTP/ML imports.

Stores base field mappings from immutable snapshots and registers validated,
deterministic candidate diffs for ``doc_values``, ``norms``, and
``index_options``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

ALLOWED_SETTINGS: frozenset[str] = frozenset({"doc_values", "norms", "index_options"})
ALLOWED_INDEX_OPTIONS: frozenset[str] = frozenset({"docs", "freqs", "positions"})


class FieldMapping(BaseModel):
    """Elasticsearch field mapping attributes tracked by HypoES v1."""

    type: str
    doc_values: bool | None = None
    norms: bool | None = None
    index_options: str | None = None
    index: bool | None = None


class FieldDiff(BaseModel):
    """Single setting change on a field within a candidate virtual index."""

    model_config = ConfigDict(populate_by_name=True)

    field: str
    setting: str
    from_val: bool | str | None = Field(default=None, alias="from")
    to_val: bool | str = Field(alias="to")


class Candidate(BaseModel):
    """Validated virtual index candidate with deterministic SHA-256 ID."""

    candidate_id: str
    base_index: str
    snapshot_id: str
    diffs: list[FieldDiff]
    effective_mapping: dict[str, FieldMapping]
    created_at: datetime


def _effective_doc_values(mapping: FieldMapping) -> bool:
    if mapping.type == "text":
        return False
    return True if mapping.doc_values is None else mapping.doc_values


def _effective_norms(mapping: FieldMapping) -> bool:
    if mapping.type != "text":
        return False
    return True if mapping.norms is None else mapping.norms


def _effective_index_options(mapping: FieldMapping) -> str:
    if mapping.index_options is not None:
        return mapping.index_options
    return "positions" if mapping.type == "text" else "docs"


def _compute_candidate_id(
    base_index: str,
    snapshot_id: str,
    sorted_diffs: list[FieldDiff],
) -> str:
    payload = {
        "base_index": base_index,
        "snapshot_id": snapshot_id,
        "diffs": [diff.model_dump(by_alias=True, mode="json") for diff in sorted_diffs],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return f"cand_{digest[:12]}"


class _RegistryState(BaseModel):
    base_mappings: dict[str, dict[str, FieldMapping]] = Field(default_factory=dict)
    candidates: dict[str, Candidate] = Field(default_factory=dict)


class VirtualIndexRegistry:
    """Thread-safe in-memory registry for base mappings and virtual candidates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._base_mappings: dict[tuple[str, str], dict[str, FieldMapping]] = {}
        self._candidates: dict[str, Candidate] = {}

    def import_base_mapping(
        self,
        index: str,
        snapshot_id: str,
        fields: dict[str, FieldMapping | dict[str, object]],
    ) -> None:
        """Import a base field mapping keyed by ``(index, snapshot_id)``."""
        validated: dict[str, FieldMapping] = {}
        for name, raw_mapping in fields.items():
            if isinstance(raw_mapping, FieldMapping):
                validated[name] = raw_mapping.model_copy(deep=True)
            else:
                validated[name] = FieldMapping.model_validate(raw_mapping)

        with self._lock:
            self._base_mappings[(index, snapshot_id)] = validated

    def register_candidate(
        self,
        base_index: str,
        snapshot_id: str,
        diffs: list[FieldDiff],
    ) -> Candidate:
        """Validate ``diffs`` against the base mapping and register a candidate.

        Re-registering the same diff set (in any order) is idempotent and
        returns the existing candidate with the same SHA-256 ``candidate_id``.
        """
        if not diffs:
            raise ValueError("Candidate diffs must not be empty.")

        with self._lock:
            key = (base_index, snapshot_id)
            if key not in self._base_mappings:
                raise ValueError(
                    f"Base mapping not found for index={base_index!r}, "
                    f"snapshot_id={snapshot_id!r}."
                )
            base_fields = self._base_mappings[key]

            seen_pairs: set[tuple[str, str]] = set()
            normalized_diffs: list[FieldDiff] = []
            effective_mapping: dict[str, FieldMapping] = {
                name: fm.model_copy(deep=True) for name, fm in base_fields.items()
            }

            for diff in diffs:
                if diff.setting not in ALLOWED_SETTINGS:
                    raise ValueError(
                        f"Unsupported setting {diff.setting!r}; "
                        f"allowed settings are {sorted(ALLOWED_SETTINGS)}."
                    )

                if diff.field not in base_fields:
                    raise ValueError(
                        f"Field {diff.field!r} does not exist in base mapping for "
                        f"index={base_index!r}, snapshot_id={snapshot_id!r}."
                    )

                pair = (diff.field, diff.setting)
                if pair in seen_pairs:
                    raise ValueError(
                        f"Duplicate diff for (field={diff.field!r}, setting={diff.setting!r})."
                    )
                seen_pairs.add(pair)

                field_map = effective_mapping[diff.field]
                from_val: bool | str
                to_val: bool | str

                if diff.setting == "doc_values":
                    if field_map.type == "text":
                        raise ValueError(
                            f"Setting 'doc_values' is unsupported on text field {diff.field!r}."
                        )
                    if not isinstance(diff.to_val, bool):
                        raise ValueError(
                            f"Setting 'doc_values' requires a bool value, got {type(diff.to_val).__name__}."
                        )
                    if diff.from_val is not None and not isinstance(diff.from_val, bool):
                        raise ValueError(
                            f"Setting 'doc_values' 'from' value must be bool, got {type(diff.from_val).__name__}."
                        )
                    from_val = (
                        diff.from_val
                        if diff.from_val is not None
                        else _effective_doc_values(field_map)
                    )
                    to_val = diff.to_val
                    field_map.doc_values = to_val

                elif diff.setting == "norms":
                    if field_map.type != "text":
                        raise ValueError(
                            f"Setting 'norms' is only allowed on text fields; "
                            f"field {diff.field!r} has type {field_map.type!r}."
                        )
                    if not isinstance(diff.to_val, bool):
                        raise ValueError(
                            f"Setting 'norms' requires a bool value, got {type(diff.to_val).__name__}."
                        )
                    if diff.from_val is not None and not isinstance(diff.from_val, bool):
                        raise ValueError(
                            f"Setting 'norms' 'from' value must be bool, got {type(diff.from_val).__name__}."
                        )
                    from_val = (
                        diff.from_val
                        if diff.from_val is not None
                        else _effective_norms(field_map)
                    )
                    to_val = diff.to_val
                    field_map.norms = to_val

                else:  # index_options
                    if not isinstance(diff.to_val, str) or diff.to_val not in ALLOWED_INDEX_OPTIONS:
                        raise ValueError(
                            f"Unsupported index_options value {diff.to_val!r}; "
                            f"allowed values are {sorted(ALLOWED_INDEX_OPTIONS)}."
                        )
                    if diff.from_val is not None and (
                        not isinstance(diff.from_val, str)
                        or diff.from_val not in ALLOWED_INDEX_OPTIONS
                    ):
                        raise ValueError(
                            f"Unsupported index_options 'from' value {diff.from_val!r}; "
                            f"allowed values are {sorted(ALLOWED_INDEX_OPTIONS)}."
                        )
                    from_val = (
                        diff.from_val
                        if diff.from_val is not None
                        else _effective_index_options(field_map)
                    )
                    to_val = diff.to_val
                    field_map.index_options = to_val

                normalized_diffs.append(
                    FieldDiff(
                        field=diff.field,
                        setting=diff.setting,
                        from_val=from_val,
                        to_val=to_val,
                    )
                )

            sorted_diffs = sorted(normalized_diffs, key=lambda d: (d.field, d.setting))
            candidate_id = _compute_candidate_id(base_index, snapshot_id, sorted_diffs)

            if candidate_id in self._candidates:
                return self._candidates[candidate_id].model_copy(deep=True)

            candidate = Candidate(
                candidate_id=candidate_id,
                base_index=base_index,
                snapshot_id=snapshot_id,
                diffs=sorted_diffs,
                effective_mapping=effective_mapping,
                created_at=datetime.now(timezone.utc),
            )
            self._candidates[candidate_id] = candidate
            return candidate.model_copy(deep=True)

    def get_candidate(self, candidate_id: str) -> Candidate | None:
        """Return a copy of the registered candidate, or ``None`` if absent."""
        with self._lock:
            candidate = self._candidates.get(candidate_id)
            return candidate.model_copy(deep=True) if candidate is not None else None

    def list_candidates(self, base_index: str | None = None) -> list[Candidate]:
        """List registered candidates, optionally filtered by ``base_index``."""
        with self._lock:
            items = self._candidates.values()
            if base_index is not None:
                items = [c for c in items if c.base_index == base_index]
            return [c.model_copy(deep=True) for c in sorted(items, key=lambda c: c.candidate_id)]

    def save_json(self, path: str | Path) -> Path:
        """Atomically persist registry state to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            state = _RegistryState(
                base_mappings={
                    f"{idx}::{snap}": fields
                    for (idx, snap), fields in self._base_mappings.items()
                },
                candidates=self._candidates,
            )
            payload = state.model_dump_json(indent=2, by_alias=True)

        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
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

    def load_json(self, path: str | Path) -> None:
        """Load registry state from a JSON file created by ``save_json``."""
        source = Path(path)
        raw_text = source.read_text(encoding="utf-8")
        state = _RegistryState.model_validate_json(raw_text)

        base_mappings: dict[tuple[str, str], dict[str, FieldMapping]] = {}
        for composite_key, fields in state.base_mappings.items():
            idx, sep, snap = composite_key.partition("::")
            if not sep:
                raise ValueError(f"Invalid base mapping key {composite_key!r} in registry file.")
            base_mappings[(idx, snap)] = fields

        with self._lock:
            self._base_mappings = base_mappings
            self._candidates = state.candidates
