"""Read-only 4-tool MCP server (``mcp`` 2.x ``MCPServer``) for HypoES."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from hypoes.estimator import estimate_candidate
from hypoes.registry import FieldDiff, FieldMapping, VirtualIndexRegistry
from hypoes.snapshot import FieldStats, Snapshot, list_snapshots as find_snapshot_files, load_snapshot

_SUPPORTED_MODES = frozenset({"analytical", "analytical+qep"})


def _field_mapping_from_stats(stats: FieldStats) -> FieldMapping:
    """Convert snapshot ``FieldStats`` into registry ``FieldMapping``."""
    return FieldMapping(
        type=stats.type,
        doc_values=stats.doc_values,
        norms=stats.norms,
        index_options=stats.index_options,
    )


def _current_setting_value(stats: FieldStats | None, setting: str) -> bool | str | None:
    """Extract the current value of ``setting`` from snapshot field stats."""
    if stats is None:
        return None
    if setting == "doc_values":
        return stats.doc_values
    if setting == "norms":
        return stats.norms
    if setting == "index_options":
        return stats.index_options
    raise ValueError(f"Unsupported setting: '{setting}'.")


def _load_snapshot_by_id(snapshots_dir: Path, snapshot_id: str) -> Snapshot:
    """Locate and load a snapshot JSON file by its ``snapshot_id``."""
    if not snapshots_dir.exists():
        raise FileNotFoundError(f"Snapshots directory does not exist: {snapshots_dir}")

    for path in find_snapshot_files(snapshots_dir):
        snap = load_snapshot(path)
        if snap.snapshot_id == snapshot_id:
            return snap

    raise FileNotFoundError(
        f"Snapshot '{snapshot_id}' not found in '{snapshots_dir}'."
    )


def _find_benchmark_artifact(
    artifacts_dir: Path, candidate_id: str
) -> tuple[Path, dict[str, Any]] | None:
    """Search ``artifacts_dir`` for a benchmark JSON artifact matching ``candidate_id``."""
    if not artifacts_dir.exists():
        return None

    direct_candidates = [
        artifacts_dir / f"{candidate_id}.json",
        artifacts_dir / candidate_id / "benchmark.json",
        artifacts_dir / candidate_id / "index_metrics.json",
    ]
    for path in direct_candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Benchmark artifact '{path}' must contain a JSON object.")
            return path, data

    index_file = artifacts_dir / "benchmarks.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        if isinstance(index_data, dict) and candidate_id in index_data:
            entry = index_data[candidate_id]
            if isinstance(entry, dict):
                return index_file, entry
        if isinstance(index_data, list):
            for entry in index_data:
                if isinstance(entry, dict) and entry.get("candidate_id") == candidate_id:
                    return index_file, entry

    return None


def create_mcp_server(
    snapshots_dir: str | Path,
    artifacts_dir: str | Path | None = None,
) -> MCPServer:
    """Create a read-only ``MCPServer`` exposing exactly 4 tools.

    Tools registered:
    - ``list_snapshots``
    - ``register_virtual_change``
    - ``evaluate_candidate``
    - ``compare_to_benchmark``
    """
    snapshots_path = Path(snapshots_dir)
    artifacts_path = Path(artifacts_dir) if artifacts_dir is not None else None

    registry = VirtualIndexRegistry()
    loaded_snapshots: dict[str, Snapshot] = {}
    mcp = MCPServer("hypoes")

    def _get_snapshot(snapshot_id: str) -> Snapshot:
        if snapshot_id in loaded_snapshots:
            return loaded_snapshots[snapshot_id]
        snap = _load_snapshot_by_id(snapshots_path, snapshot_id)
        loaded_snapshots[snapshot_id] = snap
        return snap

    @mcp.tool()
    def list_snapshots() -> dict[str, Any]:
        """List available immutable Elasticsearch metadata snapshots (read-only)."""
        items: list[dict[str, Any]] = []
        if snapshots_path.exists():
            for path in find_snapshot_files(snapshots_path):
                snap = load_snapshot(path)
                loaded_snapshots[snap.snapshot_id] = snap
                items.append(
                    {
                        "snapshot_id": snap.snapshot_id,
                        "index_name": snap.index_name,
                        "created_at": snap.created_at.isoformat()
                        if hasattr(snap.created_at, "isoformat")
                        else str(snap.created_at),
                        "es_version": snap.es_version,
                        "doc_count": snap.doc_count,
                        "deleted_doc_count": snap.deleted_doc_count,
                        "store_size_bytes": snap.store_size_bytes,
                        "segment_count": snap.segment_count,
                        "fields": sorted(snap.fields.keys()),
                        "path": str(path),
                    }
                )
        return {
            "snapshots": items,
            "count": len(items),
            "read_only": True,
        }

    @mcp.tool()
    def register_virtual_change(
        base_index: str,
        snapshot_id: str,
        field: str,
        setting: str,
        value: bool | str,
    ) -> dict[str, Any]:
        """Register a hypothetical mapping change in memory without touching Elasticsearch."""
        snap = _get_snapshot(snapshot_id)
        if snap.index_name != base_index:
            raise ValueError(
                f"Snapshot '{snapshot_id}' belongs to index '{snap.index_name}', "
                f"not '{base_index}'."
            )

        base_fields = {
            name: _field_mapping_from_stats(stats) for name, stats in snap.fields.items()
        }
        registry.import_base_mapping(base_index, snapshot_id, base_fields)

        current_val = _current_setting_value(snap.fields.get(field), setting)
        diff = FieldDiff(
            field=field,
            setting=setting,
            from_val=current_val,
            to_val=value,
        )
        candidate = registry.register_candidate(base_index, snapshot_id, [diff])
        payload = candidate.model_dump(by_alias=True, mode="json")
        payload["read_only"] = True
        return payload

    @mcp.tool()
    def evaluate_candidate(
        candidate_id: str,
        requires_sort: bool = False,
        requires_agg: bool = False,
        top_k: int = 10,
        mode: str = "analytical",
    ) -> dict[str, Any]:
        """Estimate storage, memory risk, and rule-based guidance for a registered candidate."""
        if mode not in _SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported evaluation mode '{mode}'. Expected one of {sorted(_SUPPORTED_MODES)}."
            )

        candidate = registry.get_candidate(candidate_id)
        if candidate is None:
            raise KeyError(f"Unknown candidate_id: '{candidate_id}'.")

        snap = _get_snapshot(candidate.snapshot_id)
        result = estimate_candidate(
            snap,
            candidate,
            requires_sort=requires_sort,
            requires_agg=requires_agg,
            top_k=top_k,
        )
        payload = result.model_dump(mode="json")
        payload["read_only"] = True
        if mode == "analytical+qep":
            payload["limitations"] = list(payload.get("limitations", [])) + [
                "QEP ML latency predictions are not loaded in the MCP server; "
                "returned analytical estimates only."
            ]
        return payload

    @mcp.tool()
    def compare_to_benchmark(candidate_id: str) -> dict[str, Any]:
        """Compare a candidate against a recorded lab benchmark artifact if one exists."""
        if artifacts_path is None:
            return {
                "candidate_id": candidate_id,
                "status": "not_benchmarked",
                "message": "No artifacts directory configured; no benchmark run recorded yet.",
                "read_only": True,
            }

        found = _find_benchmark_artifact(artifacts_path, candidate_id)
        if found is None:
            return {
                "candidate_id": candidate_id,
                "status": "not_benchmarked",
                "message": f"No benchmark run recorded yet for candidate '{candidate_id}'.",
                "read_only": True,
            }

        artifact_file, benchmark_data = found
        response: dict[str, Any] = {
            "candidate_id": candidate_id,
            "status": "benchmarked",
            "artifact_path": str(artifact_file),
            "benchmark": benchmark_data,
            "read_only": True,
        }

        candidate = registry.get_candidate(candidate_id)
        if candidate is not None:
            snap = _get_snapshot(candidate.snapshot_id)
            estimate = estimate_candidate(snap, candidate)
            response["predicted"] = estimate.model_dump(mode="json")

        return response

    return mcp
