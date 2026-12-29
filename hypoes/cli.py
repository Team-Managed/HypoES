"""Command-line interface for HypoES (read-only what-if evaluator & MCP server)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from hypoes.collector import collect_snapshot
from hypoes.estimator import estimate_candidate
from hypoes.registry import FieldDiff, FieldMapping, VirtualIndexRegistry
from hypoes.snapshot import FieldStats, Snapshot, load_snapshot, save_snapshot

_TRUE_VALUES = frozenset({"true", "1", "yes"})
_FALSE_VALUES = frozenset({"false", "0", "no"})


def _parse_setting_value(setting: str, raw_value: str) -> bool | str:
    """Parse a CLI ``--value`` string according to the target mapping setting."""
    if setting in {"doc_values", "norms"}:
        normalized = raw_value.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
        raise ValueError(
            f"Setting '{setting}' expects a boolean value (true/false), got '{raw_value}'."
        )
    if setting == "index_options":
        return raw_value.strip()
    raise ValueError(f"Unsupported setting: '{setting}'.")


def _field_mapping_from_stats(stats: FieldStats) -> FieldMapping:
    """Convert a snapshot ``FieldStats`` entry into a registry ``FieldMapping``."""
    return FieldMapping(
        type=stats.type,
        doc_values=stats.doc_values,
        norms=stats.norms,
        index_options=stats.index_options,
    )


def _current_setting_value(stats: FieldStats | None, setting: str) -> bool | str | None:
    """Extract the current value of ``setting`` from snapshot field statistics."""
    if stats is None:
        return None
    if setting == "doc_values":
        return stats.doc_values
    if setting == "norms":
        return stats.norms
    if setting == "index_options":
        return stats.index_options
    raise ValueError(f"Unsupported setting: '{setting}'.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hypoes",
        description="Read-only Elasticsearch what-if estimator and MCP server.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    snapshot_parser = subparsers.add_parser(
        "snapshot",
        help="Capture an immutable, read-only metadata snapshot from Elasticsearch.",
    )
    snapshot_parser.add_argument("--es", required=True, help="Elasticsearch base URL.")
    snapshot_parser.add_argument("--index", required=True, help="Target index name.")
    snapshot_parser.add_argument(
        "--out",
        required=True,
        help="Output directory for the snapshot JSON file.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a hypothetical mapping change against a local snapshot.",
    )
    eval_parser.add_argument("--snapshot", required=True, help="Path to snapshot JSON file.")
    eval_parser.add_argument("--field", required=True, help="Field name to modify.")
    eval_parser.add_argument(
        "--setting",
        required=True,
        choices=["doc_values", "norms", "index_options"],
        help="Mapping setting to evaluate.",
    )
    eval_parser.add_argument("--value", required=True, help="Proposed setting value.")
    eval_parser.add_argument(
        "--sort",
        action="store_true",
        help="Mark the field as required for sorting.",
    )
    eval_parser.add_argument(
        "--agg",
        action="store_true",
        help="Mark the field as required for aggregations.",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Target top-k window size (default: 10).",
    )

    mcp_parser = subparsers.add_parser(
        "serve-mcp",
        help="Run the 4-tool read-only MCP server over stdio.",
    )
    mcp_parser.add_argument(
        "--snapshots",
        required=True,
        help="Directory containing snapshot JSON files.",
    )
    mcp_parser.add_argument(
        "--artifacts",
        default=None,
        help="Optional directory containing lab benchmark artifacts.",
    )

    return parser


def _cmd_snapshot(es_url: str, index_name: str, out_dir: str) -> dict[str, object]:
    snap = collect_snapshot(base_url=es_url, index_name=index_name)
    saved_path = save_snapshot(snap, Path(out_dir))
    return {
        "snapshot_id": snap.snapshot_id,
        "index_name": snap.index_name,
        "path": str(saved_path),
        "read_only": True,
    }


def _cmd_evaluate(
    snapshot_path: str,
    field: str,
    setting: str,
    raw_value: str,
    requires_sort: bool,
    requires_agg: bool,
    top_k: int,
) -> dict[str, object]:
    snap: Snapshot = load_snapshot(Path(snapshot_path))
    parsed_value = _parse_setting_value(setting, raw_value)

    registry = VirtualIndexRegistry()
    base_fields = {
        name: _field_mapping_from_stats(stats) for name, stats in snap.fields.items()
    }
    registry.import_base_mapping(snap.index_name, snap.snapshot_id, base_fields)

    current_val = _current_setting_value(snap.fields.get(field), setting)
    diff = FieldDiff(
        field=field,
        setting=setting,
        from_val=current_val,
        to_val=parsed_value,
    )
    candidate = registry.register_candidate(snap.index_name, snap.snapshot_id, [diff])
    result = estimate_candidate(
        snap,
        candidate,
        requires_sort=requires_sort,
        requires_agg=requires_agg,
        top_k=top_k,
    )
    payload = result.model_dump(mode="json")
    payload["read_only"] = True
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``hypoes`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        payload = _cmd_snapshot(es_url=args.es, index_name=args.index, out_dir=args.out)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "evaluate":
        payload = _cmd_evaluate(
            snapshot_path=args.snapshot,
            field=args.field,
            setting=args.setting,
            raw_value=args.value,
            requires_sort=args.sort,
            requires_agg=args.agg,
            top_k=args.top_k,
        )
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "serve-mcp":
        from hypoes.mcp_server import create_mcp_server

        server = create_mcp_server(
            snapshots_dir=args.snapshots,
            artifacts_dir=args.artifacts,
        )
        server.run(transport="stdio")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
