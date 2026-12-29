"""Tests for the read-only 4-tool FastMCP server and CLI."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from hypoes.cli import main as cli_main
from hypoes.mcp_server import create_mcp_server
from hypoes.snapshot import FieldStats, Snapshot, save_snapshot

EXPECTED_TOOLS = {
    "list_snapshots",
    "register_virtual_change",
    "evaluate_candidate",
    "compare_to_benchmark",
}


def _build_test_snapshot(tmp_path: Path) -> tuple[Path, Path, Snapshot]:
    snapshots_dir = tmp_path / "snapshots"
    snapshots_dir.mkdir()
    snapshot = Snapshot(
        snapshot_id="snap_test_001",
        index_name="hypoes_lab_nfcorpus",
        created_at=datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc),
        es_version="9.0.0",
        doc_count=5183,
        deleted_doc_count=0,
        store_size_bytes=20_000_000,
        segment_count=4,
        fields={
            "text_len": FieldStats(
                type="integer",
                doc_values=False,
                non_null_count=5183,
                missing_count=0,
                cardinality=620,
                min_numeric=10.0,
                max_numeric=2500.0,
                multi_val_ratio=1.0,
            ),
            "doc_len_bucket": FieldStats(
                type="keyword",
                doc_values=False,
                non_null_count=5183,
                missing_count=0,
                cardinality=3,
                avg_byte_len=5.5,
                multi_val_ratio=1.0,
            ),
            "text": FieldStats(
                type="text",
                doc_values=False,
                non_null_count=5183,
                missing_count=0,
                cardinality=0,
                avg_doc_len=210.0,
                total_tokens=1_088_430,
                norms=True,
                index_options="positions",
            ),
        },
    )
    saved_path = save_snapshot(snapshot, snapshots_dir)
    return snapshots_dir, saved_path, snapshot


def _call_tool_json(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke an MCPServer tool via ``call_tool`` and decode its JSON payload."""
    result = asyncio.run(server.call_tool(name, arguments))
    if hasattr(result, "is_error") and result.is_error:
        raise RuntimeError(str(result.content))
    if hasattr(result, "structured_content") and isinstance(
        result.structured_content, dict
    ):
        return result.structured_content
    content_blocks = result.content if hasattr(result, "content") else result
    assert len(content_blocks) >= 1
    raw_text = content_blocks[0].text
    return json.loads(raw_text)


def test_registers_exactly_four_readonly_tools(tmp_path: Path) -> None:
    snapshots_dir, _, _ = _build_test_snapshot(tmp_path)
    server = create_mcp_server(snapshots_dir=snapshots_dir)

    tools = asyncio.run(server.list_tools())
    tool_names = {tool.name for tool in tools}

    assert tool_names == EXPECTED_TOOLS
    assert len(tools) == 4


def test_list_snapshots_and_end_to_end_evaluation(tmp_path: Path) -> None:
    snapshots_dir, _, snap = _build_test_snapshot(tmp_path)
    server = create_mcp_server(snapshots_dir=snapshots_dir)

    listed = _call_tool_json(server, "list_snapshots", {})
    assert listed["read_only"] is True
    assert listed["count"] == 1
    assert listed["snapshots"][0]["snapshot_id"] == snap.snapshot_id
    assert listed["snapshots"][0]["index_name"] == snap.index_name

    registered = _call_tool_json(
        server,
        "register_virtual_change",
        {
            "base_index": snap.index_name,
            "snapshot_id": snap.snapshot_id,
            "field": "text_len",
            "setting": "doc_values",
            "value": True,
        },
    )
    assert registered["read_only"] is True
    candidate_id = registered["candidate_id"]
    assert candidate_id.startswith("cand_")

    evaluated = _call_tool_json(
        server,
        "evaluate_candidate",
        {
            "candidate_id": candidate_id,
            "requires_sort": True,
            "requires_agg": True,
            "top_k": 10,
            "mode": "analytical",
        },
    )
    assert evaluated["read_only"] is True
    assert evaluated["candidate_id"] == candidate_id
    size_delta = evaluated["index_size_delta_bytes"]
    assert size_delta["low"] <= size_delta["mid"] <= size_delta["high"]
    assert evaluated["recommendation"] is not None


def test_invalid_doc_values_on_text_fails_loudly(tmp_path: Path) -> None:
    snapshots_dir, _, snap = _build_test_snapshot(tmp_path)
    server = create_mcp_server(snapshots_dir=snapshots_dir)

    with pytest.raises(Exception) as exc_info:
        asyncio.run(
            server.call_tool(
                "register_virtual_change",
                {
                    "base_index": snap.index_name,
                    "snapshot_id": snap.snapshot_id,
                    "field": "text",
                    "setting": "doc_values",
                    "value": True,
                },
            )
        )
    cause = exc_info.value.__cause__
    combined = f"{exc_info.value} {cause}"
    assert "text" in combined.lower()


def test_compare_to_benchmark_not_benchmarked_when_absent(tmp_path: Path) -> None:
    snapshots_dir, _, _ = _build_test_snapshot(tmp_path)
    artifacts_dir = tmp_path / "artifacts"
    server = create_mcp_server(snapshots_dir=snapshots_dir, artifacts_dir=artifacts_dir)

    result = _call_tool_json(
        server,
        "compare_to_benchmark",
        {"candidate_id": "cand_missing1234"},
    )
    assert result["candidate_id"] == "cand_missing1234"
    assert result["status"] == "not_benchmarked"
    assert result["read_only"] is True


def test_compare_to_benchmark_reads_existing_artifact(tmp_path: Path) -> None:
    snapshots_dir, _, snap = _build_test_snapshot(tmp_path)
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    server = create_mcp_server(snapshots_dir=snapshots_dir, artifacts_dir=artifacts_dir)

    registered = _call_tool_json(
        server,
        "register_virtual_change",
        {
            "base_index": snap.index_name,
            "snapshot_id": snap.snapshot_id,
            "field": "text_len",
            "setting": "doc_values",
            "value": True,
        },
    )
    candidate_id = registered["candidate_id"]
    artifact_payload = {
        "candidate_id": candidate_id,
        "actual_size_delta_bytes": 12345,
        "p95_ms": 2.4,
    }
    (artifacts_dir / f"{candidate_id}.json").write_text(
        json.dumps(artifact_payload),
        encoding="utf-8",
    )

    compared = _call_tool_json(
        server,
        "compare_to_benchmark",
        {"candidate_id": candidate_id},
    )
    assert compared["read_only"] is True
    assert compared["status"] == "benchmarked"
    assert compared["benchmark"]["actual_size_delta_bytes"] == 12345
    assert compared["predicted"]["candidate_id"] == candidate_id


def test_cli_evaluate_outputs_readonly_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, saved_path, _ = _build_test_snapshot(tmp_path)

    exit_code = cli_main(
        [
            "evaluate",
            "--snapshot",
            str(saved_path),
            "--field",
            "text_len",
            "--setting",
            "doc_values",
            "--value",
            "true",
            "--sort",
            "--agg",
            "--top-k",
            "10",
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    assert payload["read_only"] is True
    assert payload["candidate_id"].startswith("cand_")
    size_delta = payload["index_size_delta_bytes"]
    assert size_delta["low"] <= size_delta["mid"] <= size_delta["high"]
