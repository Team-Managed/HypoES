"""Unit tests for hypoes.collector and hypoes.snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hypoes.collector import ReadOnlyHTTPClient, collect_snapshot
from hypoes.snapshot import list_snapshots, load_snapshot, save_snapshot


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_readonly_http_client_blocks_mutations_before_dispatch(method: str) -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ro = ReadOnlyHTTPClient("http://localhost:9200", client=client)
    with pytest.raises(PermissionError, match=f"blocked {method}"):
        ro.request(method, "/hypoes_lab_nfcorpus/_doc/1")
    assert called is False
    client.close()


def test_collect_snapshot_parses_all_readonly_endpoints(tmp_path: Path) -> None:
    seen_methods: list[str] = []
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_methods.append(request.method)
        seen_paths.append(request.url.path)
        path = request.url.path
        if path == "/":
            return httpx.Response(200, json={"version": {"number": "9.0.1"}})
        if path == "/hypoes_lab_nfcorpus/_mapping":
            return httpx.Response(
                200,
                json={
                    "hypoes_lab_nfcorpus": {
                        "mappings": {
                            "properties": {
                                "title": {"type": "text", "norms": True, "index_options": "positions"},
                                "text_len": {"type": "integer", "doc_values": True},
                                "doc_len_bucket": {"type": "keyword", "doc_values": True},
                            }
                        }
                    }
                },
            )
        if path == "/hypoes_lab_nfcorpus/_stats":
            return httpx.Response(
                200,
                json={
                    "indices": {
                        "hypoes_lab_nfcorpus": {
                            "primaries": {
                                "docs": {"count": 5183, "deleted": 12},
                                "store": {"size_in_bytes": 10_485_760},
                                "segments": {"count": 3},
                            }
                        }
                    }
                },
            )
        if path == "/hypoes_lab_nfcorpus/_segments":
            return httpx.Response(
                200,
                json={
                    "indices": {
                        "hypoes_lab_nfcorpus": {
                            "shards": {
                                "0": [
                                    {
                                        "segments": {
                                            "_0": {},
                                            "_1": {},
                                            "_2": {},
                                            "_3": {},
                                        }
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/hypoes_lab_nfcorpus/_field_caps":
            return httpx.Response(
                200,
                json={
                    "fields": {
                        "title": {"text": {"searchable": True, "aggregatable": False}},
                        "text_len": {"integer": {"searchable": True, "aggregatable": True}},
                        "doc_len_bucket": {"keyword": {"searchable": True, "aggregatable": True}},
                    }
                },
            )
        if path == "/hypoes_lab_nfcorpus/_search":
            body = json.loads(request.content.decode("utf-8"))
            assert body["size"] == 200
            aggs_out: dict[str, object] = {}
            for key, agg_def in body["aggs"].items():
                if key.startswith("card__"):
                    aggs_out[key] = {"value": 420 if "text_len" in str(agg_def) else 3}
                elif key.startswith("count__"):
                    aggs_out[key] = {"value": 5183}
                elif key.startswith("miss__"):
                    aggs_out[key] = {"doc_count": 0}
                elif key.startswith("stats__"):
                    aggs_out[key] = {"min": 10.0, "max": 850.0}
            return httpx.Response(
                200,
                json={
                    "aggregations": aggs_out,
                    "hits": {
                        "hits": [
                            {"_source": {"title": "hello world sample"}},
                            {"_source": {"title": "alpha beta gamma delta"}},
                        ]
                    },
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as raw_client:
        ro = ReadOnlyHTTPClient("http://localhost:9200", client=raw_client)
        snap = collect_snapshot("http://localhost:9200", "hypoes_lab_nfcorpus", http_client=ro)

    assert all(m == "GET" for m in seen_methods)
    assert "/" in seen_paths
    assert "/hypoes_lab_nfcorpus/_mapping" in seen_paths
    assert "/hypoes_lab_nfcorpus/_stats" in seen_paths
    assert "/hypoes_lab_nfcorpus/_segments" in seen_paths
    assert "/hypoes_lab_nfcorpus/_field_caps" in seen_paths
    assert "/hypoes_lab_nfcorpus/_search" in seen_paths

    assert snap.es_version == "9.0.1"
    assert snap.doc_count == 5183
    assert snap.deleted_doc_count == 12
    assert snap.store_size_bytes == 10_485_760
    assert snap.segment_count == 4
    assert snap.fields["text_len"].cardinality == 420
    assert snap.fields["text_len"].min_numeric == 10.0
    assert snap.fields["text_len"].max_numeric == 850.0
    assert snap.fields["title"].doc_values is False
    assert snap.fields["title"].norms is True

    saved = save_snapshot(snap, tmp_path / "snaps")
    assert saved.exists()
    assert list_snapshots(tmp_path / "snaps") == [saved]
    reloaded = load_snapshot(saved)
    assert reloaded.snapshot_id == snap.snapshot_id
    assert reloaded.fields["doc_len_bucket"].cardinality == 3
