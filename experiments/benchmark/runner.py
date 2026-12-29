"""Isolated lab Elasticsearch benchmark runner and latency label generator.

Protocol per index:
1. Execute 3 query modes: bm25_only, bm25_plus_sort, bm25_plus_agg.
   When doc_values=False, skip bm25_plus_sort and bm25_plus_agg cleanly and
   record capability status rather than failing.
2. Discard N_warmup=3 warmup runs per (query, mode), then record R=10 warm runs
   timed with time.perf_counter_ns() into labels.jsonl.
3. Execute a completely separate profile=true pass writing ONLY to profiles.jsonl.
4. Write index_metrics.json and env_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from experiments.benchmark.grid import IndexConfig, generate_grid

QUERY_MODES: tuple[str, ...] = ("bm25_only", "bm25_plus_sort", "bm25_plus_agg")
DEFAULT_WARMUP_RUNS = 3
DEFAULT_MEASURED_RUNS = 10
DEFAULT_TOP_K = 10


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external dependencies."""
    if not values:
        raise ValueError("Cannot compute percentile of an empty list")
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def build_query_body(
    query_text: str,
    mode: str,
    top_k: int = DEFAULT_TOP_K,
    profile: bool = False,
) -> dict[str, Any]:
    """Construct the Elasticsearch _search request body for a query mode."""
    if mode not in QUERY_MODES:
        raise ValueError(f"mode must be one of {QUERY_MODES}, got {mode!r}")

    body: dict[str, Any] = {
        "size": top_k,
        "track_total_hits": True,
        "query": {
            "multi_match": {
                "query": query_text,
                "fields": ["title", "text"],
                "type": "best_fields",
            }
        },
    }

    if mode == "bm25_plus_sort":
        body["sort"] = [
            {"text_len": {"order": "desc"}},
            "_score",
        ]
    elif mode == "bm25_plus_agg":
        body["aggs"] = {
            "by_doc_len_bucket": {
                "terms": {"field": "doc_len_bucket", "size": 10}
            },
            "avg_text_len": {
                "avg": {"field": "text_len"}
            },
        }

    if profile:
        body["profile"] = True

    return body


def mode_capability_status(config: IndexConfig, mode: str) -> dict[str, Any]:
    """Determine whether a query mode is supported for the given index config."""
    if mode in ("bm25_plus_sort", "bm25_plus_agg") and not config.doc_values:
        return {
            "mode": mode,
            "supported": False,
            "status": "skipped_doc_values_disabled",
            "reason": "doc_values=False disables columnar sort and aggregation execution",
        }
    return {
        "mode": mode,
        "supported": True,
        "status": "executed",
        "reason": None,
    }


def _extract_total_hits(response_json: dict[str, Any]) -> int:
    hits_total = response_json.get("hits", {}).get("total", 0)
    if isinstance(hits_total, dict):
        return int(hits_total.get("value", 0))
    return int(hits_total)


def _get_total_ram_bytes() -> int | None:
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(pages * page_size)
        except (ValueError, OSError):
            return None
    if platform.system() == "Windows":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except (OSError, AttributeError):
            return None
    return None


def collect_env_manifest(
    es_url: str,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Capture Elasticsearch, Lucene, JVM heap, and host environment metadata."""
    base = es_url.rstrip("/")
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        root_resp = client.get(f"{base}/")
        root_resp.raise_for_status()
        root_data = root_resp.json()
        version_info = root_data.get("version", {})

        jvm_heap_max_bytes: int | None = None
        jvm_version: str | None = None
        try:
            jvm_resp = client.get(f"{base}/_nodes/stats/jvm")
            jvm_resp.raise_for_status()
            nodes = jvm_resp.json().get("nodes", {})
            if nodes:
                first_node = next(iter(nodes.values()))
                jvm_mem = first_node.get("jvm", {}).get("mem", {})
                jvm_heap_max_bytes = jvm_mem.get("heap_max_in_bytes")
                jvm_version = first_node.get("jvm", {}).get("version")
        except httpx.HTTPError as exc:
            jvm_version = f"unavailable: {exc}"

        return {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "es_url": base,
            "es_version": version_info.get("number"),
            "lucene_version": version_info.get("lucene_version"),
            "jvm_version": jvm_version,
            "jvm_heap_max_bytes": jvm_heap_max_bytes,
            "cpu_count": os.cpu_count(),
            "total_ram_bytes": _get_total_ram_bytes(),
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        }
    finally:
        if owns_client:
            client.close()


def collect_index_metrics(
    es_url: str,
    config: IndexConfig,
    http_client: httpx.Client,
    ingest_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch store size, segment count, and per-field memory stats from lab ES."""
    base = es_url.rstrip("/")
    index_name = config.index_name

    stats_resp = http_client.get(f"{base}/{index_name}/_stats")
    stats_resp.raise_for_status()
    stats_json = stats_resp.json()
    primaries = (
        stats_json.get("indices", {})
        .get(index_name, {})
        .get("primaries", {})
    )

    segments_resp = http_client.get(f"{base}/{index_name}/_segments")
    segments_resp.raise_for_status()
    segments_json = segments_resp.json()
    shards = (
        segments_json.get("indices", {})
        .get(index_name, {})
        .get("shards", {})
    )
    segment_count = 0
    for shard_list in shards.values():
        for shard in shard_list:
            segment_count += len(shard.get("segments", {}))

    capabilities = {
        mode: mode_capability_status(config, mode) for mode in QUERY_MODES
    }

    metrics: dict[str, Any] = {
        "dataset": config.dataset,
        "index_name": index_name,
        "doc_values": config.doc_values,
        "norms": config.norms,
        "index_options": config.index_options,
        "doc_count": int(primaries.get("docs", {}).get("count", 0)),
        "deleted_doc_count": int(primaries.get("docs", {}).get("deleted", 0)),
        "store_size_bytes": int(primaries.get("store", {}).get("size_in_bytes", 0)),
        "segment_count": int(segment_count),
        "fielddata_memory_bytes": int(
            primaries.get("fielddata", {}).get("memory_size_in_bytes", 0)
        ),
        "segments_memory_bytes": int(
            primaries.get("segments", {}).get("memory_in_bytes", 0)
        ),
        "doc_values_memory_bytes": int(
            primaries.get("segments", {}).get("doc_values_memory_in_bytes", 0)
        ),
        "norms_memory_bytes": int(
            primaries.get("segments", {}).get("norms_memory_in_bytes", 0)
        ),
        "terms_memory_bytes": int(
            primaries.get("segments", {}).get("terms_memory_in_bytes", 0)
        ),
        "capabilities": capabilities,
    }
    if ingest_stats is not None:
        metrics["ingest"] = ingest_stats
    return metrics


def _execute_search(
    http_client: httpx.Client,
    es_url: str,
    index_name: str,
    body: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Run a single _search request and return (elapsed_ms, response_json)."""
    url = f"{es_url.rstrip('/')}/{index_name}/_search"
    t0 = time.perf_counter_ns()
    resp = http_client.post(url, json=body)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    resp.raise_for_status()
    return elapsed_ms, resp.json()


def run_benchmark(
    es_url: str,
    dataset: str,
    queries: dict[str, str],
    out_dir: str | Path,
    configs: list[IndexConfig] | None = None,
    n_warmup: int = DEFAULT_WARMUP_RUNS,
    n_runs: int = DEFAULT_MEASURED_RUNS,
    top_k: int = DEFAULT_TOP_K,
    run_profile_pass: bool = True,
    ingest_stats_by_index: dict[str, dict[str, Any]] | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Execute the full benchmark protocol and write all output artifacts.

    Outputs written into out_dir:
      - labels.jsonl        (warm timed runs only; NEVER contains profile runs)
      - profiles.jsonl      (separate profile=true pass)
      - index_metrics.json  (per-index size, segments, and capability status)
      - env_manifest.json   (ES/Lucene/JVM/host environment metadata)
    """
    if n_warmup < 0:
        raise ValueError("n_warmup must be >= 0")
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1")

    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    labels_path = output_path / "labels.jsonl"
    profiles_path = output_path / "profiles.jsonl"
    index_metrics_path = output_path / "index_metrics.json"
    env_manifest_path = output_path / "env_manifest.json"

    target_configs = configs if configs is not None else generate_grid(dataset)
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=60.0)

    try:
        env_manifest = collect_env_manifest(es_url, http_client=client)
        env_manifest_path.write_text(
            json.dumps(env_manifest, indent=2), encoding="utf-8"
        )

        all_index_metrics: dict[str, dict[str, Any]] = {}

        # Pass 1: Collect index metrics + warm latency labels (NO profile: true).
        total_configs = len(target_configs)
        total_queries = len(queries)
        pass1_start = time.perf_counter()
        print(
            f"[bench] Pass 1 (labels): {total_configs} configs x {total_queries} queries "
            f"(warmup={n_warmup}, runs={n_runs})",
            flush=True,
        )
        with labels_path.open("w", encoding="utf-8") as labels_fp:
            for cfg_idx, config in enumerate(target_configs, start=1):
                ingest_stats = (
                    ingest_stats_by_index.get(config.index_name)
                    if ingest_stats_by_index
                    else None
                )
                metrics = collect_index_metrics(
                    es_url, config, http_client=client, ingest_stats=ingest_stats
                )
                all_index_metrics[config.index_name] = metrics

                for mode in QUERY_MODES:
                    cap = mode_capability_status(config, mode)
                    if not cap["supported"]:
                        print(
                            f"[bench] [{cfg_idx}/{total_configs}] {config.index_name} | "
                            f"{mode} | skipped ({cap['reason']})",
                            flush=True,
                        )
                        continue

                    mode_start = time.perf_counter()
                    for q_idx, (query_id, query_text) in enumerate(queries.items(), start=1):
                        body = build_query_body(
                            query_text, mode=mode, top_k=top_k, profile=False
                        )

                        # Warmup runs (discarded).
                        for _ in range(n_warmup):
                            _execute_search(client, es_url, config.index_name, body)

                        # Measured warm runs timed with time.perf_counter_ns().
                        raw_latencies_ms: list[float] = []
                        es_took_list_ms: list[int] = []
                        total_hits = 0

                        for _ in range(n_runs):
                            elapsed_ms, resp_json = _execute_search(
                                client, es_url, config.index_name, body
                            )
                            raw_latencies_ms.append(round(elapsed_ms, 6))
                            es_took_list_ms.append(int(resp_json.get("took", 0)))
                            total_hits = _extract_total_hits(resp_json)

                        record = {
                            "dataset": config.dataset,
                            "index_name": config.index_name,
                            "doc_values": config.doc_values,
                            "norms": config.norms,
                            "index_options": config.index_options,
                            "index_options_ord": config.index_options_ord,
                            "num_segments": metrics["segment_count"],
                            "mode": mode,
                            "query_id": str(query_id),
                            "query_text": query_text,
                            "top_k": top_k,
                            "warmup_runs": n_warmup,
                            "measured_runs": n_runs,
                            "raw_latencies_ms": raw_latencies_ms,
                            "p50_ms": round(_percentile(raw_latencies_ms, 50.0), 6),
                            "p95_ms": round(_percentile(raw_latencies_ms, 95.0), 6),
                            "p99_ms": round(_percentile(raw_latencies_ms, 99.0), 6),
                            "total_hits": total_hits,
                            "es_took_ms": round(
                                _percentile([float(v) for v in es_took_list_ms], 50.0), 3
                            ),
                            "es_took_list_ms": es_took_list_ms,
                        }
                        labels_fp.write(json.dumps(record) + "\n")
                        if q_idx % 100 == 0 or q_idx == total_queries:
                            elapsed = time.perf_counter() - mode_start
                            print(
                                f"[bench] [{cfg_idx}/{total_configs}] {config.index_name} | "
                                f"{mode} | {q_idx}/{total_queries} queries ({elapsed:.1f}s)",
                                flush=True,
                            )

        print(
            f"[bench] Pass 1 complete in {time.perf_counter() - pass1_start:.1f}s",
            flush=True,
        )

        index_metrics_path.write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "grid_size": len(target_configs),
                    "indices": all_index_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Pass 2: Completely separate profile=true pass (ONLY writes profiles.jsonl).
        if run_profile_pass:
            pass2_start = time.perf_counter()
            print(
                f"[bench] Pass 2 (profile=true): {total_configs} configs x {total_queries} queries",
                flush=True,
            )
            with profiles_path.open("w", encoding="utf-8") as profiles_fp:
                for cfg_idx, config in enumerate(target_configs, start=1):
                    for mode in QUERY_MODES:
                        cap = mode_capability_status(config, mode)
                        if not cap["supported"]:
                            continue

                        mode_start = time.perf_counter()
                        for q_idx, (query_id, query_text) in enumerate(queries.items(), start=1):
                            profile_body = build_query_body(
                                query_text, mode=mode, top_k=top_k, profile=True
                            )
                            _, resp_json = _execute_search(
                                client, es_url, config.index_name, profile_body
                            )
                            profile_record = {
                                "dataset": config.dataset,
                                "index_name": config.index_name,
                                "mode": mode,
                                "query_id": str(query_id),
                                "top_k": top_k,
                                "total_hits": _extract_total_hits(resp_json),
                                "profile": resp_json.get("profile", {}),
                            }
                            profiles_fp.write(json.dumps(profile_record) + "\n")
                            if q_idx % 100 == 0 or q_idx == total_queries:
                                elapsed = time.perf_counter() - mode_start
                                print(
                                    f"[profile] [{cfg_idx}/{total_configs}] {config.index_name} | "
                                    f"{mode} | {q_idx}/{total_queries} queries ({elapsed:.1f}s)",
                                    flush=True,
                                )
            print(
                f"[bench] Pass 2 complete in {time.perf_counter() - pass2_start:.1f}s",
                flush=True,
            )

        return {
            "labels": labels_path,
            "profiles": profiles_path,
            "index_metrics": index_metrics_path,
            "env_manifest": env_manifest_path,
        }
    finally:
        if owns_client:
            client.close()


def _load_queries_json(path: str | Path) -> dict[str, str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("queries JSON must map query_id -> query_text")
    return {str(k): str(v) for k, v in raw.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated HypoES lab benchmark and generate latency labels."
    )
    parser.add_argument("--es", required=True, help="Lab Elasticsearch base URL")
    parser.add_argument("--dataset", required=True, help="BEIR dataset key (e.g. fiqa, nfcorpus)")
    parser.add_argument("--queries", required=True, help="Path to JSON map {query_id: query_text}")
    parser.add_argument("--out", required=True, help="Output directory for benchmark artifacts")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_RUNS)
    parser.add_argument("--runs", type=int, default=DEFAULT_MEASURED_RUNS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args(argv)

    queries = _load_queries_json(args.queries)
    outputs = run_benchmark(
        es_url=args.es,
        dataset=args.dataset,
        queries=queries,
        out_dir=args.out,
        n_warmup=args.warmup,
        n_runs=args.runs,
        top_k=args.top_k,
        run_profile_pass=not args.skip_profile,
    )
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
