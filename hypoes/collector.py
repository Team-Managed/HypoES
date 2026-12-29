"""Strict GET-only Elasticsearch metadata snapshot collector."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from hypoes.snapshot import FieldStats, Snapshot

NUMERIC_DATE_TYPES: frozenset[str] = frozenset(
    {
        "integer",
        "long",
        "short",
        "byte",
        "unsigned_long",
        "float",
        "double",
        "half_float",
        "scaled_float",
        "date",
        "date_nanos",
    }
)


class ReadOnlyHTTPClient:
    """HTTP client wrapper that blocks every non-GET method before dispatch."""

    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(base_url=self.base_url, timeout=timeout)

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        upper = method.upper()
        if upper != "GET":
            raise PermissionError(f"hypoes read-only guard: blocked {upper} {path}")
        url = path if path.startswith("http") else f"{self.base_url}{path if path.startswith('/') else '/' + path}"
        if json_body is not None:
            return self._client.request("GET", url, params=params, json=json_body)
        return self._client.request("GET", url, params=params)

    def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        return self.request("GET", path, params=params, json_body=json_body)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ReadOnlyHTTPClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _flatten_properties(
    properties: dict[str, Any],
    prefix: str = "",
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        full_name = f"{prefix}.{name}" if prefix else name
        nested = spec.get("properties")
        if isinstance(nested, dict) and spec.get("type") in (None, "object"):
            result.update(_flatten_properties(nested, prefix=full_name))
        else:
            result[full_name] = spec
    return result


def _extract_index_mapping(mapping_json: dict[str, Any], index_name: str) -> dict[str, dict[str, Any]]:
    index_body = mapping_json.get(index_name)
    if index_body is None and len(mapping_json) == 1:
        index_body = next(iter(mapping_json.values()))
    if not isinstance(index_body, dict):
        return {}
    properties = index_body.get("mappings", {}).get("properties", {})
    if not isinstance(properties, dict):
        return {}
    return _flatten_properties(properties)


def _extract_field_caps(caps_json: dict[str, Any]) -> dict[str, dict[str, bool]]:
    fields_raw = caps_json.get("fields", {})
    if not isinstance(fields_raw, dict):
        return {}
    caps: dict[str, dict[str, bool]] = {}
    for field_name, by_type in fields_raw.items():
        if not isinstance(by_type, dict) or not by_type:
            continue
        meta = next(iter(by_type.values()))
        if isinstance(meta, dict):
            caps[field_name] = {
                "aggregatable": bool(meta.get("aggregatable", False)),
                "searchable": bool(meta.get("searchable", False)),
            }
    return caps


def _build_bounded_aggs(
    flat_mapping: dict[str, dict[str, Any]],
    field_caps: dict[str, dict[str, bool]],
    precision_threshold: int = 1000,
) -> dict[str, Any]:
    aggs: dict[str, Any] = {}
    for field_name, spec in flat_mapping.items():
        field_type = str(spec.get("type", ""))
        if field_type == "text":
            continue
        cap = field_caps.get(field_name)
        if cap is not None and not cap.get("aggregatable", False):
            continue
        if spec.get("doc_values") is False:
            continue
        safe_key = hashlib.sha1(field_name.encode("utf-8")).hexdigest()[:10]
        aggs[f"card__{safe_key}"] = {
            "cardinality": {"field": field_name, "precision_threshold": precision_threshold}
        }
        aggs[f"count__{safe_key}"] = {"value_count": {"field": field_name}}
        aggs[f"miss__{safe_key}"] = {"missing": {"field": field_name}}
        if field_type in NUMERIC_DATE_TYPES:
            aggs[f"stats__{safe_key}"] = {"stats": {"field": field_name}}
    return aggs


def _extract_stats_section(stats_json: dict[str, Any], index_name: str) -> dict[str, Any]:
    indices = stats_json.get("indices", {})
    index_stats = indices.get(index_name)
    if index_stats is None and isinstance(indices, dict) and len(indices) == 1:
        index_stats = next(iter(indices.values()))
    if isinstance(index_stats, dict):
        primaries = index_stats.get("primaries", {})
        if isinstance(primaries, dict) and primaries:
            return primaries
        total = index_stats.get("total", {})
        if isinstance(total, dict):
            return total
    all_section = stats_json.get("_all", {})
    if isinstance(all_section, dict):
        primaries = all_section.get("primaries", {})
        if isinstance(primaries, dict):
            return primaries
    return {}


def _extract_segment_count(segments_json: dict[str, Any], index_name: str, fallback: int) -> int:
    indices = segments_json.get("indices", {})
    index_body = indices.get(index_name)
    if index_body is None and isinstance(indices, dict) and len(indices) == 1:
        index_body = next(iter(indices.values()))
    if not isinstance(index_body, dict):
        return fallback
    shards = index_body.get("shards", {})
    if not isinstance(shards, dict):
        return fallback
    count = 0
    for shard_list in shards.values():
        if not isinstance(shard_list, list):
            continue
        for shard in shard_list:
            if isinstance(shard, dict) and isinstance(shard.get("segments"), dict):
                count += len(shard["segments"])
    return count if count > 0 else fallback


_TEXT_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _sample_text_field_stats(
    hits: list[dict[str, Any]],
    text_fields: list[str],
    doc_count: int,
) -> dict[str, tuple[int, float, int]]:
    """Estimate (non_null_count, avg_doc_len, total_tokens) from sampled _source hits."""
    sample_size = len(hits)
    if sample_size == 0 or doc_count <= 0 or not text_fields:
        return {}
    out: dict[str, tuple[int, float, int]] = {}
    for field_name in text_fields:
        non_empty = 0
        token_sum = 0
        for hit in hits:
            src = hit.get("_source", {})
            if not isinstance(src, dict):
                continue
            raw_val = src.get(field_name)
            if raw_val is None:
                continue
            text_val = raw_val if isinstance(raw_val, str) else " ".join(str(x) for x in raw_val)
            tokens = _TEXT_TOKEN_RE.findall(text_val)
            if tokens:
                non_empty += 1
                token_sum += len(tokens)
        est_non_null = int(round(doc_count * (non_empty / sample_size)))
        avg_len = (token_sum / non_empty) if non_empty > 0 else 0.0
        est_total_tokens = int(round(doc_count * (token_sum / sample_size)))
        out[field_name] = (est_non_null, round(avg_len, 4), est_total_tokens)
    return out


def collect_snapshot(
    base_url: str,
    index_name: str,
    http_client: ReadOnlyHTTPClient | None = None,
) -> Snapshot:
    """Collect an immutable read-only metadata snapshot from Elasticsearch."""
    owns_client = http_client is None
    client = http_client if http_client is not None else ReadOnlyHTTPClient(base_url)
    try:
        root_resp = client.get("/")
        root_resp.raise_for_status()
        root_json = root_resp.json()
        es_version = str(root_json.get("version", {}).get("number", "unknown"))

        mapping_resp = client.get(f"/{index_name}/_mapping")
        mapping_resp.raise_for_status()
        flat_mapping = _extract_index_mapping(mapping_resp.json(), index_name)

        stats_resp = client.get(f"/{index_name}/_stats")
        stats_resp.raise_for_status()
        primaries = _extract_stats_section(stats_resp.json(), index_name)

        docs_section = primaries.get("docs", {}) if isinstance(primaries, dict) else {}
        store_section = primaries.get("store", {}) if isinstance(primaries, dict) else {}
        seg_section = primaries.get("segments", {}) if isinstance(primaries, dict) else {}

        doc_count = int(docs_section.get("count", 0))
        deleted_doc_count = int(docs_section.get("deleted", 0))
        store_size_bytes = int(store_section.get("size_in_bytes", 0))
        segment_count = int(seg_section.get("count", 0))

        segments_resp = client.get(f"/{index_name}/_segments")
        segments_resp.raise_for_status()
        segment_count = _extract_segment_count(
            segments_resp.json(), index_name, fallback=segment_count
        )

        caps_resp = client.get(f"/{index_name}/_field_caps", params={"fields": "*"})
        caps_resp.raise_for_status()
        field_caps = _extract_field_caps(caps_resp.json())

        aggs_def = _build_bounded_aggs(flat_mapping, field_caps)
        text_fields = [
            fname
            for fname, spec in flat_mapping.items()
            if str(spec.get("type", "")) == "text"
        ]
        sample_size = min(200, doc_count) if (text_fields and doc_count > 0) else 0
        search_body: dict[str, Any] = {"size": sample_size, "track_total_hits": True}
        if aggs_def:
            search_body["aggs"] = aggs_def
        if sample_size > 0:
            search_body["_source"] = text_fields

        agg_results: dict[str, Any] = {}
        text_stats_map: dict[str, tuple[int, float, int]] = {}
        if aggs_def or sample_size > 0:
            search_resp = client.get(f"/{index_name}/_search", json_body=search_body)
            search_resp.raise_for_status()
            search_json = search_resp.json()
            agg_results = search_json.get("aggregations", {})
            hits = search_json.get("hits", {}).get("hits", [])
            if isinstance(hits, list) and hits:
                text_stats_map = _sample_text_field_stats(hits, text_fields, doc_count)

        fields: dict[str, FieldStats] = {}
        for field_name, spec in flat_mapping.items():
            field_type = str(spec.get("type", "unknown"))
            is_text = field_type == "text"
            doc_values = False if is_text else bool(spec.get("doc_values", True))
            norms: bool | None = bool(spec.get("norms", True)) if is_text else None
            index_options: str | None = (
                str(spec["index_options"])
                if "index_options" in spec and spec["index_options"] is not None
                else ("positions" if is_text else None)
            )

            safe_key = hashlib.sha1(field_name.encode("utf-8")).hexdigest()[:10]
            card_agg = agg_results.get(f"card__{safe_key}", {})
            count_agg = agg_results.get(f"count__{safe_key}", {})
            miss_agg = agg_results.get(f"miss__{safe_key}", {})
            stats_agg = agg_results.get(f"stats__{safe_key}", {})

            cardinality = int(card_agg.get("value", 0)) if isinstance(card_agg, dict) else 0
            non_null_count = int(count_agg.get("value", 0)) if isinstance(count_agg, dict) else 0
            missing_count = int(miss_agg.get("doc_count", 0)) if isinstance(miss_agg, dict) else 0

            min_numeric = 0.0
            max_numeric = 0.0
            if isinstance(stats_agg, dict) and stats_agg:
                raw_min = stats_agg.get("min")
                raw_max = stats_agg.get("max")
                if raw_min is not None:
                    min_numeric = float(raw_min)
                if raw_max is not None:
                    max_numeric = float(raw_max)

            avg_doc_len = 0.0
            total_tokens = 0
            if is_text and field_name in text_stats_map:
                non_null_count, avg_doc_len, total_tokens = text_stats_map[field_name]
                missing_count = max(doc_count - non_null_count, 0)

            fields[field_name] = FieldStats(
                type=field_type,
                doc_values=doc_values,
                non_null_count=non_null_count,
                missing_count=missing_count,
                cardinality=cardinality,
                min_numeric=min_numeric,
                max_numeric=max_numeric,
                avg_doc_len=avg_doc_len,
                total_tokens=total_tokens,
                norms=norms,
                index_options=index_options,
            )

        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y%m%dT%H%M%SZ")
        safe_index = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in index_name)
        snapshot_id = f"snap_{safe_index}_{ts}"

        return Snapshot(
            snapshot_id=snapshot_id,
            index_name=index_name,
            created_at=now,
            es_version=es_version,
            doc_count=doc_count,
            deleted_doc_count=deleted_doc_count,
            store_size_bytes=store_size_bytes,
            segment_count=max(segment_count, 0),
            fields=fields,
        )
    finally:
        if owns_client:
            client.close()
