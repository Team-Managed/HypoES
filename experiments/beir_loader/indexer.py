"""Guardrailed streaming bulk indexer for isolated lab Elasticsearch 9.x."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from experiments.beir_loader.loader import (
    DERIVED_METADATA_FIELDS,
    download_beir_dataset,
    get_dataset_info,
    iter_corpus,
)

INDEX_PREFIX = "hypoes_lab_"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_es_target(
    es_url: str,
    index_name: str,
    allow_remote_lab: bool = False,
) -> None:
    """Validate that the ES host and index name satisfy lab safety guardrails.

    Refuses:
    1. Non-localhost hosts unless ``allow_remote_lab=True`` is explicitly passed.
    2. Any index name not starting with ``hypoes_lab_``.
    """
    parsed = urlparse(es_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"Invalid Elasticsearch URL '{es_url}': scheme must be http or https."
        )
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Invalid Elasticsearch URL '{es_url}': missing hostname.")

    normalized_host = hostname.lower().strip("[]")
    if normalized_host not in LOCAL_HOSTS and not allow_remote_lab:
        raise PermissionError(
            f"Refusing to write to non-localhost Elasticsearch host '{hostname}'. "
            "Pass allow_remote_lab=True (--allow-remote-lab) to explicitly override."
        )

    if not index_name or not index_name.startswith(INDEX_PREFIX):
        raise ValueError(
            f"Refusing to write to index '{index_name}': "
            f"index name must start with '{INDEX_PREFIX}'."
        )


def iter_bulk_actions(
    docs: Iterable[dict[str, Any]],
    index_name: str,
) -> Iterator[dict[str, Any]]:
    """Yield Elasticsearch streaming_bulk action dicts without buffering all docs."""
    for doc in docs:
        if "doc_id" not in doc:
            raise ValueError("Document is missing required 'doc_id' field.")
        yield {
            "_index": index_name,
            "_id": str(doc["doc_id"]),
            "_source": doc,
        }


def write_manifest(
    output_path: Path | str,
    dataset: str,
    index_name: str,
    doc_count: int,
    es_url: str,
    chunk_size: int,
) -> Path:
    """Atomically write manifest.json documenting the 4 derived metadata fields."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    payload = {
        "dataset": dataset,
        "index_name": index_name,
        "doc_count": doc_count,
        "es_url": es_url,
        "chunk_size": chunk_size,
        "streaming_bulk": True,
        "contains_synthetic_fields": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "derived_metadata_fields": DERIVED_METADATA_FIELDS,
    }
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def bulk_index_documents(
    es_url: str,
    index_name: str,
    docs: Iterable[dict[str, Any]],
    allow_remote_lab: bool = False,
    chunk_size: int = 500,
    es_client: Any | None = None,
    refresh: bool = True,
) -> dict[str, Any]:
    """Stream-index documents into a guardrailed lab Elasticsearch index."""
    validate_es_target(es_url, index_name, allow_remote_lab=allow_remote_lab)

    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import streaming_bulk

    client = es_client if es_client is not None else Elasticsearch(es_url)
    actions = iter_bulk_actions(docs, index_name=index_name)

    indexed_count = 0
    error_count = 0
    for ok, _info in streaming_bulk(
        client,
        actions,
        chunk_size=chunk_size,
        raise_on_error=True,
    ):
        if ok:
            indexed_count += 1
        else:
            error_count += 1

    if refresh:
        client.indices.refresh(index=index_name)

    return {
        "index_name": index_name,
        "indexed_count": indexed_count,
        "error_count": error_count,
        "chunk_size": chunk_size,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Guardrailed streaming BEIR loader and lab Elasticsearch bulk indexer."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["scifact", "fiqa", "nfcorpus"],
        help="BEIR dataset key to load and index.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/beir",
        help="Directory to cache downloaded/extracted BEIR datasets.",
    )
    parser.add_argument(
        "--es",
        default="http://127.0.0.1:9200",
        help="Target lab Elasticsearch URL (localhost only unless --allow-remote-lab).",
    )
    parser.add_argument(
        "--index",
        required=True,
        help=f"Target index name (must start with '{INDEX_PREFIX}').",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Streaming bulk chunk size.",
    )
    parser.add_argument(
        "--manifest-out",
        default=None,
        help="Optional output path for manifest.json.",
    )
    parser.add_argument(
        "--allow-remote-lab",
        action="store_true",
        help="Explicitly allow writing to a non-localhost lab Elasticsearch host.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    get_dataset_info(args.dataset)
    validate_es_target(args.es, args.index, allow_remote_lab=args.allow_remote_lab)

    dataset_dir = download_beir_dataset(args.dataset, data_dir=args.data_dir)
    result = bulk_index_documents(
        es_url=args.es,
        index_name=args.index,
        docs=iter_corpus(dataset_dir),
        allow_remote_lab=args.allow_remote_lab,
        chunk_size=args.chunk_size,
    )

    if args.manifest_out:
        manifest_path = write_manifest(
            output_path=args.manifest_out,
            dataset=args.dataset,
            index_name=args.index,
            doc_count=result["indexed_count"],
            es_url=args.es,
            chunk_size=args.chunk_size,
        )
        result["manifest_path"] = str(manifest_path)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
