"""Streaming BEIR loader supporting SciFact, FiQA, and NFCorpus.

Computes 4 derived metadata fields strictly from real BEIR document text:
- title_len (integer)
- text_len (integer)
- doc_len_bucket (keyword: "short" | "medium" | "long")
- has_numbers (boolean)
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_DIGIT_RE = re.compile(r"\d")

DOC_LEN_SHORT_MAX = 49
DOC_LEN_MEDIUM_MAX = 199

DERIVED_METADATA_FIELDS: dict[str, dict[str, str]] = {
    "title_len": {
        "type": "integer",
        "description": "Whitespace-delimited token count of the document title.",
    },
    "text_len": {
        "type": "integer",
        "description": "Whitespace-delimited token count of the document body text.",
    },
    "doc_len_bucket": {
        "type": "keyword",
        "description": (
            f"Length bucket derived from text_len: "
            f"'short' (<= {DOC_LEN_SHORT_MAX}), "
            f"'medium' ({DOC_LEN_SHORT_MAX + 1}..{DOC_LEN_MEDIUM_MAX}), "
            f"'long' (> {DOC_LEN_MEDIUM_MAX})."
        ),
    },
    "has_numbers": {
        "type": "boolean",
        "description": "True if the document body text contains at least one numeric digit.",
    },
}

SUPPORTED_DATASETS: dict[str, dict[str, Any]] = {
    "scifact": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "role": "smoke",
        "splits": ("train", "test"),
    },
    "fiqa": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
        "role": "primary",
        "splits": ("train", "dev", "test"),
    },
    "nfcorpus": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "role": "ood",
        "splits": ("train", "dev", "test"),
    },
}


def get_dataset_info(dataset: str) -> dict[str, Any]:
    """Return metadata for a supported BEIR dataset key."""
    key = dataset.lower().strip()
    if key not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"Unsupported BEIR dataset '{dataset}'. Supported: {supported}.")
    return SUPPORTED_DATASETS[key]


def get_dataset_splits(dataset: str) -> tuple[str, ...]:
    """Return the query splits to pool for a supported BEIR dataset."""
    return tuple(get_dataset_info(dataset)["splits"])


def compute_derived_metadata(title: str, text: str) -> dict[str, int | str | bool]:
    """Compute the 4 real-text derived metadata fields for a BEIR document."""
    title_str = title or ""
    text_str = text or ""

    title_len = len(title_str.split())
    text_len = len(text_str.split())

    if text_len <= DOC_LEN_SHORT_MAX:
        bucket = "short"
    elif text_len <= DOC_LEN_MEDIUM_MAX:
        bucket = "medium"
    else:
        bucket = "long"

    has_numbers = bool(_DIGIT_RE.search(text_str))

    return {
        "title_len": title_len,
        "text_len": text_len,
        "doc_len_bucket": bucket,
        "has_numbers": has_numbers,
    }


def download_beir_dataset(dataset: str, data_dir: Path | str = "data/beir") -> Path:
    """Download and extract a BEIR dataset archive if not already present."""
    import httpx

    info = get_dataset_info(dataset)
    key = dataset.lower().strip()
    base_dir = Path(data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = base_dir / key

    if (dataset_dir / "corpus.jsonl").is_file() and (dataset_dir / "queries.jsonl").is_file():
        return dataset_dir

    zip_path = base_dir / f"{key}.zip"
    if not zip_path.is_file():
        with httpx.stream("GET", info["url"], follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    handle.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(base_dir)

    if not (dataset_dir / "corpus.jsonl").is_file():
        raise FileNotFoundError(
            f"Extracted archive for '{key}' did not contain {dataset_dir / 'corpus.jsonl'}."
        )
    return dataset_dir


def iter_corpus(dataset_dir: Path | str) -> Iterator[dict[str, Any]]:
    """Stream documents from corpus.jsonl with derived metadata attached."""
    corpus_path = Path(dataset_dir) / "corpus.jsonl"
    if not corpus_path.is_file():
        raise FileNotFoundError(f"BEIR corpus file not found: {corpus_path}")

    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_id" not in record:
                raise ValueError(f"Missing '_id' field in {corpus_path} line {line_num}.")
            title = str(record.get("title") or "")
            text = str(record.get("text") or "")
            derived = compute_derived_metadata(title=title, text=text)
            yield {
                "doc_id": str(record["_id"]),
                "title": title,
                "text": text,
                **derived,
            }


def _collect_qrel_splits(dataset_dir: Path, splits: tuple[str, ...]) -> dict[str, str]:
    """Map each query_id to the first split where it appears in qrels/*.tsv."""
    qrels_dir = dataset_dir / "qrels"
    qid_to_split: dict[str, str] = {}
    if not qrels_dir.is_dir():
        return qid_to_split

    for split in splits:
        tsv_path = qrels_dir / f"{split}.tsv"
        if not tsv_path.is_file():
            continue
        with tsv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                qid = str(row.get("query-id") or "").strip()
                if qid and qid not in qid_to_split:
                    qid_to_split[qid] = split
    return qid_to_split


def iter_queries(
    dataset_dir: Path | str,
    dataset: str | None = None,
) -> Iterator[dict[str, str]]:
    """Stream deduplicated queries pooled across train/dev/test splits."""
    root = Path(dataset_dir)
    queries_path = root / "queries.jsonl"
    if not queries_path.is_file():
        raise FileNotFoundError(f"BEIR queries file not found: {queries_path}")

    splits = get_dataset_splits(dataset) if dataset is not None else ("train", "dev", "test")
    qid_to_split = _collect_qrel_splits(root, splits)
    filter_by_qrels = len(qid_to_split) > 0
    seen: set[str] = set()

    with queries_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_id" not in record:
                raise ValueError(f"Missing '_id' field in {queries_path} line {line_num}.")
            qid = str(record["_id"])
            if qid in seen:
                continue
            if filter_by_qrels and qid not in qid_to_split:
                continue
            seen.add(qid)
            text = str(record.get("text") or "")
            yield {
                "query_id": qid,
                "text": text,
                "split": qid_to_split.get(qid, "pooled"),
            }
