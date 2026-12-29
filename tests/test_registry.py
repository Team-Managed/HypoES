"""Unit tests for hypoes.registry."""

from __future__ import annotations

import ast
import concurrent.futures
from pathlib import Path

import pytest

from hypoes.registry import FieldDiff, FieldMapping, VirtualIndexRegistry


def _sample_fields() -> dict[str, FieldMapping]:
    return {
        "title": FieldMapping(type="text", norms=True, index_options="positions"),
        "text_len": FieldMapping(type="integer", doc_values=False),
        "doc_len_bucket": FieldMapping(type="keyword", doc_values=True),
        "has_numbers": FieldMapping(type="boolean", doc_values=False),
    }


def test_registry_has_zero_es_http_ml_imports() -> None:
    registry_path = Path(__file__).resolve().parent.parent / "hypoes" / "registry.py"
    tree = ast.parse(registry_path.read_text(encoding="utf-8"))
    forbidden = {
        "elasticsearch",
        "httpx",
        "requests",
        "urllib",
        "http",
        "numpy",
        "pandas",
        "sklearn",
        "lightgbm",
        "xgboost",
        "scipy",
        "torch",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Forbidden imports in registry.py: {imported & forbidden}"


def test_deterministic_candidate_id_independent_of_diff_order() -> None:
    reg = VirtualIndexRegistry()
    reg.import_base_mapping("fiqa", "snap_1", _sample_fields())

    c1 = reg.register_candidate(
        "fiqa",
        "snap_1",
        [
            FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=True),
            FieldDiff(field="title", setting="norms", from_val=True, to_val=False),
        ],
    )
    c2 = reg.register_candidate(
        "fiqa",
        "snap_1",
        [
            FieldDiff(field="title", setting="norms", from_val=True, to_val=False),
            FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=True),
        ],
    )
    assert c1.candidate_id.startswith("cand_")
    assert len(c1.candidate_id) == len("cand_") + 12
    assert c1.candidate_id == c2.candidate_id
    assert c1.effective_mapping["text_len"].doc_values is True
    assert c1.effective_mapping["title"].norms is False


def test_field_diff_json_aliases() -> None:
    diff = FieldDiff.model_validate(
        {"field": "text_len", "setting": "doc_values", "from": False, "to": True}
    )
    dumped = diff.model_dump(by_alias=True)
    assert dumped == {"field": "text_len", "setting": "doc_values", "from": False, "to": True}


def test_validation_rejects_invalid_diffs() -> None:
    reg = VirtualIndexRegistry()
    reg.import_base_mapping("fiqa", "snap_1", _sample_fields())

    # doc_values on text field
    with pytest.raises(ValueError, match="unsupported on text field"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="title", setting="doc_values", from_val=False, to_val=True)],
        )

    # norms on non-text field
    with pytest.raises(ValueError, match="only allowed on text fields"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="text_len", setting="norms", from_val=True, to_val=False)],
        )

    # offsets out of scope for index_options
    with pytest.raises(ValueError, match="Unsupported index_options value"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="title", setting="index_options", from_val="positions", to_val="offsets")],
        )

    # unknown field
    with pytest.raises(ValueError, match="does not exist"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="missing_field", setting="doc_values", from_val=False, to_val=True)],
        )

    # unsupported setting
    with pytest.raises(ValueError, match="Unsupported setting"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="text_len", setting="store", from_val=False, to_val=True)],
        )

    # duplicate (field, setting)
    with pytest.raises(ValueError, match="Duplicate diff"):
        reg.register_candidate(
            "fiqa",
            "snap_1",
            [
                FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=True),
                FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=False),
            ],
        )


def test_save_and_load_json_roundtrip(tmp_path: Path) -> None:
    reg = VirtualIndexRegistry()
    reg.import_base_mapping("fiqa", "snap_1", _sample_fields())
    cand = reg.register_candidate(
        "fiqa",
        "snap_1",
        [FieldDiff(field="has_numbers", setting="doc_values", to_val=True)],
    )
    out = tmp_path / "registry.json"
    reg.save_json(out)

    loaded = VirtualIndexRegistry()
    loaded.load_json(out)
    got = loaded.get_candidate(cand.candidate_id)
    assert got is not None
    assert got.candidate_id == cand.candidate_id
    assert got.diffs[0].from_val is False
    assert got.diffs[0].to_val is True
    assert len(loaded.list_candidates("fiqa")) == 1
    assert loaded.list_candidates("other") == []


def test_thread_safe_concurrent_registration() -> None:
    reg = VirtualIndexRegistry()
    reg.import_base_mapping("fiqa", "snap_1", _sample_fields())

    def register_once() -> str:
        c = reg.register_candidate(
            "fiqa",
            "snap_1",
            [FieldDiff(field="text_len", setting="doc_values", from_val=False, to_val=True)],
        )
        return c.candidate_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: register_once(), range(32)))

    assert len(set(ids)) == 1
    assert len(reg.list_candidates()) == 1
