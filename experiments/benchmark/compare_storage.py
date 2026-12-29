"""Compare HypoES analytical storage estimates against actual ES index sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hypoes.estimator import estimate_candidate
from hypoes.registry import FieldDiff, VirtualIndexRegistry
from hypoes.snapshot import load_snapshot


def _format_bytes(num_bytes: float) -> str:
    sign = "-" if num_bytes < 0 else ""
    val = abs(num_bytes)
    if val >= 1024 * 1024:
        return f"{sign}{val / (1024 * 1024):.2f} MiB"
    if val >= 1024:
        return f"{sign}{val / 1024:.2f} KiB"
    return f"{sign}{val:.0f} B"


def _pct_error(predicted: float, actual: float) -> float | None:
    if actual == 0.0:
        return None
    return round(((predicted - actual) / abs(actual)) * 100.0, 2)


def _diff_between(base_cfg: dict[str, Any], target_cfg: dict[str, Any]) -> list[FieldDiff]:
    diffs: list[FieldDiff] = []
    if base_cfg["doc_values"] != target_cfg["doc_values"]:
        for field in ("title_len", "text_len", "doc_len_bucket", "has_numbers"):
            diffs.append(
                FieldDiff(
                    field=field,
                    setting="doc_values",
                    from_val=bool(base_cfg["doc_values"]),
                    to_val=bool(target_cfg["doc_values"]),
                )
            )
    if base_cfg["norms"] != target_cfg["norms"]:
        for field in ("title", "text"):
            diffs.append(
                FieldDiff(
                    field=field,
                    setting="norms",
                    from_val=bool(base_cfg["norms"]),
                    to_val=bool(target_cfg["norms"]),
                )
            )
    if base_cfg["index_options"] != target_cfg["index_options"]:
        for field in ("title", "text"):
            diffs.append(
                FieldDiff(
                    field=field,
                    setting="index_options",
                    from_val=str(base_cfg["index_options"]),
                    to_val=str(target_cfg["index_options"]),
                )
            )
    return diffs


def compare_storage(
    snapshot_path: str | Path,
    index_metrics_path: str | Path,
    out_dir: str | Path,
    base_index: str | None = None,
) -> dict[str, Any]:
    """Compare analytical size-delta bounds vs actual ES store_size_bytes deltas."""
    snapshot = load_snapshot(Path(snapshot_path))
    metrics_doc = json.loads(Path(index_metrics_path).read_text(encoding="utf-8"))
    indices: dict[str, dict[str, Any]] = metrics_doc["indices"]

    base_name = base_index or snapshot.index_name
    if base_name not in indices:
        raise ValueError(f"Base index {base_name!r} not found in {index_metrics_path}")

    base_entry = indices[base_name]
    base_size = float(base_entry["store_size_bytes"])

    registry = VirtualIndexRegistry()
    base_mapping = {
        name: {
            "type": fs.type,
            "doc_values": fs.doc_values if fs.type != "text" else None,
            "norms": fs.norms if fs.type == "text" else None,
            "index_options": fs.index_options if fs.type == "text" else None,
        }
        for name, fs in snapshot.fields.items()
    }
    registry.import_base_mapping(base_name, snapshot.snapshot_id, base_mapping)

    rows: list[dict[str, Any]] = []
    for target_name, entry in sorted(indices.items()):
        if target_name == base_name:
            continue
        diffs = _diff_between(base_entry, entry)
        if not diffs:
            continue
        candidate = registry.register_candidate(base_name, snapshot.snapshot_id, diffs)
        est = estimate_candidate(snapshot, candidate)
        actual_delta = float(entry["store_size_bytes"]) - base_size
        pred = est.index_size_delta_bytes
        in_band = pred.low <= actual_delta <= pred.high
        rows.append(
            {
                "target_index": target_name,
                "changes": [
                    f"{d.field}.{d.setting}: {d.from_val}->{d.to_val}" for d in diffs
                ],
                "actual_size_bytes": float(entry["store_size_bytes"]),
                "actual_delta_bytes": actual_delta,
                "pred_low_bytes": pred.low,
                "pred_mid_bytes": pred.mid,
                "pred_high_bytes": pred.high,
                "mid_error_pct": _pct_error(pred.mid, actual_delta),
                "within_band": bool(in_band),
                "confidence": est.confidence,
            }
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": metrics_doc.get("dataset", "unknown"),
        "base_index": base_name,
        "base_size_bytes": base_size,
        "comparisons": rows,
        "within_band_count": sum(1 for r in rows if r["within_band"]),
        "total_comparisons": len(rows),
    }

    (out_path / "storage_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    lines = [
        "# HypoES Analytical vs. Actual ES Storage Comparison",
        "",
        f"- **Dataset:** `{report['dataset']}`",
        f"- **Base index:** `{base_name}` (`{_format_bytes(base_size)}`)",
        f"- **Actual within `[low, high]` band:** `{report['within_band_count']} / {report['total_comparisons']}`",
        "",
        "| Target Index | Actual Δ | Predicted Low | Predicted Mid | Predicted High | Mid Err % | In Band? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        err = f"{r['mid_error_pct']:+.1f}%" if r["mid_error_pct"] is not None else "—"
        in_b = "YES" if r["within_band"] else "NO"
        lines.append(
            f"| `{r['target_index']}` "
            f"| {_format_bytes(r['actual_delta_bytes'])} "
            f"| {_format_bytes(r['pred_low_bytes'])} "
            f"| {_format_bytes(r['pred_mid_bytes'])} "
            f"| {_format_bytes(r['pred_high_bytes'])} "
            f"| {err} "
            f"| {in_b} |"
        )
    (out_path / "storage_comparison.md").write_text(
        "\n".join(lines).rstrip() + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare analytical HypoES storage estimates vs actual ES index sizes."
    )
    parser.add_argument("--snapshot", required=True, help="Path to base index snapshot.json")
    parser.add_argument("--index-metrics", required=True, help="Path to index_metrics.json")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--base-index", default=None, help="Override base index name")
    args = parser.parse_args(argv)

    report = compare_storage(
        snapshot_path=args.snapshot,
        index_metrics_path=args.index_metrics,
        out_dir=args.out,
        base_index=args.base_index,
    )
    print(
        f"Wrote storage_comparison.md ({report['within_band_count']}/"
        f"{report['total_comparisons']} within predicted band)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
