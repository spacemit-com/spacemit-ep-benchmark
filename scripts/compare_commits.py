#!/usr/bin/env python3
"""Compare performance between two archived benchmark runs (commits or backends)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from common import DEFAULT_RESULTS_DIR


def _find_run_dir(spec: str, target: str | None, backend: str | None, results_dir: Path) -> Path:
    direct = Path(spec)
    if (direct / "meta.json").is_file():
        return direct
    matches: list[Path] = []
    for meta_path in sorted(results_dir.glob("*/*/*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if target and meta.get("target") != target:
            continue
        if backend and meta.get("backend") != backend:
            continue
        commit = meta.get("ep_commit", "")
        if commit.startswith(spec) or meta_path.parent.name == spec:
            matches.append(meta_path.parent)
    if not matches:
        raise SystemExit(
            f"ERROR: no archived run matches {spec!r} (target={target}, backend={backend})"
        )
    if len(matches) > 1:
        names = ", ".join(str(p) for p in matches)
        raise SystemExit(f"ERROR: ambiguous run spec {spec!r}; matches: {names}")
    return matches[0]


def _load_rows(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    with (run_dir / "perf.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["case_key"]: row for row in csv.DictReader(stream)}
    return meta, rows


def _latency(row: dict[str, str], metric: str) -> float | None:
    raw = row.get(metric, "")
    if not raw and metric == "p50_latency_ms":
        raw = row.get("avg_latency_ms", "")
    elif not raw and metric == "p95_latency_ms":
        raw = row.get("p90_latency_ms", "")
    elif not raw and metric == "p90_latency_ms":
        raw = row.get("p95_latency_ms", "")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Baseline run dir or EP commit SHA prefix")
    parser.add_argument("--head", required=True, help="Candidate run dir or EP commit SHA prefix")
    parser.add_argument("--target", default=None, help="Filter target when matching by commit SHA")
    parser.add_argument("--backend", default=None, help="Default backend filter for both base and head")
    parser.add_argument("--base-backend", default=None, help="Override backend filter for base")
    parser.add_argument("--head-backend", default=None, help="Override backend filter for head")
    parser.add_argument(
        "--metric",
        default="p50_latency_ms",
        choices=("p50_latency_ms", "avg_latency_ms", "p95_latency_ms", "p90_latency_ms"),
    )
    parser.add_argument("--min-delta-pct", type=float, default=0.0, help="Only print |delta%| >= threshold")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    base_dir = _find_run_dir(args.base, args.target, args.base_backend or args.backend, args.results_dir)
    head_dir = _find_run_dir(args.head, args.target, args.head_backend or args.backend, args.results_dir)

    base_meta, base_rows = _load_rows(base_dir)
    head_meta, head_rows = _load_rows(head_dir)

    print(
        f"# Comparison: `{base_meta['ep_commit'][:10]}` ({base_meta['target']}/{base_meta['backend']}) "
        f"-> `{head_meta['ep_commit'][:10]}` ({head_meta['target']}/{head_meta['backend']})\n"
    )
    print(f"- Metric: `{args.metric}` (lower is better; speedup = base / head)")
    print(f"- Base: `{base_dir}` (cases_sha256=`{base_meta['cases_sha256'][:10]}`)")
    print(f"- Head: `{head_dir}` (cases_sha256=`{head_meta['cases_sha256'][:10]}`)\n")

    diffs: list[tuple[float, str]] = []
    common_keys = sorted(base_rows.keys() & head_rows.keys())
    for key in common_keys:
        b = base_rows[key]
        h = head_rows[key]
        b_val = _latency(b, args.metric)
        h_val = _latency(h, args.metric)
        if b_val is None or h_val is None or b_val <= 0 or h_val <= 0:
            continue
        delta_pct = (h_val - b_val) / b_val * 100.0
        if abs(delta_pct) < args.min_delta_pct:
            continue
        speedup = b_val / h_val
        flags: list[str] = []
        if b.get("onnx_sha256") != h.get("onnx_sha256"):
            flags.append("MODEL CHANGED")
        if b.get("bundle_sha256") != h.get("bundle_sha256"):
            flags.append("BUNDLE CHANGED")
        if b.get("case_sha256") != h.get("case_sha256"):
            flags.append("CASE CHANGED")
        if h.get("accuracy_status") == "FAIL":
            flags.append("ACC FAIL")
        flag_text = ", ".join(flags) if flags else "—"
        sign = "+" if delta_pct > 0 else ""
        line = (
            f"| {h['model_id']} | {h['data_type']} | {h['config_id']} | "
            f"{b_val:.2f} | {h_val:.2f} | {sign}{delta_pct:.2f}% | {speedup:.2f}x | {flag_text} |"
        )
        diffs.append((delta_pct, line))

    diffs.sort(key=lambda item: item[0], reverse=True)
    print("| Model | Dtype | Config | Base (ms) | Head (ms) | Delta | Speedup | Notes |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for _, line in diffs:
        print(line)
    print(f"\nCompared {len(diffs)} / {len(common_keys)} common cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
