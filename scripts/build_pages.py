#!/usr/bin/env python3
"""Build a standalone HTML dashboard from archived benchmark runs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from string import Template
import tempfile
from typing import Any

from common import DEFAULT_RESULTS_DIR, REPO_ROOT


DEFAULT_PAGE = REPO_ROOT / "public" / "index.html"
GROUP_PRIORITY = {
    ("k3", "ort_default"): 0,
    ("k3", "epc_tile"): 1,
    ("k3-x100", "ort_default"): 2,
    ("k1", "ort_default"): 3,
    ("k3", "epc_mlir"): 4,
    ("k1", "epc_mlir"): 5,
}
METRICS = (
    "p50_latency_ms", "avg_latency_ms", "p90_latency_ms", "p95_latency_ms",
    "throughput_rps", "working_set_mib",
)
CASE_FIELDS = ("case_key", "model_id", "config_id", "data_type", "status")
BOARD_FIELDS = ("model", "os_distro", "kernel", "gp_clock_mhz", "ai_clock_mhz")
COMPARISON_FIELDS = (
    "case_sha256", "onnx_sha256", "bundle_sha256", "data_type", "threads", "concurrency", "executors",
)


def metric_value(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def read_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def read_performance(path: Path, environment: tuple, previous: dict) -> tuple[list[dict], dict]:
    rows, current = [], {}
    for source in read_rows(path):
        row = {field: source.get(field, "") for field in CASE_FIELDS}
        row["accuracy_status"] = source.get("accuracy_status", "")
        row.update({metric: metric_value(source.get(metric)) for metric in METRICS})
        key = row["case_key"]
        signature = (environment, tuple(source.get(field, "") for field in COMPARISON_FIELDS))
        old_signature, old_p50 = previous.get(key, (None, None))
        row["comparable"] = False
        row["p50_delta_pct"] = None
        if row["status"] == "PASS" and source.get("case_sha256") and source.get("onnx_sha256"):
            current[key] = (signature, row["p50_latency_ms"])
            row["comparable"] = signature == old_signature
            if row["comparable"] and old_p50 and row["p50_latency_ms"] is not None:
                row["p50_delta_pct"] = (row["p50_latency_ms"] - old_p50) / old_p50 * 100
        rows.append(row)
    return rows, current


def group_sort_key(group: tuple[str, str, str]) -> tuple:
    target, backend, _ = group
    priority = GROUP_PRIORITY.get((target, backend), len(GROUP_PRIORITY))
    # Keep all MLIR groups last, even when a new platform or backend appears.
    return backend == "epc_mlir", priority, group


def archive_groups(results_dir: Path) -> list[dict[str, Any]]:
    by_group = defaultdict(list)
    for path in results_dir.glob("*/*/*/meta.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        try:
            date = datetime.fromisoformat(meta["run_date"].replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"{path}: invalid run_date {meta['run_date']!r}") from error
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        key = (meta["target"], meta["backend"], meta["os"])
        by_group[key].append((date.astimezone(timezone.utc), path.parent, meta))

    groups = []
    for key in sorted(by_group, key=group_sort_key):
        target, backend, os_name = key
        records = by_group[key]
        runs = []
        previous = {}
        for date, directory, meta in sorted(records, key=lambda entry: (entry[0], entry[1])):
            board = meta.get("board") or {}
            environment = tuple(board.get(field) for field in BOARD_FIELDS)
            performance, previous = read_performance(directory / "perf.csv", environment, previous)
            accuracy_path = directory / "accuracy.csv"
            accuracy = None
            if accuracy_path.is_file():
                accuracy = [
                    {field: row.get(field, "") for field in (*CASE_FIELDS, "message")}
                    for row in read_rows(accuracy_path)
                ]
            runs.append({
                "record": directory.relative_to(results_dir).as_posix(),
                "ep_commit": meta["ep_commit"],
                "ep_ref": meta.get("ep_branch_or_tag", ""),
                "run_date": date.isoformat().replace("+00:00", "Z"),
                "board": {key: board[key] for key in (*BOARD_FIELDS, "host") if board.get(key)},
                "cases_sha256": meta.get("cases_sha256", ""),
                "models_manifest_sha256": meta.get("models_manifest_sha256", ""),
                "deps": meta.get("deps") or {},
                "performance": performance,
                "performance_counts": Counter(row["status"] for row in performance),
                "accuracy": accuracy,
                "accuracy_counts": None if accuracy is None else Counter(row["status"] for row in accuracy),
            })
        groups.append({"target": target, "backend": backend, "os": os_name, "runs": runs})
    return groups


def build_page(results_dir: Path, output: Path) -> int:
    groups = archive_groups(results_dir)
    # JSON inside a script element must not contain a literal closing tag from a CSV cell.
    data = json.dumps(groups, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    assets = REPO_ROOT / "pages"
    template = Template((assets / "index.html").read_text(encoding="utf-8"))
    html = template.substitute(
        archive=data,
        styles=(assets / "dashboard.css").read_text(encoding="utf-8"),
        script=(assets / "dashboard.js").read_text(encoding="utf-8"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        page = Path(staging) / "index.html"
        page.write_text(html, encoding="utf-8")
        page.replace(output)
    return sum(len(group["runs"]) for group in groups)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_PAGE)
    args = parser.parse_args(argv)
    count = build_page(args.results_dir, args.output)
    print(f"Built {args.output} from {count} archived runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
