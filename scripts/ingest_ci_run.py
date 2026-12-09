#!/usr/bin/env python3
"""Ingest ci_perf_test (and optional ci_accuracy_test) results into results/<target>/<backend>/<run_id>/."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

from build_pages import DEFAULT_PAGE, build_page
from build_reports import rebuild
from common import (
    ACC_CSV_COLUMNS,
    DEFAULT_CASES_MANIFEST,
    DEFAULT_INDEX_FILE,
    DEFAULT_MODELS_MANIFEST,
    DEFAULT_REPORTS_DIR,
    DEFAULT_RESULTS_DIR,
    PERF_CSV_COLUMNS,
    VALID_BACKENDS,
    write_json,
)


def _resolve_results_json(path: Path) -> Path:
    if path.is_dir():
        candidate = path / "results.json"
        if candidate.is_file():
            return candidate
    if path.is_file():
        return path
    raise SystemExit(f"ERROR: cannot find results.json at {path}")


def _metric_str(metrics: dict[str, Any] | None, key: str) -> str:
    if not metrics or key not in metrics or metrics[key] is None:
        return ""
    value = metrics[key]
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _safe_token(value: str, name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise SystemExit(f"ERROR: invalid {name}: {value!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-commit", required=True, help="spacemit-ep Git commit SHA")
    parser.add_argument("--ep-ref", default="", help="Branch or tag name (e.g. master, 2.1.0-a2)")
    parser.add_argument("--ep-commit-date", default="", help="ISO-8601 commit timestamp")
    parser.add_argument("--run-date", default="", help="ISO-8601 run timestamp (default: now UTC)")
    parser.add_argument("--target", required=True, help="Target platform (e.g. k3, k1)")
    parser.add_argument("--os", dest="os_name", default="linux", help="Target OS (linux, ohos)")
    parser.add_argument(
        "--backend",
        required=True,
        choices=VALID_BACKENDS,
        help="Execution mode/backend (ort_default, epc_tile, epc_mlir)",
    )
    parser.add_argument(
        "--perf-results",
        required=True,
        type=Path,
        help="ci_perf_test output directory or results.json path",
    )
    parser.add_argument(
        "--acc-results",
        default=None,
        type=Path,
        help="Optional ci_accuracy_test output directory or results.json path",
    )
    parser.add_argument("--board-host", default="")
    parser.add_argument("--board-model", default="", help="Board model name (e.g. SpacemiT K3 Pico ITX)")
    parser.add_argument("--os-distro", default="", help="Board OS distro/version (e.g. Bianbu 4.0.1)")
    parser.add_argument("--kernel", default="", help="Board Linux kernel version (e.g. 6.18.3-generic)")
    parser.add_argument("--gp-clock-mhz", type=int, default=None)
    parser.add_argument("--ai-clock-mhz", type=int, default=None)
    parser.add_argument("--ort-version", default="")
    parser.add_argument("--spine-runtime-version", default="")
    parser.add_argument("--spine-kernel-version", default="")
    parser.add_argument("--artifact-ref", default="", help="CI pipeline URL or NFS evidence path")
    parser.add_argument("--run-id", default="", help="Override run dir name (default: YYYYMMDD_<short_sha>)")
    parser.add_argument("--cases-manifest", type=Path, default=DEFAULT_CASES_MANIFEST)
    parser.add_argument("--models-manifest", type=Path, default=DEFAULT_MODELS_MANIFEST)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--index-file", type=Path, default=DEFAULT_INDEX_FILE)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--allow-cases-mismatch", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    target = _safe_token(args.target, "target")
    backend = _safe_token(args.backend, "backend")
    ep_commit = _safe_token(args.ep_commit, "ep-commit")

    cases_manifest = json.loads(args.cases_manifest.read_text(encoding="utf-8"))
    models_manifest = json.loads(args.models_manifest.read_text(encoding="utf-8"))

    perf_json_path = _resolve_results_json(args.perf_results)
    perf_data = json.loads(perf_json_path.read_text(encoding="utf-8"))
    run_info = perf_data.get("run", {})
    perf_cases = perf_data.get("cases", [])

    perf_cases_sha = run_info.get("cases_sha256", "")
    manifest_cases_sha = cases_manifest["cases_sha256"]
    if perf_cases_sha and perf_cases_sha != manifest_cases_sha and not args.allow_cases_mismatch:
        raise SystemExit(
            f"ERROR: perf results cases_sha256 ({perf_cases_sha}) != "
            f"manifests/cases.sha256.json ({manifest_cases_sha}). "
            "Pass --allow-cases-mismatch to ingest historical runs explicitly."
        )

    # Build lookup tables from manifests
    case_key_sha: dict[str, str] = {}
    for model_entry in cases_manifest["models"].values():
        case_key_sha.update(model_entry["case_keys"])
    model_onnx_sha = {
        mid: entry["onnx_sha256"] for mid, entry in models_manifest["models"].items()
    }
    model_golden_sha = {
        mid: entry.get("golden_sha256") or "" for mid, entry in models_manifest["models"].items()
    }
    model_bundle_sha = {
        (mid, bp): (binfo.get("bundle_sha256") or "")
        for mid, entry in models_manifest["models"].items()
        for bp, binfo in entry.get("bundles", {}).items()
    }

    # Optional accuracy map: model_id -> aggregated status for this target
    acc_by_model: dict[str, str] = {}
    acc_rows: list[dict[str, str]] = []
    acc_summary: dict[str, Any] | None = None
    if args.acc_results is not None:
        acc_json_path = _resolve_results_json(args.acc_results)
        acc_data = json.loads(acc_json_path.read_text(encoding="utf-8"))
        acc_summary = acc_data.get("summary")
        severity = {"FAIL": 5, "ERROR": 4, "WARN": 3, "PASS": 2, "SKIP": 1}
        for case in sorted(acc_data.get("cases", []), key=lambda c: c.get("case_key", "")):
            if case.get("target") and case.get("target") != target:
                continue
            mid = case["model_id"]
            status = case["status"]
            prev = acc_by_model.get(mid)
            if prev is None or severity.get(status, 0) > severity.get(prev, 0):
                acc_by_model[mid] = status
            cfg = case.get("test_config") or {}
            metrics = case.get("metrics") or {}
            bp = cfg.get("bundle_path", "")
            acc_rows.append(
                {
                    "case_key": case["case_key"],
                    "model_id": mid,
                    "data_type": case.get("data_type", ""),
                    "config_id": case.get("config_id", ""),
                    "threads": str(cfg.get("threads", "")),
                    "concurrency": str(cfg.get("concurrency", 1)),
                    "status": status,
                    "raw_status": case.get("raw_status", ""),
                    "total": _metric_str(metrics, "total"),
                    "succeeded": _metric_str(metrics, "succeeded"),
                    "failed": _metric_str(metrics, "failed"),
                    "not_implemented": _metric_str(metrics, "not_implemented"),
                    "message": case.get("message", ""),
                    "case_sha256": case_key_sha.get(case["case_key"], ""),
                    "onnx_sha256": model_onnx_sha.get(mid, ""),
                    "golden_sha256": model_golden_sha.get(mid, ""),
                    "bundle_sha256": case.get("bundle_sha256") or model_bundle_sha.get((mid, bp), ""),
                }
            )

    run_date = args.run_date or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    date_prefix = re.sub(r"[^0-9]", "", run_date)[:8] or datetime.now(timezone.utc).strftime("%Y%m%d")
    run_id = _safe_token(args.run_id or f"{date_prefix}_{ep_commit[:9]}", "run-id")
    out_dir = args.results_dir / target / backend / run_id
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(
            f"ERROR: run directory already exists: {out_dir} (use --run-id or --overwrite)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    perf_rows: list[dict[str, str]] = []
    counts = {"planned": 0, "passed": 0, "warned": 0, "failed": 0, "errored": 0, "skipped": 0}
    status_counter_key = {
        "PASS": "passed",
        "WARN": "warned",
        "FAIL": "failed",
        "ERROR": "errored",
        "SKIP": "skipped",
    }

    for case in sorted(perf_cases, key=lambda c: c.get("case_key", "")):
        if case.get("target") and case.get("target") != target:
            continue
        mid = case["model_id"]
        status = case["status"]
        counts["planned"] += 1
        if status in status_counter_key:
            counts[status_counter_key[status]] += 1
        cfg = case.get("test_config") or {}
        metrics = case.get("metrics") if status in {"PASS", "FAIL", "WARN"} else None
        bp = cfg.get("bundle_path", "")
        perf_rows.append(
            {
                "case_key": case["case_key"],
                "model_id": mid,
                "data_type": case.get("data_type", ""),
                "config_id": case.get("config_id", ""),
                "threads": str(cfg.get("threads", "")),
                "concurrency": str(cfg.get("concurrency", 1)),
                "executors": str(cfg.get("executors", cfg.get("concurrency", 1))),
                "status": status,
                "avg_latency_ms": _metric_str(metrics, "avg_latency_ms"),
                "p50_latency_ms": _metric_str(metrics, "p50_latency_ms"),
                "p90_latency_ms": _metric_str(metrics, "p90_latency_ms"),
                "p95_latency_ms": _metric_str(metrics, "p95_latency_ms"),
                "min_latency_ms": _metric_str(metrics, "min_latency_ms"),
                "max_latency_ms": _metric_str(metrics, "max_latency_ms"),
                "throughput_rps": _metric_str(metrics, "throughput_rps"),
                "working_set_mib": _metric_str(metrics, "working_set_mib"),
                "accuracy_status": acc_by_model.get(mid, ""),
                "case_sha256": case_key_sha.get(case["case_key"], ""),
                "onnx_sha256": model_onnx_sha.get(mid, ""),
                "bundle_sha256": case.get("bundle_sha256") or model_bundle_sha.get((mid, bp), ""),
            }
        )

    if not perf_rows:
        raise SystemExit(f"ERROR: no performance cases matched target={target} in {perf_json_path}")

    with (out_dir / "perf.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PERF_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(perf_rows)

    if acc_rows:
        with (out_dir / "accuracy.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ACC_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(acc_rows)

    device_info = (run_info.get("devices") or {}).get(target) or {}
    board_host = args.board_host or device_info.get("hostname", "")
    board_model = args.board_model or device_info.get("model", "")
    os_distro = args.os_distro or device_info.get("os_distro", "")
    kernel = args.kernel or device_info.get("kernel", "")

    meta: dict[str, Any] = {
        "schema_version": 1,
        "ep_commit": ep_commit,
        "ep_branch_or_tag": args.ep_ref,
        "ep_commit_date": args.ep_commit_date,
        "run_date": run_date,
        "target": target,
        "os": args.os_name,
        "backend": backend,
        "board": {
            "host": board_host,
            "model": board_model,
            "os_distro": os_distro,
            "kernel": kernel,
            "gp_clock_mhz": args.gp_clock_mhz,
            "ai_clock_mhz": args.ai_clock_mhz,
        },
        "deps": {
            "onnxruntime": args.ort_version,
            "spine_runtime": args.spine_runtime_version,
            "spine_kernel": args.spine_kernel_version,
        },
        "cases_sha256": perf_cases_sha or manifest_cases_sha,
        "models_manifest_sha256": models_manifest["manifest_sha256"],
        "summary": counts,
        "accuracy_summary": acc_summary,
        "artifact_ref": args.artifact_ref,
    }
    write_json(out_dir / "meta.json", meta)

    rebuild(args.results_dir, args.index_file, args.reports_dir)
    if args.results_dir.resolve() == DEFAULT_RESULTS_DIR:
        try:
            build_page(args.results_dir, DEFAULT_PAGE)
        except (OSError, ValueError, KeyError) as error:
            print(
                f"WARNING: run archived, but dashboard refresh failed ({error}). Retry with scripts/build_pages.py.",
                file=sys.stderr,
            )
    print(f"Ingested {len(perf_rows)} perf case(s) into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
