#!/usr/bin/env python3
"""Validate unified cases schema, SHA-256 manifests, modelzoo assets/bundles, and archived results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from common import (
    ACC_CSV_COLUMNS,
    DEFAULT_CASES_ENTRY,
    DEFAULT_CASES_MANIFEST,
    DEFAULT_MODELS_MANIFEST,
    DEFAULT_RESULTS_DIR,
    PERF_CSV_COLUMNS,
    REQUIRED_BUNDLE_FILES,
    SUITES,
    VALID_BACKENDS,
    build_cases_manifest,
    canonical_json_sha256,
    dir_bundle_sha256,
    dir_golden_sha256,
    file_sha256,
    load_case_bundle,
)

REQUIRED_META_FIELDS = {
    "schema_version",
    "ep_commit",
    "run_date",
    "target",
    "os",
    "backend",
    "cases_sha256",
    "summary",
}


def validate_manifests(
    bundle: dict[str, Any],
    cases_manifest_path: Path,
    models_manifest_path: Path,
    modelzoo_root: Path | None,
    verify_sha256: bool,
) -> list[str]:
    errors: list[str] = []

    expected_cases_manifest = build_cases_manifest(bundle)
    if not cases_manifest_path.is_file():
        errors.append(f"missing cases manifest: {cases_manifest_path}")
    else:
        actual = json.loads(cases_manifest_path.read_text(encoding="utf-8"))
        if actual != expected_cases_manifest:
            errors.append(
                f"{cases_manifest_path} is out of date; run scripts/update_manifests.py"
            )

    if not models_manifest_path.is_file():
        errors.append(f"missing models manifest: {models_manifest_path}")
        return errors

    models_manifest = json.loads(models_manifest_path.read_text(encoding="utf-8"))
    if models_manifest.get("schema_version") != 1:
        errors.append(f"{models_manifest_path}: schema_version must be 1")
    recorded_models = models_manifest.get("models", {})
    if models_manifest.get("manifest_sha256") != canonical_json_sha256(recorded_models):
        errors.append(f"{models_manifest_path}: manifest_sha256 mismatch")

    case_ids = set(bundle["models"].keys())
    manifest_ids = set(recorded_models.keys())
    if case_ids != manifest_ids:
        missing = sorted(case_ids - manifest_ids)
        extra = sorted(manifest_ids - case_ids)
        if missing:
            errors.append(f"{models_manifest_path}: missing models: {missing[:10]}")
        if extra:
            errors.append(f"{models_manifest_path}: stale extra models: {extra[:10]}")

    for model_id in sorted(case_ids & manifest_ids):
        model = bundle["models"][model_id]
        entry = recorded_models[model_id]
        if model["model_path"] != entry.get("model_path"):
            errors.append(f"{model_id}: model_path mismatch between cases and models manifest")
        expected_bundles = {
            cfg["bundle_path"]
            for suite in SUITES
            for cfg in model.get(suite, [])
            if cfg.get("bundle_path")
        }
        recorded_bundles = set(entry.get("bundles", {}).keys())
        if expected_bundles != recorded_bundles:
            errors.append(
                f"{model_id}: bundle_path set mismatch between cases ({sorted(expected_bundles)}) "
                f"and models manifest ({sorted(recorded_bundles)})"
            )

    if modelzoo_root is not None:
        if not modelzoo_root.is_dir():
            errors.append(f"modelzoo root does not exist: {modelzoo_root}")
        else:
            for model_id, entry in sorted(recorded_models.items()):
                onnx_file = modelzoo_root / entry["model_path"]
                data_dir = modelzoo_root / entry["data_path"]
                if not onnx_file.is_file():
                    errors.append(f"{model_id}: missing ONNX file {entry['model_path']}")
                    continue
                if onnx_file.stat().st_size != entry.get("onnx_bytes"):
                    errors.append(
                        f"{model_id}: ONNX size mismatch ({onnx_file.stat().st_size} != {entry.get('onnx_bytes')})"
                    )
                if not data_dir.is_dir():
                    errors.append(f"{model_id}: missing data_path {entry['data_path']}")
                    continue
                if verify_sha256:
                    actual_onnx_sha = file_sha256(onnx_file)
                    if actual_onnx_sha != entry.get("onnx_sha256"):
                        errors.append(f"{model_id}: ONNX sha256 mismatch")
                    actual_golden_sha, _, _ = dir_golden_sha256(data_dir)
                    if actual_golden_sha != entry.get("golden_sha256"):
                        errors.append(f"{model_id}: golden sha256 mismatch")

                for bp, binfo in sorted(entry.get("bundles", {}).items()):
                    bdir = modelzoo_root / bp
                    if binfo.get("exists"):
                        for req in REQUIRED_BUNDLE_FILES:
                            if not (bdir / req).is_file():
                                errors.append(f"{model_id}: missing bundle file {bp}/{req}")
                        if verify_sha256:
                            ok, actual_bsha = dir_bundle_sha256(bdir)
                            if not ok or actual_bsha != binfo.get("bundle_sha256"):
                                errors.append(f"{model_id}: bundle sha256 mismatch for {bp}")

    return errors


def validate_results(results_dir: Path) -> list[str]:
    errors: list[str] = []
    if not results_dir.exists():
        return errors
    for meta_path in sorted(results_dir.glob("*/*/*/meta.json")):
        run_dir = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{meta_path}: invalid JSON: {error}")
            continue
        missing = REQUIRED_META_FIELDS - meta.keys()
        if missing:
            errors.append(f"{meta_path}: missing required fields {sorted(missing)}")
        if meta.get("backend") not in VALID_BACKENDS:
            errors.append(
                f"{meta_path}: unsupported backend {meta.get('backend')!r}; expected one of {VALID_BACKENDS}"
            )
        perf_csv = run_dir / "perf.csv"
        if not perf_csv.is_file():
            errors.append(f"{run_dir}: missing perf.csv")
        else:
            with perf_csv.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None)
                if header != PERF_CSV_COLUMNS:
                    errors.append(f"{perf_csv}: header mismatch")
        acc_csv = run_dir / "accuracy.csv"
        if acc_csv.is_file():
            with acc_csv.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None)
                if header != ACC_CSV_COLUMNS:
                    errors.append(f"{acc_csv}: header mismatch")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_ENTRY)
    parser.add_argument("--cases-manifest", type=Path, default=DEFAULT_CASES_MANIFEST)
    parser.add_argument("--models-manifest", type=Path, default=DEFAULT_MODELS_MANIFEST)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--modelzoo-root", type=Path, default=None)
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Re-hash ONNX, golden, and prebuilt EPC bundles under --modelzoo-root",
    )
    args = parser.parse_args(argv)

    bundle = load_case_bundle(args.cases)
    errors = validate_manifests(
        bundle,
        args.cases_manifest,
        args.models_manifest,
        args.modelzoo_root,
        args.verify_sha256,
    )
    errors.extend(validate_results(args.results_dir))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(bundle['models'])} models validated "
        f"(cases_sha256={bundle['cases_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
