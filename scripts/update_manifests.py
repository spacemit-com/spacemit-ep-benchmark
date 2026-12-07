#!/usr/bin/env python3
"""Generate or refresh manifests/cases.sha256.json and manifests/models.sha256.json."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import sys
from typing import Any

from common import (
    DEFAULT_CASES_ENTRY,
    DEFAULT_CASES_MANIFEST,
    DEFAULT_MODELS_MANIFEST,
    SUITES,
    build_cases_manifest,
    canonical_json_sha256,
    dir_bundle_sha256,
    dir_golden_sha256,
    file_sha256,
    load_case_bundle,
    write_json,
)


def build_models_manifest(
    bundle: dict[str, Any],
    modelzoo_root: Path,
    allow_missing_bundles: bool = False,
) -> dict[str, Any]:
    if not modelzoo_root.is_dir():
        raise SystemExit(f"ERROR: modelzoo root does not exist: {modelzoo_root}")

    models_out: dict[str, Any] = {}
    errors: list[str] = []

    for model_id in sorted(bundle["models"]):
        model = bundle["models"][model_id]
        model_path = model["model_path"]
        onnx_file = modelzoo_root / model_path
        if not onnx_file.is_file():
            errors.append(f"{model_id}: missing model_path {model_path}")
            continue

        data_paths = sorted(
            {acc["data_path"] for acc in model.get("accuracy", []) if "data_path" in acc}
        )
        if len(data_paths) > 1:
            errors.append(f"{model_id}: multiple data_path values in accuracy: {data_paths}")
            continue
        data_path = data_paths[0] if data_paths else PurePosixPath(model_path).parent.as_posix()
        data_dir = modelzoo_root / data_path
        if not data_dir.is_dir():
            errors.append(f"{model_id}: missing data_path directory {data_path}")
            continue

        dir_onnxs = sorted(p for p in data_dir.glob("*.onnx") if p.is_file())
        if len(dir_onnxs) != 1:
            errors.append(
                f"{model_id}: expected exactly 1 .onnx in {data_path}, found {[p.name for p in dir_onnxs]}"
            )
            continue

        onnx_sha = file_sha256(onnx_file)
        if dir_onnxs[0].resolve() != onnx_file.resolve():
            dir_onnx_sha = file_sha256(dir_onnxs[0])
            if dir_onnx_sha != onnx_sha:
                errors.append(
                    f"{model_id}: {data_path}/{dir_onnxs[0].name} sha256 differs from {model_path}"
                )
                continue

        golden_sha, golden_datasets, golden_files = dir_golden_sha256(data_dir)
        active_acc = any(
            not model.get("skip", False) and not acc.get("skip", False)
            for acc in model.get("accuracy", [])
        )
        if active_acc and golden_sha is None:
            errors.append(
                f"{model_id}: active accuracy case has no golden test_case_* under {data_path}"
            )
            continue

        # Collect referenced EPC bundle_path entries across suites
        bundle_active: dict[str, bool] = {}
        for suite in SUITES:
            for cfg in model.get(suite, []):
                bp = cfg.get("bundle_path")
                if not bp:
                    continue
                is_active = not model.get("skip", False) and not cfg.get("skip", False)
                bundle_active[bp] = bundle_active.get(bp, False) or is_active

        bundles_out: dict[str, Any] = {}
        for bp in sorted(bundle_active):
            exists, bundle_sha = dir_bundle_sha256(modelzoo_root / bp)
            if not exists and bundle_active[bp] and not allow_missing_bundles:
                errors.append(
                    f"{model_id}: active EPC case references missing bundle_path {bp} "
                    "(mark skip: true or pass --allow-missing-bundles)"
                )
                continue
            bundles_out[bp] = {
                "exists": exists,
                "bundle_sha256": bundle_sha,
            }

        entry: dict[str, Any] = {
            "model_path": model_path,
            "data_type": model["data_type"],
            "onnx_sha256": onnx_sha,
            "onnx_bytes": onnx_file.stat().st_size,
            "data_path": data_path,
            "golden_sha256": golden_sha,
            "golden_datasets": golden_datasets,
            "golden_files": golden_files,
        }
        if bundles_out:
            entry["bundles"] = bundles_out
        models_out[model_id] = entry

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(f"Failed to build models manifest with {len(errors)} error(s)")

    return {
        "schema_version": 1,
        "manifest_sha256": canonical_json_sha256(models_out),
        "model_count": len(models_out),
        "models": models_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_ENTRY)
    parser.add_argument("--cases-manifest", type=Path, default=DEFAULT_CASES_MANIFEST)
    parser.add_argument("--models-manifest", type=Path, default=DEFAULT_MODELS_MANIFEST)
    parser.add_argument(
        "--modelzoo-root",
        type=Path,
        default=None,
        help="Path to MODELZOO_ROOT; when supplied, also updates manifests/models.sha256.json",
    )
    parser.add_argument(
        "--allow-missing-bundles",
        action="store_true",
        help="Allow active EPC cases whose bundle_path does not exist yet (for compile-on-demand workflows)",
    )
    args = parser.parse_args(argv)

    bundle = load_case_bundle(args.cases)
    cases_manifest = build_cases_manifest(bundle)
    write_json(args.cases_manifest, cases_manifest)
    print(
        f"Wrote {args.cases_manifest} "
        f"(models={cases_manifest['model_count']}, "
        f"backends={cases_manifest['backend_case_count']}, "
        f"cases_sha256={cases_manifest['cases_sha256'][:16]}...)"
    )

    if args.modelzoo_root is not None:
        models_manifest = build_models_manifest(
            bundle, args.modelzoo_root, allow_missing_bundles=args.allow_missing_bundles
        )
        write_json(args.models_manifest, models_manifest)
        bundle_total = sum(len(m.get("bundles", {})) for m in models_manifest["models"].values())
        bundle_ready = sum(
            1
            for m in models_manifest["models"].values()
            for b in m.get("bundles", {}).values()
            if b.get("exists")
        )
        print(
            f"Wrote {args.models_manifest} "
            f"(models={models_manifest['model_count']}, "
            f"bundles={bundle_ready}/{bundle_total} prebuilt, "
            f"manifest_sha256={models_manifest['manifest_sha256'][:16]}...)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
