#!/usr/bin/env python3
"""Shared configuration loading and SHA-256 helpers for spacemit-ep-benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_ENTRY = REPO_ROOT / "cases" / "ci_test_spacemit_ort_cases.json"
DEFAULT_CASES_MANIFEST = REPO_ROOT / "manifests" / "cases.sha256.json"
DEFAULT_MODELS_MANIFEST = REPO_ROOT / "manifests" / "models.sha256.json"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_INDEX_FILE = REPO_ROOT / "index" / "commits.jsonl"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"

SUITES = ("accuracy", "performance")
TARGETS = ("k1", "k3", "k3-x100")
VALID_BACKENDS = ("ort_default", "epc_tile", "epc_mlir")
EPC_BACKENDS = ("epc_tile", "epc_mlir")
REQUIRED_BUNDLE_FILES = ("model.json", "model.so", "weights.safetensors")

_MODEL_FIELDS = {"model_path", "data_type", "skip", "skip_reason", *SUITES}
_COMMON_FIELDS = {
    "id",
    "backend",
    "bundle_path",
    "target",
    "threads",
    "concurrency",
    "executors",
    "timeout_seconds",
    "tags",
    "skip",
    "skip_reason",
    "input_shapes",
}
_SUITE_FIELDS = {
    "accuracy": {"data_path", "rtol", "atol", "cosine", "repeat"},
    "performance": {"mode", "iterations", "duration_seconds", "samples", "use_dataset_inputs"},
}

PERF_CSV_COLUMNS = [
    "case_key",
    "model_id",
    "data_type",
    "config_id",
    "threads",
    "concurrency",
    "executors",
    "status",
    "avg_latency_ms",
    "p50_latency_ms",
    "p90_latency_ms",
    "p95_latency_ms",
    "min_latency_ms",
    "max_latency_ms",
    "throughput_rps",
    "working_set_mib",
    "accuracy_status",
    "case_sha256",
    "onnx_sha256",
    "bundle_sha256",
]

ACC_CSV_COLUMNS = [
    "case_key",
    "model_id",
    "data_type",
    "config_id",
    "threads",
    "concurrency",
    "status",
    "raw_status",
    "total",
    "succeeded",
    "failed",
    "not_implemented",
    "message",
    "case_sha256",
    "onnx_sha256",
    "golden_sha256",
    "bundle_sha256",
]


class BenchmarkConfigError(ValueError):
    """Raised when benchmark cases or manifests violate schema constraints."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkConfigError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise BenchmarkConfigError(f"non-finite JSON number: {value}")
    return number


def _identifier(value: Any, field: str) -> None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
        or "__" in value
    ):
        raise BenchmarkConfigError(
            f"{field} must be a filename-safe identifier without '__': {value!r}"
        )


def _fields(value: dict[str, Any], allowed: set[str], required: set[str], context: str) -> None:
    unknown = value.keys() - allowed
    missing = required - value.keys()
    if unknown:
        raise BenchmarkConfigError(f"{context} has unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise BenchmarkConfigError(f"{context} missing required fields: {', '.join(sorted(missing))}")


def _relative_path(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise BenchmarkConfigError(f"{field} must be a nonempty relative path")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.drive
        or windows.root
        or ".." in posix.parts
        or ".." in windows.parts
        or not posix.parts
    ):
        raise BenchmarkConfigError(f"{field} must be relative without parent traversal: {value!r}")


def _skip_fields(value: dict[str, Any], context: str) -> None:
    if "skip" in value and not isinstance(value["skip"], bool):
        raise BenchmarkConfigError(f"{context}.skip must be boolean")
    if "skip_reason" in value and not isinstance(value["skip_reason"], str):
        raise BenchmarkConfigError(f"{context}.skip_reason must be a string")


def _positive_int(value: Any, field: str) -> None:
    if type(value) is not int or value <= 0:
        raise BenchmarkConfigError(f"{field} must be a positive integer")


def _finite_number(value: Any, field: str, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkConfigError(f"{field} must be a finite number")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        req = "nonnegative" if allow_zero else "positive"
        raise BenchmarkConfigError(f"{field} must be a finite {req} number")


def _validate_case(config: dict[str, Any], suite: str, context: str) -> None:
    normalized = dict(config)
    normalized.setdefault("backend", "ort_default")
    normalized.setdefault("concurrency", 1)
    normalized.setdefault("executors", normalized["concurrency"])
    normalized.setdefault("tags", [])
    normalized.setdefault("skip", False)
    required = {"id", "target", "threads", "timeout_seconds"}
    required |= (_SUITE_FIELDS[suite] - {"cosine"}) if suite == "accuracy" else {"mode", "samples"}
    _fields(normalized, _COMMON_FIELDS | _SUITE_FIELDS[suite], required, context)
    if normalized["backend"] not in VALID_BACKENDS:
        raise BenchmarkConfigError(f"{context}.backend must be one of {VALID_BACKENDS}")
    if "bundle_path" in normalized:
        if normalized["backend"] not in EPC_BACKENDS:
            raise BenchmarkConfigError(
                f"{context}.bundle_path is only valid for {EPC_BACKENDS} backends"
            )
        _relative_path(normalized["bundle_path"], f"{context}.bundle_path")
    if normalized["target"] not in TARGETS:
        raise BenchmarkConfigError(f"{context}.target must be one of {TARGETS}")
    for field in ("threads", "concurrency", "executors"):
        _positive_int(normalized[field], f"{context}.{field}")
    if normalized["executors"] > 4:
        raise BenchmarkConfigError(f"{context}.executors must not exceed 4")
    _finite_number(normalized["timeout_seconds"], f"{context}.timeout_seconds")
    _skip_fields(normalized, context)
    if not isinstance(normalized["tags"], list) or not all(
        isinstance(tag, str) for tag in normalized["tags"]
    ):
        raise BenchmarkConfigError(f"{context}.tags must be a list of strings")
    if "input_shapes" in normalized:
        shapes = normalized["input_shapes"]
        if not isinstance(shapes, dict):
            raise BenchmarkConfigError(f"{context}.input_shapes must be an object")
        for name, shape in shapes.items():
            if not isinstance(name, str) or not name or not isinstance(shape, list):
                raise BenchmarkConfigError(f"{context}.input_shapes.{name} must be a list")
            for dim in shape:
                _positive_int(dim, f"{context}.input_shapes.{name}")
    if suite == "accuracy":
        _relative_path(normalized["data_path"], f"{context}.data_path")
        _finite_number(normalized["rtol"], f"{context}.rtol", allow_zero=True)
        _finite_number(normalized["atol"], f"{context}.atol", allow_zero=True)
        if "cosine" in normalized:
            threshold = normalized["cosine"]
            if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
                raise BenchmarkConfigError(f"{context}.cosine must be in [-1, 1]")
        _positive_int(normalized["repeat"], f"{context}.repeat")
    else:
        if "use_dataset_inputs" in normalized:
            if not isinstance(normalized["use_dataset_inputs"], bool):
                raise BenchmarkConfigError(f"{context}.use_dataset_inputs must be boolean")
            if normalized["backend"] != "ort_default":
                raise BenchmarkConfigError(f"{context}.use_dataset_inputs is only valid for ort_default performance")
        _positive_int(normalized["samples"], f"{context}.samples")
        if normalized["mode"] == "times":
            if "duration_seconds" in normalized:
                raise BenchmarkConfigError(f"{context}.duration_seconds not allowed in times mode")
            if "iterations" not in normalized:
                raise BenchmarkConfigError(f"{context}.iterations required in times mode")
            _positive_int(normalized["iterations"], f"{context}.iterations")
        elif normalized["mode"] == "duration":
            if "iterations" in normalized:
                raise BenchmarkConfigError(f"{context}.iterations not allowed in duration mode")
            if "duration_seconds" not in normalized:
                raise BenchmarkConfigError(f"{context}.duration_seconds required in duration mode")
            _finite_number(normalized["duration_seconds"], f"{context}.duration_seconds")
        else:
            raise BenchmarkConfigError(f"{context}.mode must be 'times' or 'duration'")


def _validate_document(document: Any, source: Path) -> None:
    if not isinstance(document, dict):
        raise BenchmarkConfigError(f"{source}: configuration must be an object")
    _fields(document, {"schema_version", "models"}, {"schema_version", "models"}, str(source))
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise BenchmarkConfigError(f"{source}: schema_version must be 1")
    if not isinstance(document["models"], dict):
        raise BenchmarkConfigError(f"{source}: models must be an object")
    for model_id, model in document["models"].items():
        _identifier(model_id, f"{source}: model_id")
        if not isinstance(model, dict):
            raise BenchmarkConfigError(f"{source}: model {model_id} must be an object")
        _fields(model, _MODEL_FIELDS, {"model_path", "data_type"}, f"{source}: model {model_id}")
        _relative_path(model["model_path"], f"{source}: model {model_id}.model_path")
        if not isinstance(model["data_type"], str) or not model["data_type"].strip():
            raise BenchmarkConfigError(f"{source}: model {model_id}.data_type must be nonempty")
        _skip_fields(model, f"{source}: model {model_id}")
        count = 0
        for suite in SUITES:
            configs = model.get(suite, [])
            if not isinstance(configs, list):
                raise BenchmarkConfigError(f"{source}: model {model_id}.{suite} must be a list")
            count += len(configs)
            seen_ids: set[str] = set()
            for cfg in configs:
                if not isinstance(cfg, dict):
                    raise BenchmarkConfigError(
                        f"{source}: model {model_id}.{suite} item must be an object"
                    )
                cid = cfg.get("id")
                _identifier(cid, f"{source}: model {model_id}.{suite}.id")
                if cid in seen_ids:
                    raise BenchmarkConfigError(
                        f"{source}: duplicate config id in {model_id}.{suite}: {cid}"
                    )
                seen_ids.add(cid)
                _validate_case(cfg, suite, f"{source}: {model_id}__{suite}__{cid}")
        if not count:
            raise BenchmarkConfigError(
                f"{source}: model {model_id} must contain at least one test configuration"
            )


def repo_relative_posix(path: Path, base: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    base_resolved = base.resolve()
    try:
        return resolved.relative_to(base_resolved).as_posix()
    except ValueError:
        return resolved.as_posix()


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dir_golden_sha256(data_dir: Path) -> tuple[str | None, int, int]:
    """Hash all regular files inside test_case_* / test_data_set_* subdirectories."""
    dataset_dirs = sorted(
        p
        for p in data_dir.iterdir()
        if p.is_dir() and (p.name.startswith("test_case_") or p.name.startswith("test_data_set_"))
    )
    if not dataset_dirs:
        return None, 0, 0
    lines: list[str] = []
    for ds_dir in dataset_dirs:
        for file_path in sorted(p for p in ds_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(data_dir).as_posix()
            lines.append(f"{file_sha256(file_path)}  {rel}\n")
    if not lines:
        return None, len(dataset_dirs), 0
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    digest = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    return digest, len(dataset_dirs), len(lines)


def dir_bundle_sha256(bundle_dir: Path) -> tuple[bool, str | None]:
    """Verify required EPC bundle artifacts and compute directory identity SHA-256.

    Matches doc/tile_compiler/model_benchmark.md: lexicographically sorted
    `<sha256>  <relative path>\\n` lines excluding `SHA256SUMS` itself.
    """
    if not bundle_dir.is_dir():
        return False, None
    for req in REQUIRED_BUNDLE_FILES:
        if not (bundle_dir / req).is_file():
            return False, None
    lines: list[str] = []
    for file_path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(bundle_dir).as_posix()
        if rel == "SHA256SUMS":
            continue
        lines.append(f"{file_sha256(file_path)}  {rel}\n")
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    return True, hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def load_case_bundle(entry_path: Path = DEFAULT_CASES_ENTRY) -> dict[str, Any]:
    """Load and validate entry + numbered fragments, matching test/ci_test/common/config.py."""
    entry_path = Path(entry_path)
    if not entry_path.is_file():
        raise BenchmarkConfigError(f"cases entry file does not exist: {entry_path}")

    pattern = re.compile(re.escape(entry_path.stem) + r"\.([0-9]+)" + re.escape(entry_path.suffix))
    fragments = sorted(
        (int(match[1]), candidate.name, candidate)
        for candidate in entry_path.parent.iterdir()
        if (match := pattern.fullmatch(candidate.name))
    )
    ordered_paths = [entry_path] + [candidate for _, _, candidate in fragments]

    models: dict[str, dict[str, Any]] = {}
    model_sources: dict[str, Path] = {}
    source_files: list[dict[str, Any]] = []

    for source in ordered_paths:
        content = source.read_bytes()
        try:
            document = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_json_float,
                parse_constant=_json_float,
            )
        except (UnicodeError, json.JSONDecodeError) as error:
            raise BenchmarkConfigError(f"cannot parse {source}: {error}") from error
        _validate_document(document, source)
        for model_id, model in document["models"].items():
            if model_id in models:
                raise BenchmarkConfigError(f"duplicate model_id {model_id!r} in {source}")
            models[model_id] = model
            model_sources[model_id] = source
        source_files.append(
            {
                "path": repo_relative_posix(source),
                "name": source.name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "model_count": len(document["models"]),
            }
        )

    cases_sha256 = source_files[0]["sha256"]
    if len(source_files) > 1:
        manifest = [[item["name"], item["sha256"]] for item in source_files]
        cases_sha256 = hashlib.sha256(
            json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    return {
        "entry": repo_relative_posix(entry_path),
        "cases_sha256": cases_sha256,
        "source_files": source_files,
        "models": models,
        "model_sources": model_sources,
    }


def build_cases_manifest(bundle: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic manifests/cases.sha256.json document from a loaded case bundle."""
    models_out: dict[str, Any] = {}
    suite_counts = {"accuracy": 0, "performance": 0}
    backend_counts: dict[str, dict[str, int]] = {}

    for model_id in sorted(bundle["models"]):
        model = bundle["models"][model_id]
        case_keys: dict[str, str] = {}
        for suite in SUITES:
            for cfg in model.get(suite, []):
                backend = cfg.get("backend", "ort_default")
                case_key = f"{model_id}__{suite}__{cfg['id']}"
                case_payload = {
                    "model_id": model_id,
                    "model_path": model["model_path"],
                    "data_type": model["data_type"],
                    "model_skip": model.get("skip", False),
                    "suite": suite,
                    "backend": backend,
                    "config": cfg,
                }
                case_keys[case_key] = canonical_json_sha256(case_payload)
                suite_counts[suite] += 1
                bc = backend_counts.setdefault(backend, {"accuracy": 0, "performance": 0})
                bc[suite] += 1
        models_out[model_id] = {
            "source_file": repo_relative_posix(bundle["model_sources"][model_id]),
            "model_path": model["model_path"],
            "data_type": model["data_type"],
            "config_sha256": canonical_json_sha256(model),
            "case_keys": dict(sorted(case_keys.items())),
        }

    return {
        "schema_version": 1,
        "entry": bundle["entry"],
        "cases_sha256": bundle["cases_sha256"],
        "model_count": len(models_out),
        "case_count": suite_counts,
        "backend_case_count": dict(sorted(backend_counts.items())),
        "files": [
            {"path": item["path"], "sha256": item["sha256"], "model_count": item["model_count"]}
            for item in bundle["source_files"]
        ],
        "models": models_out,
    }


def write_json(path: Path, data: Any) -> None:
    """Write formatted JSON atomically without NaN/Infinity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + ".",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
