import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BUILDER = Path(__file__).resolve().parents[1] / "scripts" / "build_pages.py"


class DashboardArchiveTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def archive(self, name, date, values, *, model_sha="same", target="k3", backend="ort_default",
                os_name="linux", accuracy=None):
        run = self.root / "results" / target / backend / name
        run.mkdir(parents=True)
        meta = dict(ep_commit=name, run_date=date, target=target, backend=backend, os=os_name)
        (run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with (run / "perf.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case_key", "model_id", "config_id", "status", "case_sha256",
                             "onnx_sha256", "p50_latency_ms", "p90_latency_ms", "accuracy_status"))
            for config, value in values:
                writer.writerow((config, "model", config, "PASS", config, model_sha, value, 15, "FAIL"))
        if accuracy is not None:
            with (run / "accuracy.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("case_key", "model_id", "config_id", "status", "message"))
                writer.writerow(("acc", "model", "t4", "FAIL", accuracy))

    def build(self):
        output = self.root / "site" / "index.html"
        result = subprocess.run(
            [sys.executable, str(BUILDER), "--results-dir", str(self.root / "results"), "--output", str(output)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        text = output.read_text(encoding="utf-8")
        data = text.split('<script id="archive" type="application/json">', 1)[1].split("</script>", 1)[0]
        return json.loads(data)

    def test_dashboard_group_order_keeps_mlir_last(self):
        expected = [
            ("k3", "ort_default", "linux"),
            ("k3", "ort_default", "ohos"),
            ("k3", "epc_tile", "linux"),
            ("k3-x100", "ort_default", "linux"),
            ("k1", "ort_default", "linux"),
            ("k1", "epc_tile", "linux"),
            ("k3", "epc_mlir", "linux"),
            ("k1", "epc_mlir", "linux"),
        ]
        for i, (target, backend, os_name) in enumerate(reversed(expected)):
            self.archive(str(i), "2026-05-03", [("t4", 10)], target=target, backend=backend, os_name=os_name)
        self.assertEqual([(g["target"], g["backend"], g["os"]) for g in self.build()], expected)

    def test_curve_follows_measurement_time_and_breaks_when_model_or_os_changes(self):
        self.archive("a", "2026-05-03T09:00:00+08:00", [("t4", 10)])
        self.archive("b", "2026-05-03T02:00:00Z", [("t4", 12)])
        self.archive("c", "2026-05-04T03:00:00Z", [("t4", 8)], model_sha="replaced")
        self.archive("d", "2026-05-05T03:00:00Z", [("t4", 6)], os_name="ohos")
        linux, ohos = self.build()
        self.assertEqual([r["ep_commit"] for r in linux["runs"]], ["a", "b", "c"])
        measurements = [r["performance"][0] for r in linux["runs"] + ohos["runs"]]
        self.assertEqual([m["comparable"] for m in measurements], [False, True, False, False])
        self.assertEqual([m["p50_delta_pct"] for m in measurements], [None, 20, None, None])

    def test_accuracy_counts_come_from_the_optional_accuracy_archive(self):
        message = "expected <value> and </script> in diagnostic"
        self.archive("a", "2026-05-03", [("t1", 10), ("t4", 8)], accuracy=message)
        self.archive("b", "2026-05-04", [("t4", "")])
        first, second = self.build()[0]["runs"]
        self.assertEqual(first["performance_counts"], {"PASS": 2})
        self.assertEqual(first["accuracy_counts"], {"FAIL": 1})
        self.assertEqual(first["accuracy"][0]["message"], message)
        self.assertIsNone(second["accuracy_counts"])
        self.assertIsNone(second["performance"][0]["p50_delta_pct"])
        self.assertIsNone(second["performance"][0]["p95_latency_ms"])

    def test_default_ingest_refreshes_the_same_offline_page(self):
        repo = self.root / "checkout"
        shutil.copytree(BUILDER.parent, repo / "scripts")
        for directory in ("pages", "manifests"):
            (repo / directory).symlink_to(BUILDER.parents[1] / directory, target_is_directory=True)
        sample = self.root / "perf.json"
        sample.write_text(json.dumps({"cases": [{
            "case_key": "example__performance__t4", "model_id": "example", "config_id": "t4", "status": "PASS",
        }]}), encoding="utf-8")
        page = repo / "public" / "index.html"
        for sha in ("aaaaaaa", "bbbbbbb"):
            result = subprocess.run([
                sys.executable, str(repo / "scripts" / "ingest_ci_run.py"), "--ep-commit", sha,
                "--target", "k3", "--backend", "ort_default", "--perf-results", str(sample),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(page.exists(), "an archived run must be visible through the same local page")
            self.assertIn(sha, page.read_text(encoding="utf-8"))

    def test_built_page_contains_deeplink_and_embed_controls(self):
        self.archive("a", "2026-05-03T09:00:00Z", [("t4", 10)])
        output = self.root / "site" / "index.html"
        result = subprocess.run(
            [sys.executable, str(BUILDER), "--results-dir", str(self.root / "results"), "--output", str(output)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        html = output.read_text(encoding="utf-8")
        for token in (
            'id="record-group"',
            'id="open-full"',
            "URLSearchParams",
            "resolveGroupIndex",
            "applyLayoutMode",
            "html.embed",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
