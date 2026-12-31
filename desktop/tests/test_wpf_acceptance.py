"""Workstation evidence contract and a small real CPU run where the full engine is present."""
from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP / "scripts"))
import wpf_acceptance as qa
import wpf_runtime as runtime


class Acceptance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "설치 폴더"
        self.root.mkdir()
        self.report = self.root / "결과.json"

    def launch(self, *args):
        completed = subprocess.run([sys.executable, "-B", "-X", "utf8", "-I", qa.__file__, *args,
                                    "--report", str(self.report)], capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=240)
        self.assertTrue(self.report.is_file(), completed.stderr)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertTrue(result["cleanup"])
        return completed.returncode, result

    @unittest.skipUnless(all(find_spec(name) for name in ["onnx", "torch", "torchvision", "cv2", "onnxruntime"]),
                         "requires installed training packages")
    def test_actual_source_cpu(self):
        code, result = self.launch("--device", "cpu")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["runtime"], "source-cpu")
        row, = result["verification"]["models"]
        self.assertEqual(row["model_id"], "unet_lite")
        self.assertEqual(row["fixture"]["unique_rgb"], 8)
        self.assertEqual(row["train"]["runtime"]["device"], "cpu")
        self.assertRegex(row["train"]["checkpoint_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(row["onnx_inference"]["images"], 2)
        self.assertEqual(row["checkpoint_inference"]["images"], 2)
        self.assertGreater(row["export"]["bytes"], 0)

    def test_source_cannot_certify_gpu_or_auto(self):
        for args in ([], ["--device", "auto"]):
            code, result = self.launch(*args)
            self.assertNotEqual(code, 0)
            self.assertEqual(result["status"], "failed")
            self.assertNotIn("verification", result)

    def test_selected_release_and_device_must_match(self):
        folder = self.root.parent / "Accelerators" / self.root.name
        folder.mkdir(parents=True)
        marker = folder / "selected.json"
        exe = self.root / "runtime/python/python.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"cpu")
        manifest = self.root / "release-manifest.json"
        manifest.write_bytes(b"{}")
        with patch.object(runtime, "setup_lock", return_value=nullcontext()), patch.object(runtime, "runtime_probe") as probe:
            with self.assertRaises(RuntimeError):
                qa.installed_runtime(self.root, "cpu", {}, runtime)
            marker.write_text(json.dumps({"release": "stale", "name": "cpu"}))
            with self.assertRaises(RuntimeError):
                qa.installed_runtime(self.root, "cpu", {}, runtime)
            marker.write_text(json.dumps({"release": runtime.sha256(manifest), "name": "cpu"}))
            with self.assertRaises(RuntimeError):
                qa.installed_runtime(self.root, "cuda:0", {}, runtime)
            probe.assert_not_called()
            self.assertEqual(qa.installed_runtime(self.root, "cpu", {}, runtime), exe)
            probe.assert_called_once_with(exe, self.root, False)

    def test_probes_requested_index_on_selected_gpu_runtime(self):
        folder = self.root.parent / "Accelerators" / self.root.name
        name = "gpu-111122223333"
        exe = folder / name / "python.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"gpu")
        manifest = self.root / "release-manifest.json"
        manifest.write_bytes(b"{}")
        (folder / "selected.json").write_text(json.dumps({"release": runtime.sha256(manifest), "name": name}))
        evidence = {}
        with patch.object(runtime, "setup_lock", return_value=nullcontext()), patch.object(runtime, "hardware", return_value=["GPU"]), patch.object(runtime, "runtime_probe", return_value="gpu") as probe, patch.object(subprocess, "run") as child:
            child.return_value = subprocess.CompletedProcess([], 0, stdout='{"name":"RTX 2000 Ada","uuid":"test"}')
            self.assertEqual(qa.installed_runtime(self.root, "cuda:1", evidence, runtime), exe)
            self.assertEqual(evidence["selected_gpu"]["uuid"], "test")
            probe.assert_called_once_with(exe, self.root, True)
            command = child.call_args.args[0]
            self.assertEqual(command[0], str(exe))
            self.assertEqual(command[-1], "1")
            child.return_value = subprocess.CompletedProcess([], 1, stderr="no CUDA device")
            with self.assertRaisesRegex(RuntimeError, "cuda:2"):
                qa.installed_runtime(self.root, "cuda:2", {}, runtime)

    def test_reject_wrong_gpu_or_incomplete_reports(self):
        actual = dict(device="cuda:1", cuda_available=True, name="RTX 2000 Ada", backward_checked=True)
        row = {key: {"status": "passed"} for key in ("checkpoint_inference", "train", "export", "onnx_inference")}
        row.update(status="passed", model_id="unet_lite")
        row["train"]["runtime"] = actual
        report = dict(selected=["unet_lite"], models=[row])
        gpu = {"name": actual["name"]}
        qa.validate(report, ["unet_lite"], "cuda:1", gpu)
        for changes in ({"device": "cpu"}, {"device": "cuda:0"}, {"cuda_available": False},
                        {"backward_checked": False}, {"name": "RTX other"}, {"error": "CUDA"}):
            with patch.dict(actual, changes), self.assertRaises(RuntimeError):
                qa.validate(report, ["unet_lite"], "cuda:1", gpu)
        with self.assertRaises(RuntimeError):
            qa.validate(report, ["unet_lite", "efficientnet_b0"], "cuda:1", gpu)
        row["export"]["status"] = "failed"
        with self.assertRaises(RuntimeError):
            qa.validate(report, ["unet_lite"], "cuda:1", gpu)

    def test_command_only_uses_bundled_python(self):
        cmd = (DESKTOP / "installer/Verify-Workstation.cmd").read_text(encoding="ascii")
        self.assertIn(r"%~dp0runtime\python\python.exe", cmd)
        self.assertIn('"%APP_PYTHON%" -I -B -X utf8 "%~dp0wpf_acceptance.py" %*', cmd)
        self.assertIn("exit /b %RESULT%", cmd)


if __name__ == "__main__":
    unittest.main()
