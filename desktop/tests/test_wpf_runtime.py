"""Offline setup contract tests. No graphics card, network or wheel downloads."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree
import zipfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP / "scripts"))
import wpf_runtime as runtime


class RuntimeActivation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()
        self.root = self.directory / "설치 위치"
        self.base = self.root / "runtime/python"
        self.base.mkdir(parents=True)
        self.bundled = self.base / "python.exe"
        self.bundled.write_bytes(b"CPU")
        self.cache = self.directory / "Accelerators"
        self.cache.mkdir()
        self.pack = self.directory / runtime.PACK
        self.pack.mkdir()
        self.marker = self.cache / "selected.json"
        self.manifest = self.root / "release-manifest.json"
        self.manifest.write_text('{"files":[]}')
        self.pin = self.pack / "test.whl"
        with zipfile.ZipFile(self.pin, "w") as z:
            z.writestr("test", b"fixture")
        pins = {self.pin.name: hashlib.sha256(self.pin.read_bytes()).hexdigest()}
        override = patch.object(runtime, "PINS", pins)
        override.start()
        self.addCleanup(override.stop)
        probe = patch.object(runtime, "runtime_probe", return_value="ok")
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    def select(self, mode, *, devices=("RTX 2000",)):
        return runtime.activate(self.root, self.cache, mode, [self.directory], detect=lambda: list(devices))

    def test_cpu_auto_with_no_nvidia_and_reuse(self):
        self.assertEqual(self.select("auto", devices=())[0], str(self.bundled))
        self.assertEqual(self.select("auto")[0], str(self.bundled))
        self.probe.assert_called_once_with(self.bundled, self.root, False)

    def test_query_failure_is_not_a_cpu_selection(self):
        problem = runtime.SetupError("GPU-02")
        with patch.object(runtime, "_display_ids", return_value=["PCI\\CC_0300"]), \
                patch.dict("os.environ", {"SystemRoot": str(self.root), "ProgramFiles": str(self.base)}):
            with self.assertRaisesRegex(runtime.SetupError, "GPU-02"):
                runtime.hardware()
        with self.assertRaisesRegex(runtime.SetupError, "GPU-02"):
            runtime.activate(self.root, self.cache, "auto", [], detect=lambda: (_ for _ in ()).throw(problem))
        self.assertFalse(self.marker.exists())

    def test_missing_pack_does_not_fallback(self):
        self.pin.unlink()
        with self.assertRaisesRegex(runtime.SetupError, r"test\.whl"):
            self.select("auto")
        self.assertFalse(self.marker.exists())

    def test_pack_tamper_cannot_install_or_switch(self):
        self.select("cpu")
        before = self.marker.read_bytes()
        self.pin.write_bytes(b"bad")
        with patch.object(runtime, "stage_python") as stage, self.assertRaisesRegex(runtime.SetupError, "SHA-256"):
            self.select("install")
        stage.assert_not_called()
        self.assertEqual(self.marker.read_bytes(), before)
        self.assertEqual(list(self.cache.iterdir()), [self.marker])

    def test_signatures_are_enforced_from_installed_key(self):
        authority = Ed25519PrivateKey.generate()
        key = self.directory / "it.pem"
        key.write_bytes(authority.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                serialization.NoEncryption()))
        trust = self.root / "runtime/gpu-public.pem"
        trust.write_bytes(authority.public_key().public_bytes(serialization.Encoding.PEM,
                                                              serialization.PublicFormat.SubjectPublicKeyInfo))
        self.manifest.write_text(json.dumps({"files": [{"path": "runtime/gpu-public.pem",
                                                       "sha256": runtime.sha256(trust)}]}))
        with self.assertRaisesRegex(runtime.SetupError, "서명"):
            self.select("install")
        runtime.sign_pack(self.pack, key)
        self.assertEqual(runtime.find_pack([self.directory], runtime.installed_key(self.root)), self.pack)
        (self.pack / "gpu.sig").write_bytes(b"X" * 64)
        with self.assertRaisesRegex(runtime.SetupError, "서명"):
            self.select("install")
        trust.unlink()
        with self.assertRaisesRegex(runtime.SetupError, "ENV-01"):
            self.select("install")
        self.assertFalse(self.marker.exists())

    @staticmethod
    def stage(root, target, copied):
        target.mkdir()
        (target / "python.exe").write_bytes(b"GPU")

    def test_activation_and_rollback_keep_running_environment(self):
        with patch.object(runtime, "stage_python", self.stage):
            selected, message = self.select("auto")
        self.assertIn("RTX 2000", message)
        self.assertEqual(Path(selected).read_bytes(), b"GPU")
        self.probe.assert_called_once_with(Path(selected), self.root, True)
        self.assertEqual(self.select("rollback")[0], str(self.bundled))
        self.assertEqual(self.select("rollback")[0], selected)
        self.assertEqual(self.bundled.read_bytes(), b"CPU")

    def test_retry_does_not_copy_a_healthy_gpu_runtime_twice(self):
        with patch.object(runtime, "stage_python", side_effect=self.stage) as stage:
            first = self.select("auto")
            second = self.select("retry")
        self.assertEqual(first, second)
        self.assertEqual(stage.call_count, 1)
        self.assertEqual(self.select("rollback")[0], str(self.bundled))

    def test_bad_runtime_keeps_prior_environment(self):
        self.select("cpu")
        before = self.marker.read_bytes()
        self.probe.side_effect = runtime.SetupError("driver incompatible")
        with patch.object(runtime, "stage_python", self.stage), self.assertRaisesRegex(runtime.SetupError, "driver"):
            self.select("install")
        self.assertEqual(self.marker.read_bytes(), before)
        self.assertEqual(list(self.cache.iterdir()), [self.marker])

    def test_disk_full_stops_before_copy(self):
        with patch.object(runtime.shutil, "disk_usage") as usage, patch.object(runtime.shutil, "copyfile") as copy:
            usage.return_value.free = 10
            with self.assertRaisesRegex(runtime.SetupError, "DISK-06"):
                self.select("auto")
            copy.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_marker_traversal_is_rejected_and_cpu_recovers(self):
        self.marker.write_text('{"name":"../bad"}')
        with self.assertRaisesRegex(runtime.SetupError, "GPU-03"):
            self.select("auto")
        self.assertEqual(self.select("cpu")[0], str(self.bundled))

    def test_only_local_pinned_wheels_install_and_sitecustomize_points_to_release(self):
        site = self.base / runtime.SITE
        (site / "torch").mkdir(parents=True)
        (site / "torch/old.dll").touch()
        (site / "timm").mkdir()
        (site / "sitecustomize.py").write_text("root = Path(sys.executable).resolve().parents[2]")
        (self.base / "installed-packages.json").write_text('{"distributions":[{"name":"torch","version":"2.8.0+cpu"}]}')
        target = self.cache / "active"
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            runtime.stage_python(self.root, target, self.pack)
        args = run.call_args_list[0].args[0]
        self.assertIn("--no-index", args)
        self.assertIn("--no-deps", args)
        self.assertIn(str(self.pin), args)
        self.assertNotIn("https://", str(args))
        self.assertFalse((target / runtime.SITE / "torch").exists())
        self.assertTrue((target / runtime.SITE / "timm").is_dir())
        self.assertTrue((site / "torch/old.dll").is_file())
        self.assertIn(repr(str(self.root)), (target / runtime.SITE / "sitecustomize.py").read_text(encoding="utf-8"))

    def test_it_pack_preparation_is_atomic_reusable_and_does_not_activate(self):
        target = self.directory / "공유 배포"
        response = io.BytesIO(self.pin.read_bytes())
        response.geturl = lambda: "https://download.pytorch.org/test.whl"
        with patch("urllib.request.urlopen", return_value=response) as download, \
                patch("shutil.disk_usage") as disk:
            disk.return_value.free = 4_000_000_000
            folder = runtime.prepare_pack(target)
            self.assertEqual(folder, target / runtime.PACK)
            self.assertEqual(runtime.prepare_pack(target), folder)
            download.assert_called_once_with("https://download.pytorch.org/whl/cu128/test.whl", timeout=120)
            (folder / self.pin.name).write_bytes(b"existing")
            with self.assertRaisesRegex(runtime.SetupError, "GPU-03"):
                runtime.prepare_pack(target)
            self.assertEqual((folder / self.pin.name).read_bytes(), b"existing")
        self.assertFalse(self.marker.exists())

    def test_it_pack_rejects_partial_or_damaged_download_and_cleans_staging(self):
        target = self.directory / "미완료"
        first = io.BytesIO(self.pin.read_bytes())
        second = io.BytesIO(b"damaged")
        first.geturl = second.geturl = lambda: "https://download.pytorch.org/test.whl"
        with patch.dict(runtime.PINS, {"second.whl": "0" * 64}), \
                patch("urllib.request.urlopen", side_effect=[first, second]) as download, \
                patch("shutil.disk_usage") as disk:
            disk.return_value.free = 0
            with self.assertRaisesRegex(runtime.SetupError, "DISK-06"):
                runtime.prepare_pack(target)
            download.assert_not_called()
            disk.return_value.free = 4_000_000_000
            with self.assertRaisesRegex(runtime.SetupError, "GPU-03"):
                runtime.prepare_pack(target)
            self.assertEqual(list(target.iterdir()), [])

    def test_wix_installs_source_and_repair_entry(self):
        msi = ElementTree.parse(DESKTOP / "installer/DeepStudio.Wpf.msi.wxs")
        self.assertIsNotNone(msi.find(".//{*}Shortcut[@Arguments='--repair']"))
        self.assertIsNotNone(msi.find(".//{*}RegistryValue[@Name='MsiProduct']"))
        bundle = ElementTree.parse(DESKTOP / "installer/DeepStudio.Wpf.bundle.wxs")
        self.assertEqual(bundle.find(".//{*}MsiProperty").get("Value"), "[WixBundleOriginalSourceFolder]")


if __name__ == "__main__":
    unittest.main()
