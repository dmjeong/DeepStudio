"""Verify the Windows package inventory and archive contract without WiX."""

import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import tarfile


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("wpf_installer", SCRIPTS / "wpf_installer.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class WpfInstaller(unittest.TestCase):
    def test_versioned_products_do_not_share_upgrade_ids(self):
        self.assertEqual(installer.parse_version("37.06"), "37.6.0")
        self.assertNotEqual(installer.new_ids("37.6.0"), installer.new_ids("37.5.0"))
        self.assertNotEqual(installer.new_ids("37.6.0")["msi"], installer.new_ids("37.6.0")["bundle"])
        for value in ("37.6-beta", "256.0", "2.1.99999"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                installer.parse_version(value)

    def test_asset_manifest_lists_exact_staged_and_missing_files(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            work = Path(temporary)
            origin, payload = work / "assets", work / "payload"
            asset = origin / "torchvision/resnet18-f37072fd.pth"
            asset.parent.mkdir(parents=True)
            asset.write_bytes(b"test model")
            expected = {"sha256": installer.sha256(asset), "bytes": asset.stat().st_size}
            with patch.object(installer, "verify_local_asset", return_value=expected) as validate:
                installer.stage_assets(payload, origin, ["resnet18"])
            validate.assert_called_once_with("resnet18", origin)
            data = json.loads((payload / "model-assets.json").read_text(encoding="utf-8"))["assets"]
            self.assertEqual(data["resnet18"]["status"], "bundled_verified")
            self.assertEqual(data["dinov2_vits14"]["status"], "not_bundled")
            self.assertEqual((payload / "gui/builtin_assets" / "torchvision/resnet18-f37072fd.pth").read_bytes(), b"test model")

    def test_archive_hash_and_paths_are_checked_before_extraction(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            work = Path(temporary)
            archive, runtime = work / "test.tar.gz", work / "runtime"
            with tarfile.open(archive, "w:gz") as stream:
                stream.addfile(tarfile.TarInfo("python/../unexpected"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                installer.extract_python(archive, runtime)
            with patch.object(installer, "PYTHON_SHA256", installer.sha256(archive)):
                with self.assertRaisesRegex(ValueError, "Unsafe"):
                    installer.extract_python(archive, runtime)
            self.assertFalse(runtime.exists())

    def test_cpu_runtime_trims_only_static_and_import_libraries(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            site = Path(temporary)
            files = site / "torch/lib"
            files.mkdir(parents=True)
            for name in ("dnnl.lib", "torch_cpu.lib", "torch_cpu.dll", "LICENSE.txt", "_C.pyd"):
                (files / name).write_text(name, encoding="utf-8")
            headers = site / "torch/include"
            headers.mkdir()
            (headers / "torch.h").write_text("C++ header", encoding="utf-8")
            installer.trim_torch_build_inputs(site)
            self.assertFalse(headers.exists())
            self.assertEqual({path.name for path in files.iterdir()}, {"torch_cpu.dll", "LICENSE.txt", "_C.pyd"})

    def test_installed_file_verification_restores_manifest_on_failure(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            work = Path(temporary)
            for relative in installer.MINIMUM_PAYLOAD:
                path = work / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(relative, encoding="utf-8")
            manifest = work / "release-manifest.json"
            installer.write_json(manifest, installer.collect_payload(work, version="1.0.0"))
            installer.installed_files(work)
            (work / "DeepStudio.App.exe").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                installer.installed_files(work)
            self.assertTrue(manifest.is_file())


if __name__ == "__main__":
    unittest.main()
