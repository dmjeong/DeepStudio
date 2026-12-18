"""Verify the Windows package inventory and archive contract without WiX."""

import importlib.util
import json
from pathlib import Path
import runpy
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
    def test_wpf_display_version_and_windows_version(self):
        # The app project owns the release number, independent of Python's engine version.
        version = installer.default_version()
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        self.assertEqual(installer.setup_filename("1.0.0"), "DeepStudio-WPF-Setup-1.0.0v-x64.exe")
        with TemporaryDirectory(prefix="wpf-version-") as temporary:
            root = Path(temporary).resolve()
            record = root / "setup-artifact.json"
            name = installer.setup_filename(version)
            (root / name).touch()
            installer.write_json(record, {"file": name, "version": version})
            self.assertEqual(installer.setup_details(root), (root / name, version))
            installer.write_json(record, {"file": "../" + name, "version": version})
            with self.assertRaisesRegex(ValueError, "Unexpected installer file"):
                installer.setup_details(root)

    def test_wpf_release_is_one_bump_and_matches_display_documents(self):
        major, minor, patch_level = map(int, installer.previous_wpf_version().split("."))
        version = installer.default_version()
        self.assertIn(version, {
            f"{major}.{minor}.{patch_level + 1}",
            f"{major}.{minor + 1}.0",
            f"{major + 1}.0.0",
        })
        app = installer.ElementTree.parse(installer.APP)
        self.assertEqual(app.findtext("./PropertyGroup/Version"), version)
        self.assertEqual(app.findtext("./PropertyGroup/InformationalVersion"), "$(Version)v")
        readme = (installer.DESKTOP / "README.ko.md").read_text(encoding="utf-8")
        self.assertEqual(readme.splitlines()[0], f"# DeepStudio WPF {version}v")
        guide = (installer.INSTALLER / "INSTALL.ko.md").read_text(encoding="utf-8")
        self.assertIn(installer.setup_filename(version), guide)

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
            relative = installer.ASSET_FILES["dinov2_vits14"]
            asset = origin / relative
            asset.parent.mkdir(parents=True)
            asset.write_bytes(b"test model")
            expected = {"sha256": installer.sha256(asset), "bytes": asset.stat().st_size}
            with patch.object(installer, "verify_local_asset", return_value=expected) as validate:
                installer.stage_assets(payload, origin, ["dinov2_vits14"])
            validate.assert_called_once_with("dinov2_vits14", origin, files={})
            data = json.loads((payload / "model-assets.json").read_text(encoding="utf-8"))["assets"]
            self.assertEqual(data["dinov2_vits14"]["status"], "bundled_verified")
            self.assertEqual(data["resnet18"]["status"], "not_bundled")
            self.assertEqual(data["dinov2_vits14"]["license"], "Apache-2.0")
            self.assertTrue((payload / data["dinov2_vits14"]["license_path"]).is_file())
            self.assertEqual((payload / "gui/builtin_assets" / relative).read_bytes(), b"test model")

    def test_asset_manifest_cannot_change_origin_hash_or_redistribution_terms(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            work = Path(temporary)
            origin, payload = work / "assets", work / "payload"
            relative = installer.ASSET_FILES["dinov2_vits14"]
            asset = origin / relative
            asset.parent.mkdir(parents=True)
            asset.write_bytes(b"different model")
            entry = {"sha256": installer.sha256(asset), "bytes": asset.stat().st_size}
            installer.write_json(origin / "manifest.json", {"schema_version": 1, "files": {relative: entry}})
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                installer.stage_assets(payload, origin, ["dinov2_vits14"])
            for asset_id in ("dinov3_vitb16_seg", "resnet18"):
                with self.subTest(asset=asset_id), self.assertRaisesRegex(ValueError, "redistribution terms"):
                    installer.stage_assets(payload, origin, [asset_id])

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

    def test_private_python_locates_all_import_roots_after_relocation(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            installed = Path(temporary).resolve() / "설치 폴더"
            python = installed / "runtime/python"
            site = python / "Lib/site-packages"
            site.mkdir(parents=True)
            installer.configure_private_python(python)
            with patch.object(sys, "path", list(sys.path)), \
                    patch.object(sys, "executable", str(python / "python.exe")), \
                    patch.object(sys, "dont_write_bytecode"), \
                    patch.object(sys, "stdout", None), patch.object(sys, "stderr", None):
                runpy.run_path(str(site / "sitecustomize.py"))
                self.assertEqual(sys.path[:3], [str(p) for p in (installed, installed / "gui", installed / "python")])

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

    def test_rollback_checks_persisted_export_from_the_installed_app(self):
        with TemporaryDirectory(prefix="wpf-package-test-") as temporary:
            base = Path(temporary).resolve()
            setups = []
            for version in ("2.0.0", "1.0.0"):
                directory = base / version
                directory.mkdir()
                name = f"DeepStudio-WPF-Setup-{version}-x64.exe"
                (directory / name).touch()
                installer.write_json(directory / "setup-artifact.json", {"file": name, "version": version})
                setups.append(directory)
            work, logs = base / "work", base / "logs"
            original = work / "한글과 공백/project/exports/model.dvsenc"
            original.parent.mkdir(parents=True)
            original.write_bytes(b"original export")
            (work / "project-export-sha256.txt").write_text(installer.sha256(original), encoding="ascii")
            with patch.object(installer, "registered_path", side_effect=[base, None]), \
                    patch.object(installer, "smoke_installed") as smoke:
                installer.verify_installed_app(*setups, work, logs, after_rollback=True)
                smoke.assert_called_once_with(base, work / "한글과 공백", logs / "rollback-wpf.log", train=False)
            original.write_bytes(b"damaged export")
            with patch.object(installer, "registered_path", side_effect=[base, None]), \
                    self.assertRaisesRegex(RuntimeError, "removed or modified"):
                installer.verify_installed_app(*setups, work, logs, after_rollback=True)


if __name__ == "__main__":
    unittest.main()
