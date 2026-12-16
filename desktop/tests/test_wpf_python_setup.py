"""Exercise the WPF setup command plan without downloading or installing packages."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import setup_python as setup


class WpfPythonSetup(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="WPF 한글 경로 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.target = self.root / "desktop/artifacts/python-env"
        self.python = self.target / "Scripts/python.exe"

    def test_create_only_local_environment_then_verify_bridge(self):
        with patch.dict(os.environ, {"PIP_TARGET": "other", "PYTHONHOME": "other", "CONDA_PREFIX": "other"}), \
                patch.object(setup.shutil, "which", return_value="git.exe"), \
                patch.object(setup.subprocess, "run") as run:
            self.assertEqual(setup.prepare(self.root, "gpu"), self.python)
            self.assertEqual(os.environ["PIP_TARGET"], "other")
        calls = run.call_args_list
        self.assertEqual(calls[0].args[0][-3:], ["venv", "--copies", str(self.target)])
        for call in calls[1:]:
            self.assertEqual(call.args[0][0], str(self.python))
            self.assertEqual(call.kwargs["cwd"], self.root)
            self.assertTrue(call.kwargs["check"])
            env = call.kwargs["env"]
            self.assertFalse({"PIP_TARGET", "PYTHONHOME", "CONDA_PREFIX"} & env.keys())
            self.assertEqual(env["PIP_REQUIRE_VIRTUALENV"], "1")
        args = [call.args[0][1:] for call in calls]
        self.assertIn(["gui/prepare_torch_runtime.py", "--accelerator", "cuda"], args)
        self.assertIn(["-m", "pip", "check"], args)
        self.assertTrue(any("gui/requirements.txt" in command for command in args))
        self.assertEqual(args[-1][0:4], ["-u", "-m", "studio_bridge", "--state-dir"])
        self.assertEqual(calls[-1].kwargs["input"], b"")
        self.assertFalse(Path(args[-1][-1]).exists())

    def test_retry_reuses_local_venv_and_stops_on_failure(self):
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        (self.target / "pyvenv.cfg").touch()
        for mode in ("cpu", "auto"):
            with self.subTest(mode=mode), patch.object(setup.shutil, "which", return_value="git.exe"), \
                    patch.object(setup.subprocess, "run", side_effect=[None, None, subprocess.CalledProcessError(1, "torch")]) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    setup.prepare(self.root, mode)
                self.assertEqual(run.call_args.args[0], [str(self.python), "gui/prepare_torch_runtime.py", "--accelerator", mode])

    def test_missing_git_or_unrelated_directory_leaves_files_untouched(self):
        with patch.object(setup.subprocess, "run") as run:
            with patch.object(setup.shutil, "which", return_value=None), self.assertRaisesRegex(RuntimeError, "Git"):
                setup.prepare(self.root, "auto")
            self.assertFalse(self.target.exists())
            self.target.mkdir(parents=True)
            with patch.object(setup.shutil, "which", return_value="git.exe"), self.assertRaisesRegex(RuntimeError, "가상환경"):
                setup.prepare(self.root, "auto")
            run.assert_not_called()
