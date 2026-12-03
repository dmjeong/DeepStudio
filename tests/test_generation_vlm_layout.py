"""Legacy scripts and saved jobs should reach the same generation and VLM code."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("search_root", "first", "second", "modules"), [
    ("gui", "core", "gen", ["defect_generator", "project_generation", "synthesis_variation"]),
    ("python", "gen", "core", ["defect_generator", "project_generation", "synthesis_variation"]),
    ("python", "vlm_review", "vlm", ["comparison", "models", "runner", "setup_runtime"]),
    ("python", "vlm", "vlm_review", ["comparison", "models", "runner", "setup_runtime"]),
])
def test_import_order_preserves_module_identity(tmp_path, search_root, first, second, modules):
    # Run in a clean interpreter, outside the repository, as an external caller.
    check = """
import sys
from importlib import import_module

first, second, *modules = sys.argv[1:]
for name in modules:
    assert import_module(f"{first}.{name}") is import_module(f"{second}.{name}"), name
"""
    subprocess.run(
        [sys.executable, "-c", check, first, second, *modules], check=True, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / search_root)},
    )


@pytest.mark.parametrize("package", ["vlm", "vlm_review"])
@pytest.mark.parametrize("as_module", [True, False], ids=["module", "isolated-script"])
def test_vlm_worker_help_from_outside_the_project(tmp_path, package, as_module):
    if as_module:
        command = ["-m", f"{package}.runner"]
    else:
        command = ["-I", str(ROOT / "python" / package / "runner.py")]
    result = subprocess.run(
        [sys.executable, *command, "--help"], check=True, capture_output=True, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
    )
    assert b"{train,test,review}" in result.stdout
