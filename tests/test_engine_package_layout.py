"""Exercise the public launchers and names embedded in pre-refactor checkpoints."""
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest

ENGINE = Path(__file__).resolve().parents[1] / "python"


@pytest.mark.parametrize(("old_module", "name", "new_module"), [
    ("efficientnet", "EfficientNet", "models.efficientnet"),
    ("model", "CustomCSP", "models.model"),
    ("builtin_models", "UNetResNet18", "models.builtin_models"),
    ("config", "CustomCSPConfig", "train.config"),
    ("dataset", "SegmentationDataset", "dataset.loaders"),
])
def test_old_checkpoint_class_reference(old_module, name, new_module):
    from importlib import import_module

    # Protocol 0 GLOBAL uses exactly the module and class names stored by pickle.
    archived_name = f"c{old_module}\n{name}\n.".encode("ascii")
    assert pickle.loads(archived_name) is getattr(import_module(new_module), name)


@pytest.mark.parametrize("entry", ["export_onnx.py", "export/export_onnx.py"])
def test_export_help_from_another_working_directory(tmp_path, entry):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    run = subprocess.run([sys.executable, str(ENGINE / entry), "--help"], cwd=tmp_path,
                         env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert run.returncode == 0, run.stderr
    assert "--checkpoint" in run.stdout and "--output" in run.stdout


def test_data_geometry_can_load_without_training_packages(tmp_path):
    run = subprocess.run([sys.executable, "-S", "-c",
                          "import sys; from dataset.center_crop import validate_center_crop; "
                          "assert validate_center_crop(None) is None; assert 'torch' not in sys.modules"],
                         cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ENGINE)),
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
