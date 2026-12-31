"""Single-process PyCharm entry point for the WPF inference worker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
from PIL import Image

from tools.debug_wpf_inference import debug_inference


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def assets(tmp_path):
    torch = pytest.importorskip("torch")
    from models.builtin_models import build_builtin_model, make_builtin_checkpoint

    model = build_builtin_model("unet_lite", 2, 3).eval()
    state = make_builtin_checkpoint("unet_lite", model, num_classes=2, input_size=48,
                                    in_channels=3, class_names=["background", "crack"])
    state["center_crop"] = state["preprocessing"]["center_crop"] = {"width": 48, "height": 48}
    checkpoint, image = tmp_path / "모델 1.pt", tmp_path / "검사 1.png"
    torch.save(state, checkpoint)
    Image.new("RGB", (80, 54), color=(31, 44, 112)).save(image)
    return checkpoint, image


def test_debugger_hits_forward_in_this_process_and_removes_job(assets, monkeypatch, tmp_path):
    import torch
    from models.builtin_models import UNetLite

    old_threads = torch.get_num_threads()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    calls = []
    original = UNetLite.forward

    def traced(self, x):
        calls.append((os.getpid(), tuple(x.shape), torch.get_num_threads()))
        return original(self, x)

    monkeypatch.setattr(UNetLite, "forward", traced)
    row = debug_inference(*assets, threads=1)
    assert row["status"] == "ok" and row["task"] == "segment"
    assert calls == [(os.getpid(), (1, 3, 48, 48), 1)]
    assert sum(row["details"]["pixel_counts"].values()) == 48 * 48
    assert torch.get_num_threads() == old_threads
    assert not list(tmp_path.glob("dvs-debug-*"))


def test_cli_works_from_another_directory(assets, tmp_path):
    checkpoint, image = assets
    result = subprocess.run([sys.executable, str(ROOT / "tools/debug_wpf_inference.py"),
                             "--model", str(checkpoint), "--image", str(image), "--threads", "1"],
                            cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=90,
                            env={**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": ""})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["status"] == "ok"


def test_debugger_rejects_unsupported_runtime_and_missing_key(tmp_path):
    image = tmp_path / "input.png"
    image.touch()
    model = tmp_path / "secret.dvsenc"
    model.touch()
    with pytest.raises(ValueError, match="--key-file"):
        debug_inference(model, image)
    with pytest.raises(ValueError, match="--device cpu"):
        debug_inference(model, image, device="cuda")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    with pytest.raises(ValueError, match="PyTorch"):
        debug_inference(checkpoint, image, runtime="openvino")


def test_deployed_onnx_and_encrypted_payload_share_roi_and_predictions(assets, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cryptography")
    from export.export_onnx import export_checkpoint
    from export.model_crypto import create_key, encrypt_config, read_key

    checkpoint, image = assets
    graph = tmp_path / "sample.onnx"
    export_checkpoint(checkpoint, graph, log=lambda _: None)
    key = create_key(tmp_path / "secret.key")
    encrypted = encrypt_config(graph.with_suffix(".json"), tmp_path / "sample.dvsenc", read_key(key))
    plain = debug_inference(graph, image, threads=1, runtime="onnxruntime")
    protected = debug_inference(encrypted, image, key_file=key, threads=1)
    assert plain["task"] == protected["task"] == "segment"
    assert plain["details"]["pixel_counts"] == protected["details"]["pixel_counts"]
    assert sum(plain["details"]["pixel_counts"].values()) == 48 * 48
