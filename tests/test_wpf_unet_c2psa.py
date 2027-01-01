"""C2PSA through the same worker, checkpoint and ONNX paths as the WPF form."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from export.export_onnx import export_checkpoint
from models.builtin_models import HEAD_PREFIXES, build_builtin_model, load_builtin_checkpoint
from models.unet_attention import UNetC2PSA
from studio_bridge.training import apply_training_options, training_options
from tests.test_studio_bridge import connection, wait_for_job
from tests.test_wpf_experiments import _images
from tests.test_wpf_training_options import project
from train.train_builtin import train_builtin


@pytest.fixture(autouse=True)
def single_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            yield
    finally:
        torch.set_num_threads(previous)


def cpu_session(path):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("key,patch", [("unet_lite", True), ("unet_resnet18", False)])
def test_wpf_worker_and_deployment(tmp_path, key, patch):
    current = project(tmp_path, "segment")
    root = Path(current.data.root)
    _images(root)
    form = training_options(current, key)
    assert not form["defaults"]["unet_c2psa"]
    assert all(mode["capabilities"]["unet_c2psa"] for mode in form["modes"])
    with connection(tmp_path / "state") as call:
        job = call("start", {"kind": "train", "project_path": current._active_filepath, "threads": 1,
            "options": {"model_id": key, "training_mode": "builtin_scratch",
                        "device": "cpu", "epochs": 1, "batch_size": 2, "input_size": 64,
                        "in_channels": 3, "unet_c2psa": True, "use_amp": False,
                        "patch_training": patch, "patches_per_image": int(patch)}})
        finished, _ = wait_for_job(call, job["id"])
        assert finished["job"]["status"] == "completed", finished.get("console", finished["job"])
        best = Path(finished["job"]["output"]["runs"][0]["checkpoint_path"])
    state = torch.load(best, map_location="cpu", weights_only=True)
    assert state["model_config"]["unet_c2psa"] is True
    assert state["training_config"]["unet_c2psa"] is True
    if patch:
        assert state["training_config"]["validation_inference"] == "tiles"
    if key == "unet_resnet18":
        assert "c2psa." in HEAD_PREFIXES[key]
    model = load_builtin_checkpoint(state)
    assert model.global_attention
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref = model(x).numpy()
    del model, state
    for precision in ("float32", "int8"):
        dst = tmp_path / (precision + ".onnx")
        out = export_checkpoint(best, dst, precision=precision, dynamic_batch=False,
                                calibration_dir=root / "images/train", calibration_count=2,
                                verify=True, expected_task="segment")
        cfg = json.loads(Path(out["config_path"]).read_text(encoding="utf-8"))
        assert cfg["model_config"]["unet_c2psa"]
        onnx.checker.check_model(str(dst))
        graph = onnx.load(str(dst))
        ops = [n.op_type for n in graph.graph.node if "c2psa" in n.name.lower()]
        assert "Softmax" in ops and ops.count("MatMul") >= 2
        assert ("QuantizeLinear" in ops) == (precision == "int8")
        del graph
        session = cpu_session(dst)
        pred = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
        assert pred.shape == ref.shape and np.isfinite(pred).all()
        if precision == "float32":
            np.testing.assert_allclose(pred, ref, atol=1e-3, rtol=5e-4)
        del session


def test_scope_and_switch(tmp_path):
    p = project(tmp_path, "segment")
    apply_training_options(p, {"model_id": "unet_lite", "unet_c2psa": True})
    assert training_options(p, "unet_lite")["defaults"]["unet_c2psa"]
    assert not training_options(p, "unet_resnet18")["defaults"]["unet_c2psa"]
    with pytest.raises(ValueError, match="C2PSA"):
        apply_training_options(p, {"model_id": "unet_mobilenetv2", "unet_c2psa": True})
    with pytest.raises(ValueError, match="C2PSA"):
        build_builtin_model("unet_mobilenetv2", 2, unet_c2psa=True)


def test_old_checkpoint_transfer_and_resume(tmp_path):
    p = project(tmp_path, "segment")
    root = Path(p.data.root)
    _images(root)

    def fit(name, **changes):
        folder = tmp_path / name
        train_builtin("unet_lite", root, output_dir=folder, num_classes=2,
                      batch_size=2, num_workers=0, input_size=64, device="cpu",
                      epochs=2 if "resume" in changes else 1, **changes)
        return folder / "last.pt"

    old = fit("legacy")
    legacy = torch.load(old, map_location="cpu", weights_only=True)
    assert "unet_c2psa" not in legacy["model_config"]
    assert not load_builtin_checkpoint(legacy).global_attention
    on = fit("on", initial_weights=old, unet_c2psa=True)
    resumed = fit("resumed", resume=on)
    state = torch.load(resumed, map_location="cpu", weights_only=True)
    assert load_builtin_checkpoint(state).global_attention
    assert state["training_config"]["unet_c2psa"] and state["epoch"] == 1
    del state["model_config"]["unet_c2psa"]
    with pytest.raises(ValueError, match="C2PSA"):
        load_builtin_checkpoint(state)
    off = fit("off", initial_weights=resumed)
    assert not load_builtin_checkpoint(torch.load(off, weights_only=True)).global_attention


def test_split_queries_use_all_keys_and_keep_dynamic_batch(tmp_path):
    # 1089 positions produce two 512-query chunks and a final short chunk.
    block = UNetC2PSA(128)
    x = torch.randn(1, 128, 33, 33, requires_grad=True)
    block(x).square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all() and x.grad.abs().max() > 0
    block.eval()
    dest = tmp_path / "large.onnx"
    with torch.no_grad():
        torch.onnx.export(block, x.detach(), str(dest), dynamo=False, opset_version=17,
                          input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
        batch = torch.randn(2, 128, 33, 33)
        a, b = block.enter(batch).chunk(2, dim=1)
        q, k, v = block.linear(b).reshape(2, 1, 128, -1).split((32, 32, 64), dim=2)
        context = block._attend(q, k, v).reshape_as(b)
        b = b + block.out(context + block.local(v.reshape_as(b)))
        ref = block.exit(torch.cat([a, b + block.ff(b)], dim=1))
        torch.testing.assert_close(block(batch), ref)
        pred = cpu_session(dest).run(None, {"x": batch.numpy()})[0]
        np.testing.assert_allclose(pred, ref.numpy(), atol=1e-4, rtol=1e-4)
