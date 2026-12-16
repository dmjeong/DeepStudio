"""Desktop selection, scan math, trainable heads and CPU deployment contracts."""

import json

import numpy as np
import pytest
import torch

from core.project import ProjectManager
from model_runtime.deployment_bundle import DeploymentBundleError, _read_config
from models.vmamba import VMambaTask, affine_scan, initialize_dense
from models.vmamba_catalog import DENSE_IDS, MODELS, TASKS, VARIANTS, WEIGHTS
from studio_bridge.training import training_options


@pytest.mark.parametrize("length", [1, 2, 3, 5, 6, 7, 13, 30, 49, 128, 193])
def test_parallel_scan_and_gradient_agree_with_serial(length):
    generator = torch.Generator().manual_seed(length)
    a = torch.rand(2, 4, length, generator=generator, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 4, length, generator=generator, dtype=torch.float64, requires_grad=True)
    sequence = [b[..., 0]]
    for step in range(1, length):
        sequence.append(sequence[-1] * a[..., step] + b[..., step])
    expected = torch.stack(sequence, -1)
    actual = affine_scan(a, b)
    torch.testing.assert_close(actual, expected)
    inputs = (a, b) if length > 1 else (b,)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), inputs),
                               torch.autograd.grad(expected.square().sum(), inputs))


def test_long_scan_forgets_past_without_dividing_by_zero():
    a = torch.full((2, 4097), .5)
    a[:, 2048] = 0
    result = affine_scan(a, torch.ones_like(a))
    assert torch.isfinite(result).all()
    assert torch.equal(result[0, [0, 2047, 2048, -1]], torch.tensor([1., 2., 1., 2.]))


@pytest.mark.parametrize("task", TASKS)
def test_wpf_four_backbones_per_task(tmp_path, task):
    project = ProjectManager.create_new("vmamba", task, str(tmp_path / task), ["normal", "defect"])
    suffix, size, _ = TASKS[task]
    for variant in VARIANTS:
        mid = f"{variant}_{suffix}"
        assert MODELS[mid] == (variant, task)
        options = training_options(project, mid)
        assert options["runnable"] and options["input_channels"] == (3, 1)
        defaults = options["defaults"]
        assert defaults["input_size"] == size and defaults["batch_size"] <= (2 if variant in WEIGHTS else 8)
        modes = {row["id"]: row for row in options["modes"]}
        prefix = "vmamba_" if mid in DENSE_IDS else "builtin_"
        assert modes[prefix + "transfer"]["requires_checkpoint"]
        assert modes[prefix + "scratch"]["pretrained_asset"] is None
        if variant in WEIGHTS:
            assert modes[prefix + "finetune"]["pretrained_asset"]["id"] == variant
        else:
            assert not any(row["pretrained_asset"] for row in modes.values())
        if task == "anomaly":
            assert not any(row["capabilities"]["patchcore"] for row in modes.values())


def test_hybrid_dynamic_batch_grayscale_and_odd_extent(tmp_path):
    import onnxruntime as ort
    from export.export_onnx import export_to_onnx

    model = VMambaTask("vmamba_cnn_seg", 3, 1).eval()
    x = torch.randn(2, 1, 65, 89)
    expected = model(x)
    assert expected.shape == (2, 3, 65, 89)
    expected.square().mean().backward()
    grad = model.backbone.stages[2][2].op.A_logs.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    path = tmp_path / "model.onnx"
    export_to_onnx(model, x[:1], path, dynamic_batch=True, task="segment")
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
    actual, = session.run(None, {"input_image": x.numpy()})
    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-4, rtol=1e-4)


def test_hybrid_does_not_silently_fall_back_to_other_weights(tmp_path):
    from models.model import CustomCSP

    with pytest.raises(ValueError, match="CNN"):
        VMambaTask("vmamba_cnn_cls", 3, 1, pretrained=True)
    model = CustomCSP("detect", 1, 2, vmamba_model_id="vmamba_cnn_detect")
    path = tmp_path / "source.pt"
    torch.save({"model_id": "vmamba_tiny_detect", "model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="백본"):
        initialize_dense(model, "vmamba_transfer", path, ["a", "b"])
    source = VMambaTask("vmamba_cnn_cls", 3, 1)
    torch.save({"model_id": "vmamba_cnn_cls", "model_state_dict": source.state_dict()}, path)
    assert initialize_dense(model, "vmamba_transfer", path, ["a", "b"])
    torch.testing.assert_close(model.backbone.state_dict(), source.backbone.state_dict())


def test_reconstruction_contract_accepts_only_calibrated_mse(tmp_path):
    config = {"schema_version": 9, "cpp_supported": True, "task": "anomaly", "backend": "custom",
              "postprocessing": {"threshold": 0.1, "score": "reconstruction_mse_mean",
                                 "map": "per_pixel_channel_mse", "comparator": ">="}}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(config))
    assert _read_config(path) == config
    for override in ({"threshold": 0}, {"threshold": float("nan")}, {"score": "max"}, {"comparator": ">"}):
        path.write_text(json.dumps({**config, "postprocessing": {**config["postprocessing"], **override}}))
        with pytest.raises(DeploymentBundleError):
            _read_config(path)


@pytest.mark.parametrize("task", ["anomaly", "detect"])
def test_dense_head_trains_on_single_grayscale_sample(task):
    from models.model import CustomCSP

    model = CustomCSP(task, 1, 2, vmamba_model_id="vmamba_cnn_" + task)
    x = torch.randn(1, 1, 32, 32)
    if task == "detect":
        model.enable_detection_foreground_supervision()
        y, aux = model.forward_with_detection_foreground(x)
        assert aux.shape == (1, 1, 8, 8)
        assert y.shape == (1, 21, 7)
        loss = y.square().mean() + aux.square().mean()
    else:
        y = model(x)
        assert y.shape == x.shape and (y >= 0).all() and (y <= 1).all()
        loss = y.square().mean()
    loss.backward()
    grad = model.backbone.stem[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_reconstruction_int8_comparison_uses_pixel_space_mean(tmp_path):
    from PIL import Image
    from export.quantize_dense import compare_sessions

    config = {"schema_version": 9, "backend": "custom", "task": "anomaly", "input_channels": 1,
              "input_name": "x", "input_height": 2, "input_width": 3, "num_classes": 1,
              "normalize_std": [0.5], "normalize_mean": [0.5], "postprocessing": {
                  "threshold": 0.5, "score": "reconstruction_mse_mean", "comparator": ">=",
                  "map": "per_pixel_channel_mse"}}
    path = tmp_path / "gray.png"
    Image.fromarray(np.asarray([[0, 127, 255]] * 2, dtype=np.uint8)).save(path)

    class Session:
        def __init__(self, scale):
            self.scale = scale

        def run(self, names, inputs):
            return [self.scale * inputs["x"]]

    report = compare_sessions(config, Session(1), Session(-1), [path])
    row, = report["per_image"]
    # Same analytic contract as cpp/tests/deployment_smoke.cpp
    assert row["fp32_score"] == pytest.approx((1 + (128 / 255)**2) / 3)
    assert row["int8_score"] > .5 and not row["decision_equal"]



def test_detector_default_counts_boxes_at_the_deployment_threshold():
    from types import SimpleNamespace
    from core.model_selection import detection_f1, selection_policy

    params = SimpleNamespace(training_mode="vmamba_finetune", selection_metric="engine_default")
    assert selection_policy(params, "custom", "detect").metric == "detection_f1"
    assert detection_f1({"detection_tp": 0, "detection_fp": 0, "detection_fn": 2}) == 0
    assert detection_f1({"detection_tp": 2, "detection_fp": 1, "detection_fn": 0}) == pytest.approx(.8)
    params.selection_metric = "mAP_50"
    assert selection_policy(params, "custom", "detect").metric == "mAP_50"
    params.training_mode = "custom"
    params.selection_metric = "engine_default"
    assert selection_policy(params, "custom", "detect").metric == "mAP_50"



def test_mse_quantization_retries_without_moving_threshold_or_replacing_on_failure(tmp_path, monkeypatch):
    from PIL import Image
    from export import quantize_dense
    from export.export_onnx import export_to_onnx

    class Reconstruction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.op = torch.nn.Conv2d(1, 4, 1)
            self.head = torch.nn.Conv2d(4, 1, 1)

        def forward(self, x):
            return torch.sigmoid(self.head(torch.relu(self.op(x))))

    source = tmp_path / "reconstruction.onnx"
    export_to_onnx(Reconstruction().eval(), torch.randn(1, 1, 16, 16), source, task="anomaly")
    config = {"schema_version": 9, "task": "anomaly", "backend": "custom", "cpp_supported": True,
              "input_name": "input_image", "input_channels": 1, "num_classes": 1,
              "input_height": 16, "input_width": 16, "model_path": source.name,
              "normalize_mean": [.45], "normalize_std": [.2], "preprocessing": {},
              "postprocessing": {"threshold": .25, "score": "reconstruction_mse_mean",
                                 "comparator": ">=", "map": "per_pixel_channel_mse"}}
    path = source.with_suffix(".json")
    path.write_text(json.dumps(config))
    images = tmp_path / "calibration"
    images.mkdir()
    Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(images / "test.png")
    compare = quantize_dense.compare_sessions
    calls = []

    def forced_change(*args, **kwargs):
        result = compare(*args, **kwargs)
        calls.append(result["images"])
        result["per_image"][0]["decision_equal"] = len(calls) == 2
        return result

    monkeypatch.setattr(quantize_dense, "compare_sessions", forced_change)
    output = quantize_dense.quantize_dense(path, images)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["postprocessing"] == config["postprocessing"]
    assert calls == [1, 1] and result["export"]["quantization"]["mixed_fp32"]
    before = [p.read_bytes() for p in (output, output.with_suffix(".onnx"))]
    with pytest.raises(ValueError, match="이상 판정"):
        quantize_dense.quantize_dense(path, images)
    assert before == [p.read_bytes() for p in (output, output.with_suffix(".onnx"))]
