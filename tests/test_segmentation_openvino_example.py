"""Exercise the argument-free, header-only consumer via its public executable."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

BINARY = os.environ.get("SEGMENTATION_EXAMPLE")
pytestmark = pytest.mark.skipif(not BINARY, reason="Set SEGMENTATION_EXAMPLE to the built executable")


@pytest.fixture
def demo(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    root = tmp_path / "검사 예제"
    models = root / "model"
    models.mkdir(parents=True)
    binary = Path(BINARY).resolve()
    exe = Path(shutil.copy2(binary, root))
    if os.name == "nt":
        # Exercise app-local plugin loading when the executable is copied.
        for lib in binary.parent.glob("*.dll"):
            shutil.copy2(lib, root)
    shape = ["N", 3, 32, 32]
    graph = helper.make_graph([helper.make_node("Identity", ["rgb"], ["scores"])], "rgb-mask",
                              [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("scores", TensorProto.FLOAT, shape)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, models / "분할.onnx")
    config = dict(schema_version=5, cpp_supported=True, backend="builtin", task="segment", num_classes=3,
                  model_path="분할.onnx", input_name="rgb", output_name="scores",
                  input_width=32, input_height=32, input_channels=3,
                  normalize_mean=[0]*3, normalize_std=[1]*3,
                  preprocessing=dict(resize_implementation="opencv_linear_exact_v1", antialias=False,
                                     interpolation="INTER_LINEAR_EXACT", color_order="RGB"))
    (root / "device.txt").write_text("CPU\n")

    def run(ids, *, expect_error=None, config_override=None, encrypted=False, rgb=None, expected_lines=()):
        (models / "model.json").write_text(json.dumps(config_override or config), encoding="utf-8")
        if encrypted:
            from export.model_crypto import create_key, encrypt_config
            key = create_key(root / "model.key").read_bytes()
            encrypt_config(models / "model.json", models / "model.dvsenc", key)
            (models / "model.json").unlink()
            (models / "분할.onnx").unlink()
        if rgb is None:
            rgb = np.eye(3, dtype=np.uint8)[ids] * 255
        Image.fromarray(rgb).save(root / "image.png")
        proc = subprocess.run([str(exe)], cwd=tmp_path, capture_output=True, timeout=90)
        if expect_error:
            assert proc.returncode and expect_error.encode() in proc.stderr, proc.stderr
            return
        assert proc.returncode == 0, proc.stderr
        for line in expected_lines:
            assert line.encode() in proc.stdout.splitlines(), proc.stdout
        assert (root / "overlay.png").exists()
        return np.asarray(Image.open(root / "mask_ids.png"))

    return config, run


def test_native_mask_and_input_name(demo):
    config, run = demo
    ids = np.zeros((32, 32), np.uint8)
    ids[1:5] = 1
    ids[7:10, 9:12] = 2
    np.testing.assert_array_equal(run(ids, expected_lines=[
        "decision=NG class_id=1 class_name=Class 1 confidence=0.5761 defects=2",
    ]), ids)
    config["preprocessing"]["original_size_region"] = [32, 32]
    run(ids[:-1], expect_error="ROI dimensions")
    config["input_name"] = "not_in_graph"
    run(ids, expect_error="OpenVINO")


@pytest.mark.parametrize("encrypted", [False, True])
def test_overlapping_tiles_restore_crop_and_apply_rules(demo, encrypted):
    config, run = demo
    config["schema_version"] = 8
    config["preprocessing"].update(center_crop={"width": 54, "height": 32},
        tiling={"tile": 32, "overlap": 8, "scale": 1., "blend": "center_weighted_softmax"})
    config["postprocessing"] = {"defect_rules": {"min_area": 2, "classes": [{"class_id": 2, "min_score": .9}]}}
    ids = np.zeros((40, 64), np.uint8)
    ids[7:12, 21:46] = 1  # crosses the seam
    ids[15, 14] = 1
    ids[16:19, 12:27] = 2
    ids[:, 0:2] = 1
    expected = np.zeros_like(ids)
    expected[7:12, 21:46] = 1
    np.testing.assert_array_equal(run(ids, encrypted=encrypted, expected_lines=[
        "decision=NG class_id=1 class_name=Class 1 confidence=0.5761 defects=1",
        "defect class_id=1 class_name=Class 1 area=125 confidence=0.5761",
    ]), expected)


def test_roi_verdict_uses_strongest_accepted_component(demo):
    config, run = demo
    config["class_names"] = ["clean", "surface crack", "tray damage"]
    ids = np.zeros((32, 32), np.uint8)
    ids[1:3, 2:4] = 1
    ids[3, 4] = 1  # Diagonally connected to the first four pixels.
    ids[15, 9:11] = 2
    ids[30, 25] = 1  # A second component of class 1.
    rgb = np.eye(3, dtype=np.uint8)[ids] * 255
    rgb[3, 4, 1] = 128
    rgb[30, 25, 1] = 64
    def softmax(v):
        return np.exp(v / 255.) / (np.exp(v / 255.) + 2)

    mean = (4 * softmax(255) + softmax(128)) / 5
    np.testing.assert_array_equal(run(ids, rgb=rgb, expected_lines=[
        "decision=NG class_id=2 class_name=tray damage confidence=0.5761 defects=3",
        f"defect class_id=1 class_name=surface crack area=5 confidence={mean:.4f}",
        "defect class_id=2 class_name=tray damage area=2 confidence=0.5761",
        f"defect class_id=1 class_name=surface crack area=1 confidence={softmax(64):.4f}",
    ]), ids)
    config["postprocessing"] = {"defect_rules": {"min_area": 6}}
    ok = ["decision=OK class_id=0 class_name=clean confidence=0 defects=0"]
    np.testing.assert_array_equal(run(ids, rgb=rgb, expected_lines=ok), np.zeros_like(ids))
    np.testing.assert_array_equal(run(np.zeros_like(ids), expected_lines=ok), np.zeros_like(ids))


def test_whole_padded_area(demo):
    config, run = demo
    config["preprocessing"]["whole_image"] = dict(region=[48, 40], scaled=[24, 20],
        input=[32, 32], interpolation="INTER_AREA", pad="zero_after_normalize")
    ids = np.zeros((40, 48), np.uint8)
    ids[2:18, 6:42] = 2
    np.testing.assert_array_equal(run(ids), ids)


def test_compare_exact_encrypted_package(demo, tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("openvino")
    config, run = demo
    config["schema_version"] = 8
    config["preprocessing"]["tiling"] = {
        "tile": 32, "overlap": 8, "scale": 1.0, "blend": "center_weighted_softmax",
    }
    pixels = np.full((64, 64), 128, dtype=np.uint8)
    run(pixels, rgb=pixels, encrypted=True)

    root = tmp_path / "검사 예제"
    tool = Path(__file__).resolve().parents[1] / "tools/seg_deploy_probe.py"
    process = subprocess.run(
        [sys.executable, str(tool), "--package", str(root / "model/model.dvsenc"),
         "--key", str(root / "model.key"), "--image", str(root / "image.png"),
         "--cpp-exe", str(Path(BINARY).resolve())],
        capture_output=True, check=True, timeout=60,
    )
    result = json.loads(process.stdout)
    assert result["image_wh"] == [64, 64]
    assert result["export_path"]["model_calls_per_image"] == 9
    assert result["export_path"]["model_p50_ms"] >= 0
    assert result["standalone_cpp"]["model_ms"] > 0
    assert result["standalone_cpp"]["model_calls"] == result["export_path"]["model_calls_per_image"]
    assert result["standalone_cpp"]["roi"] == "64x64"
    assert result["standalone_cpp"]["input"] == "32x32"
    assert 1 <= result["export_path"]["effective_threads"] <= 4
    assert result["standalone_cpp"]["effective_threads"] == result["export_path"]["effective_threads"]
    assert result["standalone_cpp"]["effective_streams"] == result["export_path"]["effective_streams"] == 1
    assert "requested_threads=4 requests=1" in result["standalone_cpp"]["runtime"]
    assert "ov_build=unavailable" not in result["standalone_cpp"]["runtime"]
    assert not (root / "model/model.json").exists()
    assert not any((root / "model").glob("*.onnx"))
