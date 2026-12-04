"""Exercise the argument-free, header-only consumer via its public executable."""
import json
import os
from pathlib import Path
import shutil
import subprocess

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

    def run(ids, *, expect_error=None, config_override=None, encrypted=False):
        (models / "model.json").write_text(json.dumps(config_override or config), encoding="utf-8")
        if encrypted:
            from export.model_crypto import create_key, encrypt_config
            key = create_key(root / "model.key").read_bytes()
            encrypt_config(models / "model.json", models / "model.dvsenc", key)
            (models / "model.json").unlink()
            (models / "분할.onnx").unlink()
        rgb = np.eye(3, dtype=np.uint8)[ids] * 255
        Image.fromarray(rgb).save(root / "image.png")
        proc = subprocess.run([str(exe)], cwd=tmp_path, capture_output=True, timeout=90)
        if expect_error:
            assert proc.returncode and expect_error.encode() in proc.stderr, proc.stderr
            return
        assert proc.returncode == 0, proc.stderr
        assert (root / "overlay.png").exists()
        return np.asarray(Image.open(root / "mask_ids.png"))

    return config, run


def test_native_mask_and_input_name(demo):
    config, run = demo
    ids = np.zeros((32, 32), np.uint8)
    ids[1:5] = 1
    ids[7:10, 9:12] = 2
    np.testing.assert_array_equal(run(ids), ids)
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
    np.testing.assert_array_equal(run(ids, encrypted=encrypted), expected)


def test_whole_padded_area(demo):
    config, run = demo
    config["preprocessing"]["whole_image"] = dict(region=[48, 40], scaled=[24, 20],
        input=[32, 32], interpolation="INTER_AREA", pad="zero_after_normalize")
    ids = np.zeros((40, 48), np.uint8)
    ids[2:18, 6:42] = 2
    np.testing.assert_array_equal(run(ids), ids)
