"""Simultaneously run ONNX Runtime classification and OpenVINO segmentation on BW8 ROIs."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("DEEPSTUDIO_PARALLEL_EXAMPLE")


@pytest.mark.skipif(not BINARY, reason="Set DEEPSTUDIO_PARALLEL_EXAMPLE to the native OpenMP test")
@pytest.mark.parametrize("tiled,workers", [(False, 2), (True, 8)])
def test_shared_models_parallel(tiled, workers, tmp_path):
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 32, 32])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2, 32, 32])
    nodes = [helper.make_node("Neg", ["image"], ["negative"]),
             helper.make_node("Concat", ["negative", "image"], ["scores"], axis=1)]
    graph = helper.make_graph(nodes, "bw8", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
              tmp_path / "mask.onnx")
    prep = dict(resize_implementation="opencv_linear_exact_v1", antialias=False,
                interpolation="INTER_LINEAR_EXACT", color_order="GRAY")
    if tiled:
        prep["tiling"] = dict(tile=32, overlap=8, scale=1., blend="center_weighted_softmax")
    config = dict(schema_version=8 if tiled else 5, cpp_supported=True, backend="builtin", task="segment",
                  num_classes=2, input_width=32, input_height=32, input_channels=1, model_path="mask.onnx",
                  input_name="image", output_name="scores", normalize_mean=[.5], normalize_std=[1],
                  preprocessing=prep)
    manifest = tmp_path / "seg.json"
    manifest.write_text(json.dumps(config), encoding="utf-8")
    subprocess.run([BINARY, ROOT / "example/assets/test.json", manifest], check=True, timeout=90,
                   env={**os.environ, "OMP_NUM_THREADS": str(workers), "OMP_DYNAMIC": "FALSE"})
