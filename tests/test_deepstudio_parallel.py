"""Simultaneously run ONNX Runtime classification and OpenVINO segmentation on BW8 ROIs."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("DEEPSTUDIO_PARALLEL_EXAMPLE")


def write_segmenter(manifest, *, tiled=False, invert=False):
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 32, 32])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2, 32, 32])
    nodes = [helper.make_node("Neg", ["image"], ["negative"]),
             helper.make_node("Concat", ["image", "negative"] if invert else ["negative", "image"],
                              ["scores"], axis=1)]
    graph = helper.make_graph(nodes, "bw8", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
              manifest.with_suffix(".onnx"))
    prep = dict(resize_implementation="opencv_linear_exact_v1", antialias=False,
                interpolation="INTER_LINEAR_EXACT", color_order="GRAY")
    if tiled:
        prep["tiling"] = dict(tile=32, overlap=8, scale=1., blend="center_weighted_softmax")
    config = dict(schema_version=8 if tiled else 5, cpp_supported=True, backend="builtin", task="segment",
                  num_classes=2, input_width=32, input_height=32, input_channels=1,
                  model_path=manifest.with_suffix(".onnx").name, input_name="image", output_name="scores",
                  normalize_mean=[.5], normalize_std=[1],
                  preprocessing=prep)
    manifest.write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.skipif(not BINARY, reason="Set DEEPSTUDIO_PARALLEL_EXAMPLE to the native OpenMP test")
@pytest.mark.parametrize("tiled,workers", [(False, 2), (True, 8)])
def test_shared_models_parallel(tiled, workers, tmp_path):
    manifest = tmp_path / "seg.json"
    write_segmenter(manifest, tiled=tiled)
    subprocess.run([BINARY, ROOT / "example/assets/test.json", manifest], check=True, timeout=90,
                   env={**os.environ, "OMP_NUM_THREADS": str(workers), "OMP_DYNAMIC": "FALSE"})


@pytest.mark.skipif(not os.environ.get("SEVISION_RELOAD_EXAMPLE"), reason="Build the native sevision_reload test")
def test_sevision_csv_reload(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    models = tmp_path / "models"
    models.mkdir()
    assets = ROOT / "example/assets"
    shutil.copyfile(ROOT / "sample_data/models.csv", tmp_path / "models.csv")
    shutil.copyfile(assets / "example-only.key", tmp_path / "example-only.key")
    for hour, filename in [(16, "model.dvsenc"), (17, "v2.dvsenc")]:
        shutil.copyfile(assets / "reload" / filename, models / f"sevision_ai_261126_{hour}H.dvsenc")
    from export.model_crypto import encrypt_config, read_key

    plain = tmp_path / "plain"
    plain.mkdir()
    key = read_key(tmp_path / "example-only.key")
    (tmp_path / "wrong.key").write_bytes(bytes(b ^ 1 for b in key))
    for hour in (16, 17, 18):
        manifest = plain / f"sevision_seg_261126_{hour}H.json"
        write_segmenter(manifest, invert=(hour == 17))
        package = models / manifest.with_suffix(".dvsenc").name
        encrypt_config(manifest, package, key)
    # Third revision exercises authentication, then warmup, then a successful retry at the same path.
    package.rename(models / "repaired.dvsenc")
    damaged = bytearray((models / "repaired.dvsenc").read_bytes())
    damaged[-1] ^= 1
    package.write_bytes(damaged)
    graph = manifest.with_suffix(".onnx")
    nonfinite = onnx.load(graph)
    nonfinite.graph.node[0].CopyFrom(helper.make_node("Mul", ["image", "nan"], ["negative"]))
    nonfinite.graph.initializer.append(helper.make_tensor("nan", TensorProto.FLOAT, [], [float("nan")]))
    onnx.checker.check_model(nonfinite)
    onnx.save(nonfinite, graph)
    encrypt_config(manifest, models / "nonfinite.dvsenc", key)
    subprocess.run([os.environ["SEVISION_RELOAD_EXAMPLE"]], cwd=tmp_path, check=True, timeout=90,
                   env={**os.environ, "OMP_DYNAMIC": "FALSE"})
