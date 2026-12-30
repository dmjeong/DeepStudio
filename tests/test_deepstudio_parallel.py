"""Run classification and both segmentation runtimes in parallel on BW8 ROIs."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("DEEPSTUDIO_PARALLEL_EXAMPLE")


def write_segmenter(manifest, *, tiled=False, invert=False, whole=False):
    import onnx
    from onnx import TensorProto, helper

    width = 64 if whole else 32
    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 32, width])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2, 32, width])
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
    if whole:
        prep["whole_image"] = dict(region=[64, 48], scaled=[32, 24], input=[32, width],
                                   interpolation="INTER_AREA", pad="zero_after_normalize")
    config = dict(schema_version=8 if tiled else 5, cpp_supported=True, backend="builtin", task="segment",
                  num_classes=2, input_width=width, input_height=32, input_channels=1,
                  model_path=manifest.with_suffix(".onnx").name, input_name="image", output_name="scores",
                  normalize_mean=[.5], normalize_std=[1],
                  preprocessing=prep)
    manifest.write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.skipif(not BINARY, reason="Set DEEPSTUDIO_PARALLEL_EXAMPLE to the native OpenMP test")
@pytest.mark.parametrize("tiled,whole,workers", [(False, False, 2), (True, False, 8), (False, True, 2)])
@pytest.mark.parametrize("runtime", ["openvino", "onnxruntime"])
def test_shared_models_parallel(runtime, tiled, whole, workers, tmp_path):
    manifest = tmp_path / "seg.json"
    write_segmenter(manifest, tiled=tiled, whole=whole)
    subprocess.run([BINARY, ROOT / "example/assets/test.json", manifest, runtime], check=True, timeout=90,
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
    # Compile and run all four tasks through the public header. Use explicit names and
    # real ONNX operators so swapped outputs, score ordering and missing encryption fail.
    import numpy as np
    from onnx import numpy_helper
    base = json.loads(manifest.read_text("utf-8"))
    base["normalize_mean"] = [0.]
    source = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 32, 32])
    def add_model(name, nodes, outputs, initializers, changes):
        graph = helper.make_graph(nodes, name, [source], [
            helper.make_tensor_value_info(label, TensorProto.FLOAT, shape) for label, shape in outputs],
            [numpy_helper.from_array(np.asarray(value, dtype=np.float32), label) for label, value in initializers])
        path = plain / f"{name}_261126_16H.onnx"
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
        names = [label for label, _ in outputs]
        cfg = dict(base, **{"model_path": path.name, "output_names": names, "output_name": names[0], **changes})
        path.with_suffix(".json").write_text(json.dumps(cfg), encoding="utf-8")
        encrypt_config(path.with_suffix(".json"), models / path.with_suffix(".dvsenc").name, key)

    boxes = [[[.25,.25,.25,.25], [.7,.7,.5,.5], [.1,.8,.1,.1]]]
    logits = [[[3.,-2.], [-2.,3.], [4.,-2.]]]
    add_model("objects", [helper.make_node("Identity", ["boxes_in"], ["boxes"]),
                          helper.make_node("ReduceMean", ["image"], ["avg"], axes=[0,1,2,3], keepdims=0),
                          helper.make_node("Add", ["logits_in","avg"], ["logits"])],
              [("boxes",[1,3,4]),("logits",[1,3,2])], [("boxes_in",boxes),("logits_in",logits)],
              {"task":"detect","backend":"redetr_v4","class_names":["crack","FM"],
               "postprocessing":{"confidence_threshold":.5,"box_format":"normalized_cxcywh"}})
    add_model("distance", [helper.make_node("ReduceMax", ["image"], ["score"], axes=[1,2,3], keepdims=0),
                           helper.make_node("Identity", ["image"], ["map"])],
              [("score",[1]),("map",[1,1,32,32])], [],
              {"task":"anomaly","backend":"patchcore","num_classes":1,"class_names":[],
               "preprocessing":dict(base["preprocessing"],implementation="opencv_full_range_v2",
                                    value_range="uint8_0_255_or_uint16_0_65535"),"postprocessing":{"threshold":.7}})
    patches = dict(version=1, task="classify", size=32, overlap=8, scale=1.,
                   batch=1, aggregation="max_logits", evaluation_unit="image")
    add_model("patchcls", [helper.make_node("ReduceMax", ["image"], ["peak"], axes=[2,3], keepdims=0),
                           helper.make_node("Neg", ["peak"], ["neg"]),
                           helper.make_node("Concat", ["neg","peak"], ["out"], axis=1)], [("out",[1,2])], [],
              {"task":"classify","backend":"custom","schema_version":7,"patches":patches,"class_names":["dark","bright"]})
    def variant(source, name, **changes):
        doc = json.loads((plain / f"{source}_261126_16H.json").read_text("utf-8"))
        doc.update(changes)
        path = plain / f"{name}_261126_16H.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        encrypt_config(path, models / path.with_suffix(".dvsenc").name, key)

    variant("objects", "queries", backend="libreyolo_dfine", schema_version=7, output_name="logits",
            output_names=["logits","boxes"], postprocessing={
                "box_format":"normalized_cxcywh","objectness":"none","selection":"query_class_topk",
                "class_scores":"sigmoid","class_aware_nms":False,"confidence_threshold":.5})
    variant("distance", "tiled", backend="dinomaly", schema_version=8,
            preprocessing=dict(base["preprocessing"],tiling=dict(tile=32,overlap=8,scale=1.,
                               blend="center_weighted_map")),
            postprocessing={"score":"dinomaly_cosine_map_max_v1","threshold":.7})
    yolo = [[[2],[4],[14],[16],[.75],[.125]]]
    add_model("pixels", [helper.make_node("ReduceMean", ["image"], ["avg"], axes=[0,1,2,3], keepdims=0),
                         helper.make_node("Mul", ["avg","epsilon"], ["delta"]),
                         helper.make_node("Add", ["pred","delta"], ["out"])],
              [("out",[1,6,1])], [("epsilon",.0001),("pred",yolo)],
              {"task":"detect","backend":"libreyolo_yolo9","schema_version":7,"class_names":["crack","FM"],
               "preprocessing":dict(base["preprocessing"],resize_mode="letterbox_top_left"),
               "postprocessing":{"confidence_threshold":.5,"box_format":"pixel_xyxy","class_scores":"probabilities"}})
    write_prompt_package(plain, models / "prompt_261126_16H.dvsenc", key)
    subprocess.run([os.environ["SEVISION_RELOAD_EXAMPLE"]], cwd=tmp_path, check=True, timeout=90,
                   env={**os.environ, "OMP_DYNAMIC": "FALSE"})

def write_prompt_package(directory, target, key):
    from onnx import TensorProto as tp, helper as h, save
    from export.model_crypto import encrypt_config

    def graph_file(name, nodes, inputs, outputs):
        proto = h.make_graph(nodes, name, [h.make_tensor_value_info(*v) for v in inputs],
                             [h.make_tensor_value_info(*v) for v in outputs])
        path = directory / (name + ".onnx")
        save(h.make_model(proto, opset_imports=[h.make_opsetid("", 13)], ir_version=8), path)
        return path.name

    spatial = [1, 1, 32, 32]
    encoder = graph_file("enc", [h.make_node("ReduceMean", ["image"], ["image_embeddings"], axes=[1], keepdims=1)],
                         [("image", tp.FLOAT, [1, 3, 32, 32])], [("image_embeddings",tp.FLOAT,spatial)])
    inputs = [("image_embeddings",tp.FLOAT,spatial), ("coords",tp.FLOAT,[1,"points",2]),
              ("labels",tp.INT64,[1,"points"]), ("mask_input",tp.FLOAT,spatial),
              ("has_mask_input",tp.FLOAT,[1]), ("orig_im_size",tp.FLOAT,[2])]
    # Keep every declared input live. Coordinates, int64 labels and image size must
    # all be valid to produce a mask whose quality passes the threshold.
    nodes = [h.make_node("Cast",["labels"],["float_labels"],to=tp.FLOAT),
             h.make_node("Add",["image_embeddings","mask_input"],["low_res_mask_logits"])]
    scalars = []
    for name in ("coords","float_labels","has_mask_input","orig_im_size"):
        scalars.append(name+"_sum")
        nodes.append(h.make_node("ReduceSum",[name],[scalars[-1]],keepdims=0))
    nodes.extend([h.make_node("Sum",scalars,["quality_scalar"]),
                  h.make_node("Constant",[],["axes"],value=h.make_tensor("axes",tp.INT64,[2],[0,1])),
                  h.make_node("Unsqueeze",["quality_scalar","axes"],["iou_predictions"])])
    outputs = ["low_res_mask_logits","iou_predictions"]
    decoder = graph_file("dec",nodes,inputs,[(outputs[0],tp.FLOAT,spatial),(outputs[1],tp.FLOAT,[1,1])])
    ports = {v[0]:v[0] for v in inputs if v[0] not in ("coords","labels")}
    ports.update(point_coords="coords",point_labels="labels")
    doc = dict(schema_version=5, task="segment", backend="sam2", cpp_supported=True, num_classes=1,
               input_name="image", output_name=outputs[0], model_path=encoder, input_channels=3,
               input_width=32,input_height=32,normalize_mean=[.5]*3,normalize_std=[1.]*3,
               preprocessing=dict(resize_implementation="opencv_linear_exact_v1",interpolation="INTER_LINEAR_EXACT",
                                  color_order="RGB",antialias=False),
               contracts=dict(prompt_coordinate_space="resized_input",mask_size=[32,32],
                              automatic_mask={"mode":"positive_point_grid_union","max_grid":32},graphs={
                                  "encoder":{"file":encoder,"inputs":{"image":"image"},"outputs":["image_embeddings"]},
                                  "decoder":{"file":decoder,"inputs":ports,"outputs":outputs}}))
    manifest = directory/"prompt.json"
    manifest.write_text(json.dumps(doc),encoding="utf-8")
    encrypt_config(manifest,target,key)
