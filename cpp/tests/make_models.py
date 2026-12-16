"""네트워크 다운로드 없이 C++ 규약 테스트용 작은 ONNX 그래프 생성."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
inputs = [helper.make_tensor_value_info("input_image", TensorProto.FLOAT, [1, 1, 2, 3])]
for task in ("classify", "segment"):
    if task == "classify":
        nodes = [helper.make_node("ReduceMean", ["input_image"], ["mean"], axes=[2, 3], keepdims=0),
                 helper.make_node("Neg", ["mean"], ["negative"]),
                 helper.make_node("Concat", ["mean", "negative"], ["class_logits"], axis=1)]
        output = helper.make_tensor_value_info("class_logits", TensorProto.FLOAT, [1, 2])
    else:
        nodes = [helper.make_node("Neg", ["input_image"], ["negative"]),
                 helper.make_node("Concat", ["input_image", "negative"], ["seg_mask"], axis=1)]
        output = helper.make_tensor_value_info("seg_mask", TensorProto.FLOAT, [1, 2, 2, 3])
    model = helper.make_model(helper.make_graph(nodes, task, inputs, [output]),
                              opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    model_name = f"{task}.onnx"
    onnx.save(model, root / model_name)
    config = {"schema_version": 5, "backend": "custom", "model_path": model_name,
              "task": task, "num_classes": 2, "input_channels": 1,
              "input_height": 2, "input_width": 3,
              "input_name": "input_image", "output_name": output.name,
              "normalize_mean": [0.449], "normalize_std": [0.226],
              "class_names": ['OK "quoted"', 'NG'],
              "preprocessing": {"resize_implementation": "opencv_linear_exact_v1", "resize": "bilinear",
                                "interpolation": "INTER_LINEAR_EXACT", "antialias": False,
                                "layout": "NCHW", "value_scale": 255., "color_order": "GRAY"},
              "cpp_supported": True}
    (root / f"{task}.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    if task == "classify":
        builtin_config = dict(config)
        builtin_config["backend"] = "builtin"
        (root / "builtin.json").write_text(json.dumps(builtin_config, ensure_ascii=False), encoding="utf-8")

# Exercise the same FP32 SDK buffers with an FP16 internal convolution.
half_nodes = [
    helper.make_node("Cast", ["input_image"], ["pixels16"], to=TensorProto.FLOAT16),
    helper.make_node("Conv", ["pixels16", "weights16"], ["logits16"], kernel_shape=[1, 1]),
    helper.make_node("Cast", ["logits16"], ["seg_mask"], to=TensorProto.FLOAT),
]
weights16 = helper.make_tensor("weights16", TensorProto.FLOAT16, [2, 1, 1, 1], [1., -1.])
half_output = helper.make_tensor_value_info("seg_mask", TensorProto.FLOAT, [1, 2, 2, 3])
half_graph = helper.make_graph(half_nodes, "segment_fp16", inputs, [half_output], [weights16])
half_model = helper.make_model(half_graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(half_model)
onnx.save(half_model, root / "segment_fp16.onnx")
half_config = json.loads((root / "segment.json").read_text(encoding="utf-8"))
half_config.update(model_path="segment_fp16.onnx", verification="fp16_compared",
                   export={"precision": "float16", "io_precision": "float32"})
(root / "segment_fp16.json").write_text(json.dumps(half_config), encoding="utf-8")

# Generic detection contract: one normalized cx/xy box, objectness and two
# class logits.  It exercises C++ sigmoid decoding and class-aware NMS without
# downloading a model.
detect_values = helper.make_tensor("detections", TensorProto.FLOAT, [1, 1, 7],
                                   [0.5, 0.5, 0.5, 0.5, 10.0, 10.0, -10.0])
detect_node = helper.make_node("Constant", [], ["detections"], value=detect_values)
detect_output = helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 1, 7])
detect_model = helper.make_model(helper.make_graph([detect_node], "detect", inputs, [detect_output]),
                                 opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(detect_model)
onnx.save(detect_model, root / "detect.onnx")
detect_config = json.loads((root / "classify.json").read_text(encoding="utf-8"))
detect_config.update({"model_path": "detect.onnx", "task": "detect", "num_classes": 2,
                      "output_name": "detections", "class_names": ["box", "other"],
                      "postprocessing": {"box_format": "normalized_cxcywh", "objectness": "sigmoid",
                                         "class_scores": "sigmoid", "confidence_threshold": 0.25,
                                         "iou_threshold": 0.5, "max_detections": 10}})
(root / "detect.json").write_text(json.dumps(detect_config, ensure_ascii=False), encoding="utf-8")

# Re-DETR v4 two-output contract: normalized cx/xy boxes and class logits.
# Keeping this graph constant makes the native contract test deterministic and
# avoids bundling model weights or a third-party checkpoint.
redetr_boxes = helper.make_tensor("pred_boxes_value", TensorProto.FLOAT, [1, 1, 4],
                                  [0.5, 0.5, 0.5, 0.5])
redetr_logits = helper.make_tensor("pred_logits_value", TensorProto.FLOAT, [1, 1, 2],
                                   [10.0, -10.0])
redetr_nodes = [helper.make_node("Constant", [], ["pred_boxes"], value=redetr_boxes),
                helper.make_node("Constant", [], ["pred_logits"], value=redetr_logits)]
redetr_outputs = [helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, [1, 1, 4]),
                  helper.make_tensor_value_info("pred_logits", TensorProto.FLOAT, [1, 1, 2])]
redetr_model = helper.make_model(helper.make_graph(redetr_nodes, "redetr_v4", inputs, redetr_outputs),
                                 opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(redetr_model)
onnx.save(redetr_model, root / "redetr.onnx")
redetr_config = dict(detect_config)
redetr_config.update({"backend": "redetr_v4", "model_path": "redetr.onnx",
                      "output_name": "pred_boxes", "output_names": ["pred_boxes", "pred_logits"],
                      "postprocessing": {"box_format": "normalized_cxcywh", "objectness": "none",
                                         "class_scores": "sigmoid", "confidence_threshold": 0.25,
                                         "iou_threshold": 0.5, "max_detections": 10}})
(root / "redetr.json").write_text(json.dumps(redetr_config, ensure_ascii=False), encoding="utf-8")
redetr_softmax_config = json.loads(json.dumps(redetr_config))
redetr_softmax_config["postprocessing"]["class_scores"] = "softmax"
(root / "redetr_softmax.json").write_text(json.dumps(redetr_softmax_config, ensure_ascii=False), encoding="utf-8")

# Output validation must still inspect every element after caching the tensor
# length. Exercise real runtime outputs, including the last element/last class.
for bad_name, bad_value in (("nan", float("nan")), ("posinf", float("inf")), ("neginf", -float("inf"))):
    for position in (0, 6, 11):
        name = f"segment_{bad_name}_{position}"
        values = [0.25] * 12
        values[position] = bad_value
        output = helper.make_tensor_value_info("seg_mask", TensorProto.FLOAT, [1, 2, 2, 3])
        node = helper.make_node("Constant", [], ["seg_mask"], value=helper.make_tensor(
            "bad_output", TensorProto.FLOAT, [1, 2, 2, 3], values))
        model = helper.make_model(helper.make_graph([node], name, inputs, [output]),
                                  opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, root / f"{name}.onnx")
        config = json.loads((root / "segment.json").read_text(encoding="utf-8"))
        config["model_path"] = f"{name}.onnx"
        (root / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")
    for field in ("boxes", "scores"):
        name = f"redetr_{field}_{bad_name}"
        boxes, scores = [0.5, 0.5, 0.5, 0.5], [10.0, -10.0]
        (boxes if field == "boxes" else scores)[-1] = bad_value
        nodes = [helper.make_node("Constant", [], ["pred_boxes"], value=helper.make_tensor(
            "boxes", TensorProto.FLOAT, [1, 1, 4], boxes)),
            helper.make_node("Constant", [], ["pred_logits"], value=helper.make_tensor(
                "scores", TensorProto.FLOAT, [1, 1, 2], scores))]
        model = helper.make_model(helper.make_graph(nodes, name, inputs, redetr_outputs),
                                  opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, root / f"{name}.onnx")
        config = dict(redetr_config, model_path=f"{name}.onnx")
        (root / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")

# Minimal SAM2-style encoder/decoder graphs. They keep both high-resolution
# feature outputs and every prompt input in the graph contract while returning
# deterministic masks/scores, so the C++/C ABI path is exercised without weights.
sam_input = helper.make_tensor_value_info("input_image", TensorProto.FLOAT, [1, 3, 2, 3])
sam_embedding = helper.make_tensor_value_info("image_embeddings", TensorProto.FLOAT, [1, 1, 1, 1])
sam_feature0 = helper.make_tensor_value_info("image_features_0", TensorProto.FLOAT, [1, 3, 2, 3])
sam_feature1 = helper.make_tensor_value_info("image_features_1", TensorProto.FLOAT, [1, 1, 1, 1])
sam_encoder = helper.make_model(
    helper.make_graph([
        helper.make_node("ReduceMean", ["input_image"], ["image_embeddings"],
                         axes=[1, 2, 3], keepdims=1),
        helper.make_node("Identity", ["input_image"], ["image_features_0"]),
        helper.make_node("ReduceMean", ["input_image"], ["image_features_1"],
                         axes=[1, 2, 3], keepdims=1),
    ], "sam2_encoder", [sam_input], [sam_embedding, sam_feature0, sam_feature1]),
    opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(sam_encoder)
onnx.save(sam_encoder, root / "sam2_encoder.onnx")
decoder_inputs = [
    helper.make_tensor_value_info("image_embeddings", TensorProto.FLOAT, [1, 1, 1, 1]),
    helper.make_tensor_value_info("image_features_0", TensorProto.FLOAT, [1, 3, 2, 3]),
    helper.make_tensor_value_info("image_features_1", TensorProto.FLOAT, [1, 1, 1, 1]),
    helper.make_tensor_value_info("point_coords", TensorProto.FLOAT, [1, "points", 2]),
    helper.make_tensor_value_info("point_labels", TensorProto.INT64, [1, "points"]),
    helper.make_tensor_value_info("mask_input", TensorProto.FLOAT, [1, 1, 2, 2]),
    helper.make_tensor_value_info("has_mask_input", TensorProto.FLOAT, [1]),
    helper.make_tensor_value_info("orig_im_size", TensorProto.FLOAT, [2]),
]
sam_logits_value = helper.make_tensor("sam_logits_value", TensorProto.FLOAT, [1, 2, 2, 2],
                                      [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
sam_scores_value = helper.make_tensor("sam_scores_value", TensorProto.FLOAT, [1, 2], [0.1, 0.9])
sam_decoder_nodes = [helper.make_node("Constant", [], ["base_mask_logits"], value=sam_logits_value),
                     helper.make_node("Constant", [], ["iou_predictions"], value=sam_scores_value)]
sam_bias_terms = []
for index, input_info in enumerate(decoder_inputs):
    input_name = input_info.name
    reduction_input = input_name
    if input_name == "point_labels":
        reduction_input = "point_labels_float"
        sam_decoder_nodes.append(helper.make_node(
            "Cast", [input_name], [reduction_input], to=TensorProto.FLOAT))
    rank = len(input_info.type.tensor_type.shape.dim)
    reduced_name = f"sam_input_mean_{index}"
    scaled_name = f"sam_input_scaled_{index}"
    scale_name = f"sam_input_scale_{index}"
    sam_decoder_nodes.extend([
        helper.make_node("ReduceMean", [reduction_input], [reduced_name],
                         axes=list(range(rank)), keepdims=0),
        helper.make_node("Constant", [], [scale_name], value=helper.make_tensor(
            scale_name + "_value", TensorProto.FLOAT, [], [1e-8])),
        helper.make_node("Mul", [reduced_name, scale_name], [scaled_name]),
    ])
    if sam_bias_terms:
        combined_name = f"sam_input_bias_{index}"
        sam_decoder_nodes.append(helper.make_node(
            "Add", [sam_bias_terms[-1], scaled_name], [combined_name]))
        sam_bias_terms.append(combined_name)
    else:
        sam_bias_terms.append(scaled_name)
sam_decoder_nodes.append(helper.make_node(
    "Add", ["base_mask_logits", sam_bias_terms[-1]], ["low_res_mask_logits"]))
sam_decoder = helper.make_model(
    helper.make_graph(sam_decoder_nodes, "sam2_decoder", decoder_inputs,
       [helper.make_tensor_value_info("low_res_mask_logits", TensorProto.FLOAT, [1, 2, 2, 2]),
        helper.make_tensor_value_info("iou_predictions", TensorProto.FLOAT, [1, 2])]),
    opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(sam_decoder)
onnx.save(sam_decoder, root / "sam2_decoder.onnx")
sam_config = {
    "schema_version": 5, "backend": "sam2", "task": "segment", "model_path": "sam2_encoder.onnx",
    "num_classes": 1, "input_channels": 3, "input_height": 2, "input_width": 3,
    "input_name": "input_image", "output_name": "low_res_mask_logits",
    "normalize_mean": [0.485, 0.456, 0.406], "normalize_std": [0.229, 0.224, 0.225],
    "class_names": [], "preprocessing": {"resize_implementation": "opencv_linear_exact_v1",
        "resize": "bilinear", "interpolation": "INTER_LINEAR_EXACT", "antialias": False,
        "layout": "NCHW", "value_scale": 255., "color_order": "RGB"},
    "contracts": {"graphs": {
        "encoder": {"file": "sam2_encoder.onnx", "inputs": {"image": "input_image"}, "outputs": [
            "image_embeddings", "image_features_0", "image_features_1"]},
        "decoder": {"file": "sam2_decoder.onnx", "inputs": {
            "image_embeddings": "image_embeddings", "image_features_0": "image_features_0",
            "image_features_1": "image_features_1", "point_coords": "point_coords",
            "point_labels": "point_labels", "mask_input": "mask_input",
            "has_mask_input": "has_mask_input", "orig_im_size": "orig_im_size"},
            "outputs": ["low_res_mask_logits", "iou_predictions"]}},
        "prompt_types": ["point", "box", "mask"], "video_state": False,
        "prompt_coordinate_space": "resized_input", "mask_size": [2, 2]},
}
(root / "sam2.json").write_text(json.dumps(sam_config, ensure_ascii=False), encoding="utf-8")

# Reconstruction anomaly contract: identity output yields a zero error map.
anomaly_node = helper.make_node("Identity", ["input_image"], ["reconstruction"])
anomaly_output = helper.make_tensor_value_info("reconstruction", TensorProto.FLOAT, [1, 1, 2, 3])
anomaly_model = helper.make_model(helper.make_graph([anomaly_node], "anomaly", inputs, [anomaly_output]),
                                  opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(anomaly_model)
onnx.save(anomaly_model, root / "anomaly.onnx")
anomaly_config = json.loads((root / "classify.json").read_text(encoding="utf-8"))
anomaly_config.update({"model_path": "anomaly.onnx", "task": "anomaly", "num_classes": 1,
                       "output_name": "reconstruction", "class_names": [],
                       "postprocessing": {"score": "mean_absolute_reconstruction_error",
                                          "threshold": 0.1, "map": "per_pixel_mean_absolute_error"}})
(root / "anomaly.json").write_text(json.dumps(anomaly_config, ensure_ascii=False), encoding="utf-8")
# With identity output and normalize(x) = 2*x - 1, per-pixel MSE is (1-x)^2.
mse_config = {**anomaly_config, "schema_version": 9, "normalize_mean": [0.5], "normalize_std": [0.5],
              "postprocessing": {"score": "reconstruction_mse_mean", "threshold": 0.5,
                                 "map": "per_pixel_channel_mse", "comparator": ">="}}
(root / "anomaly_mse.json").write_text(json.dumps(mse_config), encoding="utf-8")

# PatchCore-style two-output contract: score plus a single-channel anomaly map.
patch_score = helper.make_tensor("anomaly_score_value", TensorProto.FLOAT, [1], [0.75])
patch_map = helper.make_tensor("anomaly_map_value", TensorProto.FLOAT, [1, 1, 2, 3],
                               [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
patch_nodes = [helper.make_node("Constant", [], ["anomaly_score"], value=patch_score),
               helper.make_node("Constant", [], ["anomaly_map"], value=patch_map)]
patch_outputs = [helper.make_tensor_value_info("anomaly_score", TensorProto.FLOAT, [1]),
                 helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, 2, 3])]
patch_model = helper.make_model(helper.make_graph(patch_nodes, "patchcore", inputs, patch_outputs),
                               opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(patch_model)
onnx.save(patch_model, root / "patchcore.onnx")
patch_config = dict(anomaly_config)
patch_config.update({"model_path": "patchcore.onnx", "backend": "patchcore",
                     "output_name": "anomaly_score", "output_names": ["anomaly_score", "anomaly_map"],
                     "postprocessing": {"score": "patchcore_smoothed_knn_max", "threshold": 0.5,
                                        "memory_bank_size": 4, "n_neighbors": 2},
                     "cpp_supported": True,
                     "preprocessing": {**patch_config["preprocessing"],
                                       "value_range": "uint8_0_255_or_uint16_0_65535",
                                       "implementation": "opencv_full_range_v2"}})
(root / "patchcore.json").write_text(json.dumps(patch_config, ensure_ascii=False), encoding="utf-8")

# Minimal retired-backend manifest: the loader must reject it without executing an unsupported model.
retired = json.loads((root / "classify.json").read_text(encoding="utf-8"))
retired["backend"] = "unsupported"
(root / "unsupported.json").write_text(json.dumps(retired), encoding="utf-8")

# Tiny unequal logits expose ranking errors after FP32 softmax rounds to a tie.
values = helper.make_tensor("tiny_logits", TensorProto.FLOAT, [1, 2], [-1e-9, 1e-9])
node = helper.make_node("Constant", [], ["class_logits"], value=values)
output = helper.make_tensor_value_info("class_logits", TensorProto.FLOAT, [1, 2])
model = helper.make_model(helper.make_graph([node], "close_logits", inputs, [output]),
                         opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, root / "close_logits.onnx")
config = json.loads((root / "classify.json").read_text(encoding="utf-8"))
config["model_path"] = "close_logits.onnx"
(root / "close_logits.json").write_text(json.dumps(config), encoding="utf-8")

# A native SDK fixture must be self-verifying without importing Python at
# runtime. Keep the manifest intentionally small while covering both the
# config and graph bytes.
bundle = root / "classify.dvdeploy"
shutil.rmtree(bundle, ignore_errors=True)
bundle.mkdir()
for name in ("classify.json", "classify.onnx"):
    (bundle / name).write_bytes((root / name).read_bytes())
# Exercise full streaming chunks and a short final read in the native SHA256.
(bundle / "checksum-boundary.bin").write_bytes(bytes(range(256)) * 512 + b"partial-read-tail")
files = {}
for path in sorted(bundle.iterdir()):
    files[path.name] = {"size": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
(bundle / "manifest.json").write_text(json.dumps({
    "schema_version": 1, "bundle_type": "onnx-deployment", "config": "classify.json",
    "backend": "custom", "task": "classify", "verification": "passed", "files": files,
}, sort_keys=True), encoding="utf-8")

# Real FP32 cancellation: Conv(1 * 1e8 - 1e8) + BN beta(1) gives 1.
# Folding beta into the Conv bias loses the +1 at this magnitude and gives 0.
initializers = [helper.make_tensor(name, TensorProto.FLOAT, shape, values) for name, shape, values in (
    ("w", [1, 1, 1, 1], [1e8]), ("b", [1], [-1e8]),
    ("scale", [1], [1]), ("beta", [1], [1]),
    ("mean", [1], [0]), ("variance", [1], [1]))]
nodes = [helper.make_node("Conv", ["input_image", "w", "b"], ["conv"], kernel_shape=[1, 1]),
         helper.make_node("BatchNormalization", ["conv", "scale", "beta", "mean", "variance"], ["bn"], epsilon=0.),
         helper.make_node("ReduceMean", ["bn"], ["positive"], axes=[2, 3], keepdims=0),
         helper.make_node("Neg", ["positive"], ["negative"]),
         helper.make_node("Concat", ["positive", "negative"], ["class_logits"], axis=1)]
model = helper.make_model(helper.make_graph(nodes, "runtime_optimization", inputs, [output], initializers),
                          opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, root / "runtime_optimization.onnx")
config = json.loads((root / "classify.json").read_text(encoding="utf-8"))
config.update(schema_version=6, model_path="runtime_optimization.onnx", num_threads=1,
              normalize_mean=[0.], normalize_std=[1.],
              onnxruntime={"graph_optimization_level": "disabled"})
(root / "runtime_optimization.json").write_text(json.dumps(config), encoding="utf-8")
bundle = root / "runtime_optimization.dvdeploy"
shutil.rmtree(bundle, ignore_errors=True)
bundle.mkdir()
for name in ("runtime_optimization.json", "runtime_optimization.onnx"):
    (bundle / name).write_bytes((root / name).read_bytes())
files = {path.name: {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
         for path in sorted(bundle.iterdir())}
(bundle / "manifest.json").write_text(json.dumps({
    "schema_version": 1, "bundle_type": "onnx-deployment", "config": "runtime_optimization.json",
    "backend": "custom", "task": "classify", "verification": "passed", "files": files,
}, sort_keys=True), encoding="utf-8")

# Encrypt every supported fixture through the production Python format writer.
# Package names remain POSIX identifiers on Windows, unlike native file paths.
# Cover both the single-model loader and SAM2's two graph lookups.
for name in ("classify", "sam2"):
    nested = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    original_names = [nested["model_path"]]
    original_names += [graph["file"] for graph in nested.get("contracts", {}).get("graphs", {}).values()]
    for original_name in set(original_names):
        destination = root / "graphs" / "nested" / original_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / original_name, destination)
    nested["model_path"] = "graphs/nested/" + nested["model_path"]
    for graph in nested.get("contracts", {}).get("graphs", {}).values():
        graph["file"] = "graphs/nested/" + graph["file"]
    (root / f"{name}_nested.json").write_text(json.dumps(nested), encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from export.model_crypto import decode_package, encrypt_config, MAGIC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import os
import struct
key = bytes(range(32))  # Public fixture key, not for production.
(root / "example-only.key").write_bytes(key)
encrypted_names = []
# Other CTests deliberately leave invalid/absolute-path JSONs in this folder.
# Re-running CTest must only encrypt the valid fixtures produced above.
for name in ("classify", "builtin", "segment", "segment_fp16", "detect", "redetr", "redetr_softmax",
             "sam2", "anomaly", "patchcore", "close_logits", "runtime_optimization",
             "classify_nested", "sam2_nested"):
    config_path = root / f"{name}.json"
    encrypt_config(config_path, config_path.with_suffix(".dvsenc"), key)
    encrypted_names.append(name)
(root / "encrypted-tests.json").write_text(json.dumps(encrypted_names), encoding="utf-8")
cipher = (root / "classify.dvsenc").read_bytes()
bad = bytearray(cipher); bad[-1] ^= 1
(root / "tampered.dvsenc").write_bytes(bad)
(root / "truncated.dvsenc").write_bytes(cipher[:-20])
plain = AESGCM(key).decrypt(cipher[8:20], cipher[20:], MAGIC)
length = struct.unpack_from("<I", plain)[0]
invalid_names = ["tampered", "truncated"]


def malformed_package(filename, json_bytes):
    payload = struct.pack("<I", len(json_bytes)) + json_bytes + plain[4+length:]
    nonce = os.urandom(12)
    data = MAGIC + nonce + AESGCM(key).encrypt(nonce, payload, MAGIC)
    try:
        decode_package(data, key)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Malformed fixture accepted by Python: {filename}")
    (root / f"{filename}.dvsenc").write_bytes(data)
    invalid_names.append(filename)


for filename in ("invalid-length", "missing-graph", "negative-length", "fractional-length"):
    header = json.loads(plain[4:4+length])
    if filename == "invalid-length": header["models"][0]["size"] = 2**63
    elif filename == "negative-length": header["models"][0]["size"] = -1
    elif filename == "fractional-length": header["models"][0]["size"] = 1.5
    else: header["config"]["model_path"] = "absent.onnx"
    malformed_package(filename, json.dumps(header).encode())

for index, contracts in enumerate((None, [], False, "invalid", {"graphs": None},
                                    {"graphs": []}, {"graphs": False}, {"graphs": {"invalid": None}})):
    header = json.loads(plain[4:4+length])
    header["config"]["contracts"] = contracts
    malformed_package(f"invalid-contracts-{index}", json.dumps(header).encode())

compact_header = json.dumps(json.loads(plain[4:4+length]), separators=(",", ":")).encode()
malformed_package("duplicate-root-field", b'{"format":"invalid",' + compact_header[1:])
malformed_package("duplicate-config-field", compact_header.replace(b'"config":{', b'"config":{"num_classes":999,', 1))
malformed_package("duplicate-model-field", compact_header.replace(b'"models":[{', b'"models":[{"size":1,', 1))
(root / "encrypted-invalid-tests.json").write_text(json.dumps(invalid_names), encoding="utf-8")
