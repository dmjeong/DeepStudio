"""Build one disposable, sensitivity-selected QDQ graph for a desktop segmentation comparison."""
import json
from pathlib import Path

import numpy as np


def precision_kind(export):
    declared = export.get("precision", "float32")
    quant = export.get("quantization") or {}
    if declared == "mixed_int8_fp32" or (
        declared == "int8" and quant.get("policy") == "segmentation_layerwise_jsd_kmeans_v1"
    ):
        return "ramp"
    return declared


def supports_ramp(cfg):
    return (cfg.get("task") == "segment" and cfg.get("backend") != "sam2"
            and len(cfg.get("output_names") or [cfg.get("output_name")]) == 1)


def create_candidate(fp32_path, cfg, calibration_dir, workspace, test_paths, *, progress):
    import inspect
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from dense_deployment import PreparedWindows, region_pixels
    from precision_benchmark import _read_image
    from quantize_onnx import deployment_images
    from segmentation_mixed_precision import _session, _sha, balanced_jsd, cluster_policies

    if not calibration_dir:
        raise ValueError("RAMP JSON 또는 RAMP 생성용 보정 이미지 폴더를 선택하세요.")
    if cfg.get("export", {}).get("compute_precision", "float32") != "float32":
        raise ValueError("RAMP 생성에는 FP32 원본 ONNX가 필요합니다.")
    if "calibration_cache_path" not in inspect.signature(quantize_static).parameters:
        raise ValueError("RAMP 임시 생성에는 보정 캐시를 지원하는 ONNX Runtime이 필요합니다 (시험 버전 1.29). 기존 RAMP JSON으로도 비교할 수 있습니다.")
    paths = deployment_images(cfg, calibration_dir, 10, log=progress)
    if {Path(p).resolve() for p in test_paths}.intersection(p.resolve() for p in paths):
        raise ValueError("RAMP 보정에는 시험 영상과 겹치지 않는 학습 이미지 폴더를 지정하세요.")
    if len(paths) < 2:
        raise ValueError("RAMP 보정과 민감도 측정에 서로 다른 이미지가 2장 이상 필요합니다.")
    root = Path(workspace) / "ramp"
    root.mkdir()
    source = Path(fp32_path).parent / cfg["model_path"]
    prepared = root / "prepared.onnx"
    progress("RAMP · FP32 그래프 준비")
    quant_pre_process(str(source), str(prepared), skip_optimization=True, skip_symbolic_shape=True)
    graph = onnx.load(str(prepared))
    eligible = [n for n in graph.graph.node if n.op_type in ("Conv", "MatMul", "Gemm")]
    nodes = {n.name: n.op_type for n in eligible}
    if (len(nodes) < 2 or "" in nodes or len(nodes) != len(eligible)
            or any(n.op_type in ("DequantizeLinear", "QuantizeLinear") for n in graph.graph.node)):
        raise ValueError("RAMP에는 이름이 고유한 Conv·MatMul·Gemm이 2개 이상 있는 FP32 그래프가 필요합니다.")
    del eligible, graph

    def windows(path):
        image = _read_image(path)
        if cfg["preprocessing"].get("whole_image"):
            from quantize_onnx import judgement_region, preprocess
            region = judgement_region(cfg, image)
            if region is None:
                raise ValueError(f"이미지가 판정 영역보다 작습니다: {path}")
            return PreparedWindows(cfg, preprocess(cfg, region)[0])
        return PreparedWindows(cfg, region_pixels(cfg, image))

    # Separate source images for range estimation and ranking. Bound calibration
    # to four evenly spaced windows per image, keeping full-frame tensors off RAM between reads.
    probe_count = min(2, len(paths) // 2)
    indices = []
    for path in paths[:-probe_count]:
        n = len(windows(path))
        indices.extend((path, int(i)) for i in np.linspace(0, n - 1, min(4, n), dtype=int))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.set_range(0, len(indices))

        def __len__(self):
            return len(indices)

        def set_range(self, start_index, end_index):
            self.remaining = iter(indices[start_index:end_index])
            self.last, self.tiles = None, None

        def get_next(self):
            item = next(self.remaining, None)
            if item is None:
                return None
            path, i = item
            if path != self.last:
                progress(f"RAMP · 범위 보정 · {path.name}")
                self.tiles, self.last = windows(path), path
            return {cfg["input_name"]: self.tiles[i][2]}

    def quantize(dest, selected):
        quantize_static(str(prepared), str(dest), Reader(), quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=["Conv", "MatMul", "Gemm"], nodes_to_quantize=selected,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibration_cache_path=root / "ranges.json", extra_options={"CalibStridedMinMax": 1})

    probes = []
    for path in paths[-probe_count:]:
        tiles = windows(path)
        probes.append(tiles[len(tiles) // 2][2].copy())
        del tiles

    output_name = (cfg.get("output_names") or [cfg["output_name"]])[0]

    def evaluate(path):
        session = _session(path, 2)
        return [session.run([output_name], {cfg["input_name"]: x})[0] for x in probes]

    progress("RAMP · 민감도 측정용 FP32 기준 출력 계산")
    reference = evaluate(source)
    labels = [y.argmax(1) for y in reference]
    if not any(np.any(mask != 0) for mask in labels):
        progress("RAMP · 민감도 측정용 영상에서 FP32가 배경만 예측했습니다. 결함을 포함한 시험 정답으로 IoU를 확인하세요.")
    trial = root / "trial.onnx"
    progress(f"RAMP · 보정 {len(indices)}개 입력, 민감도 측정 {len(nodes)}개 연산")
    quantize(trial, list(nodes))  # Populate the range cache for all candidate nodes.
    scores = []
    for i, name in enumerate(nodes, 1):
        progress(f"RAMP 민감도 {i}/{len(nodes)} · {name}")
        quantize(trial, [name])
        outputs = evaluate(trial)
        distances = [balanced_jsd(ref, out, label)["balanced_jsd"]
                     for ref, out, label in zip(reference, outputs, labels)]
        scores.append({"node": name, "balanced_jsd": float(np.mean(distances))})
    policies = cluster_policies(scores, ks=(3,))
    if not policies:
        raise ValueError("연산 간 민감도 차이가 없어 혼합 정밀도 후보를 만들 수 없습니다.")
    selected = policies[0]["nodes"]
    # The DINOv2 deployment experiment keeps spatial convolutions in float.
    if str(cfg.get("architecture", "")).lower().startswith("dinov2"):
        selected = [name for name in selected if nodes[name] != "Conv"]
    if not selected:
        raise ValueError("민감도 기준을 만족하는 INT8 연산이 없습니다.")
    progress(f"RAMP · {len(nodes)}개 중 {len(selected)}개 INT8 후보 생성")
    target = root / "candidate.onnx"
    quantize(target, selected)
    model = onnx.load(str(target))
    onnx.checker.check_model(model)
    if not any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        raise ValueError("생성한 후보에 QDQ 양자화 연산이 없습니다.")
    cfg = {**cfg, "model_path": target.name, "verification": "benchmark_only",
           "export": {**cfg.get("export", {}), "precision": "mixed_int8_fp32", "quantization": {
               "policy": "segmentation_layerwise_jsd_kmeans_v1", "nodes_to_quantize": selected,
               "eligible_nodes": len(nodes), "source_sha256": _sha(source), "selection_labels": "fp32_argmax",
               "production_accuracy_verified": False}}}
    manifest = target.with_suffix(".json")
    manifest.write_text(json.dumps(cfg, ensure_ascii=False, allow_nan=False), encoding="utf8")
    return manifest
