"""Static QDQ INT8 for deployment models with fixed spatial inputs."""

import copy
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from runtime.dense_deployment import PreparedWindows, predict_dense, region_pixels
from export.detection_quantization import DetectionInputs, compare_detection_sessions, validate_detection_quantization


def quantize_dense(
    config_path,
    calibration_dir,
    *,
    count=16,
    reduce_range=False,
    output_json=None,
    log=print,
    benchmark_only=False,
    range_workspace=None,
):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from export.quantize_onnx import deployment_images, quantization_input, range_cache_options, range_evidence

    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    detect = config["task"] == "detect"
    classify = config["task"] == "classify"
    reconstruction = (config.get("schema_version") == 9 and config["backend"] == "custom"
                      and config["task"] == "anomaly")
    if config["task"] not in {"classify", "detect", "segment", "anomaly"} or (
        config["task"] == "anomaly" and config["backend"] != "dinomaly" and not reconstruction
    ):
        raise ValueError("고정 입력 INT8은 분류·객체 탐지·분할·Dinomaly·MSE 재구성 모델을 지원합니다")
    if detect and not config.get("cpp_supported"):
        raise ValueError("C++ 배포 계약이 있는 탐지 모델만 INT8을 지원합니다")
    if config.get("encryption"):
        raise ValueError("INT8 보정을 먼저 하고 암호화하세요")
    if classify and config.get("export", {}).get("compute_precision", "float32") != "float32":
        raise ValueError("분류 INT8은 FP32 기준 그래프가 필요합니다.")
    source = config_path.parent / config["model_path"]
    output = (
        Path(output_json)
        if output_json
        else config_path.with_name(config_path.stem + "_int8.json")
    )
    from export.export_onnx import _paths_alias

    if any(
        _paths_alias(target, original)
        for target in (
            output,
            output.with_suffix(".onnx"),
            output.with_suffix(".report.json"),
        )
        for original in (config_path, source)
    ):
        raise ValueError("INT8 출력으로 FP32 원본을 덮어쓸 수 없습니다")
    paths = deployment_images(config, calibration_dir, count, log=log)
    output.parent.mkdir(parents=True, exist_ok=True)
    graph = onnx.load(str(source))
    if classify and (any(node.op_type in {"QuantizeLinear", "DequantizeLinear"} for node in graph.graph.node)
                     or any(t.data_type in {onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE}
                            for t in graph.graph.initializer)):
        raise ValueError("분류 INT8 변환에는 FP32 원본 그래프가 필요합니다.")
    if classify and len(graph.graph.input) != 1:
        raise ValueError("분류 INT8 모델의 영상 입력은 한 개여야 합니다.")
    # Keep complete groups together in a mixed retry. Do not change calibration
    # inputs, the FP32 reference, or the normal/abnormal threshold.
    retries = []
    if reconstruction and not benchmark_only:
        convs = [n.name for n in graph.graph.node if n.op_type == "Conv" and n.name]
        for scope, names in (
            ("conv_except_ss2d", [n for n in convs if "/op/" not in n]),
            ("decoder_conv", [n for n in convs if n.startswith("/head/")]),
        ):
            if names and len(names) < len(convs) and (not retries or names != retries[-1][1]):
                retries.append((scope, names))
    input_name = graph.graph.input[0].name
    del graph
    if input_name != config["input_name"]:
        raise ValueError("ONNX/JSON 입력 이름 불일치")

    def prepare(path):
        if classify:
            from export.precision_benchmark import _classification_tensors, _read_image
            return list(_classification_tensors(config, _read_image(path)))
        if detect:
            return DetectionInputs(config, path)
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        return PreparedWindows(config, region_pixels(config, image))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = []
            for path in paths:
                self.items.extend(
                    (path, index)
                    for index in range(len(prepare(path)))
                )
            self.start, self.end = 0, len(self.items)
            self.cached_path, self.cached_pixels = None, None
            self.rewind()

        def __len__(self):
            return len(self.items)

        def set_range(self, start_index, end_index):
            self.start, self.end = start_index, end_index
            self.rewind()

        def rewind(self):
            self.cursor = self.start

        def get_next(self):
            if self.cursor >= self.end:
                return None
            path, index = self.items[self.cursor]
            self.cursor += 1
            log(f"INT8 보정 · 타일 {self.cursor}/{len(self.items)} · {path.name}")
            if path != self.cached_path:
                self.cached_pixels = prepare(path)
                self.cached_path = path
            item = self.cached_pixels[index]
            return {input_name: item if classify else item[1 if detect else 2]}

    reader = Reader()
    log(f"INT8 보정 준비 · 이미지 {len(paths)}장 · 타일 {len(reader)}개")
    with tempfile.TemporaryDirectory(
        prefix=".dense-int8-", dir=output.parent
    ) as directory:
        staged = Path(directory) / output.with_suffix(".onnx").name
        cache = (range_cache_options(quantize_static, directory, range_workspace)
                 if config["task"] in {"classify", "segment"} else {})
        op_options = {"op_types_to_quantize": ["Conv"] if detect else ["Conv", "MatMul", "Gemm"]}
        if cache:
            from export.ramp_blocks import calibration_options
            op_options = calibration_options(source)
        def build_candidate(options):
            reader.rewind()
            # Fixed shapes preserve query masks, positions and attention domains.
            quantize_static(
                quantization_input(source),
                str(staged),
                reader,
                **cache,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                reduce_range=reduce_range,
                **options,
                extra_options={"CalibStridedMinMax": 1},
            )
            quantized = onnx.load(str(staged))
            onnx.checker.check_model(quantized)
            if detect and [v.name for v in quantized.graph.output] != config["output_names"]:
                raise ValueError("탐지 INT8 ONNX/JSON 출력 이름 또는 순서 불일치")
            if not any(n.op_type == "QuantizeLinear" for n in quantized.graph.node):
                raise ValueError("INT8로 변환된 연산이 없습니다")
            del quantized

        build_candidate(op_options)
        scope = "all_eligible"
        log("보정 완료 · FP32와 INT8 출력 비교 중")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        fp = ort.InferenceSession(
            str(source), settings, providers=["CPUExecutionProvider"]
        )
        quant = ort.InferenceSession(
            str(staged), settings, providers=["CPUExecutionProvider"]
        )
        if detect:
            report = compare_detection_sessions(config, fp, quant, paths)
            try:
                validate_detection_quantization(report, log)
            except ValueError as error:
                if not benchmark_only:
                    raise
                report["deployment_check_error"] = str(error)
                log(f"INT8 배포 검증 실패 · 임시 비교만 계속: {error}")
        elif classify:
            report = compare_classification_sessions(config, fp, quant, paths, prepare, Path(calibration_dir))
        else:
            report = compare_sessions(config, fp, quant, paths, log=log)
            if reconstruction:
                attempts = []
                while True:
                    changed = sum(not item["decision_equal"] for item in report["per_image"])
                    attempts.append({"scope": scope, "changed_decisions": changed})
                    if not changed:
                        break
                    if not retries:
                        message = "INT8 보정 영상에서 FP32와 재구성 이상 판정이 달라졌습니다."
                        if not benchmark_only:
                            raise ValueError(message)
                        report["deployment_check_error"] = message
                        log(message)
                        break
                    scope, nodes = retries.pop(0)
                    log(f"이상 판정 {changed}장 변경 · 임계값 유지 · 혼합 정밀도 재검증 {scope}")
                    del quant
                    build_candidate({"nodes_to_quantize": nodes, "op_types_to_quantize": ["Conv"]})
                    quant = ort.InferenceSession(str(staged), settings, providers=["CPUExecutionProvider"])
                    report = compare_sessions(config, fp, quant, paths, log=log)
                report.update(selected_scope=scope, attempts=attempts)
        result = copy.deepcopy(config)
        result["model_path"] = staged.name
        result.setdefault("export", {}).update(
            precision="int8",
            quantization={
                "onnxruntime_version": ort.__version__,
                "format": "QDQ",
                "weights": "int8 per-channel",
                "activations": "uint8",
                "calibration": "minmax (fixed training tiles)",
                "calibration_images": len(paths),
                "calibration_tiles": len(reader),
                "reduce_range": bool(reduce_range),
                **range_evidence(cache, source),
                "source_model": source.name,
                "experimental": True,
                "comparison": report,
            },
        )
        if detect:
            result["export"]["quantization"]["operators"] = ["Conv"]
        # Verification applies to executable shape/finite outputs. Accuracy is
        # reported separately, never inherited as FP32 numerical equivalence.
        result["export"]["fp32_verification"] = result.get("verification")
        result["verification"] = "benchmark_only" if benchmark_only else "int8_compared"
        result["export"]["verification_policy"] = ("int8_detection_calibration_decisions_v1" if detect
                                                   else "int8_finite_and_calibration_comparison_v1")
        if reconstruction:
            result["export"]["quantization"]["scope"] = scope
            result["export"]["quantization"]["mixed_fp32"] = scope != "all_eligible"
            result["export"]["verification_policy"] = "int8_reconstruction_calibration_decisions_v1"
        staged_json = Path(directory) / output.name
        from export.model_version import stamp_model_version
        stamp_model_version(result)
        staged_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staged_report = Path(directory) / output.with_suffix(".report.json").name
        staged_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(staged, output.with_suffix(".onnx"))
        os.replace(staged_json, output)
        os.replace(staged_report, output.with_suffix(".report.json"))
    message = f"INT8 완료: {output.name} · 실제 보정 타일 {len(reader)}개"
    log(message if detect else f"{message} · 출력 차이: {report}")
    return output


def compare_classification_sessions(config, fp32, int8, paths, prepare, root):
    matches = count = 0
    max_logit_error = max_probability_error = 0.0
    changed = []
    name = config["output_name"]
    for path in paths:
        label = Path(path).relative_to(root).as_posix()
        for tensor in prepare(path):
            feed = {config["input_name"]: tensor}
            left, right = (session.run([name], feed)[0].astype(np.float64) for session in (fp32, int8))
            if left.shape != (1, config["num_classes"]) or right.shape != left.shape:
                raise ValueError("분류 INT8: FP32와 출력 형태가 다릅니다.")
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError("분류 INT8: 출력에 NaN 또는 무한대가 있습니다.")
            count += 1
            if left.argmax() == right.argmax():
                matches += 1
            elif label not in changed:
                changed.append(label)
            max_logit_error = max(max_logit_error, float(np.abs(left - right).max()))
            lp, rp = (np.exp(x - x.max()) for x in (left, right))
            max_probability_error = max(max_probability_error, float(np.abs(lp / lp.sum() - rp / rp.sum()).max()))
    if not count:
        raise ValueError("분류 INT8: 비교할 영상이 없습니다.")
    return {"windows": count, "top1_agreement": matches / count, "changed_images": changed,
            "max_logit_error": max_logit_error, "max_probability_error": max_probability_error,
            "scope": "calibration_images"}


def compare_sessions(config, fp32, int8, paths, *, log=lambda text: None):
    rows = []
    intersections = np.zeros(config["num_classes"], np.int64)
    unions = intersections.copy()
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        values = []
        for label, session in (("FP32", fp32), ("INT8", int8)):
            tile_index = 0
            def run(tensor):
                nonlocal tile_index
                tile_index += 1
                log(f"보정 영상 출력 확인 · {path.name} · {label} · 타일 {tile_index}")
                return session.run(None, {config["input_name"]: tensor})
            values.append(predict_dense(config, image, run))
        row = {
            "image": Path(path).name,
            "max_map_error": float(np.max(np.abs(values[0] - values[1]))),
        }
        if config["task"] == "segment":
            a, b = [v.argmax(0) for v in values]
            row["pixel_agreement"] = float((a == b).mean())
            for c in range(config["num_classes"]):
                intersections[c] += ((a == c) & (b == c)).sum()
                unions[c] += ((a == c) | (b == c)).sum()
        else:
            if config.get("schema_version") == 9:
                scores = [float(v.mean(dtype=np.float64)) for v in values]
            else:
                scores = [float(v.max()) for v in values]
            threshold = config["postprocessing"]["threshold"]
            row.update(
                fp32_score=scores[0],
                int8_score=scores[1],
                decision_equal=(scores[0] >= threshold) == (scores[1] >= threshold),
            )
        rows.append(row)
    if not rows:
        raise ValueError("비교 이미지가 없습니다")
    return {
        "scope": "calibration inputs; not independent accuracy evaluation",
        "images": len(rows),
        "class_iou_vs_fp32": [
            float(i / u) if u else None for i, u in zip(intersections, unions)
        ],
        "per_image": rows,
    }
