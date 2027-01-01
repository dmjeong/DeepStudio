"""체크포인트를 검증된 ONNX 모델과 배포 설정으로 내보낸다."""

# Accept direct invocation from a checkout as well as python -m.
if __name__ == "__main__" and not __package__:
    from pathlib import Path as _Path
    import sys as _sys

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import inspect
import math
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# These imports also preserve the exporter's existing Python API.
from export.checkpoint_spec import (
    OUTPUT_NAMES,
    RE_DETR_VARIANTS as RE_DETR_VARIANTS,
    UPSTREAM_FAMILIES as UPSTREAM_FAMILIES,
    _positive_int as _positive_int,
    _upstream_spec,
    checkpoint_backend,
    load_custom_model,
    resolve_checkpoint_spec,
)
from export.deployment_config import (
    create_inference_config,
    deployment_defect_rules,
    deployment_preview as deployment_preview,
    whole_image_contract,
)
from export.output_validation import (
    VERIFY_TOLERANCES as VERIFY_TOLERANCES,
    ExportVerificationError,
    _upstream_reference_outputs as _upstream_reference_outputs,
    validate_classification_outputs as validate_classification_outputs,
    validate_outputs as validate_outputs,
    verification_tolerances,
    verify_onnx,
    verify_redetr_onnx,
    verify_upstream_onnx,
)
from train.checkpoint import (
    checkpoint_original_size_region as checkpoint_original_size_region,
    padded_region_size as padded_region_size,
)


def export_to_onnx(model, dummy_input, output_path, opset_version=17,
                   dynamic_batch=False, task="classify", output_names=None,
                   constant_folding=True):
    import torch
    from torch.onnx import _constants
    maximum = getattr(_constants, "ONNX_MAX_OPSET", 17)
    minimum = getattr(model, "minimum_onnx_opset", 11)
    if type(opset_version) is int and opset_version < minimum:
        raise ValueError(f"선택 모델은 ONNX opset {minimum} 이상이 필요합니다. 기본값 17을 사용하세요.")
    if type(opset_version) is not int or not 11 <= opset_version <= maximum:
        raise ValueError(f"설치된 PyTorch의 ONNX opset 범위: 11~{maximum}. 기본값 17을 사용하세요.")
    output_name = OUTPUT_NAMES[task]
    names = list(output_names or [output_name])
    axes = ({"input_image": {0: "batch_size"},
             **{name: {0: "batch_size"} for name in names}} if dynamic_batch else None)
    retain_spatial_shapes = task == "segment" and getattr(model, "export_dynamic_spatial", False)
    if retain_spatial_shapes:
        axes = axes or {}
        for name in ["input_image", *names]:
            axes.setdefault(name, {}).update({2: "height", 3: "width"})
    model.cpu().eval()
    # 명시적 legacy exporter로 버전별 기본값 변화와 외부 데이터 분리를 피한다.
    exporter_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    if "external_data" in inspect.signature(torch.onnx.export).parameters:
        exporter_options["external_data"] = False
    from contextlib import nullcontext
    prepare = getattr(model, "prepare_onnx_export", None)
    export_context = prepare(dummy_input.shape) if prepare is not None else nullcontext()
    with export_context, torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        torch.onnx.export(model, dummy_input.cpu(), str(output_path), export_params=True,
                          opset_version=opset_version, do_constant_folding=constant_folding,
                          input_names=["input_image"], output_names=names,
                          dynamic_axes=axes, **exporter_options)
    if retain_spatial_shapes:
        # Keep dynamic internal Reshape calculations, but publish the same
        # fixed input/output size expected by the native segmentation SDK.
        import onnx
        graph = onnx.load(str(output_path))
        for value in [graph.graph.input[0], *graph.graph.output]:
            for axis, size in ((2, dummy_input.shape[-2]), (3, dummy_input.shape[-1])):
                dim = value.type.tensor_type.shape.dim[axis]
                dim.ClearField("dim_param")
                dim.dim_value = int(size)
        onnx.save(graph, str(output_path))
    return str(output_path)


def simplify_onnx(onnx_path):
    import onnx
    from onnxsim import simplify
    simplified, valid = simplify(onnx.load(str(onnx_path)))
    if not valid:
        raise ValueError("ONNX 단순화 검증 실패")
    onnx.save(simplified, str(onnx_path))


def _upstream_onnx_tensor_names(onnx_path, family):
    """Read the names shipped to SDKs; preserve upstream output semantic order."""
    import onnx
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    # Older ONNX exporters can list stored weights among graph inputs. They are
    # not runtime image feeds and must not replace the actual input in JSON.
    initializers = {value.name for value in graph.initializer}
    initializers.update(value.values.name for value in graph.sparse_initializer)
    inputs = [value.name for value in graph.input if value.name not in initializers]
    outputs = [value.name for value in graph.output]
    expected_outputs = 2 if family in {"rtdetrv4", "dfine"} else 1
    if len(inputs) != 1 or len(outputs) != expected_outputs:
        raise ValueError(f"LibreYOLO ONNX 입출력 개수 오류: 입력 1개·출력 {expected_outputs}개 필요 "
                         f"(실제 입력 {len(inputs)}개·출력 {len(outputs)}개)")
    return inputs[0], outputs


def _export_upstream_checkpoint(checkpoint_path, output, checkpoint, *, opset_version,
                                dynamic_batch, simplify, verify, log):
    """Export shipped LibreYOLO checkpoints without rebuilding them as CustomCSP."""
    import onnx
    import onnxruntime as ort
    import torch
    from models.upstream_models import load_upstream_checkpoint

    ort.disable_telemetry_events()  # Also applies to sessions created by the native exporter.
    spec = _upstream_spec(checkpoint)
    family = spec["family"]
    backend = {"mobilenetv4": "libreyolo_mobilenetv4", "yolo9": "libreyolo_yolo9",
               "rtdetrv4": "libreyolo_rtdetrv4", "dfine": "libreyolo_dfine"}[family]
    output = Path(output)
    config_name = output.with_suffix(".json").name
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=output.parent) as temporary:
        stage = Path(temporary)
        staged_model = stage / output.name
        log(f"내보내기 시작: LibreYOLO {family}")
        if family == "mobilenetv4":
            log("LibreYOLO 분류: 전체 입력 영역 크기 조정, 자동 중앙 자르기 없음")
            if checkpoint.get("studio_preprocessing") is None:
                log("기존 가중치를 전체 영상 전처리로 내보냅니다. 이전 중앙 자르기 추론과 판정이 달라질 수 있습니다.")
        model = load_upstream_checkpoint(checkpoint_path, device="cpu")
        height, width = spec["input_height"], spec["input_width"]
        region = spec["preprocessing"].get("original_size_region")
        export_backend = "libreyolo_public_api"
        if family == "mobilenetv4" and height != width and region:
            # LibreYOLO 1.5's public exporter rejects rectangles for MobileNetV4.
            # Its classifier module directly returns the logits used in native predict.
            export_to_onnx(model.model.cpu().eval(), torch.zeros(1, 3, height, width),
                           staged_model, opset_version, dynamic_batch, "classify")
            if simplify:
                simplify_onnx(staged_model)
            exported = staged_model
            export_backend = "studio_full_frame_classifier"
        else:
            from dataset.upstream_original_size import detector_size
            canvas = detector_size(family, height, width) if region and spec["task"] == "detect" else (height, width)
            # The DETR decoder only repeats anchors when its trace input contains
            # multiple samples. That branch also runs correctly for a single sample.
            trace_batch = {"batch": 2} if dynamic_batch and family in {"dfine", "rtdetrv4"} else {}
            exported = Path(model.export(format="onnx", output_path=str(staged_model),
                                         imgsz=canvas, opset=opset_version, dynamic=dynamic_batch,
                                         simplify=simplify, device="cpu", **trace_batch))
        if exported.resolve() != staged_model.resolve() or not staged_model.is_file():
            raise ValueError("LibreYOLO ONNX exporter가 요청한 출력 파일을 생성하지 않았습니다")
        if region and spec["task"] == "detect":
            from export.native_detection_export import add_source_frame_interface
            add_source_frame_interface(staged_model, family, region, spec["num_classes"], opset_version)
        onnx.checker.check_model(str(staged_model))
        input_name, output_names = _upstream_onnx_tensor_names(staged_model, family)
        if verify:
            generator = torch.Generator().manual_seed(42)
            dummy = torch.randn(1, 3, spec["input_height"], spec["input_width"], generator=generator)
            log("ONNX Runtime 검증: LibreYOLO가 내보낸 원본 PyTorch 텐서와 비교 (seeded+zero)")
            verify_upstream_onnx(staged_model, model, spec, dummy)
            verify_upstream_onnx(staged_model, model, spec, torch.zeros_like(dummy))
            if dynamic_batch:
                verify_upstream_onnx(staged_model, model, spec, dummy.repeat(2, 1, 1, 1))
        detection_encoding = ("pixel_xyxy" if family == "yolo9" else "normalized_cxcywh")
        staged_config = create_inference_config(
            stage, spec["task"], spec["num_classes"],
            [spec["input_height"], spec["input_width"]], 3, output.name,
            spec["class_names"], preprocessing=spec["preprocessing"], backend=backend,
            verification="passed" if verify else "skipped", config_filename=config_name,
            input_name=input_name, output_names=output_names, detection_box_encoding=detection_encoding,
            model_config={"model_family": family, "upstream_export": export_backend})
        manifest = json.loads(Path(staged_config).read_text(encoding="utf-8"))
        from dataset.native_patches import validate_patches
        patches = validate_patches(checkpoint.get("studio_patches"), spec["task"])
        if patches:
            if patches["size"] != spec["input_height"]:
                raise ValueError("패치 크기와 모델 입력 크기가 다릅니다")
            manifest["patches"] = patches
        if patches or spec["task"] == "detect":
            manifest["schema_version"] = 7
        manifest["export"] = {"opset": opset_version, "precision": "float32",
                              "dynamic_batch": dynamic_batch,
                              "verification_tolerance": verification_tolerances(spec["task"]),
                              "verification_reference": "libreyolo_exported_pytorch_graph"}
        if family in {"dfine", "rtdetrv4"}:
            manifest["postprocessing"].update(selection="query_class_topk", class_aware_nms=False)
            if verify:
                from export.detection_export_validation import CONFIDENCE_FLOOR
                manifest["postprocessing"]["validated_confidence_floor"] = CONFIDENCE_FLOOR
                manifest["export"]["verification_policy"] = "detr_detection_set_v1"
                manifest["export"]["verification_scope"] = "seeded_and_zero_probes; detections >= confidence floor"
        if family == "yolo9":
            manifest["postprocessing"] = {
                "box_format": "pixel_xyxy", "objectness": "none",
                "class_scores": "probabilities", "confidence": "class_score",
                "class_aware_nms": True, "confidence_threshold": .25,
                "iou_threshold": .5, "max_detections": 300,
            }
        Path(staged_config).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(staged_model, output)
        config_path = output.with_suffix(".json")
        os.replace(staged_config, config_path)
    result = {"output_path": str(output), "config_path": str(config_path),
              "file_size_mb": output.stat().st_size / (1024 * 1024), "backend": backend,
              "verification": "passed" if verify else "skipped", "task": spec["task"],
              "cpp_supported": manifest["cpp_supported"],
              "model_version": manifest["model_version"], "model_exported_at": manifest["model_exported_at"]}
    log(f"내보내기 완료: {output}\n배포 설정: {config_path}\n검증: {result['verification']}")
    return result


def _check_export_task(expected, actual):
    if expected is not None and actual != expected:
        raise ValueError(f"체크포인트 태스크({actual})와 열린 프로젝트 태스크({expected})가 다릅니다.")


def _check_sam2_precision(precision):
    if precision != "float32":
        label = "FP16" if precision == "float16" else "INT8"
        raise ValueError(f"SAM2 인코더·디코더 두 그래프의 {label} 내보내기는 지원하지 않습니다. FP32를 선택하세요.")


def _export_checkpoint(checkpoint_path, output_path, opset_version=17, dynamic_batch=False,
                      simplify=False, verify=True, overrides=None, log=print, *,
                      validation_dir=None, allow_precision_fallback=False, target_precision="float32",
                      expected_task=None):
    """검증 완료 후 ONNX와 동일 이름의 .json을 대상 폴더에 배치한다."""
    import torch
    import onnx
    output = Path(output_path).resolve()
    if output.suffix.lower() != ".onnx":
        raise ValueError("출력 파일 확장자는 .onnx여야 합니다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # 사용자 선택 체크포인트를 로드한다.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backend = checkpoint_backend(checkpoint)
    if backend in {"dinomaly", "patchcore"}:
        _check_export_task(expected_task, "anomaly")
    elif backend == "sam2":
        _check_export_task(expected_task, "segment")
        _check_sam2_precision(target_precision)
    elif backend == "libreyolo":
        _check_export_task(expected_task, checkpoint["task"])
    if target_precision == "float16" and backend != "efficientnet":
        # The final FP16 comparison consumes the corpus using its deployment preprocessing.
        validation_dir = None
    if validation_dir and backend != "efficientnet":
        raise ValueError("실제 이미지 분류 검증은 현재 EfficientNet 내보내기에서 지원합니다")
    if backend not in {"custom", "efficientnet", "builtin", "patchcore", "dinomaly", "redetr_v4", "sam2", "libreyolo"}:
        raise ValueError("지원하지 않는 모델 형식입니다. 등록된 모델 체크포인트를 선택하세요.")
    if output.resolve() == Path(checkpoint_path).resolve():
        raise ValueError("체크포인트와 ONNX 출력 경로가 같을 수 없습니다.")
    if backend == "dinomaly":
        from runtime.dinomaly_runtime import export_dinomaly_checkpoint
        if dynamic_batch:
            log("Dinomaly는 고정 batch 1로 내보냅니다")
        return export_dinomaly_checkpoint(checkpoint_path, output_path, verify=verify, opset=opset_version, log=log)
    if backend == "patchcore":
        from export.export_patchcore_onnx import export_patchcore_checkpoint
        return export_patchcore_checkpoint(checkpoint_path, output_path, verify=verify,
                                           opset=opset_version, simplify=simplify, log=log)
    if backend == "sam2":
        if checkpoint.get("type") == "sam2_finetune":
            from export.export_sam2_onnx import export_official_sam2_checkpoint
            model_id = checkpoint.get("model_id")
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("SAM2 미세조정 체크포인트에 model_id가 없습니다.")
            return export_official_sam2_checkpoint(model_id, checkpoint_path, output.parent,
                                                    verify=verify, opset=opset_version, log=log)
        from export.export_sam2_onnx import export_sam2_checkpoint
        return export_sam2_checkpoint(checkpoint_path, output.parent, verify=verify,
                                      opset=opset_version, log=log)
    if backend == "libreyolo":
        return _export_upstream_checkpoint(checkpoint_path, output, checkpoint,
                                           opset_version=opset_version, dynamic_batch=dynamic_batch,
                                           simplify=simplify, verify=verify, log=log)
    config_name = output.with_suffix(".json").name
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=output.parent) as temp:
        stage = Path(temp)
        staged_model = stage / output.name
        runtime_settings = None
        runtime_attempts = []
        classification_validation = None
        log(f"내보내기 시작: {backend}")
        if backend in {"custom", "efficientnet", "builtin", "redetr_v4"}:
            spec = resolve_checkpoint_spec(checkpoint, overrides)
            _check_export_task(expected_task, spec["task"])
            model = load_custom_model(checkpoint, spec)
            whole = whole_image_contract(spec, model, (overrides or {}).get("region_size"))
            if whole is not None:
                spec = {**spec, "input_height": whole["input"][0], "input_width": whole["input"][1],
                        "preprocessing": {**spec["preprocessing"], "whole_image": whole}}
                mode = "원본 크기 학습 모델" if spec["original_size_region"] is not None else "패치 학습 모델"
                region_label = f"{whole['region'][0]}×{whole['region'][1]} px"
                if whole["scaled"] != whole["region"]:
                    region_label += f" → {whole['scaled'][0]}×{whole['scaled'][1]} px"
                log(f"{mode}: 판정 영역 {region_label} · ONNX 입력 {whole['input'][1]}×{whole['input'][0]} px")
            defect_rules = (deployment_defect_rules(checkpoint_path, list(spec["class_names"]))
                            if spec["task"] == "segment" else None)
            if defect_rules is not None:
                log("판정 기준 포함: 기본 면적 ≥ {min_area}px · 점수 ≥ {min_score:.2f}".format(**defect_rules)
                    + "".join(f" | {c['class_name']} 면적 ≥ {c['min_area']}px · 점수 ≥ {c['min_score']:.2f}"
                              for c in defect_rules["classes"]))
            reference_model = model if backend == "efficientnet" else None
            verification_profile = verification_tolerances(spec["task"])
            if backend == "efficientnet":
                from models.efficientnet import prepare_for_inference
                model = prepare_for_inference(model)
                log(f"추론 최적화: {model.inference_optimization}")
            generator = torch.Generator().manual_seed(42)
            dummy = torch.randn(1, spec["in_channels"], spec["input_height"], spec["input_width"], generator=generator)
            if backend == "efficientnet":
                from export.classification_export_validation import classification_image_probe, classification_center_probe
                dummy = classification_image_probe(dummy.shape, spec["preprocessing"])
                log("분류 검증 입력: 0~255 픽셀 생성 후 체크포인트의 정규화 적용 (이미지 범위 보존)")
            log(f"ONNX 그래프 생성: opset={opset_version}, 입력={tuple(dummy.shape)}")
            redetr_outputs = ["pred_boxes", "pred_logits"] if backend == "redetr_v4" else None
            export_kwargs = {} if redetr_outputs is None else {"output_names": redetr_outputs}
            if backend == "efficientnet" and validation_dir and verify:
                from export.classification_export_validation import export_validated_fp32
                model, runtime_settings, classification_validation = export_validated_fp32(
                    reference_model, spec, staged_model, dummy, validation_dir=validation_dir,
                    opset=opset_version, dynamic_batch=dynamic_batch, log=log,
                    allow_precision_fallback=allow_precision_fallback)
                runtime_attempts = classification_validation["attempts"]
            else:
                export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                               spec["task"], **export_kwargs)
            if simplify and classification_validation is None:
                simplify_onnx(staged_model)
            if verify and classification_validation is None:
                # Fusion is itself a numerical transformation. Every EfficientNet
                # candidate must agree with one original checkpoint reference.
                log("ONNX Runtime 검증: 원본 체크포인트 PyTorch 출력과 비교 "
                    f"(atol={verification_profile['atol']}, rtol={verification_profile['rtol']}, probes=seeded+zero)")
                failed_probe, failed_probe_name = dummy, "seeded"
                def verify_candidate(candidate, settings=None):
                    nonlocal failed_probe, failed_probe_name
                    probes = [("seeded", dummy), ("zero", torch.zeros_like(dummy))]
                    if backend == "efficientnet":
                        probes[1] = ("zero", classification_center_probe(dummy.shape, spec["preprocessing"]))
                    if dynamic_batch:
                        probes.append(("dynamic_batch_2", dummy.repeat(2, 1, 1, 1)))
                    for probe_name, probe in probes:
                        failed_probe, failed_probe_name = probe, probe_name
                        kwargs = {} if settings is None else {"runtime_settings": settings}
                        if reference_model is not None:
                            kwargs["reference_model"] = reference_model
                        verified = (verify_redetr_onnx(staged_model, probe, candidate)
                                    if backend == "redetr_v4"
                                    else verify_onnx(staged_model, probe, candidate, task=spec["task"], **kwargs))
                        if not verified:
                            raise ValueError("ONNX 검증 실패")
                try:
                    verify_candidate(model)
                except ValueError as optimized_error:
                    if backend != "efficientnet":
                        raise
                    log(f"고속 FP32 후보 제외 — 다른 실행 방식 검사 중: {optimized_error}")
                    log("원본 FP32 그래프로 재시도: Conv/BN 사전 융합·상수 폴딩·단순화 제외")
                    model = load_custom_model(checkpoint, spec).cpu().float().eval()
                    model.inference_optimization = {
                        "conv_bn_fused": 0, "channels_last": False,
                        "constant_folding": False, "simplified": False,
                        "fallback": "unfused_fp32",
                    }
                    export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                                   spec["task"], constant_folding=False)
                    try:
                        verify_candidate(model)
                    except ValueError as original_error:
                        threads = max(1, min(torch.get_num_threads(), 4))
                        # Keep strict parity first: it is stronger and remains valid
                        # even when a model has a naturally tiny class margin.
                        for level in ("all", "basic", "disabled"):
                            settings = {"graph_optimization_level": level, "num_threads": threads}
                            log(f"원본 그래프 실행 설정 재시도: 최적화={level}, CPU {threads} threads")
                            try:
                                verify_candidate(model, settings)
                            except ValueError as runtime_error:
                                runtime_attempts.append({**settings, "passed": False,
                                                         "probe": failed_probe_name, "error": str(runtime_error)})
                            else:
                                runtime_settings = settings
                                runtime_attempts.append({**settings, "passed": True})
                                log(f"모든 입력 검증 통과: 최적화={level}, CPU {threads} threads. 배포 JSON에 설정 저장")
                                break
                        if runtime_settings is None:
                            from models.efficientnet import prepare_native_bn_export
                            log("BatchNorm 계수 고정 그래프로 재시도: PyTorch 정규화 계수 보존, Conv 융합 제외")
                            for emulate_fma in (False, True):
                                model = prepare_native_bn_export(reference_model, emulate_fma=emulate_fma)
                                graph_name = model.inference_optimization["fallback"]
                                log(f"BatchNorm 연산 방식: {graph_name}")
                                export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                                               spec["task"], constant_folding=False)
                                for count in dict.fromkeys((threads, 1)):
                                    settings = {"graph_optimization_level": "disabled", "num_threads": count}
                                    try:
                                        verify_candidate(model, settings)
                                    except ValueError as runtime_error:
                                        runtime_attempts.append({**settings, "graph": graph_name,
                                                                 "passed": False, "probe": failed_probe_name,
                                                                 "error": str(runtime_error)})
                                    else:
                                        runtime_settings = settings
                                        runtime_attempts.append({**settings, "graph": graph_name, "passed": True})
                                        log("BatchNorm 계수 고정 그래프: 모든 입력 원본 출력 비교 통과")
                                        break
                                if runtime_settings is not None:
                                    break
                        if runtime_settings is None and spec["task"] == "classify":
                            from export.classification_export_validation import export_validated_synthetic_fp32, SYNTHETIC_POLICY
                            try:
                                model, runtime_settings, classification_validation = export_validated_synthetic_fp32(
                                    reference_model, spec, staged_model, dummy, opset=opset_version,
                                    dynamic_batch=dynamic_batch, log=log)
                            except Exception as decision_error:
                                details = getattr(decision_error, "validation_attempts", [])
                                if details:
                                    runtime_attempts.extend(details)
                                else:
                                    runtime_attempts.append({"graph": SYNTHETIC_POLICY,
                                        "passed": False, "error": str(decision_error)})
                                log(f"분류 판정 기반 FP32 후보 없음: {decision_error}")
                            else:
                                runtime_attempts.extend(classification_validation["attempts"])
                                log("분류 판정 기반 FP32 검증 통과: 선택 그래프와 실행 설정을 배포 JSON에 저장")
                        if runtime_settings is None and allow_precision_fallback:
                            from export.efficientnet_precision import prepare_precision_export
                            log("고정밀 ONNX 재시도: 내부 FP64 계산, 입출력 FP32 유지. 추론 속도는 느려질 수 있습니다")
                            model = prepare_precision_export(reference_model)
                            settings = {"graph_optimization_level": "disabled", "num_threads": threads}
                            try:
                                export_to_onnx(model, dummy, staged_model, opset_version,
                                               dynamic_batch, spec["task"], constant_folding=False)
                                verify_candidate(model, settings)
                            except Exception as precision_error:
                                runtime_attempts.append({**settings, "graph": "portable_fp64",
                                    "passed": False, "probe": failed_probe_name, "error": str(precision_error)})
                            else:
                                runtime_settings = settings
                                runtime_attempts.append({**settings, "graph": "portable_fp64", "passed": True})
                                log("고정밀 ONNX: 모든 검사 입력이 원본 FP32 출력 비교 통과")
                                from export.efficientnet_precision_tuning import tune_precision_export
                                log("검증을 유지하며 FP64 범위 축소·추론 속도 측정 중")
                                model, runtime_settings = tune_precision_export(
                                    reference_model, model, staged_model, dummy, runtime_settings,
                                    verify_candidate, opset=opset_version, dynamic_batch=dynamic_batch,
                                    attempts=runtime_attempts, log=log)
                        if runtime_settings is None:
                            # Diagnose the original graph, not a differently
                            # lowered rescue graph against an altered reference.
                            export_to_onnx(reference_model, dummy, staged_model, opset_version,
                                           dynamic_batch, spec["task"], constant_folding=False)
                            _raise_efficientnet_verification_error(
                                reference_model, staged_model, failed_probe, failed_probe_name, opset_version,
                                optimized_error, original_error, runtime_attempts, log)
            metadata = {"task": spec["task"], "num_classes": spec["num_classes"],
                        "input_size": [spec["input_height"], spec["input_width"]],
                        "in_channels": spec["in_channels"], "class_names": spec["class_names"],
                        "preprocessing": spec["preprocessing"]}
            if backend == "custom" and spec["model_config"].get("vmamba_model_id"):
                metadata["architecture"] = spec["model_config"]["vmamba_model_id"]
            if backend == "efficientnet":
                metadata["architecture"] = spec["model_config"]["architecture"]
                metadata["model_config"] = model.checkpoint_config()
            if backend == "builtin":
                metadata["architecture"] = spec["model_config"]["model_id"]
                metadata["model_config"] = {"model_id": spec["model_config"]["model_id"]}
                if spec["model_config"].get("unet_c2psa"):
                    metadata["model_config"]["unet_c2psa"] = True
                if metadata["architecture"] == "mask2former_swin_small":
                    metadata["model_config"]["num_queries"] = spec["model_config"]["num_queries"]
            if backend == "redetr_v4":
                metadata["model_config"] = dict(spec["model_config"])
                metadata["model_config"]["output_names"] = ["pred_boxes", "pred_logits"]
                metadata["detection_box_encoding"] = metadata["model_config"].get(
                    "boxes_format", "normalized_cxcywh")
            if spec["task"] == "detect":
                metadata.setdefault("detection_box_encoding",
                                    spec["model_config"].get("detection_box_encoding", "legacy_raw"))
        else:
            raise ValueError(f"내보내기 미지원: {backend}")
        onnx.checker.check_model(str(staged_model))
        staged_config = create_inference_config(stage, onnx_filename=output.name,
            backend=backend, verification="passed" if verify else "skipped",
            config_filename=config_name, output_names=(redetr_outputs if backend == "redetr_v4" else None),
            **metadata)
        manifest = json.loads(Path(staged_config).read_text(encoding="utf-8"))
        manifest["export"] = {"opset": opset_version, "precision": "float32", "dynamic_batch": dynamic_batch}
        if backend in {"custom", "efficientnet", "builtin", "redetr_v4"}:
            manifest["export"]["verification_tolerance"] = verification_profile
        if backend == "efficientnet":
            manifest["export"]["optimization"] = model.inference_optimization
            manifest["export"]["io_precision"] = "float32"
            manifest["export"]["compute_precision"] = model.inference_optimization.get("compute_precision", "float32")
            manifest["export"]["verification_reference"] = "original_checkpoint_pytorch"
            if verify:
                manifest["export"]["verification_input_domain"] = "normalized_pixels_0_to_1"
            if classification_validation is not None:
                manifest["export"]["classification_validation"] = classification_validation
                manifest["export"]["strict_logit_tolerance_diagnostic_only"] = manifest["export"].pop("verification_tolerance")
                manifest["export"]["verification_policy"] = classification_validation["policy"]
                manifest["export"]["verification_input_domain"] = classification_validation["input_domain"]
            if runtime_settings is not None:
                # Earlier SDKs must reject this contract instead of silently
                # enabling ALL again and undoing the verified fallback.
                manifest["schema_version"] = 6
                manifest["onnxruntime"] = {"graph_optimization_level": runtime_settings["graph_optimization_level"]}
                manifest["num_threads"] = runtime_settings["num_threads"]
                manifest["export"]["verified_runtime_settings"] = runtime_settings
                manifest["export"]["runtime_attempts"] = runtime_attempts
        if backend == "custom" and spec["task"] == "anomaly" and spec["model_config"].get("vmamba_model_id"):
            threshold = checkpoint.get("anomaly_threshold")
            if (checkpoint.get("score_definition") != "reconstruction_mse_mean"
                    or checkpoint.get("threshold_comparator") != ">="
                    or type(threshold) not in (float, int) or not math.isfinite(threshold) or threshold <= 0):
                raise ValueError("VMamba 재구성 모델의 정상 검증 임계값이 없습니다.")
            # Old SDKs compute peak absolute error on normalized input. Force rejection.
            manifest["schema_version"] = 9
            manifest["postprocessing"] = {"score": "reconstruction_mse_mean", "threshold": threshold,
                                          "map": "per_pixel_channel_mse", "comparator": ">="}
        if backend in {"custom", "builtin"} and spec["task"] == "segment":
            if spec["preprocessing"].get("tiling") and "whole_image" not in spec["preprocessing"]:
                manifest["schema_version"] = 8
                manifest["cpp_supported"] = True
                manifest["export"]["spatial_execution"] = "fixed_tiles_v1"
            if defect_rules is not None:
                # C++ SDK가 Segment에서 기준 미달 덩어리를 마스크에서 지운다 (설비 코드 변경 없음)
                manifest.setdefault("postprocessing", {})["defect_rules"] = defect_rules
        if backend == "redetr_v4":
            manifest["export"]["output_names"] = ["pred_boxes", "pred_logits"]
            manifest["postprocessing"]["class_scores"] = spec["model_config"].get("score_activation", "sigmoid")
        Path(staged_config).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # 검증 실패 시 기존 파일은 그대로 유지된다. 각 파일은 같은 파일시스템에서 교체한다.
        os.replace(staged_model, output)
        config_path = output.with_suffix(".json")
        os.replace(staged_config, config_path)
    result = {"output_path": str(output), "config_path": str(config_path),
              "file_size_mb": output.stat().st_size / (1024 * 1024),
              "backend": backend, "verification": "passed" if verify else "skipped",
              "task": metadata["task"], "cpp_supported": manifest["cpp_supported"],
              "model_version": manifest["model_version"], "model_exported_at": manifest["model_exported_at"]}
    if runtime_settings is not None:
        result["runtime_settings"] = runtime_settings
    if backend == "efficientnet":
        result["optimization"] = manifest["export"]["optimization"]
        if classification_validation is not None:
            result["classification_validation"] = classification_validation
    log(f"내보내기 완료: {output}\n배포 설정: {config_path}\n검증: {result['verification']}")
    return result


def _raise_efficientnet_verification_error(model, path, probe, probe_name, opset,
                                         optimized_error, original_error, attempts, log):
    log("ONNX 수치 원인 진단: 실행 최적화·FP64·중간 레이어 비교 중")
    try:
        from export.onnx_diagnostics import diagnose_efficientnet
        numeric = diagnose_efficientnet(model, path, probe, probe_name=probe_name, opset=opset)
        summary = numeric["summary"]
        if numeric.get("first_divergent_stage"):
            summary += f"; 진단 그래프 최초 차이: {numeric['first_divergent_stage']}"
        operator = numeric.get("operator_diagnostic", {})
        if operator.get("first_local_difference"):
            summary += f"; 동일 입력 연산 비교 실패: {operator['first_local_difference']}"
        elif operator.get("first_propagated_difference"):
            summary += f"; 누적 차이 관측: {operator['first_propagated_difference']} (단일 연산 원인 미확정)"
    except Exception as diagnostic_error:
        numeric = {"diagnostic_error": str(diagnostic_error)}
        summary = f"추가 수치 진단 실패: {diagnostic_error}"
    numeric["runtime_attempts"] = attempts
    numeric["initial_failures"] = {"optimized": str(optimized_error), "unfused_fp32": str(original_error)}
    # The full candidate list belongs in JSON, not in a multi-screen error
    # popup. Prefer an observed class change over a generic numeric mismatch.
    failures = [item for item in attempts if not item.get("passed", False)]
    representative = next((item for item in failures
        if any(word in item.get("error", item.get("reason", ""))
               for word in ("판정 불일치", "top-1 불일치"))), failures[-1] if failures else {})
    reason = str(representative.get("error", representative.get("reason", original_error)))
    checked = representative.get("probe", representative.get("checking", probe_name))
    log("수치 진단: " + summary)
    raise ExportVerificationError(
        f"최적화·원본 그래프 및 실행 설정 모두 ONNX 검증 실패.\n"
        f"대표 실패 (입력={checked}): {reason[:300]}\n"
        f"수치 진단: {summary}\n"
        f"실행 후보 {len(attempts)}개 및 최초 실패의 상세 결과는 진단 JSON에 기록합니다.", numeric
    ) from original_error


def _paths_alias(first, second):
    """Include hard links as well as symlinks when protecting source files."""
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def _destination_lock(output_path):
    """Serialize independently launched exports of the same model/config pair."""
    import hashlib
    from filelock import FileLock

    output = Path(output_path).resolve()
    identity = os.path.normcase(os.fspath(output))
    digest = hashlib.sha256(os.fsencode(identity)).hexdigest()
    lock_dir = Path(tempfile.gettempdir()) / "deep-vision-studio-export-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(lock_dir / (digest + ".lock"), timeout=0)


def export_checkpoint(checkpoint_path, output_path, opset_version=17, dynamic_batch=False,
                      simplify=False, verify=True, overrides=None, log=print,
                      bundle_output=None, validation_dir=None, allow_precision_fallback=False,
                      encryption_key_path=None, sam2_model_id="", precision="float32",
                      calibration_dir=None, calibration_count=16, expected_task=None):
    """실패 단계와 환경을 자동 기록한다. 검증 실패한 모델은 배포하지 않는다.

    ``bundle_output`` is optional so existing callers can keep the historical
    ``.onnx + .json`` output while release tooling can atomically produce a
    self-contained ``.dvdeploy`` directory for the native SDK.
    """
    import importlib.metadata
    import platform
    import traceback
    events = []
    sources = [checkpoint_path]
    if encryption_key_path:
        sources.append(encryption_key_path)
    diagnostic_path = Path(output_path).with_suffix(".export-error.json")
    # Diagnostics must never overwrite/delete a checkpoint, key, deployment, or
    # a symlink target. Unusual filenames are valid; do not assume key suffixes.
    if diagnostic_path.is_symlink() or any(
        _paths_alias(diagnostic_path, path) for path in [*sources, output_path, Path(output_path).with_suffix(".json")]
    ):
        diagnostic_path = None
    def report(message):
        events.append(str(message))
        try:
            log(message)
        except UnicodeEncodeError:
            if log is not print:
                raise  # Application callbacks must retain their original error contract.
            import sys
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            # Legacy Windows redirected consoles may be CP1252/CP949. Keep the
            # original Unicode in diagnostics; escape only unsupported console text.
            print(str(message).encode(encoding, errors="backslashreplace").decode(encoding))
    from filelock import Timeout
    lock = _destination_lock(output_path)
    try:
        lock.acquire()
    except Timeout as exc:
        # Diagnostics belong to the active export as well.
        raise ValueError("같은 경로에 모델을 내보내는 작업이 이미 진행 중입니다.") from exc
    try:
        report("체크포인트 및 ONNX 의존성 로드")
        if any(_paths_alias(output_path, path) for path in sources):
            raise ValueError("출력 파일은 체크포인트 또는 암호키와 다른 경로에 저장해야 합니다.")
        if validation_dir and not verify:
            raise ValueError("실제 이미지 검증을 사용하려면 출력 검증을 켜세요")
        if precision not in {"float32", "float16", "int8"}:
            raise ValueError("내보내기 정밀도는 float32, float16 또는 int8이어야 합니다")
        if sam2_model_id:
            _check_sam2_precision(precision)
        if precision == "float16":
            if not verify:
                raise ValueError("FP16 배포 내보내기에는 출력 검증이 필요합니다.")
            if allow_precision_fallback:
                raise ValueError("FP16 변환에는 FP32 기준 그래프가 필요합니다. FP64 호환 옵션을 해제하세요.")
            if not encryption_key_path:
                model, config = Path(output_path), Path(output_path).with_suffix(".json")
                if (model.is_symlink() or config.is_symlink() or _paths_alias(model, config)
                        or any(_paths_alias(config, source) for source in sources)):
                    raise ValueError("FP16 모델과 JSON은 원본 파일 및 링크와 다른 경로에 저장해야 합니다.")
        if precision == "int8" and (not calibration_dir or not verify):
            raise ValueError("INT8은 출력 검증과 실제 보정 이미지 폴더가 필요합니다")
        if precision == "int8" and (type(calibration_count) is not int or calibration_count < 1):
            raise ValueError("INT8 보정 이미지 수는 1 이상의 정수여야 합니다")
        def fp32_export(destination):
            if sam2_model_id:
                _check_export_task(expected_task, "segment")
                if dynamic_batch or simplify:
                    report("SAM2는 고정 image batch와 dynamic prompt 계약을 사용합니다. 동적 배치/단순화 옵션은 적용하지 않습니다.")
                from export.export_sam2_onnx import export_official_sam2_checkpoint
                return export_official_sam2_checkpoint(sam2_model_id, checkpoint_path,
                    Path(destination).parent, verify=verify, opset=opset_version, log=report)
            return _export_checkpoint(checkpoint_path, destination, opset_version, dynamic_batch,
                                      simplify, verify, overrides, report, validation_dir=validation_dir,
                                      allow_precision_fallback=allow_precision_fallback and precision == "float32",
                                      target_precision=precision, expected_task=expected_task)
        def run_export(destination):
            if precision == "float32":
                return fp32_export(destination)
            if precision == "float16":
                from export.export_fp16_onnx import export_fp16
                return export_fp16(fp32_export, destination, validation_dir=validation_dir, log=report)
            from export.quantize_onnx import quantize_segment
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".int8-export-", dir=Path(destination).parent) as directory:
                fp32 = fp32_export(Path(directory) / "reference.onnx")
                output_json = quantize_segment(fp32["config_path"], calibration_dir, count=calibration_count,
                                               output_json=Path(destination).with_suffix(".json"), log=report)
                result = dict(fp32, output_path=str(Path(destination)), config_path=str(output_json),
                              precision="int8", verification="int8_compared", file_size_mb=Path(destination).stat().st_size/1024**2)
                manifest = json.loads(output_json.read_text(encoding="utf-8"))
                result["quantization_comparison"] = manifest["export"]["quantization"].get("comparison", {})
                # The converted model has its own timestamp, not the FP32 reference's.
                result.update(model_version=manifest["model_version"], model_exported_at=manifest["model_exported_at"])
                return result
        if encryption_key_path:
            if bundle_output is not None:
                raise ValueError("암호화 파일 자체가 배포 번들입니다. --bundle과 함께 사용할 수 없습니다.")
            from export.model_crypto import encrypted_export
            result = encrypted_export(run_export, output_path, encryption_key_path, report)
        else:
            result = run_export(output_path)
        if result.get("model_version"):
            report(f"모델 버전: {result['model_version']} (내보낸 시각: {result['model_exported_at']})")
        if bundle_output is not None:
            from model_runtime.deployment_bundle import build_deployment_bundle
            source = result.get("output_dir") or result.get("output_path")
            if not source:
                raise ValueError("export result has no deployment source")
            bundle = build_deployment_bundle(source, bundle_output)
            result["bundle_path"] = str(bundle)
            report(f"배포 번들 생성: {bundle}")
    except Exception as error:
        versions = {"python": platform.python_version()}
        try:
            from core.version import APP_VERSION
            versions["studio"] = APP_VERSION
        except ImportError:
            versions["studio"] = "unavailable"
        for name in ("torch", "torchvision", "onnx", "onnxruntime", "onnxsim"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "not installed"
        diagnostic = {"stage": events[-1], "error": str(error), "versions": versions,
                      "opset": opset_version, "dynamic_batch": dynamic_batch,
                      "platform": {"system": platform.system(), "machine": platform.machine()},
                      "events": events, "traceback": traceback.format_exc()}
        if hasattr(error, "numerical_diagnostic"):
            diagnostic["numerical_diagnostic"] = error.numerical_diagnostic
        report_location = ""
        try:
            if diagnostic_path is None:
                report(json.dumps(diagnostic, ensure_ascii=False))
            else:
                diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                diagnostic_path.write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2), encoding="utf-8")
                report(f"내보내기 진단 저장: {diagnostic_path}")
                report_location = f"\n상세 진단 파일: {diagnostic_path}"
        except OSError:
            report(json.dumps(diagnostic, ensure_ascii=False))
        # Structured verification failures already contain the diagnostic
        # summary. Repeating the last log line here makes that popup redundant.
        stage = "" if hasattr(error, "numerical_diagnostic") else f" [{diagnostic['stage']}]"
        raise ValueError(f"ONNX 내보내기 실패{stage}: {error}{report_location}") from error
    else:
        try:
            if diagnostic_path is not None:
                diagnostic_path.unlink(missing_ok=True)
        except OSError:
            report("이전 진단 파일 삭제 실패: ONNX 내보내기는 완료되었습니다.")
    finally:
        lock.release()
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="체크포인트 ONNX 내보내기")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="efficientnet.onnx")
    parser.add_argument("--task", choices=list(OUTPUT_NAMES))
    parser.add_argument("--num_classes", type=int)
    parser.add_argument("--in_channels", type=int)
    parser.add_argument("--input_size", type=int)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic_batch", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--precision", choices=("float32", "float16", "int8"), default="float32")
    parser.add_argument("--calibration-dir", help="INT8 보정용 실제 학습 영상 폴더")
    parser.add_argument("--encryption-key", help="32-byte key file; output must use .dvsenc")
    parser.add_argument("--bundle", help="optional .dvdeploy output directory for C++/C# SDK")
    parser.add_argument("--validation-dir", help="원본 이미지만 담은 폴더 (평면·하위 폴더 가능). EfficientNet FP32 또는 분류·분할 FP16 출력 비교")
    parser.add_argument("--allow-precision-fallback", action="store_true", help="explicitly allow slow FP64 compatibility export")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    export_checkpoint(args.checkpoint, args.output, args.opset, args.dynamic_batch,
                      args.simplify, args.verify,
                      {key: getattr(args, key) for key in ("task", "num_classes", "in_channels", "input_size")},
                      bundle_output=args.bundle, validation_dir=args.validation_dir,
                      allow_precision_fallback=args.allow_precision_fallback,
                      encryption_key_path=args.encryption_key, precision=args.precision, calibration_dir=args.calibration_dir)


if __name__ == "__main__":
    main()
