"""Check output shapes, numerical parity and classification decisions for exported graphs."""

import numpy as np


class ExportVerificationError(ValueError):
    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.numerical_diagnostic = diagnostic


# CPU FP32 ONNX kernels may reassociate fused convolution/normalization
# operations. A 1e-3 absolute floor is the usual FP32 deployment parity
# boundary; top-1 is checked separately so this does not hide a class change.
# Every task uses the same bounded FP32 floor unless a task has a stricter
# contract (classification additionally requires top-1 agreement).
VERIFY_TOLERANCES = {
    # ONNX Runtime may fuse/reassociate FP32 kernels differently from
    # PyTorch.  A 1e-3 absolute floor is still far below a meaningful logit,
    # while avoiding false failures for valid exports around zero.
    "default": {"atol": 1e-3, "rtol": 1e-3},
    "classify": {"atol": 1e-3, "rtol": 5e-4},
    "segment": {"atol": 1e-3, "rtol": 1e-3},
    "detect": {"atol": 1e-3, "rtol": 1e-3},
    "anomaly": {"atol": 1e-3, "rtol": 1e-3},
}


def verification_tolerances(task="classify"):
    """Return the explicit numerical parity profile for an exported task."""
    profile = VERIFY_TOLERANCES.get(task, VERIFY_TOLERANCES["default"])
    return dict(profile)


def validate_outputs(expected, actual, atol=1e-4, rtol=1e-4):
    """출력 모양, 유한성, 수치 허용 오차를 확인하며 실패 시 예외를 낸다."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.shape != actual.shape:
        raise ValueError(f"ONNX 출력 형태 불일치: {expected.shape} != {actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("ONNX 검증 실패: NaN 또는 무한대 출력 "
                         f"(PyTorch={np.count_nonzero(~np.isfinite(expected))}, "
                         f"ONNX={np.count_nonzero(~np.isfinite(actual))})")
    if not np.allclose(expected, actual, atol=atol, rtol=rtol):
        reference, converted = expected.astype(np.float64), actual.astype(np.float64)
        difference = np.abs(reference - converted)
        # Match np.allclose's reference operand; report the most out-of-tolerance
        # element, which need not be the element with the largest absolute error.
        limit = atol + rtol * np.abs(converted)
        with np.errstate(over="ignore"):
            ratio = difference / np.maximum(limit, np.finfo(np.float64).tiny)
        index = tuple(int(value) for value in np.unravel_index(int(np.argmax(ratio)), ratio.shape))
        raise ValueError(
            f"ONNX 검증 실패: 최대 오차 {difference.max():.8g} (atol={atol}, rtol={rtol}); "
            f"실패 원소 {index}: PyTorch={reference[index]:.8g}, ONNX={converted[index]:.8g}, "
            f"허용 오차의 {ratio[index]:.4g}배; "
            f"출력 범위 PyTorch=[{reference.min():.8g}, {reference.max():.8g}], "
            f"ONNX=[{converted.min():.8g}, {converted.max():.8g}]")
    return True


def validate_classification_outputs(expected, actual, *, atol=None, rtol=None):
    """Validate logits and require the same top-1 class for every sample."""
    tolerances = verification_tolerances("classify")
    if atol is not None:
        tolerances["atol"] = atol
    if rtol is not None:
        tolerances["rtol"] = rtol
    expected_array, actual_array = np.asarray(expected), np.asarray(actual)
    if expected_array.shape != actual_array.shape or expected_array.ndim != 2:
        raise ValueError("분류 ONNX 출력은 [batch, classes] 형태여야 합니다.")
    if not np.isfinite(expected_array).all() or not np.isfinite(actual_array).all():
        raise ValueError("ONNX 검증 실패: 분류 출력에 NaN 또는 무한대가 있습니다.")
    expected_top = np.argmax(expected_array, axis=1)
    actual_top = np.argmax(actual_array, axis=1)
    if not np.array_equal(expected_top, actual_top):
        raise ValueError(f"ONNX 검증 실패: 분류 top-1 불일치 "
                         f"(PyTorch={expected_top.tolist()}, ONNX={actual_top.tolist()}); "
                         f"출력 범위 PyTorch=[{expected_array.min():.8g}, {expected_array.max():.8g}], "
                         f"ONNX=[{actual_array.min():.8g}, {actual_array.max():.8g}]")
    validate_outputs(expected_array, actual_array, **tolerances)
    return True


def _upstream_reference_outputs(model, family, dummy):
    """Return the exact tensor schema selected by LibreYOLO's ONNX exporter."""
    import torch
    network = model.model.cpu().eval()
    region = getattr(model, "studio_original_size_region", None)
    if region and family != "mobilenetv4":
        from dataset.upstream_original_size import detector_size, input_hw
        height, width = region[::-1]
        canvas_h, canvas_w = input_hw(detector_size(family, height, width))
        dummy = torch.nn.functional.pad(dummy, (0, canvas_w - width, 0, canvas_h - height),
                                        value=114 / 255 if family == "yolo9" else 0.)
    head = getattr(network, "head", None)
    old_export = getattr(head, "export", None)
    if family == "yolo9" and old_export is not None:
        head.export = True
    try:
        with torch.no_grad():
            value = network(dummy.cpu())
    finally:
        if family == "yolo9" and old_export is not None:
            head.export = old_export
    if family in {"rtdetrv4", "dfine"}:
        if not isinstance(value, dict) or not {"pred_logits", "pred_boxes"} <= set(value):
            raise ValueError("LibreYOLO Re-DETR v4 PyTorch 출력 형식 오류")
        outputs = [value["pred_logits"], value["pred_boxes"]]
    elif isinstance(value, (tuple, list)):
        raise ValueError("LibreYOLO ONNX 단일 출력 모델 형식 오류")
    else:
        outputs = [value]
    if region and family != "mobilenetv4":
        from models.native_detection import source_frame_outputs
        outputs = source_frame_outputs(family, region, outputs)
    return outputs


def verify_upstream_onnx(onnx_path, model, spec, dummy):
    """Compare every raw exported tensor with the public native checkpoint."""
    import onnxruntime as ort
    from runtime.onnx_session import cpu_session_options
    session = ort.InferenceSession(str(onnx_path), cpu_session_options(), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("LibreYOLO ONNX 입출력 개수 오류: 이미지 입력 1개 필요")
    actual = session.run(None, {inputs[0].name: dummy.cpu().numpy()})
    expected = _upstream_reference_outputs(model, spec["family"], dummy)
    if len(actual) != len(expected):
        raise ValueError(f"LibreYOLO ONNX 출력 개수 불일치: PyTorch={len(expected)}, ONNX={len(actual)}")
    tolerances = verification_tolerances(spec["task"])
    if spec["family"] in {"rtdetrv4", "dfine"}:
        from export.detection_export_validation import validate_detection_sets
        return validate_detection_sets([v.detach().cpu().numpy() for v in expected], actual, **tolerances)
    for index, (reference, converted) in enumerate(zip(expected, actual)):
        reference = reference.detach().cpu().numpy()
        if spec["task"] == "classify":
            validate_classification_outputs(reference, converted, **tolerances)
        else:
            try:
                validate_outputs(reference, converted, **tolerances)
            except ValueError as exc:
                raise ValueError(f"LibreYOLO ONNX 출력 {index} 검증 실패: {exc}") from exc
    return True


def verify_onnx(onnx_path, dummy_input, pytorch_model, task="classify", atol=None,
                runtime_settings=None, reference_model=None):
    import torch
    import onnxruntime as ort
    from runtime.onnx_session import cpu_session_options
    options = cpu_session_options(**(runtime_settings or {}))
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    reference = reference_model if reference_model is not None else pytorch_model
    reference.cpu().eval()
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        expected = reference(dummy_input.cpu()).detach().numpy()
    actual = session.run(None, {session.get_inputs()[0].name: dummy_input.cpu().numpy()})
    if len(actual) != 1:
        raise ValueError("커스텀 모델은 출력 텐서 하나만 지원합니다.")
    if task == "classify":
        return validate_classification_outputs(expected, actual[0], atol=atol)
    tolerances = verification_tolerances(task)
    # Preserve an explicit caller override for compatibility with tooling that
    # asks for a stricter absolute floor.  ``None`` selects the task profile.
    if atol is not None:
        tolerances["atol"] = atol
    return validate_outputs(expected, actual[0], **tolerances)


def verify_redetr_onnx(onnx_path, dummy_input, pytorch_model):
    """Verify both Re-DETR outputs and their required tensor shapes."""
    import torch
    import onnxruntime as ort
    from runtime.onnx_session import cpu_session_options
    pytorch_model.cpu().eval()
    with torch.no_grad():
        expected = pytorch_model(dummy_input.cpu())
    if not isinstance(expected, (tuple, list)) or len(expected) != 2:
        raise ValueError("Re-DETR model must return (pred_boxes, pred_logits)")
    actual = ort.InferenceSession(str(onnx_path), cpu_session_options(), providers=["CPUExecutionProvider"]).run(
        None, {"input_image": dummy_input.cpu().numpy()})
    if len(actual) != 2:
        raise ValueError("Re-DETR ONNX must contain pred_boxes and pred_logits outputs")
    expected_boxes, expected_logits = (value.detach().numpy() for value in expected)
    actual_boxes, actual_logits = actual
    if expected_boxes.ndim != 3 or expected_boxes.shape[-1] != 4:
        raise ValueError("Re-DETR boxes must have shape [batch, queries, 4]")
    if expected_logits.ndim != 3 or expected_logits.shape[:2] != expected_boxes.shape[:2]:
        raise ValueError("Re-DETR logits must have shape [batch, queries, classes]")
    tolerances = verification_tolerances("detect")
    validate_outputs(expected_boxes, actual_boxes, **tolerances)
    validate_outputs(expected_logits, actual_logits, **tolerances)
    return True
