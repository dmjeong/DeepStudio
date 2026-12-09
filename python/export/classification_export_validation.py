"""Verify float32 classification outputs using images or deterministic probes.

These are explicitly named deployment policies, not a silent relaxation of the
strict logit comparator. Each report states the exact inputs it certifies.
"""
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np
import torch

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PROBABILITY_ATOL = .001
MINIMUM_PROBABILITY_MARGIN = 1e-6
SYNTHETIC_POLICY = "classification_synthetic_probe_v2"


class ClassificationValidationError(ValueError):
    """Keep each failing input/profile in JSON instead of flattening away context."""

    def __init__(self, message, attempts, *, policy, image_count=0):
        self.validation_attempts = attempts
        self.numerical_diagnostic = {"classification_validation": {
            "policy": policy, "image_count": image_count, "attempts": attempts}}
        details = []
        for row in sorted(attempts, key=lambda item: -item.get("real_images_checked", 0)):
            source = row.get("image_file") or row.get("checking", "graph_export")
            detail = f"입력={source}: {row.get('reason', '실패')}"
            if detail not in details:
                details.append(detail)
        super().__init__(message + " " + " | ".join(value[:300] for value in details[:3]) +
                         f" (후보 {len(attempts)}개 상세 결과는 진단 JSON에 기록)")


def _normalization(preprocessing, channels):
    mean = np.asarray(preprocessing.get("normalize_mean", preprocessing.get("mean")), np.float32)
    std = np.asarray(preprocessing.get("normalize_std", preprocessing.get("std")), np.float32)
    if (mean.shape != (channels,) or std.shape != (channels,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("분류 합성 검증용 정규화 메타데이터 오류")
    return mean, std


def classification_image_probe(shape, preprocessing, *, seed=42):
    """Generate real 8-bit-domain pixels, then apply the declared normalization.

    A Gaussian drawn directly in normalized space can correspond to negative
    pixels or pixels above 255. Such tensors must not be called image-domain
    probes, or prevent the remaining image-domain checks from running.
    """
    mean, std = _normalization(preprocessing, shape[1])
    pixels = np.random.default_rng(seed).integers(0, 256, size=tuple(shape), dtype=np.uint8)
    raw = pixels.astype(np.float32) / np.float32(255.)
    return torch.from_numpy((raw - mean[None, :, None, None]) / std[None, :, None, None])


def classification_center_probe(shape, preprocessing):
    """Continuous-domain tensor for numerical checks; its pixels may be fractional."""
    mean, std = _normalization(preprocessing, shape[1])
    center = torch.from_numpy((np.clip(mean, 0., 1.) - mean) / std).view(1, -1, 1, 1)
    return center.expand(tuple(shape)).contiguous()


def _uint8_center_probe(shape, processor):
    # A constant image is invariant to resize and crop. Use the deployment
    # preprocessor's float32 normalization on representable camera pixel values.
    pixels = np.rint(np.clip(processor.mean.ravel(), 0., 1.) * 255).astype(np.uint8)
    center = processor.normalize_pixels(pixels.reshape(1, 1, -1))
    tensor = torch.from_numpy(center).expand(tuple(shape)).contiguous()
    return tensor, pixels.ravel().tolist()


def compare_classification(reference, actual, probability_atol=PROBABILITY_ATOL,
                           minimum_margin=MINIMUM_PROBABILITY_MARGIN, *, class_names=None):
    ref, out = np.asarray(reference, np.float64), np.asarray(actual, np.float64)
    if ref.shape != out.shape or ref.ndim != 2 or not ref.size:
        raise ValueError("분류 출력 형태 불일치")
    if not np.isfinite(ref).all() or not np.isfinite(out).all():
        raise ValueError("분류 출력에 NaN 또는 무한대")
    def probabilities(logits):
        value = np.exp(logits - logits.max(axis=1, keepdims=True))
        return value / value.sum(axis=1, keepdims=True)
    rp, ap = probabilities(ref), probabilities(out)
    difference = np.abs(rp - ap).max(axis=1)
    ref_top, out_top = ref.argmax(axis=1), out.argmax(axis=1)
    if not np.array_equal(ref_top, out_top):
        names = ""
        if class_names is not None and len(class_names) == ref.shape[1]:
            i = np.flatnonzero(ref_top != out_top)[0]
            names = f" ({class_names[ref_top[i]]} → {class_names[out_top[i]]})"
        raise ValueError(f"분류 판정 불일치: PyTorch={ref_top.tolist()}, ONNX={out_top.tolist()}{names}, "
                         f"최대 확률 차이={difference.max():.8g}")
    if np.any(difference > probability_atol):
        raise ValueError(f"분류 확률 차이 초과: {difference.max():.8g} > {probability_atol}")
    if ref.shape[1] > 1:
        reference_ordered = np.sort(rp, axis=1)
        actual_ordered = np.sort(ap, axis=1)
        margin = reference_ordered[:, -1] - reference_ordered[:, -2]
        actual_margin = actual_ordered[:, -1] - actual_ordered[:, -2]
        required = np.maximum(2 * difference, minimum_margin)
        if np.any(margin <= required) or np.any(actual_margin <= minimum_margin):
            raise ValueError(f"분류 경계 근처 입력: 최소 PyTorch 1·2등 간격={margin.min():.8g}, "
                             f"최소 ONNX 간격={actual_margin.min():.8g}, 최대 확률 오차={difference.max():.8g}")
    else:
        margin = actual_margin = np.ones(ref.shape[0], dtype=np.float64)
    return {"max_probability_error": float(difference.max()),
            "max_logit_error": float(np.abs(ref - out).max()),
            "min_reference_margin": float(margin.min()),
            "min_actual_margin": float(actual_margin.min())}


def synthetic_classification_probes(dummy, preprocessing):
    """Build deterministic probes constrained to the declared image domain."""
    channels, height, width = dummy.shape[1:]
    mean, std = _normalization(preprocessing, channels)

    def normalize(raw):
        raw = np.asarray(raw, np.float32)
        if raw.shape == (height, width):
            raw = np.broadcast_to(raw, (channels, height, width)).copy()
        return torch.from_numpy((raw - mean[:, None, None]) / std[:, None, None]).unsqueeze(0)

    probes = [("seeded_image", classification_image_probe(dummy.shape, preprocessing)),
              ("normalization_center", classification_center_probe(dummy.shape, preprocessing))]
    for name, value in (("black", 0.), ("midgray", .5), ("white", 1.)):
        probes.append((name, normalize(np.full((channels, height, width), value, np.float32))))
    horizontal = np.linspace(0., 1., width, dtype=np.float32)[None, :]
    vertical = np.linspace(0., 1., height, dtype=np.float32)[:, None]
    probes.extend((
        ("horizontal_gradient", normalize(np.broadcast_to(horizontal, (height, width)))),
        ("vertical_gradient", normalize(np.broadcast_to(vertical, (height, width)))),
        ("checkerboard", normalize((np.indices((height, width)).sum(axis=0) % 2).astype(np.float32))),
    ))
    for seed in (7, 29, 101, 997):
        raw = np.random.default_rng(seed).random((channels, height, width), dtype=np.float32)
        probes.append((f"valid_random_{seed}", normalize(raw)))
    return probes


def _spatial_mean_candidates(reference, fused):
    from models.efficientnet import prepare_native_bn_export, prepare_spatial_mean_export
    yield "spatial_mean_fused_fp32", prepare_spatial_mean_export(fused)
    yield "spatial_mean_unfused_fp32", prepare_spatial_mean_export(reference)
    yield "block_mean_fused_fp32", prepare_spatial_mean_export(fused, block_dtype=torch.float32)
    yield "block_mean_unfused_fp32", prepare_spatial_mean_export(reference, block_dtype=torch.float32)
    native = prepare_native_bn_export(reference, emulate_fma=True)
    yield "spatial_mean_native_bn_fp32", prepare_spatial_mean_export(native)


def export_validated_synthetic_fp32(reference, spec, path, dummy, *, opset,
                                    dynamic_batch, log):
    """Select a fast FP32 graph using classification decisions on robust probes.

    This fallback certifies only the deterministic probe suite. A supplied image
    corpus continues to use ``classification_dataset_v1`` and is stronger.
    """
    import copy
    import onnxruntime as ort
    from models.efficientnet import prepare_for_inference, prepare_native_bn_export
    from export.export_onnx import export_to_onnx
    from runtime.onnx_session import cpu_session_options

    probes = synthetic_classification_probes(dummy, spec["preprocessing"])
    dummy = probes[0][1]
    if dynamic_batch:
        probes.append(("dynamic_batch_2", torch.cat((probes[2][1], probes[4][1]), dim=0)))
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        expected = [(name, reference(probe).detach().cpu().numpy()) for name, probe in probes]
    threads = max(1, min(torch.get_num_threads(), 4))
    thread_counts = list(dict.fromkeys((threads, 1)))
    def candidates():
        levels = ("all", "basic", "disabled")
        fused = prepare_for_inference(reference)
        yield "fused_fp32", fused, levels
        yield "unfused_fp32", copy.deepcopy(reference).cpu().float().eval(), levels
        yield "native_batch_norm_affine", prepare_native_bn_export(reference, emulate_fma=False), ("disabled",)
        yield "native_batch_norm_affine_fma", prepare_native_bn_export(reference, emulate_fma=True), ("disabled",)
        if winner is None:
            for graph, model in _spatial_mean_candidates(reference, fused):
                yield graph, model, levels
                if winner is not None:
                    break

    attempts, winner = [], None
    best_key = (float("inf"), float("inf"))
    best_path = Path(path).with_name(".synthetic-validated-fp32.onnx")
    log(f"분류 판정 기반 FP32 검증: 유효 픽셀 범위의 결정론적 입력 {len(probes)}개, "
        "top-1·softmax 확률·판정 마진 검사")
    try:
        for graph, candidate, levels in candidates():
            constant_folding = graph in {"fused_fp32", "spatial_mean_fused_fp32", "block_mean_fused_fp32"}
            try:
                export_to_onnx(candidate, dummy, path, opset, dynamic_batch,
                               constant_folding=constant_folding)
            except Exception as exc:
                attempts.append({"graph": graph, "passed": False, "reason": str(exc)})
                continue
            for level in levels:
                for count in thread_counts:
                    settings = {"graph_optimization_level": level, "num_threads": count}
                    row = {"graph": graph, **settings, "passed": False,
                           "policy": SYNTHETIC_POLICY}
                    session = None
                    try:
                        session = ort.InferenceSession(str(path), cpu_session_options(**settings),
                                                       providers=["CPUExecutionProvider"])
                        input_name = session.get_inputs()[0].name
                        probability_error = logit_error = 0.
                        reference_margin = actual_margin = float("inf")
                        for (name, probe), (_, ref) in zip(probes, expected):
                            row["checking"] = name
                            out = session.run(None, {input_name: probe.numpy()})[0]
                            detail = compare_classification(ref, out)
                            probability_error = max(probability_error, detail["max_probability_error"])
                            logit_error = max(logit_error, detail["max_logit_error"])
                            reference_margin = min(reference_margin, detail["min_reference_margin"])
                            actual_margin = min(actual_margin, detail["min_actual_margin"])
                        feed = {input_name: dummy.detach().cpu().numpy()}
                        for _ in range(2):
                            session.run(None, feed)
                        timings = []
                        for _ in range(7):
                            started = time.perf_counter()
                            session.run(None, feed)
                            timings.append((time.perf_counter() - started) * 1000)
                        latency = float(np.median(timings))
                        row.update(passed=True, probe_count=len(probes),
                                   max_probability_error=probability_error,
                                   max_logit_error=logit_error,
                                   min_reference_margin=reference_margin,
                                   min_actual_margin=actual_margin,
                                   model_median_ms=latency)
                        row.pop("checking", None)
                        key = (latency, probability_error)
                        if key < best_key:
                            shutil.copyfile(path, best_path)
                            winner, best_key = (graph, candidate, dict(settings), dict(row)), key
                        log(f"판정 검증 통과 {graph}/{level}/{count}T: 모델 추론 중앙값 {latency:.2f}ms, "
                            f"최대 확률 차이 {probability_error:.8g}")
                    except Exception as exc:
                        row["reason"] = str(exc)
                    finally:
                        session = None
                        attempts.append(row)
        if winner is None:
            raise ClassificationValidationError(
                "결정론적 분류 판정 검증을 통과한 FP32 후보가 없습니다:",
                attempts, policy=SYNTHETIC_POLICY)
        graph, model, settings, selected = winner
        shutil.copyfile(best_path, path)
        # Reload the exact artifact that will be shipped and repeat all probes.
        session = ort.InferenceSession(str(path), cpu_session_options(**settings),
                                       providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        for (name, probe), (_, ref) in zip(probes, expected):
            try:
                compare_classification(ref, session.run(None, {input_name: probe.numpy()})[0])
            except ValueError as exc:
                raise ValueError(f"최종 FP32 후보 재검증 실패 ({name}): {exc}") from exc
        model = copy.deepcopy(model)
        model.inference_optimization = {**getattr(model, "inference_optimization", {}),
            "fallback": graph, "compute_precision": "float32", "io_precision": "float32",
            "classification_policy": SYNTHETIC_POLICY}
        report = {"policy": SYNTHETIC_POLICY, "image_count": 0,
                  "probe_count": len(probes),
                  "criteria": {"top1_equal": True, "probability_atol": PROBABILITY_ATOL,
                               "minimum_margin_error_ratio": 2,
                               "minimum_probability_margin": MINIMUM_PROBABILITY_MARGIN},
                  "scope": "deterministic_synthetic_probes_only",
                  "input_domain": "normalized_pixels_0_to_1",
                  "custom_thresholds_validated": False,
                  "selected": selected, "attempts": attempts}
        return model, settings, report
    finally:
        if best_path.exists():
            best_path.unlink()


def collect_image_corpus(directory, class_names):
    """Collect local comparison images without pretending they are accuracy labels.

    ONNX export compares the PyTorch and ONNX outputs for the same pixels.  It
    does not score the prediction against the directory name, so a flat image
    folder is valid and a class with no project data cannot be required here.
    Class-shaped folders are still counted and recorded as validation scope.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("실제 이미지 검증 폴더가 없습니다")
    names = list(class_names or [])
    if any(not isinstance(name, str) or not name or Path(name).name != name for name in names):
        raise ValueError("검증 클래스 이름이 잘못되었습니다")
    records = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not records:
        raise ValueError("검증 이미지가 없습니다")
    counts = {name: 0 for name in names}
    unlabeled = 0
    for file in records:
        folders = set(file.relative_to(root).parts[:-1])
        matched = [name for name in names if name in folders]
        if matched:
            counts[matched[0]] += 1
        else:
            unlabeled += 1
    return records, {
        "class_image_counts": counts,
        "unrepresented_classes": [name for name, count in counts.items() if count == 0],
        "unlabeled_image_count": unlabeled,
        "layout": "flat_or_unlabeled" if unlabeled == len(records) else "class_folders",
    }


def collect_images(directory, class_names):
    """Backward-compatible file-only view used by GUI folder discovery."""
    return collect_image_corpus(directory, class_names)[0]


def export_validated_fp32(reference, spec, path, dummy, *, validation_dir,
                          opset, dynamic_batch, log, allow_precision_fallback=False):
    import onnxruntime as ort
    from models.efficientnet import prepare_for_inference, prepare_spatial_mean_export
    from export.export_onnx import export_to_onnx, create_inference_config
    from runtime.onnx_classifier import ImageClassifier
    from runtime.onnx_session import cpu_session_options
    from dataset.opencv_preprocess import read_image

    dummy = classification_image_probe(dummy.shape, spec["preprocessing"])
    files, corpus = collect_image_corpus(validation_dir, spec["class_names"])
    config = create_inference_config(Path(path).parent, "classify", spec["num_classes"],
        (spec["input_height"], spec["input_width"]), spec["in_channels"], Path(path).name,
        class_names=spec["class_names"], preprocessing=spec["preprocessing"], backend="efficientnet",
        config_filename=".validation-config.json", architecture=reference.architecture,
        model_config=reference.checkpoint_config())
    processor = ImageClassifier(config)
    expected, hashes = [], []
    missing = corpus["unrepresented_classes"]
    if corpus["layout"] == "flat_or_unlabeled":
        scope = " | 평면 폴더: 클래스별 장수는 구분하지 않음"
    else:
        scope = (f" | 비교 이미지 0장 클래스 제외: {', '.join(missing)}" if missing else "")
    log(f"실제 이미지 ONNX 출력 검증: {len(files)}장{scope}. "
        "PyTorch·ONNX 판정 일치·확률 오차 0.1%p 이하 검사")
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        for file in files:
            pixels = read_image(file, spec["in_channels"])
            hashes.append(hashlib.sha256(pixels.tobytes()).hexdigest())
            expected.append(reference(torch.from_numpy(processor.preprocess(pixels))).numpy().copy())
        # Direct callers may still supply a Gaussian tracing tensor. It is not
        # evidence about deployable images; use bounded pixels for verification.
        center, center_pixels = _uint8_center_probe(dummy.shape, processor)
        probes = [("seeded", dummy), ("uint8_center", center)]
        if dynamic_batch:
            probes.append(("batch2", dummy.repeat(2, 1, 1, 1)))
        probe_reference = [reference(probe).numpy().copy() for _, probe in probes]

    class Runtime(ImageClassifier):
        def logits(self, tensor):
            self.last_logits = self.session.run(None, {self.input_name: tensor})[0]
            return self.last_logits

    fused = prepare_for_inference(reference)
    def candidates():
        yield "fused_fp32", fused
        yield "unfused_fp32", reference
        if winner is None:
            log("기존 FP32 후보 실패 · 공간 평균을 가로·세로로 나누어 원본 체크포인트와 재검증합니다.")
            for graph, model in _spatial_mean_candidates(reference, fused):
                yield graph, model
                if winner is not None:
                    break
        if winner is None and allow_precision_fallback:
            log("FP32 검증 실패 · 공간 평균의 블록 합만 고정밀로 누적한 후보를 같은 이미지로 검사합니다.")
            for graph, model in (("block_mean_mixed_fused", fused), ("block_mean_mixed_unfused", reference)):
                yield graph, prepare_spatial_mean_export(model, block_dtype=torch.float64)
                if winner is not None:
                    break

    available_threads = max(1, torch.get_num_threads())
    profiles = [(level, threads) for level in ("all", "basic", "disabled")
                for threads in dict.fromkeys((min(4, available_threads), min(2, available_threads), 1))]
    attempts, winner, best_key = [], None, (True, float("inf"))
    best_path = Path(path).with_name(".validated-fp32.onnx")
    for graph, candidate in candidates():
        precision = getattr(candidate, "inference_optimization", {}).get("compute_precision", "float32")
        try:
            export_to_onnx(candidate, dummy, path, opset, dynamic_batch,
                           constant_folding=graph in {"fused_fp32", "spatial_mean_fused_fp32", "block_mean_fused_fp32", "block_mean_mixed_fused"})
        except Exception as exc:
            attempts.append({"graph": graph, "passed": False, "checking": "graph_export",
                             "reason": str(exc), "real_images_checked": 0})
            log(f"그래프 생성 실패 {graph}: {exc}")
            continue
        for level, threads in profiles:
            settings = {"graph_optimization_level": level, "num_threads": threads}
            row = {"graph": graph, **settings, "compute_precision": precision, "passed": False, "real_images_checked": 0}
            runtime = None
            try:
                runtime = Runtime(config)
                runtime.session = ort.InferenceSession(str(path), cpu_session_options(**settings), providers=["CPUExecutionProvider"])
                runtime.input_name = runtime.session.get_inputs()[0].name
                probability_error, logit_error = 0., 0.
                row["checking"] = "warmup"
                for _ in range(3):
                    seeded_logits = runtime.logits(dummy.numpy())
                times = []
                for index, file in enumerate(files):
                    row["checking"] = f"image_{index + 1}"
                    row["image_file"] = file.relative_to(validation_dir).as_posix()
                    pixels = read_image(file, spec["in_channels"])
                    if hashlib.sha256(pixels.tobytes()).hexdigest() != hashes[index]:
                        raise ValueError("검증 중 이미지가 변경되었습니다")
                    result = runtime.predict_rgb(pixels)
                    row["real_images_checked"] += 1
                    detail = compare_classification(expected[index], runtime.last_logits, class_names=spec["class_names"])
                    probability_error = max(probability_error, detail["max_probability_error"])
                    logit_error = max(logit_error, detail["max_logit_error"])
                    times.append(result["total_ms"])
                    row.pop("image_file")
                    # Reject a failing pixel probe after one real image, before
                    # paying for the rest of a large corpus for every profile.
                    if index == 0:
                        for (name, probe), ref in zip(probes, probe_reference):
                            row["checking"] = name
                            actual = seeded_logits if name == "seeded" else runtime.logits(probe.numpy())
                            detail = compare_classification(ref, actual, class_names=spec["class_names"])
                            probability_error = max(probability_error, detail["max_probability_error"])
                            logit_error = max(logit_error, detail["max_logit_error"])
                median, p95 = float(np.median(times)), float(np.percentile(times, 95))
                row.update(passed=True, image_count=len(files), max_probability_error=probability_error,
                           max_logit_error=logit_error, pipeline_median_ms=median, pipeline_p95_ms=p95,
                           pipeline_max_ms=float(max(times)))
                row.pop("checking", None)
                # Prefer meeting the observed per-image target, then lower p95.
                key = (row["pipeline_max_ms"] > 8., p95)
                if key < best_key:
                    shutil.copyfile(path, best_path)
                    winner, best_key = (graph, candidate, settings, dict(row)), key
                log(f"후보 {graph}/{level}/{threads}T: 모든 이미지 판정 일치, 전체 처리 중앙값 {median:.2f}ms / p95 {p95:.2f}ms")
            except Exception as exc:
                row["reason"] = str(exc)
                label = row.get("image_file") or row.get("checking", "세션 초기화")
                log(f"후보 제외 {graph}/{level}/{threads}T · 입력 {label} · "
                    f"실제 이미지 검사 {row['real_images_checked']}/{len(files)}장: {exc}")
            finally:
                runtime = None  # Do not keep idle ORT thread pools alive while profiling.
                attempts.append(row)
    if winner is None:
        best_path.unlink(missing_ok=True)
        checked = max((row["real_images_checked"] for row in attempts), default=0)
        tried = "FP32·고정밀" if allow_precision_fallback else "FP32"
        raise ClassificationValidationError(
            f"실제 이미지 분류 검증을 통과한 {tried} 후보가 없습니다. 후보당 실제 이미지 검사 최대 {checked}/{len(files)}장.",
            attempts, policy="classification_dataset_v1", image_count=len(files))
    graph, model, settings, result = winner
    shutil.copyfile(best_path, path)
    best_path.unlink()
    # Reopen the exact chosen artifact and verify every image once more.
    runtime = Runtime(config)
    runtime.session = ort.InferenceSession(str(path), cpu_session_options(**settings), providers=["CPUExecutionProvider"])
    runtime.input_name = runtime.session.get_inputs()[0].name
    for (name, probe), ref in zip(probes, probe_reference):
        try:
            compare_classification(ref, runtime.logits(probe.numpy()), class_names=spec["class_names"])
        except ValueError as exc:
            raise ValueError(f"최종 ONNX 재검증 실패 · 합성 입력 {name}: {exc}") from exc
    for index, file in enumerate(files):
        pixels = read_image(file, spec["in_channels"])
        if hashlib.sha256(pixels.tobytes()).hexdigest() != hashes[index]:
            raise ValueError("최종 검증 중 이미지가 변경되었습니다")
        try:
            compare_classification(expected[index], runtime.logits(processor.preprocess(pixels)), class_names=spec["class_names"])
        except ValueError as exc:
            raise ValueError(f"최종 ONNX 재검증 실패 · 이미지 {file.name}: {exc}") from exc
    # Normalized zero can correspond to fractional 8-bit pixels. Keep a
    # diagnostic for tensor callers without certifying those inputs as images.
    diagnostic = {"same_as_uint8_center": True}
    shape = (1, spec["in_channels"], 1, 1)
    original_center = classification_center_probe(shape, spec["preprocessing"])
    if not torch.equal(original_center, center[:1, :, :1, :1]):
        probe = original_center.expand_as(dummy).contiguous()
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
            ref = reference(probe).numpy()
        actual = runtime.logits(probe.numpy())
        try:
            diagnostic = {"same_as_uint8_center": False, "passed": True,
                          **compare_classification(ref, actual, class_names=spec["class_names"])}
        except ValueError as exc:
            diagnostic = {"same_as_uint8_center": False, "passed": False, "reason": str(exc)}
            log(f"참고 · 8비트 이미지로 만들 수 없는 정규화 중심 텐서: {exc}")
    report = {"policy": "classification_dataset_v1", "image_count": len(files),
              "probe_policy": "classification_dataset_uint8_probes_v1", "input_domain": "normalized_uint8_images",
              "center_pixel_values": center_pixels, "normalized_center_diagnostic": diagnostic,
              "criteria": {"top1_equal": True, "probability_atol": PROBABILITY_ATOL,
                           "minimum_margin_error_ratio": 2},
              "dataset_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
              "corpus_coverage": corpus,
              "scope": "provided_images_and_synthetic_probes", "custom_thresholds_validated": False,
              "selected": result, "attempts": [{k: v for k, v in row.items() if k != "image_file"} for row in attempts],
              "latency_scope": "preprocess_inference_postprocess_excluding_file_decode",
              "target_ms": 8., "target_metric": "max_observed",
              "target_met": result["pipeline_max_ms"] <= 8.}
    # Reference is never mutated, including its metadata.
    import copy
    model = copy.deepcopy(model)
    model.inference_optimization = {**getattr(model, "inference_optimization", {}),
        "fallback": graph, "compute_precision": result["compute_precision"], "io_precision": "float32"}
    return model, settings, report
