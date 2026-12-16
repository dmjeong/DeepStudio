"""Compare ONNX graphs across CPU runtimes, precisions, and thread counts."""

import json
import re
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

import cv2
import numpy as np
from export.benchmark_ramp import precision_kind, supports_ramp
from dataset.center_crop import center_crop_box
from runtime.onnx_session import cpu_session_options, deployment_session_settings
from dataset.opencv_preprocess import convert_channels, require_native_region, resize


_BACKENDS = {"onnxruntime": "ONNX Runtime", "openvino": "OpenVINO"}
DEFAULT_STAGE_TIMEOUT = 60


class BenchmarkStepTimeout(TimeoutError):
    """The native worker did not report its next stage before the deadline."""


def _step_process(operation, args, kwargs, workspace, sender):
    import os
    import tempfile

    # Native libraries and any exporter children use the same disposable workspace.
    if workspace is not None:
        tempfile.tempdir = workspace
        for name in ("TEMP", "TMP", "TMPDIR"):
            os.environ[name] = workspace
    with sender:
        try:
            result = operation(*args, **kwargs, progress=lambda text: sender.send(("progress", text)))
        except Exception as error:
            sender.send(("error", f"{type(error).__name__}: {error}"))
        else:
            sender.send(("result", result))


def _run_step(operation, *args, stage, progress, timeout, cancelled, workspace, **kwargs):
    """Own exactly one process so cancellation or a hung runtime cannot block the next row."""
    if cancelled():
        raise InterruptedError("CPU 비교를 중단했습니다.")
    progress(stage)
    if timeout is None:
        return operation(*args, **kwargs, progress=progress)

    ctx = get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    with receiver, sender:
        child_workspace = str(workspace) if workspace is not None else None
        child = ctx.Process(target=_step_process, args=(operation, args, kwargs, child_workspace, sender))
        child.start()
        sender.close()
        deadline = monotonic() + timeout
        final_message = False
        try:
            while not cancelled():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise BenchmarkStepTimeout(f"{stage} · {timeout:g}초 동안 완료되지 않았습니다.")
                if not receiver.poll(min(remaining, .05)):
                    continue
                try:
                    event, value = receiver.recv()
                except EOFError:
                    child.join(timeout=.25)
                    raise RuntimeError(f"{stage} · 작업 프로세스 종료 코드 {child.exitcode}") from None
                if event == "progress":
                    stage = value
                    deadline = monotonic() + timeout
                    progress(value)
                else:
                    final_message = True
                    if event == "error":
                        raise RuntimeError(f"{stage} · {value}")
                    return value
            raise InterruptedError("CPU 비교를 중단했습니다.")
        finally:
            if final_message:
                child.join(timeout=.25)
            if child.is_alive():
                child.kill()
            child.join()
            child.close()


def _export_reference(checkpoint, workspace, *, progress):
    from export.export_onnx import export_checkpoint

    export = dict(checkpoint)
    source = export.pop("checkpoint_path")
    result = export_checkpoint(source, Path(workspace) / "reference.onnx", **export, log=progress)
    return result["config_path"]


def run_desktop_benchmark(options, workspace, *, log, on_row, cancelled):
    settings = dict(options)
    checkpoint = settings.pop("checkpoint_export", None)
    timeout = settings.pop("stage_timeout", DEFAULT_STAGE_TIMEOUT)
    run_step = partial(_run_step, timeout=timeout, cancelled=cancelled, workspace=workspace)
    if checkpoint and not settings["fp32_path"]:
        settings["fp32_path"] = run_step(
            _export_reference, checkpoint, workspace,
            stage="선택한 체크포인트에서 비교용 FP32 ONNX 생성 중", progress=log,
        )
    return benchmark_precisions(**settings, log=log, on_row=on_row, cancelled=cancelled,
                                stage_timeout=timeout, workspace=workspace, profile_operators=True)


def parse_thread_counts(text):
    fields = [part.strip() for part in text.split(",")]
    if not all(re.fullmatch(r"[0-9]{1,3}", part) for part in fields):
        raise ValueError("CPU 스레드 수를 쉼표로 구분해 입력하세요. 예) 1, 2, 4, 8")
    return _thread_counts(tuple(map(int, fields)))


def _thread_counts(counts):
    if not counts or any(type(n) is not int or not 0 <= n <= 256 for n in counts):
        raise ValueError("CPU 스레드 수는 0(자동)~256 사이여야 합니다.")
    return tuple(dict.fromkeys(counts))


def _manifest(path, precision, reference=None):
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not cfg.get("cpp_supported") or cfg.get("encryption"):
        raise ValueError("암호화하지 않은 C++ 배포용 ONNX 설정 JSON을 선택하세요.")
    export = cfg.get("export", {})
    declared = precision_kind(export)
    if declared != precision:
        raise ValueError(f"설정 파일의 정밀도가 {precision}과 다릅니다 ({declared}).")
    fields = ("task", "backend", "input_channels", "input_height", "input_width", "num_classes",
              "class_names", "normalize_mean", "normalize_std", "preprocessing", "postprocessing", "patches")
    if (precision == "ramp" and reference and cfg.get("architecture") and reference.get("architecture")
            and cfg["architecture"] != reference["architecture"]):
        raise ValueError("FP32와 RAMP의 모델 구조가 다릅니다. 같은 모델의 배포 JSON을 선택하세요.")
    if reference and any(cfg.get(key) != reference.get(key) for key in fields):
        raise ValueError("FP32와 모델 입출력·전처리·판정 설정이 다릅니다. 같은 모델의 내보내기 파일을 선택하세요.")
    return cfg


def _read_image(path):
    flags = cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None or image.size == 0:
        raise ValueError(f"이미지 읽기 실패: {path.name}")
    return image


def _rgb_region(image, preprocessing):
    x, y, right, bottom = center_crop_box((image.shape[1], image.shape[0]), preprocessing.get("center_crop"))
    region = image[y:bottom, x:right]
    if region.ndim == 3:
        return cv2.cvtColor(region, cv2.COLOR_BGR2RGB if region.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
    return region


def _tensor(cfg, image):
    size = (cfg["input_height"], cfg["input_width"])
    native = (cfg.get("preprocessing") or {}).get("original_size_region")
    if native is None:
        pixels = resize(image, size)
    else:
        require_native_region(image, native)
        if tuple(native) != size[::-1]:
            raise ValueError("원본 판정 영역과 모델 입력 크기가 다릅니다.")
        pixels = image
    scale = 65535 if pixels.dtype == np.uint16 else 255
    pixels = pixels.reshape(*pixels.shape[:2], cfg["input_channels"]).astype(np.float32) / scale
    pixels = (pixels - np.asarray(cfg["normalize_mean"], np.float32)) / np.asarray(cfg["normalize_std"], np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def _classification_tensors(cfg, image):
    from dataset.native_patches import scaled_image, tiles, validate_patches

    pixels = convert_channels(_rgb_region(image, cfg["preprocessing"]), cfg["input_channels"])
    patches = validate_patches(cfg.get("patches"), "classify")
    if patches:
        for tile, _ in tiles(scaled_image(pixels, patches), patches):
            yield _tensor(cfg, tile)
    else:
        yield _tensor(cfg, pixels)


class _OpenVINOSession:
    def __init__(self, model_path, input_name, output_names, shape, threads, *, profiling=False):
        try:
            import openvino as ov
        except ImportError as error:
            raise RuntimeError("OpenVINO를 불러올 수 없습니다. 앱 빌드 또는 Python 환경의 OpenVINO 설치를 확인하세요.") from error
        from runtime.openvino_session import compile_cpu_model

        core = ov.Core()
        if "CPU" not in core.available_devices:
            raise RuntimeError("OpenVINO CPU 실행기를 찾을 수 없습니다.")
        model = (core.read_model(model_path, b"") if isinstance(model_path, bytes)
                 else core.read_model(str(model_path)))
        if len(model.outputs) != len(output_names):
            raise ValueError("OpenVINO 모델의 출력 개수가 설정 JSON과 다릅니다.")
        if shape is None:
            self.input_names = [next((name for name in input_name if name in port.get_names()), None)
                                for port in model.inputs]
            if None in self.input_names or len(set(self.input_names)) != len(self.input_names):
                raise ValueError("OpenVINO SAM2 디코더의 입력 이름이 설정 JSON과 다릅니다.")
        else:
            if len(model.inputs) != 1 or input_name not in model.input().get_names():
                raise ValueError("OpenVINO 모델의 입력 이름이 설정 JSON과 다릅니다.")
            self.input_names = [input_name]
            inp = model.input()
            input_shape = inp.get_partial_shape()
            if (inp.get_element_type() != ov.Type.f32 or input_shape.rank.is_dynamic
                    or input_shape.rank.get_length() != 4 or not input_shape.compatible(ov.PartialShape(shape))):
                raise ValueError("OpenVINO 모델의 NCHW 입력 크기 또는 FP32 타입이 설정 JSON과 다릅니다.")
            if input_shape.is_dynamic:
                model.reshape({inp: shape})
        # Read the original names before compilation, then fetch by output index.
        indices = {name: [index for index, port in enumerate(model.outputs) if name in port.get_names()]
                   for name in output_names}
        if (any(len(candidates) != 1 for candidates in indices.values())
                or len({candidates[0] for candidates in indices.values()}) != len(output_names)
                or any(port.get_element_type() != ov.Type.f32 for port in model.outputs)):
            raise ValueError("OpenVINO 모델의 출력 이름 또는 FP32 타입이 설정 JSON과 다릅니다.")
        self.compiled_model, settings = compile_cpu_model(core, model, threads, profiling=profiling)
        self.request = self.compiled_model.create_infer_request()
        self.indices = {name: candidates[0] for name, candidates in indices.items()}
        self.detail = (f"OpenVINO {ov.__version__.split('-')[0]} · {settings['device']} · "
                       f"실제 스레드 {settings['INFERENCE_NUM_THREADS']} · 스트림 {settings['NUM_STREAMS']} · FP32 힌트")

    def run(self, names, feed):
        # The inference request reuses output buffers between calls and tiles.
        self.request.infer({i: feed[name] for i, name in enumerate(self.input_names)},
                           share_inputs=True, share_outputs=True)
        return [self.request.get_output_tensor(self.indices[name]).data.copy() for name in names]


class _Runner:
    """Time CPU runtime calls inside one image, including every tile."""

    def __init__(self, config_path, cfg, threads, backend, *, profile_dir=None, graph_data=None):
        self.cfg = cfg
        self.names = cfg.get("output_names") or [cfg["output_name"]]
        model_dir = Path(config_path).parent
        def graph(name):
            return graph_data[name] if graph_data is not None else model_dir / name

        model = graph(cfg["model_path"])
        self.decoder = None
        if cfg["backend"] == "sam2":
            graphs = cfg["contracts"]["graphs"]
            model = graph(graphs["encoder"]["file"])
            self.names = graphs["encoder"]["outputs"]
            self.decoder_cfg = graphs["decoder"]
        shape = [1, cfg["input_channels"], cfg["input_height"], cfg["input_width"]]
        self.model_seconds = 0.0
        self.model_runs = 0
        if backend == "openvino":
            self.session = _OpenVINOSession(model, cfg["input_name"], self.names, shape, threads,
                                            profiling=profile_dir is not None)
            self.detail = self.session.detail
            if cfg["backend"] == "sam2":
                decoder = self.decoder_cfg
                self.decoder = _OpenVINOSession(graph(decoder["file"]), tuple(decoder["inputs"].values()),
                                                decoder["outputs"], None, threads, profiling=profile_dir is not None)
                self.decoder_input_names = self.decoder.input_names
            return

        import onnxruntime as ort

        settings = deployment_session_settings(cfg)
        settings["num_threads"] = threads
        options = cpu_session_options(**settings)
        if profile_dir is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_dir / "model")
        self.session = ort.InferenceSession(model if isinstance(model, bytes) else str(model), options,
                                            providers=["CPUExecutionProvider"])
        if cfg["backend"] == "sam2":
            if profile_dir is not None:
                options.profile_file_prefix = str(profile_dir / "decoder")
            decoder_source = graph(self.decoder_cfg["file"])
            self.decoder = ort.InferenceSession(decoder_source if isinstance(decoder_source, bytes) else str(decoder_source),
                                                options, providers=["CPUExecutionProvider"])
            self.decoder_input_names = [item.name for item in self.decoder.get_inputs()]
        self.detail = f"ONNX Runtime {ort.__version__} · CPUExecutionProvider · 그래프 최적화 {settings['graph_optimization_level']}"
        compute_precision = cfg.get("export", {}).get("compute_precision", "float32")
        if compute_precision != "float32":
            self.detail += f" · 내부 연산 {compute_precision}"
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != cfg["input_name"] or inputs[0].type != "tensor(float)"
                or len(inputs[0].shape) != 4
                or any(isinstance(v, int) and v != size for v, size in zip(inputs[0].shape, shape))
                or [o.name for o in outputs] != self.names or any(o.type != "tensor(float)" for o in outputs)):
            raise ValueError("ONNX와 JSON의 텐서 이름, 입력 크기 또는 FP32 입출력 계약이 다릅니다.")

    def run(self, names, feed, *, session=None):
        start = perf_counter()
        runtime = session if session is not None else self.session
        outputs = runtime.run(names, feed)
        self.model_seconds += perf_counter() - start
        self.model_runs += 1
        return outputs

    def _infer(self, tensor):
        outputs = self.run(self.names, {self.cfg["input_name"]: tensor})
        if not all(np.isfinite(value).all() for value in outputs):
            raise ValueError("ONNX 출력에 NaN/Inf가 있습니다.")
        return outputs

    def predict(self, path, *, decoded=None, defects=False, segment_maps=False):
        cfg = self.cfg
        task = cfg["task"]
        if task == "detect":
            from export.detection_quantization import DetectionInputs, _predict
            return _predict(cfg, self, DetectionInputs(cfg, path))

        image = _read_image(path) if decoded is None else decoded
        prep = cfg["preprocessing"]
        if self.decoder is not None:
            return self._sam2_prediction(image, defects=defects, segment_maps=segment_maps)
        if task == "classify":
            logits = None
            for tensor in _classification_tensors(cfg, image):
                part = self._classification_logits(tensor)
                logits = part if logits is None else np.maximum(logits, part)
            probabilities = np.exp(logits.astype(np.float64) - np.max(logits))
            return int(np.argmax(logits)), probabilities / probabilities.sum()
        if task == "segment" and prep.get("whole_image"):
            from export.quantize_onnx import judgement_region, preprocess
            region = judgement_region(cfg, image)
            if region is None:
                raise ValueError(f"이미지가 판정 영역보다 작습니다: {path.name}")
            width, height = prep["whole_image"]["scaled"]
            output = self._infer(preprocess(cfg, region))[0]
            if output.shape != (1, cfg["num_classes"], cfg["input_height"], cfg["input_width"]):
                raise ValueError("분할 ONNX 출력 크기가 설정과 다릅니다.")
            offset = center_crop_box(image.shape[1::-1], prep.get("center_crop"))[:2] if defects else None
            return _mask(output[0, :, :height, :width], cfg, region.shape[1::-1], defect_offset=offset,
                         segment_maps=segment_maps)

        if task == "segment" or (task == "anomaly" and cfg["backend"] == "dinomaly" and prep.get("tiling")):
            from runtime.dense_deployment import predict_dense
            result = predict_dense(cfg, image, self._infer)
            if task == "segment":
                crop = prep.get("center_crop")
                size = (crop["width"], crop["height"]) if crop else (image.shape[1], image.shape[0])
                offset = center_crop_box(image.shape[1::-1], crop)[:2] if defects else None
                return _mask(result, cfg, size, probabilities=True, defect_offset=offset, segment_maps=segment_maps)
            return float(result.max())

        image = _rgb_region(image, prep)
        if image.dtype == np.uint16 and cfg["backend"] == "patchcore" and cfg["input_channels"] == 3:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = convert_channels(image, cfg["input_channels"])
        tensor = _tensor(cfg, image)
        outputs = self._infer(tensor)
        if cfg["backend"] in {"patchcore", "dinomaly"}:
            if outputs[0].shape != (1,) or len(outputs) != 2 or outputs[1].ndim != 4:
                raise ValueError("이상 탐지 ONNX 출력 크기가 설정과 다릅니다.")
            return float(outputs[0][0])
        if cfg["backend"] == "custom" and outputs[0].shape == tensor.shape:
            if cfg.get("schema_version") == 9:
                from runtime.dense_deployment import reconstruction_mse_map
                return float(reconstruction_mse_map(cfg, tensor, outputs[0]).mean(dtype=np.float64))
            return float(np.abs(tensor - outputs[0]).mean())
        raise ValueError("지원하지 않는 이상 탐지 출력 형식입니다.")

    def _sam2_prediction(self, image, *, defects=False, segment_maps=False):
        cfg = self.cfg
        pixels = convert_channels(_rgb_region(image, cfg["preprocessing"]), 3)
        embeddings = self._infer(_tensor(cfg, pixels))
        height, width = pixels.shape[:2]
        mask_h, mask_w = cfg["contracts"]["mask_size"]
        values = {
            **dict(zip(self.names, embeddings)),
            "point_coords": np.array([[[cfg["input_width"] / 2, cfg["input_height"] / 2]]], dtype=np.float32),
            "point_labels": np.ones((1, 1), dtype=np.int64),
            "mask_input": np.zeros((1, 1, mask_h, mask_w), dtype=np.float32),
            "has_mask_input": np.zeros((1,), dtype=np.float32),
            "orig_im_size": np.array([height, width], dtype=np.float32),
        }
        names = self.decoder_cfg["inputs"]
        feed = {names[key]: value for key, value in values.items() if names.get(key) in self.decoder_input_names}
        logits, scores = self.run(self.decoder_cfg["outputs"], feed, session=self.decoder)
        if not np.isfinite(logits).all() or not np.isfinite(scores).all():
            raise ValueError("SAM2 디코더 출력에 NaN/Inf가 있습니다.")
        logit = logits[0, int(scores[0].argmax())]
        mask = (logit > 0).astype(np.uint8)
        if defects or segment_maps:
            from scipy.special import expit
            from core.sam2_automatic import mask_class_names

            foreground = expit(logit.astype(np.float32))
            probabilities = np.stack([1 - foreground, foreground])
            if segment_maps:
                return mask, probabilities
            offset = center_crop_box(image.shape[1::-1], cfg["preprocessing"].get("center_crop"))[:2]
            # The SAM2 bundle counts foreground labels, but mask IDs also include background.
            labels = mask_class_names(cfg.get("foreground_label"))
            return mask, _defect_findings(mask, probabilities,
                                         {**cfg, "class_names": labels, "num_classes": len(labels)},
                                         (width, height), offset)
        return mask, None

    def _classification_logits(self, tensor):
        value = self._infer(tensor)[0]
        if value.shape != (1, self.cfg["num_classes"]):
            raise ValueError("분류 ONNX 출력 클래스 수가 설정과 다릅니다.")
        return value[0]


def _mask(values, cfg, size, *, probabilities=False, defect_offset=None, segment_maps=False):
    from core.segment_defects import judge, planar_argmax

    mask = planar_argmax(values)
    rules = cfg.get("postprocessing", {}).get("defect_rules")
    if not rules and defect_offset is None and not segment_maps:
        return mask, None

    if not probabilities:
        values = np.exp(values - values.max(0, keepdims=True))
        values /= values.sum(0, keepdims=True)
    if segment_maps:
        # Desktop review matches components once, after loading the ground truth.
        return mask, values
    findings = _defect_findings(mask, values, cfg, size, defect_offset or (0, 0))
    if defect_offset is not None:
        return mask, findings
    return mask, bool(judge(findings)["kept"])


def _defect_findings(mask, probabilities, cfg, size, offset, *, labels=None, truth=None):
    from core.segment_defects import analyze_segmentation

    findings = analyze_segmentation(mask, probabilities, size=size, labels=labels, truth=truth, class_names=cfg["class_names"],
                                    num_classes=cfg["num_classes"], offset=offset)
    rules = cfg.get("postprocessing", {}).get("defect_rules")
    if rules:
        findings["defect_rules"] = {
            "min_area": rules["min_area"], "min_score": rules["min_score"],
            "per_class": {rule["class_name"]: rule for rule in rules.get("classes", [])},
        }
    return findings


def _comparison(cfg, expected, actual):
    task = cfg["task"]
    if task == "detect":
        from export.detection_quantization import _pair_detections
        ious, _ = _pair_detections(expected, actual)
        return len(expected) - len(ious), len(actual) - len(ious), int(bool(expected) != bool(actual))
    if task == "segment":
        (a, left), (b, right) = expected, actual
        if a.shape != b.shape:
            raise ValueError("비교할 분할 마스크의 크기가 다릅니다.")
        fg = (a != 0) | (b != 0)
        return int((a == b).sum()), a.size, int(((a == b) & fg).sum()), int(fg.sum()), int(left != right)
    if task == "classify":
        return int(expected[0] != actual[0]), float(np.abs(expected[1] - actual[1]).max())
    threshold = cfg["postprocessing"]["threshold"]
    return int((expected >= threshold) != (actual >= threshold)), abs(expected - actual)


def _summarize(cfg, comparisons):
    if not comparisons:
        return "기준"
    task = cfg["task"]
    totals = np.sum(comparisons, axis=0)
    if task == "detect":
        lost, gained, changed = map(int, totals)
        return f"박스 누락 {lost} · 추가 {gained} · 판정 변경 {changed}장"
    if task == "segment":
        same, count, fg_same, fg_count, changed = totals
        foreground = f"{fg_same / fg_count:.2%}" if fg_count else "전경 없음"
        verdict = f" · 판정 변경 {int(changed)}장" if cfg.get("postprocessing", {}).get("defect_rules") else ""
        return f"픽셀 일치 {same / count:.2%} · 전경 일치/합집합 {foreground}{verdict}"
    changed = int(totals[0])
    error = max(row[1] for row in comparisons)
    if task == "classify":
        return f"Top-1 변경 {changed}장 · 확률차 최대 {100 * error:.3f}%p"
    return f"판정 변경 {changed}장 · 점수차 최대 {error:.5g}"


def _measure(path, cfg, threads, backend, paths, warmup, repeats, *, reference, baseline, cache, progress,
             cancelled=lambda: False, mask_paths=None, class_labels=None):
    runner = _Runner(path, cfg, threads, backend)
    total_ms, model_ms, comparisons = [], [], []
    for index in range(warmup):
        if cancelled():
            return None
        source = paths[index % len(paths)]
        progress(f"워밍업 {index + 1}/{warmup} · {source.name}")
        runner.predict(source)
    correct = 0
    outputs = [] if reference else None
    matrix = None
    if mask_paths is not None:
        matrix = np.zeros((cfg["num_classes"], cfg["num_classes"]), dtype=np.int64)
    for repeat in range(repeats):
        for index, source in enumerate(paths):
            if cancelled():
                return None
            progress(f"시험 이미지 {index + 1}/{len(paths)} · 반복 {repeat + 1}/{repeats} · {source.name}")
            runner.model_seconds = 0.0
            started = perf_counter()
            prediction = runner.predict(source)
            total_ms.append((perf_counter() - started) * 1000)
            model_ms.append(runner.model_seconds * 1000)
            if repeat == 0:
                if class_labels and class_labels[index] is not None:
                    correct += int(prediction[0] == class_labels[index])
                if matrix is not None:
                    matrix += _mask_confusion(source, mask_paths[index], cfg, prediction[0])
                if reference:
                    if cfg["task"] == "segment":
                        mask, verdict = prediction
                        file = cache / f"fp32-{threads}-{index}.npy"
                        np.save(file, mask, allow_pickle=False)
                        outputs.append((file, verdict))
                    else:
                        outputs.append(prediction)
                elif baseline is not None:
                    expected = baseline[index]
                    if cfg["task"] == "segment":
                        file, verdict = expected
                        expected = (np.load(file, mmap_mode="r", allow_pickle=False), verdict)
                    comparisons.append(_comparison(cfg, expected, prediction))
    metadata = {}
    if matrix is not None:
        from core.segment_defects import class_iou
        by_class = {row["class_name"]: row["iou"] for row in class_iou(matrix, cfg.get("class_names", ()))}
        metadata = {"foreground_miou": float(np.mean(list(by_class.values()))) if by_class else None,
                   "class_iou": by_class, "gt_images": len(paths)}
    quant = cfg.get("export", {}).get("quantization") or {}
    if cfg["task"] == "classify":
        labelled = sum(label is not None for label in (class_labels or ()))
        metadata.update(label_count=labelled, accuracy=correct / labelled if labelled else None)
        if reference or baseline is not None:
            metadata["top1_changes"] = sum(int(c[0]) for c in comparisons)
            metadata["max_probability_error"] = max((float(c[1]) for c in comparisons), default=0.)
    if cfg["task"] in {"segment", "classify"} and quant:
        metadata["calibration"] = {key: quant.get(key) for key in (
            "calibration_images", "calibration_tiles", "range_sha256", "source_sha256", "reduce_range")}
        if quant.get("quality_summary"):
            metadata["ramp_selection"] = quant["quality_summary"]
            metadata["ramp_candidates"] = quant.get("selection")
            metadata["class_names"] = cfg.get("class_names", [])
    if isinstance(quant.get("nodes_to_quantize"), list) and isinstance(quant.get("eligible_nodes"), int):
        metadata["quantized_ops"] = [len(quant["nodes_to_quantize"]), quant["eligible_nodes"]]
    return {
        **metadata,
        "model_file": cfg["model_path"],
        "p50_ms": float(np.median(total_ms)),
        "p95_ms": float(np.percentile(total_ms, 95)),
        "model_p50_ms": float(np.median(model_ms)),
        "model_p95_ms": float(np.percentile(model_ms, 95)),
        "comparison": (_summarize(cfg, comparisons) if reference or baseline is not None
                       else "같은 스레드의 기준 FP32 결과 없음"),
        "outside_model_p50_ms": float(np.median(np.subtract(total_ms, model_ms))),
        "samples": len(total_ms),
        "image_count": len(paths),
        "architecture": cfg.get("architecture") or cfg["backend"],
        "task": cfg["task"],
        "input_shape": [1, cfg["input_channels"], cfg["input_height"], cfg["input_width"]],
        "detail": runner.detail,
    }, outputs


def _mask_confusion(image_path, mask_path, cfg, predicted):
    from core.segment_defects import upsample_labels
    from dataset.spatial_data import load_semantic_mask

    classes = cfg["num_classes"]
    truth, size = load_semantic_mask(image_path, mask_path, classes)
    prep = cfg["preprocessing"]
    crop = prep.get("center_crop")
    if not crop and prep.get("whole_image"):
        w, h = prep["whole_image"]["region"]
        crop = {"width": w, "height": h}
    x, y, right, bottom = center_crop_box(size, crop)
    truth = truth[y:bottom, x:right]
    labels = upsample_labels(predicted, right-x, bottom-y)
    valid = truth != 255
    pairs = truth[valid].astype(np.int64) * classes + labels[valid]
    return np.bincount(pairs, minlength=classes * classes).reshape(classes, classes)


def _select_benchmark_input(fp32_path, image_dir, image_count, *, progress):
    from export.quantize_onnx import deployment_images

    reference = _manifest(fp32_path, "float32")
    return reference, deployment_images(reference, image_dir, image_count, log=progress)


def _prepare_precision(precision, fp32_path, reference, calibration_dir, output, *, progress,
                       cancelled=lambda: False):
    if reference.get("export", {}).get("compute_precision", "float32") != "float32":
        raise ValueError("FP64 보정이 포함된 기준 모델에서 자동 변환할 수 없습니다. 별도 배포 JSON을 선택하세요.")
    if precision == "float16":
        from export.benchmark_fp16 import convert_benchmark_fp16

        return convert_benchmark_fp16(fp32_path, output)
    if not calibration_dir:
        raise ValueError("INT8 JSON 또는 양자화 보정 영상 폴더를 선택하세요.")
    from export.quantize_onnx import quantize_segment

    def calibration_progress(message):
        if cancelled():
            raise InterruptedError("INT8 보정을 취소했습니다.")
        progress(message)

    return quantize_segment(fp32_path, calibration_dir, output_json=output / "int8.json",
                            log=calibration_progress, benchmark_only=True)


def benchmark_precisions(fp32_path, image_dir, *, thread_counts=(1, 2, 4, 8), fp16_path=None, int8_path=None,
                         ramp_path=None, run_ramp=False, mask_dir=None, calibration_dir=None, run_fp16=True, run_int8=True,
                         sensitivity_dir=None, sensitivity_mask_dir=None, image_count=5, repeats=2, warmup=2,
                         backends=("onnxruntime",), log=print, cancelled=lambda: False, on_row=None,
                         stage_timeout=None, workspace=None, profile_operators=False):
    """Benchmark one image at a time, optionally supervising each native operation in a worker."""
    if stage_timeout is not None and not 0 < stage_timeout <= 600:
        raise ValueError("CPU 비교 제한 시간은 0초 초과 600초 이하여야 합니다.")

    counts = _thread_counts(thread_counts)
    if not isinstance(backends, (tuple, list)) or not backends or any(name not in _BACKENDS for name in backends):
        raise ValueError("ONNX Runtime 또는 OpenVINO CPU 실행기를 선택하세요.")
    # ORT FP32 is the common reference when both runtimes are selected.
    backends = tuple(name for name in _BACKENDS if name in backends)
    reference_backend = backends[0]
    if (type(image_count) is not int or image_count < 1 or type(warmup) is not int or warmup < 0
            or type(repeats) is not int or repeats < 1):
        raise ValueError("비교 영상과 반복 횟수는 1 이상, 워밍업 횟수는 0 이상이어야 합니다.")
    run_step = partial(_run_step, timeout=stage_timeout, cancelled=cancelled, workspace=workspace)
    inline_options = {"cancelled": cancelled} if stage_timeout is None else {}
    reference, paths = run_step(_select_benchmark_input, fp32_path, image_dir, image_count,
                                stage="배포 설정과 시험 이미지 확인 중", progress=log)
    semantic = reference["task"] == "segment" and supports_ramp(reference)
    if run_ramp and not supports_ramp(reference):
        raise ValueError("RAMP 비교는 단일 출력 분류·의미 분할 모델에서 지원합니다.")
    metric_options = {}
    if reference["task"] == "classify":
        from export.classification_ramp import folder_label
        labels = [folder_label(p, image_dir, reference.get("class_names", [])) for p in paths]
        if any(label is not None for label in labels):
            metric_options["class_labels"] = labels
    if mask_dir and semantic:
        from dataset.spatial_data import semantic_file_index
        index = semantic_file_index(mask_dir)
        keys = [path.relative_to(Path(image_dir)).with_suffix("") for path in paths]
        for key in keys:
            if key not in index:
                raise ValueError(f"시험 이미지에 대응하는 정답 마스크 없음: {Path(mask_dir) / key}")
        if len(set(keys)) != len(keys):
            raise ValueError("파일명이 같은 시험 이미지가 한 마스크에 중복 대응합니다.")
        gt_paths = [index[key] for key in keys]
        metric_options["mask_paths"] = gt_paths
    rows, baselines = [], {}
    int8_results = {}

    def record(row):
        rows.append(row)
        if on_row is not None:
            on_row(row)

    variants = [("FP32", "float32", fp32_path)]
    if reference["backend"] == "sam2":
        log("SAM2는 FP32에서 인코더와 이미지 중앙의 양성 점 1개에 대한 디코더를 측정합니다.")
    else:
        if run_fp16:
            variants.append(("FP16", "float16", fp16_path))
        if run_int8:
            variants.append(("INT8", "int8", int8_path))
    if run_ramp:
        variants.append(("RAMP", "ramp", ramp_path))
    log(f"{reference.get('architecture') or reference['backend']} · 입력 "
        f"{reference['input_width']}×{reference['input_height']} · "
        f"{len(variants) * len(backends) * len(counts)}개 조합 · "
        f"조합마다 워밍업 {warmup}회, 시험 {len(paths)}장 × {repeats}회")
    with TemporaryDirectory(prefix="dvs-precision-benchmark-", dir=workspace) as scratch:
        temporary = Path(scratch)
        for label, precision, path in variants:
            if cancelled():
                break
            try:
                if precision == "ramp" and not path:
                    from export.benchmark_ramp import create_candidate
                    path = run_step(create_candidate, fp32_path, reference, calibration_dir, temporary, paths,
                                    stage="RAMP 임시 후보 준비", progress=log, sensitivity_dir=sensitivity_dir,
                                    sensitivity_mask_dir=sensitivity_mask_dir, selection_threads=counts[0])
                elif precision == "int8" and not path and run_ramp and not ramp_path:
                    from export.benchmark_ramp import prepare_baseline
                    path = run_step(prepare_baseline, fp32_path, reference, calibration_dir, temporary, paths,
                                    stage="INT8·RAMP 공통 범위 보정 중", progress=log)
                elif not path:
                    stage = "FP16 비교용 그래프 변환 중" if precision == "float16" else "INT8 보정 및 검증 중"
                    path = run_step(_prepare_precision, precision, fp32_path, reference, calibration_dir, temporary,
                                    stage=stage, progress=log, **inline_options)
                cfg = reference if precision == "float32" else _manifest(path, precision, reference)
                if precision == "ramp":
                    digest = cfg["export"].get("quantization", {}).get("source_sha256")
                    if digest:
                        from export.segmentation_mixed_precision import _sha
                        if _sha(Path(fp32_path).parent / reference["model_path"]) != digest:
                            raise ValueError("RAMP 생성에 사용한 FP32 모델과 선택한 기준 모델이 다릅니다.")
            except Exception as error:
                if cancelled():
                    return rows
                status = "시간 초과" if isinstance(error, BenchmarkStepTimeout) else "준비 실패"
                log(f"{label} · {status} · {error}")
                for backend in backends:
                    record({"backend": backend, "precision": label, "threads": None,
                            "status": status, "detail": str(error)})
                continue
            for backend in backends:
                for threads in counts:
                    if cancelled():
                        return rows
                    title = f"{_BACKENDS[backend]} · {label} · CPU 스레드 {threads or '자동'}"
                    row = {"backend": backend, "precision": label, "threads": threads}
                    try:
                        is_reference = precision == "float32" and backend == reference_backend
                        measured = run_step(
                            _measure, path, cfg, threads, backend, paths, warmup, repeats,
                            reference=is_reference, baseline=baselines.get(threads), cache=temporary,
                            stage=f"모델 로딩 중 · {Path(path).name}",
                            progress=lambda step: log(f"{title} · {step}"), **inline_options, **metric_options,
                        )
                        if measured is None:
                            return rows
                        result, outputs = measured
                        if is_reference:
                            baselines[threads] = outputs
                        if cfg.get("export", {}).get("quantization", {}).get("comparison", {}).get("deployment_check_error"):
                            result["detail"] += " · INT8 배포 검증 미통과 (임시 비교)"
                        row.update(result, status="완료")
                        if label == "INT8":
                            int8_results[backend, threads] = row
                        elif label == "RAMP":
                            from export.benchmark_ramp import comparison_note
                            row["ramp_comparison"] = comparison_note(row, int8_results.get((backend, threads)))
                            log(f"{title} · {row['ramp_comparison']}")
                    except Exception as error:
                        if cancelled():
                            return rows
                        status = "시간 초과" if isinstance(error, BenchmarkStepTimeout) else "실행 실패"
                        log(f"{title} · {status} · {error}")
                        row.update(status=status, detail=str(error))
                    if profile_operators and row["status"] == "완료" and not cancelled():
                        from export.precision_profile import profile_first_input
                        try:
                            row["operator_ms"] = run_step(
                                profile_first_input, path, cfg, threads, backend, paths[0], temporary,
                                stage=f"{title} · 별도 실행으로 연산별 시간 분석", progress=log)
                        except Exception as error:
                            row["profile_error"] = str(error)
                    record(row)
    return rows
