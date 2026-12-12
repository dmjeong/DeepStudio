"""Build one disposable, sensitivity-selected QDQ graph for a desktop segmentation comparison."""
import json
from pathlib import Path

import numpy as np

from export.ramp_blocks import POLICY


def precision_kind(export):
    declared = export.get("precision", "float32")
    quant = export.get("quantization") or {}
    if declared == "mixed_int8_fp32" or (
        declared == "int8" and quant.get("policy") in {POLICY, "segmentation_layerwise_jsd_kmeans_v1", "classification_layerwise_jsd_kmeans_v1"}
    ):
        return "ramp"
    return declared


def supports_ramp(cfg):
    return (cfg.get("task") in {"segment", "classify"} and cfg.get("backend") != "sam2"
            and len(cfg.get("output_names") or [cfg.get("output_name")]) == 1)


def _separate_inputs(paths, test_paths):
    used = {Path(p).resolve() for p in test_paths}
    if any(p.resolve() in used for p in paths):
        raise ValueError("RAMP 보정·민감도 측정에는 시험 영상과 겹치지 않는 폴더를 지정하세요.")


def prepare_baseline(fp32_path, cfg, calibration_dir, workspace, test_paths, *, progress):
    """Export the actual all-INT8 baseline and retain its ranges for this comparison only."""
    from export.quantize_onnx import deployment_images, quantize_segment

    if not calibration_dir:
        raise ValueError("RAMP JSON 또는 RAMP 생성용 보정 이미지 폴더를 선택하세요.")
    if cfg.get("export", {}).get("compute_precision", "float32") != "float32":
        raise ValueError("공통 INT8·RAMP 보정에는 FP32 원본 그래프가 필요합니다.")
    root = Path(workspace) / "shared-minmax"
    manifest = root / "int8.json"
    if manifest.is_file():
        return manifest
    paths = deployment_images(cfg, calibration_dir, 16, log=progress)
    _separate_inputs(paths, test_paths)
    root.mkdir(exist_ok=True)
    # An interrupted/failed calibration must never supply a cache to a new attempt.
    (root / "ranges.json").unlink(missing_ok=True)
    progress("INT8·RAMP 공통 MinMax 보정 · 내보내기와 동일한 전체 타일")
    return quantize_segment(fp32_path, calibration_dir, count=16, output_json=manifest,
                            benchmark_only=True, range_workspace=root, log=progress)


def _probe_windows(cfg, path, mask):
    """Align labels and ignore padding in the exact coordinates of model inputs."""
    import cv2
    from dataset.center_crop import center_crop_box
    from runtime.dense_deployment import PreparedWindows, region_pixels
    from export.precision_benchmark import _read_image
    from export.quantize_onnx import judgement_region, preprocess
    from dataset.spatial_data import load_semantic_mask

    image = _read_image(path)
    prep = cfg["preprocessing"]
    whole = prep.get("whole_image")
    if whole:
        region = judgement_region(cfg, image)
        if region is None:
            raise ValueError(f"판정 영역보다 작은 민감도 이미지: {path}")
        pixels = preprocess(cfg, region)[0]
        width, height = whole["scaled"]
        cw, ch = whole["region"]
        crop = {"width": cw, "height": ch}
    else:
        pixels = region_pixels(cfg, image)
        height, width = pixels.shape[1:]
        crop = prep.get("center_crop")
    tiles = PreparedWindows(cfg, pixels)
    labels = np.full(tiles.pixels.shape[1:], 255, np.uint8)
    if mask is None:
        labels[:height, :width] = 0
    else:
        truth, size = load_semantic_mask(path, mask, cfg["num_classes"])
        x, y, right, bottom = center_crop_box(size, crop)
        labels[:height, :width] = cv2.resize(truth[y:bottom, x:right].astype(np.uint8), (width, height),
                                              interpolation=cv2.INTER_NEAREST_EXACT)
    return tiles, labels


def _logits(session, cfg, tensor):
    output = (cfg.get("output_names") or [cfg["output_name"]])[0]
    y = session.run([output], {cfg["input_name"]: tensor})[0]
    if y.shape != (1, cfg["num_classes"], *tensor.shape[-2:]) or not np.isfinite(y).all():
        raise ValueError("민감도 측정에는 입력과 같은 크기의 유한한 분할 로짓이 필요합니다.")
    return y


def _select_probes(cfg, paths, masks, reference, progress):
    """Scan all windows and retain coordinates, not full-sized logits, while ranking."""
    best_by_class, best_by_image = {}, {}
    background = None
    for path in paths:
        tiles, truth = _probe_windows(cfg, path, masks.get(path))
        h, w = tiles.shape
        for i, (y, x) in enumerate(tiles.positions):
            progress(f"RAMP 결함 타일 탐색 · {path.name} · {i+1}/{len(tiles)}")
            labels = truth[y:y+h, x:x+w]
            if path not in masks:
                prediction = _logits(reference, cfg, tiles[i][2]).argmax(1)[0]
                labels = np.where(labels == 255, 255, prediction)
            hist = np.bincount(labels[labels != 255], minlength=cfg["num_classes"])
            if not hist.sum():
                continue
            location = (path, i)
            for c in np.flatnonzero(hist[1:]) + 1:
                if c not in best_by_class or hist[c] > best_by_class[c][0]:
                    best_by_class[c] = (hist[c], location)
            foreground = int(hist[1:].sum())
            if not foreground and background is None:
                background = location
            if path not in best_by_image or foreground > best_by_image[path][0]:
                best_by_image[path] = (foreground, location)
    selected = dict.fromkeys(loc for _, loc in best_by_class.values())
    if background is not None:
        selected[background] = None
    limit = max(4, len(selected))
    for _, loc in sorted(best_by_image.values(), key=lambda item: -item[0]):
        if len(selected) >= limit:
            break
        selected[loc] = None
    if not selected:
        raise ValueError("민감도 폴더에 평가 가능한 픽셀이 없습니다 (255는 무시).")
    probes, targets, outputs = [], [], []
    last = None
    for path, i in sorted(selected):
        if path != last:
            tiles, truth = _probe_windows(cfg, path, masks.get(path))
            last = path
        y, x, tensor, _ = tiles[i]
        h, w = tiles.shape
        logits = _logits(reference, cfg, tensor)
        labels = truth[None, y:y+h, x:x+w].copy()
        if path not in masks:
            labels = np.where(labels == 255, 255, logits.argmax(1)).astype(np.uint8)
        probes.append(tensor.copy())
        outputs.append(logits)
        targets.append(labels)
    return probes, np.concatenate(targets), outputs


def _sensitivity(session, cfg, probes, reference, truth):
    from export.segmentation_mixed_precision import balanced_jsd

    classes = cfg["num_classes"]
    sums = np.zeros(classes, np.float64)
    counts = np.zeros(classes, np.int64)
    for tensor, ref, label in zip(probes, reference, truth):
        out = _logits(session, cfg, tensor)
        # JSD uses FP64 probability arrays. Bound temporary memory on whole-tray inputs.
        block = max(1, 262144 // (classes * label.shape[1]))
        for y in range(0, label.shape[0], block):
            rows = slice(y, y + block)
            labels = label[None, rows, :]
            n = np.bincount(labels[labels != 255], minlength=classes)
            if n.any():
                jsd = balanced_jsd(ref[:, :, rows], out[:, :, rows], labels)["class_jsd"]
                for c in np.flatnonzero(n):
                    sums[c] += jsd[c] * n[c]
                counts += n
    supported = counts > 0
    return float((sums[supported] / counts[supported]).mean())


def _quality(fp32, int8, mixed, names):
    issues = []
    for reference, title, tolerance in ((fp32, "FP32", .01), (int8, "INT8", 0)):
        for base, candidate in zip(reference["per_class"][1:], mixed["per_class"][1:]):
            c = base["class_id"]
            label = names[c] if c < len(names) else str(c)
            if not base["support"]:
                if title == "FP32":
                    issues.append(f"{label} 민감도 표본 없음")
                continue
            for metric in ("iou", "recall"):
                delta = candidate[metric] - base[metric]
                if delta < -tolerance - 1e-12:
                    issues.append(f"{title} 대비 {label} {metric} {delta*100:+.2f}%p")
        if mixed["normal_false_positive_pixels"] > reference["normal_false_positive_pixels"]:
            issues.append(f"{title} 대비 정상 타일 오검 픽셀 증가")
    return issues


def create_candidate(fp32_path, cfg, calibration_dir, workspace, test_paths, *, progress,
                     sensitivity_dir=None, sensitivity_mask_dir=None, selection_threads=None):
    import onnx
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    from export.quantize_onnx import _set_hw, deployment_images, quantization_input
    from export.segmentation_mixed_precision import _session, segmentation_metrics
    from runtime.onnx_session import deployment_session_settings
    from export.ramp_blocks import HEAVY_OPS, BRIDGES, linear_chains, block_policies, inspect_cpu_block
    from dataset.spatial_data import semantic_file_index

    base_path = Path(prepare_baseline(fp32_path, cfg, calibration_dir, workspace, test_paths, progress=progress))
    base = json.loads(base_path.read_text(encoding="utf8"))
    quant = base["export"]["quantization"]
    cache = base_path.parent / "ranges.json"
    if not cache.is_file():
        raise ValueError("RAMP 보정 캐시 공유에는 해당 기능을 제공하는 ONNX Runtime이 필요합니다 (시험 버전 1.29).")
    root = Path(workspace) / "ramp"
    root.mkdir()
    source = Path(fp32_path).parent / cfg["model_path"]
    flexible = base_path.parent / "prepared.onnx"  # Legacy whole-region INT8 calibrates a flexible graph.
    graph_path = flexible if flexible.is_file() else source
    graph = onnx.load(str(graph_path))
    eligible = [n for n in graph.graph.node if n.domain in ("", "ai.onnx") and n.op_type in HEAVY_OPS]
    nodes = {n.name: n.op_type for n in eligible}
    if (len(nodes) < 2 or "" in nodes or len(nodes) != len(eligible)
            or any(n.op_type in ("DequantizeLinear", "QuantizeLinear") for n in graph.graph.node)):
        raise ValueError("RAMP에는 이름이 고유한 Conv·MatMul·Gemm이 2개 이상 있는 FP32 그래프가 필요합니다.")
    allowed = set(nodes)
    if cfg["task"] == "segment" and str(cfg.get("architecture", "")).lower().startswith(("dinov2", "dinov3")):
        allowed = {name for name in allowed if nodes[name] != "Conv"}
    chains = linear_chains(graph.graph, allowed)
    if not chains or len(nodes) < 3:
        raise ValueError("RAMP: 연결된 INT8 연산을 2개 이상 포함하면서 FP32 연산을 남길 구간이 없습니다.")
    del eligible, graph
    probe_dir = Path(sensitivity_dir or calibration_dir)
    paths = deployment_images(cfg, probe_dir, 16, log=progress)
    _separate_inputs(paths, test_paths)
    classify = cfg["task"] == "classify"
    if classify and sensitivity_mask_dir:
        raise ValueError("분류 민감도 정답은 이미지의 클래스 폴더 이름으로 지정하세요.")
    masks = {}
    if sensitivity_mask_dir:
        if probe_dir.resolve() == Path(sensitivity_mask_dir).resolve():
            raise ValueError("민감도 이미지와 정답 마스크는 서로 다른 폴더를 지정하세요.")
        index = semantic_file_index(sensitivity_mask_dir)
        for path in paths:
            key = path.relative_to(probe_dir).with_suffix("")
            if key not in index:
                raise ValueError(f"민감도 정답 마스크 누락: {key}")
            masks[path] = index[key]
    if classify:
        from export.classification_ramp import Ranking
        ranking = Ranking(cfg, paths, probe_dir, source, progress)
        score_node = ranking.sensitivity
        evaluate_quality = ranking.metrics
        label_source = ranking.label_source
        sample_text = f"민감도 이미지 {len(paths)}장"
        from export.precision_benchmark import _classification_tensors, _read_image
        timing_sample = next(_classification_tensors(cfg, _read_image(paths[0])))
    else:
        fp = _session(source, 2)
        probes, truth, reference = _select_probes(cfg, paths, masks, fp, progress)
        del fp
        label_source = "정답 마스크" if masks else "FP32 예측"
        sample_text = f"민감도 타일 {len(probes)}개"
        timing_sample = probes[0]

        def score_node(path):
            return _sensitivity(_session(path, 2), cfg, probes, reference, truth)

        def evaluate_quality(path):
            session = _session(path, 2)
            predictions = np.concatenate([_logits(session, cfg, tensor).argmax(1) for tensor in probes])
            return segmentation_metrics(truth, predictions, cfg["num_classes"])

    progress(f"RAMP · {label_source} 기반 {sample_text} · 공통 보정 {quant['calibration_tiles']}타일")

    def quantize(dest, selected, bridges=()):
        quantize_static(quantization_input(graph_path), str(dest), None, quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=[*HEAVY_OPS, *BRIDGES] if bridges else list(HEAVY_OPS),
                        nodes_to_quantize=[*selected, *bridges],
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibration_cache_path=cache, extra_options={"CalibStridedMinMax": 1})

    fp_metrics = ranking.reference_metrics if classify else segmentation_metrics(
        truth, np.concatenate([y.argmax(1) for y in reference]), cfg["num_classes"])
    all_int8 = evaluate_quality(base_path.parent / base["model_path"])
    trial = root / "trial.onnx"
    scores = {}
    for i, name in enumerate(nodes, 1):
        progress(f"RAMP 민감도 {i}/{len(nodes)} · {name}")
        quantize(trial, [name])
        score = score_node(trial)
        scores[name] = score
    target = root / "candidate.onnx"
    best = None
    candidates = []
    # The benchmark subsequently measures the selected portable graph with every
    # requested runtime/thread count. Rank on the first requested ORT thread count.
    settings = deployment_session_settings(cfg)
    if selection_threads is not None:
        settings["num_threads"] = selection_threads
    for policy in block_policies(chains, scores, len(nodes)):
        selected = policy["nodes"]
        progress(f"RAMP · {policy['name']} · 연속 INT8 {len(selected)}/{len(nodes)}개 · 실행 그래프 검사")
        quantize(trial, selected, policy["bridges"])
        if flexible.is_file():
            # Shape specialization can change ORT fusions. Inspect the exact
            # fixed-shape bytes that will be given to the deployment loader.
            fixed = onnx.load(str(trial))
            _set_hw(fixed, cfg["input_height"], cfg["input_width"])
            onnx.save(fixed, str(trial))
            del fixed
        block = inspect_cpu_block(trial, settings, timing_sample, selected=selected)
        if block["verified_layers"] != len(selected):
            progress(f"RAMP · {policy['name']} 제외 · CPU에서 후보 구간에서 확인된 INT8 연산 {block['verified_layers']}개")
            continue
        result = evaluate_quality(trial)
        if classify:
            issues, key = ranking.assess(result, all_int8)
        else:
            issues = _quality(fp_metrics, all_int8, result, cfg.get("class_names", ()))
            key = (-(result["foreground_mean_iou"] or 0),)
        candidates.append({"policy": policy["name"], "int8_nodes": len(selected), "nodes": selected,
                           "bridges": policy["bridges"], "cpu_block": block, "metrics": result, "issues": issues})
        # A quality warning must not win over a passing candidate on speed.
        score = (len(issues), *key, block["probe_median_ms"])
        if not issues:
            score = (0, block["probe_median_ms"], *key)
        if best is None or score < best[0]:
            best = score, selected, candidates[-1]
            trial.replace(target)
    if best is None:
        raise ValueError("CPU 실행 그래프에서 INT8 커널이 연속으로 유지되는 혼합 정밀도 후보가 없습니다.")
    _, selected, winner = best
    model = onnx.load(str(target))
    onnx.checker.check_model(model)
    if not any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        raise ValueError("생성한 후보에 QDQ 양자화 연산이 없습니다.")
    status = "품질 경고" if winner["issues"] else "선별 기준 통과"
    block = winner["cpu_block"]
    quality = (f"{label_source} 기준 {status} · 후보 {len(candidates)}개, {sample_text} · "
               f"ORT CPU {settings['num_threads'] or '자동'}스레드 연속 INT8 {block['verified_layers']}개 · "
               f"Quantize {block['quantize_ops']}개 / Dequantize {block['dequantize_ops']}개")
    if not classify and not fp_metrics["normal_images"]:
        quality += " · 정상 타일 오검 미검증"
    if label_source == "FP32 예측":
        quality += " · 실제 정확도 미검증"
    if winner["issues"]:
        quality += " · " + ", ".join(winner["issues"])
    progress("RAMP · " + quality)
    cal_paths = deployment_images(cfg, calibration_dir, 16, log=progress)
    overlap = len({p.resolve() for p in paths} & {p.resolve() for p in cal_paths})
    quality += f" · 보정과 겹치는 민감도 이미지 {overlap}장"
    labels_kind = "ground_truth" if masks else "fp32_argmax"
    if classify and ranking.labels:
        labels_kind = "class_folders"
    cfg = {**cfg, "model_path": target.name, "verification": "benchmark_only",
           "export": {**cfg.get("export", {}), "precision": "mixed_int8_fp32", "quantization": {
               "policy": POLICY, "bridges": winner["bridges"], "cpu_block": block,
               "selection_cpu_settings": settings,
               "nodes_to_quantize": selected,
               "eligible_nodes": len(nodes), **{k: quant[k] for k in (
                   "range_sha256", "source_sha256", "calibration_tiles", "calibration_images", "reduce_range")},
               "selection_labels": labels_kind,
               "quality_summary": quality, "selection": {"fp32": fp_metrics, "all_int8": all_int8,
                   "candidates": candidates, "selected": winner["policy"]}, "production_accuracy_verified": False}}}
    manifest = target.with_suffix(".json")
    manifest.write_text(json.dumps(cfg, ensure_ascii=False, allow_nan=False), encoding="utf8")
    return manifest


def comparison_note(ramp, int8):
    if int8 is None and ramp.get("task") != "classify":
        return "동일 실행기·스레드의 INT8 시험 결과 없음"
    a, b = ramp.get("calibration", {}), (int8 or {}).get("calibration", {})
    fields = ("source_sha256", "range_sha256", "reduce_range")
    if int8 is None:
        notes = ["동일 실행기·스레드의 INT8 시험 결과 없음"]
    elif any(a.get(key) is None or b.get(key) is None for key in fields):
        notes = ["INT8·RAMP 보정 조건 확인 불가 (기존 JSON에 기록 없음)"]
    elif all(a[k] == b[k] for k in fields):
        notes = ["INT8·RAMP 동일 모델·보정 범위"]
    else:
        notes = ["주의 · INT8·RAMP 기준 모델 또는 보정 조건 다름"]
    if ramp.get("task") == "classify":
        from export.classification_export_validation import PROBABILITY_ATOL
        if ramp.get("top1_changes"):
            notes.append(f"시험 경고 · FP32 대비 판정 변경 {ramp['top1_changes']}장")
        if ramp.get("max_probability_error", 0) > PROBABILITY_ATOL:
            notes.append(f"시험 경고 · FP32 대비 최대 확률 차이 {100*ramp['max_probability_error']:.3f}%p "
                         f"(기준 {100*PROBABILITY_ATOL:g}%p)")
        if int8 is None:
            return " · ".join(notes)
        if ramp.get("label_count") and int8.get("label_count"):
            delta = 100 * (ramp["accuracy"] - int8["accuracy"])
            notes.append(("시험 정답 경고 · " if delta < 0 else "") + f"INT8 대비 분류 정확도 {delta:+.2f}%p")
        else:
            notes.append("시험 정답 정확도 미측정 (클래스 폴더 없음)")
        if "top1_changes" in int8 and "top1_changes" in ramp:
            notes.append(f"FP32 대비 판정 변경 INT8 {int8['top1_changes']}장 / RAMP {ramp['top1_changes']}장")
        return " · ".join(notes)
    if not ramp.get("gt_images") or not int8.get("gt_images"):
        notes.append("시험 정답 IoU 미측정")
    else:
        lower = []
        for name, iou in int8["class_iou"].items():
            other = ramp["class_iou"].get(name)
            if other is not None and other < iou:
                lower.append(f"{name} {(other-iou)*100:+.2f}%p")
        if lower:
            notes.append("시험 정답 경고 · INT8 대비 IoU 하락 " + ", ".join(lower))
        elif ramp.get("foreground_miou") is None or int8.get("foreground_miou") is None:
            notes.append("시험 정답 전경 IoU 비교 불가")
        elif ramp["foreground_miou"] < int8["foreground_miou"]:
            notes.append("시험 정답 경고 · INT8 대비 전경 mIoU 하락")
        else:
            notes.append("시험에서 비교 가능한 클래스의 IoU 하락 없음")
    return " · ".join(notes)
