"""Compare archived predictions on one ordered input set and (when available) one ground truth."""
from pathlib import Path
import re
from statistics import median

import numpy as np
from PIL import Image

from core.annotation_journal import guarded_dataset
from core.comparison_evaluation import evaluate_predictions
from core.dataset_editor import read_annotations, sidecars, split_root
from core.inference_review import finite
from core.metrics import AnomalyMetrics
from core.segmentation_evaluation import aggregate_evaluations, evaluate_segmentation
from dataset.center_crop import center_crop_box, validate_center_crop
from dataset.patchcore_data import NORMAL_NAMES
from studio_bridge.inference import archived_results
from webapp.storage import digest, read_json


_TASKS = frozenset({"classify", "detect", "segment", "anomaly"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DEFECT_NAMES = frozenset({"defect", "defective", "defects", "anomaly", "abnormal", "ng", "불량", "결함"})


def _inputs(manifest):
    images = manifest.get("images")
    region = manifest.get("input_region")
    if not isinstance(images, list) or not images or not isinstance(region, dict) or "center_crop" not in region:
        raise ValueError("보관 기록에 이미지 해시 또는 원본 판정 영역이 없습니다.")
    identities = []
    for image in images:
        if (not isinstance(image, dict) or not isinstance(image.get("path"), str)
                or not Path(image["path"]).is_absolute() or not isinstance(image.get("sha256"), str)
                or _SHA256.fullmatch(image["sha256"]) is None):
            raise ValueError("보관 기록의 원본 경로 또는 SHA-256 값이 올바르지 않습니다.")
        identities.append((Path(image["path"]), image["sha256"]))
    if len({path for path, _ in identities}) != len(identities):
        raise ValueError("보관 기록에 중복 원본이 있습니다.")
    return identities, validate_center_crop(region["center_crop"])


def _read_run(project, key):
    directory = archived_results(project, key)
    metadata = read_json(directory.parent / "job.json")
    manifest = read_json(directory.parent / "input_manifest.json")
    identities, crop = _inputs(manifest)
    count = len(identities)
    if (metadata.get("kind") != "infer" or metadata.get("status") != "completed"
            or metadata.get("output", {}).get("completed") != count
            or metadata["output"].get("total") != count):
        raise ValueError("같은 입력을 모두 처리한 완료 기록을 두 개 이상 선택하세요.")
    records = []
    for index, (path, _) in enumerate(identities):
        row = read_json(directory / f"{index}.json")
        if row.get("index") != index or Path(row.get("image_path", "")) != path or row.get("task") != project.task:
            raise ValueError("보관 결과의 원본·순서 또는 태스크가 입력 기록과 다릅니다.")
        records.append(row)
    weights = Path(manifest.get("weights") or "모델 이름 없음")
    return {"run_id": key, "directory": directory, "model": weights.name,
            "model_sha256": manifest.get("weights_sha256"), "finished_at": metadata.get("finished_at"),
            "rows": records, "inputs": identities, "crop": crop}


def _shared_label(rows):
    labels = {row.get("source_class") or "" for row in rows}
    if len(labels) != 1:
        raise ValueError("같은 원본의 보관 정답 클래스가 서로 다릅니다.")
    return labels.pop()


def _class_lookup(project_names, row):
    labels = (row.get("details") or {}).get("class_names")
    if (not isinstance(labels, list) or any(not isinstance(name, str) for name in labels)
            or len(labels) != len(project_names) or set(labels) != set(project_names)):
        raise ValueError("보관 모델의 클래스 목록이 프로젝트 클래스와 다릅니다.")
    by_name = {name: index for index, name in enumerate(project_names)}
    return [by_name[name] for name in labels]


def _classification(project_names, data):
    labeled = []
    for index, rows in data:
        truth = _shared_label(rows)
        if truth in project_names:
            labeled.append((index, project_names.index(truth), rows))
    score_rows = [[] for _ in data[0][1]] if data else []
    for index, truth, rows in labeled:
        values = []
        for row in rows:
            mapping = _class_lookup(project_names, row)
            probabilities = (row["details"] or {}).get("probabilities", [])
            if len(probabilities) != len(mapping) or not all(finite(p) and 0 <= float(p) <= 1 for p in probabilities):
                raise ValueError("보관된 분류 확률이 올바르지 않습니다.")
            top = max(range(len(probabilities)), key=lambda part: float(probabilities[part]))
            values.append({"image_id": index, "prediction": mapping[top], "target": truth})
        for collection, value in zip(score_rows, values):
            collection.append(value)
    count = len(labeled)
    metrics = [evaluate_predictions("classify", project_names, collection)["metrics"] if count else {}
               for collection in score_rows]
    return count, metrics, "보관한 원본 클래스가 있는 공통 영상의 Top-1 비교"


def _image_size(path, sha256):
    if not path.is_file() or digest(path) != sha256:
        return None
    with Image.open(path) as image:
        if image.getexif().get(274, 1) not in (None, 1):
            return None
        return image.size


def _split(project, path):
    for key in ("train", "val", "test"):
        root = split_root(project, key)
        if path.is_relative_to(root):
            return key
    return None


def _detection_targets(project, path, sha256, crop):
    split = _split(project, path)
    labels = [item for kind, item in sidecars(project, path, split) if kind == "labels"] if split else []
    if not labels:
        return None
    if len(labels) != 1:
        raise ValueError("동일 원본의 검출 정답 파일이 여러 개입니다.")
    size = _image_size(path, sha256)
    if size is None:
        return None
    left, top, right, bottom = center_crop_box(size, crop)
    width, height = size
    xmin, ymin, xmax, ymax = left / width, top / height, right / width, bottom / height
    boxes = []
    for row in read_annotations(labels[0], "detect", len(project.data.class_names)):
        x, y, w, h = row["coordinates"]
        box = [max(xmin, x - w / 2), max(ymin, y - h / 2), min(xmax, x + w / 2), min(ymax, y + h / 2)]
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append({"class_id": row["class_id"], "bbox": box})
    return boxes


def _detection(project, runs, data, crop):
    names = project.data.class_names
    score_rows = [[] for _ in runs]
    count = targets = 0
    support = [0] * len(names)
    for index, rows in data:
        truth = _detection_targets(project, *runs[0]["inputs"][index], crop)
        if truth is None:
            continue
        count += 1
        targets += len(truth)
        for item in truth:
            support[item["class_id"]] += 1
        for collection, row in zip(score_rows, rows):
            mapping = _class_lookup(names, row)
            predictions = []
            for item in row["details"].get("detections", []):
                cls = item["class_id"]
                if type(cls) is not int or not 0 <= cls < len(mapping):
                    raise ValueError("보관된 검출 클래스 ID가 올바르지 않습니다.")
                predictions.append({"class_id": mapping[cls], "bbox": item["bbox"], "confidence": item["confidence"]})
            collection.append({"image_id": index, "prediction": predictions, "target": truth})
    if targets:
        metrics = [evaluate_predictions("detect", names, collection)["metrics"] for collection in score_rows]
        for model in metrics:
            for row, total in zip(model["per_class"], support):
                row["support"] = total
    else:
        # An explicit empty label is a valid negative. Without a positive object,
        # AP and recall are unavailable but false alarms on those images count.
        metrics = [{"false_alarms": sum(len(row["prediction"]) for row in collection)} if count else {}
                   for collection in score_rows]
    return count, metrics, "현재 TXT 정답 · 가시 영역으로 자른 박스 · 보관된 후보의 AP(101점 보간)"


def _read_labels(run, index):
    path = run["directory"] / f"{index}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        return saved["labels"] if "labels" in saved else None


def _segmentation(project, runs, data, crop):
    names = project.data.class_names
    reports = [[] for _ in runs]
    labeled = 0
    for index, rows in data:
        path, sha256 = runs[0]["inputs"][index]
        # Read and evaluate the same current GT for every selected model. The
        # stored confusion totals alone cannot establish identical GT pixels.
        size = _image_size(path, sha256) if _split(project, path) else None
        if size is None:
            continue
        labels = [_read_labels(run, index) for run in runs]
        if any(value is None for value in labels):
            continue
        # Original-sized labels are the archived maps; use height/width to
        # derive the effective crop for each prediction, not the resized model shape.
        width, height = size
        box = center_crop_box((width, height), crop)
        xmin, ymin, xmax, ymax = box
        image_reports = []
        for row, label in zip(rows, labels):
            mapping = _class_lookup(names, row)
            if label.ndim != 2 or label.shape != (height, width) or label.dtype.kind not in "iu" or (
                label.size and (label.min() < 0 or label.max() >= len(mapping))
            ):
                raise ValueError("보관된 예측 마스크가 원본 크기 또는 클래스 계약과 다릅니다.")
            mapped = np.asarray(mapping, dtype=np.int32)[label[ymin:ymax, xmin:xmax]]
            image_reports.append(evaluate_segmentation(mapped, path, (height, width), names, project, crop_box=box))
        if any(result.get("status") != "ok" for result in image_reports):
            continue
        labeled += 1
        for collection, result in zip(reports, image_reports):
            collection.append(result)
    evaluated = [aggregate_evaluations(values) if labeled else {} for values in reports]
    for metrics in evaluated:
        if not metrics:
            continue
        for current, pixels in zip(metrics["per_class"], metrics["gt_area"]):
            current["gt_pixels"] = pixels
        foreground = [row["iou"] for row in metrics["per_class"][1:] if row["iou"] is not None]
        metrics["foreground_miou"] = float(np.mean(foreground)) if foreground else None
    policy = "현재 마스크·폴리곤 정답으로 공통 평가 · 원본 크기 · 255 학습 제외 픽셀 제외"
    return labeled, evaluated, policy


def _anomaly(data):
    labeled = []
    for _, rows in data:
        label = _shared_label(rows).casefold()
        target = 0 if label in NORMAL_NAMES else 1 if label in _DEFECT_NAMES else None
        if target is not None and all(finite(row.get("score")) for row in rows):
            labeled.append((target, rows))
    truth = np.asarray([target for target, _ in labeled])
    # Use only images with a saved operating threshold on all models for recall;
    # AUROC still uses the whole score set and is absent for one-sided GT.
    thresholds_known = [
        all(finite(row.get("threshold")) for row in rows) for _, rows in labeled
    ]
    results = []
    for position in range(len(data[0][1]) if data else 0):
        scores = np.asarray([float(rows[position]["score"]) for _, rows in labeled])
        meter = AnomalyMetrics()
        meter.update(scores, truth)
        auroc = meter.compute()["auroc"]
        confirmed = np.asarray(thresholds_known, dtype=bool)
        predicted = np.asarray([float(rows[position]["score"]) >= float(rows[position]["threshold"])
                                for flag, (_, rows) in zip(confirmed, labeled) if flag], dtype=bool)
        abnormal = truth[confirmed] == 1
        hits = int(np.count_nonzero(predicted & abnormal))
        false_alarms = int(np.count_nonzero(predicted & ~abnormal))
        positives = int(abnormal.sum())
        operating = {
            "auroc": auroc, "normal_scores": int((truth == 0).sum()), "defect_scores": int((truth == 1).sum()),
            "threshold_count": int(confirmed.sum()), "recall": hits / positives if positives else None,
            "false_alarms": false_alarms if confirmed.any() else None,
        }
        if (truth == 0).any():
            operating["normal_median_score"] = float(np.median(scores[truth == 0]))
        if (truth == 1).any():
            operating["defect_median_score"] = float(np.median(scores[truth == 1]))
        results.append(operating if labeled else {})
    return len(labeled), results, "보관된 이상 점수의 AUROC · 원래 모델 임계값에서 미검/과검 계산"


def _latency(data, key, position):
    values = [float(rows[position][key]) * 1000 for _, rows in data
              if all(finite(row.get(key)) and float(row[key]) >= 0 for row in rows)]
    return (median(values) if values else None), len(values)


@guarded_dataset
def compare_archived(project, run_ids):
    if project.task not in _TASKS:
        raise ValueError("분류·탐지·분할·이상검출의 보관 결과를 비교할 수 있습니다.")
    if (not isinstance(run_ids, list) or not 2 <= len(run_ids) <= 8
            or any(not isinstance(key, str) for key in run_ids) or len(set(run_ids)) != len(run_ids)):
        raise ValueError("서로 다른 프로젝트 보관 기록을 2–8개 선택하세요.")
    runs = [_read_run(project, key) for key in run_ids]
    reference = runs[0]
    crop = reference["crop"]
    if any(run["inputs"] != reference["inputs"] for run in runs):
        raise ValueError("원본 경로·SHA-256·처리 순서가 같은 추론만 비교할 수 있습니다.")
    if any(run["crop"] != crop for run in runs):
        raise ValueError("같은 원본 판정 영역을 사용한 기록만 비교할 수 있습니다.")
    names = project.data.class_names
    if project.task != "anomaly" and (not names or len(names) != len(set(names))):
        raise ValueError("중복 없는 프로젝트 클래스 목록이 필요합니다.")
    data = [(index, rows) for index, rows in enumerate(zip(*(run["rows"] for run in runs)))
            if all(row.get("status") in ("ok", "uncalibrated") for row in rows)]
    count, metrics, policy = 0, [{} for _ in runs], "모든 모델에서 정상 완료한 영상만 비교"
    if data:
        if project.task == "classify":
            count, metrics, policy = _classification(names, data)
        elif project.task == "detect":
            count, metrics, policy = _detection(project, runs, data, crop)
        elif project.task == "segment":
            count, metrics, policy = _segmentation(project, runs, data, crop)
        else:
            count, metrics, policy = _anomaly(data)

    results = []
    for position, (run, quality) in enumerate(zip(runs, metrics)):
        model_ms, timed = _latency(data, "inference_sec", position)
        elapsed_ms, elapsed_timed = _latency(data, "elapsed_sec", position)
        reason = ""
        if not count:
            reason = "공통 정답 없음"
            if project.task == "segment":
                reason += " · 원본과 정답 및 보관된 예측 마스크가 필요합니다"
        elif project.task == "anomaly" and quality.get("auroc") is None:
            reason = "정상·불량이 모두 있어야 AUROC를 계산할 수 있습니다"
        elif project.task == "detect" and not quality.get("evaluable"):
            reason = "정답 객체가 없어 AP와 Recall을 계산할 수 없습니다"
        results.append({
            **{key: run[key] for key in ("run_id", "model", "model_sha256", "finished_at")},
            "status": "ok" if count else "unavailable", "reason": reason,
            "successful": sum(row.get("status") in ("ok", "uncalibrated") for row in run["rows"]),
            "evaluated": count, "inference_p50_ms": model_ms, "elapsed_p50_ms": elapsed_ms,
            "timed": timed, "elapsed_timed": elapsed_timed, "metrics": quality, "per_class": quality.get("per_class", []),
        })
    return {"task": project.task, "total": len(reference["inputs"]), "paired": len(data), "ground_truth_count": count,
            "roi": crop, "policy": policy, "rows": results}
