"""Stream a common project test split through saved checkpoints or deployments.

Store thumbnails and small per-image results, never input tensors, decrypted
graphs, key bytes, or full resolution predictions. Scores use original masks.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import uuid

import numpy as np
from PIL import Image, ImageDraw

from core.dataset_editor import split_root
from core.inference_review import source_class
from core.metrics import SegmentationMetrics
from core.project import ProjectManager
from core.segmentation_evaluation import load_segmentation_target, project_snapshot, segmentation_report
from core.training_journal import analysis_history, journal_root
from dataset.center_crop import center_crop_box
from webapp.storage import digest, read_json, restore_project, write_json
from .experiments import fingerprint, manifest, selected_run
from .experiment_origins import identity
from .inference_compare import _detection_targets, _DEFECT_NAMES, NORMAL_NAMES


def _match(ids, predicted, edges):
    """Deterministic one-to-one matching, same class, IoU >= .50."""
    used, seen = set(), set()
    for overlap, truth_id, pred_id in sorted(edges, reverse=True):
        if overlap >= .5 and truth_id not in used and pred_id not in seen:
            used.add(truth_id)
            seen.add(pred_id)
    return [i for i in ids if i not in used], predicted - len(seen)


def _components(target, prediction, names):
    import cv2
    misses, false, support = [], 0, 0
    for cls in sorted((set(np.unique(target)) | set(np.unique(prediction))) - {0, 255}):
        n, truth = cv2.connectedComponents((target == cls).astype('uint8'), connectivity=8)
        m, pred = cv2.connectedComponents(((prediction == cls) & (target != 255)).astype('uint8'), connectivity=8)
        a, b = np.bincount(truth.ravel()), np.bincount(pred.ravel())
        common = (truth > 0) & (pred > 0)
        pairs, intersections = np.unique(truth[common].astype(np.int64)*m + pred[common], return_counts=True)
        edges = []
        for pair, pixels in zip(pairs, intersections):
            i, j = divmod(int(pair), m)
            edges.append((pixels / (a[i] + b[j] - pixels), i, j))
        missing, extra = _match(range(1, n), m-1, edges)
        misses.extend(f"{names[cls]}#{i}" for i in missing)
        false += extra
        support += n - 1
    return misses, false, support


def _boxes(truth, detections, names):
    edges = []
    for i, g in enumerate(truth):
        x, y, r, b = g["bbox"]
        for j, d in enumerate(detections):
            if d["class_id"] != g["class_id"]:
                continue
            x0, y0, x1, y1 = d["bbox"]
            intersection = max(0, min(r, x1)-max(x, x0)) * max(0, min(b, y1)-max(y, y0))
            area = (r-x)*(b-y)+(x1-x0)*(y1-y0)-intersection
            if area > 0:
                edges.append((intersection/area, i, j))
    missing, extra = _match(range(len(truth)), len(detections), edges)
    return [f"{names[truth[i]['class_id']]}#{i+1}" for i in missing], extra, len(truth)


def _thumb(array):
    image = Image.fromarray(array)
    image.thumbnail((400, 400))
    return image.convert("RGB")


def _assess(project, source, image_hash, engine, result, meter, preview, reference):
    path = str(source)
    names = project.data.class_names
    detail = result.details or {}
    if project.task != "anomaly" and list(detail.get("class_names", [])) != names:
        raise ValueError("시험하려는 모델의 클래스 이름 또는 순서가 프로젝트와 다릅니다.")
    orig = engine._original_preview_rgb
    if orig is None:
        from core.image_display import display_rgb
        with Image.open(source) as im:
            orig = display_rgb(np.asarray(im.convert("RGB")))
    height, width = orig.shape[:2]
    x0, y0, x1, y1 = box = center_crop_box((width, height), engine.input_region["center_crop"])
    original = _thumb(orig)
    if reference:
        original.save(preview / "source.png")
    truth = source_class(path, project)
    missing, false, support = [], 0, 0
    if project.task == "segment":
        target, status = load_segmentation_target(path, (height, width), names, project, box)
        if target is None or not np.any(target != 255):
            return {"reason": status.get("reason") or "정답 없음"}
        labels = engine._current_label_map
        if labels is None or labels.shape != (height, width):
            raise ValueError("원본 크기 예측 마스크가 없습니다.")
        pred = labels[y0:y1, x0:x1]
        meter.update(pred, target)
        missing, false, support = _components(target, pred, names)
        truth = ", ".join(names[i] for i in np.unique(target) if i not in (0, 255)) or "배경"
        if reference:
            from core.spatial_preview import segmentation_preview
            painted = orig.copy()
            painted[y0:y1, x0:x1] = segmentation_preview(np.where(target == 255, 0, target),
                orig[y0:y1, x0:x1], len(names), class_names=names)[0]
            _thumb(painted).save(preview / "target.png")
    elif project.task == "detect":
        boxes = _detection_targets(project, source, image_hash, engine.input_region["center_crop"])
        if boxes is None:
            return {"reason": "명시적 검출 정답 없음"}
        missing, false, support = _boxes(boxes, detail.get("detections", []), names)
        truth = ", ".join(names[g["class_id"]] for g in boxes) or "배경"
        if reference:
            draw = ImageDraw.Draw(original)
            for item in boxes:
                draw.rectangle([int(v*(original.width if i%2 == 0 else original.height))
                                for i, v in enumerate(item["bbox"])], outline="lime", width=2)
            original.save(preview / "target.png")
    elif project.task == "classify":
        if truth not in names:
            return {"reason": "원본 정답 클래스 없음"}
        predicted = names[int(np.argmax(detail["probabilities"]))]
        missing, support = ([truth] if truth != predicted else []), 1
    elif project.task == "anomaly":
        if truth.casefold() not in NORMAL_NAMES | _DEFECT_NAMES or result.threshold is None:
            return {"reason": "정답 또는 판정 임계값 없음"}
        bad = truth.casefold() not in NORMAL_NAMES
        flagged = result.score >= result.threshold
        missing = [truth] if bad and not flagged else []
        false, support = int(not bad and flagged), int(bad)
    else:
        raise ValueError("지원하지 않는 시험 태스크입니다.")
    return {"truth": truth, "missing": missing, "fp": false, "support": support}


def _load(source, key, threads):
    options = {"capture_masks": True}
    if source.suffix.lower() in {".json", ".onnx", ".dvsenc"}:
        from core.deployed_inference import DeployedInference
        return DeployedInference(source, key_path=key, threads=threads, segment_review=options)
    from core.inference_loading import load_inference_engine
    return load_inference_engine(str(source), device="cpu", runtime="pytorch", gradcam=False, threads=threads,
                                 segment_review=options)


def _sources(project, payload):
    keys = payload.get("selected")
    if not isinstance(keys, list) or not 1 <= len(keys) <= 6:
        raise ValueError("실험의 Best 실행을 1~6개 선택하세요.")
    paths = []
    for key in keys:
        run = selected_run(project, key)
        path = Path(run.checkpoint_path)
        if not path.is_file() or digest(path) != run.config_snapshot.get("checkpoint_sha256"):
            raise ValueError(f"{run.run_id}의 Best 파일 또는 저장 시 해시를 확인할 수 없습니다.")
        snapshot = run.config_snapshot
        experiment = snapshot.get("experiment") or {}
        loss = snapshot.get("requested_config", {}).get("training", {}).get("segmentation_loss")
        model_id = snapshot.get("model_id") or (snapshot.get("model") or {}).get("model_id")
        title = f"{model_id} · {run.run_id}" if model_id else run.run_id
        if experiment.get("action") == "loss":
            title = f"{loss} · 시드 {experiment['seed']} · {title}"
        paths.append((path, key, {"label": title, "seed": experiment.get("seed"), "loss": loss,
            "group": experiment.get("group") if experiment.get("action") == "loss" else None,
            "dataset_key": experiment.get("dataset_key") if experiment.get("stable") else None,
            "initial": snapshot.get("training", {}).get("initial_state_sha256")}))
    if payload.get("deployment"):
        path = Path(payload["deployment"])
        if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in {".json", ".onnx", ".dvsenc"}:
            raise ValueError("배포 설정·ONNX·암호화 모델 파일이 필요합니다.")
        paths.append((path, {"run_id": path.name}, {"label": path.name}))
    return paths


def transition(base, row, classify=False):
    if "reason" in base or "reason" in row:
        return "정답 없음"
    old, new = set(base["missing"]), set(row["missing"])
    changes = []
    if new - old:
        changes.append("새 오답" if classify else "새 미검")
    if old - new:
        changes.append("회복")
    if old & new:
        changes.append("계속 오답" if classify else "계속 미검")
    if row["fp"] > base["fp"]:
        changes.append("과검 증가")
    elif row["fp"] < base["fp"]:
        changes.append("과검 감소")
    elif row["fp"]:
        changes.append("과검 수 동일")
    return " · ".join(changes) or "모두 정답"


def _compare_rows(rows, classify):
    """Never treat two different denominators as a per-original A/B result."""
    for row in rows:
        outcomes = row["models"]
        base = outcomes[0]
        for other in outcomes[1:]:
            if (("reason" in other) != ("reason" in base) or
                    ("reason" not in base and (other["truth"], other["support"]) !=
                     (base["truth"], base["support"]))):
                raise ValueError(f"모델마다 평가 가능한 정답이 달라 비교를 중단했습니다. "
                                 f"판정 임계값과 정답을 확인하세요. {row['image']}")
        row["changes"] = [[transition(a, b, classify) for b in outcomes] for a in outcomes]


def _paired_summary(models, rows, key):
    if len(models) != 6 or not models[0].get("group") or len({m.get("group") for m in models}) != 1:
        return "", []
    pairs = []
    for seed in (17, 29, 43):
        ids = {m.get("loss"): index for index, m in enumerate(models) if m.get("seed") == seed}
        if set(ids) != {"ce", "ce_dice"}:
            return "손실 대조군 구성이 다릅니다.", []
        a, b = ids["ce"], ids["ce_dice"]
        if not models[a]["initial"] or models[a]["initial"] != models[b]["initial"]:
            return "초기 가중치가 달라 손실함수만의 차이로 비교하지 않습니다.", []
        if any(models[index]["dataset_key"] != key for index in (a, b)):
            return "학습 당시 시험셋과 내용이 달라 손실함수만의 차이로 비교하지 않습니다.", []
        recovered, missed, more_fp, less_fp = [], [], [], []
        for row in rows:
            before, after = row["models"][a], row["models"][b]
            if "reason" in before or "reason" in after:
                continue
            old, new = set(before["missing"]), set(after["missing"])
            if old - new:
                recovered.append(row["image"])
            if new - old:
                missed.append(row["image"])
            if before["fp"] > after["fp"]:
                less_fp.append(row["image"])
            if before["fp"] < after["fp"]:
                more_fp.append(row["image"])
        pairs.append({"seed": seed, "recovered": recovered, "missed": missed, "more_fp": more_fp, "less_fp": less_fp})
    def common(name):
        return len(set.intersection(*(set(pair[name]) for pair in pairs)))
    return (f"CE → CE+Dice · 세 시드 공통 원본  회복 {common('recovered')}장 · 새 미검 {common('missed')}장 · "
            f"과검 증가 {common('more_fp')}장 · 과검 감소 {common('less_fp')}장"), pairs


def _lineage(rows):
    for row in rows:
        yield "원본·파생본", row["sha256"]
        for parent in row.get("source_ids", []):
            yield "원본·파생본", parent
        for kind, name in row.get("group", {}).items():
            yield kind, identity(name)


def _verify_holdout(project, sources, current, samples):
    """A current test image may have moved out of train since the run."""
    archives = None
    test = set(_lineage(samples))
    for _, key, meta in sources:
        previous = meta.get("dataset_key")
        if not previous:
            meta["origin_verified"] = False
            continue
        meta["origin_verified"] = True
        if previous == current:
            continue
        if archives is None:
            archives = analysis_history(project)[1]
        folder = archives.get((key["job_id"], key["run_id"]))
        if folder is None or not (folder / "inputs.json").is_file():
            raise ValueError("시험셋이 변경됐습니다. 학습 당시의 inputs.json이 필요합니다.")
        inputs = read_json(folder / "inputs.json")
        if fingerprint(inputs) != previous:
            raise ValueError("저장된 학습 원본 목록의 해시가 다릅니다.")
        for required in inputs.get("required", []):
            if any(required not in sample.get("group", {}) for sample in samples):
                raise ValueError(f"학습 당시 필수 그룹 {required}가 새 시험 이미지에서 누락됐습니다.")
        historical = (row for row in inputs["files"] if row.get("split") in ("train", "val")
                      and row["type"] == "image")
        for origin in _lineage(historical):
            if origin in test:
                raise ValueError(f"{key['run_id']}의 과거 학습·검증과 현재 시험 데이터가 겹칩니다. {origin[0]}")


def evaluate(context, payload):
    project = restore_project(payload["project"])
    sources = _sources(project, payload)
    data = manifest(project)
    if data["origin_gaps"]:
        raise ValueError("시험 전 experiment_groups.json에 생성 이미지의 parent를 지정하세요. " +
                         ", ".join(data["origin_gaps"]))
    if data["overlaps"]:
        raise ValueError("데이터 분할 간 중복으로 시험을 중단했습니다. " + ", ".join(data["overlaps"]))
    samples = [x for x in data["content"]["files"] if x.get("split") == "test" and x["type"] == "image"]
    if not samples:
        raise ValueError("시험(test) 폴더에 원본이 필요합니다. 검증 영상을 대신 쓰지 않습니다.")
    _verify_holdout(project, sources, data["dataset_key"], samples)
    threads = payload.get("threads", 4)
    key = uuid.uuid4().hex
    folder = journal_root(ProjectManager.get_active_filepath(project)) / "evaluations"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / key
    with TemporaryDirectory(prefix=".pending-", dir=folder) as stage:
        stage = Path(stage)
        rows = [{"image": sample["path"], "sha256": sample["sha256"], "models": []} for sample in samples]
        models, roi = [], None
        for slot, (source, identity, meta) in enumerate(sources):
            info = {**meta, "source": identity, "name": source.name, "sha256": digest(source)}
            engine = _load(source, payload.get("key_path"), threads)
            engine._evaluation_project = project_snapshot(project)
            if callable(getattr(engine, "prepare", None)):
                engine.prepare()
            if slot > 0 and roi != engine.input_region["center_crop"]:
                raise ValueError("입력 판정 영역이 달라 직접 비교할 수 없습니다.")
            roi = engine.input_region["center_crop"]
            if source.suffix.lower() in (".json", ".onnx"):
                from export.model_crypto import model_names
                info["graphs"] = {name: digest(source.parent / name) for name in model_names(engine.config)}
                info["json_sha256"] = digest(source.with_suffix(".json") if source.suffix.lower() == ".onnx" else source)
            times, errors = [], Counter()
            meter = SegmentationMetrics(len(project.data.class_names), project.data.class_names)
            for i, sample in enumerate(samples):
                if context.cancelled():
                    return {"status": "cancelled"}
                path = split_root(project, "test") / sample["path"]
                preview = stage / str(i)
                preview.mkdir(exist_ok=True)
                start = perf_counter()
                result = engine.infer(str(path))
                elapsed = (perf_counter() - start)*1000
                if result.status == "error" or result.task != project.task:
                    raise ValueError(result.error or "모델 태스크가 다릅니다.")
                outcome = _assess(project, path, sample["sha256"], engine, result, meter, preview, slot == 0)
                if engine._current_preview_rgb is not None:
                    _thumb(engine._current_preview_rgb).save(preview / f"{slot}.png")
                if "missing" in outcome:
                    errors.update(evaluated=1, support=outcome["support"], fn=len(outcome["missing"]), fp=outcome["fp"],
                                  normal=int(outcome["support"] == 0), normal_fp=outcome["fp"] if outcome["support"] == 0 else 0)
                times.append(elapsed)
                outcome.update(ms=elapsed, prediction=result.summary)
                if project.task == "anomaly" and result.threshold is not None:
                    outcome.update(score=float(result.score), threshold=float(result.threshold))
                if slot:
                    outcome["change"] = transition(rows[i]["models"][0], outcome, project.task == "classify")
                rows[i]["models"].append(outcome)
                if i % 10 == 0:
                    context.emit("log_message", [f"동일 시험셋 재평가 {slot + 1}/{len(sources)} · {i+1}/{len(samples)}"])
            del engine
            if not errors["evaluated"]:
                raise ValueError("평가할 정답이 없습니다. test 라벨 또는 판정 임계값을 확인하세요.")
            info.update(**errors, recall=1-errors["fn"]/errors["support"] if errors["support"] else None,
                        false_per_normal=errors["normal_fp"]/errors["normal"] if errors["normal"] else None,
                        p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)))
            if project.task == "segment":
                info["segmentation"] = segmentation_report(meter)
                for item, tp, area in zip(info["segmentation"]["per_class"], meter.intersection, meter.gt_area):
                    item["pixel_recall"] = float(tp/area) if area else None
            models.append(info)
        if manifest(project)["dataset_key"] != data["dataset_key"]:
            raise ValueError("시험 도중 원본 또는 라벨이 변경됐습니다. 다시 실행하세요.")
        _compare_rows(rows, project.task == "classify")
        test_key = fingerprint({"task": project.task, "classes": list(project.data.class_names),
                                "roi": roi, "files": [f for f in data["content"]["files"] if f.get("split") == "test"]})
        summary, pairs = _paired_summary(models, rows, data["dataset_key"])
        report = {"id": key, "paired_summary": summary, "pairs": pairs, "task": project.task, "dataset_key": data["dataset_key"], "test_key": test_key, "roi": roi, "threads": threads,
                  "models": models, "rows": rows, "policy": "분할은 원본 크기 픽셀, 8연결 성분. 분할·탐지 동일 클래스 IoU ≥ 0.5 일대일. 분류 Top-1. 이상검출 저장 임계값. 시간은 첫 장 포함 CPU 추론 호출 전체."}
        unknown = [m["label"] for m in models if not m["origin_verified"]]
        if unknown:
            report["policy"] += " 학습 시점 원본과의 중복 미확인 모델 " + ", ".join(unknown)
        write_json(stage / "summary.json", report)
        write_json(stage / "inputs.json", data["content"])
        stage.rename(final)
    return {"status": "completed", "output": {"report": str(final / "summary.json"), "id": key}}
