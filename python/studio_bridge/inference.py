"""Project-owned inference results and diagnosis images for desktop review."""

import base64
import io
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from core.inference_review import mask_classes, review_page
from webapp.storage import read_json, write_json

from .inference_findings import counts_label, findings


def archive_root(project):
    return Path(project.project_dir) / "inference-runs"


def archive_inference(project, job, job_dir):
    """Publish by one directory rename so closing the app cannot leave a half-saved run."""
    if job["kind"] != "infer" or job["status"] != "completed":
        raise ValueError("완료한 추론 작업만 프로젝트에 보관할 수 있습니다.")
    request = read_json(job_dir / "request.json")["payload"]
    if Path(request["project"]["filepath"]).resolve() != Path(project._active_filepath).resolve():
        raise ValueError("다른 프로젝트의 추론 작업입니다.")
    output = job["output"]
    if not output.get("completed"):
        raise ValueError("보관할 추론 결과가 없습니다.")
    base = archive_root(project)
    base.mkdir(exist_ok=True)
    target = base / job["id"]
    if (target / "job.json").is_file():
        return {"run_id": job["id"], "path": str(target)}
    with TemporaryDirectory(prefix=".save-", dir=base) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        saved = staging / "results"
        saved.mkdir()
        for index in range(output["completed"]):
            source = job_dir / "results"
            row = read_json(source / f"{index}.json")
            if row["index"] != index:
                raise ValueError("결과의 이미지 식별자가 다릅니다.")
            for ext in ("json", "npz", "thumb.png"):
                name = f"{index}.{ext}"
                path = source / name
                if path.is_file():
                    shutil.copy2(path, saved / name)
                elif ext == "npz" and row.get("cache_ready"):
                    raise ValueError("원본 비교용 이미지가 누락되었습니다.")
        shutil.copy2(job_dir / "input_manifest.json", staging)
        write_json(staging / "job.json", job)
        try:
            staging.rename(target)
        except OSError:
            if not (target / "job.json").is_file():
                raise
    return {"run_id": job["id"], "path": str(target)}


def saved_runs(project):
    rows = (read_json(path) for path in archive_root(project).glob("[0-9a-f]*/job.json"))
    return sorted(rows, key=lambda row: row.get("finished_at") or "", reverse=True)


def archived_results(project, key):
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
        raise ValueError("추론 기록 ID가 올바르지 않습니다.")
    root = archive_root(project) / key
    job = read_json(root / "job.json")
    if job["id"] != key:
        raise ValueError("보관된 추론 기록 ID가 다릅니다.")
    return root / "results"


def _records(root):
    paths = (path for path in root.glob("*.json") if path.stem.isdecimal())
    return (read_json(path) for path in sorted(paths, key=lambda path: int(path.stem)))


def zero_alarm(root, project, data):
    """Suggest thresholds from the full run, without changing stored predictions."""
    from core.segment_defects import rules_of, zero_alarm_rules

    assume_normal = data.get("unlabeled_are_normal", False)
    if type(assume_normal) is not bool:
        raise ValueError("미라벨 이미지의 정상 여부를 true 또는 false로 선택하세요.")
    details = []
    skipped = 0
    for row in _records(root):
        item = row.get("details") or {}
        if row.get("task") != "segment" or row.get("status") != "ok" or "defects" not in item:
            continue
        evaluation = item.get("segmentation_evaluation") or {}
        # A failed match or a legacy pixel-only evaluation is not a clean negative.
        if (item.get("ground_truth_note") or item.get("defects_dropped") or evaluation.get("status") == "error"
                or evaluation.get("evaluable") is False
                or (item.get("ground_truth") is None and
                    (evaluation.get("status") == "ok" or evaluation.get("sources")))):
            skipped += 1
            continue
        details.append(item)
    if not details:
        raise ValueError("비교 가능한 분할 결함 결과가 없습니다. 정답 연결을 확인하고 다시 추론하세요.")
    if not assume_normal and not any(item.get("ground_truth") is not None for item in details):
        raise ValueError("정답 마스크가 없습니다. 미라벨 이미지가 모두 정상일 때만 정상으로 지정하세요.")
    supplied = data.get("segment_rules")
    if supplied is not None:
        if not isinstance(supplied, dict) or not isinstance(supplied.get("per_class", {}), dict):
            raise ValueError("클래스별 판정 기준 형식이 올바르지 않습니다.")
        for rule in [supplied, *supplied.get("per_class", {}).values()]:
            if not isinstance(rule, dict):
                raise ValueError("판정 기준 형식이 올바르지 않습니다.")
            area, score = rule.get("min_area", 1), rule.get("min_score", 0)
            if (type(area) is not int or not 1 <= area <= 100_000_000
                    or type(score) not in (int, float) or not 0 <= score <= 1):
                raise ValueError("최소 면적은 1~100,000,000 정수, 최소 점수는 0~1로 지정하세요.")
    result = zero_alarm_rules(details, rules_of(details[0], supplied), unlabeled_are_normal=assume_normal)
    classes = result["classes"]
    if not any(row["proposed"] for row in classes):
        raise ValueError("추천할 판정 기준이 없습니다. 결함과 현재 면적·점수 기준을 확인하세요.")
    normal = result["normal_images"]
    lines = [f"정상 이미지 {normal}장 · 라벨 이미지 {result['labeled_images']}장"]
    for row in classes:
        name = row["class_name"]
        if not row["proposed"]:
            lines.append(f"{name} · 오검출을 모두 거를 수 없어 기존 기준을 유지합니다.")
            continue
        line = f"{name} · 오검출 {row['false_now']} → {row['false_after']}개"
        if row["truth"]:
            line += f" · 라벨 결함 {row['truth']}개 중 검출 {row['found_now']} → {row['found_after']}개"
        lines.append(line)
    if skipped:
        lines.append(f"정답 비교가 불가능하거나 결함 목록이 불완전한 이미지 {skipped}장은 제외했습니다.")
    if result["complete"] and result["bound"] is not None:
        lines.append(f"별도의 독립된 정상 이미지 {normal}장에서도 오검출이 0건이면 "
                     f"이미지당 오검출 확률의 95% 신뢰 상한은 {result['bound']:.1%}입니다.")
    if normal < 100:
        lines.append("정상 이미지가 적습니다. 별도 정상 이미지로 오검출 여부를 확인하세요.")
    names = list(details[0].get("class_names") or project.data.class_names)[1:]
    names.extend(row["class_name"] for row in classes if row["class_name"] not in names)
    return {"rules": {"per_class": {}, **result["rules"]}, "class_names": names, "summary": "\n".join(lines)}


def precision_defaults(project):
    """Prefer independent test inputs; never prefill the same split for calibration."""
    from core.class_management import IMAGE_EXTENSIONS

    def available(key):
        folder = getattr(project.data, key + "_dir", "")
        if not folder:
            return ""
        path = Path(folder)
        try:
            if path.is_dir() and any(p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file() for p in path.rglob("*")):
                return str(path.resolve())
        except OSError:
            pass
        return ""

    splits = {key: available(key) for key in ("test", "val", "train")}
    split = next((name for name, path in splits.items() if path), "")
    images = splits.get(split, "")
    train = splits["train"]
    if train and images and (Path(train).is_relative_to(images) or Path(images).is_relative_to(train)):
        train = ""
    return {"split": split, "image_dir": images, "calibration_dir": train,
            "validation_dir": splits["val"] or splits["test"] or splits["train"]}


def review(root, project, data):
    records = list(_records(root))
    options = {key: data[key] for key in ("class_name", "decision", "search", "sort", "descending", "threshold", "segment_rules") if key in data}
    selected = data.get("selected", [])
    selected_only = data.get("selected_only", False)
    matching_only = data.get("matching_indices_only", False)
    if (not isinstance(selected, list) or any(type(index) is not int or index < 0 for index in selected)
            or not isinstance(selected_only, bool) or not isinstance(matching_only, bool)):
        raise ValueError("선택한 결과 번호와 필터 조건을 확인하세요.")
    options.update(selected=selected, selected_only=selected_only)
    if matching_only:
        # Select every match across pages without serializing images or input paths.
        matched = review_page(records, project=project, offset=0, limit=len(records), **options)
        return {"indices": [row["index"] for row in matched["results"]]}
    # The table needs only display fields. Load the defect/IoU arrays on row selection.
    page = review_page(records, project=project, offset=data.get("offset", 0), limit=data.get("limit", 100), **options)
    segment = next((row["details"] for row in records if row.get("task") == "segment"
                    and row.get("status") == "ok" and "defects" in (row.get("details") or {})), None)
    if segment is not None:
        from core.segment_defects import rules_of
        page["segment_classes"] = list(segment.get("class_names") or [])[1:]
        page["segment_rules"] = {"per_class": {}, **rules_of(segment, options.get("segment_rules"))}
    manifest = root.parent / "input_manifest.json"
    inputs = []
    if manifest.is_file():
        source = read_json(manifest)
        page["result_model"] = source.get("weights", "")
        inputs = source.get("images") or []
    if data.get("include_inputs") is True:
        # A model switch reuses the original order, including items outside the current page.
        page["inputs"] = [{"path": item.get("path"), "sha256": item.get("sha256")}
                          for item in inputs if isinstance(item, dict)]
        if len(page["inputs"]) != len(inputs):
            page["inputs"] = []
    columns = ("index", "filename", "source_class", "task", "summary", "decision", "display_score", "inference_sec", "elapsed_sec", "error")
    rows = []
    for record in page["results"]:
        row = {key: record.get(key) for key in columns}
        row["finding_summary"] = counts_label(record, options.get("segment_rules"))
        index = row["index"]
        if type(index) is int and 0 <= index < len(inputs) and isinstance(inputs[index], dict):
            row.update(input_path=inputs[index].get("path"), input_sha256=inputs[index].get("sha256"))
        if row["task"] == "segment":
            evaluation = (record.get("details") or {}).get("segmentation_evaluation") or {}
            row["source_class"] = ", ".join(mask_classes(evaluation))
        if data.get("thumbnails"):
            thumb = root / f"{row['index']}.thumb.png"
            if thumb.is_file():
                row["thumbnail_png"] = base64.b64encode(thumb.read_bytes()).decode("ascii")
        rows.append(row)
    page["results"] = rows
    return page


def review_image(root, index, *, cam=False, size=1200, region_id=None, segment_rules=None, raw_mask=False,
                 cam_opacity=.5, cam_low=0, cam_high=1, detail_box=None, fast_preview=False):
    import numpy as np
    from PIL import Image
    from core.heatmap import render_heatmap
    from core.spatial_preview import draw_detection_boxes, segmentation_preview

    if type(index) is not int or index < 0:
        raise ValueError("추론 이미지 번호가 올바르지 않습니다.")
    if type(size) is not int or not 1 <= size <= 4096:
        raise ValueError("표시 크기는 1~4096 정수여야 합니다.")
    record = read_json(root / f"{index}.json")
    if record.get("index") != index:
        raise ValueError("추론 이미지 번호가 다릅니다.")
    original = overlay = labels = truth = None
    cam_available = False
    details = record.get("details") or {}
    regions = details.get("segmentation_regions") or []
    kept = details.get("defects") or []
    filtered = False
    if record.get("task") == "segment" and "defects" in details:
        from core.segment_defects import judge
        kept = judge(details, segment_rules)["kept"]
        filtered = len(kept) != len(details.get("defects") or [])
    cached = root / f"{index}.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as stored:
            keys = set(stored.files)
            original = stored["original"] if "original" in keys else None
            heatmap = record.get("heatmap")
            cam_available = bool(heatmap and original is not None and "activation" in keys)
            render_cam = cam and region_id is None and cam_available
            # Don't read an entire RGB plane that the chosen view will replace.
            if ("preview" in keys and region_id is None and not render_cam
                    and not (filtered and not raw_mask and original is not None)):
                overlay = stored["preview"]
            if "ground_truth" in keys and original is not None:
                evaluation = details.get("segmentation_evaluation") or {}
                x, y, right, bottom = evaluation["crop_box"]
                target = stored["ground_truth"]
                foreground = np.where(target == 255, 0, target)
                region = original[y:bottom, x:right]
                painted, _ = segmentation_preview(foreground, region, len(evaluation["class_names"]))
                truth = original.copy()
                truth[y:bottom, x:right] = painted
            if region_id is not None and "labels" in keys:
                labels = stored["labels"]
            if render_cam:
                _, overlay = render_heatmap(stored["activation"], original, cam_opacity, cam_low, cam_high,
                                            valid_mask=stored["valid_mask"] if "valid_mask" in keys else None)
                if heatmap.get("detections") is not None:
                    overlay = draw_detection_boxes(overlay, heatmap["detections"])

    if filtered and not raw_mask and region_id is None and original is not None:
        # Connected components are measured on the model grid. Display the exact
        # accepted boxes rather than guessing corresponding IDs on a resized mask.
        from core.spatial_preview import draw_defect_boxes
        overlay = draw_defect_boxes(original, kept) if kept else original

    if region_id is not None:
        if type(region_id) is not int or not 0 <= region_id < len(regions) or labels is None or original is None:
            raise ValueError("선택한 분할 영역의 픽셀 맵이 없습니다.")
        import cv2
        item = regions[region_id]
        selected = cv2.compare(labels, int(item["class_id"]), cv2.CMP_EQ)
        x, y, width, height = cv2.boundingRect(selected)
        count, components, stats, _ = cv2.connectedComponentsWithStats(selected[y:y + height, x:x + width], connectivity=8)
        wanted = int(item["index"])
        if not 1 <= wanted < count:
            raise ValueError("선택한 영역 번호가 원본 클래스 마스크에 없습니다.")
        a, b, w, h, area = map(int, stats[wanted])
        if [x + a, y + b, x + a + w, y + b + h] != item["bbox"] or area != item["area_px"]:
            raise ValueError("선택한 영역 좌표가 저장된 결과와 다릅니다.")
        single = np.zeros_like(labels)
        single[y:y + height, x:x + width][components == wanted] = item["class_id"]
        overlay, _ = segmentation_preview(single, original, max(2, int(item["class_id"]) + 1), labels=single)

    height, width = original.shape[:2] if original is not None else (0, 0)
    if detail_box is not None:
        if (not isinstance(detail_box, list) or len(detail_box) != 4
                or any(type(v) is not int for v in detail_box)
                or not 0 <= detail_box[0] < detail_box[2] <= width
                or not 0 <= detail_box[1] < detail_box[3] <= height):
            raise ValueError("원본 범위 안의 확대 영역을 지정하세요.")
        left, top, right, bottom = detail_box

    # Only WPF overviews opt in. Three 1200² RGB planes fit in 17 MiB
    # including base64. Keep the regular PNG protocol for zoom and legacy clients.
    planes = {}
    overview = fast_preview and detail_box is None and size <= 1200 and original is not None
    raw = (overview and all(a is None or (a.dtype == np.uint8 and a.shape == (height, width, 3))
                            for a in (original, overlay, truth)))
    if raw and width * height > 256 ** 2:
        # Flat backgrounds are cheaper to transmit as a lightly compressed PNG.
        # Sample at most 64×64 adjacent pairs. Only the transport changes.
        dy, dx = (height + 63) // 64, (width + 63) // 64
        left = original[::dy, :-1:dx]
        if left.size and np.count_nonzero(left != original[::dy, 1::dx]) < .1 * left.size:
            raw = False

    def encode(name, array):
        if array is None:
            planes[name + "_png"] = None
            return
        # Crop after rendering so a box edge, mask outline or heatmap is identical
        # to the same pixels of the full cached image, including at crop borders.
        if detail_box is not None:
            if array.shape[:2] != (height, width):
                raise ValueError("저장된 결과와 원본의 확대 좌표가 다릅니다.")
            array = array[top:bottom, left:right]
        image = Image.fromarray(array)
        # Three RGB PNGs, even for noisy inputs, need ~48 MiB after base64
        # at 4 MP each. Leave room for metadata in the 64 MiB DVW1 frame.
        limit = 12 * 1024**2 / max(3, len(image.getbands()))
        edge = min(size, int(max(image.size) * (limit / (image.width * image.height)) ** .5))
        image.thumbnail((edge, edge))
        if raw:
            planes["preview_width"], planes["preview_height"] = image.size
            planes[name + "_rgb"] = base64.b64encode(image.tobytes()).decode("ascii")
            return
        stream = io.BytesIO()
        image.save(stream, format="PNG", compress_level=1 if detail_box is not None or overview else 6)
        planes[name + "_png"] = base64.b64encode(stream.getvalue()).decode("ascii")

    encode("original", original)
    if overlay is None or overlay is original:
        if raw:
            planes["result_is_original"] = True
        else:
            planes["result_png"] = planes["original_png"]
    else:
        encode("result", overlay)
    encode("ground_truth", truth)
    if fast_preview and detail_box is None:
        planes["findings"] = findings(record, kept, width, height, raw_mask=raw_mask, region_id=region_id)
    return {"index": index, "path": record["image_path"], **planes, "cam_available": cam_available,
            "source_width": width, "source_height": height, "detail_box": detail_box,
            "evaluation": details.get("segmentation_evaluation"), "defects": kept, "filtered": filtered,
            "detections": details.get("detections", []), "regions": regions, "error": record.get("error", "")}
