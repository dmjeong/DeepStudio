"""Project-owned inference results and diagnosis images for desktop review."""

import base64
import io
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from core.inference_review import review_page
from webapp.storage import read_json, write_json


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


def review(root, project, data):
    records = [read_json(path) for path in root.glob("*.json") if path.stem.isdecimal()]
    options = {key: data[key] for key in ("class_name", "decision", "search", "sort", "descending", "threshold", "segment_rules") if key in data}
    # The table needs only display fields. Load the defect/IoU arrays on row selection.
    page = review_page(records, project=project, offset=data.get("offset", 0), limit=data.get("limit", 100), **options)
    columns = ("index", "filename", "source_class", "task", "summary", "decision", "display_score", "inference_sec", "elapsed_sec", "error")
    page["results"] = [{key: row.get(key) for key in columns} for row in page["results"]]
    if data.get("thumbnails"):
        for row in page["results"]:
            thumb = root / f"{row['index']}.thumb.png"
            if thumb.is_file():
                row["thumbnail_png"] = base64.b64encode(thumb.read_bytes()).decode("ascii")
    return page


def review_image(root, index, *, cam=False, size=1200, region_id=None):
    import numpy as np
    from PIL import Image
    from core.heatmap import render_heatmap
    from core.spatial_preview import draw_detection_boxes, segmentation_preview

    if type(index) is not int or index < 0:
        raise ValueError("추론 이미지 번호가 올바르지 않습니다.")
    record = read_json(root / f"{index}.json")
    if record.get("index") != index:
        raise ValueError("추론 이미지 번호가 다릅니다.")
    original = overlay = labels = truth = None
    details = record.get("details") or {}
    regions = details.get("segmentation_regions") or []
    cached = root / f"{index}.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as stored:
            original = stored["original"] if "original" in stored else None
            overlay = stored["preview"] if "preview" in stored else None
            if "ground_truth" in stored and original is not None:
                evaluation = details.get("segmentation_evaluation") or {}
                x, y, right, bottom = evaluation["crop_box"]
                target = stored["ground_truth"]
                foreground = np.where(target == 255, 0, target)
                region = original[y:bottom, x:right]
                painted, _ = segmentation_preview(foreground, region, len(evaluation["class_names"]))
                truth = original.copy()
                truth[y:bottom, x:right] = painted
            heatmap = record.get("heatmap")
            if region_id is not None and "labels" in stored:
                labels = stored["labels"]
            if cam and region_id is None and heatmap and original is not None and "activation" in stored:
                _, overlay = render_heatmap(stored["activation"], original, .5, 0, 1,
                                            valid_mask=stored["valid_mask"] if "valid_mask" in stored else None)
                if heatmap.get("detections") is not None:
                    overlay = draw_detection_boxes(overlay, heatmap["detections"])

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

    def encode(array):
        if array is None:
            return None
        image = Image.fromarray(array)
        image.thumbnail((size, size))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return base64.b64encode(stream.getvalue()).decode("ascii")

    return {"index": index, "path": record["image_path"], "original_png": encode(original),
            "result_png": encode(overlay if overlay is not None else original), "ground_truth_png": encode(truth),
            "evaluation": details.get("segmentation_evaluation"), "defects": details.get("defects", []),
            "detections": details.get("detections", []), "regions": regions, "error": record.get("error", "")}
