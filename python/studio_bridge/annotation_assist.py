"""Run offline SAM2 assistance against a specific saved annotation revision."""

from io import BytesIO
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from core.annotation_assist import LocalSamAssist
from core.annotation_journal import guarded_dataset
from core.annotation_tools import atomic_write
from core.class_management import IMAGE_EXTENSIONS, _plain_path
from core.dataset_editor import annotation_revision, split_root
from models.sam2_assets import get_sam2_asset
from webapp.storage import digest, restore_project


@guarded_dataset
def _inspect_source(project, image, split):
    root = split_root(project, split)
    path = _plain_path(image)
    if not path.is_relative_to(root) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("선택한 데이터 분할의 원본 이미지를 지정하세요.")
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise FileNotFoundError(f"원본 이미지가 없습니다: {path}")
    with Image.open(path) as source:
        size = source.size
    return path, size, annotation_revision(project, path, split)


def _coordinate(value, minimum, maximum):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("AI 프롬프트 좌표를 원본 이미지 범위 안에 지정하세요.")
    return float(value)


def _prompts(data, width, height):
    rows = data.get("points", [])
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError("AI 프롬프트 점은 최대 128개까지 지정할 수 있습니다.")
    points = []
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("포함점은 1, 제외점은 0으로 지정하세요.")
        points.append(((_coordinate(row.get("x"), 0, width - 1),
                        _coordinate(row.get("y"), 0, height - 1)), row["label"]))
    box = data.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("AI 박스는 원본 좌표 [x0, y0, x1, y1]가 필요합니다.")
        x0, y0, x1, y1 = (_coordinate(value, 0, axis) for value, axis in zip(box, (width, height, width, height)))
        if x0 >= x1 or y0 >= y1:
            raise ValueError("AI 박스의 가로·세로 크기가 필요합니다.")
        box = (x0, y0, x1, y1)
    if not any(label == 1 for _, label in points) and box is None:
        raise ValueError("AI 영역을 제안하려면 포함점이나 박스를 지정하세요.")
    return points, box


def annotation_assist(context, payload):
    project_snapshot = payload.get("project")
    if not project_snapshot or project_snapshot.get("task") != "segment":
        raise ValueError("분할 프로젝트에서만 SAM2 정답 제안을 사용할 수 있습니다.")
    project = restore_project(project_snapshot)
    expected = payload.get("annotation_revision")
    if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("열어 둔 정답의 버전이 필요합니다.")
    image = payload.get("image")
    if not isinstance(image, str) or not Path(image).is_absolute():
        raise ValueError("원본 이미지의 절대 경로를 지정하세요.")
    split = payload.get("split", "train")
    model_id = payload.get("model_id", "sam2_hiera_tiny")
    if not isinstance(model_id, str):
        raise ValueError("SAM2 모델 ID가 올바르지 않습니다.")
    get_sam2_asset(model_id)
    device = payload.get("device", "auto")
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]{1,3})?", device):
        raise ValueError("SAM2 실행 장치는 자동, CPU 또는 CUDA를 선택하세요.")

    image_path, (width, height), revision = _inspect_source(project, image, split)
    expected_project = payload.get("project_digest")
    project_file = project_snapshot["filepath"]
    if revision != expected or not expected_project or digest(project_file) != expected_project:
        raise ValueError("원본 또는 정답이 변경됐습니다. 이미지를 다시 열어 주세요.")
    points, box = _prompts(payload, width, height)
    if context.cancelled():
        return {"status": "cancelled"}
    if payload.get("prepare_weights"):
        from .weights import prepare_weight

        if prepare_weight(context, model_id) is None:
            return {"status": "cancelled"}

    context.emit("log_message", [f"로컬 SAM2 제안 계산 · {model_id} · {device}"])
    engine = LocalSamAssist(model_id, device=device)
    mask = engine.predict(image_path, points=points, box=box)
    if context.cancelled():
        return {"status": "cancelled"}
    if mask.shape != (height, width) or mask.dtype != np.bool_:
        raise ValueError("SAM2 제안과 원본 이미지의 마스크 형식이 다릅니다.")
    if _inspect_source(project, image, split)[2] != revision or digest(project_file) != expected_project:
        raise ValueError("계산 중 원본 또는 정답이 변경되어 AI 제안을 폐기했습니다.")

    path = context.directory / "annotation-proposal.png"
    stream = BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(stream, format="PNG")
    atomic_write(path, stream.getvalue())
    return {"status": "completed", "output": {
        "width": width, "height": height, "mask_path": str(path), "image": str(image_path),
        "annotation_revision": revision, "model_id": model_id, "foreground_pixels": int(np.count_nonzero(mask)),
    }}
