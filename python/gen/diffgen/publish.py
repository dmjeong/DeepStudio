"""생성 묶음 → 현재 프로젝트의 학습 데이터 (작업 종류에 맞춰 변환, 클래스는 '이름'으로 연결).

    묶음 항목: 이미지 + 불량 라벨(0 배경, 1..K = Data Gen 불량 클래스) + 이미지 클래스(유사 이미지일 때)

    분할(segment)  images/<split>/  + masks/<split>/  (프로젝트 클래스 번호로 바꿔 씀, 0 = 배경)
    탐지(detect)   images/<split>/  + labels/<split>/ (YOLO: class cx cy w h)
    OBB(obb)       images/<split>/  + labels/<split>/ (축 정렬 상자의 네 꼭짓점)
    분류(classify) <split>/<클래스>/  (이미지 클래스, 없으면 가장 큰 불량의 클래스, 불량 없으면 거절)
    이상검출       불량 있음 → test/defect, 불량 없음 → train/good

    프로젝트에 없는 클래스 이름이 하나라도 있으면 아무것도 쓰지 않고 그 이름들을 알려 준다 (프로젝트에 먼저 추가).
    기존 파일은 덮어쓰지 않는다 (이름 = dg_<묶음>_<항목>.png).
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from core.annotation_journal import project_edit_lock, recover_pending

from .workspace import _atomic_json

def load_batch(folder):
    folder = Path(folder)
    return json.loads((folder / "batch.json").read_text(encoding="utf-8"))


def set_status(folder, item_ids, status):
    if status not in ("pending", "approved", "rejected"):
        raise ValueError("검수 상태 오류")
    batch = load_batch(folder)
    for item in batch["items"]:
        if item["id"] in set(item_ids):
            item["status"] = status
    _atomic_json(Path(folder) / "batch.json", batch)
    return batch


def published_in(item, project):
    """이 프로젝트에 이미 추가한 항목인가 (다른 프로젝트에 추가한 것은 상관없음)."""
    target = os.path.normcase(str(Path(project.project_dir).resolve()))
    records = _publications(item)
    return any(os.path.normcase(str(Path(r["project"]).resolve())) == target for r in records)


def _publications(item):
    return item.get("published_all") or ([item["published"]] if item.get("published") else [])


def _read_label(path):
    label = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if label is None or label.ndim != 2:
        raise ValueError(f"생성 라벨 오류: {path}")
    return label


def plan(folder, project, item_ids):
    """무엇을 어디에 쓸지 계산만 한다 (부족한 클래스가 있으면 ValueError, 아무것도 쓰지 않음)."""
    folder = Path(folder)
    batch = load_batch(folder)
    task = project.task
    names = list(project.data.class_names or [])
    index = {name: i for i, name in enumerate(names)}
    wanted = [item for item in batch["items"] if item["id"] in set(item_ids)]
    if not wanted:
        raise ValueError("추가할 항목을 선택하세요")
    done = [item["id"] for item in wanted if published_in(item, project)]
    if done:
        # 같은 생성 이미지가 한 프로젝트의 학습·검증 양쪽에 들어가면 검증이 학습 데이터를 보게 된다
        raise ValueError("이미 이 프로젝트에 추가한 항목: " + ", ".join(done))
    missing = set()
    actions = []
    for item in wanted:
        defects = [d["class_name"] for d in item["defects"]]
        if task in ("segment", "detect", "obb"):
            for name in defects:
                if name not in index:
                    missing.add(name)
            actions.append((item, None))
        elif task == "classify":
            target = item.get("image_class")
            if not target:
                if not item["defects"]:
                    raise ValueError(f"{item['id']}: 이미지 클래스도 불량도 없어 분류 폴더를 정할 수 없습니다")
                target = max(item["defects"], key=lambda d: d["area"])["class_name"]
            if target not in index:
                missing.add(target)
            actions.append((item, target))
        elif task == "anomaly":
            actions.append((item, "defect" if item["defects"] else "good"))
        else:
            raise ValueError(f"지원하지 않는 작업 종류: {task}")
    if missing:
        raise ValueError("프로젝트에 없는 클래스: " + ", ".join(sorted(missing)) +
                         ". 데이터셋 화면에서 같은 이름의 클래스를 먼저 추가하세요")
    return batch, actions


def publish(folder, project, item_ids, *, split="train"):
    """Publish a complete selection without replacing files or crossing dataset splits."""
    if split not in ("train", "val"):
        raise ValueError("추가할 구분은 train 또는 val")
    with project_edit_lock(project):
        recover_pending(project)
        return _publish(Path(folder), project, item_ids, split)


def _publish(folder, project, item_ids, split):
    batch, actions = plan(folder, project, item_ids)
    root = Path(project.data.root).resolve()
    task = project.task
    index = {name: i for i, name in enumerate(project.data.class_names or [])}
    classes = batch["classes"]

    def destinations(item, target):
        name = f"dg_{batch['id']}_{item['id']}.png"
        if task == "segment":
            return [root / "images" / split / name, root / "masks" / split / name]
        if task in ("detect", "obb"):
            return [root / "images" / split / name, (root / "labels" / split / name).with_suffix(".txt")]
        if task == "classify":
            return [root / split / target / name]
        return [root / ("test/defect" if target == "defect" else "train/good") / name]

    plans = [(item, destinations(item, target)) for item, target in actions]
    written = [path for _item, paths in plans for path in paths]
    if len(set(written)) != len(written) or any(not path.resolve().is_relative_to(root) for path in written):
        raise ValueError("프로젝트 게시 경로가 올바르지 않습니다")
    existing = [str(path) for path in written if os.path.lexists(path)]
    if existing:
        raise FileExistsError("이미 있는 파일 (아무것도 추가하지 않음): " + ", ".join(existing[:5]) +
                              (f" 외 {len(existing) - 5}개" if len(existing) > 5 else ""))

    def batch_file(value):
        path = (folder / value).resolve(strict=True)
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError("묶음 파일 경로가 올바르지 않습니다")
        return path

    def create(rollback, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        rollback.callback(path.unlink, missing_ok=True)
        return stream

    # If decoding, staging or publishing any later item fails, remove only
    # files that this action created. Exclusive creation keeps a late conflict safe.
    with ExitStack() as rollback:
        for item, (image_dst, *target_paths) in plans:
            image_src = batch_file(item["image"])
            with image_src.open("rb") as source, create(rollback, image_dst) as output:
                shutil.copyfileobj(source, output)
            if target_paths:
                label = _read_label(batch_file(item["mask"]))
                with create(rollback, target_paths[0]) as output:
                    output.write(_annotation(task, label, item["defects"], classes, index))
            record = {"project": str(project.project_dir), "task": task, "split": split}
            item["status"] = "approved"
            item["published_all"] = [*_publications(item), record]
            item["published"] = record
        _atomic_json(folder / "batch.json", batch)
        rollback.pop_all()
    return written


def _annotation(task, label, defects, classes, index):
    if task == "segment":
        mapped = np.zeros_like(label)
        mapped[label == 255] = 255
        for value in np.unique(label):
            if value not in (0, 255):
                mapped[label == value] = index[classes[int(value) - 1]]
        success, png = cv2.imencode(".png", mapped)
        if not success:
            raise ValueError("정답 마스크를 PNG로 변환하지 못했습니다")
        return png.tobytes()

    h, w = label.shape
    lines = []
    for defect in defects:
        x, y, bw, bh = defect["bbox"]
        cls = index[defect["class_name"]]
        if task == "detect":
            lines.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        else:
            corners = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
            lines.append(f"{cls} " + " ".join(f"{px / w:.6f} {py / h:.6f}" for px, py in corners))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
