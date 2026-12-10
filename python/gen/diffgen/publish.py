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

import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from .workspace import _atomic_json, write_png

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
    target = str(Path(project.project_dir).resolve())
    records = item.get("published_all") or ([item["published"]] if item.get("published") else [])
    return any(str(Path(r["project"]).resolve()) == target for r in records)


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
    """선택 항목을 프로젝트 데이터에 추가하고 추가한 파일 경로 목록을 돌려준다."""
    if split not in ("train", "val"):
        raise ValueError("추가할 구분은 train 또는 val")
    folder = Path(folder)
    batch, actions = plan(folder, project, item_ids)
    root = Path(project.data.root)
    task = project.task
    names = list(project.data.class_names or [])
    index = {name: i for i, name in enumerate(names)}
    classes = batch["classes"]
    written = []

    def target_name(item):
        return f"dg_{batch['id']}_{item['id']}.png"

    def destinations(item, target):
        name = target_name(item)
        if task == "segment":
            return [root / "images" / split / name, root / "masks" / split / name]
        if task in ("detect", "obb"):
            return [root / "images" / split / name, (root / "labels" / split / name).with_suffix(".txt")]
        if task == "classify":
            return [root / split / target / name]
        return [root / ("test/defect" if target == "defect" else "train/good") / name]

    # 쓰기 전에 전부 확인: 중간에 기존 파일을 만나 일부만 쓰고 멈추면, 기록(batch.json)이 안 남아
    # 다시 추가할 때마다 앞 항목에서 계속 실패했다 → 하나라도 있으면 아무것도 쓰지 않는다
    existing = [str(path) for item, target in actions for path in destinations(item, target) if path.exists()]
    if existing:
        raise FileExistsError("이미 있는 파일 (아무것도 추가하지 않음): " + ", ".join(existing[:5]) +
                              (f" 외 {len(existing) - 5}개" if len(existing) > 5 else ""))

    def unique(path):
        if path.exists():
            raise FileExistsError(f"이미 있는 파일: {path}")
        return path

    for item, target in actions:
        image_src = folder / item["image"]
        label = _read_label(folder / item["mask"])
        name = target_name(item)
        if task == "segment":
            mapped = np.zeros_like(label)
            for value in np.unique(label):
                if value in (0, 255):
                    continue
                mapped[label == value] = index[classes[int(value) - 1]]
            image_dst = unique(root / "images" / split / name)
            mask_dst = unique(root / "masks" / split / name)
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_src, image_dst)
            write_png(mask_dst, mapped)
            written += [image_dst, mask_dst]
        elif task in ("detect", "obb"):
            h, w = label.shape
            lines = []
            for d in item["defects"]:
                x, y, bw, bh = d["bbox"]
                cls = index[d["class_name"]]
                if task == "detect":
                    lines.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                else:
                    corners = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
                    lines.append(f"{cls} " + " ".join(f"{px / w:.6f} {py / h:.6f}" for px, py in corners))
            image_dst = unique(root / "images" / split / name)
            label_dst = unique((root / "labels" / split / name).with_suffix(".txt"))
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            label_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_src, image_dst)
            label_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            written += [image_dst, label_dst]
        elif task == "classify":
            image_dst = unique(root / split / target / name)
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_src, image_dst)
            written.append(image_dst)
        else:  # anomaly
            image_dst = unique(root / ("test/defect" if target == "defect" else "train/good") / name)
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_src, image_dst)
            written.append(image_dst)
    for item, _target in actions:
        record = {"project": str(project.project_dir), "task": task, "split": split}
        item["status"] = "approved"
        item["published"] = record                                     # 마지막 추가 (화면 표시용)
        item["published_all"] = [*(item.get("published_all") or []), record]
    _atomic_json(folder / "batch.json", batch)
    return written
