"""Data Gen 작업 공간: 어떤 이미지든 등록하고, 만들고 싶은 불량만 라벨링한다 (작업 종류·클래스 무관).

    <프로젝트>/datagen_studio/
      workspace.json      등록 이미지, 불량 클래스, 이미지 클래스, 학습/검증 구분
      labels/<id>.png     불량 영역 라벨 (0 = 배경, 1..K = 불량 클래스, 255 = 학습 제외). 원본 이미지는 건드리지 않는다.
      runs/<run>/         학습한 생성 모델
      batches/<batch>/    생성 결과 (images · masks · labels · batch.json)

    라벨이 없는 이미지 → '유사 이미지' 학습에만 쓰인다.
    라벨이 있는 이미지 → 그 영역은 해당 불량 클래스 그리기, 나머지는 정상 채우기 학습에도 쓰인다.
    이미지 클래스(선택) → 분류 프로젝트처럼 이미지 단위 종류가 있으면 종류별 유사 이미지를 만든다.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FOLDER = "datagen_studio"


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read_image(path):
    """8비트 회색 또는 BGR. 16비트·알파는 8비트 3채널/1채널로 맞추지 않고 거절한다 (값 범위가 달라 학습을 망친다)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"8비트 이미지만 지원합니다 (16비트 등은 제외): {path}")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def write_png(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise ValueError(f"PNG 저장 실패: {path}")
    encoded.tofile(str(path))


def image_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())


class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "workspace.json"
        self.data = {"version": 1, "classes": [], "image_classes": [], "images": []}
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self._images_by_id = {entry["id"]: entry for entry in self.data["images"]}

    @classmethod
    def for_project(cls, project):
        return cls(Path(project.project_dir) / FOLDER)

    # ── 기본 ──────────────────────────────────────────────
    def save(self):
        _atomic_json(self.path, self.data)

    @property
    def classes(self):
        return list(self.data["classes"])

    @property
    def image_classes(self):
        return list(self.data["image_classes"])

    @property
    def images(self):
        return list(self.data["images"])

    def label_path(self, entry):
        return self.root / entry["mask"] if entry.get("mask") else None

    @staticmethod
    def _id(path):
        return hashlib.sha1(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]

    def find(self, image_id):
        return self._images_by_id[image_id]

    def set_classes(self, names, *, save=True):
        """불량 클래스 이름 목록. 이름은 자유(작업 종류와 무관). 기존 라벨 번호가 바뀌지 않게 뒤에 추가만 허용."""
        names = [str(n).strip() for n in names]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise ValueError("불량 클래스 이름은 비어 있지 않고 서로 달라야 합니다")
        if names[:len(self.data["classes"])] != self.data["classes"]:
            raise ValueError("기존 불량 클래스의 순서·이름은 바꿀 수 없습니다 (라벨 번호가 달라짐). 새 클래스는 뒤에 추가하세요")
        if len(names) > 254:
            raise ValueError("불량 클래스는 254개까지입니다")
        self.data["classes"] = names
        if save:
            self.save()

    def add_class(self, name, *, save=True):
        name = name.strip()
        if name in self.data["classes"]:
            return self.data["classes"].index(name) + 1
        self.set_classes(self.data["classes"] + [name], save=save)
        return len(self.data["classes"])

    def _image_class(self, name):
        if not name:
            return None
        if name not in self.data["image_classes"]:
            self.data["image_classes"].append(str(name))
        return str(name)

    # ── 이미지 등록 ───────────────────────────────────────
    def add_images(self, paths, *, split="train", image_class=None, save=True):
        if split not in ("train", "val"):
            raise ValueError("학습/검증 구분은 train 또는 val")
        added = 0
        for path in paths:
            path = Path(path).resolve()
            image_id = self._id(path)
            if image_id in self._images_by_id:
                continue
            entry = {"id": image_id, "path": str(path), "split": split,
                     "image_class": self._image_class(image_class), "mask": None}
            self.data["images"].append(entry)
            self._images_by_id[image_id] = entry
            added += 1
        if save:
            self.save()
        return added

    def add_folder(self, folder, *, split="train", image_class=None):
        files = list(self._readable_files(folder))
        if not files and not image_files(folder):
            raise ValueError(f"이미지가 없습니다: {folder}")
        return self.add_images(files, split=split, image_class=image_class)

    def remove(self, image_ids):
        ids = set(image_ids)
        for entry in self.data["images"]:
            if entry["id"] in ids and entry.get("mask"):
                (self.root / entry["mask"]).unlink(missing_ok=True)
        self.data["images"] = [e for e in self.data["images"] if e["id"] not in ids]
        self._images_by_id = {entry["id"]: entry for entry in self.data["images"]}
        self.save()

    def set_split(self, image_ids, split):
        if split not in ("train", "val"):
            raise ValueError("학습/검증 구분은 train 또는 val")
        ids = set(image_ids)
        for entry in self.data["images"]:
            if entry["id"] in ids:
                entry["split"] = split
        self.save()

    # ── 라벨 ─────────────────────────────────────────────
    def read_label(self, entry, shape=None):
        path = self.label_path(entry)
        if path is None:
            if shape is None:
                return None
            return np.zeros(shape[:2], np.uint8)
        if not path.is_file():
            raise ValueError(f"등록된 라벨 파일이 없습니다: {path}")
        label = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if label is None or label.ndim != 2:
            raise ValueError(f"라벨 PNG 오류: {path}")
        return label

    def save_label(self, image_id, label, *, save=True):
        """불량 영역 라벨 저장. 전부 0이면 라벨을 지운다 (= 불량 없는 이미지).

        save=False: workspace.json 저장을 미룬다 (프로젝트 가져오기처럼 수천 장을 연달아 넣을 때 마지막에 한 번).
        """
        entry = self.find(image_id)
        label = np.asarray(label, dtype=np.uint8)
        valid = label[label != 255]
        if valid.size and valid.max() > len(self.data["classes"]):
            raise ValueError("라벨에 등록되지 않은 불량 클래스 번호가 있습니다")
        if not np.any(label):
            if entry.get("mask"):
                (self.root / entry["mask"]).unlink(missing_ok=True)
            entry["mask"], entry["defects"] = None, 0
        else:
            entry["mask"] = f"labels/{image_id}.png"
            write_png(self.root / entry["mask"], label)
            # 표에 보일 불량 덩어리 수 (화면 갱신 때 라벨을 다시 읽지 않게)
            entry["defects"] = int(sum(cv2.connectedComponents((label == c).astype(np.uint8))[0] - 1
                                       for c in np.unique(label) if c not in (0, 255)))
        if save:
            self.save()

    def summary(self):
        rows = self.data["images"]
        labeled = sum(1 for e in rows if e.get("mask"))
        return {"images": len(rows), "train": sum(e["split"] == "train" for e in rows),
                "val": sum(e["split"] == "val" for e in rows), "labeled": labeled,
                "classes": len(self.data["classes"]), "image_classes": len(self.data["image_classes"])}

    # ── 프로젝트 가져오기 (분류·탐지·분할·이상검출) ──────────────
    def import_project(self, project, *, splits=("train", "val")):
        """현재 프로젝트의 이미지와 라벨을 작업 공간으로 (원본은 그대로). 가져온 이미지 수를 돌려준다."""
        # Import only appends entries and class names. A later invalid mask must not
        # leave orphan PNGs or half-imported entries behind for the next attempt.
        previous = {key: len(self.data[key]) for key in ("images", "classes", "image_classes")}
        try:
            return self._import_project(project, splits)
        except BaseException:
            added = self.data["images"][previous["images"]:]
            for key, length in previous.items():
                del self.data[key][length:]
            for entry in added:
                self._images_by_id.pop(entry["id"], None)
                if entry.get("mask"):
                    self.label_path(entry).unlink(missing_ok=True)
            raise

    def _import_project(self, project, splits):
        root = Path(project.data.root)
        task = project.task
        names = list(project.data.class_names or [])
        added = 0
        for split in splits:
            target = "val" if split == "val" else "train"
            if task == "classify":
                for folder in sorted(p for p in (root / split).glob("*") if p.is_dir()):
                    added += self.add_images(self._readable_files(folder), split=target, image_class=folder.name, save=False)
            elif task == "anomaly":
                sources = [(root / "train" / "good", "good")] if split == "train" else \
                          [(root / "test" / "good", "good"), (root / "test" / "defect", "defect")]
                for folder, cls in sources:
                    if folder.is_dir():
                        added += self.add_images(self._readable_files(folder), split=target, image_class=cls, save=False)
            elif task in ("segment", "detect", "obb"):
                folder = root / "images" / split
                if task == "segment":
                    from dataset.spatial_data import semantic_training_pairs
                    # Match the training loader's nested paths and reject ambiguous or orphan masks.
                    pairs, _ = semantic_training_pairs(folder, root / "masks" / split)
                else:
                    pairs = ((path, root / "labels" / split / path.relative_to(folder).with_suffix(".txt"))
                             for path in image_files(folder))
                for path, label_path in pairs:
                    image = self._new_image(path)
                    if image is None:
                        continue
                    label = self._project_label(path, label_path, task, names, image.shape[:2])
                    added += self.add_images([path], split=target, save=False)
                    if label is not None:
                        image_id = self._id(path)
                        destination = self.root / "labels" / f"{image_id}.png"
                        if destination.exists():
                            raise FileExistsError(f"같은 이름의 라벨이 이미 있습니다: {destination}")
                        self.save_label(image_id, label, save=False)
            else:
                raise ValueError(f"가져올 수 없는 작업 종류: {task}")
        self.save()
        return added

    def _new_image(self, path):
        # Existing workspace annotations may have been edited by the operator.
        if self._id(path) in self._images_by_id:
            return None
        try:
            return read_image(path)
        except (OSError, ValueError, cv2.error):
            # A corrupt or unsupported image should not enter the training set.
            return None

    def _readable_files(self, folder):
        return (path for path in image_files(folder) if self._new_image(path) is not None)

    def _project_label(self, image_path, label_path, task, names, shape):
        if task == "segment":
            from dataset.spatial_data import load_semantic_mask
            if label_path is None:
                return None
            # Read original class indices (including palette images) before mapping by name.
            source, _ = load_semantic_mask(image_path, label_path, len(names))
            if source.shape != shape:
                raise ValueError(f"라벨 크기가 이미지와 다릅니다: {image_path}")
            label = np.where(source == 255, 255, 0).astype(np.uint8)
            for value in np.unique(source):
                value = int(value)
                if value not in (0, 255):
                    label[source == value] = self.add_class(names[value], save=False)
            return label
        if not label_path.is_file():
            return None
        from dataset.spatial_data import read_spatial_labels
        label = np.zeros(shape, np.uint8)
        height, width = shape
        for row in read_spatial_labels(label_path, task, len(names)):
            cls = self.add_class(names[int(row[0])], save=False)
            if task == "detect":
                cx, cy, w, h = row[1:]
                x0, y0 = int(round((cx - w / 2) * width)), int(round((cy - h / 2) * height))
                x1, y1 = int(round((cx + w / 2) * width)), int(round((cy + h / 2) * height))
                label[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = cls
            else:
                points = (np.asarray(row[1:]).reshape(-1, 2) * [width, height]).round().astype(np.int32)
                cv2.fillPoly(label, [points], int(cls))
        return label if label.any() else None
