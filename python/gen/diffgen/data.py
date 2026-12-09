"""학습 샘플: 원본 해상도 패치 + (생성 영역 마스크, 조건). 작업 종류·클래스와 무관하게 같은 형식.

    패치 하나 = 아래 셋 중 하나
      'defect' : 라벨된 불량 하나를 포함한 패치. 마스크 = 그 불량 모양을 dilation만큼 넓힌 영역, 조건 = 불량 클래스
      'normal' : 무작위 모양 마스크(불량 픽셀은 피함), 조건 = 0(정상) → 주변처럼 자연스럽게 채우기
      'whole'  : 패치 전체를 생성, 조건 = 이미지 클래스(없으면 0) → 유사 이미지 생성
"""

from __future__ import annotations

from collections import OrderedDict
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .workspace import read_image


def to_channels(image, channels):
    if channels == 1:
        return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def detect_channels(entries, limit=50):
    """모든 이미지가 회색(또는 R=G=B)이면 1, 아니면 3."""
    for entry in entries[:limit]:
        image = read_image(entry["path"])
        if image.ndim == 3 and not (np.array_equal(image[..., 0], image[..., 1])
                                    and np.array_equal(image[..., 1], image[..., 2])):
            return 3
    return 1


def components(label, max_per_image=200):
    """라벨의 불량 덩어리 목록: (클래스, x, y, w, h, 덩어리 번호 맵 정보)."""
    rows = []
    for cls in np.unique(label):
        cls = int(cls)
        if cls in (0, 255):
            continue
        count, ids, stats, _ = cv2.connectedComponentsWithStats((label == cls).astype(np.uint8), connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area > 0:
                rows.append({"class": cls, "box": (int(x), int(y), int(w), int(h)), "index": index, "area": int(area)})
    return rows[:max_per_image]


def random_shape(size, rng, *, min_frac=0.04, max_frac=0.35):
    """정상 채우기 학습용 무작위 마스크 (사각형 · 타원 · 붓선)."""
    mask = np.zeros((size, size), np.uint8)
    kind = rng.integers(0, 3)
    s = int(size * rng.uniform(min_frac ** 0.5, max_frac ** 0.5))
    cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
    if kind == 0:
        w, h = max(2, int(s * rng.uniform(0.4, 1.6))), max(2, int(s * rng.uniform(0.4, 1.6)))
        cv2.rectangle(mask, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), 1, -1)
    elif kind == 1:
        cv2.ellipse(mask, (cx, cy), (max(1, s // 2), max(1, int(s * rng.uniform(0.2, 0.8)))),
                    float(rng.uniform(0, 180)), 0, 360, 1, -1)
    else:
        points = [(cx, cy)]
        for _ in range(int(rng.integers(2, 6))):
            points.append((int(np.clip(points[-1][0] + rng.normal(0, s / 2), 0, size - 1)),
                           int(np.clip(points[-1][1] + rng.normal(0, s / 2), 0, size - 1))))
        cv2.polylines(mask, [np.array(points, np.int32)], False, 1, thickness=max(1, int(s * rng.uniform(0.05, 0.25))))
    return mask


class PatchSamples(Dataset):
    """작업 공간 이미지에서 패치를 무작위로 뽑는다 (epoch 개념 없이 samples개)."""

    def __init__(self, workspace, entries, *, patch, channels, samples, dilation=3, flips=True,
                 image_classes=(), seed=0, fixed=False, cache_mb=1024):
        if not entries:
            raise ValueError("학습할 이미지가 없습니다")
        self.ws, self.entries, self.patch, self.channels = workspace, list(entries), int(patch), int(channels)
        self.samples, self.dilation, self.flips, self.fixed, self.seed = int(samples), int(dilation), flips, fixed, seed
        self.region_classes = len(workspace.classes)
        self.image_index = {name: i + 1 for i, name in enumerate(image_classes)}
        self._cache, self._bytes, self._limit = OrderedDict(), 0, int(cache_mb) * 1024 * 1024
        self.defects = []                                     # (entry 번호, 덩어리)
        for index, entry in enumerate(self.entries):
            if entry.get("mask"):
                label = workspace.read_label(entry)
                if label is not None:
                    self.defects += [(index, comp) for comp in components(label)]

    def __len__(self):
        return self.samples

    def _load(self, index):
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        entry = self.entries[index]
        image = to_channels(read_image(entry["path"]), self.channels)
        label = self.ws.read_label(entry, image.shape)
        if label.shape != image.shape[:2]:
            raise ValueError(f"라벨 크기가 이미지와 다릅니다: {entry['path']}")
        # 패치보다 작은 이미지는 가장자리를 반사로 채운다 (채운 곳은 정상 픽셀처럼 보임)
        pad_y, pad_x = max(0, self.patch - image.shape[0]), max(0, self.patch - image.shape[1])
        if pad_y or pad_x:
            mode = cv2.BORDER_REFLECT_101 if pad_y < image.shape[0] and pad_x < image.shape[1] else cv2.BORDER_REPLICATE
            image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x, mode)
            label = cv2.copyMakeBorder(label, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT, value=255)
        item = (image, label)
        size = image.nbytes + label.nbytes
        if size <= self._limit:
            while self._cache and self._bytes + size > self._limit:
                _, old = self._cache.popitem(last=False)
                self._bytes -= old[0].nbytes + old[1].nbytes
            self._cache[index] = item
            self._bytes += size
        return item

    def _origin(self, shape, box, rng):
        """덩어리 상자가 패치 안 임의 위치에 들어가는 왼쪽 위 (상자가 패치보다 크면 상자 안 임의 위치)."""
        height, width = shape[:2]
        x, y, w, h = box
        p = self.patch
        lo_x, hi_x = (x + w - p, x) if w <= p else (x, x + w - p)
        lo_y, hi_y = (y + h - p, y) if h <= p else (y, y + h - p)
        ox = int(rng.integers(min(lo_x, hi_x), max(lo_x, hi_x) + 1))
        oy = int(rng.integers(min(lo_y, hi_y), max(lo_y, hi_y) + 1))
        return int(np.clip(ox, 0, width - p)), int(np.clip(oy, 0, height - p))

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, idx) if self.fixed else None)
        p = self.patch
        has_defects = bool(self.defects)
        mode = rng.choice(["defect", "normal", "whole"], p=[0.45, 0.25, 0.30] if has_defects else [0, 0.4, 0.6])
        if mode == "defect":
            entry_index, comp = self.defects[int(rng.integers(len(self.defects)))]
            image, label = self._load(entry_index)
            ox, oy = self._origin(image.shape, comp["box"], rng)
        else:
            entry_index = int(rng.integers(len(self.entries)))
            image, label = self._load(entry_index)
            ox, oy = int(rng.integers(0, image.shape[1] - p + 1)), int(rng.integers(0, image.shape[0] - p + 1))
            if mode == "whole":
                # 유사 이미지는 '정상'만 배운다: 라벨된 불량이 없는 패치를 고른다 (최대 30번 다시 뽑기).
                # 불량이 섞인 패치로 배우면 라벨 없는 불량이 든 유사 이미지가 나와, 정상 데이터로 쓰면 학습을 오염시킨다.
                for _ in range(30):
                    window = label[oy:oy + p, ox:ox + p]
                    if not np.any((window > 0) & (window != 255)):
                        break
                    entry_index = int(rng.integers(len(self.entries)))
                    image, label = self._load(entry_index)
                    ox, oy = int(rng.integers(0, image.shape[1] - p + 1)), int(rng.integers(0, image.shape[0] - p + 1))
        crop = image[oy:oy + p, ox:ox + p]
        lab = label[oy:oy + p, ox:ox + p]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilation + 1,) * 2)
        region, whole, image_class = 0, 0, 0
        if mode == "defect":
            cls = comp["class"]
            count, ids = cv2.connectedComponents((lab == cls).astype(np.uint8), connectivity=8)
            # 패치 안에서 그 덩어리(상자 중심에 가장 가까운 것)만 생성 대상으로
            x, y, w, h = comp["box"]
            cx, cy = x + w // 2 - ox, y + h // 2 - oy
            pick = ids[int(np.clip(cy, 0, p - 1)), int(np.clip(cx, 0, p - 1))]
            if pick == 0 and count > 1:
                pick = int(np.bincount(ids.ravel())[1:].argmax()) + 1
            mask = cv2.dilate((ids == pick).astype(np.uint8), kernel) if count > 1 else np.zeros((p, p), np.uint8)
            region = cls
            if not mask.any():
                mode = "normal"
        if mode == "normal":
            defects = cv2.dilate(((lab > 0) & (lab != 255)).astype(np.uint8), kernel)
            mask = random_shape(p, rng) * (1 - defects)
            region = 0
            if not mask.any():
                mode = "whole"
        if mode == "whole":
            mask = np.ones((p, p), np.uint8)
            whole = 1
            region = self.region_classes + 1                      # 영역 조건 없음
            name = self.entries[entry_index].get("image_class")
            image_class = self.image_index.get(name, 0) if name else 0
        if not self.fixed:                                        # 조건 비우기 (classifier-free guidance 학습)
            if whole and rng.random() < 0.15:
                image_class = 0
            if not whole and region > 0 and rng.random() < 0.1:
                region = self.region_classes + 1
        if self.flips:
            if rng.random() < 0.5:
                crop, mask = crop[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                crop, mask = crop[::-1], mask[::-1]
        pixels = np.ascontiguousarray(crop, dtype=np.float32) / 127.5 - 1.0
        x0 = torch.from_numpy(pixels[None] if pixels.ndim == 2 else pixels.transpose(2, 0, 1).copy())
        m = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None]
        return {"x0": x0, "known": x0 * (1 - m), "mask": m, "region": region, "image": image_class, "whole": whole}


def shape_library(workspace, entries, limit=400):
    """자동 배치용 실제 불량 모양 (클래스, 0/1 마스크 조각). 생성 모델과 함께 저장한다."""
    shapes = []
    for entry in entries:
        if not entry.get("mask"):
            continue
        label = workspace.read_label(entry)
        if label is None:
            continue
        for comp in components(label):
            x, y, w, h = comp["box"]
            piece = (label[y:y + h, x:x + w] == comp["class"]).astype(np.uint8)
            count, ids = cv2.connectedComponents(piece, connectivity=8)
            if count > 2:
                piece = (ids == int(np.bincount(ids.ravel())[1:].argmax()) + 1).astype(np.uint8)
            shapes.append({"class": comp["class"], "h": int(h), "w": int(w),
                           "bits": np.packbits(piece.ravel()).tobytes()})
    random.Random(0).shuffle(shapes)
    return shapes[:limit]


def unpack_shape(shape):
    bits = np.unpackbits(np.frombuffer(shape["bits"], np.uint8))[: shape["h"] * shape["w"]]
    return bits.reshape(shape["h"], shape["w"]).astype(np.uint8)
