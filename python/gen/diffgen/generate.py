"""생성: 유사 이미지(처음부터 / 실제 이미지 변형)와 지정 영역 불량. 결과는 작업 종류와 무관한 묶음으로 저장.

    유사 이미지
      처음부터 : 순수 노이즈 → 원하는 크기 전체를 창 단위로 생성 (질감·국소 구조 유사, 큰 배치는 자유롭게 변함)
      변형     : 실제 이미지에 strength만큼 노이즈 → 복원 (배치·구도 유지, 세부만 달라짐) ← 기본 추천

    불량
      요청 = (영역 마스크, 불량 클래스). 영역을 dilation만큼 넓혀 그 안만 생성하고 나머지 픽셀은 원본 그대로.
      자동 배치 = 학습 라벨의 실제 불량 모양을 회전·반전·크기 변화해 허용 영역의 빈 곳에 놓는다.
      라벨 = 생성 전후 차이가 큰 픽셀 (요청 영역 안) → 비면 요청 모양 그대로.

    저장 묶음  batches/<id>/images/*.png · masks/*.png(0 배경, 1..K 불량) · labels/*.txt(YOLO: 불량번호-1 cx cy w h) · batch.json
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import uuid

import cv2
import numpy as np
import torch

from .data import to_channels, unpack_shape
from .diffusion import cosine_alpha_bar, tiled_sample
from .workspace import _atomic_json, read_image, write_png


class Generator:
    def __init__(self, model, meta, device):
        self.model, self.meta, self.device = model, meta, device
        self.window = int(meta["patch"])
        self.channels = int(meta["channels"])
        self.classes = list(meta["classes"])
        self.image_classes = list(meta["image_classes"])
        self.alpha_bar = cosine_alpha_bar(int(meta.get("timesteps", 1000)))
        self.dilation = int(meta.get("dilation", 3))
        # 한 번에 계산할 창 수: GPU는 크게 묶어야 빠르고, CPU는 8이면 충분하다
        self.tile_batch = 32 if device.type == "cuda" else 8

    @classmethod
    def load(cls, path, device="auto"):
        from .train import load_generator
        return cls(*load_generator(path, device))

    # ── 변환 ──────────────────────────────────────────────
    def _tensor(self, image):
        pixels = to_channels(image, self.channels).astype(np.float32) / 127.5 - 1
        array = pixels[None] if pixels.ndim == 2 else pixels.transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(array))[None].to(self.device)

    def _image(self, tensor):
        array = ((tensor[0].float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        return array[0] if array.shape[0] == 1 else array.transpose(1, 2, 0)

    def _pad(self, image):
        """창보다 작은 이미지는 반사로 채워 생성하고 원래 크기로 자른다."""
        h, w = image.shape[:2]
        py, px = max(0, self.window - h), max(0, self.window - w)
        mode = cv2.BORDER_REFLECT_101 if py < h and px < w else cv2.BORDER_REPLICATE   # 반사 폭이 이미지보다 크면 복제
        return (cv2.copyMakeBorder(image, 0, py, 0, px, mode) if py or px else image), (h, w)

    def class_id(self, name_or_id):
        if isinstance(name_or_id, str):
            if name_or_id not in self.classes:
                raise ValueError(f"학습하지 않은 불량 클래스: {name_or_id}")
            return self.classes.index(name_or_id) + 1
        value = int(name_or_id)
        if not 1 <= value <= len(self.classes):
            raise ValueError("불량 클래스 번호 범위 오류")
        return value

    def image_class_id(self, name):
        if not name:
            return 0
        if name not in self.image_classes:
            raise ValueError(f"학습하지 않은 이미지 클래스: {name}")
        return self.image_classes.index(name) + 1

    # ── 유사 이미지 ────────────────────────────────────────
    def similar(self, *, reference=None, size=None, strength=0.3, image_class=None, steps=50, guidance=1.0,
                seed=0, keep=None, progress=None, cancelled=lambda: False):
        """reference(실제 이미지)가 있으면 변형, 없으면 size=(가로, 세로)로 처음부터.

        keep: 변형에서 바꾸지 않을 픽셀(참조의 라벨된 불량). 그대로 남기고 라벨도 옮길 수 있게 한다.
        강도는 0.2~0.35를 권장: 합성 트레이 실험에서 0.5 이상은 격자 같은 규칙 배치가 끊겼다.
        """
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        if reference is not None:
            base, (h, w) = self._pad(to_channels(reference, self.channels))
            start, full_strength = self._tensor(base), float(strength)
            if not 0 < full_strength <= 1:
                raise ValueError("변형 강도는 0보다 크고 1 이하")
        else:
            if not size:
                raise ValueError("처음부터 생성할 크기(가로, 세로)를 지정하세요")
            w, h = int(size[0]), int(size[1])
            blank = np.zeros((max(h, self.window), max(w, self.window)) + ((3,) if self.channels == 3 else ()), np.uint8)
            start, full_strength = None, 1.0
            base = blank
        known = torch.zeros_like(self._tensor(base))
        mask = torch.ones_like(known[:, :1])
        if keep is not None and reference is not None:
            hold = np.zeros(base.shape[:2], np.float32)
            hold[:h, :w] = (np.asarray(keep) > 0)
            known = self._tensor(base)
            mask = mask * (1 - torch.from_numpy(hold)[None, None].to(self.device))
        out = tiled_sample(self.model, known, mask, region=self.model.region_null,
                           image=self.image_class_id(image_class), whole=True, window=self.window, steps=steps,
                           alpha_bar=self.alpha_bar, start=start, strength=full_strength, guidance=guidance,
                           generator=generator, progress=progress, cancelled=cancelled, batch=self.tile_batch)
        result = self._image(out)[:h, :w]
        if reference is not None:
            result = to_channels(result, 1 if reference.ndim == 2 else 3)
            if keep is not None:
                result[keep > 0] = reference[keep > 0]
        return result

    # ── 불량 ───────────────────────────────────────────────
    def defects(self, image, requests, *, steps=50, guidance=1.5, seed=0, label_mode="auto", progress=None,
                cancelled=lambda: False, label=None):
        """requests = [(영역 0/1 마스크(이미지 크기), 불량 클래스 이름 또는 번호), ...] → (새 이미지, 라벨).

        label: 바탕 이미지에 이미 있는 불량 라벨(0 배경, 1..K). 결과 라벨에 그대로 남긴다.
               빠뜨리면 바탕의 실제 불량이 '라벨 없는 불량'이 되어 검사 모델 학습을 오염시킨다.
        """
        original = image
        source_channels = 1 if image.ndim == 2 else 3
        image = to_channels(image, self.channels).copy()
        height, width = image.shape[:2]
        changed = np.zeros((height, width), dtype=bool) if source_channels != self.channels else None
        if label is None:
            label = np.zeros((height, width), np.uint8)
        else:
            label = np.asarray(label)
            if label.shape != (height, width) or label.dtype != np.uint8:
                raise ValueError("바탕 라벨은 이미지와 같은 크기의 8비트 마스크가 필요합니다")
            label = label.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilation + 1,) * 2)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        margin = self.window // 4
        for number, (request, cls) in enumerate(requests):
            cls = self.class_id(cls)
            request = np.asarray(request)
            if request.shape != (height, width):
                raise ValueError("요청 마스크 크기가 바탕 이미지와 다릅니다")
            # Protect existing labels, including ignore pixels, even when a
            # hand-painted request overlaps them.
            request = ((request > 0) & (label == 0)).astype(np.uint8)
            if not request.any():
                continue
            region = cv2.dilate(request, kernel)
            region[label != 0] = 0
            ys, xs = np.nonzero(region)
            # 영역 + 여유를 담는 창 (최소 학습 창 크기, 8의 배수), 이미지 안으로
            x0, x1 = xs.min() - margin, xs.max() + 1 + margin
            y0, y1 = ys.min() - margin, ys.max() + 1 + margin
            win_w = max(self.window, int(np.ceil((x1 - x0) / 8) * 8))
            win_h = max(self.window, int(np.ceil((y1 - y0) / 8) * 8))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            left = int(np.clip(cx - win_w // 2, 0, max(0, width - win_w)))
            top = int(np.clip(cy - win_h // 2, 0, max(0, height - win_h)))
            crop, (ch, cw) = self._pad(image[top:top + win_h, left:left + win_w])
            mcrop = np.zeros(crop.shape[:2], np.uint8)
            mcrop[:ch, :cw] = region[top:top + ch, left:left + cw]
            known = self._tensor(crop)
            mask = torch.from_numpy(mcrop.astype(np.float32))[None, None].to(self.device)
            out = tiled_sample(self.model, known, mask, region=cls, whole=False, window=self.window, steps=steps,
                               alpha_bar=self.alpha_bar, guidance=guidance, generator=generator, batch=self.tile_batch,
                               progress=(lambda i, n, k=number: progress(k * n + i, len(requests) * n))
                               if progress else None, cancelled=cancelled)
            result = self._image(out)[:ch, :cw]
            if changed is not None:
                changed[top:top + ch, left:left + cw] |= mcrop[:ch, :cw] > 0
            before = image[top:top + ch, left:left + cw].copy()
            image[top:top + ch, left:left + cw] = np.where(
                (mcrop[:ch, :cw] > 0)[..., None] if result.ndim == 3 else mcrop[:ch, :cw] > 0, result, before)
            piece = refine_label(before, image[top:top + ch, left:left + cw], mcrop[:ch, :cw],
                                 request[top:top + ch, left:left + cw]) if label_mode == "auto" \
                else request[top:top + ch, left:left + cw]
            view = label[top:top + ch, left:left + cw]
            view[piece > 0] = cls
        if changed is not None:
            if source_channels == 3:
                # A grayscale model supplies luminance, and the color input supplies chroma.
                yuv = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb)
                yuv[..., 0][changed] = image[changed]
                converted = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)
            else:
                converted = to_channels(image, source_channels)
            image = original.copy()
            image[changed] = converted[changed]
        return image, label

    def auto_requests(self, image_shape, count, *, classes=None, allowed=None, existing=None, scale=(0.7, 1.3),
                      seed=0):
        """학습한 실제 불량 모양을 회전·반전·크기 변화해 허용 영역의 빈 곳에 놓은 요청 목록."""
        rng = np.random.default_rng(int(seed))
        shapes = self.meta.get("shapes") or []
        wanted = {self.class_id(c) for c in classes} if classes else set(range(1, len(self.classes) + 1))
        pool = [s for s in shapes if s["class"] in wanted]
        if not pool:
            raise ValueError("자동 배치에 쓸 실제 불량 모양이 없습니다 (해당 클래스의 라벨이 학습에 없었음). 영역을 직접 그려 주세요")
        height, width = image_shape[:2]
        allowed = np.ones((height, width), np.uint8) if allowed is None else (np.asarray(allowed) > 0).astype(np.uint8)
        # 이미 있는 불량(바탕의 라벨)과는 겹치지도 붙지도 않게 둘레까지 막는다
        occupied = np.zeros((height, width), np.uint8) if existing is None else \
            cv2.dilate((np.asarray(existing) > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
        requests = []
        for _ in range(int(count)):
            for _attempt in range(50):
                shape = pool[int(rng.integers(len(pool)))]
                piece = unpack_shape(shape)
                piece = np.rot90(piece, int(rng.integers(4)))
                if rng.random() < 0.5:
                    piece = piece[:, ::-1]
                factor = rng.uniform(*scale)
                ph, pw = max(1, int(round(piece.shape[0] * factor))), max(1, int(round(piece.shape[1] * factor)))
                if ph >= height or pw >= width:
                    continue
                piece = cv2.resize(np.ascontiguousarray(piece), (pw, ph), interpolation=cv2.INTER_NEAREST)
                y, x = int(rng.integers(0, height - ph)), int(rng.integers(0, width - pw))
                mask = np.zeros((height, width), np.uint8)
                mask[y:y + ph, x:x + pw] = piece
                if not mask.any() or (mask & ~allowed.astype(bool)).any() or (mask & occupied).any():
                    continue
                occupied |= cv2.dilate(mask, np.ones((9, 9), np.uint8))
                requests.append((mask, shape["class"]))
                break
        if not requests:
            raise ValueError("허용 영역에 불량을 놓을 빈 곳을 찾지 못했습니다")
        return requests


def refine_label(before, after, region, request):
    """생성 전후 차이가 큰 픽셀을 라벨로.

    차이 기준 = 아래 셋 중 가장 큰 값
      · 8 (최소)
      · 잡음: 경계띠(생성 영역 안, 요청 모양 밖 = 정상으로 다시 그려진 곳)의 차이 중앙값 × 3
              (경계띠가 너무 작으면 영역 전체 중앙값 × 2.5)
      · 불량 대비: 요청 모양 안 차이의 상위 10% 값 × 0.2 → 흐린 테두리(대비의 20% 미만)는 빼고,
                  밝은 중심 + 흐린 가장자리처럼 고르지 않은 불량은 가장자리까지 담는다
    (예전: 영역 전체 중앙값 × 2.5만 → 불량이 영역의 절반을 넘으면 기준이 불량 밝기까지 올라가 라벨이 작아졌다)
    """
    diff = cv2.absdiff(after, before)
    if diff.ndim == 3:
        diff = diff.max(axis=2)
    inside = region > 0
    if not inside.any():
        return request
    near_request = cv2.dilate(request.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    band = inside & ~near_request
    noise = float(np.median(diff[band])) * 3.0 if band.sum() >= 20 else float(np.median(diff[inside])) * 2.5
    target = request > 0
    contrast = float(np.percentile(diff[target], 90)) * 0.2 if target.any() else 0.0
    threshold = max(8.0, noise, contrast)
    changed = ((diff > threshold) & inside).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    changed[~inside] = 0
    count, ids = cv2.connectedComponents(changed, connectivity=8)
    keep = np.zeros_like(changed)
    near = cv2.dilate(request.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for index in range(1, count):
        part = ids == index
        if (part & near).any():
            keep[part] = 1
    return keep if keep.any() else request.astype(np.uint8)


def boxes_of(label):
    """라벨 → [{"class", "bbox": [x, y, w, h], "area"}] (덩어리별)."""
    rows = []
    for cls in np.unique(label):
        cls = int(cls)
        if cls in (0, 255):
            continue
        count, _ids, stats, _ = cv2.connectedComponentsWithStats((label == cls).astype(np.uint8), connectivity=8)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            rows.append({"class": cls, "bbox": [x, y, w, h], "area": area})
    return rows


def save_batch(root, generator_meta, items, *, settings=None):
    """items = [{"image", "label"(없으면 전부 배경), "source", "mode", "image_class"}] → batch 폴더."""
    batch_id = datetime.now().strftime("%y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    folder = Path(root) / "batches" / batch_id
    rows = []
    classes = list(generator_meta["classes"])
    for index, item in enumerate(items):
        name = f"gen_{index:04d}"
        image, label = item["image"], item.get("label")
        if label is None:
            label = np.zeros(image.shape[:2], np.uint8)
        write_png(folder / "images" / f"{name}.png", image)
        write_png(folder / "masks" / f"{name}.png", label)
        defects = boxes_of(label)
        h, w = label.shape
        lines = [f"{d['class'] - 1} {(d['bbox'][0] + d['bbox'][2] / 2) / w:.6f} {(d['bbox'][1] + d['bbox'][3] / 2) / h:.6f} "
                 f"{d['bbox'][2] / w:.6f} {d['bbox'][3] / h:.6f}" for d in defects]
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        (folder / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append({"id": name, "image": f"images/{name}.png", "mask": f"masks/{name}.png",
                     "label": f"labels/{name}.txt", "source": item.get("source"), "mode": item.get("mode"),
                     "image_class": item.get("image_class"), "defects": [
                         {**d, "class_name": classes[d["class"] - 1]} for d in defects],
                     "status": "pending"})
    _atomic_json(folder / "batch.json", {"id": batch_id, "created": datetime.now().isoformat(timespec="seconds"),
                                         "classes": classes, "image_classes": list(generator_meta["image_classes"]),
                                         "settings": settings or {}, "items": rows})
    return folder


def _labeled_entries(workspace):
    """라벨이 있는 작업 공간 이미지: 실제 경로 → 항목 (생성 시작 때 한 번 만든다)."""
    return {str(Path(e["path"]).resolve()): e for e in workspace.images if e.get("mask")}


def _existing_label(workspace, labeled, path, shape):
    """작업 공간에 등록·라벨된 이미지면 그 라벨, 아니면 None."""
    entry = labeled.get(str(Path(path).resolve()))
    if entry is None:
        return None
    label = workspace.read_label(entry, shape)
    if label.shape != tuple(shape[:2]):
        raise ValueError(f"라벨 크기가 이미지와 다릅니다 (이미지가 바뀌었나요?): {path}")
    return label if label.any() else None


def run_generation(workspace, model_path, request, *, log=print, progress=lambda i, n: None,
                   cancelled=lambda: False):
    """작업 프로세스 진입점. request:
        {"mode": "similar"|"defect", "count", "steps", "guidance", "seed",
         similar: "references": [이미지 경로]|[], "strength", "size": [w, h], "image_class"
         defect : "bases": [이미지 경로], "per_image", "classes": [이름], "allowed": 마스크 경로|None,
                  "regions": [{"base": 경로, "mask": 마스크 PNG 경로, "class": 이름}] (직접 그린 영역)}
    """
    gen = Generator.load(model_path, request.get("device", "auto"))
    classes = workspace.classes
    if gen.classes != classes[:len(gen.classes)]:
        raise ValueError("생성 모델과 작업 공간의 불량 클래스 번호가 다릅니다.")
    steps, seed = int(request.get("steps", 50)), int(request.get("seed", 0))
    count = int(request.get("count", 1))
    items = []
    total = count
    labeled = _labeled_entries(workspace)
    if request["mode"] == "similar":
        references = list(request.get("references") or [])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gen.dilation + 1,) * 2)
        for i in range(count):
            if cancelled():
                raise InterruptedError("생성 중단")
            source = references[i % len(references)] if references else None
            reference = read_image(source) if source else None
            # 작업 공간에 라벨이 있는 참조: 불량은 그대로 두고 라벨을 옮긴다
            label = _existing_label(workspace, labeled, source, reference.shape) if source else None
            keep = cv2.dilate((label > 0).astype(np.uint8), kernel) if label is not None else None
            image = gen.similar(reference=reference, size=request.get("size"), strength=float(request.get("strength", 0.3)),
                                image_class=request.get("image_class"), steps=steps,
                                guidance=float(request.get("guidance", 1.0)), seed=seed + i, keep=keep,
                                progress=lambda a, b, k=i: progress(k * b + a, total * b), cancelled=cancelled)
            items.append({"image": image, "label": label, "source": source,
                          "mode": "variation" if references else "from_noise", "image_class": request.get("image_class")})
            log(f"  유사 이미지 {i + 1}/{count}")
    elif request["mode"] == "defect":
        regions = list(request.get("regions") or [])
        if regions:                       # 직접 그린 영역: 같은 바탕 이미지끼리 묶어 한 장으로
            grouped = {}
            for row in regions:
                grouped.setdefault(row["base"], []).append(row)
            jobs = [(base, rows) for base, rows in grouped.items()]
            total = len(jobs)
        else:
            bases = list(request.get("bases") or [])
            if not bases:
                raise ValueError("불량을 넣을 바탕 이미지를 선택하세요")
            jobs = [(bases[i % len(bases)], None) for i in range(count)]
        allowed = None
        if request.get("allowed"):
            allowed = cv2.imdecode(np.fromfile(request["allowed"], np.uint8), cv2.IMREAD_GRAYSCALE)
        for i, (base, rows) in enumerate(jobs):
            if cancelled():
                raise InterruptedError("생성 중단")
            image = read_image(base)
            existing = _existing_label(workspace, labeled, base, image.shape)    # 바탕에 이미 라벨된 불량
            if rows:
                requests = []
                for row in rows:
                    mask = cv2.imdecode(np.fromfile(row["mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
                    requests.append((mask, row["class"]))
            else:
                requests = gen.auto_requests(image.shape, int(request.get("per_image", 1)),
                                             classes=request.get("classes") or None,
                                             allowed=allowed if allowed is not None and allowed.shape == image.shape[:2] else None,
                                             existing=existing, seed=seed + i)
            result, label = gen.defects(image, requests, steps=steps, guidance=float(request.get("guidance", 1.5)),
                                        seed=seed + i, label_mode=request.get("label_mode", "auto"),
                                        progress=lambda a, b, k=i: progress(k * b + a, total * b), cancelled=cancelled,
                                        label=existing)
            items.append({"image": result, "label": label, "source": base, "mode": "defect", "image_class": None})
            log(f"  불량 생성 {i + 1}/{total}: {Path(base).name} · 불량 {len(requests)}개")
    else:
        raise ValueError("생성 종류는 similar 또는 defect")
    folder = save_batch(workspace.root, {**gen.meta, "classes": classes}, items,
                        settings={k: v for k, v in request.items() if k != "regions"})
    return {"batch": str(folder), "count": len(items)}
