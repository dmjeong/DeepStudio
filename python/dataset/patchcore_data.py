"""PatchCore 전용 정상/평가 데이터 선택과 학습-추론 공통 전처리."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from dataset.center_crop import center_crop_box, validate_center_crop


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORMAL_NAMES = {"good", "normal", "ok", "정상", "양품"}
IMAGENET_MEAN = [.485, .456, .406]
IMAGENET_STD = [.229, .224, .225]


def image_paths(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.rglob("*") if p.is_file()
                  and p.suffix.lower() in IMAGE_EXTENSIONS
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))


def discover_data(root):
    """정상 학습과 보정 split을 발견한다.

    val/test 중 정상과 불량이 모두 있는 split을 우선한다. 비어 있지 않은 val이
    정상만 포함해도 test의 불량 평가를 가리는 기존 동작을 피한다.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"PatchCore 데이터 폴더 없음: {root}")
    train_root = root / "train" if (root / "train").is_dir() else root
    normal_dirs = [p for p in sorted(train_root.iterdir()) if p.is_dir() and p.name.casefold() in NORMAL_NAMES]
    if normal_dirs:
        training = sorted(path for folder in normal_dirs for path in image_paths(folder))
    elif train_root.name.casefold() in NORMAL_NAMES or not any(p.is_dir() for p in train_root.iterdir()):
        training = image_paths(train_root)
    else:
        raise ValueError(f"정상 학습 폴더 구분 불가: {train_root}\ntrain/good, train/normal, train/ok 또는 정상 이미지 폴더를 지정하세요")
    if not training:
        raise ValueError(f"정상 학습 이미지 없음: {train_root}")
    validation, labels, split = [], [], ""
    # 정상 폴더를 직접 지정한 경우 인접 폴더를 추측해서 평가하지 않는다.
    if train_root != root:
        candidates = []
        for name in ("val", "test"):
            candidate = root / name
            paths = image_paths(candidate)
            if not paths:
                continue
            candidate_labels = []
            for filename in paths:
                parts = Path(filename).relative_to(candidate).parts
                if len(parts) < 2:
                    raise ValueError(f"평가 이미지의 정상/불량 폴더 라벨 없음: {filename}")
                candidate_labels.append(0 if parts[0].casefold() in NORMAL_NAMES else 1)
            candidates.append((paths, candidate_labels, name))
        if candidates:
            # F1/AUROC 및 자동 임계값에는 두 클래스가 반드시 필요하다.
            validation, labels, split = next(
                (item for item in candidates if set(item[1]) == {0, 1}), candidates[0])
    overlap = set(map(lambda p: str(Path(p).resolve()), training)) & set(
        map(lambda p: str(Path(p).resolve()), validation))
    if overlap:
        raise ValueError(f"학습/평가에 같은 이미지 경로 사용: {next(iter(overlap))}")
    return training, validation, labels, split


def input_image(path, preprocessing="opencv_full_range_v2"):
    """Load a detached image in the same orientation for inference and preview."""
    with Image.open(path) as source:
        if preprocessing in ("full_range_v1", "opencv_full_range_v2"):
            return ImageOps.exif_transpose(source)
        if preprocessing == "legacy_pil_rgb":
            return source.copy()
        raise ValueError(f"미지원 전처리: {preprocessing}")


def anomaly_input_shape(size):
    """Legacy square resize uses an int; an explicit H,W pair preserves source pixels."""
    shape = (size, size) if isinstance(size, int) else size
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2 or
            any(type(v) is not int or v < 1 for v in shape)):
        raise ValueError("이상 탐지 입력 크기는 양의 정수 또는 [높이, 너비]여야 합니다.")
    return tuple(shape)


def _image_region(path, crop, transpose_exif):
    try:
        with Image.open(path) as image:
            size = image.size
            if transpose_exif and image.getexif().get(274) in (5, 6, 7, 8):
                size = size[::-1]
        return center_crop_box(size, crop)
    except (OSError, ValueError) as exc:
        raise ValueError(f"이미지 판정 영역 확인 실패: {path}\n{exc}") from exc


def native_anomaly_size(paths, crop=None, *, transpose_exif=False, cancel_callback=None):
    """Read train/validation headers with the orientation used by the corresponding decoder."""
    expected = None
    for path in paths:
        if cancel_callback:
            cancel_callback()
        x0, y0, x1, y1 = _image_region(path, crop, transpose_exif)
        current = (y1 - y0, x1 - x0)
        if min(current) < 32:
            raise ValueError(f"원본 크기 이상 탐지 학습은 두 변 모두 32px 이상이어야 합니다: {path}")
        if expected is not None and current != expected:
            raise ValueError(f"원본 크기 학습에는 학습·검증 판정 영역 크기가 같아야 합니다. "
                             f"기준 {expected[1]}×{expected[0]}, 현재 {current[1]}×{current[0]}: {path}")
        expected = current
    if expected is None:
        raise ValueError("원본 크기를 확인할 학습 이미지가 없습니다.")
    return expected


def validate_crop_images(paths, crop, preprocessing="opencv_full_range_v2", cancel_callback=None):
    """Validate every ROI using image headers before feature extraction."""
    crop = validate_center_crop(crop)
    if crop is None:
        return
    for path in paths:
        if cancel_callback:
            cancel_callback()
        _image_region(path, crop, preprocessing in ("full_range_v1", "opencv_full_range_v2"))


def _resize_pixels(array, output_size, preprocessing):
    if array.shape[1::-1] == output_size:
        return array
    if preprocessing == "opencv_full_range_v2":
        import cv2
        return cv2.resize(array, output_size, interpolation=cv2.INTER_LINEAR_EXACT)
    return np.asarray(Image.fromarray(array).resize(output_size, Image.Resampling.BILINEAR))


def input_tensor(path, size, preprocessing="opencv_full_range_v2", center_crop=None):
    """16비트 전체 범위와 OpenCV C++ SDK 리사이즈 계약을 보존한다."""
    import torch
    output_size = anomaly_input_shape(size)[::-1]
    try:
        with input_image(path, preprocessing) as source:
            image = source.crop(center_crop_box(source.size, center_crop)) if center_crop is not None else source
            if isinstance(size, (list, tuple)) and image.size != output_size:
                raise ValueError(f"원본 학습 판정 영역 {output_size[0]}×{output_size[1]}px가 필요합니다. "
                                 f"현재 {image.width}×{image.height}px")
            if preprocessing == "legacy_pil_rgb":
                rgb = np.asarray(image.convert("RGB"))
                pixels = _resize_pixels(rgb, output_size, preprocessing).astype(np.float32) / 255
            elif preprocessing in ("full_range_v1", "opencv_full_range_v2"):
                array = np.asarray(image)
                if array.dtype.itemsize == 2 and array.dtype.kind == "u" and array.ndim in (2, 3):
                    if preprocessing == "opencv_full_range_v2":
                        height = _resize_pixels(array, output_size, preprocessing).astype(np.float32) / 65535
                    else:
                        if array.ndim != 2:
                            raise ValueError("이전 PIL 전처리는 16비트 RGB 이미지를 지원하지 않습니다")
                        height = _resize_pixels(array.astype(np.float32) / 65535, output_size, preprocessing)
                    pixels = np.repeat(height[..., None], 3, axis=2) if height.ndim == 2 else height
                elif array.ndim == 2 and image.mode == "I" and array.min() >= 0 and array.max() <= 65535:
                    height = _resize_pixels(array.astype(np.float32) / 65535, output_size, preprocessing)
                    pixels = np.repeat(height[..., None], 3, axis=2)
                elif array.dtype.kind in ("f", "i"):
                    raise ValueError("실수/범위 밖 정수 높이맵은 먼저 명시적인 범위로 uint16 또는 uint8 변환 필요")
                else:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                    pixels = _resize_pixels(rgb, output_size, preprocessing).astype(np.float32) / 255
            else:
                raise ValueError(f"미지원 전처리: {preprocessing}")
        tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return (tensor - mean) / std
    except Exception as exc:
        raise ValueError(f"PatchCore 이미지 읽기/전처리 오류: {path}\n{exc}") from exc


class PatchCoreDataset:
    def __init__(self, samples, input_size, labels=None, preprocessing="opencv_full_range_v2", center_crop=None,
                 *, augmentation=None, augmentation_views=0, seed=0):
        from dataset.patchcore_augmentation import augmentation_config

        self.samples = list(samples)
        self.labels = list(labels) if labels is not None else [0] * len(self.samples)
        self.input_size = tuple(input_size) if isinstance(input_size, (tuple, list)) else int(input_size)
        self.preprocessing = preprocessing
        self.center_crop = validate_center_crop(center_crop)
        if len(self.samples) != len(self.labels):
            raise ValueError("이미지와 평가 라벨 수 불일치")
        if isinstance(augmentation_views, bool) or int(augmentation_views) != augmentation_views or not 0 <= augmentation_views <= 10:
            raise ValueError("PatchCore 원본당 추가 증강 수는 0..10 정수여야 합니다")
        if int(seed) != seed or seed < 0:
            raise ValueError("PatchCore 증강 시드는 0 이상 정수여야 합니다")
        self.augmentation_views, self.seed = int(augmentation_views), int(seed)
        self.augmentation = augmentation_config(augmentation) if self.augmentation_views else augmentation_config()
        if self.augmentation_views and any(label != 0 for label in self.labels):
            raise ValueError("PatchCore 증강은 정상 학습 이미지에만 적용할 수 있습니다")

    def __len__(self):
        return len(self.samples) * (1 + self.augmentation_views)

    def __getitem__(self, index):
        sample, view = divmod(index, 1 + self.augmentation_views)
        tensor = input_tensor(self.samples[sample], self.input_size, self.preprocessing, self.center_crop)
        if view:
            from dataset.patchcore_augmentation import augment_normal_tensor
            tensor = augment_normal_tensor(tensor, self.augmentation, seed=self.seed,
                                           sample_index=sample, view_index=view)
        return tensor, self.labels[sample]

    def augmentation_info(self):
        return {"implementation": "patchcore_normal_views_v1", "extra_views_per_image": self.augmentation_views,
                "original_images": len(self.samples), "total_views": len(self), "seed": self.seed,
                "applied": dict(self.augmentation), "keeps_original": True}
