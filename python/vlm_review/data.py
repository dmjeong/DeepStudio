"""Review samples are RGB images, optionally paired with one known-good reference."""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def read_rgb(path, box=None):
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    if box:
        x, y, right, bottom = box
        if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height):
            raise ValueError(f"검사 영역이 이미지 범위를 벗어납니다: {box}")
        image = image.crop(box)
    return image


def samples(root, split):
    folder = Path(root) / split
    if not folder.is_dir():
        raise ValueError(f"클래스별 이미지 폴더가 필요합니다: {folder}")
    rows = [(path, cls.name) for cls in sorted(folder.iterdir()) if cls.is_dir()
            for path in sorted(cls.rglob("*")) if path.is_file() and path.suffix.lower() in EXTENSIONS]
    if not rows:
        raise ValueError(f"{folder} 안에 클래스 이름 폴더를 만들고 이미지를 넣어 주세요.")
    return rows


def fingerprints(rows):
    # Include dimensions and decoded pixels so renaming/re-encoding a PNG cannot hide overlap.
    result = {}
    for path, _ in rows:
        rgb = read_rgb(path)
        h = hashlib.sha256(str(rgb.size).encode())
        h.update(rgb.tobytes())
        result[h.hexdigest()] = str(path)
        parent = rgb.info.get("dvs_vlm_source")
        if parent:
            result[parent] = str(path)
    return result


def check_split(rows, classes, earlier):
    extra = sorted({label for _, label in rows} - set(classes))
    if extra:
        raise ValueError("학습에 없는 클래스: " + ", ".join(extra))
    seen = fingerprints(rows)
    common = seen.keys() & set(earlier)
    if common:
        raise ValueError("다른 분할에 같은 이미지가 있습니다: " + seen[next(iter(common))])
    return seen


def messages(classes, image, reference=None):
    if not 2 <= len(classes) <= 26 or len(set(classes)) != len(classes):
        raise ValueError("서로 다른 클래스 2~26개가 필요합니다.")
    content = []
    if reference is not None:
        content.extend([{"type": "text", "text": "Known-good reference from the same position:"},
                        {"type": "image", "image": reference}])
    choices = "\n".join(f"{chr(65 + i)} = {name}" for i, name in enumerate(classes))
    content.extend([{"type": "text", "text": "Inspection image:"}, {"type": "image", "image": image},
                    {"type": "text", "text": "Inspect the last image. Choose one class. "
                     "Answer with its single capital letter.\n" + choices}])
    return [{"role": "user", "content": content}]


def save_review_sample(root, split, label, source, box=None):
    """Keep reviewed crops from one source photo in a single split."""
    from PIL.PngImagePlugin import PngInfo
    import tempfile
    if split not in {"train", "val", "test"} or not label or Path(label).name != label or label in {".", ".."}:
        raise ValueError("클래스 이름과 분할을 확인하세요.")
    rgb = read_rgb(source)
    source_key = rgb.info.get("dvs_vlm_source") or hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    if not isinstance(source_key, str) or len(source_key) != 64 or any(c not in "0123456789abcdef" for c in source_key):
        raise ValueError("원본 식별값을 읽을 수 없습니다.")
    crop = read_rgb(source, box) if box else rgb
    content_hash = hashlib.sha256(str(crop.size).encode() + crop.tobytes()).hexdigest()
    name = f"{source_key}-{content_hash}.png"
    folder = Path(root) / split / label
    target = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    for other in ("train", "val", "test"):
        for match in (Path(root)/other).glob(f"*/{source_key}-*.png"):
            if other != split or (match.name == name and match != target):
                raise ValueError(f"같은 원본의 분할 또는 같은 영역의 정답을 확인하세요: {match}")
    if not target.exists():
        meta = PngInfo()
        meta.add_text("dvs_vlm_source", source_key)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as fh:
            tmp = Path(fh.name)
        try:
            crop.save(tmp, format="PNG", pnginfo=meta)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target
