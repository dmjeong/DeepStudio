"""Prepare classification splits and detection descriptors for native LibreYOLO trainers."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile


def write_detection_dataset_yaml(root: str | Path, class_names: list[str], output_path: str | Path) -> Path:
    """Write an offline YOLO dataset descriptor for the app's existing layout.

    Deep Vision Studio already writes ``images/{train,val}`` and
    ``labels/{train,val}`` in standard normalized YOLO format.  JSON is valid
    YAML, so this avoids a second parser dependency while preserving Windows
    paths and non-ASCII class labels correctly.
    """
    dataset_root = Path(root).resolve()
    if not class_names or any(not isinstance(name, str) or not name for name in class_names):
        raise ValueError("detection dataset requires one or more class names")
    train = dataset_root / "images" / "train"
    val = dataset_root / "images" / "val"
    if not train.is_dir():
        raise ValueError(f"검출 학습 이미지 폴더가 없습니다: {train}")
    if not val.is_dir():
        raise ValueError(f"검출 검증 이미지 폴더가 없습니다: {val}")
    descriptor = {
        "path": str(dataset_root), "train": "images/train",
        "val": "images/val",
        "nc": len(class_names), "names": list(class_names),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(descriptor, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


_CLASSIFICATION_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
}


def _classification_images(root: Path, class_name: str) -> list[Path]:
    class_dir = root / class_name
    if not class_dir.is_dir():
        return []
    return sorted(
        path for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in _CLASSIFICATION_IMAGE_EXTENSIONS
    )


def _link_classification_images(files: list[Path], target: Path) -> None:
    """Materialize a LibreYOLO ImageFolder split without changing user data."""
    target.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(files):
        destination = target / f"{index:08d}{source.suffix.lower()}"
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)


@contextmanager
def prepare_classification_dataset(
    data_root: str | Path,
    class_names: list[str],
    workspace: str | Path,
    *,
    val_split: float = 0.2,
    seed: int = 0,
):
    """Yield a complete ImageFolder dataset accepted by LibreYOLO.

    New projects contain empty ``val/<class>`` folders. Deep Studio's native
    loaders split ``train`` automatically, while LibreYOLO's ImageFolder rejects
    every empty class. Build a temporary class-stratified view so both engines
    apply the same project behaviour without modifying the user's images.
    """
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise ValueError(f"분류 데이터 폴더가 없습니다: {root}")
    if (not class_names or any(not isinstance(name, str) or not name for name in class_names)
            or len({name.casefold() for name in class_names}) != len(class_names)):
        raise ValueError("분류 학습에는 중복되지 않은 클래스 이름이 필요합니다")
    if not 0.0 < float(val_split) < 1.0:
        raise ValueError("검증 데이터 비율은 0과 1 사이여야 합니다")

    train_root = root / "train" if (root / "train").is_dir() else root
    val_root = root / "val"
    prepared: dict[str, tuple[list[Path], list[Path]]] = {}
    automatic_classes: list[str] = []
    for class_name in class_names:
        train_files = _classification_images(train_root, class_name)
        val_files = _classification_images(val_root, class_name)
        if not train_files:
            extensions = ", ".join(sorted(_CLASSIFICATION_IMAGE_EXTENSIONS))
            raise ValueError(
                f"클래스 '{class_name}'의 학습 이미지를 찾지 못했습니다: "
                f"{train_root / class_name}\n지원 확장자: {extensions}"
            )
        if not val_files:
            if len(train_files) < 2:
                raise ValueError(
                    f"클래스 '{class_name}'는 검증 폴더가 비어 있어 자동 분할해야 하지만 "
                    f"학습 이미지가 {len(train_files)}장뿐입니다. 클래스마다 최소 2장이 필요합니다."
                )
            class_seed = int.from_bytes(
                hashlib.sha256(class_name.encode("utf-8")).digest()[:8], "big"
            )
            shuffled = list(train_files)
            random.Random(int(seed) ^ class_seed).shuffle(shuffled)
            val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * float(val_split))))
            val_files = sorted(shuffled[:val_count])
            train_files = sorted(shuffled[val_count:])
            automatic_classes.append(class_name)
        prepared[class_name] = (train_files, val_files)

    Path(workspace).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(Path(workspace)), prefix=".libreyolo-classification-"
    ) as temporary:
        staged_root = Path(temporary)
        for class_name, (train_files, val_files) in prepared.items():
            _link_classification_images(train_files, staged_root / "train" / class_name)
            _link_classification_images(val_files, staged_root / "val" / class_name)
        yield staged_root, {
            "automatic_classes": automatic_classes,
            "train_images": sum(len(files[0]) for files in prepared.values()),
            "val_images": sum(len(files[1]) for files in prepared.values()),
        }
