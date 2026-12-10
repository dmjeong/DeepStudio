"""Read and update annotations using the shared dataset transaction and mask format."""

import base64
from pathlib import Path
import uuid

import numpy as np

from core.annotation_journal import guarded_dataset
from core.class_management import IMAGE_EXTENSIONS, _walk_files
from core.dataset_editor import annotation_revision, edit_dataset, folder_classes, sidecars, split_root
from core.dataset_links import orphan_masks
from core.dataset_regions import class_rgb
from core.mask_annotations import load_mask_document


@guarded_dataset
def list_images(project, split, offset, limit, *, search="", annotation="all"):
    if not isinstance(search, str) or len(search) > 512 or annotation not in ("all", "labeled", "unlabeled"):
        raise ValueError("이미지 검색이나 정답 필터를 확인하세요.")
    root = split_root(project, split)
    needle = search.strip().casefold()
    paths = sorted((path for path in _walk_files(root) if path.suffix.lower() in IMAGE_EXTENSIONS
                    and needle in path.relative_to(root).as_posix().casefold()),
                   key=lambda path: str(path.relative_to(root)).casefold())
    orphans = [row for row in orphan_masks(project) if row["split"] == split] if project.task == "segment" else []
    names = folder_classes(project)

    def row_for(path):
        relative = path.relative_to(root)
        class_name = (relative.parts[0] if project.task in {"classify", "anomaly"}
                      and len(relative.parts) > 1 and relative.parts[0] in names else None)
        annotated = class_name is not None or bool(sidecars(project, path, split))
        row = {"path": str(path), "name": relative.as_posix(), "split": split,
               "annotated": annotated, "class_name": class_name}
        if not annotated and orphans:
            row["error"] = "이미지 이름 변경 또는 정답 연결 누락. 데이터셋에서 정답 연결을 먼저 복구하세요."
        return row

    if annotation == "all":
        total = len(paths)
        images = [row_for(path) for path in paths[offset:offset + limit]]
    else:
        filtered = (row_for(path) for path in paths)
        matches = [row for row in filtered if row["annotated"] == (annotation == "labeled")]
        total = len(matches)
        images = matches[offset:offset + limit]
    classes = [{"id": class_id, "name": name, "rgb": class_rgb(class_id)}
               for class_id, name in enumerate(names)
               if class_id != 0 or project.task != "segment"]
    return {"task": project.task, "split": split, "total": total, "images": images, "classes": classes,
            "project_digest": project._saved_digest, "orphan_masks": orphans}


@guarded_dataset
def read_mask(project, image, split):
    if project.task != "segment":
        raise ValueError("분할 프로젝트에서만 마스크를 편집할 수 있습니다.")
    document = load_mask_document(project, image, split)
    if not sidecars(project, image, split) and any(row["split"] == split for row in orphan_masks(project)):
        raise ValueError("이미지 이름 변경 또는 정답 연결 누락. 정답 연결을 먼저 복구하세요.")
    document.ensure_object_ids(image)
    return document, annotation_revision(project, image, split)


def mask_view(project, document, image, split, revision):
    paths = [str(path) for kind, path in sidecars(project, image, split) if kind == "masks"]
    view = {"path": image, "split": split, "width": document.width, "height": document.height,
            "revision": revision, "persisted": document.persisted, "mask_path": paths[0] if paths else None,
            "project_digest": project._saved_digest, "class_names": list(project.data.class_names),
            "indices_b64": base64.b64encode(document.render(copy_pixels=False)).decode("ascii")}
    locked = document.locked_pixels()
    if locked is not None:
        view["locked_bits_b64"] = base64.b64encode(np.packbits(locked, bitorder="little")).decode("ascii")
    return view


def _apply_indices(document, indices, protected):
    if not isinstance(indices, str):
        raise ValueError("마스크 픽셀은 base64 문자열이어야 합니다.")
    requested = base64.b64decode(indices, validate=True)
    if len(requested) != document.width * document.height:
        raise ValueError("원본과 마스크 바이트 크기가 다릅니다.")
    requested = np.frombuffer(requested, dtype=np.uint8).reshape(document.height, document.width)
    original = document.render(copy_pixels=False)
    different = original != requested
    classes = np.unique(requested[different])
    if any(index >= document.classes and index != 255 for index in classes):
        raise ValueError("정답 마스크에서 프로젝트에 없는 클래스가 발견됐습니다.")
    if np.any(different & (original == 255)):
        raise ValueError("기존 ignore 픽셀은 일반 브러시 또는 지우개로 바꿀 수 없습니다.")
    for index in classes:
        shape = document.raster_shape(different & (requested == index), int(index),
                                      object_id=uuid.uuid4().hex, protected_objects=protected)
        document.append_shape(shape)
    if not np.array_equal(document.render(copy_pixels=False), requested):
        raise ValueError("잠긴 영역을 변경할 수 없습니다. 초안을 보존하고 기존 정답을 확인하세요.")


def save_mask(project, image, split, expected_revision, *, indices=None, operations=None):
    if not isinstance(expected_revision, str) or (indices is None) == (operations is None):
        raise ValueError("정답 revision과 새 픽셀 또는 그리기 작업 중 하나를 지정하세요.")
    document, actual_revision = read_mask(project, image, split)
    if actual_revision != expected_revision:
        raise ValueError("다른 창에서 이 이미지의 정답을 변경했습니다. 초안을 보존하고 이미지를 다시 여세요.")
    protected = [key for key, settings in document.objects.items() if settings.get("locked")]
    if indices is not None:
        _apply_indices(document, indices, protected)
    else:
        if not isinstance(operations, list) or not 1 <= len(operations) <= 4096:
            raise ValueError("그리기 작업을 1~4096개 지정하세요.")
        for operation in operations:
            if not isinstance(operation, dict):
                raise ValueError("그리기 작업 형식이 올바르지 않습니다.")
            locked = operation.get("protected_objects", [])
            if not isinstance(locked, list):
                raise ValueError("그리기 보호 영역 형식이 올바르지 않습니다.")
            shape = {**operation, "protected_objects": [*locked, *protected]}
            if shape.get("kind") == "stroke" and shape.get("width") == 1 and shape.get("tip", "circle") == "circle":
                # Pillow's zero-radius ellipse is empty. Use its point path for a one-pixel brush.
                shape["tip"] = "square"
            if shape.get("operation") != "erase":
                shape.setdefault("object_id", uuid.uuid4().hex)
            document.append_shape(shape)

    edit = edit_dataset(project, "mask_annotations", [image], split=split,
                        annotations=document.payload(), expected_revision=expected_revision)
    document.persisted = True
    return {**mask_view(project, document, image, split, edit["annotation_revision"]), "saved": True}
