"""Read and update annotations using the shared dataset transaction and mask format."""

import base64
import os
from pathlib import Path
import uuid

import numpy as np
from PIL import Image

from core.annotation_journal import guarded_dataset
from core.class_management import IMAGE_EXTENSIONS, _walk_files
from core.dataset_editor import annotation_revision, edit_dataset, folder_classes, read_annotations, sidecars, split_root
from core.dataset_links import orphan_masks
from core.dataset_regions import class_rgb
from core.mask_annotations import load_mask_document
from .annotation_review import is_reviewed, mark_reviewed


def _file_details(row, project, names, split):
    # Only stat files on the requested page. No original image decoding in the browser.
    path = Path(row["path"])
    try:
        info = path.stat()
        # The bundled Windows Python 3.11 exposes creation time as st_ctime.
        # On Unix st_ctime is metadata change time and must not stand in for it.
        created = getattr(info, "st_birthtime", info.st_ctime if os.name == "nt" else None)
        row.update(size=info.st_size, modified_ms=info.st_mtime_ns // 1_000_000,
                   created_ms=int(created * 1000) if created is not None else None)
        if row["class_name"] is not None or not row["annotated"]:
            return
        ids = set()
        for kind, label in sidecars(project, path, split):
            if kind == "labels":
                ids.update(item["class_id"] for item in read_annotations(label, project.task, len(names)))
            else:
                with Image.open(label) as mask:
                    colors = mask.getcolors(maxcolors=256)
                    if colors is None or any(not isinstance(i, int) for _, i in colors):
                        raise ValueError("정수 클래스 마스크 필요")
                    ids.update(i for _, i in colors if i not in (0, 255))
        if project.task == "segment":
            ids.difference_update((0, 255))
        row["region_classes"] = [names[i] for i in sorted(ids)]
    except (OSError, IndexError, ValueError, Image.DecompressionBombError):
        row["error"] = "원본 또는 정답 파일을 확인하세요."


@guarded_dataset
def list_images(project, split, offset, limit, *, search="", annotation="all"):
    if not isinstance(search, str) or len(search) > 512 or annotation not in (
        "all", "labeled", "unlabeled", "reviewed", "needs_review",
    ):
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
               "annotated": annotated, "reviewed": annotated and is_reviewed(project, path, split), "class_name": class_name}
        if not annotated and orphans:
            row["error"] = "이미지 이름 변경 또는 정답 연결 누락. 데이터셋에서 정답 연결을 먼저 복구하세요."
        return row

    if annotation == "all":
        total = len(paths)
        images = [row_for(path) for path in paths[offset:offset + limit]]
    else:
        filtered = (row_for(path) for path in paths)
        matches = [row for row in filtered if {
            "labeled": row["annotated"],
            "unlabeled": not row["annotated"],
            "reviewed": row["reviewed"],
            "needs_review": row["annotated"] and not row["reviewed"],
        }[annotation]]
        total = len(matches)
        images = matches[offset:offset + limit]
    for row in images:
        _file_details(row, project, names, split)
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
            "reviewed": is_reviewed(project, image, split, revision),
            "project_digest": project._saved_digest, "class_names": list(project.data.class_names),
            "indices_b64": base64.b64encode(document.render(copy_pixels=False)).decode("ascii")}
    locked = document.locked_pixels()
    if locked is not None:
        view["locked_bits_b64"] = base64.b64encode(np.packbits(locked, bitorder="little")).decode("ascii")
    hidden = document.hidden_pixels()
    if hidden is not None:
        view["hidden_bits_b64"] = base64.b64encode(np.packbits(hidden, bitorder="little")).decode("ascii")
    view["objects"] = list(document.annotation_objects())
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


def save_mask(project, image, split, expected_revision, *, indices=None, operations=None, reviewed=False):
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
    revision = edit["annotation_revision"]
    result = {**mask_view(project, document, image, split, revision), "saved": True}
    if reviewed:
        result.update(mark_reviewed(project, image, revision, mask=document))
    return result


def update_mask_properties(project, image, split, expected_revision, object_ids, flag, value):
    if (not isinstance(expected_revision, str) or not isinstance(object_ids, list)
            or not 1 <= len(object_ids) <= 4096 or any(not isinstance(key, str) for key in object_ids)
            or flag not in {"hidden", "locked"} or type(value) is not bool):
        raise ValueError("선택한 분할 객체와 변경할 잠금·표시 상태를 확인하세요.")
    document, actual_revision = read_mask(project, image, split)
    if actual_revision != expected_revision:
        raise ValueError("다른 창에서 이 이미지의 정답을 변경했습니다. 이미지를 다시 여세요.")
    rows = {row["id"]: row for row in document.annotation_objects()}
    keys = set(object_ids)
    if not keys <= rows.keys():
        raise ValueError("선택한 분할 객체가 사라졌습니다. 이미지를 다시 여세요.")
    changes = [key for key in keys if bool(rows[key].get(flag)) != value]
    if not changes:
        return mask_view(project, document, image, split, actual_revision)

    original = document.render(copy_pixels=False)
    for key in changes:
        document.objects.setdefault(key, {})[flag] = value
    document.invalidate()
    if not np.array_equal(original, document.render(copy_pixels=False)):
        raise ValueError("객체 표시·잠금 변경 중 원본 정답 픽셀이 달라져 저장을 중지했습니다.")
    edit = edit_dataset(project, "mask_annotations", [image], split=split,
                        annotations=document.payload(), expected_revision=expected_revision)
    document.persisted = True
    return mask_view(project, document, image, split, edit["annotation_revision"])


def split_mask_components(project, image, split, expected_revision, object_id, *, apply=False):
    if not isinstance(expected_revision, str) or not isinstance(object_id, str):
        raise ValueError("나눌 객체 한 개를 선택하세요.")
    document, actual_revision = read_mask(project, image, split)
    if actual_revision != expected_revision:
        raise ValueError("다른 창에서 이 이미지의 정답을 변경했습니다. 이미지를 다시 여세요.")
    objects = {row["id"]: row for row in document.annotation_objects()}
    if object_id not in objects:
        raise ValueError("선택한 분할 객체가 사라졌습니다. 이미지를 다시 여세요.")
    metadata = document.objects.get(object_id, {})
    if metadata.get("locked"):
        raise ValueError("잠긴 객체는 나눌 수 없습니다. 먼저 잠금을 해제하세요.")

    index = document.representative(object_id)
    components = document.component_shapes(index)
    bounds = [component["bounds"] for component in components]
    if not apply or len(components) < 2:
        return {"revision": actual_revision, "bounds": bounds, "split": False}

    original = document.render(copy_pixels=False)
    keys = [uuid.uuid4().hex for _ in components]
    replacements = [{**shape, "object_id": key} for shape, key in zip(components, keys)]
    if index < -1:
        # Assign only the still-owned pixels of a legacy PNG layer to new IDs.
        document.shapes.extend(replacements)
    else:
        shapes = []
        for i, shape in enumerate(document.shapes):
            if i == index:
                shapes.extend(replacements)
            if document.key(i) != object_id and shape.get("scope_object") != object_id:
                if object_id in shape.get("protected_objects", []):
                    protected = [key for key in shape["protected_objects"] if key != object_id]
                    shape = {**shape, "protected_objects": [*protected, *keys]}
                shapes.append(shape)
        document.shapes = shapes
    document.objects.pop(object_id, None)
    for key in keys:
        document.objects[key] = dict(metadata)
    document.invalidate()
    if not np.array_equal(original, document.render(copy_pixels=False)):
        raise ValueError("다른 객체와 겹쳐 원본 마스크 픽셀이 바뀝니다. 분리를 취소했습니다.")
    edit = edit_dataset(project, "mask_annotations", [image], split=split,
                        annotations=document.payload(), expected_revision=expected_revision)
    document.persisted = True
    return {**mask_view(project, document, image, split, edit["annotation_revision"]),
            "split": True, "bounds": bounds, "object_ids": keys}
