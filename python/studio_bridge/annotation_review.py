"""Write review status using the Qt annotation workspace's saved metadata format."""

import json
import uuid
from collections import defaultdict, deque

from core.annotation_tools import AnnotationDraftStore, fingerprint
from core.dataset_editor import annotation_revision, encode_annotations


def _saved_metadata(store, image, task):
    try:
        path = store.path(image, task)
        if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) and value.get("schema_version") == 1 else {}
    except (OSError, ValueError):
        return {}


def is_reviewed(project, image, split, current_revision=None):
    if project.task not in {"segment", "detect", "obb"}:
        return False
    store = AnnotationDraftStore()
    saved = _saved_metadata(store, image, project.task)
    if saved.get("state") != "saved" or saved.get("reviewed") is not True:
        return False
    try:
        return (
            saved.get("image_revision") == store.image_revision(image)
            and saved.get("names") == list(project.data.class_names)
            and saved.get("label_revision")
            == (current_revision or annotation_revision(project, image, split))
        )
    except OSError:
        return False


def _box_payload(rows, previous):
    # Untouched Qt boxes keep their identifiers and object display preferences.
    existing = defaultdict(deque)
    for row, key in zip(previous.get("items", []), previous.get("ids", [])):
        if isinstance(key, str) and isinstance(row, dict) and {"class_id", "coordinates"} <= row.keys():
            existing[encode_annotations([row])].append(key)
    ids = []
    for row in rows:
        matches = existing[encode_annotations([row])]
        ids.append(matches.popleft() if matches else uuid.uuid4().hex)
    old_objects = previous.get("objects", {})
    return {"items": rows, "ids": ids,
            "objects": {key: old_objects[key] for key in ids if key in old_objects}}


def mark_reviewed(project, image, revision, *, mask=None, rows=None):
    store = AnnotationDraftStore()
    saved = _saved_metadata(store, image, project.task)
    if saved.get("state") == "draft":
        return {"reviewed": False, "review_error": "Qt에 남아 있는 편집 초안을 보존했습니다. 초안을 처리한 뒤 다시 검수하세요."}
    try:
        if mask is not None:
            payload = mask.payload()
            baseline = fingerprint({"width": mask.width, "height": mask.height, "classes": mask.classes,
                                    "base": mask.base_digest, "shapes": mask.shapes, "objects": mask.objects})
        else:
            encoded = encode_annotations(rows).decode("utf-8")
            baseline = fingerprint(encoded)
            previous = saved.get("payload", {})
            payload = _box_payload(rows, previous if isinstance(previous, dict) else {})
        store.save(image, project.task, baseline, payload, names=project.data.class_names,
                   state="saved", reviewed=True, label_revision=revision)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"reviewed": False, "review_error": str(error)}
    return {"reviewed": True}
