"""Native dataset commands for inspecting and changing shared project data."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from core.annotation_journal import project_edit_lock, recover_pending
from core.class_management import ClassManager
from core.dataset_editor import split_root
from core.dataset_links import mask_root, relink_mask, rename_image
from webapp.storage import json_value


def _member(value, root):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("전체 파일 경로가 필요합니다.")
    path = Path(value)
    # Keep the project's own root spelling when a Windows short path or an
    # OS-managed mount alias points to the same normalized path.
    return root / path.resolve().relative_to(root.resolve())


def dispatch(project, command, data):
    if command == "dataset_class_add":
        with project_edit_lock(project):
            recover_pending(project)
            ClassManager.add(project, data.get("class_name"))
        result = {"class_names": project.data.class_names}
    elif command == "dataset_class_delete_preview":
        with project_edit_lock(project):
            recover_pending(project)
            snapshot = asdict(ClassManager.preview_delete(project, data.get("class_name")))
        preview_hash = hashlib.sha256(json.dumps(json_value(snapshot), sort_keys=True).encode()).hexdigest()
        result = {**{key: value for key, value in snapshot.items() if not isinstance(value, tuple)},
                  "preview_digest": preview_hash}
    elif command == "dataset_image_rename":
        split = data.get("split", "train")
        image_path = _member(data.get("path"), split_root(project, split))
        result = rename_image(project, image_path, data.get("new_stem"), split)
    elif command == "dataset_relink_mask":
        split = data.get("split", "train")
        image_path = _member(data.get("path"), split_root(project, split))
        mask_path = _member(data.get("mask_path"), mask_root(project, split))
        result = relink_mask(project, image_path, mask_path, split)
    else:
        raise ValueError("지원하지 않는 데이터셋 명령입니다.")
    return {**result, "project_digest": project._saved_digest}
