"""Detection and oriented-box document adapters using the shared dataset transaction."""
from pathlib import Path

from core.annotation_journal import guarded_dataset
from core.dataset_editor import annotation_revision, annotation_view, edit_dataset, sidecars, split_root
from dataset.obb import require_unrotated_image
from .annotation_review import is_reviewed, mark_reviewed


@guarded_dataset
def open_boxes(project, image, split):
    if project.task not in {"detect", "obb"}:
        raise ValueError("탐지 또는 회전 박스 프로젝트에서 이미지를 여세요.")
    root = split_root(project, split)
    path = root / Path(image).resolve().relative_to(root.resolve())
    labels = sidecars(project, path, split)
    if len(labels) > 1:
        raise ValueError("이미지에 연결된 정답 파일이 여러 개입니다. 편집하기 전에 정답 파일을 하나로 정리하세요.")
    if labels and labels[0][1].suffix != ".txt" and labels[0][1].with_suffix(".txt") != labels[0][1]:
        raise ValueError("연결된 정답의 확장자를 .txt로 변경한 뒤 다시 여세요.")
    if project.task == "obb":
        require_unrotated_image(path)
    record = annotation_view(project, path, split)
    revision = annotation_revision(project, path, split)
    return {**record, "task": project.task, "revision": revision, "reviewed": is_reviewed(project, path, split, revision),
            "project_digest": project._saved_digest, "class_names": list(project.data.class_names)}


def save_boxes(project, image, split, revision, annotations, *, reviewed=False):
    if not isinstance(revision, str) or not revision:
        raise ValueError("편집을 시작한 이미지 개정 정보를 지정하세요.")
    if not isinstance(annotations, list) or any(
        not isinstance(row, dict) or set(row) != {"class_id", "coordinates"}
        or type(row["class_id"]) is not int
        or not isinstance(row["coordinates"], list)
        or any(type(value) not in (int, float) for value in row["coordinates"])
        for row in annotations
    ):
        raise ValueError("객체 클래스 ID와 정규화된 좌표 목록을 지정하세요.")
    # Use the dataset revision in the transaction so a change after this read
    # also fails before replacing any existing files.
    original = open_boxes(project, image, split)
    if original["revision"] != revision:
        raise ValueError("편집을 시작한 뒤 정답 또는 클래스가 다른 곳에서 변경됐습니다. 초안을 보존하고 이미지를 다시 여세요.")
    result = edit_dataset(project, "annotations", [original["path"]], split=split,
                          annotations=annotations, expected_revision=revision)
    revision = result["annotation_revision"]
    response = {"saved": True, "revision": revision, "reviewed": is_reviewed(project, original["path"], split, revision),
                "project_digest": project._saved_digest, "class_names": list(project.data.class_names)}
    if reviewed:
        response.update(mark_reviewed(project, original["path"], revision, rows=annotations))
    return response
