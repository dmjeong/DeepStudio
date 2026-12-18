from pathlib import Path

from PIL import Image
import pytest

from core.annotation_tools import AnnotationDraftStore, fingerprint
from core.dataset_editor import edit_dataset, encode_annotations
from core.project import ProjectManager
from studio_bridge.annotations import list_images
from studio_bridge.boxes import open_boxes, save_boxes


@pytest.mark.parametrize(("task", "coordinates"), [
    ("detect", [.5, .45, .3, .4]),
    ("obb", [.3, .2, .7, .3, .6, .6, .2, .5]),
])
def test_wpf_box_edits_keep_source_dimensions_revision_and_split(tmp_path, monkeypatch, task, coordinates):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-settings"))
    project = ProjectManager.create_new("검사 작업", task, str(tmp_path / "프로젝트"), ["기판", "흠집"])
    ProjectManager.save(project)
    external = tmp_path / "비정사각 검사 영상.png"
    Image.new("RGB", (96, 48), "gray").save(external)
    edit_dataset(project, "import", [external], target_split="train")

    training = list_images(project, "train", 0, 200)
    image = Path(training["images"][0]["path"])
    assert training["task"] == task and training["total"] == 1
    assert not training["images"][0]["annotated"]
    initial = open_boxes(project, image, "train")
    assert initial["width"] == 96 and initial["height"] == 48 and initial["annotations"] == []
    annotations = [{"class_id": 1, "coordinates": coordinates}]
    saved = save_boxes(project, image, "train", initial["revision"], annotations)
    assert saved["revision"] != initial["revision"] and saved["project_digest"] == project._saved_digest

    with pytest.raises(ValueError, match="다른 곳에서 변경"):
        save_boxes(project, image, "train", initial["revision"], [])
    with pytest.raises(ValueError):
        save_boxes(project, image, "train", saved["revision"],
                   [{"class_id": 3, "coordinates": coordinates}])
    assert open_boxes(project, image, "train")["annotations"] == annotations
    baseline = fingerprint(encode_annotations(annotations).decode("utf-8"))
    store = AnnotationDraftStore()
    store.save(image, task, baseline, {"items": annotations, "ids": ["box-1"], "objects": {"box-1": {"locked": True}}},
               names=project.data.class_names, state="saved", label_revision=saved["revision"])
    reviewed = save_boxes(project, image, "train", saved["revision"], annotations, reviewed=True)
    assert reviewed["reviewed"] and open_boxes(project, image, "train")["reviewed"]
    assert list_images(project, "train", 0, 200, annotation="reviewed")["total"] == 1
    qt_state = store.load(image, task, baseline, project.data.class_names)
    assert qt_state["reviewed"] and qt_state["payload"]["objects"]["box-1"]["locked"]

    edit_dataset(project, "move", [image], split="train", target_split="val")
    assert not image.exists()
    validation = list_images(project, "val", 0, 200)
    moved = Path(validation["images"][0]["path"])
    assert validation["images"][0]["annotated"] and open_boxes(project, moved, "val")["annotations"] == annotations
    assert not validation["images"][0]["reviewed"]
    annotated = open_boxes(project, moved, "val")
    save_boxes(project, moved, "val", annotated["revision"], [])
    assert open_boxes(project, moved, "val")["annotations"] == []
    assert list_images(project, "val", 0, 200)["images"][0]["annotated"]
    assert external.is_file()


def test_anomaly_uses_existing_folder_contract_and_protects_training(tmp_path):
    project = ProjectManager.create_new("이상 검출", "anomaly", str(tmp_path / "프로젝트"))
    ProjectManager.save(project)
    source = tmp_path / "이상 샘플.png"
    Image.new("RGB", (72, 36), "blue").save(source)
    with pytest.raises(ValueError, match="정상"):
        edit_dataset(project, "import", [source], target_split="train", class_name="defect")
    edit_dataset(project, "import", [source], target_split="test", class_name="defect")
    test_view = list_images(project, "test", 0, 200)
    assert [row["name"] for row in test_view["classes"]] == ["good", "defect"]
    assert test_view["images"][0]["class_name"] == "defect"
    test_image = test_view["images"][0]["path"]
    with pytest.raises(ValueError, match="정상"):
        edit_dataset(project, "move", [test_image], split="test", target_split="train")
    edit_dataset(project, "reclass", [test_image], split="test", target_split="test", class_name="good")
    renamed = list_images(project, "test", 0, 200)["images"][0]
    edit_dataset(project, "move", [renamed["path"]], split="test", target_split="train")
    assert list_images(project, "test", 0, 200)["total"] == 0
    assert list_images(project, "train", 0, 200)["images"][0]["class_name"] == "good"
    assert ProjectManager.load(ProjectManager.get_active_filepath(project)).data.class_names == []


def test_classification_exposes_folder_class_and_reclassifies(tmp_path):
    project = ProjectManager.create_new("외관 분류", "classify", str(tmp_path / "프로젝트"), ["정상", "불량"])
    ProjectManager.save(project)
    source = tmp_path / "표본.png"
    Image.new("RGB", (43, 60), "green").save(source)
    edit_dataset(project, "import", [source], target_split="train", class_name="정상")
    dataset = list_images(project, "train", 0, 200)
    first = dataset["images"][0]
    assert first["annotated"] and first["class_name"] == "정상"
    edit_dataset(project, "reclass", [first["path"]], split="train", target_split="train", class_name="불량")
    second = list_images(project, "train", 0, 200)["images"][0]
    assert second["annotated"] and second["class_name"] == "불량"
    assert not Path(first["path"]).exists() and Path(second["path"]).is_file()
