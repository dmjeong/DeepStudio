from contextlib import closing
import json
from pathlib import Path
import uuid

import numpy as np
from PIL import Image
import pytest

from core.project import ProjectManager
from model_runtime.worker_protocol import request_frame
from studio_bridge.bridge import StudioBridge
from studio_bridge.dataset_management import dispatch


def test_wpf_dataset_relink_then_rename_preserves_image_and_mask(tmp_path):
    project = ProjectManager.create_new("이름 정리", "segment", str(tmp_path / "프로젝트"), ["흠집"])
    ProjectManager.save(project)
    source = Path(project.data.train_dir) / "바뀐 이름.png"
    orphan = Path(project.data.root) / "masks" / "train" / "이전 이름.png"
    Image.new("RGB", (20, 10), "gray").save(source)
    pixels = np.zeros((10, 20), dtype=np.uint8)
    pixels[2:5, 4:9] = 1
    Image.fromarray(pixels).save(orphan)
    expected = orphan.read_bytes()

    dispatch(project, "dataset_relink_mask", {"split": "train", "path": str(source), "mask_path": str(orphan)})
    linked = orphan.with_stem(source.stem)
    assert not orphan.exists() and linked.read_bytes() == expected
    renamed = dispatch(project, "dataset_image_rename", {"split": "train", "path": str(source), "new_stem": "완료"})
    assert not source.exists() and not linked.exists()
    assert Path(renamed["path"]).is_file() and linked.with_stem("완료").read_bytes() == expected
    with pytest.raises(ValueError):
        dispatch(project, "dataset_image_rename", {"split": "test", "path": renamed["path"], "new_stem": "침범"})


def test_wpf_class_add_and_confirmed_deletion_remap_mask_and_keep_metadata(tmp_path):
    with closing(StudioBridge(tmp_path / "jobs")) as bridge:
        def call(command, data):
            payload = json.dumps(data, ensure_ascii=False).encode()
            response = bridge.dispatch(request_frame(uuid.uuid4().hex, command, payload=payload))
            if response.header["status"] == "error":
                raise ValueError(response.header["message"])
            return json.loads(response.payload)

        opened = call("project_create", {"name": "클래스 변경", "task": "segment",
                      "path": str(tmp_path / "프로젝트"), "class_names": ["흠집", "이물"]})
        project = opened["project"]
        context = {"project_path": project["filepath"]}
        project_digest = call("dataset_class_add", {**context, "class_name": "깨짐"})["project_digest"]
        classes = call("dataset_list", {**context, "split": "train"})["classes"]
        assert [item["name"] for item in classes] == ["흠집", "이물", "깨짐"]

        sample = Path(project["data"]["train_dir"]) / "원본.png"
        Image.new("RGB", (32, 16), "white").save(sample)
        request = {**context, "split": "train", "path": str(sample)}
        original = call("mask_open", request)
        masks = call("mask_save", {**request, "revision": original["revision"], "project_digest": project_digest,
            "operations": [
                {"kind": "polygon", "class_id": 1, "points": [.1, .1, .3, .1, .3, .4, .1, .4]},
                {"kind": "polygon", "class_id": 3, "points": [.6, .5, .9, .5, .9, .9, .6, .9]},
            ]})
        preview = call("dataset_class_delete_preview", {**context, "class_name": "흠집",
                                                           "project_digest": masks["project_digest"]})
        assert preview["removed_pixels"] > 0 and preview["remapped_pixels"] > 0
        cut = call("start", {**context, "kind": "delete_class", "class_name": "흠집",
                              "project_digest": preview["project_digest"], "preview_digest": preview["preview_digest"],
                              "keep_drawings": True})
        bridge.manager.monitor.join(30)
        result = call("read", {"job_id": cut["id"]})
        assert result["job"]["status"] == "completed", result["job"]
        refreshed = call("dataset_list", {**context, "split": "train"})
        assert [(row["id"], row["name"]) for row in refreshed["classes"]] == [(1, "이물"), (2, "깨짐")]
        with Image.open(masks["mask_path"]) as raw:
            from core.mask_annotations import MaskDocument
            retained = MaskDocument.from_image(raw, 32, 16, 3)
        assert len(retained.shapes) == 2
        assert retained.render()[3, 5] == 0 and retained.render()[10, 25] == 2
        with pytest.raises(ValueError, match="이미 존재"):
            call("dataset_class_add", {**context, "class_name": "깨짐"})
