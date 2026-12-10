from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import time
from urllib.request import urlopen

from PIL import Image
import pytest

from tests.test_studio_bridge import connection, wait_for_job


def test_project_class_generation_publishes_only_approved_candidates(tmp_path):
    with connection(tmp_path / "state") as request:
        holding = request("project_create", {
            "name": "가상 검사", "path": str(tmp_path / "검사 데이터"), "task": "segment",
            "class_names": ["미세 크랙", "이물"],
        })
        project = holding["project"]
        path = project["filepath"]
        Image.new("RGB", (128, 96), color=(80, 90, 100)).save(Path(project["data"]["train_dir"]) / "배경.png")
        profile = request("generation_info", {"project_path": path})
        assert profile["classes"] == [[1, "미세 크랙"], [2, "이물"]]
        assert any(row["id"] == "scratch" for row in profile["methods"])
        job = request("start", {
            "kind": "project_generation", "project_path": path, "operation": "generate",
            "rules": [{"class_id": 1, "method": "scratch", "count": 2}],
            "seed": 5, "size_min": .15, "size_max": .2, "strength_min": .25, "strength_max": .5,
        })
        created, _ = wait_for_job(request, job["id"])
        assert created["job"]["status"] == "completed", created["console"]
        key = created["job"]["output"]["batch_id"]
        batch = request("generation_info", {"project_path": path, "batch_id": key})
        assert len(batch["samples"]) == 2
        for name in ("original_path", "preview_path", "mask_path"):
            with Image.open(batch["samples"][0][name]) as image:
                assert image.size == (128, 96)
        job = request("start", {
            "kind": "project_generation", "project_path": path, "operation": "publish",
            "batch_id": key, "sample_ids": [batch["samples"][0]["id"]],
        })
        published, _ = wait_for_job(request, job["id"])
        assert published["job"]["status"] == "completed", published["console"]
        assert published["job"]["output"]["saved"] == 1
        assert Path(published["job"]["output"]["project_path"]).is_file()


def test_mlflow_viewer_uses_loopback_and_closes_with_the_connection(tmp_path):
    try:
        version("mlflow")
    except PackageNotFoundError:
        pytest.skip("The full MLflow viewer is optional in developer/CI environments.")
    with connection(tmp_path / "state") as request:
        project = request("project_create", {
            "name": "이력 검사", "path": str(tmp_path / "기록 폴더"), "task": "classify",
            "class_names": ["정상", "불량"],
        })["project"]["filepath"]
        assert request("training_history", {"project_path": project})["runs"] == []
        state = request("mlflow_start", {"project_path": project})
        deadline = time.monotonic() + 60
        while state["status"] == "starting" and time.monotonic() < deadline:
            time.sleep(.25)
            state = request("mlflow_status")
        assert state["status"] == "ready", state
        url = state["url"].split("/#")[0]
        assert url.startswith("http://127.0.0.1:")
        with urlopen(url, timeout=10) as reply:
            assert reply.status == 200
    with pytest.raises(OSError):
        urlopen(url, timeout=3)


def test_selected_region_renders_one_original_component(tmp_path):
    import base64
    import io
    import numpy as np
    from core.spatial_preview import segmentation_preview
    from studio_bridge.inference import review_image
    from webapp.storage import write_json

    labels = np.zeros((30, 44), dtype=np.uint8)
    labels[2:7, 3:7] = 1
    labels[11:20, 23:28] = 1
    original = np.full((*labels.shape, 3), 85, dtype=np.uint8)
    regions = {}
    preview, _ = segmentation_preview(labels, original, 2, labels=labels, details_out=regions)
    np.savez(tmp_path / "0.npz", preview=preview, original=original, labels=labels)
    write_json(tmp_path / "0.json", {"index": 0, "image_path": "inspection.png", "details": regions})
    selected = review_image(tmp_path, 0, region_id=0)
    with Image.open(io.BytesIO(base64.b64decode(selected["result_png"]))) as displayed:
        pixels = np.array(displayed)
        changed = np.any(pixels != original, axis=2)
    assert changed.sum() == 45
    assert changed[11:20, 23:28].all() and not changed[2:7, 3:7].any()
