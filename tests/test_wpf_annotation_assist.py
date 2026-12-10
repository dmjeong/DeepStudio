"""Exercise native annotation job ownership, validation and proposal pixels."""

from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core.dataset_editor import annotation_revision
from core.project import ProjectManager
from model_runtime.worker_protocol import request_frame
from models.builtin_assets import builtin_asset_path
from studio_bridge import annotation_assist as assist
from studio_bridge.bridge import StudioBridge
from webapp.storage import project_view
from webapp.worker import JobContext


@pytest.fixture
def scene(tmp_path):
    project = ProjectManager.create_new("분할", "segment", str(tmp_path / "데이터 셋"), ["background", "crack"])
    saved = ProjectManager.save(project)
    image = Path(project.data.train_dir) / "원본.png"
    Image.new("RGB", (40, 32), color=(80, 100, 120)).save(image)
    label = Path(project.data.root) / "masks" / "train" / image.name
    Image.new("L", (40, 32), color=0).save(label)
    revision = annotation_revision(project, image, "train")
    job = tmp_path / "job"
    job.mkdir()
    context = JobContext(job, monitor_parent=False)
    payload = {"project": project_view(project), "project_digest": project._saved_digest,
               "split": "train", "image": str(image), "annotation_revision": revision,
               "points": [{"x": 21, "y": 14, "label": 1}, {"x": 11, "y": 6, "label": 0}],
               "box": [12, 7, 32, 23], "device": "cpu", "threads": 1}
    return context, payload, Path(saved), label


def test_proposal_is_original_size_and_keeps_existing_labels(scene, monkeypatch):
    context, payload, project_file, label = scene
    original = label.read_bytes(), project_file.read_bytes()

    class Predictor:
        def __init__(self, model_id, *, device):
            assert model_id == "sam2_hiera_tiny" and device == "cpu"

        def predict(self, image, *, points, box):
            assert image == Path(payload["image"])
            assert points == [((21.0, 14.0), 1), ((11.0, 6.0), 0)]
            assert box == (12., 7., 32., 23.)
            mask = np.zeros((32, 40), dtype=bool)
            mask[10:16, 21:27] = True
            return mask

    monkeypatch.setattr(assist, "LocalSamAssist", Predictor)
    result = assist.annotation_assist(context, payload)
    assert result["status"] == "completed"
    output = result["output"]
    assert output["annotation_revision"] == payload["annotation_revision"]
    assert (output["width"], output["height"], output["foreground_pixels"]) == (40, 32, 36)
    with Image.open(output["mask_path"]) as proposal:
        assert proposal.mode == "L" and proposal.size == (40, 32)
        assert np.count_nonzero(np.array(proposal)) == 36
    assert (label.read_bytes(), project_file.read_bytes()) == original


@pytest.mark.parametrize("override, error", [
    ({"points": [{"x": 40, "y": 7, "label": 1}]}, "좌표"),
    ({"points": [{"x": 20, "y": 7, "label": 0}], "box": None}, "포함점"),
    ({"box": [5, 6, 5, 9]}, "크기"),
    ({"split": "test"}, "분할의 원본"),
    ({"annotation_revision": "0" * 64}, "정답이 변경"),
    ({"device": "mps"}, "실행 장치"),
])
def test_invalid_inputs_fail_before_loading_sam(scene, monkeypatch, override, error):
    context, payload, _, _ = scene

    def should_not_load(*args, **kwargs):
        pytest.fail("invalid annotation request reached model loader")

    monkeypatch.setattr(assist, "LocalSamAssist", should_not_load)
    with pytest.raises(ValueError, match=error):
        assist.annotation_assist(context, {**payload, **override})
    assert not (context.directory / "annotation-proposal.png").exists()


def test_discard_proposal_when_labels_change_during_prediction(scene, monkeypatch):
    context, payload, _, label = scene

    class ChangingPredictor:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, *args, **kwargs):
            Image.new("L", (40, 32), color=1).save(label)
            return np.ones((32, 40), dtype=bool)

    monkeypatch.setattr(assist, "LocalSamAssist", ChangingPredictor)
    with pytest.raises(ValueError, match="계산 중"):
        assist.annotation_assist(context, payload)
    assert not (context.directory / "annotation-proposal.png").exists()


def test_dvw1_job_reports_stale_revision(scene, tmp_path):
    import json

    _, payload, path, _ = scene
    bridge = StudioBridge(tmp_path / "state")
    options = {k: v for k, v in payload.items() if k not in {"project", "project_digest"}}
    options.update(kind="annotation_assist", project_path=str(path), annotation_revision="0" * 64)
    request = request_frame("assist", "start", payload=json.dumps(options).encode("utf-8"))
    reply = bridge.dispatch(request)
    assert reply.header["status"] == "ok", reply.header
    job_id = json.loads(reply.payload)["id"]
    try:
        bridge.manager.monitor.join(timeout=30)
        assert not bridge.manager.monitor.is_alive()
        job = bridge.read({"job_id": job_id})["job"]
        assert job["status"] == "failed" and "정답이 변경" in job["error"]
    finally:
        bridge.close()


def test_actual_sam2_when_offline_assets_are_installed(scene):
    if find_spec("sam2") is None:
        pytest.skip("local SAM2 runtime is unavailable")
    try:
        builtin_asset_path("sam2_hiera_tiny", verify=False)
    except FileNotFoundError:
        pytest.skip("local SAM2 Tiny pretrained weights are unavailable")
    context, payload, _, _ = scene
    result = assist.annotation_assist(context, payload)
    assert result["status"] == "completed"
    with Image.open(result["output"]["mask_path"]) as proposal:
        assert proposal.size == (40, 32) and proposal.mode == "L"
