import base64
import csv
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
from PIL import Image
import pytest

from model_runtime.worker_protocol import Frame, request_frame


ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


class RemoteError(Exception):
    def __init__(self, header):
        self.code = header["code"]
        super().__init__(header["message"])


@contextmanager
def connection(state):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", QT_QPA_PLATFORM="offscreen")
    with (state.parent / "bridge-stderr.log").open("ab") as diagnostic:
        child = subprocess.Popen([sys.executable, "-u", "-m", "studio_bridge", "--state-dir", str(state)],
                                 cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostic)
        try:
            def call(command, data=None, *, request_id=None):
                request = request_frame(request_id or uuid.uuid4().hex, command,
                                        payload=json.dumps(data or {}, ensure_ascii=False).encode("utf-8"))
                child.stdin.write(request.encode())
                child.stdin.flush()
                reply = Frame.read(child.stdout)
                assert reply is not None, (state.parent / "bridge-stderr.log").read_text(encoding="utf-8")
                assert reply.header["request_id"] == request.header["request_id"]
                if reply.header["type"] == "error":
                    raise RemoteError(reply.header)
                assert reply.header["status"] == "ok"
                return json.loads(reply.payload)

            yield call
            assert call("shutdown") == {"closing": True}
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdout.close()
        assert child.returncode == 0


def wait_for_job(call, job_id):
    events, offset, result = [], 0, {}
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        result = call("read", {"job_id": job_id, "offset": offset})
        events.extend(result["events"])
        offset = result["offset"]
        if result["job"]["status"] in TERMINAL and len(result["events"]) < 250:
            return result, events
        time.sleep(0.05)
    status = result.get("job", {})
    warnings = call("list").get("warnings", [])
    pytest.fail(f"worker did not terminate: {job_id} ({status.get('kind')}, {status.get('status')}, "
                f"finished={status.get('finished_at')}, offset={offset})\n"
                f"error: {status.get('error')}\nmanager warnings: {warnings[-5:]}\n"
                f"last worker events: {[entry.get('event') for entry in events[-5:]]}\n"
                f"console: {result.get('console', '')}")


def test_job_read_serializes_metadata_against_the_completion_monitor(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from webapp.jobs import JobManager
    from webapp.storage import write_json

    manager = JobManager(tmp_path)
    job_id = "7" * 32
    write_json(manager.root / job_id / "job.json", {"id": job_id, "kind": "project_copy", "status": "failed",
               "created_at": "2026-12-11"})
    original = manager._metadata

    def attempt_monitor_lock():
        acquired = manager.lock.acquire(blocking=False)
        if acquired:
            manager.lock.release()
        return acquired

    def probe(path):
        with ThreadPoolExecutor(max_workers=1) as worker:
            assert not worker.submit(attempt_monitor_lock).result(timeout=5)
        return original(path)

    monkeypatch.setattr(manager, "_metadata", probe)
    assert manager.read(job_id)["job"]["status"] == "failed"


@pytest.mark.parametrize("winerror", [32, 5, 123])
def test_job_completion_survives_windows_atomic_replace_failure(tmp_path, monkeypatch, winerror):
    from unittest.mock import Mock
    import psutil
    from webapp import storage
    from webapp.jobs import JobManager

    manager = JobManager(tmp_path)
    job_id = "a" * 32
    path = manager.root / job_id / "job.json"
    storage.write_json(path, {"id": job_id, "kind": "project_copy", "status": "running", "created_at": "2026-12-11",
                             "owner_pid": os.getpid(), "owner_started": psutil.Process().create_time()})
    storage.write_json(path.with_name("result.json"), {"status": "failed", "error": "destination exists"})
    replace = storage.os.replace
    attempts = []

    def with_sharing_violation(staged, target):
        attempts.append(target)
        if len(attempts) <= 2:
            exc = PermissionError("simulated Windows destination conflict")
            exc.winerror = winerror
            raise exc
        replace(staged, target)

    monkeypatch.setattr(storage.os, "replace", with_sharing_violation)
    manager.active_id = job_id
    manager._wait(job_id, Mock(wait=Mock(return_value=0)))
    assert manager.active_id is None
    view = manager.read(job_id)["job"]
    assert view["status"] == "failed" and view["error"] == "destination exists"
    assert manager.cancel(job_id)["status"] == "failed"
    assert not path.with_name("cancel").exists()
    assert attempts == [path] * (3 if winerror in (32, 5) else 1)
    assert storage.read_json(path)["status"] == ("failed" if winerror in (32, 5) else "running")
    assert bool(manager.warnings) == (winerror == 123)


def read_saved_job(job_dir):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        if job["status"] in TERMINAL:
            return job
        time.sleep(0.05)
    pytest.fail(f"worker did not terminate: {job_dir.name}")


def make_dataset(data, count=2):
    for split in ("train", "val"):
        for index in range(count):
            image = np.full((48, 64, 3), 90, np.uint8)
            target = np.zeros((48, 64), np.uint8)
            y = 8 + 4 * index
            image[y:y + 4, 9:40] = 210
            target[y:y + 4, 9:40] = 1
            Image.fromarray(image).save(data / "images" / split / f"원본 {index}.png")
            Image.fromarray(target).save(data / "masks" / split / f"원본 {index}.png")


def test_handshake_and_catalog(tmp_path):
    with connection(tmp_path / "state") as call:
        hello = call("hello", {"protocol_version": 1})
        assert hello["protocol"] == "DVW1" and hello["protocol_version"] == 1
        assert {"start", "read", "cancel", "key_create", "project_open"} <= set(hello["commands"])
        assert {"train", "infer", "export", "pack_train"} <= set(hello["operations"])
        with pytest.raises(RemoteError) as wrong_version:
            call("hello", {"protocol_version": 2})
        assert wrong_version.value.code == "incompatible_version"
        with pytest.raises(RemoteError) as unsupported:
            call("unknown")
        assert unsupported.value.code == "unsupported_command"
        assert any(item["model_id"] == "unet_lite" for item in call("catalog")["models"])


def test_partial_frames_and_bad_json(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    from studio_bridge.bridge import StudioBridge

    bridge = StudioBridge(tmp_path)

    class PartialRead(io.BytesIO):
        def read(self, size=-1):
            return super().read(1 if size > 1 else size)

    good_frame = request_frame("partial", "hello").encode()
    sink = io.BytesIO()
    assert bridge.serve(PartialRead(good_frame), sink) == 0
    assert Frame.read(io.BytesIO(sink.getvalue())).header["status"] == "ok"

    bad_json = request_frame("bad-json", "hello", payload=b"[NaN]").encode()
    sink = io.BytesIO()
    assert bridge.serve(PartialRead(bad_json + good_frame), sink) == 0
    sink.seek(0)
    assert Frame.read(sink).header["code"] == "invalid_request"
    assert Frame.read(sink).header["status"] == "ok"
    assert bridge.serve(PartialRead(good_frame[:-1]), io.BytesIO()) == 2


def test_segmentation_annotation_interoperability(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-settings"))
    from core.annotation_tools import AnnotationDraftStore, fingerprint
    from core.mask_annotations import MaskDocument

    with connection(tmp_path / "state") as call:
        opened = call("project_create", {"name": "분할 편집", "task": "segment",
                      "path": str(tmp_path / "라벨링"), "class_names": ["crack", "이물"]})
        project = opened["project"]
        original = tmp_path / "비정사각 원본.png"
        Image.new("RGB", (96, 48), (170, 170, 170)).save(original)
        imported = call("start", {"kind": "dataset_edit", "project_path": project["filepath"],
                        "edit": {"action": "import", "paths": [str(original)], "target_split": "train"}})
        result, _ = wait_for_job(call, imported["id"])
        assert result["job"]["status"] == "completed", result["console"]
        request = {"project_path": project["filepath"], "split": "train"}
        listed = call("dataset_list", request)
        assert [item["id"] for item in listed["classes"]] == [1, 2]
        assert [item["name"] for item in listed["classes"]] == ["crack", "이물"]
        assert listed["total"] == 1 and not listed["images"][0]["annotated"]
        assert call("dataset_list", {**request, "annotation": "unlabeled", "search": "원본"})["total"] == 1
        assert call("dataset_list", {**request, "annotation": "labeled"})["total"] == 0
        assert call("dataset_list", {**request, "search": "다른 이미지"})["total"] == 0
        request["path"] = listed["images"][0]["path"]
        loaded = call("mask_open", request)
        assert (loaded["width"], loaded["height"], loaded["mask_path"]) == (96, 48, None)
        assert not loaded["persisted"] and not any(base64.b64decode(loaded["indices_b64"]))

        saved = call("mask_save", {**request, "revision": loaded["revision"], "operations": [
            {"kind": "polygon", "class_id": 1, "points": [.2, .2, .8, .2, .8, .8, .2, .8]},
            {"kind": "stroke", "class_id": 255, "width": 1, "points": [0, 0]},
        ]})
        pixels = np.frombuffer(base64.b64decode(saved["indices_b64"]), np.uint8).copy().reshape(48, 96)
        assert saved["saved"] and saved["persisted"]
        assert pixels[24, 48] == 1 and pixels[0, 0] == 255
        with pytest.raises(RemoteError, match="다른 창"):
            call("mask_save", {**request, "revision": loaded["revision"],
                 "indices_b64": loaded["indices_b64"]})

        pixels[24, 45:51] = 0
        pixels[4:8, 9:13] = 2
        encoded = base64.b64encode(pixels.tobytes()).decode("ascii")
        edited = call("mask_save", {**request, "revision": saved["revision"], "indices_b64": encoded})
        assert edited["revision"] != saved["revision"]
        assert edited["indices_b64"] == encoded
        assert call("mask_open", request)["indices_b64"] == encoded
        with Image.open(edited["mask_path"]) as png:
            retained = MaskDocument.from_image(png, 96, 48, 3)
            np.testing.assert_array_equal(np.asarray(png), pixels)
        assert [shape["kind"] for shape in retained.shapes] == ["polygon", "stroke", "raster", "raster"]
        assert [shape["class_id"] for shape in retained.shapes] == [1, 255, 0, 2]

        pixels[0, 0] = 0
        with pytest.raises(RemoteError, match="ignore"):
            call("mask_save", {**request, "revision": edited["revision"],
                 "indices_b64": base64.b64encode(pixels.tobytes()).decode("ascii")})
        assert call("mask_open", request)["indices_b64"] == encoded
        assert call("dataset_list", {**request, "annotation": "labeled"})["images"][0]["annotated"]
        assert call("dataset_list", {**request, "annotation": "unlabeled"})["total"] == 0
        assert call("dataset_list", {**request, "annotation": "needs_review"})["total"] == 1
        reviewed = call("mask_save", {**request, "revision": edited["revision"], "indices_b64": encoded, "reviewed": True})
        assert reviewed["reviewed"] and reviewed["indices_b64"] == encoded
        assert call("mask_open", request)["reviewed"]
        assert call("dataset_list", {**request, "annotation": "reviewed"})["total"] == 1
        assert call("dataset_list", {**request, "annotation": "needs_review"})["total"] == 0
        baseline = fingerprint({"width": retained.width, "height": retained.height, "classes": retained.classes,
                                "base": retained.base_digest, "shapes": retained.shapes, "objects": retained.objects})
        store = AnnotationDraftStore()
        draft = store.load(request["path"], "segment", baseline, reviewed["class_names"])
        assert draft["state"] == "saved" and draft["label_revision"] == reviewed["revision"]
        assert draft["reviewed"] and draft["payload"] == retained.payload()

        # The WPF editor receives existing locks in their original pixel coordinates.
        retained.objects[retained.shapes[0]["object_id"]] = {"locked": True}
        Path(edited["mask_path"]).write_bytes(retained.encode())
        protected = call("mask_open", request)
        assert not protected["reviewed"]
        locks = np.unpackbits(np.frombuffer(base64.b64decode(protected["locked_bits_b64"]), np.uint8),
                              bitorder="little").reshape(48, 96)
        assert locks[20, 48] and not locks[24, 48] and not locks[0, 0]
        attempt = np.frombuffer(base64.b64decode(protected["indices_b64"]), np.uint8).copy().reshape(48, 96)
        attempt[20, 48] = 2
        with pytest.raises(RemoteError, match="잠긴 영역"):
            call("mask_save", {**request, "revision": protected["revision"],
                 "indices_b64": base64.b64encode(attempt.tobytes()).decode("ascii")})
        store.save(request["path"], "segment", baseline, retained.payload(),
                   names=reviewed["class_names"], label_revision=protected["revision"])
        draft_file = store.path(request["path"], "segment")
        original_draft = draft_file.read_bytes()
        denied = call("mask_save", {**request, "revision": protected["revision"],
                      "indices_b64": encoded, "reviewed": True})
        assert denied["saved"] and not denied["reviewed"] and denied["review_error"]
        assert draft_file.read_bytes() == original_draft


def test_mask_object_flags_preserve_overlapping_training_pixels(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-settings"))
    with connection(tmp_path / "state") as call:
        opened = call("project_create", {"name": "객체 검증", "task": "segment", "path": str(tmp_path / "project"),
                      "class_names": ["background", "crack", "foreign"]})
        image = tmp_path / "source.png"
        Image.new("L", (16, 16), 150).save(image)
        request = {"project_path": opened["project"]["filepath"], "split": "train"}
        importer = call("start", {"kind": "dataset_edit", **request,
                        "edit": {"action": "import", "paths": [str(image)], "target_split": "train"}})
        imported, _ = wait_for_job(call, importer["id"])
        assert imported["job"]["status"] == "completed"
        request["path"] = call("dataset_list", request)["images"][0]["path"]
        empty = call("mask_open", request)
        assert empty["objects"] == [] and not empty["persisted"]
        with pytest.raises(RemoteError, match="선택한 분할 객체가 사라졌습니다"):
            call("mask_properties", {**request, "revision": empty["revision"], "object_ids": ["missing"],
                 "flag": "hidden", "value": True})
        assert call("mask_open", request)["revision"] == empty["revision"]
        drawn = call("mask_save", {**request, "revision": empty["revision"], "operations": [
            {"kind": "polygon", "class_id": 1, "points": [.1, .1, .65, .1, .65, .65, .1, .65], "object_id": "lower"},
            {"kind": "polygon", "class_id": 2, "points": [.4, .4, .85, .4, .85, .85, .4, .85], "object_id": "upper"},
        ]})
        assert [item["id"] for item in drawn["objects"]] == ["lower", "upper"]
        indices = np.frombuffer(base64.b64decode(drawn["indices_b64"]), np.uint8).reshape(16, 16)
        assert indices[3, 3] == 1 and indices[8, 8] == 2
        hidden = call("mask_properties", {**request, "revision": drawn["revision"], "object_ids": ["upper"],
                      "flag": "hidden", "value": True})
        flags = np.unpackbits(np.frombuffer(base64.b64decode(hidden["hidden_bits_b64"]), np.uint8),
                             bitorder="little").reshape(16, 16)
        assert not flags[3, 3] and flags[8, 8] and hidden["indices_b64"] == drawn["indices_b64"]
        assert not hidden["objects"][0].get("hidden") and hidden["objects"][1]["hidden"]
        locked = call("mask_properties", {**request, "revision": hidden["revision"], "object_ids": ["lower", "upper"],
                      "flag": "locked", "value": True})
        assert all(item["locked"] for item in locked["objects"])
        opened = call("mask_open", request)
        assert opened["indices_b64"] == drawn["indices_b64"] and opened["objects"] == locked["objects"]
        with Image.open(opened["mask_path"]) as training_mask:
            np.testing.assert_array_equal(np.asarray(training_mask), indices)
        with pytest.raises(RemoteError, match="다른 창"):
            call("mask_properties", {**request, "revision": hidden["revision"], "object_ids": ["upper"],
                 "flag": "hidden", "value": False})
        shown = call("mask_properties", {**request, "revision": locked["revision"], "object_ids": ["upper"],
                     "flag": "hidden", "value": False})
        assert "hidden_bits_b64" not in shown and shown["indices_b64"] == drawn["indices_b64"]


def test_mask_connected_split_preserves_holes_and_overlap(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-settings"))
    with connection(tmp_path / "state") as call:
        opened = call("project_create", {"name": "분리 검증", "task": "segment", "path": str(tmp_path / "project"),
                      "class_names": ["background", "crack", "foreign"]})
        image = tmp_path / "source.png"
        Image.new("L", (16, 16), 150).save(image)
        request = {"project_path": opened["project"]["filepath"], "split": "train"}
        importer = call("start", {"kind": "dataset_edit", **request,
                        "edit": {"action": "import", "paths": [str(image)], "target_split": "train"}})
        imported, _ = wait_for_job(call, importer["id"])
        assert imported["job"]["status"] == "completed"
        request["path"] = call("dataset_list", request)["images"][0]["path"]
        empty = call("mask_open", request)
        pixels = np.zeros((16, 16), np.uint8)
        pixels[2:10, 2:10] = 1
        pixels[4:6, 4:6] = 0
        pixels[11:15, 11:15] = 1
        drawn = call("mask_save", {**request, "revision": empty["revision"],
                     "indices_b64": base64.b64encode(pixels.tobytes()).decode("ascii")})
        source = drawn["objects"][0]["id"]
        overlap = call("mask_save", {**request, "revision": drawn["revision"], "operations": [
            {"kind": "polygon", "class_id": 2, "points": [.53, .13, .64, .13, .64, .27, .53, .27], "object_id": "upper"},
        ]})
        expected = np.frombuffer(base64.b64decode(overlap["indices_b64"]), np.uint8).reshape(16, 16)
        assert expected[4, 4] == 0 and expected[3, 8] == 2
        params = {**request, "revision": overlap["revision"]}
        preview = call("mask_components", {**params, "object_id": source})
        assert preview["bounds"] == [[2, 2, 8, 8], [11, 11, 4, 4]] and not preview["split"]
        no_change = call("mask_components", {**params, "object_id": "upper", "apply": True})
        assert not no_change["split"] and no_change["revision"] == overlap["revision"]
        locked = call("mask_properties", {**params, "object_ids": [source], "flag": "locked", "value": True})
        with pytest.raises(RemoteError, match="잠긴 객체"):
            call("mask_components", {**params, "revision": locked["revision"], "object_id": source, "apply": True})
        with pytest.raises(RemoteError, match="다른 창"):
            call("mask_components", {**params, "object_id": source, "apply": True})
        unlocked = call("mask_properties", {**params, "revision": locked["revision"], "object_ids": [source],
                        "flag": "locked", "value": False})
        result = call("mask_components", {**params, "revision": unlocked["revision"], "object_id": source, "apply": True})
        assert result["split"] and len(result["object_ids"]) == 2 and source not in result["object_ids"]
        assert [row["id"] for row in result["objects"]] == [*result["object_ids"], "upper"]
        assert call("mask_open", request)["indices_b64"] == overlap["indices_b64"]
        with Image.open(result["mask_path"]) as training_mask:
            np.testing.assert_array_equal(np.asarray(training_mask), expected)
        # A legacy raster has no vector IDs. Split its still-owned foreground without
        # changing the image's other foreground classes or making a hole trainable.
        Image.fromarray(expected).save(result["mask_path"])
        legacy = call("mask_open", request)
        assert [row["id"] for row in legacy["objects"]] == ["base:1", "base:2"]
        migrated = call("mask_components", {**request, "revision": legacy["revision"], "object_id": "base:1", "apply": True})
        assert migrated["split"] and migrated["indices_b64"] == legacy["indices_b64"]
        assert [row["id"] for row in migrated["objects"]] == [*migrated["object_ids"], "base:2"]


def test_train_infer_export_and_reconnect(tmp_path, monkeypatch):
    import onnxruntime as ort
    state = tmp_path / "state dir"
    with connection(state) as call:
        opened = call("project_create", {"name": "분할 검증", "task": "segment",
                      "path": str(tmp_path / "프로젝트 예제"), "class_names": ["background", "crack"]})
        project = opened["project"]
        path = Path(project["filepath"])
        make_dataset(Path(project["data"]["root"]))
        request = {"kind": "train", "project_path": str(path), "project_digest": opened["project_digest"],
                   "threads": 1, "options": {"model_id": "unet_lite", "training_mode": "builtin_scratch",
                   "device": "cpu", "epochs": 1, "batch_size": 2, "input_size": 48, "use_amp": False}}
        training = call("start", request, request_id="first-training")
        assert call("start", request, request_id="first-training")["id"] == training["id"]
        with pytest.raises(RemoteError) as mismatch:
            call("start", {**request, "threads": 2}, request_id="first-training")
        assert mismatch.value.code == "request_conflict"
        job_dir = state / "jobs" / training["id"]
        assert read_saved_job(job_dir)["status"] == "completed"
        # Default success must still preserve another window's project edit.
        fresh = path.read_bytes()
        external_edit = json.loads(fresh)
        external_edit["training"]["batch_size"] = 3
        path.write_text(json.dumps(external_edit, ensure_ascii=False), encoding="utf-8")
        changed = path.read_bytes()
        held = call("read", {"job_id": training["id"]})
        assert "project_result.json" in held["job"]["project_error"]
        assert path.read_bytes() == changed
        assert (job_dir / "project_result.json").is_file()
        path.write_bytes(fresh)

        trained, events = wait_for_job(call, training["id"])
        assert trained["job"]["status"] == "completed", trained["console"]
        assert not trained["job"].get("project_error")
        payload = json.loads((job_dir / "request.json").read_bytes())["payload"]
        assert payload["persist_project"] is False and payload["class_report"] is True
        names = {event["event"] for event in events}
        assert {"epoch_finished", "best_epoch_updated", "validation_classes", "lr_updated"} <= names
        live = next(event["args"] for event in events if event["event"] == "epoch_finished")
        assert live[0] == 1 and live[3]["epoch_time_sec"] > 0 and live[3]["elapsed_time_sec"] >= live[3]["epoch_time_sec"]
        classes = next(event["args"][1] for event in events if event["event"] == "validation_classes")
        assert any(row["name"] == "crack" for row in classes)
        run = trained["job"]["output"]["runs"][0]
        assert run["best_epoch"] == 1
        checkpoint = run["checkpoint_path"]
        assert Path(checkpoint).is_file()
        saved = call("project_open", {"path": str(path)})
        assert saved["project_digest"] == trained["project_digest"] != opened["project_digest"]
        assert len(saved["project"]["runs"]) == 1
        assert saved["project"]["runs"][0]["config_snapshot"]["job_id"] == training["id"]
        shown = saved["training_dashboard"][run["run_id"]]
        with (Path(checkpoint).parent / "best_result.csv").open(encoding="utf-8-sig", newline="") as stream:
            best_csv = next(csv.DictReader(stream))
        for key in ("train_loss", "val_loss", "mIoU"):
            assert shown["metrics"][key] == pytest.approx(float(best_csv[key]))
        assert shown["value"] == pytest.approx(run["best_metric"])
        assert call("project_recent")["paths"][0] == str(path)
        with pytest.raises(RemoteError) as stale:
            call("project_save", {"project_path": str(path), "project_digest": opened["project_digest"]})
        assert stale.value.code == "project_conflict"
        assert call("project_save", {"project_path": str(path), "project_digest": saved["project_digest"]})["project_digest"] == saved["project_digest"]

    with connection(state) as call:
        assert call("start", request, request_id="first-training")["id"] == training["id"]
        assert len(call("project_open", {"path": str(path)})["project"]["runs"]) == 1
        assert len(call("list", {"project_path": str(path)})["jobs"]) == 1
        assert call("read", {"job_id": training["id"]})["project_digest"] == saved["project_digest"]
        image = str(Path(project["data"]["val_dir"]) / "원본 0.png")
        validation = call("inference_validation_images", {"project_path": str(path)})["images"]
        assert validation[0] == image and len(validation) == 2
        inference = call("start", {"kind": "infer", "weights": checkpoint, "project_path": str(path),
                                   "images": [image], "device": "cpu", "gradcam": False, "threads": 1,
                                   "capture_masks": True, "segment_review": {"capture_masks": True}})
        inferred, events = wait_for_job(call, inference["id"])
        assert inferred["job"]["status"] == "completed", inferred["console"]
        detail = next(e["args"][0] for e in events if e["event"] == "inference_result")
        assert detail["image_path"] == inferred["job"]["output"]["image_path"]
        assert detail["image_path"] == image and detail["status"] == "ok"
        assert sum(detail["details"]["pixel_counts"].values()) == 48 * 64
        assert (Path(inferred["result_dir"]) / "0.thumb.png").is_file()
        query = {"project_path": str(path), "run_id": inference["id"]}
        suggestion = call("inference_zero_alarm", query)
        assert suggestion["class_names"] == ["crack"] and "라벨 이미지 1장" in suggestion["summary"]
        batch = call("inference_results", query)
        assert batch["total"] == 1 and batch["results"][0]["filename"] == "원본 0.png"
        assert "thumbnail_png" not in batch["results"][0]
        tile = call("inference_results", {**query, "thumbnails": True})["results"][0]
        assert base64.b64decode(tile["thumbnail_png"]) == (Path(inferred["result_dir"]) / "0.thumb.png").read_bytes()
        shown = call("inference_image", {**query, "index": 0})
        assert shown["path"] == image and shown["original_png"] and shown["result_png"]
        assert shown["ground_truth_png"] and shown["ground_truth_png"] != shown["original_png"]
        archive = call("start", {"kind": "inference_archive", "project_path": str(path), "job_id": inference["id"]})
        archived, _ = wait_for_job(call, archive["id"])
        assert archived["job"]["status"] == "completed", archived["console"]
        import zipfile
        stored_jobs = call("job_storage")["jobs"]
        assert any(job["id"] == inference["id"] and job["bytes"] > 0 for job in stored_jobs)
        backup = tmp_path / "검사 기록.zip"
        assert call("job_archive", {"job_id": inference["id"], "path": str(backup)})["path"] == str(backup)
        with zipfile.ZipFile(backup) as package:
            assert "results/0.thumb.png" in package.namelist()
        assert call("job_delete", {"job_ids": [inference["id"], inference["id"]]})["deleted"] == 1
        assert not (state / "jobs" / inference["id"]).exists()
        assert call("inference_runs", {"project_path": str(path)})["runs"][0]["id"] == inference["id"]
        assert call("inference_image", {**query, "saved": True, "index": 0}) == shown

        clear = tmp_path / "exported.onnx"
        options = {"kind": "export", "weights": checkpoint, "project_path": str(path),
                   "threads": 1, "precision": "float32", "opset": 17}
        exported = call("start", {**options, "output": str(clear)})
        assert wait_for_job(call, exported["id"])[0]["job"]["status"] == "completed"
        key = tmp_path / "example.key"
        assert call("key_create", {"path": str(key)}) == {"path": str(key), "created": True}
        secret = key.read_bytes()
        with pytest.raises(RemoteError) as duplicate_key:
            call("key_create", {"path": str(key)})
        assert duplicate_key.value.code == "already_exists" and key.read_bytes() == secret

        encrypted = tmp_path / "encrypted.dvsenc"
        exported = call("start", {**options, "output": str(encrypted), "encryption_key_path": str(key)})
        secure_result, _ = wait_for_job(call, exported["id"])
        assert secure_result["job"]["status"] == "completed", secure_result["console"]
        assert secure_result["job"]["output"]["encrypted"] and not encrypted.with_suffix(".onnx").exists()
        from core.segment_defects import judge

        review = {"min_area": 25, "min_score": .8, "per_class": {"crack": {"min_area": 3200, "min_score": .9}}}
        for target, extras in ((clear, {}), (encrypted, {"key_path": str(key)})):
            deployed = call("start", {"kind": "infer", "weights": str(target), "project_path": str(path),
                                      "images": [image], "device": "cpu", "runtime": "onnxruntime",
                                      "segment_review": review, "capture_masks": True, "threads": 1, **extras})
            view, _ = wait_for_job(call, deployed["id"])
            assert view["job"]["status"] == "completed", (view["job"], view["console"])
            record = json.loads((Path(view["result_dir"]) / "0.json").read_text(encoding="utf-8"))
            findings = record["details"]
            assert findings["defect_rules"] == review
            assert record["summary"] == "OK" and judge(findings)["missed"] == 1
            assert findings["ground_truth"]["defects"][0]["area"] == 4 * 31
            deployed_query = {"project_path": str(path), "run_id": deployed["id"]}
            suggestion = call("inference_zero_alarm", deployed_query)
            assert "라벨 이미지 1장" in suggestion["summary"] and suggestion["rules"] == review
            shown = call("inference_image", {**deployed_query, "index": 0})
            assert shown["original_png"] and shown["result_png"] and shown["ground_truth_png"]
            if target == encrypted:
                archive = call("start", {"kind": "inference_archive", "project_path": str(path), "job_id": deployed["id"]})
                assert wait_for_job(call, archive["id"])[0]["job"]["status"] == "completed"
                compare = call("inference_compare", {"project_path": str(path), "run_ids": [inference["id"], deployed["id"]]})
                assert compare["ground_truth_count"] == 1 and len(compare["rows"]) == 2
        monkeypatch.syspath_prepend(str(ROOT / "python"))
        from export.model_crypto import load_package
        config, graphs = load_package(encrypted, secret)
        session = ort.SessionOptions()
        session.intra_op_num_threads = 1
        baseline, restored = [ort.InferenceSession(model, session, providers=["CPUExecutionProvider"])
                              for model in (str(clear), graphs[config["model_path"]])]
        x = np.random.default_rng(0).standard_normal((1, 3, 48, 48)).astype(np.float32)
        results = [runner.run(None, {runner.get_inputs()[0].name: x})[0] for runner in (baseline, restored)]
        np.testing.assert_array_equal(*results)
        assert results[0].shape == (1, 2, 48, 48)

        missing = call("start", {**options, "weights": str(tmp_path / "missing.pt"),
                                 "output": str(tmp_path / "missing.onnx")})
        failed, _ = wait_for_job(call, missing["id"])
        assert failed["job"]["status"] == "failed"
        assert failed["job"]["error"] and not (tmp_path / "missing.onnx").exists()

        running = call("start", {**request, "project_digest": saved["project_digest"],
                                 "options": {**request["options"], "epochs": 5000}})
        offset = 0
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            current = call("read", {"job_id": running["id"], "offset": offset})
            assert current["job"]["status"] == "running", current["console"]
            if any(event["event"] == "epoch_finished" for event in current["events"]):
                break
            offset = current["offset"]
            time.sleep(0.05)
        else:
            pytest.fail("no epoch received before cancel")
        assert call("cancel", {"job_id": running["id"]})["status"] == "cancelling"
        cancelled, _ = wait_for_job(call, running["id"])
        assert cancelled["job"]["status"] == "cancelled", cancelled["console"]


def test_open_recovers_training_finished_without_a_final_read(tmp_path):
    state = tmp_path / "state"
    with connection(state) as call:
        opened = call("project_create", {"name": "결과 복구", "path": str(tmp_path / "프로젝트"),
                      "task": "segment", "class_names": ["crack"]})
        project = opened["project"]
        make_dataset(Path(project["data"]["root"]))
        job = call("start", {"kind": "train", "project_path": project["filepath"],
                    "project_digest": opened["project_digest"], "threads": 1,
                    "options": {"model_id": "unet_lite", "training_mode": "builtin_scratch",
                                "device": "cpu", "epochs": 1, "batch_size": 2, "input_size": 48,
                                "in_channels": 3, "use_amp": False}})
        saved = read_saved_job(state / "jobs" / job["id"])
        assert saved["status"] == "completed", saved
        persisted = json.loads(Path(project["filepath"]).read_text(encoding="utf-8"))
        assert not persisted["runs"]

    with connection(state) as call:
        payload = {"path": project["filepath"]}
        recovered = call("project_open", payload)
        assert recovered["project_digest"] != opened["project_digest"]
        assert recovered["recovery_warnings"] == []
        runs = recovered["project"]["runs"]
        assert len(runs) == 1
        assert runs[0]["config_snapshot"]["job_id"] == job["id"]
        assert Path(runs[0]["checkpoint_path"]).is_file()
        assert call("project_open", payload) == recovered


def test_export_from_selected_external_checkpoint(tmp_path):
    import torch
    from models.builtin_models import build_builtin_model, make_builtin_checkpoint

    classes = ["background", "crack"]
    source = tmp_path / "선택한 학습 결과.pth"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = build_builtin_model("unet_lite", 2, 1).eval()
    torch.save(make_builtin_checkpoint("unet_lite", model, num_classes=2, input_size=32,
                                       in_channels=1, class_names=classes), source)

    output = tmp_path / "검증된 배포.onnx"
    with connection(tmp_path / "state") as call:
        segmentation = call("project_create", {"name": "분할", "task": "segment",
                            "path": str(tmp_path / "segment"), "class_names": classes})["project"]
        path = Path(segmentation["filepath"])
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored["model"]["model_id"] = "sam2_hiera_tiny"
        path.write_text(json.dumps(stored), encoding="utf-8")
        assert not stored["runs"]
        request = {"kind": "export", "project_path": str(path), "weights": str(source),
                   "selected_checkpoint": True, "output": str(output), "threads": 1}
        job = call("start", request)
        result, _ = wait_for_job(call, job["id"])
        assert result["job"]["status"] == "completed", (result["job"], result["console"])
        manifest = output.with_suffix(".json")
        published = (output.read_bytes(), manifest.read_bytes())
        assert json.loads(published[1])["task"] == "segment"

        classification = call("project_create", {"name": "분류", "task": "classify",
                              "path": str(tmp_path / "classify"), "class_names": ["OK", "NG"]})["project"]
        job = call("start", {**request, "project_path": classification["filepath"]})
        result, _ = wait_for_job(call, job["id"])
        assert result["job"]["status"] == "failed"
        assert "체크포인트 태스크(segment)와 열린 프로젝트 태스크(classify)가 다릅니다." in result["job"]["error"]
        assert (output.read_bytes(), manifest.read_bytes()) == published


def test_project_copy_preserves_independent_data_and_saved_history(tmp_path):
    from core.project import ProjectManager, RunRecord
    from tests.test_wpf_inference_comparison import FIRST, SECOND, archive, image, project

    value = project(tmp_path, "classify", ["양품", "흠집"])
    source = Path(value._active_filepath)
    original = image(Path(value.data.test_dir) / "양품" / "부품.png")
    weights = source.parent / "runs" / "best.pt"
    weights.write_bytes(b"checkpoint fixture")
    weights.with_name("best_result.csv").write_text("accuracy\n1.0\n", encoding="utf-8")
    value.runs.append(RunRecord(run_id="001", checkpoint_path=str(weights), best_epoch=1, best_metric=1.0))
    ProjectManager.save(value)
    # A legacy project records absolute paths. Loading its copy must rebase them too.
    legacy = json.loads(source.read_text(encoding="utf-8"))
    legacy.update(schema_version=1, project_dir=str(source.parent))
    legacy["data"]["root"] = value.data.root
    legacy["runs"][0]["checkpoint_path"] = str(weights)
    source.write_text(json.dumps(legacy), encoding="utf-8")
    row = {"source_class": "양품", "details": {"class_names": ["양품", "흠집"], "probabilities": [1., 0.]}}
    archive(value, FIRST, [original], [row])
    archive(value, SECOND, [original], [row])
    untouched = {path: path.read_bytes() for path in source.parent.rglob("*") if path.is_file()}

    with connection(tmp_path / "state") as call:
        opened = call("project_open", {"path": str(source)})
        target = tmp_path / "새 위치"
        request = {"kind": "project_copy", "project_path": str(source), "destination": str(target),
                   "project_digest": opened["project_digest"]}
        job = call("start", request)
        copied, _ = wait_for_job(call, job["id"])
        assert copied["job"]["status"] == "completed", (copied["job"], copied["console"])
        path = copied["job"]["output"]["project_path"]
        assert Path(path) == target / source.name
        opened_copy = call("project_open", {"path": path})["project"]
        assert Path(opened_copy["data"]["root"]) == target / "data"
        assert Path(opened_copy["runs"][0]["checkpoint_path"]) == target / "runs" / "best.pt"
        history = call("training_history", {"project_path": path})
        assert Path(history["runs"][0]["best_csv"]) == target / "runs" / "best_result.csv"
        assert call("inference_compare", {"project_path": path, "run_ids": [FIRST, SECOND]})["ground_truth_count"] == 1
        picked = call("inference_image", {"project_path": path, "run_id": FIRST, "index": 0, "saved": True})
        assert Path(picked["path"]) == target / original.relative_to(source.parent)
        (target / original.relative_to(source.parent)).write_bytes(b"copy was edited")
        for destination, error in [(target, "이미 있습니다"), (source.parent / "nested", "원본 폴더 안")]:
            job = call("start", {**request, "destination": str(destination)})
            refused, _ = wait_for_job(call, job["id"])
            assert refused["job"]["status"] == "failed" and error in refused["job"]["error"]
    assert not list(tmp_path.glob(".deepstudio-copy-*"))
    assert all(path.read_bytes() == data for path, data in untouched.items())


def test_project_copy_rebases_diffusion_images_labels_and_publication_history(tmp_path):
    from core.project import ProjectManager
    from gen.diffgen.generate import save_batch
    from gen.diffgen.publish import load_batch, publish
    from gen.diffgen.workspace import Workspace, read_image
    from tests.test_wpf_inference_comparison import image, project

    original = project(tmp_path, "segment", ["background", "크랙"])
    local = image(Path(original.data.train_dir) / "트레이.png")
    external = image(tmp_path / "외부 참조.png")
    workspace = Workspace.for_project(original)
    workspace.add_class("크랙")
    workspace.add_images([local, external])
    label = np.zeros((6, 8), np.uint8)
    label[1:4, 3:5] = 1
    workspace.save_label(workspace.images[0]["id"], label)
    folder = save_batch(workspace.root, {"classes": workspace.classes, "image_classes": []},
                        [{"image": read_image(local), "label": label, "source": str(local), "mode": "defect"}])
    ids = [load_batch(folder)["items"][0]["id"]]
    publish(folder, original, ids, split="train")

    with connection(tmp_path / "state") as call:
        source = original._active_filepath
        opened = call("project_open", {"path": source})
        dest = tmp_path / "복사본"
        job = call("start", {"kind": "project_copy", "project_path": source, "destination": str(dest),
                             "project_digest": opened["project_digest"]})
        view, _ = wait_for_job(call, job["id"])
        assert view["job"]["status"] == "completed", view["job"]
        copied = ProjectManager.load(view["job"]["output"]["project_path"])

    Path(original.project_dir).rename(tmp_path / "원본 이동")
    restored = Workspace.for_project(copied)
    copied_image = Path(copied.data.train_dir) / local.name
    assert [Path(row["path"]) for row in restored.images] == [copied_image, external]
    assert read_image(restored.images[0]["path"]).shape[:2] == label.shape
    np.testing.assert_array_equal(restored.read_label(restored.images[0]), label)
    assert restored.add_images([copied_image, external]) == 0
    restored.save_label(restored.images[0]["id"], label)
    assert list((restored.root / "labels").glob("*.png")) == [restored.label_path(restored.images[0])]
    copied_batch = restored.root / "batches" / folder.name
    assert Path(load_batch(copied_batch)["items"][0]["source"]) == copied_image
    with pytest.raises(ValueError, match="이미 이 프로젝트에 추가"):
        publish(copied_batch, copied, ids, split="val")
