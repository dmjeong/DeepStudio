import base64
from contextlib import closing
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core.project import ProjectManager
from model_runtime.worker_protocol import request_frame
from studio_bridge.bridge import StudioBridge
from studio_bridge.inference import archive_inference
from studio_bridge.inference_compare import compare_archived
from webapp.storage import digest, read_json, write_json


FIRST, SECOND = "a" * 32, "b" * 32


def project(root, task, names):
    value = ProjectManager.create_new("모델 비교", task, str(root / "프로젝트"), names)
    ProjectManager.save(value)
    return value


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), "gray").save(path)
    return path


def archive(project, key, inputs, rows, *, crop=None, captured=None, model_size=224):
    work = Path(project.project_dir).parent / key
    results = work / "results"
    results.mkdir(parents=True)
    job = {"kind": "infer", "status": "completed", "id": key, "finished_at": "2026-12-08T09:30:00",
           "output": {"completed": len(rows), "total": len(inputs)}}
    write_json(work / "request.json", {"payload": {"project": {"filepath": project._active_filepath}}})
    write_json(work / "input_manifest.json", {
        "weights": str(work / "테스트 모델.onnx"), "weights_sha256": key + key,
        "project_path": project._active_filepath,
        "input_region": {"mode": "model", "center_crop": crop, "model_input_size": [model_size, model_size]},
        "images": [{"path": str(path), "sha256": digest(path)} for path in inputs],
    })
    for index, (path, row) in enumerate(zip(inputs, rows)):
        write_json(results / f"{index}.json", {"index": index, "status": "ok", "task": project.task,
                    "image_path": str(path), "inference_sec": .010 * (index + 1), "elapsed_sec": .020 * (index + 1), **row})
        if captured and index in captured:
            np.savez(results / f"{index}.npz", labels=captured[index])
    return Path(archive_inference(project, job, work)["path"])


def test_review_detail_uses_cached_source_pixels_for_both_views_and_truth(tmp_path):
    value = project(tmp_path, "segment", ["흠집"])
    path = image(Path(value.data.test_dir) / "표본.png")
    evaluation = {"class_names": ["bg", "흠집"], "crop_box": [1510, 50, 1530, 60]}
    saved = archive(value, FIRST, [path], [{"details": {"segmentation_evaluation": evaluation}}])
    cache = saved / "results/0.npz"
    rgb = np.zeros((130, 2501, 3), np.uint8)
    rgb[:, ::2, 0] = 255
    overlay = rgb.copy()
    overlay[53, 1516] = (10, 100, 200)
    truth = np.zeros((10, 20), np.uint8)
    truth[2:8, 4:10] = 1
    np.savez(cache, original=rgb, preview=overlay, ground_truth=truth)
    before = digest(cache)
    query = {"project_path": value._active_filepath, "run_id": FIRST, "index": 0, "saved": True}

    def pixels(reply, key):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(reply[key]))))

    with closing(StudioBridge(tmp_path / "jobs")) as bridge:
        overview = bridge.inference_image(query)
        assert (overview["source_width"], overview["source_height"]) == (2501, 130)
        assert pixels(overview, "original_png").shape[1] == 1200
        fast = bridge.inference_image(dict(query, fast_preview=True))
        for name in ("original", "result", "ground_truth"):
            shape = (fast["preview_height"], fast["preview_width"], 3)
            raw = np.frombuffer(base64.b64decode(fast[name + "_rgb"]), np.uint8).reshape(shape)
            assert np.array_equal(raw, pixels(overview, name + "_png"))
        assert fast["evaluation"] == overview["evaluation"]
        full = bridge.inference_image(dict(query, size=4096))
        box = [1516, 53, 1532, 64]
        piece = bridge.inference_image(dict(query, size=4096, detail_box=box))
        assert piece["detail_box"] == box
        assert bridge.inference_image(dict(query, size=4096, detail_box=box, fast_preview=True)) == piece
        # The saved image is independent of the current 8x6 file and the tag
        # crosses the viewport edge. No new false border should be painted there.
        assert np.array_equal(pixels(piece, "original_png"), rgb[53:64, 1516:1532])
        assert np.array_equal(pixels(piece, "result_png"), overlay[53:64, 1516:1532])
        assert np.array_equal(pixels(piece, "ground_truth_png"), pixels(full, "ground_truth_png")[53:64, 1516:1532])
        assert not np.array_equal(pixels(piece, "ground_truth_png"), pixels(piece, "original_png"))
        for bad in ([0, 0, 2502, 130], [1, 0, 1, 1], [0, -1, 1, 1], [0, False, 1, 1], "0,0,1,1", [0, 0]):
            with pytest.raises(ValueError, match="확대 영역"):
                bridge.inference_image(dict(query, detail_box=bad))
        for bad in (True, 0, 4097, 2.5):
            with pytest.raises(ValueError, match="표시 크기"):
                bridge.inference_image(dict(query, size=bad))
    assert digest(cache) == before


def test_review_detail_bounds_square_output(tmp_path):
    from studio_bridge.inference import review_image

    write_json(tmp_path / "0.json", {"index": 0, "image_path": "synthetic.png"})
    np.savez(tmp_path / "0.npz", original=np.zeros((2050, 2050, 3), np.uint8))
    reply = review_image(tmp_path, 0, size=4096, detail_box=[0, 0, 2050, 2050])
    with Image.open(io.BytesIO(base64.b64decode(reply["original_png"]))) as image:
        assert image.size == (2048, 2048)
    assert reply["original_png"] == reply["result_png"]


def test_review_detail_preserves_region_and_cam_coordinates(tmp_path):
    from core.spatial_preview import segmentation_preview
    from studio_bridge.inference import review_image

    original = np.full((45, 1400, 3), 88, np.uint8)
    labels = np.zeros(original.shape[:2], np.uint8)
    labels[13:24, 1230:1260] = 1
    labels[19:21, 1270:1272] = 1
    details = {}
    preview, _ = segmentation_preview(labels, original, 2, labels=labels, details_out=details)
    np.savez(tmp_path / "0.npz", original=original, labels=labels, preview=preview,
             activation=np.linspace(0, 1, 200, dtype=np.float32).reshape(10, 20))
    write_json(tmp_path / "0.json", {"index": 0, "image_path": "inspection.png", "details": details,
                                     "heatmap": {"kind": "gradcam"}})

    def result(**opts):
        reply = review_image(tmp_path, 0, size=4096, **opts)
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(reply["result_png"]))))

    box = [1240, 16, 1280, 26]
    for options in ({"region_id": 0}, {"cam": True, "cam_low": .3, "cam_opacity": .8}, {"raw_mask": True}):
        assert np.array_equal(result(detail_box=box, **options), result(**options)[16:26, 1240:1280])
    assert not np.array_equal(result(detail_box=box, region_id=0), result(detail_box=box, raw_mask=True))
    np.savez(tmp_path / "0.npz", original=original, preview=preview[:, ::2])
    with pytest.raises(ValueError, match="확대 좌표"):
        result(detail_box=box)


def test_classification_requires_same_images_and_counts_only_shared_success_and_gt(tmp_path):
    value = project(tmp_path, "classify", ["양품", "흠집"])
    root = Path(value.data.test_dir)
    inputs = [image(root / "양품" / "normal.png"), image(root / "흠집" / "nick.png"), image(tmp_path / "external.png")]
    first = [{"source_class": label, "details": {"class_names": ["양품", "흠집"], "probabilities": probabilities}}
             for label, probabilities in [("양품", [1., 0.]), ("흠집", [0., 1.]), ("", [.5, .5])]]
    second = [{"source_class": label, "details": {"class_names": ["흠집", "양품"], "probabilities": probabilities}}
              for label, probabilities in [("양품", [0., 1.]), ("흠집", [1., 0.]), ("", [.5, .5])]]
    second[1]["status"] = "error"
    second[2]["inference_sec"] = None

    archive(value, FIRST, inputs, first)
    saved = archive(value, SECOND, inputs, second, model_size=384)
    result = compare_archived(value, [FIRST, SECOND])
    assert (result["total"], result["paired"], result["ground_truth_count"]) == (3, 2, 1)
    assert [row["successful"] for row in result["rows"]] == [3, 2]
    assert [row["metrics"]["accuracy"] for row in result["rows"]] == [1., 1.]
    assert [row["timed"] for row in result["rows"]] == [1, 1]
    with closing(StudioBridge(tmp_path / "jobs")) as bridge:
        frame = request_frame("archived-comparison", "inference_compare", payload=json.dumps({
            "project_path": value._active_filepath, "run_ids": [FIRST, SECOND],
        }).encode())
        rendered = bridge.dispatch(frame)
        assert rendered.header["status"] == "ok", rendered.header
        assert json.loads(rendered.payload)["rows"][0]["metrics"]["confusion_matrix"] == [[1, 0], [0, 0]]
    for row in result["rows"]:
        assert row["metrics"]["per_class"][1]["recall"] is None
    for update, detail in [
        (lambda manifest: manifest["images"].reverse(), "순서"),
        (lambda manifest: manifest["images"][0].update(sha256="c" * 64), "SHA-256"),
        (lambda manifest: manifest["input_region"].update(center_crop={"width": 6, "height": 4}), "판정 영역"),
    ]:
        path = saved / "input_manifest.json"
        original = read_json(path)
        altered = read_json(path)
        update(altered)
        write_json(path, altered)
        with pytest.raises(ValueError, match=detail):
            compare_archived(value, [FIRST, SECOND])
        write_json(path, original)


def test_segmentation_recalculates_with_current_gt_on_common_captured_original_pixels(tmp_path, monkeypatch):
    value = project(tmp_path, "segment", ["흠집"])
    inputs = [image(Path(value.data.test_dir) / name) for name in ["annotated.png", "unlabeled.png"]]
    masks = Path(value.data.root) / "masks" / "test"
    truth = np.zeros((6, 8), np.uint8)
    truth[2:4, 3:5] = 1
    truth[2, 2] = 255
    Image.fromarray(truth).save(masks / inputs[0].name)
    a = np.where(truth == 255, 1, truth).astype(np.uint8)
    b = np.zeros_like(a)
    rows = [{"details": {"class_names": value.data.class_names,
                          "segmentation_evaluation": {"status": "ok", "mIoU": .01}}} for _ in inputs]
    crop = {"width": 6, "height": 4}
    archive(value, FIRST, inputs, rows, crop=crop, captured={0: a, 1: a})
    saved = archive(value, SECOND, inputs, rows, crop=crop, captured={0: b, 1: b})
    opened = []
    open_image = Image.open

    def track_target(path, *args, **kwargs):
        if path == masks / inputs[0].name:
            opened.append(path)
        return open_image(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", track_target)
    output = compare_archived(value, [FIRST, SECOND])
    assert len(opened) == 1
    assert output["ground_truth_count"] == 1 and output["roi"] == crop
    assert output["rows"][0]["metrics"]["mIoU"] == 1.
    assert output["rows"][1]["metrics"]["mIoU"] < .5
    assert output["rows"][0]["metrics"]["total_pixels"] == 23
    (saved / "results" / "0.npz").unlink()
    output = compare_archived(value, [FIRST, SECOND])
    assert output["ground_truth_count"] == 0
    assert all(row["status"] == "unavailable" and row["metrics"] == {} for row in output["rows"])


def test_segmentation_pools_common_pixels_and_remaps_each_model_before_scoring(tmp_path):
    value = project(tmp_path, "segment", ["흠집"])
    inputs = [image(Path(value.data.test_dir) / name) for name in ("clear.png", "nick.png", "ignore.png")]
    masks = Path(value.data.root) / "masks" / "test"
    background = np.zeros((6, 8), np.uint8)
    ignored = np.full_like(background, 255)
    nick = ignored.copy()
    nick[:, 0] = 1
    for path, truth in zip(inputs, (background, nick, ignored)):
        Image.fromarray(truth).save(masks / path.name)
    names = value.data.class_names
    archive(value, FIRST, inputs, [{"details": {"class_names": names}}] * 3,
            captured={0: background, 1: background, 2: background})
    archive(value, SECOND, inputs, [{"details": {"class_names": names[::-1]}}] * 3,
            captured={0: 1 - background, 1: background, 2: background})

    result = compare_archived(value, [FIRST, SECOND])
    assert result["ground_truth_count"] == 2
    first, second = (row["metrics"] for row in result["rows"])
    assert first["gt_area"] == second["gt_area"] == [48, 6]
    assert first["pixel_accuracy"] == pytest.approx(48 / 54)
    assert first["foreground_miou"] == 0
    assert second["pixel_accuracy"] == second["foreground_miou"] == 1


def test_detection_treats_explicit_empty_label_as_background_but_excludes_unlabeled(tmp_path):
    value = project(tmp_path, "detect", ["흠집"])
    inputs = [image(Path(value.data.test_dir) / name) for name in ["positive.png", "negative.png", "unlabeled.png"]]
    root = Path(value.data.root) / "labels" / "test"
    (root / "positive.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (root / "negative.txt").write_text("")
    detection = {"class_id": 0, "confidence": .8, "bbox": [.25, .25, .75, .75]}
    first = [{"details": {"class_names": ["흠집"], "detections": boxes}} for boxes in [[detection], [], [detection]]]
    second = [{"details": {"class_names": ["흠집"], "detections": boxes}} for boxes in [[], [detection], []]]
    archive(value, FIRST, inputs, first)
    archive(value, SECOND, inputs, second)
    output = compare_archived(value, [FIRST, SECOND])
    assert output["ground_truth_count"] == 2
    assert output["rows"][0]["metrics"]["mAP_50"] > .98
    assert output["rows"][0]["metrics"]["precision"] == output["rows"][0]["metrics"]["recall"] == 1.
    assert output["rows"][1]["metrics"]["recall"] == 0.
    (root / "positive.txt").unlink()
    no_positives = compare_archived(value, [FIRST, SECOND])
    assert no_positives["ground_truth_count"] == 1
    assert [row["metrics"] for row in no_positives["rows"]] == [{"false_alarms": 0}, {"false_alarms": 1}]


def test_anomaly_uses_saved_operating_threshold_not_test_fitted_threshold(tmp_path):
    value = project(tmp_path, "anomaly", [])
    split = Path(value.data.test_dir)
    inputs = [image(split / "good" / "one.png"), image(split / "defect" / "two.png"), image(tmp_path / "unknown.png")]
    groups = ["good", "defect", ""]
    first = [{"source_class": label, "score": score, "threshold": 9.}
             for label, score in zip(groups, [1., 8., 4.])]
    second = [{"source_class": label, "score": score, "threshold": 3.}
              for label, score in zip(groups, [8., 5., 4.])]
    archive(value, FIRST, inputs, first)
    archive(value, SECOND, inputs, second)
    output = compare_archived(value, [FIRST, SECOND])
    assert output["ground_truth_count"] == 2
    assert [row["metrics"]["auroc"] for row in output["rows"]] == [1., 0.]
    assert [row["metrics"]["recall"] for row in output["rows"]] == [0., 1.]
    assert [row["metrics"]["false_alarms"] for row in output["rows"]] == [0, 1]


def test_review_checked_indices_are_applied_before_paging_with_stable_identity(tmp_path):
    from studio_bridge.inference import review
    from webapp.storage import write_json

    for index in range(126):
        write_json(tmp_path / f"{index}.json", {
            "index": index, "image_path": f"lot/{index:03}.png", "status": "ok", "task": "classify",
            "source_class": "bad" if index % 2 else "good", "details": {},
        })
    query = {"class_name": "bad", "limit": 60, "offset": 60, "sort": "filename", "descending": True}
    chosen = review(tmp_path, None, {**query, "matching_indices_only": True})["indices"]
    assert chosen == list(range(125, 0, -2))
    selected = dict(query, selected=chosen, selected_only=True, class_name="")
    page = review(tmp_path, None, selected)
    assert page["filtered_total"] == 63 and [r["index"] for r in page["results"]] == [5, 3, 1]
    assert review(tmp_path, None, dict(selected, selected=[]))["filtered_total"] == 0
    assert review(tmp_path, None, dict(selected, selected_only=False))["filtered_total"] == 126
    cleared = dict(selected, selected_only=False, selected=[], offset=0)
    empty = review(tmp_path, None, dict(cleared, search="missing-annotation-9bb7"))
    assert empty["filtered_total"] == 0 and empty["results"] == []
    restored = review(tmp_path, None, dict(cleared, search=""))
    assert restored["filtered_total"] == 126 and restored["results"][0]["index"] == 125
    import pytest
    for bad in ({"selected": [True]}, {"selected": [-1]}, {"selected_only": "true"}, {"selected": "1"}):
        with pytest.raises(ValueError):
            review(tmp_path, None, bad)


def test_reload_original_order_across_pages_and_filtered_archived_results(tmp_path):
    value = project(tmp_path, "classify", ["OK", "NG"])
    paths = [image(Path(value.data.test_dir) / f"{i:03d}.png") for i in reversed(range(126))]
    rows = [{"details": {}, "source_class": "OK"} for _ in paths]
    archive(value, FIRST, paths, rows)
    with closing(StudioBridge(tmp_path / "bridge")) as bridge:
        query = dict(project_path=value._active_filepath, run_id=FIRST, saved=True,
                     limit=1, search="085", sort="filename")
        assert "inputs" not in bridge.inference_results(query)
        page = bridge.inference_results(dict(query, include_inputs=True))
        assert [r["index"] for r in page["results"]] == [40]
        assert page["inputs"] == [{"path": str(path), "sha256": digest(path)} for path in paths]


def test_worker_checks_all_reused_files_without_second_digest(tmp_path, monkeypatch):
    from webapp import worker

    inputs = [image(tmp_path / f"image{i}.png") for i in range(3)]
    files = [str(path) for path in inputs]
    hashes = [digest(path) for path in inputs]
    calls = []
    monkeypatch.setattr(worker, "digest", lambda path: calls.append(path) or digest(path))
    payload = {"images": files, "expected_image_hashes": hashes}
    assert [item["path"] for item in worker._inference_inputs(payload)] == files
    assert calls == files
    inputs[1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="원본이 변경"):
        worker._inference_inputs(payload)
    assert worker._inference_inputs({"images": files, "expected_image_hashes": [hashes[0], None, hashes[2]]})
    with pytest.raises(ValueError, match="개수"):
        worker._inference_inputs(dict(payload, expected_image_hashes=[None]))
    inputs[1].unlink()
    with pytest.raises(ValueError, match="원본 이미지를 읽을 수 없습니다"):
        worker._inference_inputs(payload)


def test_fast_overview_reuses_unannotated_original_and_handles_flat_background(tmp_path):
    from studio_bridge.inference import review_image

    write_json(tmp_path / "0.json", {"index": 0, "image_path": "file.png"})
    a = np.random.default_rng(42).integers(0, 256, size=(302, 321, 3), dtype=np.uint8)
    np.savez(tmp_path / "0.npz", original=a)
    reply = review_image(tmp_path, 0, fast_preview=True)
    assert reply["result_is_original"] and "result_rgb" not in reply
    assert base64.b64decode(reply["original_rgb"]) == a.tobytes()
    assert reply["ground_truth_png"] is None
    a[:] = (12, 21, 55)
    np.savez(tmp_path / "0.npz", original=a)
    reply = review_image(tmp_path, 0, fast_preview=True)
    assert reply["result_png"] == reply["original_png"]
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(reply["result_png"])))), a)


def test_multiple_findings_use_saved_class_names_and_original_pixel_coordinates(tmp_path):
    from studio_bridge.inference import review, review_image

    names = ["깨짐", "FM"]
    boxes = [
        {"bbox": [.1, .2, .4, .6], "class_id": 1, "confidence": .42},
        {"bbox": [.3, .1, .7, .9], "class_id": 0, "confidence": .95,
         "corners": [[.3, .5], [.5, .1], [.7, .5], [.5, .9]]},
        {"bbox": [.1, .3, .4, .6], "class_id": 1},
    ]
    np.savez(tmp_path / "0.npz", original=np.zeros((100, 200, 3), np.uint8))
    row = {"index": 0, "status": "ok", "task": "detect", "image_path": "test.png",
           "details": {"detections": boxes, "class_names": names}}
    write_json(tmp_path / "0.json", row)
    info = review_image(tmp_path, 0, size=50, fast_preview=True)["findings"]
    assert info["mode"] == "box" and len(info["items"]) == 3
    first, second, last = info["items"]
    assert first["outline"] == [60, 50, 100, 10, 140, 50, 100, 90]
    assert first["name"] == "깨짐" and first["score"] == .95
    assert second["outline"] == [20, 20, 80, 20, 80, 60, 20, 60]
    assert last["score"] is None and last["name"] == "FM"
    assert review(tmp_path, None, {})["results"][0]["finding_summary"] == "3개  ·  FM 2  깨짐 1"
    row.update(task="classify", details={"class_names": names, "probabilities": [.09, .91]})
    write_json(tmp_path / "0.json", row)
    info = review_image(tmp_path, 0, fast_preview=True)["findings"]
    assert info["mode"] == "classes" and info["items"][0]["name"] == "FM"
    assert all(item["outline"] == [] for item in info["items"])
    row.update(task="anomaly", details={})
    write_json(tmp_path / "0.json", row)
    assert review_image(tmp_path, 0, fast_preview=True)["findings"]["items"] == []
