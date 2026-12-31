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


def test_segmentation_class_filter_uses_mask_pixels_before_paging(tmp_path):
    from studio_bridge.inference import review
    from webapp.storage import read_json, write_json

    names = ["background", "흠집", "큰 흠집"]
    for index, areas in enumerate(([10, 0, 2], [8, 3, 1], [0, 12, 0], None)):
        evaluation = ({"status": "ok", "class_names": names, "gt_area": areas}
                      if areas is not None else {"status": "unavailable"})
        write_json(tmp_path / f"{index}.json", {
            "index": index, "image_path": f"lot/{index}.png", "status": "ok", "task": "segment",
            "source_class": "", "details": {"class_names": names, "segmentation_evaluation": evaluation},
        })

    page = review(tmp_path, None, {"class_name": "흠집", "limit": 1})
    assert page["filtered_total"] == 2
    assert page["results"][0]["index"] == 1
    assert page["results"][0]["source_class"] == "background, 흠집, 큰 흠집"
    assert review(tmp_path, None, {"class_name": "흠집", "offset": 1})["results"][0]["index"] == 2
    unknown = review(tmp_path, None, {"class_name": "__unknown__"})
    assert [row["index"] for row in unknown["results"]] == [3]
    assert read_json(tmp_path / "1.json")["source_class"] == ""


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


def test_rejudged_segmentation_preview_matches_table_without_losing_raw_mask(tmp_path):
    import base64
    import io
    import numpy as np
    from core.segment_defects import analyze_segmentation
    from core.spatial_preview import segmentation_preview
    from studio_bridge.inference import review, review_image
    from webapp.storage import write_json

    original = np.full((100, 120, 3), 80, np.uint8)
    labels = np.zeros(original.shape[:2], np.uint8)
    labels[8:11, 9:12] = 1
    labels[74:80, 85:90] = 1
    probabilities = np.zeros((2, *labels.shape), np.float32)
    probabilities[1, labels == 1] = .8
    details = analyze_segmentation(labels, probabilities, class_names=["background", "crack"])
    preview, _ = segmentation_preview(labels, original, 2, labels=labels, details_out=details)
    np.savez(tmp_path / "0.npz", preview=preview, original=original, labels=labels)
    write_json(tmp_path / "0.json", {"index": 0, "task": "segment", "status": "ok",
                                    "image_path": "line.png", "details": details})
    rules = {"min_area": 10, "min_score": .5}
    assert review(tmp_path, None, {"segment_rules": rules})["results"][0]["decision"] == "NG"
    result = review_image(tmp_path, 0, segment_rules=rules)
    assert result["filtered"] and [d["area"] for d in result["defects"]] == [30]
    page = review(tmp_path, None, {"segment_rules": rules})
    assert page["results"][0]["finding_summary"] == "1개  ·  crack 1"
    judged = review_image(tmp_path, 0, segment_rules=rules, fast_preview=True)["findings"]
    assert judged["mode"] == "judged" and judged["items"] == [
        dict(name="crack", area=30, score=.8, outline=[85, 74, 90, 74, 90, 80, 85, 80])]
    unfiltered = review_image(tmp_path, 0, segment_rules=rules, raw_mask=True, fast_preview=True)["findings"]
    assert unfiltered["mode"] == "raw" and [d["area"] for d in unfiltered["items"]] == [30, 9]
    selected = review_image(tmp_path, 0, segment_rules=rules, region_id=0, fast_preview=True)["findings"]
    assert selected["mode"] == "region" and selected["items"][0]["score"] is None
    assert selected["items"][0]["area"] == details["segmentation_regions"][0]["area_px"]
    with Image.open(io.BytesIO(base64.b64decode(result["result_png"]))) as displayed:
        changed = np.any(np.asarray(displayed) != original, axis=2)
        assert not changed[:35].any() and changed[70:84].any()
    rules["min_score"] = .9
    assert review(tmp_path, None, {"segment_rules": rules})["results"][0]["decision"] == "OK"
    result = review_image(tmp_path, 0, segment_rules=rules)
    assert result["defects"] == [] and result["result_png"] == result["original_png"]
    raw = review_image(tmp_path, 0, segment_rules=rules, raw_mask=True)
    assert raw["result_png"] == review_image(tmp_path, 0)["result_png"] != raw["original_png"]
    assert review_image(tmp_path, 0, segment_rules=rules, region_id=0)["result_png"] != raw["result_png"]


@pytest.mark.parametrize("suffix", [".pt", ".pth"])
def test_checkpoint_review_uses_project_masks_and_restores_saved_rules_unless_edited(tmp_path, suffix):
    from contextlib import closing
    from core.project import ProjectManager
    from core.segment_defects import save_model_rules, segment_split_dirs, truth_mask_path
    from studio_bridge.bridge import StudioBridge

    project = ProjectManager.create_new("판정", "segment", str(tmp_path / "project"), ["흠집"])
    path = ProjectManager.save(project)
    image = Path(project.data.val_dir) / "part.png"
    mask = Path(project.data.root) / "masks/val/part.tiff"
    Image.new("L", (12, 8), 70).save(image)
    Image.new("L", (12, 8), 1).save(mask)
    model = tmp_path / ("best" + suffix)
    rules = {"min_area": 5, "min_score": .2, "per_class": {"흠집": {"min_area": 7, "min_score": .6}}}
    save_model_rules(model, rules)
    with closing(StudioBridge(tmp_path / "state")) as bridge:
        request = {"project_path": path, "weights": str(model), "images": [str(image)],
                   "segment_review": {"capture_masks": True, "split_dirs": []}}
        review = bridge._prepare("infer", request)["segment_review"]
        assert review == {**rules, "capture_masks": True, "split_dirs": segment_split_dirs(project)}
        assert Path(truth_mask_path(image, review["split_dirs"])).resolve() == mask.resolve()
        request["segment_review"] = {"capture_masks": True, "min_area": 2, "min_score": .1}
        assert bridge._prepare("infer", request)["segment_review"] == {
            **request["segment_review"], "split_dirs": segment_split_dirs(project)}


@pytest.mark.parametrize("saved", [False, True])
def test_zero_alarm_uses_only_confirmed_normals_and_matched_truth_across_full_run(tmp_path, saved):
    from core.project import ProjectManager
    from studio_bridge.inference import archive_root
    from tests.test_studio_bridge import RemoteError
    from webapp.storage import write_json

    project = ProjectManager.create_new("검사", "segment", str(tmp_path / "project"), ["흠집", "이물"])
    path = ProjectManager.save(project)
    state, key = tmp_path / "state", "a" * 32
    root = (archive_root(project) if saved else state / "jobs") / key
    write_json(root / "input_manifest.json", {"weights": str(tmp_path / "checkpoint.pt")})
    write_json(root / "job.json", {"kind": "infer", "project_path": path, "id": key,
                                  "created_at": "2026-12-12", "status": "completed"})
    base = {"min_area": 3, "min_score": .1, "per_class": {"이물": {"min_area": 5, "min_score": .3}}}

    def record(index, score, **extra):
        details = {"class_names": project.data.class_names, "defect_rules": base,
                   "defects": [{"id": 0, "class_name": "흠집", "area": 8, "score": score, "truth": []}],
                   **extra}
        write_json(root / "results" / f"{index}.json", {"index": index, "task": "segment", "status": "ok",
                   "image_path": f"{index}.png", "details": details})

    record(1, .999, ground_truth_note="마스크 크기 오류")
    record(2, .999, segmentation_evaluation={"status": "ok", "sources": ["old-mask.png"]})
    query = {"project_path": path, "run_id": key, "saved": saved}
    with connection(state) as call:
        assert "inference_zero_alarm" in call("hello")["commands"]
        with pytest.raises(RemoteError, match="비교 가능한 분할"):
            call("inference_zero_alarm", {**query, "unlabeled_are_normal": True})
        record(0, .6)
        with pytest.raises(RemoteError, match="정답 마스크"):
            call("inference_zero_alarm", query)
        with pytest.raises(RemoteError, match="true"):
            call("inference_zero_alarm", {**query, "unlabeled_are_normal": "false"})
        proposed = call("inference_zero_alarm", {**query, "unlabeled_are_normal": True})
        assert proposed["class_names"] == ["흠집", "이물"]
        assert proposed["rules"] == {**base, "per_class": {
            **base["per_class"], "흠집": {"min_area": 3, "min_score": .62}}}
        assert "정상 이미지 1장" in proposed["summary"] and "2장은 제외" in proposed["summary"]
        assert "95% 신뢰 상한" in proposed["summary"] and "정상 이미지가 적습니다" in proposed["summary"]
        page = call("inference_results", {**query, "limit": 1, "segment_rules": proposed["rules"]})
        assert page["result_model"] == str(tmp_path / "checkpoint.pt")
        assert page["segment_rules"] == proposed["rules"] and page["segment_classes"] == proposed["class_names"]
        assert page["results"][0]["decision"] == "OK"
        assert call("inference_results", query)["results"][0]["decision"] == "NG"
        record(3, .5, ground_truth={"defects": []})
        record(4, .9, ground_truth={"defects": [{"class_name": "흠집", "predicted": [0]}]},
               defects=[{"id": 0, "class_name": "흠집", "area": 12, "score": .9, "truth": [0]}])
        edited = {"min_area": 1, "min_score": .2, "per_class": {}}
        labeled = call("inference_zero_alarm", {**query, "segment_rules": edited, "limit": 1})
        assert labeled["rules"] == {**edited, "per_class": {"흠집": {"min_area": 1, "min_score": .52}}}
        assert "라벨 이미지 2장" in labeled["summary"] and "검출 1 → 1개" in labeled["summary"]
        with pytest.raises(RemoteError, match="최소 면적"):
            call("inference_zero_alarm", {**query, "segment_rules": {"min_area": 0}})
        if not saved:
            other = ProjectManager.create_new("다른 프로젝트", "segment", str(tmp_path / "other"), ["흠집"])
            with pytest.raises(RemoteError, match="다른 프로젝트"):
                call("inference_zero_alarm", {**query, "project_path": ProjectManager.save(other)})


def test_generation_rejects_stale_class_selection_after_same_path_edit(tmp_path):
    from tests.test_studio_bridge import RemoteError
    with connection(tmp_path / "state") as request:
        opened = request("project_create", {"name": "재열기", "task": "segment",
                         "path": str(tmp_path / "프로젝트"), "class_names": ["이물"]})
        original = {"project_path": opened["project"]["filepath"], "project_digest": opened["project_digest"]}
        assert request("generation_info", original)["classes"] == [[1, "이물"]]
        edited = request("dataset_class_add", {**original, "class_name": "트레이 파손"})
        current = {**original, "project_digest": edited["project_digest"]}
        for action, params in (
            ("generation_info", {}),
            ("generation_info", {"batch_id": "a" * 32}),
            ("start", {"kind": "project_generation", "operation": "generate",
                       "rules": [{"class_id": 1, "method": "scratch", "count": 1}]}),
            ("start", {"kind": "project_generation", "operation": "publish", "batch_id": "a" * 32}),
        ):
            with pytest.raises(RemoteError) as error:
                request(action, {**original, **params})
            assert error.value.code == "project_conflict"
        assert request("generation_info", current)["classes"] == [[1, "이물"], [2, "트레이 파손"]]
