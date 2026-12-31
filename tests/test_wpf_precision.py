import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from export import precision_job
from tests.test_export_ramp import tiny_seg
from tests.test_studio_bridge import connection, wait_for_job


class Context:
    def __init__(self, directory):
        self.directory = directory
        self.events = []
        self.stopped = False

    def emit(self, event, args):
        self.events.append((event, args))

    def cancelled(self):
        return self.stopped


def _request(tmp_path):
    model = tmp_path / "내보낸 모델"
    model.mkdir()
    manifest = model / "검사.json"
    images = tmp_path / "시험 영상"
    images.mkdir()
    manifest.write_text("{}", encoding="utf-8")
    return {"fp32_path": str(manifest), "image_dir": str(images)}


def _run_worker(state, options):
    with connection(state) as call:
        assert "precision_benchmark" in call("hello")["operations"]
        job = call("start", dict(options, kind="precision_benchmark"))
        view, events = wait_for_job(call, job["id"])
    result = view["job"]
    assert result["status"] == "completed", (result, view["console"])
    output = result["output"]
    assert output["rows"] == [event["args"][0] for event in events if event["event"] == "precision_row"]
    assert [event["args"][0] for event in events if event["event"] == "precision_report"] == [output["report_path"]]
    assert not list((state / "jobs" / job["id"]).glob("precision-*"))
    return output


@pytest.mark.parametrize("backends", [("onnxruntime",), ("onnxruntime", "openvino")])
def test_fp32_and_fp16_run_as_worker_and_write_report(tmp_path, backends):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    if "openvino" in backends:
        ov = pytest.importorskip("openvino")
        if "CPU" not in ov.Core().available_devices:
            pytest.skip("OpenVINO CPU plugin unavailable")
    request = _request(tmp_path)
    manifest = Path(request["fp32_path"])
    shape = [1, 1, 8, 8]
    weights = numpy_helper.from_array(np.array([.15, -.40], dtype=np.float32).reshape((2, 1, 1, 1)), "w")
    nodes = [
        helper.make_node("Conv", ["image", "w"], ["hidden"]),
        helper.make_node("GlobalAveragePool", ["hidden"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "fixture", [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])], [weights],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, manifest.with_suffix(".onnx"))
    manifest.write_text(json.dumps({
        "task": "classify", "backend": "custom", "cpp_supported": True,
        "model_path": manifest.with_suffix(".onnx").name, "input_name": "image", "output_names": ["logits"],
        "input_width": 8, "input_height": 8, "input_channels": 1, "num_classes": 2,
        "class_names": ["양품", "결함"], "normalize_mean": [0.0], "normalize_std": [1.0],
        "preprocessing": {}, "export": {"precision": "float32"},
    }, ensure_ascii=False), encoding="utf-8")
    normal = Path(request["image_dir"]) / "양품"
    normal.mkdir()
    Image.new("L", (12, 10), color=161).save(normal / "판정.png")
    state = tmp_path / "작업 상태"
    output = _run_worker(state, dict(request, run_fp16=True, thread_counts=[1, 1], backends=backends,
                                     warmup=1, repeats=2, image_count=1, stage_timeout=45))
    assert output["passed_count"] == len(backends) * 2 and output["failed_count"] == 0
    assert [(row["precision"], row["backend"]) for row in output["rows"]] == [
        (precision, backend) for precision in ("FP32", "FP16") for backend in backends
    ]
    for row in output["rows"]:
        assert row["status"] == "완료", row
        assert row["task"] == "classify" and row["accuracy"] == 1.0
        assert row["samples"] == 2 and row["threads"] == 1
        assert row["p50_ms"] > 0 and row["model_p50_ms"] > 0
    assert all(row["top1_changes"] == 0 for row in output["rows"])
    report = Path(output["report_path"])
    assert report.parent == manifest.parent
    page = report.read_text(encoding="utf-8")
    assert "ONNX Runtime" in page and "FP32" in page and "FP16" in page and "측정 완료" in page


def test_int8_does_not_infer_shapes_next_to_the_korean_source(tiny_seg, monkeypatch):
    import onnx
    from export.quantize_onnx import quantize_segment

    root = tiny_seg.parent / "크랙 검사"
    root.mkdir()
    manifest = tiny_seg.rename(root / tiny_seg.name)
    model = (tiny_seg.parent / "model.onnx").rename(root / "model.onnx")
    original = model.read_bytes()
    existing = root / "model-inferred.onnx"
    existing.write_bytes(b"unrelated")
    infer = onnx.shape_inference.infer_shapes_path

    def native_shape_inference(source, target, *args, **kwargs):
        # Reproduce a native Windows build unable to create an inferred
        # graph in the project folder, even on a UTF-8 development host.
        if root in Path(source).parents or root in Path(target).parents:
            raise FileNotFoundError(target)
        return infer(source, target, *args, **kwargs)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", native_shape_inference)
    out = quantize_segment(manifest, tiny_seg.parent / "training", count=1,
                           output_json=root / "첫 저장" / "변환.json")
    graph = onnx.load(out.with_suffix(".onnx"))
    assert any(node.op_type == "QuantizeLinear" for node in graph.graph.node)
    assert existing.read_bytes() == b"unrelated" and model.read_bytes() == original


def test_int8_and_generated_ramp_share_calibration_and_report_segmentation_iou(tiny_seg):
    root = tiny_seg.parent
    folder = root / "분할 프로젝트"
    folder.mkdir()
    (root / "model.onnx").rename(folder / "model.onnx")
    tiny_seg = tiny_seg.rename(folder / tiny_seg.name)
    output = _run_worker(root / "작업 상태", {
        "fp32_path": str(tiny_seg), "image_dir": str(root / "testing"),
        "mask_dir": str(root / "masks"), "calibration_dir": str(root / "training"),
        "run_int8": True, "run_ramp": True, "thread_counts": [1], "image_count": 2,
        "warmup": 0, "repeats": 1, "stage_timeout": 45,
    })
    errors = [f"{row['precision']} {row['status']} {row.get('detail')}" for row in output["rows"]
              if row["status"] != "완료"]
    assert not errors, "\n".join(errors)
    assert output["passed_count"] == 3 and output["failed_count"] == 0
    fp32, int8, ramp = output["rows"]
    assert [row["precision"] for row in (fp32, int8, ramp)] == ["FP32", "INT8", "RAMP"]
    assert all(row["gt_images"] == 2 and "crack" in row["class_iou"] for row in (fp32, int8, ramp))
    assert all(row["p50_ms"] > 0 and row["model_p50_ms"] > 0 for row in (fp32, int8, ramp))
    assert int8["calibration"]["range_sha256"] == ramp["calibration"]["range_sha256"]
    path = Path(output["report_path"])
    assert path.parent == folder
    assert "INT8·RAMP 동일 모델·보정 범위" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_or_cancelled_comparison_still_keeps_evidence(tmp_path, monkeypatch, cancelled):
    request = _request(tmp_path)
    state = tmp_path / "한글 작업 기록"
    state.mkdir()
    context = Context(state)
    workspaces = []

    def stop_after_first(options, workspace, *, log, on_row, cancelled):
        assert options["thread_counts"] == (4,)
        assert Path(workspace).is_dir()
        workspaces.append(Path(workspace))
        log("워밍업")
        on_row({"backend": "onnxruntime", "precision": "FP32", "threads": 4,
                "status": "시간 초과", "detail": "워밍업 1/2 · 시험.png"})
        if context.stopped:
            assert cancelled()

    context.stopped = cancelled
    monkeypatch.setattr(precision_job, "run_desktop_benchmark", stop_after_first)
    result = precision_job.precision_benchmark(context, request)
    assert len(workspaces) == 1 and state not in workspaces[0].parents
    assert not workspaces[0].exists()
    assert result["status"] == ("cancelled" if cancelled else "failed")
    assert result["output"]["failed_count"] == 1
    path = Path(result["output"]["report_path"])
    text = path.read_text(encoding="utf-8")
    assert ("측정 중단" if cancelled else "완료된 FP32 측정이 없습니다") in text
    assert "워밍업 1/2 · 시험.png" in text


@pytest.mark.parametrize("invalid", [
    {"thread_counts": [True]},
    {"backends": ["cuda"]},
    {"warmup": -1},
    {"run_fp16": "true"},
    {"run_ramp": True},
    {"fp32_path": "relative.json"},
])
def test_precision_job_validates_inputs(tmp_path, invalid):
    with pytest.raises(ValueError):
        precision_job.precision_benchmark(Context(tmp_path), dict(_request(tmp_path), **invalid))


def test_deployed_segmentation_keeps_saved_rules_and_absolute_defect_scores():
    from core.segment_defects import judge
    from export.precision_benchmark import _mask

    logits = np.array([[[3., 3.], [3., 3.]], [[0., 7.], [0., 0.]]], dtype=np.float32)
    cfg = {"num_classes": 2, "class_names": ["background", "crack"],
           "postprocessing": {"defect_rules": {"min_area": 5, "min_score": .90, "classes": []}}}
    benchmark_mask, benchmark_ng = _mask(logits, cfg, (4, 4))
    preview_mask, details = _mask(logits, cfg, (4, 4), defect_offset=(17, 12))
    np.testing.assert_array_equal(benchmark_mask, preview_mask)
    assert benchmark_ng is False and judge(details)["decision"] == "OK"
    defect, = details["defects"]
    assert (defect["class_name"], defect["x"], defect["y"], defect["w"], defect["h"], defect["area"]) == (
        "crack", 19, 12, 2, 2, 4)
    assert defect["score"] == pytest.approx(.9820)
    assert judge(details, {"min_area": 4})["decision"] == "NG"


def test_ignore_only_blobs_do_not_tune_away_real_defects():
    from core.segment_defects import analyze_segmentation, judge, zero_alarm_rules

    mask = np.array([[1, 0, 0, 1]], dtype=np.uint8)
    scores = np.array([[[.01, 1, 1, .5]], [[.99, 0, 0, .5]]], dtype=np.float32)
    truth = np.array([[255, 255, 0, 0, 0, 0, 255, 0]], dtype=np.uint8)
    details = analyze_segmentation(mask, scores, size=(8, 1), truth=truth, class_names=["background", "crack"])
    verdict = judge(details)
    assert len(verdict["kept"]) == 2 and verdict["false_positives"] == 1
    proposal = zero_alarm_rules([details], unlabeled_are_normal=False)
    assert proposal["classes"][0]["negatives"] == 1
    assert proposal["rules"]["per_class"]["crack"]["min_score"] == .52


def test_deployed_review_matches_native_crop_and_respects_rule_overrides(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from core.deployed_inference import DeployedInference
    from core.segment_defects import judge, zero_alarm_rules

    model = tmp_path / "crop.onnx"
    graph = helper.make_graph(
        [helper.make_node("Conv", ["pixels", "w", "b"], ["mask"])], "crop",
        [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 2, 4, 4])],
        [numpy_helper.from_array(np.array([0, 10], np.float32).reshape(2, 1, 1, 1), "w"),
         numpy_helper.from_array(np.array([0, -5], np.float32), "b")])
    onnx.save(helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]), model)
    names = ["background", "crack"]
    model.with_suffix(".json").write_text(json.dumps({
        "task": "segment", "backend": "custom", "cpp_supported": True, "model_path": model.name,
        "input_name": "pixels", "output_name": "mask", "input_width": 4, "input_height": 4, "input_channels": 1,
        "num_classes": 2, "class_names": names, "normalize_mean": [0], "normalize_std": [1],
        "preprocessing": {"center_crop": {"width": 8, "height": 8}},
        "postprocessing": {"defect_rules": {"min_area": 9, "min_score": .15,
            "classes": [{"class_name": "crack", "min_area": 5, "min_score": .95}]}}
    }), encoding="utf-8")
    image = tmp_path / "images" / "val" / "part.png"
    mask = tmp_path / "masks" / "val" / "part.tiff"
    image.parent.mkdir(parents=True)
    mask.parent.mkdir(parents=True)
    pixels = np.zeros((10, 12), np.uint8)
    pixels[1:3, 2:6] = pixels[7:9, 8:10] = 255
    Image.fromarray(pixels).save(image)
    truth = np.zeros_like(pixels)
    truth[1:3, 2:6] = truth[6, 4] = truth[0, 0] = 1  # Matched, missed, outside the crop.
    truth[3, 7] = 255
    Image.fromarray(truth).save(mask)
    project = {"task": "segment", "data": {"root": str(tmp_path), "val_dir": str(image.parent), "class_names": names}}
    engine = DeployedInference(model, threads=1, segment_review={"capture_masks": True})
    engine._evaluation_project = project
    captured = []
    engine._capture_ground_truth = captured.append
    result = engine.infer(str(image))
    assert result.status == "ok", result.error
    assert len(captured) == 1
    np.testing.assert_array_equal(captured[0], truth[1:9, 2:10])
    details = result.details
    assert details["segmentation_evaluation"]["total_pixels"] == 63
    assert details["ground_truth"]["confusion"] == [[50, 4], [1, 8]]
    assert details["ground_truth"]["ignored_pixels"] == 1
    assert details["ground_truth"]["defects"][0]["predicted"] == [0]
    assert [(d["x"], d["y"], d["area"], d["truth"]) for d in details["defects"]] == [
        (2, 1, 8, [0]), (8, 7, 4, [])]
    assert details["defects"][0]["score"] == pytest.approx(.9933)
    verdict = judge(details)
    assert result.summary == "NG 1" and (verdict["found"], verdict["missed"], verdict["false_positives"]) == (1, 1, 0)
    # A review can also supply split paths without the full project snapshot.
    rules = {"min_area": 1, "min_score": 0., "per_class": {}}
    engine = DeployedInference(model, threads=1, segment_review={
        **rules, "split_dirs": [[str(image.parent), str(mask.parent)]]})
    adjusted = engine.infer(str(image))
    assert adjusted.summary == "NG 2" and judge(adjusted.details)["false_positives"] == 1
    suggested = zero_alarm_rules([adjusted.details], rules, unlabeled_are_normal=False)
    assert suggested["labeled_images"] == 1
    after = judge(adjusted.details, suggested["rules"])
    assert after["false_positives"] == 0 and after["found"] == 1
    engine._evaluation_project = {**project, "data": {**project["data"], "class_names": names[::-1]}}
    mismatch = engine.infer(str(image))
    assert mismatch.status == "ok" and mismatch.details["segmentation_evaluation"]["status"] == "error"
    assert "ground_truth" not in mismatch.details


def test_wpf_checkpoint_only_benchmark_uses_disjoint_defaults_and_discards_reference(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    import torch
    from models.builtin_models import build_builtin_model, make_builtin_checkpoint

    state = tmp_path / "state"
    with connection(state) as call:
        project = call("project_create", {"name": "비교", "task": "segment", "path": str(tmp_path / "project"),
                                          "class_names": ["defect"]})["project"]
        options = {"project_path": project["filepath"]}
        assert call("precision_defaults", options)["split"] == ""
        for name in ("train", "val", "test"):
            folder = Path(project["data"][name + "_dir"]) / "lot"
            folder.mkdir()
            Image.new("L", (64, 32), 120).save(folder / "원본.png")
            defaults = call("precision_defaults", options)
            assert defaults["split"] == name
            assert Path(defaults["image_dir"]) == folder.parent.resolve()
            assert defaults["calibration_dir"] == ("" if name == "train" else str(Path(project["data"]["train_dir"]).resolve()))
        assert defaults["validation_dir"] == str(Path(project["data"]["val_dir"]).resolve())

    weights = tmp_path / "기준.pt"
    net = build_builtin_model("unet_lite", 2, 1).eval()
    torch.save(make_builtin_checkpoint("unet_lite", net, num_classes=2, input_size=(32, 64),
                                      in_channels=1, class_names=["bg", "defect"]), weights)
    output = _run_worker(state, {**options, "image_dir": defaults["image_dir"], "checkpoint_path": str(weights),
                                 "validation_dir": defaults["validation_dir"], "thread_counts": [1], "repeats": 1, "warmup": 0, "image_count": 1, "stage_timeout": 60})
    assert output["rows"][0]["precision"] == "FP32" and output["rows"][0]["status"] == "완료"
    assert Path(output["report_path"]).parent == Path(project["project_dir"]) / "exports"
    assert weights.is_file() and not list(tmp_path.rglob("*.onnx"))


def test_wpf_reference_rejects_arbitrary_export_targets_and_uses_explicit_manifest_first(tmp_path):
    request = _request(tmp_path)
    checkpoint = tmp_path / "weights.pth"
    checkpoint.touch()
    assert "checkpoint_export" not in precision_job._options(dict(request, checkpoint_path=str(checkpoint)))
    request.pop("fp32_path")
    for invalid in ({"checkpoint_path": "a.pt"}, {"checkpoint_path": str(tmp_path / "unknown.pt")},
                    {"opset": 25}, {"region_size": [True, 2]}, {"allow_precision_fallback": "yes"}):
        with pytest.raises(ValueError):
            precision_job._options({**request, "checkpoint_path": str(checkpoint), **invalid})
    resolved = precision_job._options({**request, "checkpoint_path": str(checkpoint), "region_size": [640, 640],
                                        "checkpoint_export": {"verify": False, "output_path": "bad.onnx"}})
    assert resolved["checkpoint_export"]["verify"] is True
    assert "output_path" not in resolved["checkpoint_export"]
    assert resolved["checkpoint_export"]["overrides"] == {"region_size": [640, 640]}



def test_checkpoint_only_benchmark_refuses_unreadable_checkpoint_and_retains_error_report(tmp_path):
    options = _request(tmp_path)
    options.pop("fp32_path")
    bad = tmp_path / "broken.pt"
    bad.write_bytes(b"not a checkpoint")
    job = precision_job.precision_benchmark(Context(tmp_path), {**options, "checkpoint_path": str(bad)})
    assert job["status"] == "failed" and "안전 모드" in job["error"]
    assert Path(job["output"]["report_path"]).is_file()
    assert not list(tmp_path.rglob("*.onnx"))
