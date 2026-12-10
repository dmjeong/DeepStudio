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


def test_int8_and_generated_ramp_share_calibration_and_report_segmentation_iou(tiny_seg):
    root = tiny_seg.parent
    output = _run_worker(root / "작업 상태", {
        "fp32_path": str(tiny_seg), "image_dir": str(root / "testing"),
        "mask_dir": str(root / "masks"), "calibration_dir": str(root / "training"),
        "run_int8": True, "run_ramp": True, "thread_counts": [1], "image_count": 2,
        "warmup": 0, "repeats": 1, "stage_timeout": 45,
    })
    assert output["passed_count"] == 3 and output["failed_count"] == 0, output["rows"]
    fp32, int8, ramp = output["rows"]
    assert [row["precision"] for row in (fp32, int8, ramp)] == ["FP32", "INT8", "RAMP"]
    assert all(row["gt_images"] == 2 and "crack" in row["class_iou"] for row in (fp32, int8, ramp))
    assert all(row["p50_ms"] > 0 and row["model_p50_ms"] > 0 for row in (fp32, int8, ramp))
    assert int8["calibration"]["range_sha256"] == ramp["calibration"]["range_sha256"]
    path = Path(output["report_path"])
    assert path.parent == root
    assert "INT8·RAMP 동일 모델·보정 범위" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_or_cancelled_comparison_still_keeps_evidence(tmp_path, monkeypatch, cancelled):
    request = _request(tmp_path)
    context = Context(tmp_path)

    def stop_after_first(options, workspace, *, log, on_row, cancelled):
        assert options["thread_counts"] == (4,)
        assert Path(workspace).is_dir()
        log("워밍업")
        on_row({"backend": "onnxruntime", "precision": "FP32", "threads": 4,
                "status": "시간 초과", "detail": "워밍업 1/2 · 시험.png"})
        if context.stopped:
            assert cancelled()

    context.stopped = cancelled
    monkeypatch.setattr(precision_job, "run_desktop_benchmark", stop_after_first)
    result = precision_job.precision_benchmark(context, request)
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
