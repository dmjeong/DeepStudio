"""RAMP as a separate precision in the desktop export benchmark."""
import json
from pathlib import Path
import time

import numpy as np
import pytest
from PIL import Image

from benchmark_ramp import precision_kind
from precision_benchmark import _mask_confusion, benchmark_precisions


@pytest.fixture()
def tiny_seg(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime.quantization")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    weights, nodes = [], []
    previous = "pixels"
    for i, (a, b) in enumerate([(3, 4), (4, 5), (5, 2)]):
        name = f"w{i}"
        weights.append(numpy_helper.from_array(rng.normal(0, 1, (b, a, 1, 1)).astype(np.float32), name))
        output = "logits" if i == 2 else f"layer{i}"
        nodes.append(helper.make_node("Conv", [previous, name], [output], name=f"conv{i}"))
        previous = output
    def port(name, channels):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, channels, 32, 32])
    graph = helper.make_graph(nodes, "tiny_seg", [port("pixels", 3)], [port("logits", 2)], weights)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
              tmp_path / "model.onnx")
    cfg = {"cpp_supported": True, "task": "segment", "backend": "builtin", "model_path": "model.onnx",
           "input_width": 32, "input_height": 32, "input_channels": 3, "num_classes": 2,
           "class_names": ["bg", "crack"], "input_name": "pixels", "output_name": "logits",
           "output_names": ["logits"], "normalize_mean": [0, 0, 0], "normalize_std": [1, 1, 1],
           "preprocessing": {"tiling": {"tile": 32, "overlap": 8, "blend": "center_weighted_softmax"}},
           "export": {"precision": "float32"}}
    manifest = tmp_path / "model.json"
    manifest.write_text(json.dumps(cfg))
    for split in ("training", "testing", "masks"):
        (tmp_path / split).mkdir()
    for i in range(4):
        data = rng.integers(0, 256, (52, 65, 3), dtype=np.uint8)
        split = "training" if i < 2 else "testing"
        Image.fromarray(data).save(tmp_path / split / f"{i}.png")
        if split == "testing":
            Image.fromarray(np.uint8(data[:, :, 0] > 128)).save(tmp_path / "masks" / f"{i}.tif")
    return manifest


def test_both_ramp_manifest_formats_and_fp32_fallback():
    policy = {"policy": "segmentation_layerwise_jsd_kmeans_v1"}
    assert precision_kind({"precision": "int8", "quantization": policy}) == "ramp"
    assert precision_kind({"precision": "mixed_int8_fp32"}) == "ramp"
    assert precision_kind({"precision": "int8"}) == "int8"
    assert precision_kind({"precision": "float32", "quantization": policy}) == "float32"


def test_gt_confusion_uses_matching_crop_and_ignores_255(tmp_path):
    image = tmp_path / "x.png"
    mask = tmp_path / "gt.png"
    Image.fromarray(np.zeros((5, 5), np.uint8)).save(image)
    truth = np.full((5, 5), 255, np.uint8)
    truth[1:3, 1:3] = [[1, 255], [1, 0]]
    Image.fromarray(truth).save(mask)
    cfg = {"preprocessing": {"center_crop": {"width": 2, "height": 2}}, "num_classes": 2}
    assert _mask_confusion(image, mask, cfg, np.ones((1, 1), np.uint8)).tolist() == [[0, 1], [0, 2]]


def test_export_button_builds_and_measures_ramp(tiny_seg, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from core.project import ProjectManager
    from widgets.export_widget import ExportWidget
    from widgets.precision_benchmark_dialog import PrecisionBenchmarkDialog
    app = QApplication.instance() or QApplication([])
    root = tiny_seg.parent
    original = (root / "model.onnx").read_bytes()
    project = ProjectManager.create_new("ramp", "segment", str(root / "project"), ["bg", "crack"])
    project.data.test_dir = str(root / "testing")
    project.data.train_dir = str(root / "training")
    widget = ExportWidget()
    captured = []

    def compare(dialog):
        assert dialog.fp32.text() == str(tiny_seg) and dialog.run_ramp.isEnabled()
        assert not dialog.run_ramp.isChecked()
        dialog.run_int8.setChecked(False)
        dialog.run_fp16.setChecked(False)
        dialog.run_ramp.setChecked(True)
        assert dialog.calibration.isEnabled() and dialog.calibration.text() == project.data.train_dir
        dialog.backend.setCurrentIndex(1)
        dialog.masks.setText(str(root / "masks"))
        dialog.threads.setText("1, 2")
        dialog.repeats.setValue(1)
        dialog.warmup.setValue(0)
        dialog.start_button.click()
        assert dialog.isRunning(), dialog.status.text()
        until = time.monotonic() + 120
        while dialog.isRunning() and time.monotonic() < until:
            app.processEvents()
            time.sleep(.01)
        assert not dialog.isRunning()
        assert dialog.status.text() == "측정 완료", dialog.log.toPlainText()
        assert "민감도 3/3" in dialog.log.toPlainText()
        assert dialog.report_button.isEnabled()
        report = Path(dialog.report_path)
        assert report.parent == tiny_seg.parent
        html = report.read_text(encoding="utf-8")
        assert "ONNX Runtime RAMP" in html and "crack" in html and "합성곱" in html
        assert "연산별 시간 미확인" not in html
        for row in range(dialog.table.rowCount()):
            gt = dialog.table.item(row, 9)
            captured.append((dialog.table.item(row, 1).text(), dialog.table.item(row, 2).text()))
            assert gt.text().endswith("%") and "crack" in gt.toolTip()
    monkeypatch.setattr(PrecisionBenchmarkDialog, "exec", compare)
    try:
        widget.set_project(project)
        widget.output_edit.setText(str(root / "model.onnx"))
        widget._open_precision_benchmark()
        assert captured == [(p, n) for p in ("FP32", "RAMP") for n in ("1", "2")]
        assert original == (root / "model.onnx").read_bytes()
        assert not (root / "ramp").exists()
    finally:
        widget.close()
        widget.deleteLater()


def test_overlapping_images_or_plain_int8_do_not_pass_as_ramp(tiny_seg):
    root = tiny_seg.parent
    settings = dict(thread_counts=(1,), run_fp16=False, run_int8=False, run_ramp=True, warmup=0, repeats=1)
    rows = benchmark_precisions(tiny_seg, root/"testing", calibration_dir=root/"testing", **settings)
    assert [r["status"] for r in rows] == ["완료", "준비 실패"]
    assert "겹치지" in rows[-1]["detail"]
    cfg = json.loads(tiny_seg.read_text())
    cfg["export"]["precision"] = "int8"
    other = root / "int8.json"
    other.write_text(json.dumps(cfg))
    rows = benchmark_precisions(tiny_seg, root/"testing", ramp_path=other, **settings)
    assert [r["status"] for r in rows] == ["완료", "준비 실패"]
    assert "정밀도" in rows[-1]["detail"]


def test_dialog_rechecks_supported_task_when_reference_changes(tmp_path):
    from PySide6.QtWidgets import QApplication
    from widgets.precision_benchmark_dialog import PrecisionBenchmarkDialog
    app = QApplication.instance() or QApplication([])
    dialog = PrecisionBenchmarkDialog(semantic_project=False)
    try:
        assert not dialog.run_ramp.isEnabled()
        for name, cfg, enabled in [
            ("semantic", {"task": "segment", "backend": "builtin", "output_names": ["seg"]}, True),
            ("sam", {"task": "segment", "backend": "sam2"}, False),
            ("classify", {"task": "classify"}, False),
            ("multi", {"task": "segment", "output_names": ["a", "b"]}, False),
        ]:
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(cfg))
            dialog.fp32.setText(str(path))
            assert dialog.run_ramp.isEnabled() == enabled and dialog.masks.isEnabled() == enabled
            if enabled:
                dialog.run_ramp.setChecked(True)
            else:
                assert not dialog.run_ramp.isChecked() and not dialog.ramp.isEnabled()
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_missing_gt_rejected_and_no_gt_does_not_invent_accuracy(tiny_seg):
    root = tiny_seg.parent
    (root / "masks" / "2.tif").unlink()
    settings = dict(run_int8=False, run_fp16=False, thread_counts=(1,), repeats=1, warmup=0)
    with pytest.raises(ValueError, match="정답 마스크 없음"):
        benchmark_precisions(tiny_seg, root / "testing", mask_dir=root / "masks", **settings)
    row, = benchmark_precisions(tiny_seg, root / "testing", **settings)
    assert row["status"] == "완료" and "foreground_miou" not in row



def test_profile_failure_preserves_completed_measurement(tiny_seg, monkeypatch):
    import precision_profile
    from precision_benchmark import BenchmarkStepTimeout

    def timeout(*args, **kwargs):
        raise BenchmarkStepTimeout("프로파일 시간 초과")

    monkeypatch.setattr(precision_profile, "profile_first_input", timeout)
    row, = benchmark_precisions(tiny_seg, tiny_seg.parent / "testing", thread_counts=(1,),
                                run_fp16=False, run_int8=False, warmup=0, repeats=1, profile_operators=True)
    assert row["status"] == "완료" and row["p50_ms"] > 0
    assert row["outside_model_p50_ms"] >= 0 and row["profile_error"] == "프로파일 시간 초과"


def test_openvino_profiling_has_executed_kernels(tiny_seg):
    pytest.importorskip("openvino")
    row, = benchmark_precisions(tiny_seg, tiny_seg.parent / "testing", thread_counts=(1,),
                                backends=("openvino",), run_fp16=False, run_int8=False,
                                warmup=0, repeats=1, profile_operators=True)
    assert row["status"] == "완료" and row["operator_ms"], row
    assert any("Convolution" in key and "(" in key for key in row["operator_ms"])
