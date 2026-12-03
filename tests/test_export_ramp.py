"""RAMP as a separate precision in the desktop export benchmark."""
import json
from pathlib import Path
import time

import numpy as np
import pytest
from PIL import Image

from export.benchmark_ramp import precision_kind
from export.precision_benchmark import _mask_confusion, benchmark_precisions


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


def test_ramp_follows_activation_flow_across_interleaved_residuals():
    from onnx import helper
    from export.ramp_blocks import block_policies, linear_chains

    def op(kind, name, inputs):
        return helper.make_node(kind, inputs, [name], name=name)

    graph = helper.make_graph([
        op("Conv", "stem", ["image", "w"]),
        op("Conv", "skip", ["image", "w"]),
        op("Relu", "activation", ["stem"]),
        op("Conv", "body", ["activation", "w"]),
        op("Add", "residual", ["skip", "body"]),
        op("Conv", "output", ["residual", "w"]),
        op("Sigmoid", "float_gate", ["output"]),
        op("Conv", "isolated", ["float_gate", "w"]),
    ], "residual", [], [])
    scores = dict.fromkeys(("stem", "skip", "body", "output", "isolated"), 0.0)
    candidates = list(block_policies(linear_chains(graph, scores), scores, len(scores)))
    assert candidates
    assert all(len(p["nodes"]) >= 2 and "isolated" not in p["nodes"] and "skip" not in p["nodes"]
               for p in candidates)
    full = next(p for p in candidates if len(p["nodes"]) == 3)
    assert full["nodes"] == ["stem", "body", "output"] and full["bridges"] == ["activation", "residual"]
    # Excluding a protected node must split the region, not create a shortcut.
    assert not linear_chains(graph, {"stem", "isolated"})


def test_cpu_integer_path_breaks_on_requantization():
    from onnx import helper
    from export.ramp_blocks import integer_path_stats

    def path(ops):
        return helper.make_graph([helper.make_node(op, [str(i)], [str(i + 1)]) for i, op in enumerate(ops)],
                                 "flow", [], [])

    assert integer_path_stats(path(["QLinearConv", "Transpose", "QLinearConv"]))["longest_int8_path"] == 2
    broken = integer_path_stats(path(["QLinearConv", "DequantizeLinear", "Relu", "QuantizeLinear", "QLinearConv"]))
    assert broken == {"longest_int8_path": 1, "quantize_ops": 1, "dequantize_ops": 1}
    graph = path(["QLinearConv", "QLinearConv", "DequantizeLinear", "QuantizeLinear", "QLinearConv"])
    for i in (0, 1, 4):
        graph.node[i].name = f"conv{i}_quant_token_7"
    assert integer_path_stats(graph, ["conv0", "conv1"])["verified_layers"] == 2
    assert integer_path_stats(graph, ["conv0", "conv4"])["verified_layers"] == 1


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
        dialog.run_int8.setChecked(True)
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
        assert "ONNX Runtime RAMP" in html and "crack" in html and "Conv" in html
        assert "INT8·RAMP 동일 모델·보정 범위" in html
        assert "FP32 예측" in html and "실제 정확도 미검증" in html
        assert "후보별 IoU·재현율" in html
        for row in range(dialog.table.rowCount()):
            gt = dialog.table.item(row, 9)
            captured.append((dialog.table.item(row, 1).text(), dialog.table.item(row, 2).text()))
            assert gt.text().endswith("%") and "crack" in gt.toolTip()
    monkeypatch.setattr(PrecisionBenchmarkDialog, "exec", compare)
    try:
        widget.set_project(project)
        widget.output_edit.setText(str(root / "model.onnx"))
        widget._open_precision_benchmark()
        assert captured == [(p, n) for p in ("FP32", "INT8", "RAMP") for n in ("1", "2")]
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
            ("classify", {"task": "classify", "output_name":"logits"}, True),
            ("multi", {"task": "segment", "output_names": ["a", "b"]}, False),
        ]:
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(cfg))
            dialog.fp32.setText(str(path))
            assert dialog.run_ramp.isEnabled() == enabled
            assert dialog.masks.isEnabled() == (enabled and name != "classify")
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
    from export import precision_profile
    from export.precision_benchmark import BenchmarkStepTimeout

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


def test_shared_ranges_use_all_windows_and_external_export_matches(tiny_seg):
    from export.benchmark_ramp import prepare_baseline, create_candidate
    from export.quantize_onnx import quantize_segment
    root = tiny_seg.parent
    cfg = json.loads(tiny_seg.read_text())
    test = list((root / "testing").glob("*.png"))
    log = []
    baseline = prepare_baseline(tiny_seg, cfg, root / "training", root, test, progress=log.append)
    ranges = baseline.parent / "ranges.json"
    original = (ranges.read_bytes(), ranges.stat().st_mtime_ns)
    def quant(path):
        return json.loads(path.read_text())["export"]["quantization"]
    int8 = quant(baseline)
    # 52x65 inputs produce 2x3 windows, including the off-centre windows previously discarded.
    assert (int8["calibration_images"], int8["calibration_tiles"]) == (2, 12)
    external = quant(quantize_segment(tiny_seg, root / "training", output_json=root / "external.json", log=log.append))
    assert external["range_sha256"] == int8["range_sha256"]
    val = root / "val"
    gt = root / "val_gt"
    val.mkdir()
    gt.mkdir()
    for p in (root / "training").glob("*.png"):
        # Separate held-out images, with labelled defects far from the middle tile.
        mask = np.zeros((52, 65), np.uint8)
        mask[0:5, 0:5] = 1
        image = 255 - np.asarray(Image.open(p))
        Image.fromarray(image).save(val / p.name)
        Image.fromarray(mask).save(gt / p.name)
    mixed = quant(create_candidate(tiny_seg, cfg, root / "training", root, test, progress=log.append,
                                   sensitivity_dir=val, sensitivity_mask_dir=gt))
    assert original == (ranges.read_bytes(), ranges.stat().st_mtime_ns)
    assert mixed["range_sha256"] == int8["range_sha256"] and mixed["calibration_tiles"] == 12
    assert mixed["selection_labels"] == "ground_truth"
    assert mixed["policy"] == "connected_int8_block_v1"
    assert mixed["cpu_block"]["longest_int8_path"] == len(mixed["nodes_to_quantize"]) == 2
    assert mixed["nodes_to_quantize"] in (["conv0", "conv1"], ["conv1", "conv2"])
    select = mixed["selection"]
    assert select["fp32"]["per_class"][1]["support"] > 0
    assert len(select["candidates"]) >= 1 and select["selected"] in [c["policy"] for c in select["candidates"]]
    assert "보정과 겹치는 민감도 이미지 0장" in mixed["quality_summary"]


def test_probe_masks_follow_scale_crop_and_padding(tiny_seg):
    from export.benchmark_ramp import _probe_windows
    root = tiny_seg.parent
    image = root/"edge.png"
    mask = root/"labels.png"
    Image.fromarray(np.zeros((48, 64, 3), np.uint8)).save(image)
    truth = np.zeros((48, 64), np.uint8)
    truth[4:8, 8:12] = 1
    Image.fromarray(truth).save(mask)
    cfg = json.loads(tiny_seg.read_text())
    cfg["preprocessing"]["center_crop"] = {"width": 48, "height": 40}
    cfg["preprocessing"]["tiling"]["scale"] = .5
    tiles, valid = _probe_windows(cfg, image, mask)
    assert len(tiles) == 1 and valid.shape == (32,32)
    assert np.all(valid[:2,:2] == 1) and np.sum(valid == 1) == 4
    assert (valid[20:]==255).all() and (valid[:,24:]==255).all()
    cfg["preprocessing"]["whole_image"] = {"scaled":[24,20],"region":[48,40]}
    _, whole = _probe_windows(cfg, image, mask)
    np.testing.assert_array_equal(whole, valid)


def test_probe_selection_excludes_test_images_and_requires_supplied_truth(tiny_seg):
    from export.benchmark_ramp import create_candidate
    cfg = json.loads(tiny_seg.read_text())
    root = tiny_seg.parent
    for i, (folder, masks, error) in enumerate([
        ("testing", None, "겹치지"),
        ("training", root/"masks", "마스크 누락"),
    ]):
        target = root / f"run{i}"
        target.mkdir()
        with pytest.raises(ValueError, match=error):
            create_candidate(tiny_seg, cfg, root/"training", target, list((root/"testing").glob("*.png")),
                             sensitivity_dir=root/folder, sensitivity_mask_dir=masks, progress=lambda msg:None)


def test_warn_on_class_regression_despite_improved_mean_and_unknown_calibration():
    from export.benchmark_ramp import _quality, comparison_note
    def metrics(iou, recall, fp):
        return {"per_class": [{}, {"class_id":1, "support":10, "iou":iou, "recall":recall}],
                "normal_false_positive_pixels":fp}
    problems = _quality(metrics(.9, .8, 3), metrics(.88, .83, 2), metrics(.895, .82, 3), ["bg","crack"])
    assert sum("INT8" in issue for issue in problems) == 2 and not any("FP32" in issue for issue in problems)
    ramp = {"gt_images":2, "class_iou":{"f":.9, "c":.3}, "foreground_miou":.6}
    full = {"gt_images":2, "class_iou":{"f":.45, "c":.5}, "foreground_miou":.475}
    note = comparison_note(ramp, full)
    assert "확인 불가" in note and "c -20.00%p" in note


def test_ignore_padding_never_counts_as_normal_false_positive():
    from export.segmentation_mixed_precision import segmentation_metrics
    truth = np.array([[[0, 255]], [[255, 255]]], dtype=np.uint8)
    estimated = np.array([[[0, 1]], [[1, 1]]], dtype=np.uint8)
    metrics = segmentation_metrics(truth, estimated, 2)
    assert metrics["normal_images"] == 1 and metrics["normal_false_positive_pixels"] == 0


def test_classification_ramp_from_export_dialog_with_patch_inputs(tiny_seg):
    from PySide6.QtWidgets import QApplication
    from dataset.native_patches import patch_contract
    from widgets.precision_benchmark_dialog import PrecisionBenchmarkDialog
    import onnx
    from onnx import helper
    root = tiny_seg.parent
    cfg = json.loads(tiny_seg.read_text())
    model = onnx.load(str(root/cfg["model_path"]))
    model.graph.node[-1].output[0] = "spatial"
    model.graph.node.extend([helper.make_node("GlobalAveragePool",["spatial"],["pool"],name="pool"),
                             helper.make_node("Flatten",["pool"],["logits"],axis=1,name="head")])
    del model.graph.output[0].type.tensor_type.shape.dim[2:]
    onnx.save(model,str(root/"model.onnx"))
    cfg.update(task="classify", preprocessing={}, patches=patch_contract("classify",32), class_names=["a","b"])
    tiny_seg.write_text(json.dumps(cfg))
    for split in ("training","testing"):
        for name, path in zip(cfg["class_names"], sorted((root/split).glob("*.png"))):
            (root/split/name).mkdir()
            path.rename(root/split/name/path.name)
    app=QApplication.instance() or QApplication([])
    dialog=PrecisionBenchmarkDialog(fp32_path=str(tiny_seg),image_dir=str(root/"testing"),
                                    calibration_dir=str(root/"training"),project_task="classify")
    try:
        assert dialog.run_ramp.isEnabled() and not dialog.masks.isEnabled()
        dialog.run_ramp.setChecked(True)
        assert dialog.sensitivity.isEnabled() and not dialog.sensitivity_masks.isEnabled()
        dialog.run_fp16.setChecked(False)
        dialog.backend.setCurrentIndex(1)
        dialog.threads.setText("1")
        dialog.warmup.setValue(0)
        dialog.repeats.setValue(1)
        dialog.start_button.click()
        until=time.monotonic()+60
        while dialog.isRunning() and time.monotonic()<until:
            app.processEvents()
            time.sleep(.01)
        assert dialog.status.text()=="측정 완료", dialog.log.toPlainText()
        assert [dialog.table.item(i,1).text() for i in range(3)]==["FP32","INT8","RAMP"]
        assert all(dialog.table.item(i,9).text().endswith("%") for i in range(3))
        report=Path(dialog.report_path).read_text()
        assert "INT8·RAMP 동일 모델·보정 범위" in report and "분류 후보별 판정과 확률 차이" in report
        assert "FP32 대비 판정 변경" in report and "정답 정확도" in report
    finally:
        dialog.close()
        dialog.deleteLater()


def test_classification_test_probability_regression_warns_even_if_decisions_match():
    from export.benchmark_ramp import comparison_note
    mixed = dict(task="classify", top1_changes=0, max_probability_error=.00243, label_count=0)
    alone = comparison_note(mixed, None)
    assert "시험 경고" in alone and "0.243%p" in alone and "INT8 시험 결과 없음" in alone
    together = comparison_note(mixed, dict(top1_changes=4))
    assert "클래스 폴더 없음" in together and "시험 경고" in together
