from datetime import datetime, timezone

from export.precision_report import render_report, save_report


def test_offline_report_compares_matching_rows_and_escapes_labels(tmp_path):
    def row(precision, median, model, other, op, op_ms):
        return dict(backend="onnxruntime", precision=precision, threads=1, status="완료", p50_ms=median,
                    p95_ms=median, model_p50_ms=model, model_p95_ms=model, outside_model_p50_ms=other,
                    comparison="판정 일치", foreground_miou=.75, class_iou={"<crack>": .75}, gt_images=2,
                    operator_ms={op: op_ms}, image_count=2, samples=4, detail="CPUExecutionProvider")
    opts = dict(backends=("onnxruntime",), warmup=1, image_dir="A&B", image_count=3, repeats=2)
    rows = [row("FP32", 12, 10, 2, "FusedConv", 9), row("INT8", 6, 3, 2.5, "QLinearConv", 2)]
    source = tmp_path / "모델.json"
    html = render_report(source, rows, opts, "측정 완료", datetime.now(timezone.utc), "test CPU")
    assert "50.0% 감소, 속도 2.00배" in html and "합성곱 9.00 → 2.00 ms" in html
    assert "FusedConv → QLinearConv" in html
    ov = dict(rows[0], backend="openvino", operator_ms={"Convolution (jit_f32)": 8})
    across = render_report(source, [rows[0], ov], dict(opts, backends=("onnxruntime", "openvino")),
                           "측정 완료", datetime.now(timezone.utc), "test CPU")
    assert "ONNX Runtime의 FusedConv (9.00 ms), OpenVINO의 Convolution (jit_f32) (8.00 ms)" in across
    assert "모델 외 처리 2.00 → 2.50 ms" in html
    assert "A&amp;B" in html and "&lt;crack&gt;" in html
    one = save_report(source, [rows[1]], opts, "측정 중단")
    two = save_report(source, rows, opts, "측정 완료")
    assert one != two and one.parent == two.parent == tmp_path
    assert "비교할 완료 결과가 부족" in one.read_text(encoding="utf-8")
