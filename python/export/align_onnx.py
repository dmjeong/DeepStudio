"""RF-DETR alignment export and paired CPU checks on labeled validation images."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from export.model_crypto import encrypt_config, read_key
from models.rf_keypoints import Deployment, load, predictions
from runtime.point_alignment import decode, input_tensor, read_image
from train.train_alignment import annotation_id, examples


class AlignmentDrift(ValueError):
    """A valid graph ran but disagreed with the original model."""


def cpu_session(source, threads, level="all"):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = {
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    }[level]
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


def _int8(source, target, rows, cfg, check):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.files = iter(rows[:16])

        def get_next(self):
            check()
            row = next(self.files, None)
            if row is not None:
                return {"images": input_tensor(read_image(row[0]), cfg["input_size"])[None]}
            return None

    # Keep attention scores, box regression and the GroupPose head in FP32.
    quantize_static(str(source), str(target), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, op_types_to_quantize=["Conv"])


def _verify(src, config, records, threads, check):
    import onnx
    onnx.checker.check_model(str(src))
    quantized = config["precision"] == "int8_conv"
    if quantized and not any(n.op_type == "QuantizeLinear" for n in onnx.load(str(src)).graph.node):
        raise RuntimeError("INT8 모델에 양자화된 합성곱이 없습니다.")
    levels = ("all",) if quantized else ("all", "extended", "basic", "disabled")
    failures = {}
    for level in levels:
        check()
        try:
            report = _measure(src, config, records, threads, check, level)
        except AlignmentDrift as exc:
            failures[level] = str(exc)
            continue
        return dict(report, optimization=level, rejected=failures)
    raise AlignmentDrift("FP32 검증 실패 · " + " · ".join(f"{k} {v}" for k, v in failures.items()))


def _measure(src, config, records, threads, check, level):
    quantized = config["precision"] == "int8_conv"
    session = cpu_session(str(src), threads, level)
    errors, label_errors, changed, held = [], [], 0, 0
    for index, ((file, labels, _), expected) in enumerate(records, 1):
        check()
        image = input_tensor(read_image(file), config["input_size"])[None]
        output = session.run(["locations"], {"images": image})[0]
        before, after = (decode(raw, config) for raw in (expected, output))
        if not quantized and not np.allclose(output, expected, rtol=1e-3, atol=1e-3):
            diff = np.max(np.abs(output - expected))
            raise AlignmentDrift(f"검증 영상 {index} 후보 출력 최대 차이 {diff:.6g}")
        held += after["pose"] is None
        changed += bool(before["pose"]) != bool(after["pose"])
        if not quantized and before["pose"] and after["pose"]:
            if before["pose"]["inliers"] != after["pose"]["inliers"]:
                raise AlignmentDrift(f"검증 영상 {index} 정렬에 사용한 점 불일치")
        xy = np.asarray(after["points"])[:, :2]
        errors.extend(np.linalg.norm(xy - np.asarray(before["points"])[:, :2], axis=1))
        label_errors.extend(np.linalg.norm(xy - labels, axis=1))
    if not quantized and (changed or max(errors) > .25):
        raise AlignmentDrift(f"최대 좌표 차이 {max(errors):.4f} px · 보류 변경 {changed}장")
    return dict(images=len(records), max_delta_px=float(max(errors)), mean_px=float(np.mean(label_errors)),
                changed=int(changed), held=int(held), precision=config["precision"])


@torch.no_grad()
def export(payload, folder, check, log):
    net, cfg = load(payload["model"])
    cfg.update(score=payload["score"], tolerance=payload["tolerance"])
    key = read_key(payload["key"]) if payload.get("key") else None
    rows, reference, _ = examples(payload["manifest"], ("train", "val"), config=cfg)
    if [r[2] for group in rows.values() for r in group] != cfg["training_hashes"]:
        raise ValueError("원본 학습·검증 파일이나 순서가 변경됐습니다. 학습 당시 작업 폴더를 확인하세요.")
    if reference != cfg["reference"] or annotation_id(rows, reference) != cfg["annotation_id"]:
        raise ValueError("기준 영상·Train/Val 구분 또는 점 좌표가 학습 당시와 다릅니다.")
    records = []
    for row in rows["val"]:
        check()
        batch = torch.from_numpy(input_tensor(read_image(row[0]), cfg["input_size"])[None])
        result = net(batch)
        records.append((row, predictions(result["pred_logits"], result["pred_keypoints"]).numpy()))
    reports = []
    paths = []
    log(f"검증 {len(records)}장 · PyTorch와 ONNX CPU 좌표 비교")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        model = Deployment(net).eval()
        base = stage / "fp32.onnx"
        torch.onnx.export(model, batch, str(base), dynamo=False, input_names=["images"],
                          output_names=["locations"], opset_version=17)
        for precision in (["fp32", "int8_conv"] if payload.get("int8") else ["fp32"]):
            check()
            dest = stage / (precision + ".onnx")
            if precision == "int8_conv":
                log("합성곱 INT8 보정 · Train 영상 최대 16장")
                _int8(base, dest, rows["train"], cfg, check)
            # Keep image digests so Test on a deployed model still rejects training files.
            info = dict(cfg)
            info.update(model_path=dest.name, precision=precision, input_name="images", output_name="locations")
            report = _verify(dest, info, records, payload.get("threads", 2), check)
            info["optimization"] = report["optimization"]
            reports.append(report)
            info["comparison"] = report
            log(f"{precision} · ORT {report['optimization']} · 보류 {report['held']}/{len(records)}장 · "
                f"정답 오차 평균 {report['mean_px']:.3f} px · "
                f"PyTorch 대비 최대 {report['max_delta_px']:.3f} px · 보류 변경 {report['changed']}장")
            manifest = dest.with_suffix(".json")
            manifest.write_text(json.dumps(info, indent=2), encoding="utf-8")
            if key:
                encrypted = dest.with_suffix(".dvsenc")
                encrypt_config(manifest, encrypted, key)
                paths.append(encrypted)
            else:
                paths.extend([manifest, dest])
        check()
        for file in paths:
            file.replace(folder / file.name)
    note = (f" · INT8 후보의 보류 변경 {reports[1]['changed']}장" if len(reports) > 1 else "")
    return dict(message=(f"FP32 변환 검증 통과 · ORT {reports[0]['optimization']} · "
                         f"정렬 보류 {reports[0]['held']}/{len(records)}장{note}"),
                model=str(folder / paths[0].name), comparisons=reports)
