"""Minimal unsupervised fit and binary inference example, not an inspection model."""
import json
from pathlib import Path
import numpy as np
from PIL import Image


def _samples(request, split):
    if request["smoke_test"]:
        sample = np.full((8, 8), 20, dtype=np.float32)
        if split != "train":
            sample[3:5, 2:4] = 180
        yield "example", sample
        return
    data = request["data"]
    directory = Path(data.get(split + "_dir") or Path(data["root"]) / split)
    if (directory / "images").is_dir():
        directory /= "images"
    count = 0
    for image in sorted(directory.rglob("*")):
        if image.suffix.lower() not in {".png", ".bmp", ".jpg", ".jpeg"} or image.is_symlink():
            continue
        with Image.open(image) as frame:
            yield str(image.relative_to(directory)), np.asarray(frame.convert("L").resize((8, 8)), dtype=np.float32)
        count += 1
    if not count:
        raise ValueError(f"No images · {directory}")


def _export(folder, cutoff):
    import onnx
    import onnxruntime as ort
    from onnx import helper, TensorProto

    path = folder / "bright.onnx"
    size = [1, 1, 8, 8]
    graph = helper.make_graph(
        [helper.make_node("Greater", ["pixel", "cutoff"], ["mask"])], "BrightMask",
        [helper.make_tensor_value_info("pixel", TensorProto.FLOAT, size)],
        [helper.make_tensor_value_info("mask", TensorProto.BOOL, size)],
        [helper.make_tensor("cutoff", TensorProto.FLOAT, [], [cutoff])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    probe = np.linspace(-1, 1, 64, dtype=np.float32).reshape(size) + cutoff
    output = session.run(None, {"pixel": probe})[0]
    if not np.array_equal(output, probe > cutoff):
        raise ValueError("ONNX output mismatch")
    return {"onnx_agreement": True, "graph": str(path)}


def handlers(manifest):
    task = manifest["task"]

    def run(header, payload):
        request = json.loads(payload)
        folder = Path(request["work_dir"])
        checkpoint = folder / "threshold.json"
        if header["type"] == "train":
            # Fit a brightness threshold from normal training images only.
            means = [pixels.mean() for _, pixels in _samples(request, "train")]
            cutoff = float(np.mean(means)) + int(request["options"]["margin"])
            checkpoint.write_text(json.dumps({"cutoff": cutoff}), encoding="utf-8")
            return {"cutoff": cutoff, "images": len(means)}
        if not checkpoint.is_file():
            raise ValueError("먼저 이 프로젝트와 모델 버전에서 학습을 실행하세요.")
        cutoff = json.loads(checkpoint.read_bytes())["cutoff"]
        if header["type"] == "export":
            return _export(folder, cutoff)
        report = folder / "results.jsonl"
        with report.open("w", encoding="utf-8") as stream:
            total = 0
            for name, pixels in _samples(request, "test"):
                mask = pixels > cutoff
                total += int(mask.sum())
                if task == "anomaly":
                    result = {"score": float(np.max(pixels) - cutoff)}
                elif task == "classify":
                    result = {"class": "bright" if mask.any() else "normal"}
                elif task == "segment":
                    result = {"mask": mask.astype(int).tolist()}
                else:
                    y, x = np.nonzero(mask)
                    result = {"xywh": [] if not mask.any() else
                              [int(x.min()), int(y.min()), int(np.ptp(x) + 1), int(np.ptp(y) + 1)]}
                stream.write(json.dumps({"path": name, **result}, ensure_ascii=False) + "\n")
        return {"bright": total, "report": str(report)}

    return {"train": run, "infer": run, "export": run}
