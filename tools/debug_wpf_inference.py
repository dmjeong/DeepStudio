"""Run one WPF inference in the current Python debugger without touching a project.

Only use trusted PyTorch checkpoints. Checkpoints deliberately run in PyTorch
so that the CPU EfficientNet fast path cannot bypass a forward() breakpoint.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(ROOT / "gui")]


def debug_inference(model, image, *, key_file=None, device="cpu", threads=4, runtime="auto"):
    """Return the worker's complete result record. No project GT or UI overrides."""
    model, image = Path(model).resolve(strict=True), Path(image).resolve(strict=True)
    if not model.is_file() or not image.is_file():
        raise ValueError("모델 파일과 검사 이미지 파일을 선택하세요.")
    suffix = model.suffix.lower()
    if suffix in {".pt", ".pth"}:
        if runtime != "auto":
            raise ValueError("체크포인트는 PyTorch에서 실행됩니다. --runtime을 생략하세요.")
        runtime = "pytorch"
    elif suffix in {".onnx", ".json", ".dvsenc"}:
        if device != "cpu":
            raise ValueError("배포 모델은 --device cpu를 사용하세요.")
        if suffix == ".dvsenc" and not key_file:
            raise ValueError("암호화 모델은 --key-file로 .key 파일을 지정하세요.")
    else:
        raise ValueError("지원하는 모델 형식은 .pt, .pth, .onnx, .json, .dvsenc입니다.")

    import torch
    from studio_bridge.bridge import StudioBridge
    from webapp import worker
    from webapp.storage import read_json

    with TemporaryDirectory(prefix="dvs-debug-") as folder, closing(StudioBridge(folder)) as bridge:
        # Use the same region, path validation and saved per-class rules as the WPF bridge.
        payload = bridge._prepare("infer", {
            "weights": str(model), "images": [str(image)], "device": device, "threads": threads,
            "runtime": runtime, "gradcam": False, "crop_mode": "model", "capture_masks": True,
            "segment_review": {"capture_masks": True},
            "key_path": str(Path(key_file).resolve(strict=True)) if suffix == ".dvsenc" else None,
        })
        context = worker.JobContext(folder, monitor_parent=False)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads)
            # Break here and step into the worker, or put a breakpoint in your model's forward().
            job = worker.infer(context, payload)
        finally:
            torch.set_num_threads(previous_threads)
        record = read_json(context.directory / "results" / "0.json")
        if job["status"] != "completed" or record["status"] == "error":
            raise RuntimeError(record.get("error") or job.get("error") or "추론에 실패했습니다.")
        return record


def main(argv=None):
    parser = argparse.ArgumentParser(description="WPF 추론 1장을 현재 Python 프로세스에서 디버깅합니다.")
    parser.add_argument("--model", type=Path, required=True, help="신뢰하는 .pt / .pth 또는 배포 모델 경로")
    parser.add_argument("--image", type=Path, required=True, help="검사 이미지 경로")
    parser.add_argument("--key-file", type=Path, help=".dvsenc용 .key 파일 경로")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runtime", choices=("auto", "onnxruntime", "openvino"), default="auto",
                        help="배포 모델 CPU 실행기. .pt와 .pth는 PyTorch로 고정합니다.")
    args = parser.parse_args(argv)
    record = debug_inference(**vars(args))
    print(json.dumps({k: record.get(k) for k in ("task", "status", "summary", "score", "inference_sec")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
