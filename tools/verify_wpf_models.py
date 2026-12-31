"""Run real native models through the WPF engine and an exported ONNX graph."""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(ROOT / "gui")]

from PIL import Image, ImageDraw

from core.model_registry import ModelRegistry
from model_runtime.worker_protocol import request_frame
from studio_bridge.bridge import StudioBridge
from webapp.jobs import TERMINAL
from webapp.storage import write_json


NATIVE_SIZE = {"sam2_hiera_tiny", "sam2_hiera_small", "sam2_hiera_base_plus", "sam2_hiera_large"}
HEAVY_ENCODERS = {"dinov2_vitl14_cls", "siglip2_so400m_cls"}
SCRATCH = ("vmamba_scratch", "builtin_scratch", "efficientnet_scratch", "upstream_scratch", "sam2_finetune", "builtin_finetune", "custom")


def model_group(spec):
    if spec.model_id.startswith("vmamba_"):
        return "vmamba"
    if spec.task == "anomaly":
        return "anomaly"
    if spec.model_id in NATIVE_SIZE:
        return "sam2"
    if spec.model_id in HEAVY_ENCODERS:
        return "large"
    return "standard"


def request(bridge, command, **payload):
    frame = request_frame(uuid.uuid4().hex, command, payload=json.dumps(payload).encode("utf-8"))
    response = bridge.dispatch(frame)
    if response.header["type"] == "error":
        raise RuntimeError(response.header["message"])
    return json.loads(response.payload)


def run_job(bridge, kind, timeout, **payload):
    accepted = request(bridge, "start", kind=kind, **payload)
    deadline = time.monotonic() + timeout
    offset = 0
    while True:
        result = request(bridge, "read", job_id=accepted["id"], offset=offset)
        offset = result["offset"]
        job = result["job"]
        if job["status"] in TERMINAL and len(result["events"]) < 250:
            if job["status"] != "completed" or job.get("project_error"):
                error = job.get("project_error") or job.get("error") or job["status"]
                if kind == "infer" and result.get("result_dir"):
                    failed_image = Path(result["result_dir"]) / "0.json"
                    if failed_image.is_file():
                        image_error = json.loads(failed_image.read_text(encoding="utf-8")).get("error")
                        if image_error:
                            error = f"{error} ({image_error})"
                raise RuntimeError(f"{kind}: {error}\n{result['console'][-1800:]}")
            return result
        if time.monotonic() >= deadline:
            request(bridge, "cancel", job_id=accepted["id"])
            raise TimeoutError(f"{kind}: {timeout}s\n{result['console'][-1800:]}")
        time.sleep(0.15)


def fixture_folder(project, split):
    # The project may alias anomaly val_dir to train_dir. The actual anomaly
    # trainers discover root/val and can fall back to root/test if it is absent.
    data = project["data"]
    if project["task"] == "anomaly" and split == "val":
        return Path(data["root"]) / "val"
    return Path(data[f"{split}_dir"])


def fill_fixture(project, size):
    task, data = project["task"], project["data"]
    test_images = []
    for split_number, split in enumerate(("train", "val", "test")):
        for index in range(4 if split == "train" else 2):
            defect = index % 2 == 1 and (task != "anomaly" or split != "train")
            background = (52 + index * 4, 72 + index * 4, 98 + index * 2)
            color = (225, 193, 64) if defect else (70, 115, 165)
            image = Image.new("RGB", (size, size), background)
            left, top = size // 5 + index, size // 4
            right, bottom = size * 4 // 5 - index, size * 3 // 4
            # Exercise different geometry without encoding the split in a label,
            # colour or filename. Keep each annotation paired with its image.
            dy = max(1, size // 16)
            if split_number == 1:
                top, bottom = top - dy, bottom - dy
                right -= dy
            elif split_number == 2:
                top, bottom = top + dy, bottom + dy
                left += dy
            bounds = (left, top, right, bottom)
            drawing = ImageDraw.Draw(image)
            radius = split_number * max(1, size // 32)
            drawing.rounded_rectangle(bounds, radius=radius, fill=color)
            if defect:
                drawing.line((left, top, right, bottom), fill=(223, 36, 44), width=max(2, size // 14))
            filename = f"sample-{index}.png"
            folder = fixture_folder(project, split)
            if task == "classify":
                folder /= data["class_names"][int(defect)]
            elif task == "anomaly":
                folder /= "defect" if defect else "good"
                folder.mkdir(parents=True, exist_ok=True)
            path = folder / filename
            image.save(path)
            if task == "segment":
                label = Image.new("L", image.size, 0)
                ImageDraw.Draw(label).rounded_rectangle(bounds, radius=radius, fill=1)
                label.save(Path(data["root"]) / "masks" / split / filename)
            elif task == "detect":
                label = Path(data["root"]) / "labels" / split / path.with_suffix(".txt").name
                label.write_text(
                    f"{int(defect)} {(left + right) / (2 * size)} {(top + bottom) / (2 * size)} "
                    f"{(right - left) / size} {(bottom - top) / size}\n", encoding="ascii")
            if split == "test":
                test_images.append(str(path))
    return test_images


def check_fixture(project):
    """Check decoded RGB pixels, independent of paths and image metadata."""
    seen = {}
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = 0
        for path in fixture_folder(project, split).rglob("*.png"):
            with Image.open(path) as image:
                key = (image.size, sha256(image.convert("RGB").tobytes()).digest())
            if key in seen:
                raise ValueError(f"합성 검증 이미지 중복: {seen[key]} / {path}")
            seen[key] = path
            counts[split] += 1
    if counts != {"train": 4, "val": 2, "test": 2}:
        raise RuntimeError(f"검증용 분할별 원본 이미지 개수가 다릅니다: {counts}")
    return {"images": counts, "unique_rgb": len(seen)}


def settings(profile, args):
    model_id, defaults = profile["model_id"], profile["defaults"]
    choices = {row["id"]: row for row in profile["modes"]}
    if args.pretrained:
        asset_mode = next((key for key, value in choices.items() if value["pretrained_asset"]), None)
    else:
        asset_mode = None
    mode = asset_mode or next(key for key in SCRATCH if key in choices)
    if model_id in NATIVE_SIZE:
        size = 128
    elif mode.startswith("upstream"):
        size = defaults["input_size"]
    elif "dinov2" in model_id or model_id == "dinomaly_vits14":
        size = 112
    else:
        size = 64
    if args.size is not None:
        size = args.size
    values = {
        "model_id": model_id, "training_mode": mode, "epochs": 1, "batch_size": 2,
        "input_size": size, "in_channels": 3 if 3 in profile["input_channels"] else profile["input_channels"][0],
        "device": args.device, "use_amp": False, "augmentation": {"horizontal_flip": 0.0, "rotation": 0, "color_jitter": 0.0},
    }
    if model_id in NATIVE_SIZE:
        values["original_size_training"] = not args.standard_sam2
        if args.standard_sam2:
            values["input_size"] = 1024
    if model_id == "mask2former_swin_small":
        values["mask2former_num_queries"] = 8
    if model_id in HEAVY_ENCODERS:
        values["freeze_backbone"] = True
    if model_id.startswith("patchcore_"):
        values.update(patchcore_max_candidates=256, patchcore_max_memory_bank=32,
                      patchcore_n_neighbors=3, patchcore_sampling_ratio=0.25)
    return values, choices[mode]["pretrained_asset"]


def check_inference(response, images, task):
    import numpy as np

    if response["job"]["output"]["completed"] != len(images) or response["job"]["output"]["errors"]:
        raise RuntimeError(f"추론 완료 이미지와 요청이 다릅니다: {response['job']['output']}")
    records = []
    for index, path in enumerate(images):
        record = json.loads((Path(response["result_dir"]) / f"{index}.json").read_text(encoding="utf-8"))
        if (record["status"] != "ok" or record["task"] != task or Path(record["image_path"]) != Path(path)
                or not (Path(response["result_dir"]) / f"{index}.thumb.png").is_file()):
            raise RuntimeError(f"추론 결과에 올바른 태스크·원본·미리보기가 없습니다: {record.get('error')}")
        records.append(record)
        with Image.open(path) as source, np.load(Path(response["result_dir"]) / f"{index}.npz", allow_pickle=False) as cache:
            original = np.asarray(source.convert("RGB"))
            if not np.array_equal(original, cache["original"]):
                raise RuntimeError(f"추론 비교 화면의 원본 픽셀이 다릅니다: {path.name}")
            if task == "segment":
                labels = cache["labels"]
                if (labels.shape != original.shape[:2] or labels.dtype.kind not in "iu"
                        or labels.min() < 0 or labels.max() > 1):
                    raise RuntimeError(f"이진 분할 마스크의 원본 크기 또는 클래스 ID가 다릅니다: {path.name}")
    return records


def check_reconstruction(original, exported, config):
    if config.get("schema_version") != 9:
        raise RuntimeError("VMamba 재구성 MSE 배포 규약이 누락됐습니다.")
    threshold = config["postprocessing"]["threshold"]
    for before, after in zip(original, exported):
        if not (before["threshold"] == after["threshold"] == threshold and threshold > 0
                and math.isclose(before["score"], after["score"], abs_tol=1e-5, rel_tol=1e-4)
                and (before["score"] >= threshold) == (after["score"] >= threshold)):
            raise RuntimeError(f"저장 모델과 ONNX의 이상 점수 또는 판정이 다릅니다. "
                               f"{before['score']} / {after['score']}, 기준 {threshold}")


def verify(spec, args, row):
    with TemporaryDirectory(prefix=f"{spec.model_id}-", dir=args.scratch) as work:
        root = Path(work).resolve()
        bridge = StudioBridge(root / "bridge")
        try:
            names = ["defect"] if spec.task == "segment" else ["normal", "defect"]
            project = request(bridge, "project_create", path=str(root / "project"),
                              name=spec.model_id, task=spec.task, class_names=names)
            path = project["project"]["filepath"]
            profile = request(bridge, "training_options", project_path=path, model_id=spec.model_id)
            options, asset = settings(profile, args)
            row["options"] = options
            if asset and not asset["path"]:
                raise FileNotFoundError(f"필수 가중치 {asset['id']} ({asset['file']})")
            if asset and os.environ.get("DEEPSTUDIO_ACCEPTANCE_OFFLINE") == "1":
                from models.builtin_assets import builtin_asset_path
                builtin_asset_path(asset["id"], verify=True)
            row["pretrained_asset"] = asset["id"] if asset else None
            # Keep source resolution small even when a native detector internally uses 640.
            images = fill_fixture(project["project"], min(128, options["input_size"]))
            row["fixture"] = check_fixture(project["project"])
            shared = {"project_path": path, "threads": args.threads}
            started = time.monotonic()
            trained = run_job(bridge, "train", args.timeout, **shared, options=options,
                              project_digest=project["project_digest"])
            run, = trained["job"]["output"]["runs"]
            snapshot = run["config_snapshot"]["requested_config"]["model"]
            checkpoint = run["checkpoint_path"]
            if (snapshot["model_id"] != spec.model_id or not Path(checkpoint).stat().st_size
                    or run["epochs_done"] != options["epochs"] or not 1 <= run["best_epoch"] <= run["epochs_done"]):
                raise RuntimeError("학습된 모델의 ID, 에폭 또는 Best 체크포인트가 요청과 다릅니다.")
            row["train"] = {"status": "passed", "seconds": round(time.monotonic() - started, 3),
                            "epochs": run["epochs_done"], "best_epoch": run["best_epoch"],
                            "runtime": run["config_snapshot"].get("runtime", {}),
                            "checkpoint_sha256": run["config_snapshot"].get("checkpoint_sha256"),
                            "checkpoint_bytes": Path(checkpoint).stat().st_size}
            row["stage"] = "checkpoint_inference"
            started = time.monotonic()
            review = {"capture_masks": True, "segment_review": {"capture_masks": True}} if spec.task == "segment" else {}
            inspected = run_job(bridge, "infer", args.timeout, **shared, images=images, weights=checkpoint,
                                device="cpu", runtime="auto", gradcam=False, **review,
                                sam2={"grid": 1, "min_score": 0.0, "max_area_percent": 100.0})
            pt_records = check_inference(inspected, images, spec.task)
            row["checkpoint_inference"] = {"status": "passed", "images": len(images),
                                           "seconds": round(time.monotonic() - started, 3)}
            row["stage"] = "export"
            started = time.monotonic()
            exported = run_job(bridge, "export", args.timeout, **shared, weights=checkpoint,
                               output=str(root / "deployment" / "model.onnx"), precision="float32", opset=17)
            output = exported["job"]["output"]
            config_path = Path(output["config_path"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            from export.model_crypto import model_names
            files = [config_path.parent / name for name in model_names(config)]
            if (output.get("verification") != "passed" or config["task"] != spec.task
                    or not files or any(not file.is_file() or file.stat().st_size == 0 for file in files)):
                raise RuntimeError(f"ONNX 자체 검증 또는 배포 계약 확인 실패: {output}")
            row["export"] = {"status": "passed", "backend": config["backend"],
                             "seconds": round(time.monotonic() - started, 3),
                             "graphs": len(files), "bytes": sum(file.stat().st_size for file in files)}
            row["stage"] = "onnx_inference"
            started = time.monotonic()
            deployed = run_job(bridge, "infer", args.timeout, **shared, images=images, weights=str(config_path),
                               device="cpu", runtime="onnxruntime", gradcam=False, **review)
            onnx_records = check_inference(deployed, images, spec.task)
            if model_group(spec) == "vmamba":
                if config.get("architecture") != spec.model_id:
                    raise RuntimeError("선택한 VMamba 모델과 ONNX의 모델 ID가 다릅니다.")
                if spec.task == "anomaly":
                    check_reconstruction(pt_records, onnx_records, config)
                    row["score_and_decision_parity"] = "passed"
            row["onnx_inference"] = {"status": "passed", "images": len(images),
                                     "seconds": round(time.monotonic() - started, 3)}
        finally:
            bridge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Persistent JSON report. Training artifacts are temporary.")
    parser.add_argument("--scratch", type=Path, help="Existing parent directory for per-model temporary files.")
    parser.add_argument("--model", action="append", help="Limit to a catalog ID. Repeat to select more.")
    parser.add_argument("--group", choices=("standard", "anomaly", "sam2", "large", "vmamba"),
                        help="Run a subset with common runtime or resource needs.")
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--partition", type=int, default=0, help="Zero-based partition index.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per real worker operation.")
    parser.add_argument("--device", default="cpu", help="Training device. Checkpoint and ONNX verification run on CPU.")
    parser.add_argument("--size", type=int, help="Override the fixture's model input setting for a diagnostic run.")
    parser.add_argument("--pretrained", action="store_true", help="Prefer the model's permitted installed pretrained assets.")
    parser.add_argument("--standard-sam2", action="store_true", help="Use SAM2's standard 1024-input training instead of the native-size option.")
    args = parser.parse_args()
    if not 1 <= args.threads <= 512 or args.timeout < 1 or not 0 <= args.partition < args.partitions:
        parser.error("invalid thread count, timeout or partition")
    specs = ModelRegistry.builtin().list(surface="desktop")
    known = {spec.model_id for spec in specs}
    if args.model and (unknown := set(args.model) - known):
        parser.error(f"unknown models: {', '.join(sorted(unknown))}")
    selected = [
        spec for spec in specs
        if (not args.model or spec.model_id in args.model) and (not args.group or model_group(spec) == args.group)
    ][args.partition::args.partitions]
    if not selected:
        parser.error("no catalog models match this selection")
    packages = ["torch", "torchvision", "onnx", "onnxruntime", "libreyolo", "SAM-2"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {"schema_version": 1, "platform": platform.platform(), "packages": versions,
              "registry_model_count": len(specs), "selected": [spec.model_id for spec in selected], "models": []}
    for spec in selected:
        row = {"model_id": spec.model_id, "task": spec.task, "stage": "train"}
        try:
            verify(spec, args, row)
            row.update(status="passed", stage="complete")
        except Exception as exc:
            row.update(status="failed", error=str(exc))
        print(f"{row['status']:6} {spec.model_id} {row['stage']} {row.get('error', '')[:300]}", flush=True)
        report["models"].append(row)
        write_json(args.report, report)
    return int(any(row["status"] != "passed" for row in report["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
