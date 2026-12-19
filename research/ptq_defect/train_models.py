"""앱의 학습 경로(train_builtin)로 분할 모델을 학습하고 FP32 배포 모델(ONNX + JSON)로 내보낸다.

    모델   unet_resnet18     ImageNet 사전학습 (torchvision)
           unet_mobilenetv2  ImageNet 사전학습 (torchvision)
           vmamba_cnn_seg    CNN + VSS ×2, 처음부터 (VMamba 공식 가중치는 이 환경에서 받을 수 없었다)

    공통   원본 크기 학습 (640×232 → 입력 640×256), ce_dice + sqrt 가중치, AdamW, cosine
           검증 분할로 Best 선택 (앱 기본 기준)

    사용   DVS_BUILTIN_ASSETS_DIR=<가중치 폴더> python train_models.py <data>/app <out> --models unet_resnet18 --epochs 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "gui"), str(ROOT / "python")]

# 모델별 학습 설정: 사전학습 백본은 백본 학습률을 낮추고(0.1배), 처음부터 학습하는 모델은 그대로
PRESETS = {
    "unet_resnet18": {"pretrained": True, "learning_rate": 1e-3, "backbone_lr_mult": 0.1},
    "unet_mobilenetv2": {"pretrained": True, "learning_rate": 1e-3, "backbone_lr_mult": 0.1},
    "vmamba_cnn_seg": {"pretrained": False, "learning_rate": 1e-3, "backbone_lr_mult": 1.0},
    "unet_lite": {"pretrained": False, "learning_rate": 2e-3, "backbone_lr_mult": 1.0},
}


def seed_everything(seed):
    """학습 시드 반복용: 가중치 초기화·배치 순서(torch), 증강 뒤집기(random), 패치 추출(numpy)을 모두 고정."""
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(model_id, data, out, epochs, batch, threads, log, seed=None):
    import torch
    from train.train_builtin import train_builtin
    torch.set_num_threads(threads)
    if seed is None:
        torch.manual_seed(0)          # 첫 실행(시드 0)과 같은 동작: torch만 고정
    else:
        seed_everything(seed)
    preset = PRESETS[model_id]
    run = out / model_id
    # 프로세스가 중간에 끊겼으면(작업 프로세스 재시작 등) 마지막 에폭의 last.pt에서 이어 학습한다.
    # train_builtin은 resume과 사전학습 시작을 함께 받지 않는다 (가중치는 last.pt에 이미 들어 있음).
    last = run / "last.pt"
    resume = last if last.is_file() else None
    if resume:
        log(f"이어 학습: {last}")
    started = time.perf_counter()
    best = train_builtin(
        model_id, data, num_classes=2, in_channels=3, epochs=epochs, batch_size=batch,
        learning_rate=preset["learning_rate"], backbone_lr_mult=preset["backbone_lr_mult"],
        pretrained=preset["pretrained"] and resume is None, resume=resume,
        original_size_training=True, segmentation_loss="ce_dice",
        class_weights="sqrt", class_names=["background", "defect"], output_dir=run, device="cpu",
        num_workers=0, horizontal_flip=0.5, rotation=0.0, color_jitter=0.1, log=log)
    seconds = time.perf_counter() - started
    return best, seconds


def export_one(best, out, log):
    from export.export_onnx import export_checkpoint
    target = out / "fp32" / "model.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    export_checkpoint(str(best), str(target), verify=True, log=log)
    return target.with_suffix(".json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="앱 형식 데이터 (images|masks/train|val)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(PRESETS))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None,
                        help="학습 시드 (없으면 첫 실행과 같이 torch만 0으로 고정)")
    args = parser.parse_args()
    for model_id in args.models:
        out = args.out / model_id
        out.mkdir(parents=True, exist_ok=True)
        log_file = (out / "train.log").open("a", encoding="utf-8")

        def log(message, stream=log_file):
            stream.write(f"{message}\n")
            stream.flush()

        best, seconds = train_one(model_id, args.data, args.out, args.epochs, args.batch, args.threads, log,
                                  seed=args.seed)
        config = export_one(best, out, log)
        record = {"model": model_id, "best": str(best), "fp32_json": str(config), "train_seconds": seconds,
                  "epochs": args.epochs, "batch": args.batch, "threads": args.threads,
                  "seed": 0 if args.seed is None else args.seed, "seeded": "torch" if args.seed is None else "torch+random+numpy",
                  **PRESETS[model_id]}
        (out / "trained.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
