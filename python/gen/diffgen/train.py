"""생성 모델 학습: 작업 공간 이미지 → runs/<run>/best.pt (EMA 가중치 + 설정 + 불량 모양 모음).

    매 step: 패치 배치 → 확산 손실 → AdamW → EMA(지수 이동 평균) 갱신
    매 val_every step: 고정 검증 패치(고정 노이즈·단계)의 손실 → 가장 낮을 때 best.pt, 항상 last.pt(이어학습용)

    검증: 'val' 이미지가 있으면 그 이미지, 없으면 학습 이미지의 고정 패치로 대신한다(과적합 감시는 약함 → 로그로 알림).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PatchSamples, detect_channels, shape_library
from .diffusion import TIMESTEPS, cosine_alpha_bar, training_loss
from .unet import build_model

FORMAT = "deepstudio-datagen-studio-v1"

DEFAULTS = {
    "patch": 128,          # 학습·생성 창 크기 (8의 배수). 미세 불량은 128, 넓은 질감·배열은 256
    "base": 64,            # U-Net 기본 채널 (64 ≈ 2천만 파라미터)
    "mults": [1, 2, 2, 4],
    "steps": 20000,
    "batch": 16,
    "lr": 2e-4,
    "ema": 0.999,
    "val_every": 500,
    "val_patches": 64,
    "dilation": 3,         # 불량 모양을 넓혀 생성 영역으로 쓰는 폭(px): 경계를 주변과 잇는 여유
    "flips": True,
    "device": "auto",
    "amp": True,
    "seed": 0,
    "workers": 0,
    "resume": False,
}


def resolve_device(name):
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA GPU를 찾을 수 없습니다. 장치를 auto 또는 cpu로 바꾸세요")
    return device


def _collate(rows):
    return {key: (torch.stack([r[key] for r in rows]) if torch.is_tensor(rows[0][key])
                  else torch.tensor([r[key] for r in rows], dtype=torch.long)) for key in rows[0]}


def _loss_batch(model, batch, alpha_bar, device, autocast):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with autocast:
        return training_loss(model, batch["x0"], batch["known"], batch["mask"], batch["region"],
                             batch["image"], batch["whole"], alpha_bar)


@torch.no_grad()
def validation_loss(model, loader, alpha_bar, device, autocast):
    """고정 노이즈·단계 → 매번 같은 문제로 비교 (학습 무작위성과 무관한 값)."""
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(1234)
    total = count = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        b = batch["x0"].shape[0]
        t = torch.randint(0, alpha_bar.numel(), (b,), generator=generator).to(device)
        noise = torch.randn(batch["x0"].shape, generator=generator).to(device)
        a = alpha_bar.to(device)[t].view(b, 1, 1, 1)
        x_t = a.sqrt() * batch["x0"] + (1 - a).sqrt() * noise
        with autocast:
            pred = model(x_t, batch["known"], batch["mask"], t, batch["region"], batch["image"], batch["whole"])
        error = (pred.float() - noise).pow(2).mean(dim=1, keepdim=True)
        m = batch["mask"]
        total += float(((error * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp_min(1)).sum())
        count += b
    model.train()
    return total / max(count, 1)


def train(workspace, run_dir, settings=None, *, log=print, progress=lambda step, total: None,
          cancelled=lambda: False, event=lambda name, args: None):
    """학습하고 best.pt 경로를 돌려준다. 취소하면 그때까지의 best/last를 남기고 InterruptedError."""
    cfg = {**DEFAULTS, **(settings or {})}
    patch = int(cfg["patch"])
    if patch < 32 or patch % 8:
        raise ValueError("패치 크기는 32 이상, 8의 배수여야 합니다")
    entries = [e for e in workspace.images if e["split"] == "train"]
    val_entries = [e for e in workspace.images if e["split"] == "val"]
    if not entries:
        raise ValueError("학습 이미지가 없습니다. 이미지 폴더를 추가하세요")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["device"])
    torch.manual_seed(int(cfg["seed"]))
    channels = detect_channels(entries + val_entries)
    classes, image_classes = workspace.classes, workspace.image_classes
    model_cfg = {"channels": channels, "base": int(cfg["base"]), "mults": list(cfg["mults"]),
                 "region_classes": len(classes), "image_classes": len(image_classes), "attention": True}
    common = dict(patch=patch, channels=channels, dilation=int(cfg["dilation"]), image_classes=image_classes)
    train_set = PatchSamples(workspace, entries, samples=int(cfg["steps"]) * int(cfg["batch"]),
                             flips=bool(cfg["flips"]), seed=int(cfg["seed"]), **common)
    if val_entries:
        val_set = PatchSamples(workspace, val_entries, samples=int(cfg["val_patches"]), flips=False, fixed=True,
                               seed=99, **common)
    else:
        val_set = PatchSamples(workspace, entries, samples=int(cfg["val_patches"]), flips=False, fixed=True,
                               seed=99, **common)
        log("  검증 이미지가 없어 학습 이미지의 고정 패치로 검증합니다 (과적합 감시가 약함). '검증'으로 몇 장 지정을 권장합니다.")
    loader = DataLoader(train_set, batch_size=int(cfg["batch"]), collate_fn=_collate, num_workers=int(cfg["workers"]),
                        pin_memory=device.type == "cuda", drop_last=True)
    val_loader = DataLoader(val_set, batch_size=min(16, int(cfg["batch"])), collate_fn=_collate)
    model = build_model(model_cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=0.0)
    total_steps = int(cfg["steps"])
    warmup = min(500, total_steps // 10 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    autocast = torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    alpha_bar = cosine_alpha_bar(TIMESTEPS).to(device)
    shapes = shape_library(workspace, entries)
    meta = {"format": FORMAT, "model": model_cfg, "patch": patch, "channels": channels, "classes": classes,
            "image_classes": image_classes, "dilation": int(cfg["dilation"]), "timesteps": TIMESTEPS,
            "settings": {k: v for k, v in cfg.items()}, "shapes": shapes,
            "train_images": len(entries), "val_images": len(val_entries),
            "labeled_images": sum(1 for e in entries if e.get("mask"))}
    start_step, best = 0, math.inf
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if cfg["resume"] and last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["meta"]["model"] != model_cfg or state["meta"]["patch"] != patch:
            raise ValueError("이어학습: 모델 구조·패치·클래스 구성이 저장된 학습과 다릅니다")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step, best = int(state["step"]), float(state["best"])
        log(f"  이어학습: {start_step} step부터")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"  Data Gen 학습: 이미지 {len(entries)}장(라벨 {meta['labeled_images']}장), 검증 {len(val_entries)}장, "
        f"불량 클래스 {len(classes)}개, 이미지 클래스 {len(image_classes)}개")
    log(f"  모델 {params:.1f}M 파라미터 · {'흑백' if channels == 1 else '컬러'} · 패치 {patch}px · 배치 {cfg['batch']} · "
        f"{total_steps} step · 장치 {device}{' (AMP ' + str(amp_dtype).split('.')[-1] + ')' if use_amp else ''}")

    def save(path, step):
        payload = {"meta": {**meta, "step": step, "best_val_loss": best}, "ema": ema.state_dict()}
        tmp = path.with_suffix(".tmp")
        torch.save(payload if path == best_path else {**payload, "model": model.state_dict(),
                                                       "optimizer": optimizer.state_dict(),
                                                       "scheduler": scheduler.state_dict(), "step": step,
                                                       "best": best}, tmp)
        tmp.replace(path)

    model.train()
    step, started, running = start_step, time.perf_counter(), []
    iterator = iter(loader)
    try:
        while step < total_steps:
            if cancelled():
                raise InterruptedError("학습 중단")
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            loss = _loss_batch(model, batch, alpha_bar, device, autocast)
            if not torch.isfinite(loss):
                raise FloatingPointError("손실이 NaN/Inf가 되었습니다. 학습률을 낮추세요")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                decay = min(float(cfg["ema"]), (1 + step) / (10 + step))
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            step += 1
            running.append(float(loss.detach()))
            progress(step, total_steps)
            if step % int(cfg["val_every"]) == 0 or step == total_steps:
                val = validation_loss(ema, val_loader, alpha_bar, device, autocast)
                improved = val < best
                if improved:
                    best = val
                    save(best_path, step)
                save(last_path, step)
                elapsed = time.perf_counter() - started
                left = elapsed / max(1, step - start_step) * (total_steps - step)
                log(f"  step {step}/{total_steps}  학습 손실 {np.mean(running):.4f}  검증 손실 {val:.4f}"
                    f"{'  ← best' if improved else ''}  남은 시간 약 {left / 60:.0f}분")
                event("gen_metrics", [step, float(np.mean(running)), val, best])
                running.clear()
    except InterruptedError:
        if step > start_step:
            save(last_path, step)
        log(f"  학습을 중단했습니다 ({step} step). 이어학습으로 계속할 수 있습니다.")
        raise
    if not best_path.is_file():
        save(best_path, step)
    (run_dir / "summary.json").write_text(json.dumps(
        {"step": step, "best_val_loss": best, "device": str(device), "seconds": time.perf_counter() - started,
         **{k: meta[k] for k in ("patch", "channels", "classes", "image_classes", "train_images", "val_images",
                                 "labeled_images")}}, ensure_ascii=False, indent=2), encoding="utf-8")
    return best_path


def load_generator(path, device="auto"):
    state = torch.load(path, map_location="cpu", weights_only=False)
    meta = state.get("meta", {})
    if meta.get("format") != FORMAT:
        raise ValueError("Data Gen 생성 모델 파일이 아닙니다")
    model = build_model(meta["model"])
    model.load_state_dict(state["ema"])
    device = resolve_device(device)
    return model.to(device).eval(), meta, device
