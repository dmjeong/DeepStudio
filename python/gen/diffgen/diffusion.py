"""확산 과정: 학습 손실과 DDIM 샘플링 (창 단위 타일 합성으로 어떤 크기든 생성).

    학습   x0 ─(단계 t의 노이즈 ε 섞기)─▶ x_t ─U-Net─▶ ε̂      손실 = 생성 영역의 (ε̂ - ε)²
    생성   x_T(순수 노이즈) ─DDIM 50단계─▶ x0                  유지 영역은 원본 그대로

    큰 이미지 (예: 3504×1504)
        매 단계마다 학습 패치 크기 창을 겹치며 밀고, 창별 ε̂를 가중 평균 (가장자리 가중치 낮음)
        → 학습과 같은 크기로만 계산 (GroupNorm 일치) + 이음매 없음 + 메모리 일정
"""

from __future__ import annotations

import math

import numpy as np
import torch

TIMESTEPS = 1000


def cosine_alpha_bar(steps=TIMESTEPS):
    """누적 신호 비율 ᾱ_t (Nichol & Dhariwal 코사인 스케줄). index 0 = 거의 깨끗, steps-1 = 거의 노이즈."""
    s = 0.008
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = (f / f[0])[1:]
    return alpha_bar.clamp(1e-5, 0.9999).float()


def training_loss(model, x0, known, mask, region, image, whole, alpha_bar, *, outside_weight=0.05):
    """생성 영역 평균 오차 + 유지 영역 오차의 작은 가중합.

    작은 불량(몇십 픽셀)도 패치 전체 평균에 묻히지 않도록 영역 면적으로 나눈다.
    """
    b = x0.shape[0]
    t = torch.randint(0, alpha_bar.numel(), (b,), device=x0.device)
    a = alpha_bar.to(x0.device)[t].view(b, 1, 1, 1)
    noise = torch.randn_like(x0)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    pred = model(x_t, known, mask, t, region, image, whole)
    error = (pred.float() - noise).pow(2).mean(dim=1, keepdim=True)
    inside = (error * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1)
    outside = (error * (1 - mask)).sum(dim=(1, 2, 3)) / (1 - mask).sum(dim=(1, 2, 3)).clamp_min(1)
    return (inside + outside_weight * outside).mean()


def window_origins(length, size, stride):
    if length <= size:
        return [0]
    origins = list(range(0, length - size + 1, stride))
    if origins[-1] != length - size:
        origins.append(length - size)
    return origins


def shifted_origins(length, size, stride, shift):
    """창 시작 위치를 shift만큼 밀어 둔 배치 (양 끝 포함 → 빈틈 없이 덮음). 단계마다 shift를 바꿔 이음매를 흩뜨린다."""
    if length <= size:
        return [0]
    origins = {min(max(0, o - shift), length - size) for o in range(0, length + shift, stride)}
    return sorted(origins | {0, length - size})


def _blend_weight(size, device):
    """창 가장자리일수록 작은 가중치 (겹친 창의 평균에서 이음매가 보이지 않게)."""
    ramp = torch.minimum(torch.arange(size, device=device) + 1, torch.arange(size, device=device).flip(0) + 1)
    ramp = (ramp.float() / max(1, size // 4)).clamp(max=1.0)
    return (ramp[:, None] * ramp[None, :]).clamp_min(1e-3)


@torch.no_grad()
def tiled_sample(model, known, mask, *, region=0, image=0, whole=False, window, steps=50, alpha_bar=None,
                 start=None, strength=1.0, guidance=1.0, generator=None, batch=8, progress=None,
                 cancelled=lambda: False, stride=None, eta=1.0):
    """DDIM 샘플링 (기본 η=1, 확률적). known/mask: (1, C, H, W) / (1, 1, H, W) 텐서, [-1, 1] 값.

    start + strength < 1  → 실제 이미지에 그만큼 노이즈를 섞고 거기서부터 복원 (유사 이미지 '변형')
    guidance > 1          → 조건 없는 예측과의 차이를 키워 클래스 특징을 강하게 (classifier-free guidance)
    eta                   → 1(기본): 매 단계 새 노이즈를 섞는 확률적 샘플링. 0(결정적 DDIM)은 적은 데이터로 학습한
                            모델에서 처음부터 생성할 때 잡음이 남는 표본이 많았다 (합성 트레이 실험: 6장 중 3장)
    stride                → 창 간격 (기본 창의 1/2). 단계마다 창 배치를 무작위로 밀어
                            창 경계가 늘 같은 곳에 생기지 않게 한다 (고정 배치는 사각 블록 무늬가 남았다)
    """
    device = known.device
    alpha_bar = (alpha_bar if alpha_bar is not None else cosine_alpha_bar()).to(device)
    _, c, height, width = known.shape
    if height < window or width < window:
        raise ValueError(f"생성 영역({width}×{height})이 학습 창({window})보다 작습니다")
    total = alpha_bar.numel()
    first = max(1, min(total, int(round(total * float(strength)))))
    times = np.linspace(first - 1, 0, max(1, min(steps, first))).round().astype(int)
    times = list(dict.fromkeys(times.tolist()))
    noise = torch.randn(known.shape, generator=generator, device="cpu").to(device)
    if start is not None and first < total:
        a = alpha_bar[times[0]]
        x = a.sqrt() * start + (1 - a).sqrt() * noise
    else:
        x = noise
    stride = max(8, int(stride or window // 2))
    weight = _blend_weight(window, device)
    known_in = known * (1 - mask)
    region_t = torch.full((1,), int(region), device=device, dtype=torch.long)
    image_t = torch.full((1,), int(image), device=device, dtype=torch.long)
    whole_t = torch.full((1,), int(bool(whole)), device=device, dtype=torch.long)
    null_region = torch.full((1,), model.region_null, device=device, dtype=torch.long)
    null_image = torch.zeros(1, device=device, dtype=torch.long)
    use_guidance = guidance != 1.0
    for index, t in enumerate(times):
        if cancelled():
            raise InterruptedError("생성 중단")
        sy, sx = (int(v) for v in torch.randint(0, stride, (2,), generator=generator))
        boxes = [(y, x0) for y in shifted_origins(height, window, stride, sy)
                 for x0 in shifted_origins(width, window, stride, sx)]
        eps = torch.zeros_like(x)
        norm = torch.zeros((1, 1, height, width), device=device)
        for start_box in range(0, len(boxes), batch):
            chunk = boxes[start_box:start_box + batch]
            def crop(tensor):
                return torch.cat([tensor[:, :, y:y + window, x0:x0 + window] for y, x0 in chunk])
            xs, ks, ms = crop(x), crop(known_in), crop(mask)
            n = len(chunk)
            tt = torch.full((n,), int(t), device=device, dtype=torch.long)
            pred = model(xs, ks, ms, tt, region_t.expand(n), image_t.expand(n), whole_t.expand(n)).float()
            if use_guidance:
                base = model(xs, ks, ms, tt, null_region.expand(n), null_image.expand(n), whole_t.expand(n)).float()
                pred = base + guidance * (pred - base)
            for (y, x0), p in zip(chunk, pred):
                eps[:, :, y:y + window, x0:x0 + window] += p * weight
                norm[:, :, y:y + window, x0:x0 + window] += weight
        eps = eps / norm
        a = alpha_bar[t]
        x0_pred = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        # 자른 x0에 맞는 ε로 다시 계산한다. 노이즈가 큰 초기 단계는 x0 추정이 [-1,1]을 크게 넘는데,
        # 자르기 전 ε를 그대로 쓰면 x0와 ε가 어긋나 마지막까지 잡음이 남았다 (처음부터 생성이 지글지글).
        eps = (x - a.sqrt() * x0_pred) / (1 - a).sqrt().clamp_min(1e-8)
        if index + 1 < len(times):
            a_next = alpha_bar[times[index + 1]]
            # η=0: 결정적 DDIM, η=1: 매 단계 새 노이즈를 섞는 DDPM과 같은 확률적 샘플링
            sigma = float(eta) * ((1 - a_next) / (1 - a)).sqrt() * (1 - a / a_next).clamp_min(0).sqrt()
            x = a_next.sqrt() * x0_pred + (1 - a_next - sigma ** 2).clamp_min(0).sqrt() * eps
            if eta:
                x = x + sigma * torch.randn(x.shape, generator=generator, device="cpu").to(device)
        else:
            x = x0_pred
        # 유지 영역은 매 단계 원본으로 되돌린다 (경계가 원본과 자연스럽게 이어지도록)
        if index + 1 < len(times):
            a_next = alpha_bar[times[index + 1]]
            known_noisy = a_next.sqrt() * known + (1 - a_next).sqrt() * torch.randn(
                known.shape, generator=generator, device="cpu").to(device)
            x = mask * x + (1 - mask) * known_noisy
        if progress:
            progress(index + 1, len(times))
    return mask * x + (1 - mask) * known
