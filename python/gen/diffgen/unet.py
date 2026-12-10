"""Data Gen 생성 모델: 픽셀 공간 조건부 확산 U-Net (사전학습 가중치 없이 사용자 이미지로만 학습).

    입력 (채널 방향으로 붙임)
      x_t        : 노이즈가 섞인 이미지                         C채널
      known      : 바꾸지 않을 픽셀 (생성할 곳은 0)              C채널
      mask       : 생성할 곳 1, 유지할 곳 0                       1채널
    조건 (시간 임베딩에 더함)
      t          : 확산 단계
      region     : 영역 클래스  0 = 정상(주변처럼 채우기), 1..K = 불량 클래스, K+1 = 조건 없음
      image      : 이미지 클래스 0 = 조건 없음, 1..M = 분류 프로젝트 등의 이미지 단위 클래스
    출력: 노이즈 ε 예측 (C채널)

    같은 모델 하나가 두 가지를 한다.
      mask 전체 = 1  →  '유사한 이미지' 생성 (image 클래스로 종류 지정 가능)
      mask 일부      →  그 영역만 region 클래스의 불량(또는 정상)으로 채우기

    GroupNorm은 입력 전체를 평균하므로, 학습한 패치 크기의 창으로만 추론한다 (diffusion.tiled_sample).
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """정수 단계 t → 사인/코사인 임베딩 (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


def _groups(channels):
    return min(32, channels // 4) if channels >= 8 else 1


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout * 2)          # scale, shift (FiLM)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)                # 처음엔 항등 블록 → 안정적인 학습 시작
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    """가장 낮은 해상도에서만 쓰는 자기 주의 (패치 안의 먼 거리 관계: 칩 배열 등)."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        attn = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.out(attn.transpose(-1, -2).reshape(b, c, h, w))


class GenUNet(nn.Module):
    """해상도 단계마다 ResBlock 2개, 아래로 내려갈 때 2배 축소. 마지막 단계에 주의 블록."""

    def __init__(self, channels=1, base=64, mults=(1, 2, 2, 4), region_classes=1, image_classes=0,
                 attention=True, dropout=0.0):
        super().__init__()
        self.config = {"channels": channels, "base": base, "mults": list(mults), "region_classes": region_classes,
                       "image_classes": image_classes, "attention": attention, "dropout": dropout}
        self.channels = channels
        self.region_null = region_classes + 1            # 0 정상, 1..K 불량, K+1 조건 없음
        emb_dim = base * 4
        self.time = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.region = nn.Embedding(region_classes + 2, emb_dim)
        self.image = nn.Embedding(image_classes + 1, emb_dim)
        self.whole = nn.Embedding(2, emb_dim)            # 0 = 영역 생성, 1 = 전체 생성
        self.stem = nn.Conv2d(channels * 2 + 1, base, 3, padding=1)
        widths = [base * m for m in mults]
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        skips, cin = [base], base
        for level, width in enumerate(widths):
            blocks = nn.ModuleList()
            for _ in range(2):
                blocks.append(ResBlock(cin, width, emb_dim, dropout))
                cin = width
                skips.append(cin)
            self.down.append(blocks)
            last = level == len(widths) - 1
            self.downsample.append(nn.Identity() if last else nn.Conv2d(cin, cin, 3, stride=2, padding=1))
            if not last:
                skips.append(cin)
        self.mid1 = ResBlock(cin, cin, emb_dim, dropout)
        self.mid_attn = Attention(cin) if attention else nn.Identity()
        self.mid2 = ResBlock(cin, cin, emb_dim, dropout)
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for level, width in reversed(list(enumerate(widths))):
            blocks = nn.ModuleList()
            for _ in range(3):
                blocks.append(ResBlock(cin + skips.pop(), width, emb_dim, dropout))
                cin = width
            self.up.append(blocks)
            self.upsample.append(nn.Identity() if level == 0 else nn.Upsample(scale_factor=2, mode="nearest"))
        self.out_norm = nn.GroupNorm(_groups(cin), cin)
        self.out = nn.Conv2d(cin, channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.multiple = 2 ** (len(widths) - 1)           # 입력 가로·세로는 이 배수여야 한다

    def forward(self, x_t, known, mask, t, region, image, whole):
        emb = self.time(timestep_embedding(t, self.stem.out_channels))
        emb = emb + self.region(region) + self.image(image) + self.whole(whole)
        h = self.stem(torch.cat([x_t, known, mask], dim=1))
        hs = [h]
        for blocks, down in zip(self.down, self.downsample):
            for block in blocks:
                h = block(h, emb)
                hs.append(h)
            if not isinstance(down, nn.Identity):
                h = down(h)
                hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for blocks, up in zip(self.up, self.upsample):
            for block in blocks:
                h = block(torch.cat([h, hs.pop()], dim=1), emb)
            h = up(h)
        return self.out(F.silu(self.out_norm(h)))


def build_model(config):
    return GenUNet(**config)
