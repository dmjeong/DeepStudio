"""VMamba v2 backbones and DeepStudio's CNN + VSS hybrid.

Architecture and checkpoint layout: Liu et al., NeurIPS 2024,
github.com/MzeroMiko/VMamba (MIT, see licenses/VMamba-MIT.txt).
Implements the d_state=1, v05_noz variants. No Triton or custom ONNX op.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import StochasticDepth

from models.vmamba_catalog import MODELS, WEIGHTS


# Width, block depths, SS2D expansion, maximum drop-path rate.
CONFIG = {
    "vmamba_tiny": (96, (2, 2, 8, 2), 1, 0.2),
    "vmamba_small": (96, (2, 2, 15, 2), 2, 0.3),
    "vmamba_base": (128, (2, 2, 15, 2), 2, 0.6),
}


def affine_scan(a, b):
    """All h[i] = a[i] * h[i-1] + b[i], h[-1] = 0, along the last axis.

    Compose adjacent affine transforms, recursively scan the pairs, then
    recover the missing even states. Linear work and logarithmic graph depth.
    Avoid both dividing by tiny cumulative products and unrolling H*W steps.
    Only spatial dimensions are fixed at export. Batch remains symbolic.
    """
    length = int(b.shape[-1])
    if length == 1:
        return b
    end = length - length % 2
    even_a, even_b = a[..., :end:2], b[..., :end:2]
    odd_a, odd_b = a[..., 1::2], b[..., 1::2]
    odd = affine_scan(odd_a * even_a, odd_b + odd_a * even_b)
    even = even_b if end == 2 else torch.cat(
        (even_b[..., :1], even_b[..., 1:] + even_a[..., 1:] * odd[..., :-1]), -1)
    states = torch.stack((even, odd), -1).flatten(-2)
    if end != length:
        states = torch.cat((states, b[..., -1:] + a[..., -1:] * odd[..., -1:]), -1)
    return states


class SpatialNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Pointwise(nn.Linear):
    """Keep the upstream 2D parameter layout, export the projection as a 1×1 Conv."""
    def forward(self, x):
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)


class SS2D(nn.Module):
    def __init__(self, width, expansion):
        super().__init__()
        c = self.inner = width * expansion
        r = self.rank = math.ceil(width / 16)
        self.in_proj = Pointwise(width, c, bias=False)
        self.conv2d = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.x_proj_weight = nn.Parameter(torch.empty(4, r + 2, c).uniform_(-c**-.5, c**-.5))
        self.dt_projs_weight = nn.Parameter(torch.empty(4, c, r).uniform_(-r**-.5, r**-.5))
        dt = torch.empty(4, c).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_projs_bias = nn.Parameter(dt.expm1().log())
        self.A_logs = nn.Parameter(torch.zeros(4 * c, 1))
        self.Ds = nn.Parameter(torch.ones(4 * c))
        self.out_norm = SpatialNorm(c)
        self.out_proj = Pointwise(c, width, bias=False)

    def forward(self, x):
        x = F.silu(self.conv2d(self.in_proj(x)))
        batch, _, h, w = x.shape
        c, r = self.inner, self.rank
        paths = torch.stack((x.flatten(2), x.transpose(2, 3).flatten(2)), 1)
        paths = torch.cat((paths, paths.flip(-1)), 1)
        values = F.conv1d(paths.flatten(1, 2), self.x_proj_weight.reshape(4 * (r + 2), c, 1), groups=4)
        time, write, read = values.reshape(batch, 4, r + 2, -1).split((r, 1, 1), 2)
        time = F.conv1d(time.flatten(1, 2), self.dt_projs_weight.reshape(4 * c, r, 1), groups=4)
        # Keep long recurrences in FP32 even under AMP.
        delta = F.softplus(time.float().reshape(batch, 4, c, -1) + self.dt_projs_bias.float().unsqueeze(-1))
        a = torch.exp(-delta * self.A_logs.float().exp().reshape(4, c, 1))
        u = paths.float()
        states = affine_scan(a, delta * write.float() * u)
        y = states * read.float() + self.Ds.float().reshape(4, c, 1) * u
        y = y[:, :2] + y[:, 2:].flip(-1)
        merged = y[:, 0].reshape(batch, c, h, w) + y[:, 1].reshape(batch, c, w, h).transpose(2, 3)
        return self.out_proj(self.out_norm(merged).to(x.dtype))


class VSSBlock(nn.Module):
    def __init__(self, width, expansion, drop):
        super().__init__()
        self.norm = SpatialNorm(width)
        self.op = SS2D(width, expansion)
        self.norm2 = SpatialNorm(width)
        self.mlp = nn.Sequential(OrderedDict(fc1=Pointwise(width, 4 * width), act=nn.GELU(),
                                             fc2=Pointwise(4 * width, width)))
        self.drop_path = StochasticDepth(drop, "row")

    def forward(self, x):
        z = self.norm(x)
        if self.training and z.requires_grad and z.numel() >= 128 * 1024:
            x = x + self.drop_path(checkpoint(self.op, z, use_reentrant=False))
        else:
            x = x + self.drop_path(self.op(z))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class VMamba(nn.Module):
    def __init__(self, variant, channels):
        super().__init__()
        width, depths, expansion, drop = CONFIG[variant]
        self.widths = tuple(width * 2**i for i in range(4))
        # Placeholders preserve official channels-last checkpoint key numbering.
        self.patch_embed = nn.Sequential(
            nn.Conv2d(channels, width // 2, 3, 2, 1), nn.Identity(), SpatialNorm(width // 2),
            nn.Identity(), nn.GELU(), nn.Conv2d(width // 2, width, 3, 2, 1), nn.Identity(), SpatialNorm(width))
        self.layers = nn.ModuleList()
        rates = iter(torch.linspace(0, drop, sum(depths)).tolist())
        for i, (depth, dim) in enumerate(zip(depths, self.widths)):
            blocks = nn.Sequential(*(VSSBlock(dim, expansion, next(rates)) for _ in range(depth)))
            down = nn.Sequential(nn.Identity(), nn.Conv2d(dim, dim * 2, 3, 2, 1), nn.Identity(),
                                 SpatialNorm(2 * dim)) if i < 3 else nn.Identity()
            self.layers.append(nn.Sequential(OrderedDict(blocks=blocks, downsample=down)))
        self.final_norm = SpatialNorm(self.widths[-1])

    def forward(self, x):
        x = self.patch_embed(x)
        features = []
        for layer in self.layers:
            x = layer.blocks(x)
            features.append(x)
            x = layer.downsample(x)
        features[-1] = self.final_norm(features[-1])
        return features

    def load_imagenet(self, state):
        # Do not silently accept a partially matching backbone or a different VMamba variant.
        state = dict(state)
        for key in ("weight", "bias"):
            state.pop("classifier.head." + key, None)
            if "classifier.norm." + key in state:
                state["final_norm." + key] = state.pop("classifier.norm." + key)
        stem = "patch_embed.0.weight"
        if self.patch_embed[0].in_channels == 1 and stem in state and state[stem].shape[1] == 3:
            state[stem] = state[stem].sum(dim=1, keepdim=True)
        self.load_state_dict(state, strict=True)


def conv_block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class HybridBackbone(nn.Module):
    """Studio design: convolution at high resolution, two VSS blocks at stride 16."""
    widths = (32, 64, 128, 192)

    def __init__(self, channels):
        super().__init__()
        self.stem = conv_block(channels, 24, 2)
        self.stages = nn.ModuleList(
            nn.Sequential(conv_block(src, dst, 2), conv_block(dst, dst))
            for src, dst in zip((24, *self.widths), self.widths))
        self.stages[2].extend([VSSBlock(128, 1, 0.0), VSSBlock(128, 1, 0.05)])

    def forward(self, x):
        features = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


def make_backbone(model_id, channels, *, pretrained=False, weights_path=None):
    variant, _ = MODELS[model_id]
    if pretrained and weights_path:
        raise ValueError("사전학습과 로컬 백본 중 하나만 선택하세요.")
    if variant not in WEIGHTS:
        if pretrained or weights_path:
            raise ValueError("CNN + VSS는 처음부터 학습하거나 같은 모델의 학습 체크포인트를 사용하세요.")
        backbone = HybridBackbone(channels)
    else:
        backbone = VMamba(variant, channels)
    backbone.weight_provenance = {"source": "random", "backbone": variant}
    if pretrained:
        from models.builtin_assets import builtin_asset_path
        weights_path = builtin_asset_path(variant)
    if weights_path:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = payload.get("model", payload.get("state_dict", payload))
        try:
            backbone.load_imagenet(state)
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"{variant} 공식 백본과 가중치 구조가 일치하지 않습니다. {Path(weights_path).name}") from exc
        backbone.weight_provenance.update(source="imagenet" if pretrained else "local_backbone",
                                          file=Path(weights_path).name)
        if pretrained:
            backbone.weight_provenance["sha256"] = WEIGHTS[variant][1]
    return backbone


class VMambaTask(nn.Module):
    global_attention = True

    def __init__(self, model_id, num_classes, channels, **weights):
        super().__init__()
        self.backbone = make_backbone(model_id, channels, **weights)
        self.weight_provenance = self.backbone.weight_provenance
        self.classify = MODELS[model_id][1] == "classify"
        self.feature_map = nn.Identity()
        c4, c8, c16, c32 = self.backbone.widths
        if self.classify:
            self.head = nn.Linear(c32, num_classes)
        else:
            self.decoder = nn.ModuleList([conv_block(c32 + c16, 128), conv_block(128 + c8, 64),
                                          conv_block(64 + c4, 48)])
            self.detail = conv_block(channels, 24, 2)
            self.fuse = conv_block(48 + 24, 32)
            self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        features = self.backbone(x)
        y = self.feature_map(features[-1])
        if self.classify:
            return self.head(y.mean((2, 3)))
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            y = layer(torch.cat((_resize(y, skip), skip), dim=1))
        detail = self.detail(x)
        y = self.fuse(torch.cat((_resize(y, detail), detail), dim=1))
        return _resize(self.head(y), x)


def _resize(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


def initialize_dense(model, mode, weights_path, class_names):
    """Initialize the shared detector/reconstruction engine. Never accept partial backbones."""
    from models.builtin_assets import builtin_asset_path
    model_id = model.vmamba_model_id
    variant, task = MODELS[model_id]
    if mode == "vmamba_scratch":
        return False
    if mode == "vmamba_finetune":
        weights_path = builtin_asset_path(variant)
    elif mode != "vmamba_transfer" or not weights_path:
        raise ValueError("VMamba를 학습할 가중치를 선택하세요.")
    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in payload:
        origin = payload.get("model_id", "")
        if origin not in MODELS or MODELS[origin][0] != variant:
            raise ValueError("학습 체크포인트의 VMamba 백본이 다릅니다.")
        state = payload["model_state_dict"]
        if origin == model_id and (task == "anomaly" or list(payload.get("class_names", [])) == list(class_names)):
            model.load_state_dict(state, strict=True)
            source = "local_checkpoint"
        else:
            model.backbone.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("backbone.")},
                                           strict=True)
            source = "local_backbone"
    elif variant in WEIGHTS:
        model.backbone.load_imagenet(payload.get("model", payload.get("state_dict", payload)))
        source = "imagenet" if mode == "vmamba_finetune" else "local_backbone"
    else:
        raise ValueError("CNN + VSS에는 Studio 학습 체크포인트를 선택하세요.")
    model.backbone.weight_provenance.update(source=source, file=Path(weights_path).name)
    if mode == "vmamba_finetune":
        model.backbone.weight_provenance["sha256"] = WEIGHTS[variant][1]
    return True
