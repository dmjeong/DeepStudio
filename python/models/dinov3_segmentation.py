"""DINOv3 ViT-B/16 patch features for the shared DeepStudio segmentation decoder."""

from pathlib import Path

import torch
from torch import nn
from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

from models.builtin_models import _replace_conv_in_channels
from models.transformer_segmenters import load_local_tensors


def _meta_vitb16_state(state, net):
    """Translate the official Meta ViT-B/16 state into this Transformers backbone."""
    remaining = dict(state)
    mapped = {}
    width = net.config.hidden_size
    periods = remaining.pop("rope_embed.periods")
    expected = net.rope_embeddings.inv_freq.reciprocal().to(periods)
    if periods.shape != expected.shape or not torch.allclose(periods, expected, rtol=.005, atol=1e-6):
        raise ValueError("지원하는 ViT-B/16 위치 인코딩과 다른 백본입니다.")

    mapped["embeddings.cls_token"] = remaining.pop("cls_token")
    mapped["embeddings.register_tokens"] = remaining.pop("storage_tokens")
    mapped["embeddings.mask_token"] = remaining.pop("mask_token").unsqueeze(1)
    for param in ("weight", "bias"):
        mapped["embeddings.patch_embeddings." + param] = remaining.pop("patch_embed.proj." + param)
        mapped["norm." + param] = remaining.pop("norm." + param)

    for index in range(len(net.layer)):
        src, dst = f"blocks.{index}.", f"layer.{index}."
        for old, new in (("norm1", "norm1"), ("norm2", "norm2"), ("attn.proj", "attention.o_proj"),
                         ("mlp.fc1", "mlp.up_proj"), ("mlp.fc2", "mlp.down_proj")):
            for param in ("weight", "bias"):
                mapped[dst + new + "." + param] = remaining.pop(src + old + "." + param)
        for n in (1, 2):
            mapped[dst + f"layer_scale{n}.lambda1"] = remaining.pop(src + f"ls{n}.gamma")
        qkv = remaining.pop(src + "attn.qkv.weight")
        bias = remaining.pop(src + "attn.qkv.bias")
        mask = remaining.pop(src + "attn.qkv.bias_mask")
        if qkv.shape != (3 * width, width) or bias.shape != (3 * width,) or mask.shape != bias.shape:
            raise ValueError(f"{src}attention 크기가 ViT-B/16과 다릅니다.")
        # Meta's Linear multiplies the packed bias by this mask before projection.
        # Transformers omits the key bias entirely for the released Base backbone.
        q, k, v = (bias * mask).chunk(3)
        if torch.count_nonzero(k).item():
            raise ValueError(f"{src}attention key bias가 0이 아닙니다.")
        mapped[dst + "attention.q_proj.bias"] = q
        mapped[dst + "attention.v_proj.bias"] = v
        for name, weight in zip(("q_proj", "k_proj", "v_proj"), qkv.chunk(3)):
            mapped[dst + "attention." + name + ".weight"] = weight
    if remaining:
        raise ValueError(f"ViT-B/16에 없는 가중치 항목: {next(iter(remaining))}")
    return mapped


class DinoV3Backbone(nn.Module):
    def __init__(self, in_channels, *, pretrained=False, weights_path=None):
        super().__init__()
        if pretrained:
            raise ValueError("DINOv3 공식 백본은 사용 승인 후 로컬 가중치로 Meta ViT-B/16 .pth 또는 model.safetensors를 선택하세요.")
        cfg = DINOv3ViTConfig(hidden_size=768, intermediate_size=3072, num_attention_heads=12,
                              num_hidden_layers=12, num_register_tokens=4, patch_size=16,
                              layerscale_value=1e-5, layer_norm_eps=1e-5)
        self.net = DINOv3ViTModel(cfg)
        self.embed_dim = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.first_patch = 1 + cfg.num_register_tokens
        self.weight_provenance = {"source": "random", "backbone": "dinov3_vitb16"}
        if weights_path:
            if Path(weights_path).suffix.lower() not in {".pth", ".safetensors"}:
                raise ValueError("DINOv3 ViT-B/16 공식 백본 .pth 또는 model.safetensors를 선택하세요.")
            state = load_local_tensors(weights_path)
            try:
                if "patch_embed.proj.weight" in state:
                    state = _meta_vitb16_state(state, self.net)
                self.net.load_state_dict(state, strict=True)
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                raise ValueError(f"DINOv3 ViT-B/16 백본과 가중치 구조가 일치하지 않습니다: {exc}") from exc
            self.weight_provenance.update(source="local_backbone", file=Path(weights_path).name)
        stem = self.net.embeddings.patch_embeddings
        self.net.embeddings.patch_embeddings = _replace_conv_in_channels(stem, in_channels)

    def forward(self, image, layers=()):
        # The common decoder pads once. RoPE depends on this exact patch grid.
        tokens = self.net.embeddings(image)
        positions = self.net.rope_embeddings(image)
        features = []
        last = len(self.net.layer) - 1
        for index, block in enumerate(self.net.layer):
            tokens = block(tokens, position_embeddings=positions)
            if index in layers or index == last:
                normalized = self.net.norm(tokens)
                if index in layers:
                    features.append(normalized[:, self.first_patch:])
        grid = (image.shape[-2] // self.patch_size, image.shape[-1] // self.patch_size)
        return normalized[:, 0], normalized[:, self.first_patch:], grid, features
