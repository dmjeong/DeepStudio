"""DINOv3 ViT-B/16 patch features for the shared DeepStudio segmentation decoder."""

from pathlib import Path

from torch import nn
from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

from models.builtin_models import _replace_conv_in_channels
from models.transformer_segmenters import load_local_tensors


class DinoV3Backbone(nn.Module):
    def __init__(self, in_channels, *, pretrained=False, weights_path=None):
        super().__init__()
        if pretrained:
            raise ValueError("DINOv3 공식 백본은 사용 승인 후 로컬 가중치로 model.safetensors를 선택하세요.")
        cfg = DINOv3ViTConfig(hidden_size=768, intermediate_size=3072, num_attention_heads=12,
                              num_hidden_layers=12, num_register_tokens=4, patch_size=16,
                              layerscale_value=1e-5, layer_norm_eps=1e-5)
        self.net = DINOv3ViTModel(cfg)
        self.embed_dim = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.first_patch = 1 + cfg.num_register_tokens
        self.weight_provenance = {"source": "random", "backbone": "dinov3_vitb16"}
        if weights_path:
            if Path(weights_path).suffix.lower() != ".safetensors":
                raise ValueError("DINOv3 백본은 facebook/dinov3-vitb16-pretrain-lvd1689m의 model.safetensors를 선택하세요.")
            try:
                self.net.load_state_dict(load_local_tensors(weights_path), strict=True)
            except RuntimeError as exc:
                raise ValueError("DINOv3 ViT-B/16 백본과 가중치 구조가 일치하지 않습니다.") from exc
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
