"""Built-in architectures with explicit packaged/local pretrained initialization.

Construction stays weight-free by default, including checkpoint restoration
and ONNX export. Only an explicit pretrained request may fetch weights.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F
from models.vmamba_catalog import BUILTIN_IDS as VMAMBA_IDS, HYBRID_IDS, MODELS as VMAMBA_MODELS, TASKS
from models.segmentation_models import MODEL_IDS as SEGMENT_CANDIDATES
from models.transformer_segmenters import (MASK2FORMER_DEFAULT_QUERIES, MODEL_IDS as TRANSFORMER_SEGMENT_IDS,
                                   TASK_HEADS, checkpoint_query_count)
from models.modern_segmentation import MODEL_IDS as MODERN_SEGMENT_IDS


@dataclass(frozen=True)
class BuiltinModelSpec:
    model_id: str
    task: str
    default_size: tuple[int, int]
    input_channels: tuple[int, ...]


BUILTIN_MODEL_SPECS = {
    "resnet18": BuiltinModelSpec("resnet18", "classify", (224, 224), (1, 3)),
    "resnet50": BuiltinModelSpec("resnet50", "classify", (224, 224), (1, 3)),
    "convnext_v1_tiny": BuiltinModelSpec("convnext_v1_tiny", "classify", (224, 224), (3,)),
    "deeplabv3plus_resnet34": BuiltinModelSpec("deeplabv3plus_resnet34", "segment", (512, 512), (3,)),
    "unet_resnet18": BuiltinModelSpec("unet_resnet18", "segment", (512, 512), (1, 3)),
    "dinov2_vits14": BuiltinModelSpec("dinov2_vits14", "segment", (392, 392), (1, 3)),
    # DINOv2 (자기지도 ViT, 패치 14px). 224·448은 14와 32의 공배수라 학습 화면의 입력 크기 단계(32)와 맞는다.
    "dinov2_vits14_cls": BuiltinModelSpec("dinov2_vits14_cls", "classify", (224, 224), (1, 3)),
    "dinov2_vitb14_cls": BuiltinModelSpec("dinov2_vitb14_cls", "classify", (224, 224), (1, 3)),
    "dinov2_vitl14_cls": BuiltinModelSpec("dinov2_vitl14_cls", "classify", (224, 224), (1, 3)),
    "siglip2_so400m_cls": BuiltinModelSpec("siglip2_so400m_cls", "classify", (384, 384), (1, 3)),
    "dinov2_vits14_seg": BuiltinModelSpec("dinov2_vits14_seg", "segment", (448, 448), (1, 3)),
    "dinov2_vitb14_seg": BuiltinModelSpec("dinov2_vitb14_seg", "segment", (448, 448), (1, 3)),
    "dinov2_vitb14_reg_seg": BuiltinModelSpec("dinov2_vitb14_reg_seg", "segment", (448, 448), (1, 3)),
    "dinov3_vitb16_seg": BuiltinModelSpec("dinov3_vitb16_seg", "segment", (448, 448), (1, 3)),
    # 초경량 U-Net: 사전학습 가중치 없이 처음부터 학습(라이선스 걱정 없음). 원본 해상도 패치 학습용.
    "unet_lite": BuiltinModelSpec("unet_lite", "segment", (256, 256), (1, 3)),
    "cracksegnet": BuiltinModelSpec("cracksegnet", "segment", (256, 256), (1, 3)),
    # 경량 사전학습 백본 U-Net: MobileNetV2(ImageNet) 인코더 + Lite 폭 디코더. 넓게 보면서 빠르다.
    "unet_mobilenetv2": BuiltinModelSpec("unet_mobilenetv2", "segment", (512, 512), (1, 3)),
}

# 사전학습 가중치가 없는 모델: '처음부터 학습'과 같은 모델의 로컬 체크포인트로만 시작한다.
for _model_id in SEGMENT_CANDIDATES:
    BUILTIN_MODEL_SPECS[_model_id] = BuiltinModelSpec(_model_id, "segment", (640, 640), (1, 3))
for _model_id in MODERN_SEGMENT_IDS:
    BUILTIN_MODEL_SPECS[_model_id] = BuiltinModelSpec(_model_id, "segment", (448, 448), (1, 3))
for _model_id in TRANSFORMER_SEGMENT_IDS:
    BUILTIN_MODEL_SPECS[_model_id] = BuiltinModelSpec(_model_id, "segment", (512, 512), (1, 3))
for _model_id in sorted(VMAMBA_IDS):
    _task = VMAMBA_MODELS[_model_id][1]
    _size = TASKS[_task][1]
    BUILTIN_MODEL_SPECS[_model_id] = BuiltinModelSpec(_model_id, _task, (_size, _size), (3, 1))
UNET_C2PSA_IDS = frozenset({"unet_lite", "unet_resnet18"})
SCRATCH_ONLY_MODELS = frozenset({"unet_lite", "cracksegnet"}) | (HYBRID_IDS & VMAMBA_IDS)

# 새로 학습하는 머리 부분(나머지는 사전학습 백본: 백본 학습률 배수·동결 대상)과,
# 클래스 순서가 다른 체크포인트로 추가 학습할 때 버리는 마지막 분류층.
HEAD_PREFIXES = {
    "dinov2_vits14": ("projections.", "fusion.", "detail.", "decoder.", "head."),
    "resnet18": ("fc.",), "resnet50": ("fc.",),
    "convnext_v1_tiny": ("classifier.",),
    "deeplabv3plus_resnet34": ("aspp.", "low_projection.", "decoder."),
    "unet_resnet18": ("dec", "head.", "c2psa."),
    "dinov2_vits14_cls": ("head.",), "dinov2_vitb14_cls": ("head.",),
    "dinov2_vitl14_cls": ("head.",), "siglip2_so400m_cls": ("head.",),
    "dinov2_vits14_seg": ("neck.", "detail", "fuse", "head."),
    "dinov2_vitb14_seg": ("neck.", "detail", "fuse", "head."),
    "dinov2_vitb14_reg_seg": ("neck.", "detail", "fuse", "head."),
    "dinov3_vitb16_seg": ("neck.", "detail", "fuse", "head."),
    "unet_lite": ("",),  # 사전학습 백본이 없어 전부 머리(같은 학습률)
    "cracksegnet": ("",),
    "unet_mobilenetv2": ("dec", "head."),
}
CLASS_HEAD_PREFIX = {
    "dinov2_vits14": "head.",
    "resnet18": "fc.", "resnet50": "fc.", "convnext_v1_tiny": "classifier.2.",
    "deeplabv3plus_resnet34": "decoder.6.", "unet_resnet18": "head.",
    "dinov2_vits14_cls": "head.", "dinov2_vitb14_cls": "head.",
    "dinov2_vitl14_cls": "head.", "siglip2_so400m_cls": "head.",
    "dinov2_vits14_seg": "head.", "dinov2_vitb14_seg": "head.", "dinov2_vitb14_reg_seg": "head.",
    "dinov3_vitb16_seg": "head.",
    "unet_lite": "head.", "unet_mobilenetv2": "head.",
    "cracksegnet": "head.",
}
HEAD_PREFIXES.update({model_id: ("dec.", "head.") for model_id in SEGMENT_CANDIDATES})
HEAD_PREFIXES["bisenetv2"] = ("net.head.", "net.aux")
HEAD_PREFIXES["stdc1"] = ("cp.arm16.", "cp.arm32.", "cp.conv_head32.", "cp.conv_head16.",
                          "cp.conv_avg.", "ffm.", "head.", "aux16.", "aux32.", "boundary.")
CLASS_HEAD_PREFIX.update({model_id: "head." for model_id in SEGMENT_CANDIDATES})
CLASS_HEAD_PREFIX["bisenetv2"] = ("net.head.", "net.aux2.", "net.aux3.", "net.aux4.", "net.aux5_4.")
CLASS_HEAD_PREFIX["stdc1"] = ("head.", "aux16.", "aux32.")

HEAD_PREFIXES.update({mid: ("projections.", "middle.", "expand.", "fusion.", "head.", "aux.") for mid in MODERN_SEGMENT_IDS})
HEAD_PREFIXES["eomt_dinov2_small"] = ("q.", "class_head.", "mask_head.", "upscale.", "detail.")
CLASS_HEAD_PREFIX.update({mid: ("fusion.head.", "head.head.", "aux.") for mid in MODERN_SEGMENT_IDS})
CLASS_HEAD_PREFIX["eomt_dinov2_small"] = ("q.", "class_head.", "detail.2.")

HEAD_PREFIXES["segformer_b2"] = ("net.decode_head.",)
HEAD_PREFIXES["mask2former_swin_small"] = ("net.model.pixel_level_module.decoder.",
                                           "net.model.transformer_module.", "net.class_predictor.")
for _model_id in TRANSFORMER_SEGMENT_IDS:
    CLASS_HEAD_PREFIX[_model_id] = tuple("net." + name for name in TASK_HEADS[_model_id])

# Pin a concrete revision rather than torchvision's mutable DEFAULT alias.
IMAGENET_WEIGHTS = {
    "resnet18": ("ResNet18_Weights", "IMAGENET1K_V1"),
    "resnet34": ("ResNet34_Weights", "IMAGENET1K_V1"),
    "resnet50": ("ResNet50_Weights", "IMAGENET1K_V2"),
    "convnext_tiny": ("ConvNeXt_Tiny_Weights", "IMAGENET1K_V1"),
    "mobilenet_v2": ("MobileNet_V2_Weights", "IMAGENET1K_V1"),
    "shufflenet_v2_x1_0": ("ShuffleNet_V2_X1_0_Weights", "IMAGENET1K_V1"),
}


def _torchvision_base(name, *, pretrained=False, weights_path=None):
    from torchvision import models
    from models.builtin_assets import builtin_asset_path

    if pretrained and weights_path:
        raise ValueError("ImageNet과 로컬 가중치를 동시에 지정할 수 없습니다")
    source = None
    provenance = {"source": "random", "backbone": name}
    if pretrained:
        enum, revision = IMAGENET_WEIGHTS[name]
        weights = getattr(getattr(models, enum), revision)
        key = {"resnet18": "resnet18", "resnet34": "resnet34", "resnet50": "resnet50",
               "convnext_tiny": "convnext_v1_tiny", "mobilenet_v2": "mobilenet_v2",
               "shufflenet_v2_x1_0": "shufflenet_v2_x1_0"}[name]
        source = builtin_asset_path(key)
        provenance.update(source="imagenet", weights=f"{enum}.{revision}", url=weights.url)
    elif weights_path:
        source = Path(weights_path)
        provenance.update(source="local_backbone", file=source.name)
    base = getattr(models, name)(weights=None)
    if source is not None:
        payload = torch.load(source, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        try:
            base.load_state_dict(state, strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"{name} 백본과 가중치 구조가 일치하지 않습니다: {source}") from exc
    base.weight_provenance = provenance
    return base

_GRADCAM_TARGET_LAYERS = {
    "resnet18": "layer4",
    "resnet50": "layer4",
    "convnext_v1_tiny": "features.7",
    "deeplabv3plus_resnet34": "layer4",
    "unet_resnet18": "enc4",
    "dinov2_vits14": "fusion",
    "dinov2_vits14_cls": "feature_map", "dinov2_vitb14_cls": "feature_map",  # 패치 토큰을 펼친 (B, D, h, w) 지도
    "dinov2_vitl14_cls": "feature_map", "siglip2_so400m_cls": "feature_map",
    "dinov2_vits14_seg": "neck", "dinov2_vitb14_seg": "neck", "dinov2_vitb14_reg_seg": "neck",
    "dinov3_vitb16_seg": "neck",
    "unet_lite": "e4",
    "cracksegnet": "up.4.fuse",
    "unet_mobilenetv2": "encoder.17",
}
_GRADCAM_TARGET_LAYERS.update({model_id: "dec.3" for model_id in SEGMENT_CANDIDATES})
_GRADCAM_TARGET_LAYERS.update(bisenetv2="net.bga", stdc1="ffm")


_GRADCAM_TARGET_LAYERS.update({mid: "backbone" for mid in MODERN_SEGMENT_IDS})


_GRADCAM_TARGET_LAYERS.update(segformer_b2="net.decode_head.linear_fuse",
                              mask2former_swin_small="net.model.pixel_level_module.decoder.mask_projection")


for _model_id in VMAMBA_IDS:
    HEAD_PREFIXES[_model_id] = ("",) if _model_id in HYBRID_IDS else ("head.", "decoder.", "detail.", "fuse.")
    CLASS_HEAD_PREFIX[_model_id] = "head."
    _GRADCAM_TARGET_LAYERS[_model_id] = "feature_map"


def get_builtin_spec(model_id: str) -> BuiltinModelSpec:
    try:
        return BUILTIN_MODEL_SPECS[model_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported built-in model adapter: {model_id}") from exc


def _replace_conv_in_channels(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    if in_channels == conv.in_channels:
        return conv
    replacement = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size,
                            conv.stride, conv.padding, dilation=conv.dilation,
                            groups=conv.groups, bias=conv.bias is not None,
                            padding_mode=conv.padding_mode)
    with torch.no_grad():
        if in_channels == 1 and conv.in_channels == 3:
            # Preserve the response to a gray image replicated across RGB.
            replacement.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        else:
            nn.init.kaiming_normal_(replacement.weight, mode="fan_out", nonlinearity="relu")
        if replacement.bias is not None:
            replacement.bias.copy_(conv.bias)
    return replacement


def _classification_model(model_id: str, num_classes: int, in_channels: int, **weights) -> nn.Module:
    if model_id == "resnet18":
        model = _torchvision_base("resnet18", **weights)
        model.conv1 = _replace_conv_in_channels(model.conv1, in_channels)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_id == "resnet50":
        model = _torchvision_base("resnet50", **weights)
        model.conv1 = _replace_conv_in_channels(model.conv1, in_channels)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_id == "convnext_v1_tiny":
        model = _torchvision_base("convnext_tiny", **weights)
        first = model.features[0][0]
        model.features[0][0] = _replace_conv_in_channels(first, in_channels)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if model_id.startswith("dinov2_"):
        return DinoV2Classifier(model_id.removeprefix("dinov2_").removesuffix("_cls"), num_classes, in_channels, **weights)
    if model_id == "siglip2_so400m_cls":
        from models.siglip2_classifier import SigLIP2Classifier
        return SigLIP2Classifier(num_classes, in_channels, **weights)
    raise ValueError(f"Unsupported classification adapter: {model_id}")


def _dinov2_backbone(variant, in_channels, *, pretrained=False, weights_path=None):
    """DINOv2 백본. pretrained면 공식 가중치(설치본·사용자 폴더), weights_path면 같은 키의 로컬 파일."""
    from models.builtin_assets import SOURCE_URLS, builtin_asset_path
    from models.dinov2 import VARIANTS, DinoV2ViT, load_pretrained

    if pretrained and weights_path:
        raise ValueError("공식 가중치와 로컬 가중치를 동시에 지정할 수 없습니다")
    backbone = DinoV2ViT(**VARIANTS[variant])
    provenance = {"source": "random", "backbone": f"dinov2_{variant}"}
    if pretrained:
        asset = f"dinov2_{variant}"
        load_pretrained(backbone, builtin_asset_path(asset))
        provenance.update(source="dinov2_lvd142m", weights=asset, url=SOURCE_URLS[asset])
    elif weights_path:
        load_pretrained(backbone, Path(weights_path))
        provenance.update(source="local_backbone", file=Path(weights_path).name)
    # 1채널(흑백): RGB 필터 합 → 회색을 RGB로 복제했을 때와 같은 응답 (ResNet과 같은 규칙)
    backbone.patch_embed.proj = _replace_conv_in_channels(backbone.patch_embed.proj, in_channels)
    backbone.weight_provenance = provenance
    return backbone


class DinoV2Classifier(nn.Module):
    """DINOv2 분류: [CLS 토큰, 패치 토큰 평균]을 이어 붙여 선형 분류 (DINOv2 선형 평가와 같은 특징)."""

    def __init__(self, variant: str, num_classes: int, in_channels: int = 3, **weights):
        super().__init__()
        self.backbone = _dinov2_backbone(variant, in_channels, **weights)
        self.weight_provenance = self.backbone.weight_provenance
        self.feature_map = nn.Identity()  # Grad-CAM이 붙는 (B, D, h, w) 패치 특징 지도
        self.head = nn.Linear(self.backbone.embed_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from models.dinov2 import tokens_to_map

        cls, patches, grid, _ = self.backbone(x)
        patch_map = self.feature_map(tokens_to_map(patches, grid))
        return self.head(torch.cat((cls, patch_map.mean(dim=(2, 3))), dim=1))


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 128):
        super().__init__()
        branches: list[nn.Module] = [
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                          nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        ]
        for dilation in (6, 12, 18):
            branches.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=dilation,
                          dilation=dilation, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)))
        self.branches = nn.ModuleList(branches)
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * len(branches), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


class DeepLabV3PlusResNet34(nn.Module):
    """A torchvision ResNet-34 encoder with an explicit V3+ ASPP decoder."""

    def __init__(self, num_classes: int, in_channels: int = 3, **weights):
        super().__init__()
        base = _torchvision_base("resnet34", **weights)
        self.weight_provenance = base.weight_provenance
        base.conv1 = _replace_conv_in_channels(base.conv1, in_channels)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.aspp = _ASPP(512, 128)
        self.low_projection = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(176, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_size = x.shape[-2:]
        x = self.stem(x)
        low = self.layer1(x)
        x = self.layer2(low)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.interpolate(self.aspp(x), size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat((x, self.low_projection(low)), dim=1))
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


def _unet_context(channels, enabled):
    if type(enabled) is not bool:
        raise ValueError("C2PSA 설정은 켜기 또는 끄기로 지정하세요.")
    if not enabled:
        return nn.Identity()
    from models.unet_attention import UNetC2PSA
    return UNetC2PSA(channels)


def checkpoint_c2psa(checkpoint):
    config = checkpoint.get("model_config") or {}
    flag = config.get("unet_c2psa", False)
    model_id = checkpoint.get("model_id") or config.get("model_id")
    if type(flag) is not bool or (flag and model_id not in UNET_C2PSA_IDS):
        raise ValueError("체크포인트의 U-Net C2PSA 설정을 확인하세요.")
    state = checkpoint.get("model_state_dict")
    if model_id in UNET_C2PSA_IDS and state is not None and flag != any(k.startswith("c2psa.") for k in state):
        raise ValueError("체크포인트의 C2PSA 설정과 가중치가 일치하지 않습니다.")
    return flag


class UNetResNet18(nn.Module):
    """U-Net decoder using the four spatial stages of a ResNet-18 encoder."""

    def __init__(self, num_classes: int, in_channels: int = 3, *, unet_c2psa=False, **weights):
        super().__init__()
        base = _torchvision_base("resnet18", **weights)
        self.weight_provenance = base.weight_provenance
        base.conv1 = _replace_conv_in_channels(base.conv1, in_channels)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.dec4 = _ConvBlock(512 + 256, 256)
        self.dec3 = _ConvBlock(256 + 128, 128)
        self.dec2 = _ConvBlock(128 + 64, 64)
        self.dec1 = _ConvBlock(64 + 64, 64)
        self.head = nn.Conv2d(64, num_classes, 1)
        self.c2psa = _unet_context(512, unet_c2psa)
        self.global_attention = unet_c2psa

    @staticmethod
    def _merge(x: torch.Tensor, skip: torch.Tensor, block: nn.Module) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat((x, skip), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_size = x.shape[-2:]
        stem = self.stem(x)
        e1 = self.enc1(self.pool(stem))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.c2psa(self.enc4(e3))
        y = self._merge(e4, e3, self.dec4)
        y = self._merge(y, e2, self.dec3)
        y = self._merge(y, e1, self.dec2)
        y = self._merge(y, stem, self.dec1)
        return self.head(F.interpolate(y, size=original_size, mode="bilinear", align_corners=False))


class DinoDetailSegmenter(nn.Module):
    """Fuse normalized patch features from blocks 3, 6, 9 and 12 with a full-resolution detail path."""

    LAYERS = (2, 5, 8, 11)
    global_attention = True
    backbone_lr_scale = 0.1

    def __init__(self, backbone, num_classes, in_channels, patch_size):
        super().__init__()
        self.backbone = backbone
        self.patch_size = patch_size
        self.weight_provenance = self.backbone.weight_provenance
        dim = self.backbone.embed_dim
        self.neck = nn.Sequential(nn.Conv2d(dim * len(self.LAYERS), 256, 1, bias=False),
                                  nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.detail1 = nn.Sequential(nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
                                     nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.detail2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                                     nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.fuse4 = _ConvBlock(256 + 64, 128)
        self.fuse2 = _ConvBlock(128 + 32, 64)
        self.head = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from models.dinov2 import tokens_to_map

        height, width = int(x.shape[-2]), int(x.shape[-1])  # 고정 크기 ONNX 추출에서도 상수
        # 먼저 백본 패치 크기의 배수로 채워(오른쪽·아래 0) 모든 경로를 같은 크기에서 계산하고, 마지막에 원래 크기로 자른다.
        # ViT 격자와 세부 경로의 출력 픽셀을 같은 좌표에 맞춘다.
        x = F.pad(x, (0, (-width) % self.patch_size, 0, (-height) % self.patch_size))
        _, _, grid, layers = self.backbone(x, layers=self.LAYERS)
        semantic = self.neck(torch.cat([tokens_to_map(tokens, grid) for tokens in layers], dim=1))
        half = self.detail1(x)
        quarter = self.detail2(half)
        y = F.interpolate(semantic, size=quarter.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse4(torch.cat((y, quarter), dim=1))
        y = F.interpolate(y, size=half.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse2(torch.cat((y, half), dim=1))
        y = F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return y[..., :height, :width]


class DinoV2Segmenter(DinoDetailSegmenter):
    def __init__(self, variant: str, num_classes: int, in_channels: int = 3, **weights):
        from models.dinov2 import PATCH_SIZE

        super().__init__(_dinov2_backbone(variant, in_channels, **weights), num_classes, in_channels, PATCH_SIZE)

    @contextmanager
    def prepare_onnx_export(self, input_shape):
        # ONNX opset 17 has no antialiased bicubic Resize. H/W are fixed at export,
        # so compute the official position table once while batch size stays dynamic.
        from models.dinov2 import PATCH_SIZE
        backbone = self.backbone
        if not backbone.num_register_tokens:
            yield
            return
        rows, cols = ((int(n) + PATCH_SIZE - 1) // PATCH_SIZE for n in input_shape[-2:])
        with torch.no_grad():
            position = backbone._position(rows, cols, backbone.pos_embed.dtype)
        backbone._export_position = position.detach()
        try:
            yield
        finally:
            backbone._export_position = None


class UNetMobileNetV2(nn.Module):
    """경량 사전학습 백본 U-Net: torchvision MobileNetV2(ImageNet) 인코더 + U-Net Lite 폭의 디코더.

        입력 ─▶ 1/2 (16ch) ─▶ 1/4 (24) ─▶ 1/8 (32) ─▶ 1/16 (96) ─▶ 1/32 (320)   ← MobileNetV2 features 0~17
                   │            │           │            │              │
                   └─ dec1 ◀── dec2 ◀───── dec3 ◀────── dec4 ◀──────────┘   1×1 합침 + 3×3 (폭 16·32·64·64)
        1/2 해상도 출력 ─▶ ×2 확대 = 원본 해상도

    · U-Net ResNet18처럼 1/32까지 내려가 넓게 본다(조각 판정 방지). Lite는 1/16·약 120px.
    · 깊이별 합성곱 인코더와 얇은 디코더라 3504×1504 CPU 4스레드 약 0.7초 (ResNet18 U-Net 약 2.5초).
    · MobileNetV3가 아니라 V2인 이유: V3의 SE 블록은 입력 전체를 평균한다. 패치로 학습하고 판정 영역 전체로
      추론하면(데스크톱·C++ 모두) 다른 함수가 된다. V2에는 전역 연산이 없어 패치 학습 = 전체 추론이다.
    · 마지막 1280ch 1×1 층(features 18)은 분류용이라 쓰지 않는다.
    """

    TAPS = (1, 3, 6, 13, 17)                 # 각 해상도 단계의 마지막 층
    CHANNELS = (16, 24, 32, 96, 320)
    WIDTHS = (16, 32, 64, 64)                # dec1..dec4 출력 폭

    def __init__(self, num_classes: int, in_channels: int = 3, **weights):
        super().__init__()
        base = _torchvision_base("mobilenet_v2", **weights)
        self.weight_provenance = base.weight_provenance
        features = base.features
        features[0][0] = _replace_conv_in_channels(features[0][0], in_channels)
        self.encoder = nn.Sequential(*list(features)[:self.TAPS[-1] + 1])

        def block(cin, cout, kernel=3):
            return nn.Sequential(nn.Conv2d(cin, cout, kernel, 1, kernel // 2, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        c, w = self.CHANNELS, self.WIDTHS
        self.dec4 = nn.Sequential(block(c[4] + c[3], w[3], 1), block(w[3], w[3]))
        self.dec3 = nn.Sequential(block(w[3] + c[2], w[2], 1), block(w[2], w[2]))
        self.dec2 = nn.Sequential(block(w[2] + c[1], w[1], 1), block(w[1], w[1]))
        self.dec1 = nn.Sequential(block(w[1] + c[0], w[0], 1), block(w[0], w[0]))
        self.head = nn.Conv2d(w[0], num_classes, 1)

    @staticmethod
    def _merge(x: torch.Tensor, skip: torch.Tensor, block: nn.Module) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat((x, skip), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        skips = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in self.TAPS:
                skips.append(x)
        y = self._merge(skips[4], skips[3], self.dec4)
        y = self._merge(y, skips[2], self.dec3)
        y = self._merge(y, skips[1], self.dec2)
        y = self._merge(y, skips[0], self.dec1)
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)


class UNetLite(nn.Module):
    """초경량 U-Net (약 0.36M 매개변수). 3500×1500 같은 큰 영상을 원본 해상도 그대로 CPU에서 분할한다.

        입력 ─▶ e1 s2 (c, 1/2) ─▶ e2 s2 (2c, 1/4) ─▶ e3 s2 (4c, 1/8) ─▶ e4 s2 (8c, 1/16)
                   │                  │                   │                   │
                   └── d1 ◀── 1×1 합침+3×3 ◀── d2 ◀── … ◀── d3 ◀──────────────┘
        1/2 해상도 출력 ─▶ ×2 확대 = 원본 해상도

    첫 stride-2 합성곱이 모든 픽셀을 보므로 1px 선도 지워지지 않는다. 원본 해상도에서는 계산보다 메모리가
    병목이라, 폭 8과 16의 속도가 같다(3504×1504, CPU 4스레드 약 245 ms) → 폭 16을 쓴다.
    """

    WIDTH = 16

    def __init__(self, num_classes: int, in_channels: int = 3, width: int = WIDTH, *, unet_c2psa=False):
        super().__init__()
        c = width

        def block(cin, cout, kernel=3, stride=1):
            return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.e1 = nn.Sequential(block(in_channels, c, 3, 2), block(c, c))
        self.e2 = nn.Sequential(block(c, 2 * c, 3, 2), block(2 * c, 2 * c))
        self.e3 = nn.Sequential(block(2 * c, 4 * c, 3, 2), block(4 * c, 4 * c))
        self.e4 = nn.Sequential(block(4 * c, 8 * c, 3, 2), block(8 * c, 8 * c))
        self.d3 = nn.Sequential(block(12 * c, 4 * c, 1), block(4 * c, 4 * c))
        self.d2 = nn.Sequential(block(6 * c, 2 * c, 1), block(2 * c, 2 * c))
        self.d1 = nn.Sequential(block(3 * c, c, 1), block(c, c))
        self.head = nn.Conv2d(c, num_classes, 1)
        self.c2psa = _unet_context(8 * c, unet_c2psa)
        self.global_attention = unet_c2psa
        self.weight_provenance = {"source": "random_init"}

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.c2psa(self.e4(e3))
        y = self.d3(torch.cat((self._up(e4, e3), e3), 1))
        y = self.d2(torch.cat((self._up(y, e2), e2), 1))
        y = self.d1(torch.cat((self._up(y, e1), e1), 1))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)


def build_builtin_model(model_id: str, num_classes: int, in_channels: int = 3, *,
                        pretrained: bool = False, backbone_weights=None,
                        mask2former_num_queries: int = MASK2FORMER_DEFAULT_QUERIES,
                        unet_c2psa: bool = False) -> nn.Module:
    """Construct the adapter; pretrained/local loading must be requested explicitly."""
    spec = get_builtin_spec(model_id)
    if type(unet_c2psa) is not bool or (unet_c2psa and model_id not in UNET_C2PSA_IDS):
        raise ValueError("C2PSA는 U-Net Lite와 U-Net ResNet18에서만 지원합니다.")
    if isinstance(num_classes, bool) or int(num_classes) != num_classes or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    if in_channels not in spec.input_channels:
        raise ValueError(f"{model_id} does not support {in_channels} input channels")
    from models.model_dependencies import require_model_runtime
    require_model_runtime(model_id)
    if model_id in VMAMBA_IDS:
        from models.vmamba import VMambaTask
        model = VMambaTask(model_id, int(num_classes), in_channels, pretrained=pretrained,
                           weights_path=backbone_weights)
    elif spec.task == "classify":
        model = _classification_model(model_id, int(num_classes), in_channels,
                                      pretrained=pretrained, weights_path=backbone_weights)
    elif model_id == "deeplabv3plus_resnet34":
        model = DeepLabV3PlusResNet34(int(num_classes), in_channels,
                                    pretrained=pretrained, weights_path=backbone_weights)
    elif model_id == "unet_resnet18":
        model = UNetResNet18(int(num_classes), in_channels, unet_c2psa=unet_c2psa,
                            pretrained=pretrained, weights_path=backbone_weights)
    elif model_id == "dinov2_vits14":
        from models.dinov2_segmentation import DinoV2Segmentation
        model = DinoV2Segmentation(int(num_classes), in_channels,
                                  pretrained=pretrained, weights_path=backbone_weights)
    elif model_id in TRANSFORMER_SEGMENT_IDS:
        from models.transformer_segmenters import TransformerSegmenter, load_local_tensors
        model = TransformerSegmenter(model_id, int(num_classes), in_channels,
                                     mask2former_num_queries=mask2former_num_queries)
        if pretrained:
            if model_id != "mask2former_swin_small" or backbone_weights is not None:
                raise ValueError("해당 사전학습 옵션을 사용할 수 없습니다. 로컬 가중치 또는 처음부터 학습을 선택하세요.")
            from models.builtin_assets import builtin_asset_path
            backbone_weights = builtin_asset_path("swin_small_imagenet")
        if backbone_weights is not None:
            model.initialize_from_weights(load_local_tensors(backbone_weights), backbone_weights)
            if pretrained:
                from models.builtin_assets import PINNED_SHA256, SOURCE_URLS
                model.weight_provenance.update(source="microsoft_swin_imagenet",
                                               url=SOURCE_URLS["swin_small_imagenet"],
                                               sha256=PINNED_SHA256[Path(backbone_weights).name])
    elif model_id in MODERN_SEGMENT_IDS:
        from models.modern_segmentation import build_modern_segmenter
        model = build_modern_segmenter(model_id, int(num_classes), in_channels, pretrained=pretrained, weights_path=backbone_weights)
    elif model_id in SEGMENT_CANDIDATES:
        from models.segmentation_models import build_segment_candidate
        model = build_segment_candidate(model_id, int(num_classes), in_channels,
                                        pretrained=pretrained, weights_path=backbone_weights)
    elif model_id == "unet_mobilenetv2":
        model = UNetMobileNetV2(int(num_classes), in_channels,
                                pretrained=pretrained, weights_path=backbone_weights)
    elif model_id == "cracksegnet":
        if pretrained or backbone_weights is not None:
            raise ValueError("CrackSegNet Studio는 공식 사전학습 가중치가 없습니다. 처음부터 학습하거나 Studio 학습 결과(.pt)를 사용하세요.")
        from models.cracksegnet import CrackSegNetStudio
        model = CrackSegNetStudio(int(num_classes), in_channels)
    elif model_id == "unet_lite":
        if pretrained or backbone_weights is not None:
            raise ValueError("초경량 U-Net은 사전학습 가중치가 없습니다. '처음부터 학습'을 선택하세요.")
        model = UNetLite(int(num_classes), in_channels, unet_c2psa=unet_c2psa)
    elif model_id == "dinov3_vitb16_seg":
        from models.dinov3_segmentation import DinoV3Backbone
        backbone = DinoV3Backbone(in_channels, pretrained=pretrained, weights_path=backbone_weights)
        model = DinoDetailSegmenter(backbone, int(num_classes), in_channels, backbone.patch_size)
    elif model_id in ("dinov2_vits14_seg", "dinov2_vitb14_seg", "dinov2_vitb14_reg_seg"):
        model = DinoV2Segmenter(model_id.removeprefix("dinov2_").removesuffix("_seg"), int(num_classes),
                                in_channels, pretrained=pretrained, weights_path=backbone_weights)
    else:
        raise ValueError(f"Unsupported segmentation adapter: {model_id}")

    # The desktop inference path consumes these attributes for every model.
    # Attach the same contract to fresh and checkpoint-loaded built-ins.
    model.task = spec.task
    model.in_channels = int(in_channels)
    model.num_classes = int(num_classes)
    if spec.task == "segment":
        model.normalization_mode = "imagenet"
    model.gradcam_target_layer = _GRADCAM_TARGET_LAYERS[model_id]
    # ViT는 주의(attention)가 입력 전체를 본다: 패치 학습 모델을 큰 영역에 한 번에 넣으면 학습과 다른 함수가 된다.
    # 추론 엔진은 이 표시가 있으면 학습한 패치 크기의 타일로 추론한다 (합성곱 모델은 한 번에).
    model.global_attention = getattr(model, "global_attention", False) or model_id.startswith("dinov2_")
    # ViT 미세조정은 합성곱보다 훨씬 작은 백본 학습률이 필요하다. 클래스당 10장 분류(20 epoch)에서
    # 백본 lr 1e-4(기본 배수 0.1)는 정확도가 우연 수준(0.33)으로 무너졌고, 1e-5(×0.1 더)는 0.97이었다.
    model.backbone_lr_scale = getattr(model, "backbone_lr_scale", 0.1 if model_id.startswith("dinov2_") else 1.0)
    return model


def make_builtin_checkpoint(model_id: str, model: nn.Module, *, num_classes: int,
                            input_size: int | Iterable[int] | None = None,
                            in_channels: int = 3, class_names: Iterable[str] = (),
                            tiling: dict | None = None) -> dict:
    """Create a self-describing checkpoint for the generic ONNX exporter.

    tiling: 패치 학습 모델의 타일 추론 규칙 (checkpoint.tiling_contract). None이면 전체 이미지 리사이즈.
    """
    spec = get_builtin_spec(model_id)
    if model.training:
        raise ValueError("model must be in eval mode before deployment checkpoint creation")
    size = list(spec.default_size if input_size is None else
                ((input_size, input_size) if isinstance(input_size, int) else input_size))
    if len(size) != 2 or any(isinstance(v, bool) or int(v) != v or int(v) < 32 for v in size):
        raise ValueError("input_size must contain two integers >= 32")
    class_names = list(class_names)
    if len(class_names) not in (0, num_classes):
        raise ValueError("class_names must be empty or match num_classes")
    payload = {
        "type": "builtin_model", "backend": "builtin", "model_id": model_id,
        "task": spec.task, "num_classes": int(num_classes), "in_channels": int(in_channels),
        "input_size": [int(size[0]), int(size[1])], "class_names": class_names,
        "model_state_dict": model.state_dict(),
        "model_config": {"model_id": model_id},
        "weight_provenance": dict(getattr(model, "weight_provenance", {})),
        "preprocessing": {"input_size": [int(size[0]), int(size[1])],
                           "in_channels": int(in_channels), "mean": [0.449] if in_channels == 1 else [0.485, 0.456, 0.406],
                           "std": [0.226] if in_channels == 1 else [0.229, 0.224, 0.225],
                           "resize": "bilinear", "resize_implementation": "opencv_linear_exact_v1",
                           "interpolation": "INTER_LINEAR_EXACT", "antialias": False,
                           "layout": "NCHW", "value_scale": 255.0,
                           "color_order": "GRAY" if in_channels == 1 else "RGB"},
    }
    if spec.task == "segment" and hasattr(model, "input_mean"):
        payload["preprocessing"].update(normalization_mode=model.normalization_mode,
                                        mean=list(model.input_mean), std=list(model.input_std))
    if model_id in UNET_C2PSA_IDS and getattr(model, "global_attention", False):
        payload["model_config"]["unet_c2psa"] = True
    if model_id == "mask2former_swin_small":
        payload["model_config"]["num_queries"] = checkpoint_query_count(payload)
    if tiling:
        if spec.task != "segment":
            raise ValueError("타일 추론은 분할 모델만 지원합니다")
        payload["tiling"] = dict(tiling)
        payload["preprocessing"]["tiling"] = dict(tiling)
    return payload


def load_builtin_checkpoint(checkpoint: dict) -> nn.Module:
    model_id = checkpoint.get("model_id") or (checkpoint.get("model_config") or {}).get("model_id")
    if not isinstance(model_id, str):
        raise ValueError("builtin checkpoint model_id is required")
    options = ({"mask2former_num_queries": checkpoint_query_count(checkpoint)}
               if model_id == "mask2former_swin_small" else {})
    if checkpoint_c2psa(checkpoint):
        options["unet_c2psa"] = True
    model = build_builtin_model(model_id, int(checkpoint["num_classes"]), int(checkpoint["in_channels"]), **options)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if model.task == "segment":
        from dataset.segmentation_normalization import checkpoint_normalization
        model.normalization_mode, model.input_mean, model.input_std = checkpoint_normalization(
            checkpoint, model.in_channels)
    model.weight_provenance = dict(checkpoint.get("weight_provenance", {}))
    return model.cpu().eval()
