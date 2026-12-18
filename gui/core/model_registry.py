"""모델 팩과 기본 모델을 하나의 선언형 등록부로 관리한다.

이 모듈은 Qt, PyTorch, Docker에 의존하지 않는다. 따라서 데스크톱 UI, 로컬 웹 API,
Windows worker와 나중에 추가할 Docker worker가 같은 모델 계약을 읽을 수 있다.

등록부에 모델을 추가하는 것과 해당 모델의 학습/ONNX/C#/C++ 검증을 완료하는 것은
별개의 상태다. 검증되지 않은 모델을 화면에서 사용할 수 있다고 표시하지 않도록
``release_status``를 명시적으로 보관한다.
"""

from __future__ import annotations

import json
import os
import re
import stat
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from model_runtime.special_contracts import (
    validate_container_entrypoint,
    validate_special_assets,
    validate_special_manifest,
)

MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,79}$")
WINDOWS_RESERVED_MODEL_IDS = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
})
PACK_SUFFIX = ".dvmodel"
SUPPORTED_TASKS = frozenset({"classify", "anomaly", "detect", "segment"})
SUPPORTED_RUNTIMES = frozenset({"windows_native", "onnx", "container"})
SUPPORTED_STATUSES = frozenset({
    "requested", "scoped", "runtime_verified", "trained_verified",
    "export_verified", "sdk_verified", "release_ready",
})
STATUS_ORDER = {
    "requested": 0, "scoped": 1, "runtime_verified": 2,
    "trained_verified": 3, "export_verified": 4, "sdk_verified": 5,
    "release_ready": 6,
}


class ModelRegistryError(ValueError):
    """모델 정의나 모델 팩이 계약을 위반할 때 발생하는 오류."""


def default_installed_model_root(state_dir: str | Path | None = None) -> Path:
    """Return the per-user offline model-pack directory.

    The environment override is useful for portable installs and CI.  The
    web app passes its state directory so tests and portable copies stay
    self-contained; a normal desktop install uses the platform user-data
    directory and never writes below Program Files.
    """
    override = os.environ.get("DEEP_STUDIO_MODEL_ROOT", "").strip()
    if override:
        root = Path(override).expanduser()
    elif state_dir is not None:
        root = Path(state_dir).expanduser() / "models"
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DeepVisionStudio" / "models"
    else:
        root = Path.home() / ".local" / "share" / "DeepVisionStudio" / "models"
    if not root.is_absolute():
        raise ModelRegistryError("installed model root must be an absolute path")
    if root.exists() and root.is_symlink():
        raise ModelRegistryError("installed model root cannot be a symlink")
    return root.resolve()


def installed_model_path(model_id: str, root: str | Path | None = None) -> Path | None:
    """Resolve the active installed version for a model without loading code."""
    if not isinstance(model_id, str) or not MODEL_ID_RE.fullmatch(model_id):
        return None
    base = default_installed_model_root() if root is None else Path(root).expanduser()
    if not base.is_absolute() or (base.exists() and base.is_symlink()):
        return None
    base = base.resolve()
    model_dir = base / model_id
    return _active_installed_version(model_dir)


def _active_installed_version(model_dir: Path) -> Path | None:
    """Return a pointer-selected version without following pack symlinks."""
    if not model_dir.is_dir() or model_dir.is_symlink():
        return None
    model_root = model_dir.resolve()
    selected: Path | None = None
    pointer = model_dir / "current.json"
    if pointer.is_file() and not pointer.is_symlink():
        try:
            value = json.loads(pointer.read_text(encoding="utf-8"))
            candidate = Path(value.get("path", "")).expanduser()
            if (candidate.is_absolute() and not candidate.is_symlink() and
                    candidate.parent == model_root and candidate.is_dir()):
                selected = candidate
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            selected = None
    if selected is None:
        versions = sorted(path for path in model_dir.iterdir()
                          if path.is_dir() and not path.is_symlink())
        selected = versions[-1] if versions else None
    if selected is None or selected.parent != model_root or selected.is_symlink():
        return None
    manifest = selected / "manifest.json"
    return selected if manifest.is_file() and not manifest.is_symlink() else None


@dataclass(frozen=True)
class ModelSpec:
    """모델 하나의 UI/학습/배포 계약을 설명하는 불변 정의."""

    model_id: str
    family: str
    variant: str
    task: str
    runtimes: tuple[str, ...]
    capabilities: frozenset[str]
    input_size: tuple[int, int]
    input_channels: tuple[int, ...] = (3,)
    release_status: str = "requested"
    pretrained_asset: str = ""
    notes: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_model_spec(self)

    @property
    def display_name(self) -> str:
        return f"{self.family} {self.variant}".strip()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["runtimes"] = list(self.runtimes)
        value["capabilities"] = sorted(self.capabilities)
        value["input_size"] = list(self.input_size)
        value["input_channels"] = list(self.input_channels)
        return value


def _positive_pair(value: Any, name: str) -> tuple[int, int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ModelRegistryError(f"{name} must contain [height, width]")
    if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value):
        raise ModelRegistryError(f"{name} must contain positive integers")
    return int(value[0]), int(value[1])


def validate_model_spec(spec: ModelSpec) -> None:
    if (not isinstance(spec.model_id, str) or not MODEL_ID_RE.fullmatch(spec.model_id) or
            spec.model_id.casefold() in WINDOWS_RESERVED_MODEL_IDS):
        raise ModelRegistryError(f"invalid model id: {spec.model_id!r}")
    if spec.task not in SUPPORTED_TASKS:
        raise ModelRegistryError(f"unsupported task: {spec.task}")
    if not spec.runtimes or any(runtime not in SUPPORTED_RUNTIMES for runtime in spec.runtimes):
        raise ModelRegistryError(f"unsupported runtime in {spec.model_id}")
    if not spec.capabilities or any(not isinstance(item, str) or not item for item in spec.capabilities):
        raise ModelRegistryError(f"capabilities required for {spec.model_id}")
    _positive_pair(spec.input_size, "input_size")
    if not spec.input_channels or any(channel not in (1, 3) for channel in spec.input_channels):
        raise ModelRegistryError(f"input_channels must contain 1 or 3: {spec.model_id}")
    if spec.release_status not in SUPPORTED_STATUSES:
        raise ModelRegistryError(f"unsupported release status: {spec.release_status}")
    if spec.family in {"Re-DETR v4", "SAM2"}:
        try:
            manifest = spec.to_dict()
            manifest.update(spec.metadata)
            validate_special_manifest(manifest)
        except ValueError as exc:
            raise ModelRegistryError(str(exc)) from exc
    if "container" in spec.runtimes:
        try:
            validate_container_entrypoint(spec.metadata)
        except ValueError as exc:
            raise ModelRegistryError(str(exc)) from exc


def builtin_model_specs() -> tuple[ModelSpec, ...]:
    """사용자가 요구한 설치본 기본 모델군의 등록 목록.

    기본 목록의 각 모델은 Windows 내장 실행 경로를 제품 계약으로 가진다. ``requested``
    상태는 이 계약의 구현·학습·ONNX 인수가 아직 끝나지 않았음을 뜻할 뿐, Docker 모델
    팩을 설치해야 한다는 뜻이 아니다. Docker는 이 목록 밖의 사용자가 추가한 모델에만
    쓴다. ``ModelRegistry.available``는 release-ready 모델만 반환한다.
    """

    common = frozenset({"train", "infer", "export_onnx", "csharp", "cpp"})
    specs: list[ModelSpec] = [
        ModelSpec("efficientnet_b0", "EfficientNet", "B0", "classify", ("windows_native", "onnx"), common, (224, 224), (1, 3), "sdk_verified"),
        ModelSpec("efficientnet_b1", "EfficientNet", "B1", "classify", ("windows_native", "onnx"), common, (240, 240), (1, 3), "sdk_verified", notes="224x224는 별도 학습 프로필"),
        ModelSpec("resnet18", "ResNet", "18", "classify", ("windows_native", "onnx"), common, (224, 224), (1, 3), "export_verified", pretrained_asset="ResNet18_Weights.IMAGENET1K_V1", notes="ImageNet 다운로드/캐시 또는 로컬 가중치"),
        ModelSpec("resnet50", "ResNet", "50", "classify", ("windows_native", "onnx"), common, (224, 224), (1, 3), "export_verified", pretrained_asset="ResNet50_Weights.IMAGENET1K_V2", notes="ImageNet 다운로드/캐시 또는 로컬 가중치"),
        ModelSpec("convnext_v1_tiny", "ConvNeXt V1", "Tiny", "classify", ("windows_native", "onnx"), common, (224, 224), (3,), "export_verified", pretrained_asset="ConvNeXt_Tiny_Weights.IMAGENET1K_V1", notes="ImageNet 다운로드/캐시 또는 로컬 가중치"),
        ModelSpec("libreyolo_classify_mobilenetv4_small", "LibreYOLO", "MobileNetV4 Small", "classify", ("windows_native", "onnx"), common, (224, 224), (3,)),
        ModelSpec("libreyolo_classify_mobilenetv4_medium", "LibreYOLO", "MobileNetV4 Medium", "classify", ("windows_native", "onnx"), common, (224, 224), (3,), notes="Small보다 표현 용량이 큰 분류 후보. Apache-2.0 ImageNet-1k 가중치; 속도와 검사 정확도는 데이터별 비교 필요"),
        ModelSpec("libreyolo_detect_dfine_nano", "D-FINE", "Nano (COCO)", "detect", ("windows_native", "onnx"), common, (640, 640), (3,), notes="ICLR 2025 경량 DETR 후보. Apache-2.0 COCO 전용 가중치; Objects365 사전학습 없음"),
        ModelSpec("patchcore_wide_resnet50_2", "PatchCore", "Wide-ResNet50-2", "anomaly", ("windows_native", "onnx"), frozenset({"fit", "infer", "export_onnx", "csharp", "cpp"}), (224, 224), (3,), "export_verified", notes="memory bank와 kNN 포함"),
        ModelSpec("patchcore_resnet18", "PatchCore", "ResNet18", "anomaly", ("windows_native", "onnx"), frozenset({"fit", "infer", "export_onnx", "csharp", "cpp"}), (224, 224), (3,), "export_verified", notes="memory bank와 kNN 포함"),
    ]
    # RT-DETRv4 S/M/L differ in network width/depth, not in the native
    # deployment canvas.  Keeping all three at the upstream's 640 profile
    # prevents a Medium/Large project from training at one shape and exporting
    # a different fixed-shape graph.
    for variant, size in (("small", 640), ("medium", 640), ("large", 640)):
        specs.append(ModelSpec(
            f"re_detr_v4_{variant}", "Re-DETR v4", variant.title(), "detect", ("windows_native", "onnx"), common,
            (size, size), (3,), notes="requested family fixed by product requirement",
            metadata={"contracts": {"onnx": {"file": "redetr.onnx", "input_name": "input_image", "boxes_name": "pred_boxes",
                                                "logits_name": "pred_logits", "boxes_format": "normalized_cxcywh",
                                                "score_activation": "sigmoid"}}}))
    specs.extend([
        ModelSpec("libreyolo_detect_9t", "LibreYOLO", "9 Tiny", "detect", ("windows_native", "onnx"), common, (640, 640), (3,)),
        ModelSpec("deeplabv3plus_resnet34", "DeepLab V3+", "ResNet34", "segment", ("windows_native", "onnx"), common, (512, 512), (3,), "export_verified", pretrained_asset="ResNet34_Weights.IMAGENET1K_V1", notes="ImageNet 백본; 분할 헤드는 새로 학습"),
        ModelSpec("unet_resnet18", "U-Net", "ResNet18", "segment", ("windows_native", "onnx"), common, (512, 512), (1, 3), "export_verified", pretrained_asset="ResNet18_Weights.IMAGENET1K_V1", notes="ImageNet 백본; 분할 헤드는 새로 학습"),
        ModelSpec("dinov2_vits14", "DINOv2", "ViT-S/14 + Detail", "segment", ("windows_native", "onnx"), common, (392, 392), (1, 3), "export_verified", pretrained_asset="Meta DINOv2 ViT-S/14 LVD-142M", notes="Apache-2.0 사전학습 백본 + 원본 해상도 세부 경로; 분할 헤드는 새로 학습. CPU 속도는 장비별 측정 필요"),
    ])
    # DINOv2: 데스크톱 앱에만 보인다(surfaces). 웹 화면의 모델 목록은 바꾸지 않는다.
    desktop = {"surfaces": ["desktop"]}
    for model_id, family, variant in (("mask2former_swin_small", "Mask2Former", "Swin-Small"),
                                       ("segformer_b2", "SegFormer", "MiT-B2")):
        specs.append(ModelSpec(
            model_id, family, variant, "segment", ("windows_native", "onnx"), common,
            (512, 512), (1, 3), "trained_verified", metadata=desktop,
            pretrained_asset="Microsoft Swin-Small ImageNet-1K" if model_id == "mask2former_swin_small" else "",
            notes="픽셀 분할 및 교사 학습. 로컬 가중치로 추가 학습 또는 처음부터 학습."))
    for variant, label in (("vits14", "ViT-S/14"), ("vitb14", "ViT-B/14")):
        asset = f"facebookresearch/dinov2 dinov2_{variant}_pretrain (LVD-142M)"
        specs.append(ModelSpec(
            f"dinov2_{variant}_cls", "DINOv2", label, "classify", ("windows_native", "onnx"), common, (224, 224), (1, 3),
            "export_verified", pretrained_asset=asset, metadata=desktop,
            notes="자기지도 ViT 백본(패치 14px); [CLS, 패치 평균] 선형 분류. 장수가 적을 때 강함"))
        specs.append(ModelSpec(
            f"dinov2_{variant}_seg", "DINOv2", label, "segment", ("windows_native", "onnx"), common, (448, 448), (1, 3),
            "export_verified", pretrained_asset=asset, metadata=desktop,
            notes="ViT 의미 특징(1/14) + 합성곱 세부 경로(1/2·1/4) 디코더; 1~2px 결함은 U-Net 원본 해상도가 낫다"))
    specs.extend((
        ModelSpec("dinov2_vitb14_reg_seg", "DINOv2", "ViT-B/14 + Registers", "segment",
                  ("windows_native", "onnx"), common, (448, 448), (1, 3), "export_verified", metadata=desktop,
                  pretrained_asset="Meta DINOv2 ViT-B/14 with 4 registers, LVD-142M (Apache-2.0)",
                  notes="공식 register 토큰 4개를 사용하는 ViT-B/14와 세부 경로 분할 디코더. 분할 헤드는 검사 마스크로 학습."),
        ModelSpec("dinov3_vitb16_seg", "DINOv3", "ViT-B/16", "segment", ("windows_native", "onnx"),
                  common, (448, 448), (1, 3), "export_verified", metadata=desktop,
                  pretrained_asset="Meta DINOv3 ViT-B/16 LVD-1689M (사용자 제공)",
                  notes="Meta 공식 ViT-B/16 .pth 또는 Hugging Face model.safetensors를 로컬 가중치로 선택. Meta DINOv3 License 적용."),
        ModelSpec("dinov2_vitl14_cls", "DINOv2", "ViT-L/14", "classify", ("windows_native", "onnx"),
                  common, (224, 224), (1, 3), "export_verified", metadata=desktop,
                  pretrained_asset="Meta DINOv2 ViT-L/14 LVD-142M (Apache-2.0)",
                  notes="대형 자기지도 사전학습 ViT. 교사 학습 및 분류 증류 지원."),
        ModelSpec("siglip2_so400m_cls", "SigLIP 2", "So400m/16 · 384", "classify", ("windows_native", "onnx"),
                  common, (384, 384), (1, 3), "export_verified", metadata=desktop,
                  pretrained_asset="Google SigLIP 2 vision encoder, timm WebLI (Apache-2.0)",
                  notes="대형 이미지 인코더. 교사 학습 및 분류 증류 지원."),
    ))
    specs.append(ModelSpec(
        "unet_lite", "U-Net", "Lite", "segment", ("windows_native", "onnx"), common, (256, 256), (1, 3),
        "export_verified", metadata=desktop,
        notes="초경량 U-Net(사전학습 없음, 라이선스 걱정 없음); 원본 해상도 패치 학습으로 1~2px 결함, 3504×1504 CPU 약 0.25초"))
    specs.append(ModelSpec(
        "cracksegnet", "CrackSegNet", "Studio", "segment", ("windows_native", "onnx"), common, (256, 256), (1, 3),
        "export_verified", metadata={**desktop, "implementation": "cracksegnet_studio_v1",
                                     "reference": "https://doi.org/10.3390/rs18213712"},
        notes="2026 논문 기반 자체 구현(공식 재현 아님). 사전학습 없음. 변형 합성곱·픽셀 재배열·지역 그래프 주의. "
              "후보 선별 없이 전체 영역 분할, 패치 학습은 같은 크기 타일 추론. 정확도·CPU 속도는 검사 데이터로 비교하세요."))
    specs.append(ModelSpec(
        "unet_mobilenetv2", "U-Net", "MobileNetV2", "segment", ("windows_native", "onnx"), common, (512, 512), (1, 3),
        "export_verified", pretrained_asset="MobileNet_V2_Weights.IMAGENET1K_V1", metadata=desktop,
        notes="경량 사전학습 백본 U-Net(ImageNet MobileNetV2 + 얇은 디코더); ResNet18 U-Net처럼 넓게 보고 "
              "3504×1504 CPU 약 0.7초(ResNet18 U-Net 약 2.5초). 패치 학습 = 전체 추론 (전역 연산 없음)"))
    for model_id, family, variant, asset, notes in (
        ("unet_mobilenetv4_small", "U-Net", "MobileNetV4 Conv-S", "timm MobileNetV4 Conv-S ImageNet",
         "ImageNet 사전학습 백본 + 얇은 디코더. 원본 ROI 해상도 유지; 속도와 정확도는 검사 데이터로 비교하세요."),
        ("unet_shufflenetv2", "U-Net", "ShuffleNetV2 x1.0", "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1",
         "ImageNet 사전학습 백본 + 얇은 디코더. INT8 가속 효과는 CPU에 따라 다릅니다."),
        ("unet_efficientnet_b1", "U-Net", "EfficientNet-B1", "timm EfficientNet-B1 RA4 ImageNet",
         "ImageNet 사전학습 백본 + 얇은 디코더. SE 전역 문맥을 사용하므로 실제 판정 ROI로 품질을 평가하세요."),
        ("bisenetv2", "BiSeNetV2", "Standard", "CoinCheung backbone_v2 ImageNet",
         "ImageNet 사전학습 세부/의미/융합 백본 + 새 분할 헤드. 보조 손실은 학습에만 적용."),
        ("stdc1", "STDC", "STDC1", "STDCNet813M_73.91 ImageNet",
         "공식 ImageNet 사전학습 STDCNet813 + 새 분할 헤드. 보조 분할/경계 손실은 학습에만 적용."),
    ):
        specs.append(ModelSpec(model_id, family, variant, "segment", ("windows_native", "onnx"),
                               common, (640, 640), (1, 3), "export_verified",
                               pretrained_asset=asset, metadata=desktop, notes=notes))
    specs.append(ModelSpec("dinomaly_vits14", "Dinomaly", "DINOv2-S/14", "anomaly",
                           ("windows_native", "onnx"), common, (224, 224), (1, 3), "export_verified",
                           pretrained_asset="Meta DINOv2 ViT-S/14 LVD-142M", metadata=desktop,
                           notes="고정 인코더 + 재구성기 에폭 학습. 정상 영상만 학습, 검증 정상 상한으로 임계값 보정. S/14 변형."))
    for model_id, family, variant, asset in (
        ("efficientvit_b0_seg", "EfficientViT", "B0 + Detail", "EfficientViT B0 ImageNet"),
        ("efficientvit_b1_seg", "EfficientViT", "B1 + Detail", "EfficientViT B1 ImageNet"),
        ("sctnet_s", "SCTNet", "Small + Detail", "SCTNet-S official backbone"),
        ("eomt_dinov2_small", "EoMT", "DINOv2-S + Detail", "Meta DINOv2 ViT-S/14 LVD-142M"),
    ):
        specs.append(ModelSpec(model_id, family, variant, "segment", ("windows_native", "onnx"),
                               common, (448, 448), (1, 3), "export_verified", pretrained_asset=asset, metadata=desktop,
                               notes="분할 전용 구조 + 원본 해상도 세부 경로. 패치 학습 시 같은 크기 타일 추론."))
    sam2_contract = {"contracts": {"graphs": {
        "encoder": {"file": "sam2_encoder.onnx", "inputs": {"image": "input_image"},
                    "outputs": ["image_embeddings", "image_features_0", "image_features_1"]},
        "decoder": {"file": "sam2_decoder.onnx", "inputs": {
            "image_embeddings": "image_embeddings", "point_coords": "point_coords",
            "image_features_0": "image_features_0", "image_features_1": "image_features_1",
            "point_labels": "point_labels", "mask_input": "mask_input",
            "has_mask_input": "has_mask_input", "orig_im_size": "orig_im_size"},
            "outputs": ["low_res_mask_logits", "iou_predictions"]}},
        "prompt_types": ["point", "box", "mask"], "video_state": False,
        "prompt_coordinate_space": "resized_input",
        "automatic_mask": {"mode": "positive_point_grid_union", "max_grid": 32}}}
    sam2_capabilities = common | {"prompt", "automatic_mask"}
    for model_id, variant in (
        ("sam2_hiera_tiny", "Hiera Tiny"), ("sam2_hiera_small", "Hiera Small"),
        ("sam2_hiera_base_plus", "Hiera Base+"), ("sam2_hiera_large", "Hiera Large"),
    ):
        specs.append(ModelSpec(
            model_id, "SAM2", variant, "segment", ("windows_native", "onnx"),
            sam2_capabilities, (1024, 1024), (3,),
            pretrained_asset=f"facebook/sam2.1-hiera-{model_id.removeprefix('sam2_hiera_').replace('_plus', '-plus')}",
            notes="공식 SAM2.1 사전학습 가중치가 설치본에 포함됨; image/prompt/automatic-mask; video memory state 미지원",
            metadata=sam2_contract,
        ))
    from python.models.vmamba_catalog import MODELS, TASKS, VARIANTS
    for model_id, (backbone, task) in MODELS.items():
        variant, filename, _ = VARIANTS[backbone]
        _, size, head = TASKS[task]
        specs.append(ModelSpec(
            model_id, "VMamba", variant, task, ("windows_native", "onnx"), common,
            (size, size), (3, 1), "export_verified", metadata={**desktop, "backbone": backbone},
            pretrained_asset=filename,
            notes=f"{head} · " + ("ImageNet-1K 백본, 처음부터 학습 가능" if filename else
                                  "Studio 자체 설계, 처음부터 학습 또는 학습 체크포인트 사용")))
    return tuple(specs)


def _spec_from_mapping(data: Mapping[str, Any]) -> ModelSpec:
    if not isinstance(data, Mapping):
        raise ModelRegistryError("manifest must be a JSON object")
    if data.get("schema_version") != 1:
        raise ModelRegistryError("unsupported or missing manifest schema_version")
    required = {"model_id", "family", "variant", "task", "runtimes", "capabilities", "input_size"}
    missing = required - set(data)
    if missing:
        raise ModelRegistryError("manifest missing fields: " + ", ".join(sorted(missing)))
    metadata = dict(data.get("metadata", {}))
    for key in ("contracts", "runtime_requirements", "worker_entrypoint"):
        if key in data:
            metadata[key] = data[key]
    return ModelSpec(
        model_id=data["model_id"], family=data["family"], variant=data["variant"], task=data["task"],
        runtimes=tuple(data["runtimes"]), capabilities=frozenset(data["capabilities"]),
        input_size=_positive_pair(data["input_size"], "input_size"),
        input_channels=tuple(data.get("input_channels", (3,))),
        release_status=data.get("release_status", "requested"),
        pretrained_asset=data.get("pretrained_asset", ""), notes=data.get("notes", ""),
        metadata=metadata,
    )


class ModelRegistry:
    """기본 목록과 설치된 `.dvmodel` 팩을 조회하는 등록부."""

    def __init__(self, specs: Iterable[ModelSpec] = ()) -> None:
        self._models: dict[str, ModelSpec] = {}
        self._builtin_ids: set[str] = set()
        for spec in specs:
            self.register(spec)

    @classmethod
    def builtin(cls) -> ModelRegistry:
        registry = cls(builtin_model_specs())
        registry._builtin_ids = set(registry._models)
        return registry

    def register(self, spec: ModelSpec) -> None:
        validate_model_spec(spec)
        if spec.model_id in self._models:
            raise ModelRegistryError(f"duplicate model id: {spec.model_id}")
        self._models[spec.model_id] = spec

    def _register_installed(self, spec: ModelSpec) -> None:
        """Register an extension without letting it replace a shipped model."""
        current = self._models.get(spec.model_id)
        if current is None:
            self.register(spec)
            return
        if spec.model_id not in self._builtin_ids:
            raise ModelRegistryError(f"duplicate model id: {spec.model_id}")
        raise ModelRegistryError(
            f"installed model id is reserved for the built-in model: {spec.model_id}. "
            "Use a vendor-prefixed model id for an added model pack.")

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise ModelRegistryError(f"unknown model: {model_id}") from exc

    def list(self, task: str | None = None, *, release_ready: bool = False,
             surface: str | None = None) -> tuple[ModelSpec, ...]:
        """모델 목록. metadata["surfaces"]가 있는 모델은 그 화면을 지정했을 때만 포함한다.

        surface=None(웹·API·공용 목록): 제한 없는 모델만. surface="desktop": 데스크톱 전용 모델(DINOv2)도.
        get()은 화면과 관계없이 모든 모델을 찾는다(데스크톱 작업자 프로세스가 쓴다).
        """
        values = tuple(spec for spec in self._models.values()
                       if "surfaces" not in spec.metadata or surface in spec.metadata["surfaces"])
        if task is not None:
            values = tuple(spec for spec in values if spec.task == task)
        if release_ready:
            values = tuple(spec for spec in values if spec.release_status == "release_ready")
        return values

    def available(self, task: str | None = None) -> tuple[ModelSpec, ...]:
        """실제 출시 표시가 허용된 모델만 반환한다."""
        return self.list(task, release_ready=True)

    def as_dict(self, task: str | None = None) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self.list(task)]

    def load_pack(self, path: str | Path) -> ModelSpec:
        """팩을 staging 없이 실행하지 않고, manifest만 먼저 엄격히 읽는다."""
        pack = Path(path)
        if (pack.suffix.lower() != PACK_SUFFIX or pack.is_symlink() or
                not pack.is_file()):
            raise ModelRegistryError(f"model pack must be a .dvmodel file: {pack}")
        try:
            with zipfile.ZipFile(pack) as archive:
                names: list[str] = []
                folded: set[str] = set()
                for info in archive.infolist():
                    raw_name = info.filename
                    if not isinstance(raw_name, str) or not raw_name or "\\" in raw_name:
                        raise ModelRegistryError(f"unsafe model pack path: {raw_name}")
                    candidate = PurePosixPath(raw_name)
                    if (candidate.is_absolute() or ":" in raw_name or ".." in candidate.parts or
                            any(part == "" for part in candidate.parts)):
                        raise ModelRegistryError(f"unsafe model pack path: {raw_name}")
                    name = "/".join(candidate.parts)
                    if name != raw_name:
                        raise ModelRegistryError(f"model pack path is not normalized: {raw_name}")
                    key = name.casefold()
                    if key in folded:
                        raise ModelRegistryError(f"duplicate model pack path: {name}")
                    folded.add(key)
                    mode = (info.external_attr >> 16) & 0xFFFF
                    if stat.S_ISLNK(mode):
                        raise ModelRegistryError(f"symlink is not allowed in model pack: {name}")
                    names.append(name)
                if "manifest.json" not in names:
                    raise ModelRegistryError("model pack manifest.json missing")
                manifest = json.loads(archive.read("manifest.json"))
                if not isinstance(manifest, Mapping):
                    raise ModelRegistryError("model pack manifest must be an object")
                try:
                    validate_special_assets(manifest, set(names))
                    from model_runtime.special_contracts import (
                        validate_container_image_asset,
                    )
                    validate_container_image_asset(manifest, set(names))
                except ValueError as exc:
                    raise ModelRegistryError(str(exc)) from exc
        except (OSError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(f"cannot read model pack: {pack}") from exc
        spec = _spec_from_mapping(manifest)
        self._register_installed(spec)
        return spec

    def load_installed_pack(self, path: str | Path) -> ModelSpec:
        """Register a manifest from an already verified staging directory.

        ``PackInstaller`` performs archive/hash checks before activation.  This
        method only reads the activated manifest and repeats the schema/special
        contract checks so a process restart never trusts an arbitrary import.
        """
        root = Path(path).expanduser()
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ModelRegistryError("installed model pack must be an absolute directory")
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ModelRegistryError("installed model pack manifest.json missing")
        manifest_path = manifest_path.resolve()
        if manifest_path.parent != root.resolve():
            raise ModelRegistryError("installed model pack manifest.json escapes its root")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, Mapping):
                raise TypeError("manifest must be an object")
            files = set()
            for entry in root.rglob("*"):
                if entry.is_symlink():
                    raise ValueError("installed model pack cannot contain symlinks")
                if entry.is_file():
                    files.add(entry.relative_to(root).as_posix())
            validate_special_assets(manifest, files)
            from model_runtime.special_contracts import validate_container_image_asset
            validate_container_image_asset(manifest, files)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ModelRegistryError("invalid installed model pack") from exc
        spec = _spec_from_mapping(manifest)
        self._register_installed(spec)
        return spec

    def load_installed_root(self, root: str | Path) -> tuple[ModelSpec, ...]:
        """Load every activated ``<model>/<version>/manifest.json`` safely."""
        base = Path(root).expanduser()
        if not base.is_absolute() or not base.is_dir() or base.is_symlink():
            raise ModelRegistryError("installed model root must be an absolute directory")
        loaded = []
        for model_dir in sorted(path for path in base.iterdir()
                                if path.is_dir() and not path.is_symlink()):
            selected = _active_installed_version(model_dir)
            if selected is not None and (selected / "manifest.json").is_file():
                loaded.append(self.load_installed_pack(selected))
        return tuple(loaded)


def registry_with_installed_packs(root: str | Path | None = None) -> tuple[ModelRegistry, tuple[str, ...]]:
    """Build the product catalog and discover activated packs.

    A malformed third-party pack must not prevent the desktop application
    from opening or hide the built-in models.  Each manifest is therefore
    validated independently; the returned error strings are suitable for a
    diagnostics panel or API response and no unvalidated model is registered.
    """
    registry = ModelRegistry.builtin()
    if root is None:
        base = default_installed_model_root()
    else:
        base = Path(root).expanduser()
        if not base.is_absolute():
            raise ModelRegistryError("installed model root must be an absolute path")
        if base.exists() and base.is_symlink():
            raise ModelRegistryError("installed model root cannot be a symlink")
        base = base.resolve()
    errors: list[str] = []
    if not base.is_dir() or base.is_symlink():
        return registry, ()
    for model_dir in sorted(path for path in base.iterdir()
                            if path.is_dir() and not path.is_symlink()):
        selected = _active_installed_version(model_dir)
        if selected is None or not (selected / "manifest.json").is_file():
            continue
        try:
            registry.load_installed_pack(selected)
        except ModelRegistryError as exc:
            errors.append(f"{selected}: {exc}")
    return registry, tuple(errors)


__all__ = [
    "ModelRegistry", "ModelRegistryError", "ModelSpec", "builtin_model_specs",
    "default_installed_model_root", "installed_model_path", "registry_with_installed_packs",
]
