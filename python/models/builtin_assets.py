"""Locations and integrity checks for the pretrained weights used by the app.

The desktop application never downloads in the background.  ``build.bat``
tries to bundle every weight; any file it could not fetch can be added later
without rebuilding:

    설치본 묶음 (build.bat, manifest 해시)      ─┐
    사용자 가중치 폴더 (직접 받은 파일, 가져오기) ─┼─▶ builtin_asset_path(model_id)
    torch hub 캐시 (torchvision이 받아 둔 파일)  ─┘

A manifest entry, when present, must match.  Without one, torchvision files are
checked against the SHA-256 prefix in their official name and other files
against the PyTorch archive format; loading checks the structure again.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


from models.vmamba_catalog import MODELS as VMAMBA_MODELS, WEIGHTS as VMAMBA_WEIGHTS


ASSET_FILES = {
    **{key: f"vmamba/{file}" for key, (file, _) in VMAMBA_WEIGHTS.items()},
    "swin_small_imagenet": "swin/swin_small_patch4_window7_224.pth",
    "efficientvit_b0": "timm/efficientvit_b0.pth",
    "efficientvit_b1": "timm/efficientvit_b1.pth",
    "sctnet_s_backbone": "sctnet/SCT-S_Pretrain.pth",
    "efficientnet_b0": "torchvision/efficientnet_b0_rwightman-7f5810bc.pth",
    "efficientnet_b1": "torchvision/efficientnet_b1-c27df63c.pth",
    "resnet18": "torchvision/resnet18-f37072fd.pth",
    "resnet34": "torchvision/resnet34-b627a593.pth",
    "resnet50": "torchvision/resnet50-11ad3fa6.pth",
    "wide_resnet50_2": "torchvision/wide_resnet50_2-95faca4d.pth",
    "convnext_v1_tiny": "torchvision/convnext_tiny-983f1562.pth",
    "mobilenet_v2": "torchvision/mobilenet_v2-b0353104.pth",
    "shufflenet_v2_x1_0": "torchvision/shufflenetv2_x1-5666bf0f80.pth",
    "mobilenetv4_small_encoder": "timm/mobilenetv4_conv_small.pth",
    "efficientnet_b1_encoder": "timm/efficientnet_b1_ra4.pth",
    "bisenetv2_backbone": "bisenetv2/backbone_v2.pth",
    "stdc1_backbone": "stdc/STDCNet813M_73.91.tar",
    "dinov2_vits14": "dinov2/dinov2_vits14_pretrain.pth",
    "dinov2_vitb14": "dinov2/dinov2_vitb14_pretrain.pth",
    "dinov2_vitb14_reg": "dinov2/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14": "dinov2/dinov2_vitl14_pretrain.pth",
    "siglip2_so400m_cls": "siglip2/siglip2_so400m_patch16_384.safetensors",
    "libreyolo_classify_mobilenetv4_small": "libreyolo/LibreMobileNetV4s-cls.pt",
    "libreyolo_classify_mobilenetv4_medium": "libreyolo/LibreMobileNetV4m-cls.pt",
    "libreyolo_detect_dfine_nano": "libreyolo/LibreDFINEn.pt",
    "libreyolo_detect_9t": "libreyolo/LibreYOLO9t.pt",
    "re_detr_v4_small": "libreyolo/LibreRTDETRv4s.pt",
    "re_detr_v4_medium": "libreyolo/LibreRTDETRv4m.pt",
    "re_detr_v4_large": "libreyolo/LibreRTDETRv4l.pt",
    "sam2_hiera_tiny": "sam2/sam2.1_hiera_tiny.pt",
    "sam2_hiera_small": "sam2/sam2.1_hiera_small.pt",
    "sam2_hiera_base_plus": "sam2/sam2.1_hiera_base_plus.pt",
    "sam2_hiera_large": "sam2/sam2.1_hiera_large.pt",
}

SEGMENTATION_ASSET_IDS = (
    *VMAMBA_WEIGHTS,
    "swin_small_imagenet",
    "efficientvit_b0", "efficientvit_b1", "sctnet_s_backbone",
    "bisenetv2_backbone", "stdc1_backbone",
    "shufflenet_v2_x1_0", "mobilenetv4_small_encoder", "efficientnet_b1_encoder",
    "resnet18", "resnet34", "mobilenet_v2", "dinov2_vits14", "dinov2_vitb14", "dinov2_vitb14_reg", "sam2_hiera_tiny", "sam2_hiera_small",
    "sam2_hiera_base_plus", "sam2_hiera_large",
)


# 수동 다운로드 주소 (build.bat의 prepare_builtin_assets.py가 받는 것과 같은 공식 파일)
SOURCE_URLS = {
    **{key: f"https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/{file}"
       for key, (file, _) in VMAMBA_WEIGHTS.items()},
    "swin_small_imagenet": "https://huggingface.co/microsoft/swin-small-patch4-window7-224/resolve/1e8f54cc3d19ded9cda11db863080c79b1096289/pytorch_model.bin",
    "efficientvit_b0": "https://huggingface.co/timm/efficientvit_b0.r224_in1k/resolve/4844777adc2285905eeb022672ba81620b52bd0c/pytorch_model.bin",
    "efficientvit_b1": "https://huggingface.co/timm/efficientvit_b1.r224_in1k/resolve/cebc58510738e196c3cce3c3077dc8737973b7ba/pytorch_model.bin",
    "sctnet_s_backbone": "https://drive.usercontent.google.com/download?id=1rCHGRBCUOOq8frQvMELzfvA-gk-wbedE&export=download&confirm=t",
    "efficientnet_b0": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
    "efficientnet_b1": "https://download.pytorch.org/models/efficientnet_b1-c27df63c.pth",
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-b627a593.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "wide_resnet50_2": "https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth",
    "convnext_v1_tiny": "https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
    "mobilenet_v2": "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth",
    "shufflenet_v2_x1_0": "https://download.pytorch.org/models/shufflenetv2_x1-5666bf0f80.pth",
    "mobilenetv4_small_encoder": "https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/resolve/331fb803779522b685cf942e15f914fb6741c1eb/pytorch_model.bin",
    "efficientnet_b1_encoder": "https://huggingface.co/timm/efficientnet_b1.ra4_e3600_r240_in1k/resolve/4e4a9c08eee4bdb118d69d27f87ace8fdf3fc743/pytorch_model.bin",
    "bisenetv2_backbone": "https://github.com/CoinCheung/BiSeNet/releases/download/0.0.0/backbone_v2.pth",
    "stdc1_backbone": "https://drive.usercontent.google.com/download?id=1DFoXcV42zy-apUcMh5P8WhsXMRJofgl8&export=download&confirm=t",
    "dinov2_vits14": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "dinov2_vitb14": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "dinov2_vitb14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    "siglip2_so400m_cls": "https://huggingface.co/timm/vit_so400m_patch16_siglip_384.v2_webli/resolve/5269a45a3c4b03a8efae511eac9bcacdf4bf55e9/model.safetensors",
    "libreyolo_classify_mobilenetv4_small":
        "https://huggingface.co/LibreYOLO/LibreMobileNetV4s-cls/resolve/main/LibreMobileNetV4s-cls.pt",
    "libreyolo_classify_mobilenetv4_medium":
        "https://huggingface.co/LibreYOLO/LibreMobileNetV4m-cls/resolve/main/LibreMobileNetV4m-cls.pt",
    "libreyolo_detect_dfine_nano": "https://huggingface.co/LibreYOLO/LibreDFINEn/resolve/main/LibreDFINEn.pt",
    "libreyolo_detect_9t": "https://huggingface.co/LibreYOLO/LibreYOLO9t/resolve/main/LibreYOLO9t.pt",
    "re_detr_v4_small": "https://huggingface.co/LibreYOLO/LibreRTDETRv4s/resolve/main/LibreRTDETRv4s.pt",
    "re_detr_v4_medium": "https://huggingface.co/LibreYOLO/LibreRTDETRv4m/resolve/main/LibreRTDETRv4m.pt",
    "re_detr_v4_large": "https://huggingface.co/LibreYOLO/LibreRTDETRv4l/resolve/main/LibreRTDETRv4l.pt",
    "sam2_hiera_tiny": "https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt",
    "sam2_hiera_small": "https://huggingface.co/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt",
    "sam2_hiera_base_plus":
        "https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt",
    "sam2_hiera_large": "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt",
}


# Byte-identical, revision-pinned mirrors for a publisher network/TLS outage.
# These do not replace the original model license or its full SHA-256 pin.
SOURCE_MIRRORS = {
    "dinov2_vits14": (
        "https://huggingface.co/WiserZhou/DINOv2/resolve/9dfd89f8766edfe1343cb764c28b285be7779157/dinov2_vits14_pretrain.pth",
    ),
    "dinov2_vitb14": (
        "https://huggingface.co/CuteGenie/dinov2-vit-b-14-distilled/resolve/290640f12c1f34a55927ffaaabe765c83db251bd/dinov2_vitb14_pretrain.pth",
    ),
}


# 공식 파일 이름에 해시가 없는 가중치의 전체 SHA-256 (공식 주소에서 받은 파일, 2026-10 확인).
# manifest가 없어도(직접 받은 파일) 이 값과 같아야 쓴다.
PINNED_SHA256 = {
    **{file: digest for file, digest in VMAMBA_WEIGHTS.values()},
    "swin_small_patch4_window7_224.pth": "c17c4edf3230695f4de854105601b1adb96e737d77a9a8b718010c8a103fc7e5",
    "efficientvit_b0.pth": "92b1a783baee19335e0dbe5af941ad91bfce392b5e55f2dbbae1e4dbea0b6b4e",
    "efficientvit_b1.pth": "fcd84d10cb51762639cba7e5e3d936fb391777b654ab6e61701f14219d3d4a0f",
    "SCT-S_Pretrain.pth": "6711235bef62dedb3b76853bc278878027b66ca35b9f8afb9419708ced36b65a",
    "backbone_v2.pth": "c63b0eb92c8503232238c29c5b5e5091752860592ab1287d444612c4fe5d3d60",
    "STDCNet813M_73.91.tar": "5354c20179bfca3bd7c5f62b39fdeaecae90e913fd2ff0fa08a927fe3a3393b0",
    "mobilenetv4_conv_small.pth": "28f2109728e2b5b4296397f0ea2aa8fd1896c8dca1e7f5ff217ae5ec22049e39",
    "efficientnet_b1_ra4.pth": "aaf5438e2525c3f5a467e1c515ee6d19041cf5bd0ab77b9467370c6c506bdaa1",
    "dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "dinov2_vitb14_reg4_pretrain.pth": "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",
    "dinov2_vitb14_pretrain.pth": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    "siglip2_so400m_patch16_384.safetensors": "542bac8ad54c1effc887315d3d6448fed01a26c900064bc47f342ed5e3e5fb62",
}


def builtin_asset_root() -> Path:
    """Return the immutable bundle path in both development and frozen mode."""
    override = os.environ.get("DVS_BUILTIN_ASSETS_DIR", "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            # Batch files cd to gui/, while python gui/main.py may run at the
            # repository root. An override must not change meaning with cwd.
            base = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
                    else Path(__file__).resolve().parents[2])
            path = base / path
        return path.resolve()
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "builtin_assets"
    return Path(__file__).resolve().parents[2] / "gui" / "builtin_assets"


def user_asset_root() -> Path:
    """사용자가 직접 받은 가중치를 두는 쓰기 가능한 폴더 (설치본 폴더는 바꾸지 않는다).

    Windows: %LOCALAPPDATA%\\DeepVisionStudio\\weights, 그 외: ~/.local/share/DeepVisionStudio/weights.
    DVS_USER_WEIGHTS_DIR로 바꿀 수 있다.
    """
    override = os.environ.get("DVS_USER_WEIGHTS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else ""
    base = Path(base) if base else Path.home() / ".local" / "share"
    return (base / "DeepVisionStudio" / "weights").resolve()


def _torch_hub_dir() -> Path:
    """torchvision이 받아 둔 파일(~/.cache/torch/hub/checkpoints)도 그대로 쓴다."""
    home = os.environ.get("TORCH_HOME", "").strip()
    return (Path(home).expanduser() if home else Path.home() / ".cache" / "torch") / "hub" / "checkpoints"


def _candidates(model_id: str):
    """찾는 순서: 설치본 묶음 → 사용자 가중치 폴더(하위 폴더 또는 파일만) → torch hub 캐시."""
    relative = ASSET_FILES[model_id]
    name = Path(relative).name
    user = user_asset_root()
    found = [(builtin_asset_root(), relative), (user, relative), (user, name)]
    if relative.startswith(("torchvision/", "dinov2/")):
        found.append((_torch_hub_dir(), name))  # torch.hub.load('facebookresearch/dinov2')도 같은 곳에 받는다
    return found


def _manifest_entry(root: Path, relative: str):
    """manifest 항목(없으면 None). manifest는 빌드·가져오기 때 기록한 해시이며 없어도 된다."""
    if not (root / "manifest.json").exists():
        return None
    entry = _manifest(root)["files"].get(relative)
    if entry is not None and (not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str)):
        raise RuntimeError(f"기본 모델 가중치 manifest 항목 형식 오류: {relative}")
    return entry


def _sha256(path: Path) -> str:
    digestor = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digestor.update(block)
    return digestor.hexdigest()


_VERIFIED: dict = {}  # Stable POSIX file identity/metadata -> verified digest.


def _check_file(path: Path, expected_name: str) -> None:
    """manifest 없이 할 수 있는 확인.

    torchvision 파일 이름의 해시(resnet18-f37072fd.pth의 f37072fd)는 SHA-256 앞자리다 → 비교.
    이름에 해시가 없는 DINOv2는 고정한 전체 SHA-256(PINNED_SHA256)과 비교한다.
    그 밖(LibreYOLO·SAM2)은 PyTorch 저장 형식(zip)인지 본다. 구조는 불러올 때 strict로 다시 검사한다.
    """
    pinned = PINNED_SHA256.get(expected_name)
    sam_id = next((k for k, v in ASSET_FILES.items() if k.startswith("sam2_") and Path(v).name == expected_name), None)
    if sam_id:
        from models.sam2_assets import get_sam2_asset
        pinned = get_sam2_asset(sam_id).sha256
    if pinned is not None:
        if _sha256(path) != pinned:
            raise RuntimeError(f"{path.name}은(는) 공식 {expected_name}과 다른 파일입니다(해시 불일치 / SHA256 불일치): {path}. "
                               "다운로드가 끊겼거나 다른 모델 파일입니다. 다시 받아 주세요.")
        return
    match = re.search(r"-([0-9a-f]{8,})\.pth$", expected_name)
    if match:
        if not _sha256(path).startswith(match.group(1)):
            raise RuntimeError(f"{path.name}은(는) {expected_name}과 다른 파일입니다(해시 불일치 / SHA256 불일치): {path}. "
                               "다운로드가 끊겼거나 다른 모델 파일입니다. 다시 받아 주세요.")
        return
    with path.open("rb") as source:
        if source.read(4) != b"PK\x03\x04":
            raise RuntimeError(f"{path.name}은(는) PyTorch 가중치 파일 형식이 아닙니다. "
                               "다운로드 페이지(HTML)를 저장했거나 받다가 끊긴 파일입니다.")


def _verify(path: Path, root: Path, relative: str, expected_name: str) -> None:
    """manifest 항목이 있으면 SHA-256이 같아야 하고(빌드한 묶음·가져온 파일), 없으면 파일 자체를 확인한다."""
    stat = path.stat()
    entry = _manifest_entry(root, relative)
    key = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
           stat.st_ctime_ns, json.dumps(entry, sort_keys=True))
    # Windows can retain the same mtime on rapid same-size writes; ctime is
    # creation time there, not inode change time. Stat-only cache hits are not
    # proof of unchanged bytes. Rehash on Windows instead of trusting that hit.
    # This runs when resolving pretrained assets, never per inference image.
    cacheable = sys.platform != "win32"
    if cacheable and key in _VERIFIED:
        return
    if entry is not None:
        if _sha256(path) != entry["sha256"] or entry.get("bytes", stat.st_size) != stat.st_size:
            raise RuntimeError(f"기본 모델 가중치 무결성 검증 실패: {relative}. 파일을 다시 받아 주세요.")
    else:
        _check_file(path, expected_name)
    if cacheable:
        _VERIFIED[key] = True


def official_torchvision_url(model_id: str) -> str | None:
    """Pinned official file, shared by the builder and offline file verification."""
    relative = ASSET_FILES[model_id]
    if relative.startswith("torchvision/"):
        return "https://download.pytorch.org/models/" + Path(relative).name
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_local_asset(model_id: str, root: Path, files: dict | None = None) -> dict:
    """Verify without network or writes; never bypass an existing manifest entry.

    Missing entries for pinned torchvision/SAM2 files use the publisher's SHA256
    (the same check as the official downloader). Arbitrary PT files and malformed
    manifests cannot use that fallback.
    """
    relative = ASSET_FILES[model_id]
    path = root / relative
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"기본 제공 {model_id} 가중치가 없습니다: {path}")
    if files is None:
        files = _manifest(root)["files"] if (root / "manifest.json").exists() else {}
    digest = file_sha256(path)
    size = path.stat().st_size
    if relative in files:
        entry = files[relative]
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            raise RuntimeError(f"기본 모델 가중치 manifest 항목 형식 오류: {relative}")
        if digest != entry["sha256"] or ("bytes" in entry and size != entry["bytes"]):
            raise RuntimeError(f"기본 모델 가중치 무결성 검증 실패: {relative}. 파일을 확인하세요.")
    else:
        match = re.search(r"-([a-f0-9]{8,64})\.pth$", relative)
        if model_id.startswith("sam2_"):
            from models.sam2_assets import get_sam2_asset
            expected_hash = get_sam2_asset(model_id).sha256
        elif Path(relative).name in PINNED_SHA256:
            expected_hash = PINNED_SHA256[Path(relative).name]
        elif official_torchvision_url(model_id) and match:
            expected_hash = match[1]
        else:
            raise RuntimeError(f"기본 모델 가중치 manifest 항목이 없습니다: {relative}. "
                               "이 모델은 공식 다운로드 도구로 준비하세요.")
        if not digest.startswith(expected_hash):
            raise RuntimeError(f"공식 가중치 SHA256 불일치: {path}. 파일 손상·버전을 확인하세요.")
    return {"sha256": digest, "bytes": size}


def builtin_asset_path(model_id: str, *, verify: bool = True) -> Path:
    """사전학습 가중치 파일 경로. 설치본 → 사용자 가중치 폴더 → torch 캐시 순서로 찾는다."""
    try:
        relative = ASSET_FILES[model_id]
    except KeyError as exc:
        raise ValueError(f"기본 모델 가중치 ID가 아닙니다: {model_id}") from exc
    name = Path(relative).name
    errors = []
    for root, inside in _candidates(model_id):
        path = root / inside
        if not path.is_file() or path.stat().st_size <= 0:
            continue
        if not verify:
            return path.resolve()
        try:
            _verify(path, root, inside, name)
        except (OSError, RuntimeError) as exc:
            errors.append(str(exc))
            continue
        return path.resolve()
    if errors:
        raise RuntimeError(errors[0])
    raise FileNotFoundError(
        f"{model_id} 사전학습 가중치({name})가 없습니다.\n"
        f"Settings · 모델 관리 → 사전학습 가중치에서 받은 파일을 가져오거나, 이 폴더에 넣으세요: {user_asset_root()}"
    )


def asset_status(model_id: str) -> tuple[str, Path | None, str]:
    """('ready' | 'missing' | 'invalid', 경로, 설명) — 설정 화면 표시용."""
    try:
        return "ready", builtin_asset_path(model_id), ""
    except FileNotFoundError:
        return "missing", None, ""
    except (OSError, RuntimeError, ValueError) as exc:
        return "invalid", None, str(exc)


def _write_manifest(root: Path, files: dict) -> None:
    """Publish only complete manifest contents, including on Windows."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         prefix=".manifest-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"schema_version": 1, "files": files}, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / "manifest.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def import_asset(model_id: str, source: str | Path) -> Path:
    """사용자가 직접 받은 파일을 검증해 사용자 가중치 폴더에 넣고 해시를 기록한다.

    파일 이름은 달라도 된다(브라우저가 '(1)'을 붙이는 경우). torchvision 파일은 해시 앞자리를 확인한다.
    """
    from filelock import FileLock

    relative = ASSET_FILES[model_id]
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError(f"가져올 파일이 없습니다: {source}")
    root = user_asset_root()
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".import-", dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        shutil.copyfile(source, temporary)
        _check_file(temporary, target.name)
        entry = {"sha256": _sha256(temporary), "bytes": temporary.stat().st_size}
        with FileLock(root / ".manifest.lock", timeout=15):
            manifest = root / "manifest.json"
            try:
                files = dict(_manifest(root)["files"]) if manifest.exists() else {}
            except (OSError, UnicodeError, RuntimeError, ValueError):
                files = {}
            files[relative] = entry
            backup = temporary.with_suffix(".previous")
            if target.is_file():
                os.replace(target, backup)
            try:
                os.replace(temporary, target)
                _write_manifest(root, files)
            except OSError:
                if backup.exists():
                    os.replace(backup, target)
                else:
                    target.unlink(missing_ok=True)
                raise
    return target.resolve()


# 기본 모델 → 설치본 사전학습 백본 가중치 (모델 생성기와 같은 대응)
BUILTIN_BACKBONE_ASSETS = {
    **{key: variant for key, (variant, _) in VMAMBA_MODELS.items() if variant in VMAMBA_WEIGHTS},
    "mask2former_swin_small": "swin_small_imagenet",
    "efficientvit_b0_seg": "efficientvit_b0",
    "efficientvit_b1_seg": "efficientvit_b1",
    "sctnet_s": "sctnet_s_backbone",
    "eomt_dinov2_small": "dinov2_vits14",
    "dinomaly_vits14": "dinov2_vits14",
    "resnet18": "resnet18",
    "resnet50": "resnet50",
    "convnext_v1_tiny": "convnext_v1_tiny",
    "unet_resnet18": "resnet18",
    "dinov2_vits14": "dinov2_vits14",
    "deeplabv3plus_resnet34": "resnet34",
    "unet_mobilenetv2": "mobilenet_v2",
    "unet_mobilenetv4_small": "mobilenetv4_small_encoder",
    "unet_shufflenetv2": "shufflenet_v2_x1_0",
    "unet_efficientnet_b1": "efficientnet_b1_encoder",
    "bisenetv2": "bisenetv2_backbone",
    "stdc1": "stdc1_backbone",
    # 모델 ID(…_cls 분류, …_seg 분할)는 main의 DINOv2 분할(dinov2_vits14)과 겹치지 않게, 가중치 ID는 같은 공식 파일이라 공유
    "dinov2_vits14_cls": "dinov2_vits14", "dinov2_vits14_seg": "dinov2_vits14",
    "dinov2_vitb14_reg_seg": "dinov2_vitb14_reg",
    "dinov2_vitb14_cls": "dinov2_vitb14", "dinov2_vitb14_seg": "dinov2_vitb14",
    "dinov2_vitl14_cls": "dinov2_vitl14", "siglip2_so400m_cls": "siglip2_so400m_cls",
}


def required_pretrained_asset(task: str, mode: str, model_id: str = "", *,
                              efficientnet_model: str = "", anomaly_method: str = "",
                              patchcore_source: str = "", patchcore_backbone: str = "") -> str | None:
    """이 학습 설정이 시작 전에 꼭 필요로 하는 설치본 가중치 ID (필요 없으면 None)."""
    if model_id in VMAMBA_MODELS:
        return BUILTIN_BACKBONE_ASSETS.get(model_id) if mode in ("builtin_finetune", "vmamba_finetune") else None
    if task == "anomaly":
        if model_id == "dinomaly_vits14" or anomaly_method == "dinomaly":
            return "dinov2_vits14" if mode == "builtin_finetune" else None
        if anomaly_method == "patchcore" and patchcore_source == "imagenet":
            return patchcore_backbone if patchcore_backbone in ASSET_FILES else None
        return None
    if str(model_id).startswith("sam2_hiera_"):
        return model_id  # SAM2는 모든 모드에서 기본 가중치 구조를 쓴다
    if mode == "builtin_finetune":
        return BUILTIN_BACKBONE_ASSETS.get(model_id)
    if mode == "efficientnet_finetune":
        return efficientnet_model if efficientnet_model in ASSET_FILES else None
    if mode == "upstream_finetune":
        return model_id if model_id in ASSET_FILES else None
    return None


def missing_asset_help(asset_id: str) -> str:
    """가중치가 없을 때 무엇을 하면 되는지 (사용자 안내 문구). 다시 빌드하지 않아도 되는 방법이 먼저다."""
    status, _path, problem = asset_status(asset_id)
    name = Path(ASSET_FILES[asset_id]).name
    return (
        f"이 학습에 필요한 사전학습 가중치({asset_id})를 쓸 수 없습니다"
        + (f": {problem}" if status == "invalid" else ".") + "\n\n"
        "1) 브라우저로 이 파일을 받으세요 (회사망에서 막히면 다른 PC에서 받아 옮겨도 됩니다):\n"
        f"   {SOURCE_URLS[asset_id]}\n"
        "2) '가중치 가져오기'로 받은 파일을 고르거나, 이 폴더에 그대로 넣으세요:\n"
        f"   {user_asset_root()}  (파일 이름: {name})\n\n"
        "manifest는 필요 없습니다. 앱이 확인한 뒤 바로 사용합니다.\n"
        "소스에서 실행 중이면 이 모델만 자동으로 받을 수도 있습니다:\n"
        f"   python python/prepare_builtin_assets.py --output gui/builtin_assets --only {asset_id}\n\n"
        "gui/prepare_model_weights.bat으로도 준비할 수 있습니다.\n"
        + ("SAM2는 무작위 초기화 모드는 지원하지 않습니다." if asset_id.startswith("sam2_") else
           "또는 학습 모드를 '무작위 초기화로 시작'으로 바꾸면 가중치 없이 학습합니다.")
    )


def missing_assets(*, bundle_only: bool = False) -> list[str]:
    """지금 쓸 수 없는 가중치 ID (설치본·사용자 폴더·torch 캐시 어디에도 없거나 손상).

    bundle_only=True면 설치본 묶음만 본다 (빌드: 빌드 PC의 사용자 폴더는 설치본에 들어가지 않는다).
    """
    if not bundle_only:
        return [model_id for model_id in ASSET_FILES if asset_status(model_id)[0] != "ready"]
    root, missing = builtin_asset_root(), []
    for model_id, relative in ASSET_FILES.items():
        path = root / relative
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            _verify(path, root, relative, Path(relative).name)
        except (OSError, RuntimeError):
            missing.append(model_id)
    return missing


def builtin_assets_ready() -> bool:
    try:
        root = builtin_asset_root()
        files = _manifest(root)["files"]
        return all(relative in files and verify_local_asset(model_id, root, files)
                   for model_id, relative in ASSET_FILES.items())
    except (OSError, RuntimeError, ValueError):
        return False


def _manifest(root: Path) -> dict:
    path = root / "manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"기본 모델 가중치 manifest를 읽을 수 없습니다: {path}. "
                           "가중치 준비 도구로 확인하세요.") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("files"), dict):
        raise RuntimeError("기본 모델 가중치 묶음 manifest 형식이 올바르지 않습니다. build.bat을 다시 실행하세요.")
    return value
