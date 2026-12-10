"""Official SAM2.1 pretrained-asset discovery, download, and model loading.

The Studio keeps the large checkpoint files out of source control.  The release
builder obtains them from Meta's official download servers or Hugging Face mirror, verifies
them in the bundled asset manifest, and the application loads them through the
official SAM-2 package. This mapping is shared by native inference, fine-tuning
and ONNX export.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sam2Asset:
    model_id: str
    variant: str
    hub_model_id: str
    filename: str
    config_name: str

    @property
    def sha256(self) -> str:
        return SAM2_SHA256[self.model_id]


SAM2_ASSETS: dict[str, Sam2Asset] = {
    "sam2_hiera_tiny": Sam2Asset("sam2_hiera_tiny", "Hiera Tiny", "facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "sam2_hiera_small": Sam2Asset("sam2_hiera_small", "Hiera Small", "facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "sam2_hiera_base_plus": Sam2Asset("sam2_hiera_base_plus", "Hiera Base+", "facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "sam2_hiera_large": Sam2Asset("sam2_hiera_large", "Hiera Large", "facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
}

# Publisher LFS SHA256 (not the Xet hash), verified on 2026-10-29 at
# https://huggingface.co/facebook/sam2.1-hiera-{variant}/blob/main/{filename}
SAM2_SHA256 = {
    "sam2_hiera_tiny": "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    "sam2_hiera_small": "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    "sam2_hiera_base_plus": "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
    "sam2_hiera_large": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
}


def get_sam2_asset(model_id: str) -> Sam2Asset:
    try:
        return SAM2_ASSETS[model_id]
    except KeyError as exc:
        raise ValueError(f"지원하지 않는 SAM2 모델 ID: {model_id}") from exc


def download_sam2_pretrained(model_id: str, cache_dir: str | Path | None = None) -> Path:
    """Fetch a pinned official file using the same native CA support as ResNet."""
    from models.model_download import cached_https_weights
    from urllib.error import URLError

    asset = get_sam2_asset(model_id)
    target = (Path(cache_dir).expanduser() if cache_dir is not None else
              Path.home() / ".cache" / "deepvisionstudio" / "sam2")
    if not target.is_absolute():
        raise ValueError("SAM2 가중치 저장 위치는 절대 경로여야 합니다.")
    # Both are publisher-owned sources of the exact same checkpoint. A failed
    # network connection may try the mirror; a hash mismatch must remain fatal.
    urls = (
        f"https://dl.fbaipublicfiles.com/segment_anything_2/092824/{asset.filename}",
        f"https://huggingface.co/{asset.hub_model_id}/resolve/main/{asset.filename}",
    )
    errors = []
    for url in urls:
        try:
            return cached_https_weights(url, target / asset.filename, asset.sha256).resolve()
        except (URLError, OSError) as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"SAM2.1 {asset.variant} 공식 가중치 다운로드 실패:\n" + "\n".join(errors))


def load_sam2_pretrained(model_id: str, *, device: str = "cpu", checkpoint_path: str | Path | None = None):
    """Build an official SAM2.1 image model from a downloaded checkpoint."""
    asset = get_sam2_asset(model_id)
    if checkpoint_path is None:
        from models.builtin_assets import builtin_asset_path
        path = builtin_asset_path(model_id)
    else:
        path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SAM2 가중치 파일이 없습니다: {path}")
    try:
        from sam2.build_sam import build_sam2
    except ImportError as exc:
        raise RuntimeError("SAM2 공식 런타임이 없습니다. build.bat으로 설치본을 다시 빌드하세요.") from exc
    try:
        model = build_sam2(asset.config_name, ckpt_path=str(path), device=device, mode="eval")
    except Exception as exc:
        raise RuntimeError(f"SAM2.1 {asset.variant} 로드 실패: {exc}") from exc

    if hasattr(model, 'state_dict'):
        model.dvs_base_checkpoint = {'model_id': model_id, 'path': str(path.resolve()),
                                     'sha256': _file_sha256(path)}
    return model


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _delta_base(model_id, payload, checkpoint_path, device):
    provenance = payload.get("base_checkpoint")
    if provenance is None:
        return load_sam2_pretrained(model_id, device=device)
    if not isinstance(provenance, dict):
        raise ValueError("SAM2 기반 가중치 provenance 형식 오류")  # noqa: TRY004 - invalid checkpoint metadata
    digest = provenance.get("sha256")
    if (
        provenance.get("model_id") != model_id
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("SAM2 기반 가중치 model_id 또는 SHA256 오류")
    candidates = []
    from models.builtin_assets import builtin_asset_path

    try:
        candidates.append(builtin_asset_path(model_id))
    except (FileNotFoundError, RuntimeError):
        # A selected local source remains valid without a separate bundled copy.
        candidates = []
    hint = provenance.get("path")
    if isinstance(hint, str) and hint:
        candidates.append((checkpoint_path.parent / hint).resolve())
    for candidate in candidates:
        if candidate.is_file() and _file_sha256(candidate) == digest:
            return load_sam2_pretrained(
                model_id, device=device, checkpoint_path=candidate
            )
    raise ValueError(
        "SAM2 학습 당시와 SHA256이 같은 기반 가중치를 찾을 수 없습니다. 원본 파일 또는 기본 가중치 설치를 확인하세요."
    )


def _fine_tune_payload(path: Path):
    """Read only the Studio SAM2 checkpoint marker, returning ``None`` for an
    official SAM2 checkpoint.  The caller has already selected this local file.
    """
    try:
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        # Official checkpoints are owned by SAM2's builder.  Do not reject one
        # here merely because a future upstream serialization changes.
        return None
    if isinstance(payload, dict) and payload.get("type") == "sam2_finetune":
        return payload
    return None


def load_sam2_checkpoint(model_id: str, *, device: str = "cpu",
                         checkpoint_path: str | Path | None = None):
    """Load either a bundled official checkpoint or a Studio fine-tune result.

    Fine-tune files deliberately contain only changed prompt/mask-decoder
    weights layered on the immutable bundled official asset.  This keeps the variant/config contract
    explicit and makes the same artifact usable by native inference and ONNX
    export without an internet download.
    """
    if checkpoint_path is None:
        return load_sam2_pretrained(model_id, device=device)
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SAM2 가중치 파일이 없습니다: {path}")
    payload = _fine_tune_payload(path)
    if payload is None:
        return load_sam2_pretrained(model_id, device=device, checkpoint_path=path)
    saved_model_id = payload.get("model_id")
    if saved_model_id != model_id:
        raise ValueError(f"SAM2 체크포인트는 {saved_model_id}용이며 선택한 모델은 {model_id}입니다.")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("SAM2 미세조정 체크포인트에 model_state_dict가 없습니다.")
    model = _delta_base(model_id, payload, path, device)
    try:
        _missing, unexpected = model.load_state_dict(state, strict=False)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("SAM2 미세조정 체크포인트의 모델 구조가 맞지 않습니다.") from exc
    if unexpected or any(name.startswith(("sam_prompt_encoder.", "sam_mask_decoder.")) for name in _missing):
        raise ValueError("SAM2 미세조정 체크포인트의 모델 구조가 선택한 Hiera 변형과 다릅니다.")
    region = payload.get("original_size_region")
    if region is not None:
        from models.sam2_native import configure_native_region
        configure_native_region(model, region)
    model.dvs_multimask_output = False
    names = payload.get("class_names") or []
    model.dvs_foreground_label = names[1] if len(names) == 2 else None
    if hasattr(model, 'sam_mask_decoder'):
        model.sam_mask_decoder.dynamic_multimask_via_stability = False
    return model
