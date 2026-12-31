"""Review files without running custom model code or publishing unverified weights."""
from __future__ import annotations

import json
import re
from pathlib import Path
import shutil
import tempfile
import zipfile

from models import builtin_assets as assets


def verified_digest(asset_id: str, path: Path) -> str:
    """The Windows import button requires a publisher pin or an IT-approved digest."""
    from model_runtime.windows_pack import policy_path

    if asset_id not in assets.ASSET_FILES:
        raise ValueError("가중치 목록에서 대상 백본을 먼저 선택하세요.")
    name = Path(assets.ASSET_FILES[asset_id]).name
    digest = assets.file_sha256(path)
    official = assets.PINNED_SHA256.get(name)
    if asset_id.startswith("sam2_"):
        from models.sam2_assets import get_sam2_asset
        official = get_sam2_asset(asset_id).sha256
    short = re.search(r"-([0-9a-f]{8,})\.pth$", name)
    if not official and not short:
        policy = policy_path().with_name("weights.json")
        if (policy.is_file() and policy.resolve() == policy and policy.stat().st_size <= 1024 * 1024):
            approved = json.loads(policy.read_bytes())
            official = approved.get(asset_id) if isinstance(approved, dict) else None
        if not isinstance(official, str) or not re.fullmatch("[0-9a-fA-F]{64}", official):
            raise ValueError(f"{name} · 승인된 해시가 없습니다. "
                             f"IT에 {policy} 등록을 요청하세요. SHA-256 · {digest}")
    if official and digest != official.lower() or short and not digest.startswith(short.group(1)):
        raise ValueError(f"{name}의 승인된 가중치와 해시가 다릅니다.")
    if short:
        # torchvision filenames carry a truncated pin. Check the backbone tensor
        # schema too, without allocating the model or unpickling arbitrary globals.
        import torch
        from torchvision import models

        backbone = "convnext_tiny" if asset_id == "convnext_v1_tiny" else asset_id
        with torch.device("meta"):
            expected = getattr(models, backbone)(weights=None).state_dict()
        actual = torch.load(path, map_location="meta", weights_only=True)
        # Official old BN weights sometimes omit the tracked batch counter.
        if (not isinstance(actual, dict) or set(actual) - set(expected)
                or any((key not in actual and not key.endswith("num_batches_tracked"))
                       or (key in actual and getattr(actual[key], "shape", None) != tensor.shape)
                       for key, tensor in expected.items())):
            raise ValueError("선택한 모델의 백본 텐서 이름 또는 크기가 다릅니다.")
    return digest


def import_approved(asset_id: str, path: Path, digest: str | None) -> Path:
    # Check the exact bytes we will hand to the existing atomic publisher.
    with tempfile.TemporaryDirectory(prefix="dvs-weight-") as folder:
        saved = Path(folder) / path.name
        shutil.copyfile(path, saved)
        verified = verified_digest(asset_id, saved)
        if digest is not None and verified != digest:
            raise ValueError("확인 이후 가중치가 변경되었습니다. 다시 선택하세요.")
        return assets.import_asset(asset_id, saved)


def _checkpoint(path):
    import torch
    from export.checkpoint_spec import checkpoint_backend, resolve_checkpoint_spec, _upstream_spec
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as package:
            if any(name.endswith("/constants.pkl") for name in package.namelist()):
                raise ValueError("TorchScript 대신 DeepStudio 학습 체크포인트를 선택하세요.")
    try:
        state = torch.load(path, map_location="meta", weights_only=True)
    except Exception as exc:
        raise ValueError("안전 모드에서 읽을 수 없는 체크포인트입니다. 신뢰된 학습 결과를 선택하세요.") from exc
    backend = checkpoint_backend(state)
    if backend == "libreyolo":
        spec = _upstream_spec(state)
    elif backend in {"patchcore", "dinomaly", "sam2"}:
        spec = {**state, "task": "segment" if backend == "sam2" else "anomaly"}
    else:
        spec = resolve_checkpoint_spec(state)
    resume_fields = ["optimizer_state_dict", "scheduler_state_dict", "rng"]
    return {**spec, "backend": backend, "resume_fields": [key for key in resume_fields if state.get(key) is not None]}


def inspect_model(path: Path, project: dict, asset_id=None):
    suffix = path.suffix.lower()
    if asset_id is not None:
        return {"kind": "weight", "id": asset_id, "digest": verified_digest(asset_id, path)}
    if not project:
        raise ValueError("먼저 추론할 프로젝트를 여세요. 사전학습 파일이라면 가중치 탭에서 백본을 선택하세요.")
    if suffix == ".dvsenc":
        from export.model_crypto import MAGIC
        with path.open("rb") as source:
            if source.read(len(MAGIC)) != MAGIC:
                raise ValueError("DeepStudio 암호화 패키지 형식이 아닙니다.")
        return {"kind": "encrypted"}
    if suffix in {".pt", ".pth"}:
        spec = _checkpoint(path)
        kind = "checkpoint"
    elif suffix in {".onnx", ".json"}:
        from export.model_crypto import model_names

        manifest = path.with_suffix(".json") if suffix == ".onnx" else path
        if (not manifest.is_file() or manifest.resolve() != manifest
                or manifest.stat().st_size > 16 * 1024 * 1024):
            raise ValueError("ONNX와 같은 이름의 배포 JSON을 같은 폴더에 두거나 해당 JSON을 직접 선택하세요.")
        spec = json.loads(manifest.read_bytes())
        if not isinstance(spec, dict) or not spec.get("cpp_supported"):
            raise ValueError("내보내기에서 만든 DeepStudio 배포 설정 파일을 선택하세요.")
        graphs = [path.parent / name for name in model_names(spec)]
        if any(not g.is_file() or g.resolve() != g or not g.resolve().is_relative_to(path.parent)
               for g in graphs) or (suffix == ".onnx" and path != graphs[0]):
            raise ValueError("JSON이 지정한 그래프가 없거나 선택한 ONNX 파일과 다릅니다.")
        if not all(spec.get(key) for key in ("input_channels", "input_height", "input_width", "preprocessing")):
            raise ValueError("입력 크기·채널·전처리 정보가 부족합니다. 배포 설정을 다시 내보내세요.")
        kind = "onnx"
    else:
        raise ValueError("지원하지 않는 모델 파일입니다.")
    if spec.get("task") != project.get("task"):
        raise ValueError("모델과 동일한 태스크의 프로젝트를 선택하세요.")
    names = spec.get("class_names") or []
    active = project.get("data", {}).get("class_names") or []
    if names and active and list(names) != list(active):
        with_background = spec["task"] == "segment" and list(names)[1:] == list(active)
        if not with_background:
            raise ValueError("모델과 프로젝트의 클래스 이름 또는 순서가 다릅니다.")
    size = spec.get("input_size")
    if not size:
        size = [spec.get("input_height"), spec.get("input_width")]
    return {"kind": kind, "task": spec["task"], "backend": spec.get("backend", ""),
            "input_size": size, "channels": spec.get("in_channels", spec.get("input_channels")),
            "classes": names, "resume_fields": spec.get("resume_fields", [])}
