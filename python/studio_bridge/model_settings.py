"""Catalog, trusted model installation and out-of-process model operations."""
import os
from pathlib import Path
import uuid

from core.model_registry import (
    MODEL_ID_RE, ModelRegistry, builtin_model_specs, default_installed_model_root, installed_model_path, registry_with_installed_packs,
)
from models.builtin_assets import (
    ASSET_FILES, BUILTIN_BACKBONE_ASSETS, SOURCE_URLS, builtin_asset_path,
    user_asset_root,
)
from webapp.storage import read_json, restore_project, write_json


def _read_asset(asset_id, *, verify=False):
    if asset_id not in ASSET_FILES:
        raise ValueError("카탈로그의 가중치를 선택하세요.")
    if verify:
        from .weights import checked_asset_status
        status, path, detail = checked_asset_status(asset_id)
    else:
        try:
            path = builtin_asset_path(asset_id, verify=False)
            status, detail = "present", ""
        except FileNotFoundError:
            status, path, detail = "missing", None, ""
        except (OSError, ValueError, RuntimeError) as exc:
            status, path, detail = "invalid", None, str(exc)
    relative = ASSET_FILES[asset_id]
    return {"id": asset_id, "filename": Path(relative).name,
            "status": status, "detail": detail, "path": str(path) if path else None,
            "source": SOURCE_URLS.get(asset_id)}


def model_settings(bridge, data):
    from .weights import weight_folder

    root = default_installed_model_root()
    registry, warnings = registry_with_installed_packs(root)
    builtin = {spec.model_id for spec in builtin_model_specs()}
    models = []
    for spec in registry.list(surface="desktop"):
        path = installed_model_path(spec.model_id, root) if spec.model_id not in builtin else None
        row = {
            "id": spec.model_id, "name": spec.display_name, "task": spec.task,
            "runtimes": spec.runtimes, "capabilities": sorted(spec.capabilities),
            "status": spec.release_status, "built_in": spec.model_id in builtin,
            "version": path.name if path else None, "path": str(path) if path else None,
            "versions": sorted(version.name for version in path.parent.iterdir()
                               if version.is_dir() and not version.is_symlink()
                               and (version / "installed.json").is_file()) if path else [],
            "asset_id": BUILTIN_BACKBONE_ASSETS.get(spec.model_id,
                spec.model_id if spec.model_id in ASSET_FILES else None),
        }
        if spec.model_id in ("patchcore_resnet18", "patchcore_wide_resnet50_2"):
            row["asset_id"] = spec.model_id.removeprefix("patchcore_")
        if path and "windows_native" in spec.runtimes:
            from model_runtime.windows_pack import option_fields
            try:
                row["options"] = option_fields(spec.metadata.get("contracts", {}))
            except ValueError as exc:
                warnings = (*warnings, f"{spec.model_id} · {exc}")
                continue
        models.append(row)
    return {"models": models, "assets": [_read_asset(asset_id) for asset_id in ASSET_FILES],
            "model_root": str(root), "weights_root": str(user_asset_root()),
            "weights_folder": str(weight_folder() or ""), "warnings": warnings}


def _source_path(data, suffix=None):
    value = data.get("path")
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("가져올 로컬 파일의 전체 경로를 선택하세요.")
    path = Path(value).resolve(strict=True)
    if not path.is_file() or (suffix and path.suffix.lower() != suffix):
        raise ValueError(f"가져올 파일 형식을 확인하세요: {path}")
    return path


def _installed_pack(model_id):
    if not isinstance(model_id, str) or not MODEL_ID_RE.fullmatch(model_id):
        raise ValueError("설치된 추가 모델을 선택하세요.")
    if model_id in {model.model_id for model in builtin_model_specs()}:
        raise ValueError("기본 모델의 버전은 설치본에서 관리합니다.")
    path = installed_model_path(model_id)
    if path is None:
        raise ValueError("이 모델의 활성 팩이 없습니다.")
    return path


def _signed_record(target, model_id):
    metadata_file = target / "installed.json"
    hash_file = target / "pack.sha256"
    if any(path.is_symlink() or not path.is_file() for path in (metadata_file, hash_file)):
        raise ValueError("팩 설치 기록의 경로를 확인하세요.")
    metadata = read_json(metadata_file)
    checksum = hash_file.read_text(encoding="ascii").strip()
    if (metadata.get("signed") is not True or metadata.get("model_id") != model_id
            or metadata.get("pack_version") != target.name or metadata.get("content_hash") != checksum):
        raise ValueError("이 팩의 서명 설치 기록을 검증할 수 없습니다.")
    return checksum


def _check_version(target, model_id, version, context, native=None):
    from model_runtime.windows_pack import run_native

    candidate = ModelRegistry.builtin().load_installed_pack(target)
    is_native = "windows_native" in candidate.runtimes
    if (candidate.model_id != model_id or is_native == ("container" in candidate.runtimes)
            or (native is not None and native != is_native)):
        raise ValueError("선택한 모델과 설치 팩의 ID 또는 실행기가 다릅니다.")
    if is_native:
        context.emit("log_message", [f"Windows 모델 팩 시험 · {model_id} {version}"])
        run_native(context, target.resolve(), candidate, version)
    if context.cancelled():
        raise InterruptedError("모델 팩 작업이 취소되었습니다.")


def _activate_pack(model_id, version, context):
    from model_runtime.pack_installer import PACK_VERSION_RE

    selected = _installed_pack(model_id)
    if not isinstance(version, str) or not PACK_VERSION_RE.fullmatch(version):
        raise ValueError("설치된 팩 버전을 선택하세요.")
    target = selected.parent / version
    if target.is_symlink() or not target.is_dir():
        raise ValueError("해당 버전이 설치되어 있지 않습니다.")
    checksum = _signed_record(target, model_id)
    _check_version(target, model_id, version, context)
    write_json(target.parent / "current.json", {"model_id": model_id, "pack_version": version,
                                               "content_hash": checksum, "path": str(target)})
    return target


def _archive_pack(model_id):
    root = default_installed_model_root()
    folder = _installed_pack(model_id).parent
    archive = root.parent / (root.name + "-archive")
    archive.mkdir(parents=True, exist_ok=True)
    if archive.is_symlink() or archive.resolve().parent != root.parent:
        raise ValueError("모델 보관 폴더의 경로를 확인하세요.")
    target = archive / f"{model_id}-{uuid.uuid4().hex[:10]}"
    folder.rename(target)
    return target


def _restore_archived_pack(raw, context):
    from model_runtime.pack_installer import PACK_VERSION_RE

    root = default_installed_model_root()
    parent = root.parent / (root.name + "-archive")
    if not isinstance(raw, str) or not Path(raw).is_absolute():
        raise ValueError("보관한 모델 팩 폴더의 전체 경로를 선택하세요.")
    archive = Path(raw)
    if parent.is_symlink() or archive.is_symlink() or archive.resolve().parent != parent.resolve():
        raise ValueError("모델 보관 폴더에서 보관한 팩을 선택하세요.")
    archive = archive.resolve(strict=True)
    current = archive / "current.json"
    if current.is_symlink():
        raise ValueError("보관본의 버전 기록을 확인하세요.")
    pointer = read_json(current)
    model_id, version = pointer.get("model_id"), pointer.get("pack_version")
    if (not isinstance(model_id, str) or not MODEL_ID_RE.fullmatch(model_id)
            or not isinstance(version, str) or not PACK_VERSION_RE.fullmatch(version)
            or not archive.name.startswith(model_id + "-")):
        raise ValueError("보관본의 모델과 버전 기록을 확인하세요.")
    selected = archive / version
    if selected.is_symlink() or not selected.is_dir():
        raise ValueError("보관한 모델의 활성 버전이 누락되었습니다.")
    checksum = _signed_record(selected, model_id)
    _check_version(selected, model_id, version, context)
    target = root / model_id
    if target.exists() or target.is_symlink():
        raise FileExistsError("같은 ID의 팩이 설치되어 있습니다. 먼저 보관하세요.")
    root.mkdir(parents=True, exist_ok=True)
    # Refresh the pointer before moving the directory. If the move fails, its
    # archive is still well formed and the next attempt can safely retry.
    write_json(current, {"model_id": model_id, "pack_version": version,
                         "path": str(target / version), "content_hash": checksum})
    archive.rename(target)
    return target


def _run_pack(context, data):
    from webapp.worker import model_pack_operation

    operation = data.get("operation")
    if operation not in {"train", "infer", "export"}:
        raise ValueError("모델 팩 작업을 선택하세요.")
    model_id = data.get("model_id")
    pack = _installed_pack(model_id)
    _signed_record(pack, model_id)
    spec = ModelRegistry.builtin().load_installed_pack(pack)
    if spec.model_id != model_id:
        raise ValueError("프로젝트 모델과 설치된 팩 ID가 다릅니다.")
    if data.get("version") and data["version"] != pack.name:
        raise ValueError("실행 요청 전에 모델 버전이 변경되었습니다. 목록을 새로 고치세요.")
    capability = "export_onnx" if operation == "export" else operation
    if capability == "train" and "fit" in spec.capabilities:
        capability = "fit"
    if capability not in spec.capabilities:
        raise ValueError("선택한 모델 팩은 이 작업을 제공하지 않습니다.")
    raw = data.get("project")
    if not raw or raw.get("task") != spec.task:
        raise ValueError("선택한 팩과 동일한 태스크의 기존 프로젝트를 먼저 여세요.")
    project = restore_project(raw)
    dataset = Path(project.data.root)
    base = Path(project.project_dir)
    if any(not path.is_absolute() or path.is_symlink() or not path.is_dir() for path in (dataset, base)):
        raise ValueError("모델 팩의 데이터 루트와 프로젝트 폴더가 필요합니다.")
    work = base / ".deepvision-model-pack-work"
    if work.is_symlink():
        raise ValueError("모델 팩 결과 폴더에 링크를 사용할 수 없습니다.")
    work.mkdir(exist_ok=True)
    request = {key: raw[key] for key in ("task", "training", "data")}
    request.update(project_path=raw["filepath"], model={**raw["model"], "model_id": spec.model_id, "pack_path": str(pack)})
    if "windows_native" in spec.runtimes:
        from filelock import FileLock
        from model_runtime.windows_pack import run_native

        # Keep previous versions' checkpoints separate and pin this job to the
        # directory resolved above even if another client changes current.json.
        for name in (spec.model_id, pack.name):
            work = work / name
            if work.is_symlink() or work.resolve().parent != work.parent.resolve():
                raise ValueError("모델의 결과 폴더가 안전하지 않습니다.")
            work.mkdir(exist_ok=True)
        context.emit("log_message", [f"Windows 모델 · {model_id} {pack.name} · {work}"])
        request["options"] = data.get("options", {})
        with FileLock(work / ".job.lock", timeout=1):
            output = run_native(context, pack, spec, pack.name, operation=operation, request=request, work=work)
        return {"status": "completed", "output": {"result": output, "work_dir": str(work),
                                                   "id": model_id, "version": pack.name}}
    context.emit("log_message", [f"모델 팩 결과 폴더 · {work}"])
    result = model_pack_operation(context, {"operation": operation, "pack_dir": str(pack), "data_dir": str(dataset),
                                            "work_dir": str(work), "request": request,
                                            "cpus": max(1, min(128, os.cpu_count() or 4)), "memory": "8g"})
    if result.get("status") == "completed":
        result["output"]["work_dir"] = str(work)
    return result


def _folder_job(context, data):
    from .weights import folder_candidates, import_match, set_weight_folder, weight_folder

    action = data["action"]
    if action in ("weights_folder_set", "weights_folder_clear"):
        folder = set_weight_folder(data.get("path", "") if action == "weights_folder_set" else None)
        return {"status": "completed", "output": {"weights_folder": folder}}

    key = data.get("asset_id")
    if key is not None and (not isinstance(key, str) or key not in ASSET_FILES):
        raise ValueError("카탈로그의 가중치를 선택하세요.")
    folder = weight_folder()
    # A previously verified copy must work when the source drive is offline.
    cached = _read_asset(key, verify=True) if key else None
    if cached and cached["status"] == "ready":
        return {"status": "completed", "output": {"weights_folder": str(folder or ""),
                                                 "assets": [dict(cached, folder_result="existing")]}}
    matches = folder_candidates(folder, [key] if key else ASSET_FILES, context=context)
    rows = []
    for asset_id, paths in matches.items():
        if context.cancelled():
            return {"status": "cancelled"}
        # Do not hash unrelated multi-GB backbones during a folder import.
        row = cached or _read_asset(asset_id, verify=bool(paths))
        outcome, detail = "missing", ""
        if row["status"] == "ready":
            outcome = "existing"
        elif paths or key:
            try:
                if import_match(context, asset_id, paths) is None:
                    return {"status": "cancelled"}
                row = _read_asset(asset_id, verify=True)
                if row["status"] != "ready":
                    raise RuntimeError(row["detail"] or "가중치 등록 후 검증 실패")
                outcome = "imported"
            except (ValueError, OSError, RuntimeError) as exc:
                outcome, detail = "rejected", str(exc)
                context.emit("log_message", [f"{asset_id} · {detail}"])
        rows.append(dict(row, folder_result=outcome, folder_detail=detail))
    return {"status": "completed", "output": {"weights_folder": str(folder), "assets": rows}}


def model_settings_job(context, data):
    try:
        return _settings_job(context, data)
    except InterruptedError:
        if context.cancelled():
            return {"status": "cancelled"}
        raise


def _settings_job(context, data):
    action = data.get("action")
    if context.cancelled():
        return {"status": "cancelled"}
    if action in ("weights_folder_set", "weights_folder_clear", "weights_folder_import"):
        return _folder_job(context, data)
    if action == "verify":
        asset_id = data.get("asset_id")
        assets = [_read_asset(asset_id, verify=True)]
        return {"status": "completed", "output": {"assets": assets}}
    if action == "weights_prepare":
        from .weights import prepare_weight

        asset_id = data.get("asset_id")
        if prepare_weight(context, asset_id, use_folder=not data.get("skip_folder")) is None:
            return {"status": "cancelled"}
        return {"status": "completed", "output": {"assets": [_read_asset(asset_id, verify=True)]}}
    if action == "model_preview":
        from .model_import import inspect_model
        details = inspect_model(_source_path(data), data.get("project"), data.get("asset_id"))
        return {"status": "completed", "output": details}
    if action in ("weights_add", "weights_import"):
        from .model_import import import_approved
        asset_id = data.get("asset_id")
        if action == "weights_add" and not data.get("digest"):
            raise ValueError("가중치를 먼저 확인하세요.")
        path = import_approved(asset_id, _source_path(data), data.get("digest"))
        context.emit("log_message", [f"승인된 가중치 등록 · {path}"])
        return {"status": "completed", "output": {"assets": [_read_asset(asset_id, verify=True)]}}
    if action in ("pack_preview", "pack_install"):
        from model_runtime.pack_installer import PackInstaller
        from model_runtime.windows_pack import preview, native_trust_store

        source = _source_path(data, ".dvmodel")
        docker_store = data.get("trust_store")
        info = preview(source, docker_store)
        if action == "pack_preview":
            return {"status": "completed", "output": info}
        if data.get("digest") and info["digest"] != data["digest"]:
            raise ValueError("미리보기 이후 모델 팩이 변경되었습니다. 파일을 다시 선택하세요.")
        native = info["runtime"] == "Windows"
        trust_store = native_trust_store() if native else docker_store

        def check(staging, manifest):
            if (manifest.get("model_id"), manifest.get("pack_version")) != (info["id"], info["version"]):
                raise ValueError("선택한 모델과 팩 ID 또는 버전이 다릅니다.")
            _check_version(staging, info["id"], info["version"], context, native)

        package = PackInstaller(default_installed_model_root(), trust_store=trust_store).install(
            source, check_staged=check, expected_digest=info["digest"])
        if installed_model_path(package.model_id) != package.path:
            _activate_pack(package.model_id, package.pack_version, context)
        context.emit("log_message", [f"모델 팩 설치 · {package.model_id} {package.pack_version}"])
        return {"status": "completed", "output": {
            "id": package.model_id, "version": package.pack_version, "path": str(package.path), "signed": package.signed,
        }}
    if action == "pack_activate":
        path = _activate_pack(data.get("model_id"), data.get("version"), context)
        return {"status": "completed", "output": {"path": str(path)}}
    if action == "pack_archive":
        path = _archive_pack(data.get("model_id"))
        return {"status": "completed", "output": {"path": str(path)}}
    if action == "pack_restore":
        path = _restore_archived_pack(data.get("path"), context)
        return {"status": "completed", "output": {"path": str(path)}}
    if action == "pack_run":
        return _run_pack(context, data)
    raise ValueError("지원하지 않는 모델 관리 작업입니다.")
