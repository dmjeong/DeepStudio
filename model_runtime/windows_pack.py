"""Signed native add-ons. Only machines provisioned with IT publisher keys run code.

Use the active DeepStudio private interpreter and its offline dependencies.
A process boundary protects Python state. It is not a sandbox for third-party code.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile, BadZipFile

from .pack_installer import PackInstaller, _safe_name, _sha256
from .pack_signing import load_trusted_keys, verify_pack_signature

_COMMANDS = {"train": "train", "fit": "train", "infer": "infer", "export_onnx": "export"}
_MAX_CODE = 16 * 1024 * 1024


def policy_path() -> Path:
    """Use an administrator-managed location, never a key picked in the app."""
    if os.name == "nt":
        import ctypes

        location = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x26, None, 0, location):
            raise ValueError("Windows Program Files 폴더를 확인하지 못했습니다.")
        return Path(location.value) / "DeepStudio" / "Trust" / "windows-models.json"
    # Allows isolated execution of the Windows worker contract in development.
    return Path(os.environ.get("DEEPSTUDIO_NATIVE_TEST_KEYS", "/etc/deepstudio/windows-models.json"))


def native_trust_store() -> Path:
    target = policy_path()
    if not target.is_file() or target.is_symlink() or target.resolve() != target:
        raise ValueError(f"Windows 모델 발행자 키가 필요합니다. IT 담당자에게 설치 요청 · {target}")
    return target


def preview(source: Path, docker_store=None):
    """Bound metadata reads before the registry opens the zip. No plugin import."""
    from core.model_registry import ModelRegistry

    try:
        with ZipFile(source) as archive:
            if archive.getinfo("manifest.json").file_size > 1024 * 1024:
                raise ValueError("모델 팩 설명 파일이 너무 큽니다.")
            manifest = json.loads(archive.read("manifest.json"))
    except (KeyError, BadZipFile, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("모델 팩의 manifest.json을 읽을 수 없습니다.") from exc
    spec = ModelRegistry.builtin().load_pack(source)
    native = "windows_native" in spec.runtimes
    if native == ("container" in spec.runtimes):
        raise ValueError("추가 모델은 Windows 또는 Docker 중 실행기 하나만 지정하세요.")
    if not manifest.get("signature"):
        raise ValueError("unsigned · 서명되지 않은 모델 팩입니다.")
    installer = PackInstaller(Path.cwd(), trust_store=native_trust_store() if native else docker_store)
    # Verify producer metadata and signed asset list. Installation verifies all file bytes.
    with ZipFile(source) as archive:
        if archive.getinfo("checksums.json").file_size > 4 * 1024 * 1024:
            raise ValueError("모델 팩 해시 목록이 너무 큽니다.")
        hashes = json.loads(archive.read("checksums.json"))["files"]
    publisher = verify_pack_signature(manifest, hashes, installer.trusted_keys)
    if native:
        validate_contract(manifest)
    return {"id": spec.model_id, "version": manifest["pack_version"], "name": spec.display_name,
            "publisher": publisher, "runtime": "Windows" if native else "Docker", "task": spec.task,
            "operations": sorted(spec.capabilities), "input_size": spec.input_size,
            "input_channels": spec.input_channels, "requirements": manifest.get("runtime_requirements", {}),
            "license": manifest.get("license", {}).get("spdx", ""), "digest": _sha256(source)}


def option_fields(contracts):
    """Small declarative controls. Never eval a manifest expression or UI fragment."""
    fields = contracts.get("windows_options", {}) if isinstance(contracts, dict) else {}
    if not isinstance(fields, dict) or len(fields) > 12:
        raise ValueError("모델 설정은 12개까지 지정하세요.")
    for key, field in fields.items():
        if not isinstance(field, dict) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", key):
            raise ValueError("모델 설정 이름을 확인하세요.")
        choices, label = field.get("choices"), field.get("label")
        if (not isinstance(label, str) or not 1 <= len(label) <= 60 or not isinstance(choices, list)
                or not 1 <= len(choices) <= 50
                or any(not isinstance(item, str) or not 1 <= len(item) <= 64 for item in choices)
                or field.get("default") not in choices):
            raise ValueError(f"모델 옵션 {key}의 선택지와 기본값을 확인하세요.")
    return fields


def _selected_options(manifest, values):
    fields = option_fields(manifest["contracts"])
    if not isinstance(values, dict) or set(values) - fields.keys():
        raise ValueError("선언하지 않은 모델 설정입니다.")
    result = {}
    for name, field in fields.items():
        selected = values.get(name, field["default"])
        if selected not in field["choices"]:
            raise ValueError(f"지원하지 않는 모델 설정입니다 · {name}")
        result[name] = selected
    return result


def validate_contract(manifest):
    requirements = manifest.get("runtime_requirements") or {}
    contracts = manifest.get("contracts") or {}
    license_info = manifest.get("license") or {}
    if (requirements.get("windows_api") != 1 or not manifest.get("worker_entrypoint")
            or not all(license_info.get(key) for key in ("spdx", "source", "revision"))):
        raise ValueError("Windows 모델 API 1, 작업 진입점, 라이선스와 출처를 지정하세요.")
    if not all(contracts.get(key) for key in ("labels", "preprocess", "outputs")):
        raise ValueError("모델의 라벨·전처리·출력 규격을 선언하세요.")
    option_fields(contracts)
    if "desktop" not in manifest.get("metadata", {}).get("surfaces", ["desktop"]):
        raise ValueError("데스크톱에서 실행할 수 없는 모델 팩입니다.")
    capabilities = set(manifest["capabilities"])
    if ("infer" not in capabilities or capabilities - _COMMANDS.keys()
            or {"train", "fit"} <= capabilities):
        raise ValueError("Windows 모델에 infer와 지원하는 작업만 선언하세요.")
    smoke = contracts.get("windows_test", {})
    for cap in capabilities:
        if not isinstance(smoke.get(_COMMANDS[cap]), dict) or not smoke.get(_COMMANDS[cap]):
            raise ValueError(f"Windows 모델의 {cap} 시험 결과 기준이 없습니다.")
    if not isinstance(requirements.get("packages"), dict):
        raise ValueError("필요한 라이브러리와 버전을 packages에 고정하세요.")
    for package, version in requirements["packages"].items():
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", package) or not isinstance(version, str)
                or not re.fullmatch(r"[A-Za-z0-9_.+!-]+", version)):
            raise ValueError("모델 의존성의 패키지 이름과 고정 버전을 확인하세요.")
        try:
            detected = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            detected = "미설치"
        if detected != version:
            raise ValueError(f"전용 환경에서 {package} {version} 필요 · 현재 {detected}. IT 승인 환경을 복구하세요.")


def _snapshot(root: Path, code: Path, spec, version):
    """Only verified Python sources enter sys.path. Unlisted files cannot shadow them."""
    paths = {}
    for item in root.rglob("*"):
        if (item.is_symlink() or item.resolve() != item
                or (hasattr(item, "is_junction") and item.is_junction())):
            raise ValueError("Windows 모델에는 링크를 사용할 수 없습니다.")
        if item.is_file():
            paths[item.relative_to(root).as_posix()] = item
    for name, limit in (("manifest.json", 1024 * 1024), ("checksums.json", 4 * 1024 * 1024)):
        if name not in paths or paths[name].stat().st_size > limit:
            raise ValueError(f"Windows 모델의 {name}을 확인하세요.")
    raw = paths["manifest.json"].read_bytes()
    manifest = json.loads(raw)
    hashes = json.loads(paths["checksums.json"].read_bytes())["files"]
    if (manifest["model_id"] != spec.model_id or manifest["pack_version"] != version
            or manifest["task"] != spec.task or set(manifest["capabilities"]) != spec.capabilities
            or "windows_native" not in manifest["runtimes"] or "container" in manifest["runtimes"]):
        raise ValueError("모델 설치 정보와 선언이 다릅니다.")
    verify_pack_signature(manifest, hashes, load_trusted_keys(native_trust_store()))
    validate_contract(manifest)
    if set(hashes) != paths.keys() - {"installed.json", "pack.sha256", "checksums.json"}:
        raise ValueError("Windows 팩의 서명 파일 목록이 일치하지 않습니다.")
    code.mkdir()
    total = 0
    for name, digest in hashes.items():
        if _safe_name(name) != name:
            raise ValueError("Windows 모델 경로 오류")
        path = paths[name]
        if name.lower().endswith(".py") or name == "manifest.json":
            total += path.stat().st_size
            if total > _MAX_CODE:
                raise ValueError("Windows 모델의 Python 코드가 16MB를 초과했습니다.")
            path = code / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw if name == "manifest.json" else paths[name].read_bytes())
        if _sha256(path) != digest.lower():
            raise ValueError(f"모델 파일이 변경되었습니다 · {name}")
    return manifest


def run_native(context, root: Path, spec, version, *, operation=None, request=None, work=None):
    """Run install checks or one project job against a pinned version."""
    with TemporaryDirectory(prefix="dvs-native-") as tmp:
        temp = Path(tmp)
        manifest = _snapshot(root, temp / "code", spec, version)
        smoke = operation is None
        available = {_COMMANDS[key] for key in spec.capabilities}
        commands = [name for name in ("train", "infer", "export") if name in available] if smoke else [operation]
        if not set(commands) <= available:
            raise ValueError("선택한 모델의 지원 작업을 확인하세요.")
        if smoke:
            work = temp / "test"
            work.mkdir()
        job = {**(request or {}), "pack_dir": str(root), "work_dir": str(work), "smoke_test": smoke}
        job["options"] = _selected_options(manifest, job.get("options", {}))
        (temp / "request.json").write_text(json.dumps([commands, job], allow_nan=False), encoding="utf-8")
        if context is not None and context.cancelled():
            raise InterruptedError("모델 팩 작업이 취소되었습니다.")
        script = Path(__file__).with_name("windows_pack_worker.py")
        with (temp / "error.txt").open("wb") as log:
            child = subprocess.Popen(
                [sys.executable, "-I", "-B", "-X", "utf8", str(script)],
                cwd=temp, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            deadline = time.monotonic() + 180 if smoke else None
            try:
                while child.poll() is None:
                    if context is not None and context.cancelled():
                        raise InterruptedError("모델 팩 작업이 취소되었습니다.")
                    if deadline and time.monotonic() >= deadline:
                        raise TimeoutError("Windows 모델 시험이 180초를 초과했습니다.")
                    time.sleep(0.1)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        result = temp / "result.json"
        if child.returncode or not result.is_file():
            with (temp / "error.txt").open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
                raise ValueError("Windows 모델 실행 실패 · " + log.read().decode("utf-8", errors="replace"))
        if result.stat().st_size > 1024 * 1024:
            raise ValueError("실행 결과가 너무 큽니다. 큰 결과는 작업 폴더에 파일로 저장하세요.")
        outputs = json.loads(result.read_bytes())
        if smoke:
            for command in commands:
                expected = manifest["contracts"]["windows_test"][command]
                if any(k not in outputs[command] or outputs[command][k] != v for k, v in expected.items()):
                    raise ValueError(f"Windows 모델의 {command} 예제 결과가 예상값과 다릅니다.")
            return outputs
        return outputs[operation]
