"""Prepare a catalog checkpoint on demand without writing into the install."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from models.builtin_assets import ASSET_FILES, SOURCE_URLS, asset_status, import_asset, user_asset_root


def offline_install_root():
    root = Path(__file__).resolve().parents[2]
    # A damaged manifest must not silently switch a deployed worker to developer mode.
    if ((root / "release-manifest.json").exists() or (root / "wpf_runtime.py").exists()
            or (root / "DeepStudio.App.exe").exists() or "DEEPSTUDIO_WEIGHTS_SOURCE" in os.environ):
        return root
    return None


def _setup_folder(root):
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\DeepStudio\WPF\{root.name}",
                                access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                folder = Path(winreg.QueryValueEx(key, "SetupFolder")[0])
            if folder.is_absolute():
                return folder
        except (OSError, TypeError):
            pass
    return None


def _sources(root):
    setup = _setup_folder(root)
    if setup:
        yield setup / "DeepStudio-Weights"
    yield root.parent / "RuntimeCache" / "DeepStudio-Weights"
    if "DEEPSTUDIO_WEIGHTS_SOURCE" in os.environ:
        folder = Path(os.environ["DEEPSTUDIO_WEIGHTS_SOURCE"])
        if not folder.is_absolute() or ".." in folder.parts:
            raise ValueError("DEEPSTUDIO_WEIGHTS_SOURCE에 가중치 폴더의 전체 경로를 지정하세요.")
        yield folder


def checked_asset_status(asset_id):
    status, path, detail = asset_status(asset_id)
    if status == "ready" and offline_install_root():
        from .model_import import verified_digest

        try:
            # A self-authored manifest in the writable cache cannot approve a file.
            verified_digest(asset_id, path)
        except (OSError, ValueError, RuntimeError) as exc:
            return "invalid", None, str(exc)
    return status, path, detail


def weight_folder():
    """Read a per-user preference without touching a possibly disconnected share."""
    from webapp.storage import read_json

    try:
        entry = read_json(user_asset_root() / "source-folder.json")
        path = entry.get("folder") if isinstance(entry, dict) else None
        if isinstance(path, str) and Path(path).is_absolute() and ".." not in Path(path).parts:
            return Path(path)
    except (OSError, ValueError):
        pass
    return None


def _check_folder(folder):
    if not folder or not folder.is_absolute() or ".." in folder.parts or not folder.is_dir():
        raise ValueError(f"가중치 폴더를 열 수 없습니다. 경로와 읽기 권한을 확인하세요. {folder or ''}")
    if folder.resolve(strict=True) != folder:
        raise ValueError(f"가중치 바로가기나 연결된 폴더를 사용할 수 없습니다 · {folder}")
    return folder


def set_weight_folder(value):
    from webapp.storage import write_json

    setting = user_asset_root() / "source-folder.json"
    if value is None:
        setting.unlink(missing_ok=True)
        return ""
    if not isinstance(value, str) or not value:
        raise ValueError("가중치 폴더를 선택하세요.")
    folder = _check_folder(Path(value))
    write_json(setting, {"folder": str(folder)})
    return str(folder)


def folder_candidates(folder, asset_ids, *, context=None):
    """Only inspect known names at the root and one level down, never walk a drive."""
    folder = _check_folder(folder)
    names = {Path(ASSET_FILES[key]).name.casefold(): key for key in asset_ids}
    matches = {key: [] for key in asset_ids}

    def scan(root, descend):
        with os.scandir(root) as files:
            for index, entry in enumerate(files):
                if context and index % 128 == 0 and context.cancelled():
                    raise InterruptedError("가중치 검색 중지")
                if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
                    continue
                if descend and entry.is_dir(follow_symlinks=False):
                    try:
                        scan(Path(entry.path), False)
                    except (PermissionError, FileNotFoundError):
                        continue
                elif (key := names.get(entry.name.casefold())) and entry.is_file(follow_symlinks=False):
                    matches[key].append(Path(entry.path))

    scan(folder, True)
    return matches


def _publish(context, asset_id, source):
    from .model_import import verified_digest

    if source.resolve(strict=True) != source:
        raise ValueError(f"가중치 바로가기나 연결된 폴더를 사용할 수 없습니다 · {source}")
    context.emit("log_message", [f"{asset_id} · {source.name} · {source.stat().st_size:,} bytes"])
    root = user_asset_root()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as directory:
        local = Path(directory) / source.name
        with source.open("rb") as stream, local.open("xb") as target:
            while chunk := stream.read(4 * 1024 * 1024):
                if context.cancelled():
                    return None
                target.write(chunk)
        # Only the private snapshot is verified and published. Ignore share manifests.
        verified_digest(asset_id, local)
        if context.cancelled():
            return None
        saved = import_asset(asset_id, local)
        status, selected, issue = checked_asset_status(asset_id)
        if status != "ready" or selected != saved:
            raise ValueError(issue or "설치본의 동일한 가중치가 우선됩니다. 설치 복구를 실행하세요.")
        context.emit("log_message", [f"승인 가중치 준비 완료 · {saved}"])
        return saved


def import_match(context, asset_id, paths):
    name = Path(ASSET_FILES[asset_id]).name
    if not paths:
        raise ValueError(f"{name} 파일을 찾지 못했습니다. 폴더 바로 아래와 하위 한 단계까지 검색합니다.")
    if len(paths) != 1:
        raise ValueError(f"{name} 파일이 {len(paths)}개입니다. 파일 하나를 직접 선택하세요.")
    return _publish(context, asset_id, paths[0])


def _provision(context, asset_id, install, detail):
    relative = ASSET_FILES[asset_id]
    context.emit("log_message", [f"승인 가중치 확인 · {asset_id} · {relative}"])
    try:
        for folder in _sources(install):
            if context.cancelled():
                return None
            source = folder / relative
            if not source.is_file():
                continue
            return _publish(context, asset_id, source)
    except (OSError, ValueError, RuntimeError) as exc:
        detail = str(exc)
    raise RuntimeError(
        f"ASSET-05 · {asset_id} · {relative} 가중치를 준비하지 못했습니다. {detail}\n"
        "Setup 옆 DeepStudio-Weights 폴더 또는 DEEPSTUDIO_WEIGHTS_SOURCE 공유 경로를 확인하세요. "
        "모델 관리 → 사전학습 가중치 → 가중치 가져오기에서 승인된 파일을 직접 지정할 수도 있습니다. "
        "사내 설치본은 외부에서 자동 다운로드하지 않습니다."
    )


def prepare_weight(context, asset_id, *, use_folder=True):
    if not isinstance(asset_id, str) or asset_id not in SOURCE_URLS:
        raise ValueError("공개 배포처가 등록된 기본 가중치를 선택하세요.")
    if context.cancelled():
        return None
    status, path, detail = checked_asset_status(asset_id)
    if status == "ready":
        return path
    if use_folder and (folder := weight_folder()):
        try:
            matches = folder_candidates(folder, [asset_id], context=context)[asset_id]
        except InterruptedError:
            if context.cancelled():
                return None
            raise
        if matches:
            return import_match(context, asset_id, matches)
    if install := offline_install_root():
        return _provision(context, asset_id, install, detail)

    root = user_asset_root()
    root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[1] / "prepare_builtin_assets.py"
    context.emit("log_message", [f"{asset_id} 사전학습 가중치 준비 · {SOURCE_URLS[asset_id]}"])
    with TemporaryDirectory(prefix=".prepare-", dir=root) as directory:
        staging = Path(directory)
        log_path = staging / "download.log"
        with log_path.open("wb") as output, subprocess.Popen(
            [sys.executable, "-X", "utf8", str(script), "--output", directory, "--only", asset_id, "--strict"],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as child:
            while child.poll() is None:
                if context.cancelled():
                    child.terminate()
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        child.kill()
                    return None
                try:
                    child.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    continue
        if context.cancelled():
            return None
        if child.returncode:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            failure = next((line for line in lines if line.startswith("[failed]")), lines[-1] if lines else "")
            raise RuntimeError(f"{asset_id} 가중치를 준비하지 못했습니다. 모델 관리에서 다시 준비하거나 공식 파일을 가져오세요. {failure}")
        path = import_asset(asset_id, staging / ASSET_FILES[asset_id])
        context.emit("log_message", [f"사전학습 가중치 준비 완료 · {path}"])
        return path


def provision_report(asset_ids, report):
    """IT preflight. Never invoke the developer downloader, even from a checkout."""
    import json

    if offline_install_root() is None:
        raise ValueError("설치본 전용 Python을 사용하거나 DEEPSTUDIO_WEIGHTS_SOURCE를 지정하세요.")
    if not asset_ids or any(key not in SOURCE_URLS for key in asset_ids):
        raise ValueError("model-assets.json의 가중치 ID를 선택하세요.")

    class Progress:
        def cancelled(self):
            return False

        def emit(self, name, args):
            print(*args, flush=True)

    rows = []
    with Path(report).open("x", encoding="utf-8") as stream:
        for key in dict.fromkeys(asset_ids):
            row = {"id": key, "path": ASSET_FILES[key]}
            try:
                path = prepare_weight(Progress(), key, use_folder=False)
                row.update(status="ready", bytes=path.stat().st_size)
            except (RuntimeError, ValueError, OSError) as exc:
                row.update(status="unavailable", reason=str(exc))
            rows.append(row)
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    return int(any(row["status"] != "ready" for row in rows))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="승인 가중치를 오프라인으로 준비하고 누락 목록을 저장합니다.")
    parser.add_argument("--only", required=True, help="쉼표로 구분한 가중치 ID")
    parser.add_argument("--report", required=True, type=Path, help="새 JSON 보고서 파일")
    options = parser.parse_args()
    try:
        sys.exit(provision_report([value.strip() for value in options.only.split(",")], options.report))
    except (OSError, ValueError) as error:
        parser.error(str(error))
