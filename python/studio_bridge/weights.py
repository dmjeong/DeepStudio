"""Prepare a catalog checkpoint on demand without writing into the install."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from models.builtin_assets import ASSET_FILES, SOURCE_URLS, asset_status, import_asset, user_asset_root


def prepare_weight(context, asset_id):
    if not isinstance(asset_id, str) or asset_id not in SOURCE_URLS:
        raise ValueError("공개 배포처가 등록된 기본 가중치를 선택하세요.")
    if context.cancelled():
        return None
    status, path, _ = asset_status(asset_id)
    if status == "ready":
        return path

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
