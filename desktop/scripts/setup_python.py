"""Prepare the WPF source build's own Python environment on Windows."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]


def prepare(root: Path, mode: str) -> Path:
    if not shutil.which("git"):
        raise RuntimeError("SAM2 설치에 Git이 필요합니다. https://git-scm.com/download/win 에서 설치 후 다시 실행하세요.")

    target = root / "desktop/artifacts/python-env"
    python = target / "Scripts/python.exe"
    if python.resolve() != python or (target / "Lib/site-packages").resolve() != target / "Lib/site-packages":
        raise RuntimeError(f"연결된 폴더나 실행 파일에는 설치할 수 없습니다. {target}")
    if target.exists() and not (target / "pyvenv.cfg").is_file():
        raise RuntimeError(f"전용 가상환경이 아닌 폴더가 있습니다. 다른 곳으로 옮긴 후 다시 실행하세요. {target}")

    # Never inherit a terminal's pip install destination or Python search paths.
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE",
                "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PIP_PYTHON"):
        env.pop(key, None)
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_REQUIRE_VIRTUALENV="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               SAM2_BUILD_CUDA="0", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")

    def run(*args, **kwargs):
        subprocess.run([str(python), *args], cwd=root, env=env, check=True, **kwargs)

    print(f"[1/4] WPF 전용 Python 준비  {target}", flush=True)
    if not python.is_file():
        subprocess.run([sys.executable, "-I", "-m", "venv", "--copies", str(target)],
                       cwd=root, env=env, check=True)
    run("-I", "-c", "import sys; from pathlib import Path; "
        "sys.exit(sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix or Path(sys.prefix) != Path(sys.argv[1]))", str(target))
    run("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

    print(f"[2/4] PyTorch 설치 및 장치 확인  {mode}", flush=True)
    run("gui/prepare_torch_runtime.py", "--accelerator", "cuda" if mode == "gpu" else mode)
    print("[3/4] 학습·추론·내보내기 패키지 설치", flush=True)
    # Use the same dependency pins as the existing GPU training environment.
    # SAM2's build expects the already selected PyTorch and no local CUDA toolkit.
    run("-m", "pip", "install", "--no-build-isolation", "-r", "gui/requirements.txt")
    run("-m", "pip", "check")

    print("[4/4] WPF 엔진 시작 확인", flush=True)
    env["PYTHONPATH"] = str(root / "python")
    with TemporaryDirectory(prefix="wpf-python-") as state:
        run("-u", "-m", "studio_bridge", "--state-dir", state, input=b"", timeout=90)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="auto", type=str.lower, choices=("auto", "cpu", "gpu"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or sysconfig.get_platform() != "win-amd64":
        parser.error("Windows x64 Python 3.11에서 실행하세요.")
    try:
        python = prepare(ROOT, args.mode)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[오류] {exc}\n위 오류를 해결한 뒤 Setup-Python.bat을 다시 실행하세요.", file=sys.stderr)
        return 1
    print(f"[완료] {python}\nVisual Studio에서 DeepStudio.App을 시작 프로젝트로 선택하고 F5를 누르세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
