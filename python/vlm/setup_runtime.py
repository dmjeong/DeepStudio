"""Install the optional image-language runtime outside the desktop's Python environment."""
from importlib.util import find_spec
import os
import subprocess
import sys
import sysconfig
from pathlib import Path


def home():
    root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DeepVisionStudio"
    current = root / "vlm-v2"
    legacy = root / "qwen35-v1"
    # Reuse the already-installed CUDA wheels; model weights are stored separately.
    if not current.exists() and (legacy / "Scripts/python.exe").is_file():
        return legacy
    return current


def check_python():
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
            or sysconfig.get_platform() != "win-amd64"):
        raise SystemExit(f"Python {sys.version.split()[0]} ({sysconfig.get_platform()}) · Windows x64 Python 3.11 필요")
    if find_spec("ensurepip") is None or find_spec("venv") is None:
        raise SystemExit("가상환경을 만들 수 있는 Python 3.11 전체 설치본이 필요합니다.")


def healthy_runtime(python):
    if not Path(python).is_file():
        return False
    try:
        return subprocess.run([python, "-I", __file__, "--check-python"],
                              capture_output=True, timeout=8).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def configure_worker_output():
    """The desktop reads UTF-8 pipes. Python -I ignores PYTHONIOENCODING."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding=None if stream.isatty() else "utf-8",
                               errors="backslashreplace")


def main():
    configure_worker_output()
    check_python()
    if sys.argv[1:] == ["--check-python"]:
        print("DVS_VLM_PYTHON_OK", flush=True)
        return
    import venv
    print(f"VLM 설치에 사용할 Python: {sys.executable}", flush=True)
    import ctypes
    ctypes.windll.kernel32.SetDllDirectoryW(None)
    folder = home()
    python = str(folder / "Scripts/python.exe")
    # A venv launcher can still exist after its base Python was moved or removed.
    if not healthy_runtime(python):
        print("VLM 전용 환경 준비 중", flush=True)
        venv.EnvBuilder(with_pip=True).create(folder)
    subprocess.run([python, "-m", "ensurepip"], check=True)
    pip = [python, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run(pip + ["torch==2.11.0", "torchvision==0.26.0", "--index-url",
                           "https://download.pytorch.org/whl/cu126"], check=True)
    subprocess.run(pip + ["transformers==5.15.1", "peft==0.19.1", "accelerate==1.14.0",
                           "bitsandbytes==0.49.2", "Pillow>=10"], check=True)
    probe = """
import bitsandbytes as bnb
import peft
import torch
from transformers import Gemma4ForConditionalGeneration, Gemma4Processor, Mistral3ForConditionalGeneration, PixtralProcessor
if not torch.cuda.is_available():
    raise SystemExit("NVIDIA CUDA GPU를 사용할 수 없습니다.")
# Exercise the same NF4 kernel and its input gradient before downloading the base weights.
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
layer = bnb.nn.Linear4bit(64, 32, bias=False, compute_dtype=dtype, quant_type="nf4").to("cuda")
x = torch.ones((2, 64), device="cuda", dtype=dtype, requires_grad=True)
layer(x).float().sum().backward()
if x.grad is None or not x.grad.isfinite().all().item():
    raise SystemExit("NF4 역전파 검증 실패")
print(torch.cuda.get_device_name(), "NF4 학습 연산 확인")
"""
    subprocess.run([python, "-c", probe], check=True)
    print("VLM 환경 준비 완료", flush=True)


if __name__ == "__main__":
    main()
