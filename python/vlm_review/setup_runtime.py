"""Install Qwen's optional runtime outside the desktop's Python environment."""
import os
import subprocess
import sys
import venv
from pathlib import Path


def home():
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DeepVisionStudio" / "qwen35-v1"


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        raise SystemExit("Windows 64비트 Python 3.11을 설치한 후 다시 실행하세요.")
    import ctypes
    ctypes.windll.kernel32.SetDllDirectoryW(None)
    folder = home()
    if not (folder / "Scripts/python.exe").exists():
        print("VLM 전용 환경 준비 중", flush=True)
        venv.EnvBuilder(with_pip=True).create(folder)
    python = str(folder / "Scripts/python.exe")
    pip = [python, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run(pip + ["torch==2.11.0", "torchvision==0.26.0", "--index-url",
                           "https://download.pytorch.org/whl/cu126"], check=True)
    subprocess.run(pip + ["transformers==5.15.1", "peft==0.19.1", "accelerate==1.14.0",
                           "bitsandbytes==0.49.2", "Pillow>=10"], check=True)
    probe = """
import bitsandbytes as bnb
import peft
import torch
from transformers import Qwen3_5ForConditionalGeneration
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
