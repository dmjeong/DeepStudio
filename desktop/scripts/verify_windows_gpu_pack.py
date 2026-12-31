"""Exercise the real Windows CUDA wheels on a CPU-only Windows builder.

Pass requires package verification, an isolated install, a working CPU path
in both runtimes, and refusal to activate CUDA on a host with no CUDA device.
This test does not measure CUDA compute or approve a physical workstation.
"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import wpf_installer as setup
import wpf_runtime as runtime


def verify(directory: Path):
    root = directory / "app"
    root.mkdir()
    setup.stage_source(root)
    setup.stage_assets(root, None, [])
    archive = directory / "python.tar.gz"
    urlretrieve(setup.PYTHON_URL, archive)
    setup.install_python(root, archive)
    archive.unlink()
    delivery = directory / "offline pack"
    setup.run(root / "Prepare-GPU-Pack.cmd", "--source", delivery, cwd=directory, timeout=1500)
    folder = runtime.find_pack([delivery], None)
    runtime.verify_wheels(folder)
    print("Windows cu128: publisher SHA-256 matches both wheels.", flush=True)
    target = directory / "gpu-candidate"
    runtime.stage_python(root, target, folder)
    gpu = target / "python.exe"
    report = subprocess.check_output([gpu, "-I", "-B", "-c",
        "import torch, torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available())"],
        cwd=root, text=True).strip()
    print("Candidate versions and device availability:", report, flush=True)
    if report != "2.8.0+cu128 0.23.0+cu128 12.8 False":
        raise RuntimeError("Expected a CPU-only runner and pinned Windows CUDA wheels")
    try:
        runtime.runtime_probe(gpu, root, True)
    except runtime.SetupError as error:
        if "GPU-03" not in str(error) or "드라이버" not in str(error):
            raise
        print("An unavailable CUDA device was rejected.", flush=True)
    else:
        raise RuntimeError("A CPU-only runner unexpectedly passed CUDA activation")
    for exe, tag in ((gpu, "2.8.0+cu128"), (root / "runtime/python/python.exe", "2.8.0+cpu")):
        result = runtime.runtime_probe(exe, root, False)
        print(result, flush=True)
        if tag not in result:
            raise RuntimeError(f"Unexpected CPU execution runtime, expected {tag}")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Use a disposable Windows x64 CPU-only CI runner")
    with TemporaryDirectory(prefix="dvs-") as folder:
        verify(Path(folder))
