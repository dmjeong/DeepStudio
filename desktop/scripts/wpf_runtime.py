"""Offline, per-installation WPF runtime selector. Launched only by bundled Python.

The wheel SHA-256 values are publisher pins from the two Windows cp311 links at
https://download.pytorch.org/whl/cu128/{torch,torchvision}/ . A managed build
additionally requires a signature from the runtime key embedded by IT.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile

PINS = {
    "torch-2.8.0+cu128-cp311-cp311-win_amd64.whl":
        "34c55443aafd31046a7963b63d30bc3b628ee4a704f826796c865fdfd05bb596",
    "torchvision-0.23.0+cu128-cp311-cp311-win_amd64.whl":
        "70b3d8bfe04438006ec880c162b0e3aaac90c48b759aa41638dd714c732b182c",
}
PACK = "DeepStudio-GPU"
GPU_DIR = re.compile(r"gpu-[a-f0-9]{12}")
SITE = Path("Lib/site-packages")
CPU = "cpu"


class SetupError(Exception):
    """Actionable failure for the recovery window."""


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def progress(message):
    print(message, file=sys.stderr, flush=True)


def lock_bytes():
    return json.dumps({"format": "DeepStudio/windows-x64-cp311/gpu-v1", "wheels": PINS},
                      separators=(",", ":"), sort_keys=True).encode("ascii")


def sign_pack(folder, key_path):
    """Build-side only. Never generate a trust root from media at install time."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    if key_path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep the signing key outside the distribution folder.")
    key = load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Expected an Ed25519 signing key.")
    verify_wheels(folder)
    atomic_write(folder / "gpu.sig", key.sign(lock_bytes()))


def public_key(pem):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    key = load_pem_public_key(pem)
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("Expected an Ed25519 public key.")
    return key


def verify_signature(folder, key):
    if key is None:
        return
    try:
        signature = folder / "gpu.sig"
        if signature.stat().st_size != 64:
            raise ValueError("signature length")
        public_key(key).verify(signature.read_bytes(), lock_bytes())
    except Exception as error:
        raise SetupError("GPU-03 · 사내 승인 서명이 없거나 유효하지 않습니다. IT에 GPU 팩을 요청하세요.") from error


def verify_wheels(folder):
    for name, digest in PINS.items():
        path = folder / name
        if not path.is_file() or path.is_symlink() or sha256(path) != digest:
            raise SetupError(f"GPU-03 · 누락 또는 SHA-256 불일치 — {name}")


def prepare_pack(parent: Path):
    """Explicit IT command only. The application itself always installs offline."""
    from urllib.parse import quote
    from urllib.request import urlopen

    if not parent.is_absolute():
        raise SetupError("NET-04 · 설치 파일을 모을 폴더의 전체 경로를 입력하세요.")
    folder = parent / PACK
    try:
        if folder.is_symlink():
            raise SetupError("GPU-03 · 링크가 아닌 배포 폴더를 선택하세요.")
        if folder.exists():
            verify_wheels(folder)
            progress("기존 GPU 팩의 SHA-256 확인 완료")
            return folder
        parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(parent).free < 3_600_000_000:
            raise SetupError("DISK-06 · GPU 파일 준비에 3.6GB 이상의 여유 공간이 필요합니다.")
        with tempfile.TemporaryDirectory(dir=parent, prefix=".gpu-prepare-") as scratch:
            staging = Path(scratch) / PACK
            staging.mkdir()
            for name, expected in PINS.items():
                url = "https://download.pytorch.org/whl/cu128/" + quote(name)
                progress(f"PyTorch 공식 파일 수신 중 · {name}")
                digest, total = hashlib.sha256(), 0
                with urlopen(url, timeout=120) as response, (staging / name).open("xb") as stream:
                    if not response.geturl().startswith("https://"):
                        raise SetupError("NET-04 · HTTPS 주소만 사용할 수 있습니다.")
                    while chunk := response.read(2**20):
                        total += len(chunk)
                        if total > 3_600_000_000:
                            raise SetupError("GPU-03 · 승인 파일의 크기 범위를 초과했습니다.")
                        stream.write(chunk)
                        digest.update(chunk)
                        if total // (256 * 2**20) != (total - len(chunk)) // (256 * 2**20):
                            progress(f"{total // 2**20} MiB")
                if digest.hexdigest() != expected:
                    raise SetupError(f"GPU-03 · 내려받은 파일의 SHA-256이 일치하지 않습니다. {name}")
            # Windows rename refuses to replace an existing directory. Concurrent
            # readers see either no GPU pack or both verified files at once.
            staging.rename(folder)
        return folder
    except OSError as error:
        raise SetupError("NET-04 · GPU 파일 준비 실패. 네트워크·인증서·저장 공간·폴더 권한을 확인하거나 "
                         "IT가 준비한 팩을 사용하세요. " + str(error)) from error


def installed_key(root):
    # Removing the IT key from a managed installation must not downgrade policy.
    path = root / "runtime" / "gpu-public.pem"
    manifest = json.loads((root / "release-manifest.json").read_bytes())
    expected = next((entry["sha256"] for entry in manifest["files"]
                     if entry["path"] == "runtime/gpu-public.pem"), None)
    if expected is None and not path.exists():
        return None
    if not path.is_file() or sha256(path) != expected:
        raise SetupError("ENV-01 · GPU 서명 정책 파일을 복구하세요.")
    return path.read_bytes()


def find_pack(folders, key):
    errors = []
    for folder in folders:
        if not folder or not folder.is_absolute():
            continue
        if folder.name.casefold() != PACK.casefold() and not (folder / next(iter(PINS))).is_file():
            folder = folder / PACK
        if not folder.is_dir():
            continue
        missing = [name for name in PINS if not (folder / name).is_file()]
        if missing:
            errors.append("NET-04 · 누락 파일\n" + "\n".join(missing))
            continue
        try:
            verify_signature(folder, key)
        except SetupError as exc:
            errors.append(str(exc))
            continue
        return folder
    raise SetupError("\n".join(errors) or
                     f"NET-04 · {PACK} 폴더를 찾지 못했습니다. 사내 공유 폴더나 오프라인 팩을 지정하세요.\n"
                     + "\n".join(PINS))


def _display_ids():
    """Use Windows Display-class PnP records even if the display driver is absent."""
    import winreg

    ids = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Enum\PCI") as pci:
        for i in range(winreg.QueryInfoKey(pci)[0]):
            hardware = winreg.EnumKey(pci, i)
            if not hardware.upper().startswith("VEN_10DE&"):
                continue
            with winreg.OpenKey(pci, hardware) as devices:
                for j in range(winreg.QueryInfoKey(devices)[0]):
                    with winreg.OpenKey(devices, winreg.EnumKey(devices, j)) as instance:
                        try:
                            ids.extend(winreg.QueryValueEx(instance, "CompatibleIDs")[0])
                        except FileNotFoundError:
                            continue
    return [value for value in ids if "CC_03" in value.upper()]


def hardware():
    try:
        pci = _display_ids()
    except OSError:
        pci = None
    system32 = Path(os.environ["SystemRoot"]) / "System32"
    tool = system32 / "nvidia-smi.exe"
    if not tool.is_file():
        tool = Path(os.environ["ProgramFiles"]) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"
    if not tool.is_file():
        if pci is None:
            raise SetupError("GPU-02 · Windows 장치 목록 조회에 실패했습니다. 장치 관리자에서 디스플레이 어댑터를 확인하세요.")
        if pci:
            raise SetupError("GPU-02 · NVIDIA 장치는 있지만 드라이버를 확인하지 못했습니다. IT 승인 드라이버 설치 후 다시 시작하세요.")
        return []
    try:
        text = subprocess.run([str(tool), "--query-gpu=index,name,driver_version,memory.total,memory.free",
                               "--format=csv,noheader,nounits"], check=True, timeout=10, capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stdout
        rows = list(csv.reader(io.StringIO(text), skipinitialspace=True))
        if not rows or not all(len(row) == 5 for row in rows):
            raise ValueError("unexpected NVIDIA response")
        return [f"GPU {index} · {name} · 드라이버 {driver} · {free}/{total} MiB 사용 가능"
                for index, name, driver, total, free in rows]
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise SetupError("GPU-02 · NVIDIA 조회 실패. 장치 관리자와 드라이버를 확인한 뒤 다시 검사하세요.") from error


def probe_training(cuda):
    """Exercise actual operators, optimizer, save/load and the Python bridge imports."""
    import torch

    torch.set_num_threads(1)
    if cuda:
        import torchvision
        if (torch.__version__ != "2.8.0+cu128" or torchvision.__version__ != "0.23.0+cu128"
                or torch.version.cuda != "12.8" or not torch.cuda.is_available()):
            raise SetupError("GPU-03 · GPU 실행기 버전 또는 드라이버가 호환되지 않습니다.")
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if cuda else ["cpu"]
    if not devices:
        raise SetupError("GPU-02 · CUDA 장치를 찾지 못했습니다.")
    output = []
    for device in devices:
        model = torch.nn.Conv2d(3, 2, 3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        sample = torch.randn(2, 3, 32, 32, device=device)
        before = model.weight.detach().clone()
        loss = model(sample).square().mean()
        loss.backward()
        optimizer.step()
        if torch.equal(before, model.weight) or not torch.isfinite(model.weight).all():
            raise SetupError(f"GPU-03 · {device} 학습 연산 오류")
        with tempfile.TemporaryDirectory(prefix="deepstudio-probe-") as temporary:
            saved = Path(temporary) / "probe.pt"
            torch.save(model.state_dict(), saved)
            check = torch.nn.Conv2d(3, 2, 3).to(device)
            check.load_state_dict(torch.load(saved, map_location=device, weights_only=True))
            if not torch.allclose(model(sample), check(sample)):
                raise SetupError(f"GPU-03 · {device} 학습 결과 재로딩 오류")
        if cuda:
            free, total = torch.cuda.mem_get_info(device)
            output.append(f"{device} · {torch.cuda.get_device_name(device)} · CUDA {torch.version.cuda} · "
                          f"{free // 1048576}/{total // 1048576} MiB")
        else:
            output.append(f"CPU · torch {torch.__version__}")
    return "학습·저장·재로딩 성공\n" + "\n".join(output)


def runtime_probe(python, root, cuda):
    code = "GPU-03" if cuda else "ENV-01"
    try:
        check = subprocess.run([str(python), "-B", str(root / "wpf_runtime.py"),
                                "probe-gpu" if cuda else "probe-cpu"], cwd=root,
                               timeout=180, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError(f"{code} · 실행 환경 검사 실패 — {exc}") from exc
    if check.returncode:
        raise SetupError(f"{code} · 실행 환경 검사 실패\n{(check.stderr or check.stdout)[-1200:]}")
    return check.stdout.strip()


def check_bridge(root):
    """Check the actual service entry point before committing the runtime switch."""
    from model_runtime.worker_protocol import Frame, request_frame

    with tempfile.TemporaryDirectory(prefix="dvs-probe-") as state:
        request = request_frame("hello", "hello", payload=b'{"protocol_version":1}').encode()
        cmd = [sys.executable, "-B", "-u", "-m", "studio_bridge", "--state-dir", state]
        run = subprocess.run(cmd, cwd=root, input=request, capture_output=True, timeout=60)
        if run.returncode:
            raise SetupError("ENV-01 · Python 연결 실패\n" + run.stderr.decode("utf-8", errors="replace")[-800:])
        frame = Frame.read(io.BytesIO(run.stdout))
        if not frame or frame.header.get("request_id") != "hello" or frame.header.get("status") != "ok":
            raise SetupError("ENV-01 · 잘못된 Python 응답입니다. 기본 환경을 복구하세요.")


def stage_python(root, target, copied):
    base = root / "runtime/python"
    site = base / SITE

    def excluded(folder, names):
        return [name for name in names if name == "__pycache__" or (
            Path(folder) == site and (name in {"torch", "torchvision", "torchgen", "functorch", "torchvision.libs"}
                                     or name.startswith(("torch-", "torchvision-"))))]

    shutil.copytree(base, target, ignore=excluded)
    custom = target / SITE / "sitecustomize.py"
    template = custom.read_text(encoding="utf-8")
    location = "root = Path(sys.executable).resolve().parents[2]"
    if location not in template:
        raise SetupError("ENV-01 · 기본 실행 환경의 경로 설정을 확인하세요.")
    custom.write_text(template.replace(location, f"root = Path({str(root)!r})"), encoding="utf-8")
    exe = target / "python.exe"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
    env["PIP_CONFIG_FILE"] = os.devnull
    env["TEMP"] = env["TMP"] = str(copied)
    # Pass only pinned local wheel paths. No pip dependency resolution or network fallback.
    for args in (["install", "--no-deps", "--no-compile", "--no-index", "--no-cache-dir",
                  *(str(copied / name) for name in PINS)], ["check"]):
        run = subprocess.run([str(exe), "-B", "-m", "pip", "--disable-pip-version-check", *args],
                             cwd=root, env=env, timeout=900, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        if run.returncode:
            raise SetupError("GPU-03 · GPU 패키지 설치 또는 의존성 검사 실패\n" + (run.stderr or run.stdout)[-1200:])
    inventory = target / "installed-packages.json"
    info = json.loads(inventory.read_bytes())
    for row in info["distributions"]:
        if row["name"].casefold() in ("torch", "torchvision"):
            row["version"] = row["version"].split("+")[0] + "+cu128"
    info["gpu_wheels"] = PINS
    info.pop("omitted_build_inputs", None)
    inventory.write_text(json.dumps(info, indent=2), encoding="utf-8")


def create_candidate(root, cache, source, name):
    """Never modify a runtime being used by a running session."""
    target = cache / name
    size = sum((source / wheel).stat().st_size for wheel in PINS)
    base = sum(p.stat().st_size for p in (root / "runtime/python").rglob("*") if p.is_file())
    free = shutil.disk_usage(cache).free
    progress(f"설치 파일 무결성 확인 중 · 디스크 여유 {free / 2**30:.1f} GiB")
    if free < base + size + 512 * 2**20:
        raise SetupError("DISK-06 · GPU 팩 임시 복사 공간이 부족합니다.")
    with tempfile.TemporaryDirectory(prefix="wheels-", dir=cache) as temp:
        copied = Path(temp)
        for wheel in PINS:
            shutil.copyfile(source / wheel, copied / wheel)
        # Check the actual bytes we will install even if the source share changes.
        verify_wheels(copied)
        expanded = 0
        for wheel in PINS:
            with zipfile.ZipFile(copied / wheel) as archive:
                expanded += sum(entry.file_size for entry in archive.infolist())
        required = base + expanded * 2 + 512 * 2**20
        available = shutil.disk_usage(cache).free
        if available < required:
            raise SetupError(f"DISK-06 · GPU 설치 공간 부족. 현재 {available / 2**30:.1f} GiB, "
                             f"임시 공간 포함 {required / 2**30:.1f} GiB 필요")
        progress(f"GPU 전용 환경 설치 중 · 필요한 여유 공간 {required / 2**30:.1f} GiB")
        stage_python(root, target, copied)
    progress("GPU별 합성곱 학습, 가중치 저장과 재로딩 검사 중")
    return runtime_probe(target / "python.exe", root, True)


def executable(root, cache, name):
    if name == CPU:
        return root / "runtime/python/python.exe"
    if not isinstance(name, str) or not GPU_DIR.fullmatch(name):
        raise SetupError("GPU-03 · 환경 설정이 손상됐습니다. 기본 환경을 선택하세요.")
    candidate = cache / name / "python.exe"
    if candidate.resolve() != candidate:
        raise SetupError("GPU-03 · GPU 환경 경로가 올바르지 않습니다.")
    return candidate


def activate(root, cache, mode, source=None, *, detect=hardware):
    selector = cache / "selected.json"
    current = {}
    if selector.exists():
        try:
            current = json.loads(selector.read_bytes())
            executable(root, cache, current["name"])
        except (KeyError, TypeError, ValueError, SetupError) as exc:
            if mode != CPU:
                raise SetupError("GPU-03 · 환경 선택 기록 오류. 기본 환경을 선택하세요.") from exc
            current = {}
    release = sha256(root / "release-manifest.json")
    previous = current.get("name", CPU)
    if current.get("release") != release:
        current, previous = {}, CPU
    if mode == "auto" and current:
        path = executable(root, cache, previous)
        if not path.is_file():
            raise SetupError("GPU-03 · 이전 실행 환경이 누락됐습니다. GPU 환경을 다시 준비하거나 CPU를 선택하세요.")
        return str(path), current.get("message", "")
    if mode == "rollback" and not current.get("previous"):
        raise SetupError("GPU-03 · 이 버전에서 이전에 확인한 환경이 없습니다.")
    hardware_rows = []
    if mode in ("auto", "retry", "install"):
        hardware_rows = detect()
        if mode == "install" and not hardware_rows:
            raise SetupError("GPU-02 · NVIDIA 장치를 찾지 못했습니다. 장치 관리자에서 확인하세요.")
    if hardware_rows:
        key = installed_key(root)
        folder = find_pack(source, key)
        # The release digest fixes both CUDA wheel versions. An explicit retry on
        # a healthy GPU installation must not consume another full runtime.
        reuse = previous != CPU and executable(root, cache, previous).is_file()
        if reuse:
            verify_wheels(folder)
            try:
                report = runtime_probe(executable(root, cache, previous), root, True)
            except SetupError:
                reuse = False
            else:
                name = previous
        if not reuse:
            name = "gpu-" + uuid.uuid4().hex[:12]
            try:
                report = create_candidate(root, cache, folder, name)
            except Exception:
                shutil.rmtree(cache / name, ignore_errors=True)
                raise
    else:
        name = current["previous"] if mode == "rollback" else previous if mode == "test" else CPU
        exe = executable(root, cache, name)
        if name != CPU:
            hardware_rows = detect()
        report = runtime_probe(exe, root, name != CPU)
    message = "\n".join([*hardware_rows, report])
    if mode != "test":
        entry = {"name": name, "previous": previous if name != previous else current.get("previous"),
                 "release": release, "message": message}
        atomic_write(selector, json.dumps(entry, ensure_ascii=False).encode())
    return str(executable(root, cache, name)), message


@contextlib.contextmanager
def setup_lock(cache):
    """Do not serialize regular engine sessions. Only provisioning holds the lock."""
    import msvcrt

    with (cache / "provision.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SetupError("ENV-01 · 다른 창에서 환경을 준비하고 있습니다. 완료 후 다시 시도하세요.") from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("auto", "retry", "install", "cpu", "rollback", "test", "probe-cpu", "probe-gpu", "sign", "prepare"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--signing-key", type=Path)
    args = parser.parse_args()
    if args.action == "sign":
        if not args.source or not args.signing_key:
            parser.error("sign requires --source and --signing-key")
        sign_pack(args.source, args.signing_key)
        return
    if not sys.flags.isolated or sys.version_info[:2] != (3, 11) or sys.platform != "win32":
        raise SetupError("ENV-01 · 설치된 Windows 전용 Python 3.11 x64를 사용하세요.")
    if args.action.startswith("probe-"):
        import numpy, cv2, onnxruntime, openvino, torchvision, webapp.worker, studio_bridge
        check_bridge(Path(__file__).resolve().parent)
        print(probe_training(args.action == "probe-gpu"))
        return
    root = Path(__file__).resolve().parent
    if args.action == "prepare":
        pack = prepare_pack(args.source or root.parent / "RuntimeCache")
        print(f"GPU 파일 검증 완료 · {pack}")
        print("사내 서명 빌드는 IT 서명이 추가로 필요합니다. 설치 PC에서 DeepStudio Repair의 자동 설정을 다시 실행하세요.")
        return
    cache = root.parent / "Accelerators" / root.name
    cache.mkdir(parents=True, exist_ok=True)
    folders = [args.source]
    if args.action in ("auto", "retry"):
        import winreg

        with contextlib.suppress(OSError):
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\DeepStudio\WPF\{root.name}",
                                access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                folders.append(Path(winreg.QueryValueEx(key, "SetupFolder")[0]))
        folders.append(root.parent / "RuntimeCache" / PACK)
        if shared := os.environ.get("DEEPSTUDIO_RUNTIME_SOURCE"):
            folders.append(Path(shared))
    with setup_lock(cache):
        path, message = activate(root, cache, args.action, folders)
    print(json.dumps({"python": path, "message": message}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc) if isinstance(exc, SetupError) else f"ENV-01 · {exc}", file=sys.stderr)
        sys.exit(1)
