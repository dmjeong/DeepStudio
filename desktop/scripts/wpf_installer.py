"""Stage, build and verify the offline DeepStudio WPF Windows installer."""

from __future__ import annotations

import argparse
from importlib import metadata
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from uuid import NAMESPACE_URL, uuid5
from xml.etree import ElementTree

from wpf import APP, DESKTOP, ROOT, check_encrypted_export, make_fixture

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packaging" / "windows"))
sys.path.insert(0, str(ROOT / "python"))
from model_runtime.worker_protocol import Frame, request_frame
from payload_manifest import collect_payload, sha256, verify_payload
from models.builtin_assets import ASSET_FILES, SOURCE_URLS, verify_local_asset


INSTALLER = DESKTOP / "installer"
PYTHON_VERSION = "3.11.18"
PYTHON_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261124/"
              "cpython-3.11.18%2B20261124-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
PYTHON_SHA256 = "ae1f5a86e700982f23eefec97fd71622a5719b5b7b952c0a43bad94c63a47825"
SAM2_SOURCE = "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
BAL_EXTENSION = "WixToolset.BootstrapperApplications.wixext/5.0.2"
MINIMUM_PAYLOAD = (
    "DeepStudio.App.exe", "wpf_runtime.py", "wpf_acceptance.py", "Prepare-GPU-Pack.cmd", "Verify-Workstation.cmd", "tools/verify_wpf_models.py", "runtime/python/python.exe", "runtime/python/python311.dll",
    "runtime/python/msvcp140.dll", "python/studio_bridge/__main__.py",
    "Examples/cpp/CMakeLists.txt", "Examples/csharp/OnnxExample.csproj", "THIRD_PARTY_NOTICES.md",
    "model-assets.json", "runtime/python/installed-packages.json", "licenses/.NET/LICENSE.txt",
)
MAX_SETUP = 2_000_000_000
MAX_MSI_FILE = 2**31 - 1
PLACEMENTS = {
    "python": "python", "gui": "gui", "webapp": "webapp", "model_runtime": "model_runtime",
    "model_sdk": "model_sdk", "tools": "tools", "example": "Examples",
    "sdk/csharp": "sdk/csharp", "cpp": "cpp", "licenses": "licenses",
    "packaging/windows/models": "packaging/windows/models", "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
}
PRIVATE_SITE = "runtime/python/Lib/site-packages"
# These exact publisher checkpoints have redistribution terms documented in
# THIRD_PARTY_NOTICES.md. The local preparation manifest cannot grant a license.
ASSET_LICENSES = {
    **dict.fromkeys(("dinov2_vits14", "dinov2_vitb14", "dinov2_vitb14_reg", "dinov2_vitl14"), "DINOv2-APACHE-2.0.txt"),
    **dict.fromkeys(("sam2_hiera_tiny", "sam2_hiera_small", "sam2_hiera_base_plus", "sam2_hiera_large"), "SAM2-APACHE-2.0.txt"),
    "efficientvit_b1": "EfficientViT-LICENSE.txt",
}


def run(*args, **kwargs):
    subprocess.run([str(value) for value in args], check=True, **kwargs)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_version(raw):
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?", raw)
    if not match:
        raise ValueError("Version must be major.minor[.build].")
    fields = tuple(int(value or 0) for value in match.groups())
    if any(value > limit for value, limit in zip(fields, (255, 255, 65535))):
        raise ValueError("Version exceeds Windows Installer field sizes.")
    return ".".join(str(value) for value in fields)


def default_version():
    return parse_version(ElementTree.parse(APP).findtext("./PropertyGroup/Version", ""))


def previous_wpf_version():
    """Use the preceding published number, including patches before a minor/major bump."""
    history = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = re.findall(r"^# WPF ([0-9]+\.[0-9]+\.[0-9]+)v\s*$", history, re.MULTILINE)
    if len(versions) < 2 or versions[0] != default_version():
        raise ValueError("Missing or inconsistent WPF release history.")
    return parse_version(versions[1])


def setup_filename(version):
    return f"DeepStudio-WPF-Setup-{version}v-x64.exe"


def stage_source(payload):
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z", "--", *PLACEMENTS])
    for value in raw.decode("utf-8").split("\0"):
        if not value or value.startswith("gui/builtin_assets/"):
            continue
        source = ROOT / value
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Invalid tracked payload file: {value}")
        prefix = next(key for key in PLACEMENTS if value == key or value.startswith(key + "/"))
        suffix = PurePosixPath(value).relative_to(prefix)
        target = payload / PLACEMENTS[prefix] / Path(*suffix.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    # Do not distribute sample captures, work logs or private project material.
    integration = payload / "Examples" / "sample_data"
    integration.mkdir(parents=True, exist_ok=True)
    for filename in ("ex.cpp", "ex.h", "models.csv", "SEG_CPP.md"):
        shutil.copy2(ROOT / "sample_data" / filename, integration)
    shutil.copy2(INSTALLER / "INSTALL.ko.md", payload)
    shutil.copy2(INSTALLER / "Runtime.ko.md", payload)
    shutil.copy2(DESKTOP / "scripts" / "wpf_runtime.py", payload)
    shutil.copy2(DESKTOP / "scripts" / "wpf_acceptance.py", payload)
    for name in ("Prepare-GPU-Pack.cmd", "Verify-Workstation.cmd", "VERIFY-WORKSTATION.ko.md", "Driver.ko.md"):
        shutil.copy2(INSTALLER / name, payload)


def stage_assets(payload, source, approved):
    unapproved = set(approved) - ASSET_LICENSES.keys()
    if unapproved:
        raise ValueError(f"Pretrained assets lack checked redistribution terms: {sorted(unapproved)}")
    if source is None and approved:
        raise ValueError("--approved-asset requires --assets-dir.")
    root = payload / "gui" / "builtin_assets"
    root.mkdir(parents=True, exist_ok=True)
    files, details = {}, {}
    for model_id, relative in ASSET_FILES.items():
        if model_id in approved:
            original = source / relative
            if original.is_symlink() or not original.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Unsafe asset location: {relative}")
            entry = verify_local_asset(model_id, source, files={})
            license_file = Path("licenses") / ASSET_LICENSES[model_id]
            (payload / license_file.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / license_file, payload / license_file)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            files[relative] = entry
            details[model_id] = {"status": "bundled_verified", "path": relative, "source": SOURCE_URLS[model_id],
                                 "license": "Apache-2.0", "license_path": license_file.as_posix(), **entry}
        else:
            details[model_id] = {"status": "not_bundled", "path": relative, "source": SOURCE_URLS[model_id]}
    write_json(root / "manifest.json", {"schema_version": 1, "files": files})
    write_json(payload / "model-assets.json", {"schema_version": 1, "assets": details})


def extract_python(archive, runtime):
    if sha256(archive) != PYTHON_SHA256:
        raise ValueError("Portable CPython archive SHA-256 mismatch.")
    with tarfile.open(archive, mode="r:gz") as package:
        entries = package.getmembers()
        for item in entries:
            path = PurePosixPath(item.name)
            if (path.is_absolute() or path.parts[:1] != ("python",) or ".." in path.parts or "\\" in item.name
                    or ":" in item.name or not (item.isfile() or item.isdir())):
                raise ValueError(f"Unsafe portable CPython entry: {item.name}")
        package.extractall(runtime, members=entries, filter="data")


def local_crt(python):
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    install_dir = subprocess.check_output(
        [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath"], text=True,
    ).strip()
    if not install_dir:
        raise RuntimeError("Visual Studio x64 C++ tools with the redistributable CRT are required.")
    versions = Path(install_dir) / "VC/Redist/MSVC"
    candidates = list(versions.glob("*/x64/Microsoft.VC*.CRT"))
    if not candidates:
        raise RuntimeError(f"No Visual Studio x64 CRT redist folder: {versions}")
    def version(path):
        return tuple(int(number) for number in re.findall(r"\d+", path.parent.parent.name))
    selected = max(candidates, key=version)
    names = [path.name for path in selected.glob("*.dll")]
    if "msvcp140.dll" not in names:
        raise RuntimeError(f"Redistributable x64 msvcp140.dll missing: {selected}")
    for name in names:
        shutil.copy2(selected / name, python / name)
    write_json(python / "Microsoft-VC-runtime.json", {
        "source": "Visual Studio VC/Redist/MSVC x64 CRT", "version": selected.parent.parent.name,
        "files": sorted(names), "terms": "https://learn.microsoft.com/visualstudio/releases/2026/redistribution",
    })


def trim_torch_build_inputs(site):
    """Ship PyTorch execution files without its MSVC development kit."""
    files = list((site / "torch" / "lib").glob("*.lib"))
    savings = sum(path.stat().st_size for path in files)
    for path in files:
        path.unlink()
    headers = site / "torch" / "include"
    if headers.is_dir():
        shutil.rmtree(headers)
    print(f"Excluded {len(files)} PyTorch linker archives ({savings:,} bytes) and development headers.", flush=True)


def configure_private_python(python):
    (python / "python311._pth").write_text(
        "Lib\nDLLs\n.\nLib/site-packages\nimport site\n", encoding="ascii",
    )
    (python / "Lib/site-packages/sitecustomize.py").write_text(
        "from pathlib import Path\nimport sys\n"
        "root = Path(sys.executable).resolve().parents[2]\n"
        "sys.path[:0] = [str(root), str(root / 'gui'), str(root / 'python')]\n"
        "sys.dont_write_bytecode = True\n"
        "for stream in (sys.stdout, sys.stderr):\n"
        "    if stream is not None and hasattr(stream, 'reconfigure') and not stream.isatty():\n"
        "        stream.reconfigure(encoding='utf-8', errors='backslashreplace')\n",
        encoding="utf-8",
    )


def install_python(payload, archive):
    runtime = payload / "runtime"
    runtime.mkdir()
    extract_python(archive, runtime)
    python = runtime / "python"
    exe = python / "python.exe"
    env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "SAM2_BUILD_CUDA": "0"}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    installed = ["numpy", "scipy.optimize", "torch", "torchvision", "onnx", "onnxruntime", "openvino", "cv2",
                 "cryptography", "PySide6.QtCore", "timm", "transformers", "mlflow", "libreyolo", "sam2",
                 "model_runtime.worker_protocol", "webapp.worker", "rfdetr.models.lwdetr", "studio_bridge.alignment"]
    run(exe, "-m", "pip", "install", "--no-compile", "--only-binary=:all:", "setuptools", "wheel",
        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
        "-r", INSTALLER / "requirements-cpu.txt", env=env)
    run(exe, "-m", "pip", "install", "--no-compile", "hydra-core==1.3.2", "iopath==0.1.10", env=env)
    run(exe, "-m", "pip", "install", "--no-compile", "--no-build-isolation", "--no-deps", SAM2_SOURCE, env=env)
    run(exe, "-m", "pip", "check", env=env)
    local_crt(python)
    site = payload / PRIVATE_SITE
    packages = sorted(({"name": dist.metadata["Name"], "version": dist.version}
                       for dist in metadata.distributions(path=[str(site)])), key=lambda row: row["name"].casefold())
    trim_torch_build_inputs(site)
    write_json(python / "installed-packages.json", {"python": PYTHON_VERSION, "source": PYTHON_URL,
                                                     "sha256": PYTHON_SHA256, "distributions": packages,
                                                     "omitted_build_inputs": ["torch/lib/*.lib", "torch/include"]})
    configure_private_python(python)
    import_check = (f"import importlib, sys; assert sys.flags.isolated; "
                    f"print('Private Python paths:', sys.path, flush=True); "
                    f"[importlib.import_module(p) for p in {installed!r}]")
    run(exe, "-B", "-c", import_check, cwd=payload, env=env)


def stage_dotnet_notices(payload):
    dependency_file = payload / "DeepStudio.App.deps.json"
    dependencies = json.loads(dependency_file.read_text(encoding="utf-8"))["libraries"]
    packages = [key.removeprefix("runtimepack.") for key in dependencies if key.startswith("runtimepack.")]
    cache = json.loads((APP.parent / "obj/project.assets.json").read_text(encoding="utf-8"))["packageFolders"]
    destination = payload / "licenses" / ".NET"
    destination.mkdir(parents=True, exist_ok=True)
    found = []
    for reference in packages:
        name, version = reference.split("/")
        for folder in cache:
            candidate = Path(folder) / name.lower() / version
            if not candidate.is_dir():
                continue
            for notice in candidate.iterdir():
                if notice.is_file() and notice.name.lower().startswith(("license", "thirdpartynotice", "third-party-notice")):
                    shutil.copy2(notice, destination / f"{name}.{notice.name}")
                    found.append((name, version, notice.name))
    # Publish retains the SDK in the build environment. This supplies the
    # platform license even when individual package notices appear under docs.
    dotnet = shutil.which("dotnet")
    if not dotnet:
        raise RuntimeError(".NET SDK is required to stage its runtime licenses.")
    dotnet_root = Path(os.environ.get("DOTNET_ROOT") or Path(dotnet).resolve().parent)
    shutil.copy2(dotnet_root / "LICENSE.txt", destination / "LICENSE.txt")
    shutil.copy2(dotnet_root / "ThirdPartyNotices.txt", destination / "ThirdPartyNotices.txt")
    write_json(destination / "packages.json", {"packages": packages, "package_notices": found})


def stage(output, archive, assets, approved, runtime_public_key=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    run("dotnet", "publish", APP, "-c", "Release", "-r", "win-x64", "--self-contained", "-o", output, cwd=DESKTOP)
    stage_source(output)
    stage_dotnet_notices(output)
    stage_assets(output, assets, approved)
    install_python(output, archive)
    if runtime_public_key is not None:
        from wpf_runtime import public_key

        data = runtime_public_key.read_bytes()
        public_key(data)
        (output / "runtime/gpu-public.pem").write_bytes(data)
    print(f"Staged offline Windows x64 payload: {output}", flush=True)


def new_ids(version):
    return {label: str(uuid5(NAMESPACE_URL, f"https://github.com/dmjeong/DeepStudio/wpf/{label}/{version}")).upper()
            for label in ("msi", "bundle")}


def build(payload, output, version, *, wix):
    payload, output = payload.resolve(strict=True), output.resolve()
    if output.is_relative_to(payload):
        raise ValueError("Installer output must be outside the staged payload.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "release-manifest.json"
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    inventory = collect_payload(payload, version=version, commit=commit)
    print(f"Validated inventory input: {inventory['file_count']:,} files, "
          f"{inventory['payload_bytes']:,} bytes.", flush=True)
    unsupported = [item["path"] for item in inventory["files"] if item["size"] > MAX_MSI_FILE]
    if unsupported:
        raise ValueError(f"Windows Installer does not support files larger than 2 GiB: {unsupported}")
    verify_payload(payload, inventory, required_paths=MINIMUM_PAYLOAD)
    write_json(manifest, inventory)
    identities = new_ids(version)
    package = output / f"DeepStudio-WPF-{version}-x64.msi"
    bundle = output / setup_filename(version)
    cabinets = output.parent / "wpf-cabinet-cache"
    cabinets.mkdir(exist_ok=True)
    print(f"Building MSI {version} with MSZIP cabinets.", flush=True)
    run(wix, "build", "-arch", "x64", "-dcl", "mszip", "-cc", cabinets,
        "-d", f"Version={version}", "-d", f"MsiFamily={identities['msi']}", "-d", f"PayloadRoot={payload}",
        "-d", f"PayloadManifest={manifest}", "-o", package, INSTALLER / "DeepStudio.Wpf.msi.wxs", timeout=540)
    print(f"Embedding MSI {version} into Setup.exe ({package.stat().st_size:,} bytes).", flush=True)
    run(wix, "build", "-arch", "x64", "-dcl", "low", "-ext", BAL_EXTENSION,
        "-d", f"Version={version}", "-d", f"BundleFamily={identities['bundle']}", "-d", f"MsiPath={package}",
        "-o", bundle, INSTALLER / "DeepStudio.Wpf.bundle.wxs", timeout=360)
    if not bundle.is_file() or bundle.stat().st_size >= MAX_SETUP:
        raise RuntimeError("The CPU bundle exceeds the supported single embedded Setup size.")
    write_json(output / "setup-artifact.json", {"version": version, "display_version": f"{version}v", "file": bundle.name,
                                                "size": bundle.stat().st_size, "sha256": sha256(bundle)})
    print(bundle, flush=True)
    return bundle


def isolated_environment(work):
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("PYTHON", "DEEPSTUDIO_", "DEEP_STUDIO_", "DVS_", "DOTNET_"))}
    system_root = Path(os.environ["SystemRoot"])
    env.update({"PATH": os.pathsep.join([str(system_root / "System32"), str(system_root)]),
                "DOTNET_MULTILEVEL_LOOKUP": "0", "DOTNET_ROOT": str(work / "absent-dotnet"),
                "PYTHONHOME": str(work / "absent-python"),
                "PYTHONPATH": str(work / "absent-python-modules"), "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "DVS_USER_WEIGHTS_DIR": str(work / "weights"),
                "DEEPSTUDIO_STATE_DIR": str(work / "workspace-state"),
                "MPLCONFIGDIR": str(work / "mpl"), "HF_HOME": str(work / "models"),
                "TORCH_HOME": str(work / "torch-cache")})
    return env


def smoke_installed(root, work, log, *, train):
    exe = root / "DeepStudio.App.exe"
    env = isolated_environment(work)
    env["DEEPSTUDIO_SMOKE_LOG"] = str(log)
    command = ["--smoke-test"]
    if train:
        private_python = root / "runtime/python/python.exe"
        assets = json.loads((root / "model-assets.json").read_text(encoding="utf-8"))["assets"]
        if assets["dinov2_vits14"]["status"] == "bundled_verified":
            print("Running bundled pretrained DINOv2 with isolated private Python.", flush=True)
            run(private_python, "-B", "-c",
                "import sys, torch; from models.builtin_models import build_builtin_model; "
                "assert sys.flags.isolated, 'Portable Python did not ignore environment overrides'; "
                "torch.set_num_threads(1); model = build_builtin_model('dinov2_vits14_cls', 2, 3, pretrained=True).eval(); "
                "with_inference = torch.inference_mode()(model); outputs = with_inference(torch.zeros(1, 3, 224, 224)); "
                "assert outputs.shape == (1, 2) and torch.isfinite(outputs).all(), outputs.shape; "
                "print('PASS: installed DINOv2 ViT-S/14 pretrained checkpoint inference')", cwd=work, env=env, timeout=90)
        if assets["efficientvit_b1"]["status"] == "bundled_verified":
            run(private_python, "-B", "-c",
                "import torch; from models.builtin_models import build_builtin_model; "
                "torch.set_num_threads(1); model = build_builtin_model('efficientvit_b1_seg', 2, pretrained=True).eval(); "
                "outputs = torch.inference_mode()(model)(torch.zeros(1, 3, 64, 64)); "
                "assert outputs.shape == (1, 2, 64, 64) and torch.isfinite(outputs).all(); "
                "print('PASS: installed EfficientViT B1 pretrained checkpoint inference')", cwd=work, env=env, timeout=90)
        if assets["sam2_hiera_tiny"]["status"] == "bundled_verified":
            run(private_python, "-B", "-c",
                "import torch; from PIL import Image; from core.annotation_assist import LocalSamAssist; "
                "torch.set_num_threads(1); Image.new('RGB', (64, 48), (120, 100, 80)).save('sam2-fixture.png'); "
                "mask = LocalSamAssist(device='cpu').predict('sam2-fixture.png', box=(8, 8, 40, 38)); "
                "assert mask.shape == (48, 64) and mask.dtype.name == 'bool'; "
                "print('PASS: installed SAM2.1 Tiny pretrained checkpoint inference')", cwd=work, env=env, timeout=90)

        make_fixture(work / "fixture")
        command = ["--smoke-test-e2e", work]
    # The application discovers its own root and portable Python with an
    # unrelated working directory and inaccessible Python/.NET overrides.
    print(f"Launching installed WPF application: {command[0]}", flush=True)
    try:
        run(exe, *command, cwd=work, env=env, timeout=360)
    finally:
        if log.is_file():
            print(log.read_text(encoding="utf-8", errors="replace"), flush=True)
    if train:
        expected_label = f"WPF {default_version()}v"
        lines = log.read_text(encoding="utf-8-sig").splitlines() if log.is_file() else []
        if not any(line.endswith(f"; {expected_label}") for line in lines):
            raise RuntimeError(f"Installed application did not report {expected_label}.")
        check_encrypted_export(work / "project")
    elif not log.is_file() or "WPF engine connected;" not in log.read_text(encoding="utf-8"):
        raise RuntimeError("The WPF process did not confirm engine readiness.")


def preflight(payload, log_dir):
    payload = payload.resolve(strict=True)
    log_dir = log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dvs-preflight-") as temporary:
        work = Path(temporary).resolve() / "한글과 공백"
        work.mkdir()
        environment = isolated_environment(work)
        environment.pop("PYTHONHOME")
        environment["PYTHONPATH"] = str(payload / "python")
        # Execute the same optimizer/save/reload probe as first launch in a private environment.
        run(payload / "runtime/python/python.exe", "-B", payload / "wpf_runtime.py", "probe-cpu",
            cwd=work, env=environment, timeout=120)
        requests = request_frame("hello", "hello", payload=b'{"protocol_version":1}').encode()
        requests += request_frame("catalog", "catalog").encode()
        probe = subprocess.run(
            [str(payload / "runtime/python/python.exe"), "-u", "-m", "studio_bridge",
             "--state-dir", str(work / "bridge-state")],
            input=requests, capture_output=True, cwd=payload, env=environment, timeout=60,
        )
        diagnostic = probe.stderr.decode("utf-8", errors="replace")
        (log_dir / "staged-bridge.log").write_text(diagnostic, encoding="utf-8")
        if diagnostic:
            print(diagnostic, flush=True)
        probe.check_returncode()
        replies = BytesIO(probe.stdout)
        for operation in ("hello", "catalog"):
            reply = Frame.read(replies)
            if reply is None or reply.header.get("request_id") != operation or reply.header.get("status") != "ok":
                raise RuntimeError(f"Portable Python did not answer the bridge {operation} request: {reply}")
        print("PASS: staged private Python answered DVW1 hello and catalog.", flush=True)
        smoke_installed(payload, work, log_dir / "staged-wpf.log", train=False)


def installed_files(root):
    installed_manifest = json.loads((root / "release-manifest.json").read_text(encoding="utf-8"))
    record = root / "release-manifest.json"
    with TemporaryDirectory(prefix="dvs-verify-", dir=root.parent) as work:
        outside = Path(work) / record.name
        record.rename(outside)
        try:
            verify_payload(root, installed_manifest, required_paths=MINIMUM_PAYLOAD)
        finally:
            outside.rename(record)
    print(f"Verified {installed_manifest['file_count']:,} installed files "
          f"({installed_manifest['payload_bytes']:,} bytes).", flush=True)


def setup_details(directory):
    record = json.loads((directory / "setup-artifact.json").read_text(encoding="utf-8"))
    version = parse_version(record["version"])
    name = record["file"]
    # Pre-1.0 WPF builds used the Python engine number without the suffix.
    if name not in (setup_filename(version), f"DeepStudio-WPF-Setup-{version}-x64.exe"):
        raise ValueError("Unexpected installer file in setup-artifact.json.")
    return (directory / name).resolve(strict=True), version


def registered_path(version, *, allow_missing=False):
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, f"Software\\DeepStudio\\WPF\\{version}",
                            access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return Path(winreg.QueryValueEx(key, "InstallPath")[0])
    except FileNotFoundError:
        if not allow_missing:
            raise


def setup_action(directory, verb, log_dir, *, allow_missing=False):
    if allow_missing and not (directory / "setup-artifact.json").is_file():
        return
    setup, version = setup_details(directory)
    installed = registered_path(version, allow_missing=True)
    if verb == "uninstall" and installed is None:
        if allow_missing:
            return
        raise RuntimeError(f"Cannot uninstall an unregistered build: {version}")
    log_dir = log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{directory.name}-{verb}{'-cleanup' if allow_missing else ''}.log"
    print(f"{verb}: {setup.name}", flush=True)
    try:
        run(setup, f"/{verb}", "/quiet", "/norestart", "/log", log, timeout=420)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        for diagnostic in sorted(log.parent.glob(log.stem + "*.log")):
            print(f"Tail of {diagnostic.name}:\n"
                  + "\n".join(diagnostic.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]),
                  flush=True)
        raise
    if verb == "install":
        expected = Path(os.environ["LOCALAPPDATA"]) / "DeepStudio WPF" / version
        root = registered_path(version)
        if root != expected or not (root / "DeepStudio.App.exe").is_file():
            raise RuntimeError(f"Incorrect per-user installation path: {root}")
    elif registered_path(version, allow_missing=True) is not None or (installed / "DeepStudio.App.exe").exists():
        raise RuntimeError(f"WPF installation {version} remained after uninstall.")
    print(f"Completed {verb}: {setup.name}", flush=True)


def verify_installed_app(directory, previous, work, log_dir, *, after_rollback):
    _, version = setup_details(directory)
    _, previous_version = setup_details(previous)
    old_app = registered_path(previous_version)
    test_root = work.resolve() / "한글과 공백"
    log_dir = log_dir.resolve()
    persistent = test_root / "project" / "exports" / "model.dvsenc"
    marker = work / "project-export-sha256.txt"
    if after_rollback:
        if registered_path(version, allow_missing=True) is not None:
            raise RuntimeError(f"WPF installation {version} remained after uninstall.")
        if not persistent.is_file() or sha256(persistent) != marker.read_text(encoding="ascii"):
            raise RuntimeError("Uninstall removed or modified the user project.")
        smoke_installed(old_app, test_root, log_dir / "rollback-wpf.log", train=False)
        print("PASS: uninstall kept the project and the previous version still launches.", flush=True)
        return
    new_app = registered_path(version)
    if old_app == new_app or not (old_app / "DeepStudio.App.exe").is_file():
        raise RuntimeError("Current installation did not preserve the previous version.")
    installed_files(new_app)
    test_root.mkdir(parents=True)
    smoke_installed(new_app, test_root, log_dir / "installed-wpf.log", train=True)
    marker.write_text(sha256(persistent), encoding="ascii")
    # Exercise the user-facing entry point, not just the development Python scripts.
    run(new_app / "runtime/python/python.exe", "-I", "-B", "-X", "utf8", new_app / "wpf_runtime.py", "cpu",
        cwd=test_root, timeout=200)
    report = log_dir / "workstation-cpu.json"
    run(new_app / "Verify-Workstation.cmd", "--device", "cpu", "--report", report, cwd=test_root, timeout=600)
    evidence = json.loads(report.read_bytes())
    if evidence.get("status") != "passed" or evidence.get("cleanup") is not True:
        raise RuntimeError(f"Installed CPU acceptance or cleanup failed. See {report}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="step", required=True)
    sub.add_parser("previous-version")
    stage_args = sub.add_parser("stage")
    stage_args.add_argument("--output", required=True, type=Path)
    stage_args.add_argument("--python-archive", type=Path)
    stage_args.add_argument("--assets-dir", type=Path)
    stage_args.add_argument("--runtime-public-key", type=Path, help="Require an Ed25519 GPU pack signature")
    stage_args.add_argument("--approved-asset", default=[], action="append")
    probe = sub.add_parser("preflight")
    probe.add_argument("--payload", type=Path, required=True)
    probe.add_argument("--logs", type=Path, required=True)
    build_args = sub.add_parser("build")
    build_args.add_argument("--payload", required=True, type=Path)
    build_args.add_argument("--output", required=True, type=Path)
    build_args.add_argument("--version", type=parse_version, default=default_version())
    build_args.add_argument("--wix", default="wix")
    action = sub.add_parser("setup-action")
    action.add_argument("verb", choices=("install", "uninstall"))
    action.add_argument("--setup-dir", type=Path, required=True)
    action.add_argument("--logs", type=Path, required=True)
    action.add_argument("--allow-missing", action="store_true")
    test = sub.add_parser("verify-installed")
    test.add_argument("--setup-dir", type=Path, required=True)
    test.add_argument("--previous-dir", type=Path, required=True)
    test.add_argument("--work", type=Path, required=True)
    test.add_argument("--logs", type=Path, required=True)
    test.add_argument("--after-rollback", action="store_true")
    args = cli.parse_args()
    if args.step == "previous-version":
        print(previous_wpf_version())
        return
    if os.name != "nt" or struct.calcsize("P") != 8:
        cli.error("Run this release build on Windows x64 with a 64-bit Python.")
    if args.step == "stage":
        if args.python_archive:
            stage(args.output, args.python_archive, args.assets_dir, args.approved_asset, args.runtime_public_key)
        else:
            with TemporaryDirectory(prefix="dvs-portable-python-") as work:
                archive = Path(work) / "python.tar.gz"
                urlretrieve(PYTHON_URL, archive)
                stage(args.output, archive, args.assets_dir, args.approved_asset, args.runtime_public_key)
    elif args.step == "preflight":
        preflight(args.payload, args.logs)
    elif args.step == "build":
        build(args.payload, args.output, args.version, wix=args.wix)
    elif args.step == "setup-action":
        setup_action(args.setup_dir, args.verb, args.logs, allow_missing=args.allow_missing)
    else:
        verify_installed_app(args.setup_dir, args.previous_dir, args.work, args.logs,
                             after_rollback=args.after_rollback)


if __name__ == "__main__":
    main()
