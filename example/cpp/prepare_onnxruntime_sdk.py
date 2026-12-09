"""Prepare the native C/C++ SDK from the pinned Microsoft CPU NuGet package."""

import argparse
import base64
import filecmp
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

VERSION = "1.29.0"
PACKAGE_URL = (f"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{VERSION}/"
               f"microsoft.ml.onnxruntime.{VERSION}.nupkg")
# packageHash from NuGet's Microsoft.ML.OnnxRuntime 1.29.0 catalog entry.
PACKAGE_SHA512 = "AJ6YRZdKeGtpI2A7Ix+C6hxfGoTHTxWo9fZZx+j5PNSGPBIPLA8x/Tp6WHnBo9WHtr+z23MhALTmRk8Yti6/YA=="
LIBRARIES = {
    "win-x64": ("onnxruntime.lib", "onnxruntime.dll",
                "onnxruntime_providers_shared.lib", "onnxruntime_providers_shared.dll"),
    "linux-x64": ("libonnxruntime.so", "libonnxruntime_providers_shared.so"),
    "osx-arm64": ("libonnxruntime.dylib",),
}


def _extract_sdk(package, sdk, platform):
    with package.open("rb") as stream:
        digest = hashlib.sha512()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if base64.b64encode(digest.digest()).decode("ascii") != PACKAGE_SHA512:
            raise ValueError(f"Microsoft.ML.OnnxRuntime {VERSION} SHA-512 mismatch: {package}")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            files = {"LICENSE": sdk / "LICENSE", "ThirdPartyNotices.txt": sdk / "ThirdPartyNotices.txt"}
            for name in archive.namelist():
                path = PurePosixPath(name)
                if path.parent == PurePosixPath("build/native/include") and not name.endswith("/"):
                    files[name] = sdk / "include" / path.name
            for name in LIBRARIES[platform]:
                files[f"runtimes/{platform}/native/{name}"] = sdk / "lib" / name
            for name, target in files.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
    # NuGet uses unversioned filenames. Native executables request these exact
    # names from the binary's ELF SONAME / Mach-O install name at runtime.
    if platform == "linux-x64":
        (sdk / "lib/libonnxruntime.so.1").symlink_to("libonnxruntime.so")
    elif platform == "osx-arm64":
        (sdk / "lib/libonnxruntime.1.dylib").symlink_to("libonnxruntime.dylib")


def prepare_sdk(destination, platform, package=None):
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ort-sdk-", dir=destination.parent) as directory:
        work = Path(directory)
        if package is None:
            package = work / "ort.nupkg"
            with urllib.request.urlopen(PACKAGE_URL, timeout=90) as source, package.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
        sdk = work / "sdk"
        _extract_sdk(Path(package), sdk, platform)
        if destination.exists():
            for path in sdk.rglob("*"):
                if path.is_file():
                    existing = destination / path.relative_to(sdk)
                    if not existing.is_file() or not filecmp.cmp(path, existing, shallow=False):
                        raise FileExistsError(f"Choose a new SDK folder. Existing files differ: {existing}")
        else:
            sdk.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="exact SDK directory for ONNXRUNTIME_ROOT")
    parser.add_argument("--platform", choices=LIBRARIES, default="win-x64")
    parser.add_argument("--package", type=Path, help="use an already downloaded Microsoft.ML.OnnxRuntime .nupkg")
    args = parser.parse_args()
    print(prepare_sdk(args.destination, args.platform, args.package))


if __name__ == "__main__":
    main()
