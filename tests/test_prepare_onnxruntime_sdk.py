import base64
import hashlib
import os
import zipfile

import pytest

from example.cpp import prepare_onnxruntime_sdk as sdk


@pytest.fixture
def package(tmp_path, monkeypatch):
    archive = tmp_path / "example.nupkg"
    with zipfile.ZipFile(archive, "w") as out:
        for name in ("LICENSE", "ThirdPartyNotices.txt", "build/native/include/onnxruntime_c_api.h"):
            out.writestr(name, f"fixture {name}")
        for platform, names in sdk.LIBRARIES.items():
            for name in names:
                out.writestr(f"runtimes/{platform}/native/{name}", f"fixture {platform}/{name}")
    monkeypatch.setattr(sdk, "PACKAGE_SHA512", base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode())
    return archive


@pytest.mark.parametrize("platform", list(sdk.LIBRARIES))
def test_prepares_native_sdk_and_preserves_existing_files(tmp_path, package, platform):
    if os.name == "nt" and platform != "win-x64":
        pytest.skip("Unix SDK uses native symlinks")
    output = tmp_path / "sdk"
    assert sdk.prepare_sdk(output, platform, package) == output
    assert (output / "include/onnxruntime_c_api.h").is_file()
    assert (output / "LICENSE").is_file()
    assert (output / "ThirdPartyNotices.txt").is_file()
    libs = output / "lib"
    for name in sdk.LIBRARIES[platform]:
        assert (libs / name).read_text() == f"fixture {platform}/{name}"
    if platform == "linux-x64":
        assert (libs / "libonnxruntime.so.1").samefile(libs / "libonnxruntime.so")
    elif platform == "osx-arm64":
        assert (libs / "libonnxruntime.1.dylib").samefile(libs / "libonnxruntime.dylib")
    assert sdk.prepare_sdk(output, platform, package) == output
    header = output / "include/onnxruntime_c_api.h"
    header.write_text("user's copy")
    with pytest.raises(FileExistsError):
        sdk.prepare_sdk(output, platform, package)
    assert header.read_text() == "user's copy"


def test_refuses_damaged_package_before_installing_any_files(tmp_path, package):
    with package.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-512"):
        sdk.prepare_sdk(tmp_path / "sdk", "win-x64", package)
    assert not (tmp_path / "sdk").exists()
