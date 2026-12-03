"""Make the include/ + bin/ kit from Intel's official Windows x64 OpenVINO wheel."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "example/cpp"
DEMO = CPP / "dinov2_openvino"


def stage(wheel, dest, exe=None):
    with ZipFile(wheel) as archive:
        wheel_info, = (n for n in archive.namelist() if n.endswith(".dist-info/WHEEL"))
        if b"win_amd64" not in archive.read(wheel_info):
            raise ValueError("Use the official Windows x64 OpenVINO wheel")
        dist = wheel_info.split("/")[0]
        if not dist.startswith("openvino-"):
            raise ValueError("Expected the openvino runtime package")
        files = {}
        for name in archive.namelist():
            if name.startswith("openvino/include/openvino/c/") and name.endswith(".h"):
                files[name] = name.removeprefix("openvino/")
            elif name.startswith(dist + "/licenses/") and not name.endswith("/"):
                files[name] = "licenses/intel/" + name.split("/licenses/", 1)[1]
            elif name.startswith("openvino/libs/tbb") and name.endswith(".dll"):
                files[name] = "bin/" + Path(name).name
        for lib in ("openvino", "openvino_c", "openvino_intel_cpu_plugin", "openvino_intel_gpu_plugin",
                    "openvino_onnx_frontend"):
            files[f"openvino/libs/{lib}.dll"] = f"bin/{lib}.dll"
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Choose an empty output folder to avoid mixing runtime versions")
        for name, rel in files.items():
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, path.open("wb") as out:
                shutil.copyfileobj(src, out)
    for name in ("segmenter.h", "seg_openvino.h", "seg_pixels.h", "deepstudio.h", "evision_inspection.h"):
        shutil.copy2(DEMO / name, dest / "include")
    shutil.copy2(CPP / "with_evision/bw8_preprocess.h", dest / "include")
    (dest / "include/nlohmann").mkdir()
    shutil.copy2(CPP / "nlohmann/json.hpp", dest / "include/nlohmann")
    shutil.copy2(CPP / "nlohmann/LICENSE.MIT", dest / "licenses/nlohmann.MIT")
    shutil.copy2(DEMO / "README.ko.md", dest / "README.ko.md")
    shutil.copy2(DEMO / "device.txt", dest / "bin")
    (dest / "bin/model").mkdir()
    if exe:
        shutil.copy2(exe, dest / "bin/dino_seg.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path)
    args = parser.parse_args()
    stage(args.wheel, args.out, args.exe)
