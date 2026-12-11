"""Stage the Windows x64 inspection SDK for VS2017."""
import argparse
from pathlib import Path
import runpy
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "example/cpp"
DEMO = CPP / "segmentation"


def stage(wheel, dest, ort_sdk, exe=None):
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
    include = dest / "include"
    # Keep the source include tree, including explicit paths to the BW8 classifier.
    for rel in ("deepstudio.h", "inspection_models.h", "inspection_tasks.h", "inspect_rois.h", "model_crypto.h", "model_package.h", "with_evision/classifier.h", "with_evision/bw8_preprocess.h",
                "with_evision/csv_model_manager.h", "with_evision/csv_model_watcher.h",
                *("segmentation/" + n for n in ("segmenter.h", "seg_openvino.h", "seg_onnxruntime.h", "seg_pixels.h", "prompt_segmenter.h",
                                                   "evision_inspection.h", "deepstudio.h"))):
        output = include / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CPP / rel, output)
    # Preserve the flat public names from the original segmentation kit.
    for rel in ("segmentation/segmenter.h", "segmentation/seg_openvino.h", "segmentation/seg_onnxruntime.h",
                "segmentation/seg_pixels.h", "segmentation/prompt_segmenter.h",
                "segmentation/evision_inspection.h", "with_evision/bw8_preprocess.h"):
        (include / Path(rel).name).write_text(f'#pragma once\n#include "{rel}"\n', encoding="ascii")
    prepare = runpy.run_path(str(CPP / "setup_vs2017.py"))["prepare_headers"]
    shutil.copytree(prepare(ort_sdk), include, dirs_exist_ok=True)
    (dest / "lib").mkdir()
    for name in ("onnxruntime.lib", "onnxruntime.dll", "onnxruntime_providers_shared.dll"):
        shutil.copy2(ort_sdk / "lib" / name, dest / ("lib" if name.endswith(".lib") else "bin") / name)
    notices = dest / "licenses/onnxruntime"
    notices.mkdir(parents=True)
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        shutil.copy2(ort_sdk / name, notices / name)
    (dest / "include/nlohmann").mkdir()
    shutil.copy2(CPP / "nlohmann/json.hpp", dest / "include/nlohmann")
    shutil.copy2(CPP / "nlohmann/LICENSE.MIT", dest / "licenses/nlohmann.MIT")
    shutil.copy2(DEMO / "README.ko.md", dest / "README.ko.md")
    shutil.copy2(ROOT / "sample_data/SEG_CPP.md", dest / "검사-사용법.md")
    for name in ("models.csv", "ex.h", "ex.cpp"):
        shutil.copy2(ROOT / "sample_data" / name, dest / name)
    shutil.copy2(DEMO / "device.txt", dest / "bin")
    (dest / "bin/model").mkdir()
    if exe:
        shutil.copy2(exe, dest / "bin/seg_infer.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ort-sdk", type=Path, required=True, help="Windows x64 SDK from prepare_onnxruntime_sdk.py")
    parser.add_argument("--exe", type=Path)
    args = parser.parse_args()
    stage(args.wheel, args.out, args.ort_sdk, args.exe)
