"""Prepare the existing VS2017-compatible C++ and C# SDKs for WPF smoke testing."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = "Visual Studio 18 2026"


def run(args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def ensure_toolset():
    install = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer"
    query = [str(install / "vswhere.exe"), "-latest", "-products", "*",
             "-version", "[18.0,19.0)", "-property", "installationPath"]
    vs_root = subprocess.check_output(query, text=True).strip()
    if not vs_root:
        raise RuntimeError("Visual Studio 2026 is required for the native SDK smoke.")
    if not list((Path(vs_root) / "VC/Tools/MSVC").glob("14.16*")):
        installer = subprocess.run([str(install / "vs_installer.exe"), "modify",
                                    "--installPath", vs_root, "--add",
                                    "Microsoft.VisualStudio.Component.VC.v141.x86.x64",
                                    "--quiet", "--norestart"], cwd=ROOT)
        if installer.returncode not in (0, 3010):
            raise RuntimeError(f"The v141 toolset installer returned {installer.returncode}.")


def check_alignment(output, ort, fixture):
    build = output / "alignment-build"
    run(["cmake", "-S", "example/cpp/with_evision", "-B", build,
         "-G", GENERATOR, "-A", "x64", "-T", "v141", f"-DONNXRUNTIME_ROOT={ort}"])
    run(["cmake", "--build", build, "--config", "Release", "--target", "evision_alignment_example"])
    for variant in ("fp32", "int8_conv"):
        verify_alignment_example(build / "Release/evision_alignment_example.exe", fixture / variant)


def verify_alignment_example(executable, fixture):
    expected = json.loads((fixture / "expected.json").read_text(encoding="utf-8"))
    result = subprocess.check_output([str(executable)], cwd=fixture, text=True, timeout=90)
    lines = result.splitlines()
    pts = [line.split() for line in lines if line.startswith("P")]
    if lines[0].split()[0] != ("OK" if expected["pose"] else "HOLD") or len(pts) != len(expected["points"]):
        raise RuntimeError("v141 alignment decision or point count differs from the bridge")
    for measured, ref in zip(pts, expected["points"]):
        distance = math.hypot(float(measured[1]) - ref[0], float(measured[2]) - ref[1])
        if not distance <= .25:
            raise RuntimeError(f"v141 alignment disagrees at {measured[0]} by {distance} px")
    print(f"Encrypted v141 {fixture.name} alignment matched Python on {len(pts)} points, including concurrent calls.")


def prepare_native(output, alignment_fixture=None):
    ensure_toolset()
    output.mkdir(parents=True, exist_ok=True)
    ort = output / "ort"
    run([sys.executable, "example/cpp/prepare_onnxruntime_sdk.py", "--platform", "win-x64", ort])

    if alignment_fixture:
        check_alignment(output, ort, alignment_fixture)
    wheels = output / "wheels"
    run([sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
         "--dest", wheels, "openvino==2025.4.0"])
    wheel, = wheels.glob("openvino-*.whl")
    kit = output / "openvino"
    run([sys.executable, "tools/stage_segmentation_openvino_kit.py", "--wheel", wheel,
         "--ort-sdk", ort, "--out", kit])
    build = output / "segmenter-build"
    run(["cmake", "-S", "example/cpp/segmentation", "-B", build,
         "-G", GENERATOR, "-A", "x64", "-T", "v141", f"-DOPENVINO_ROOT={kit}"])
    run(["cmake", "--build", build, "--config", "Release", "--target", "seg_infer", "--parallel", "2"])
    shutil.copy2(build / "Release/seg_infer.exe", kit / "bin")

    opencv = output / "opencv.exe"
    url = "https://github.com/opencv/opencv/releases/download/4.12.0/opencv-4.12.0-windows.exe"
    run(["curl.exe", "--fail", "--location", "--retry", "3", url, "-o", opencv])
    run(["7z", "x", opencv, f"-o{output}", "opencv/build/*", "-y"])
    opencv_sdk = output / "opencv/build/x64/vc16"
    sdk_build = output / "sdk-build"
    run(["cmake", "-S", "desktop/tests/DeepStudio.Deployment.Smoke", "-B", sdk_build,
         "-G", GENERATOR, "-A", "x64", f"-DOpenCV_DIR={opencv_sdk / 'lib'}",
         f"-DONNXRUNTIME_ROOT={ort}", "-DVISION_BUILD_DEMO=OFF", "-DBUILD_TESTING=ON"])
    run(["cmake", "--build", sdk_build, "--config", "Release", "--target", "vision_runtime", "deployment_smoke", "--parallel", "2"])
    native = output / "sdk-native"
    native.mkdir(exist_ok=True)
    for path in (sdk_build / "runtime/Release/vision_runtime.dll", ort / "lib/onnxruntime.dll",
                 opencv_sdk / "bin/opencv_world4120.dll"):
        shutil.copy2(path, native)

    # Run the native model contracts with the exact DLLs staged for the WPF smoke test.
    fixtures = output / "test-models"
    run([sys.executable, "cpp/tests/make_models.py", fixtures])
    shutil.copy2(sdk_build / "runtime/Release/deployment_smoke.exe", native)
    run([native / "deployment_smoke.exe", fixtures])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-fixture", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run this command on a Windows x64 machine.")
    prepare_native(args.output.resolve(), args.alignment_fixture)
