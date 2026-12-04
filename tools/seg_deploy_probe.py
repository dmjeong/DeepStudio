"""Measure the exact encrypted semantic segmentation package with the Export runner."""

import argparse
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "gui")]


def measure_export_path(package, config, graphs, image):
    from export.precision_benchmark import _Runner

    runner = _Runner(package, config, 4, "openvino", graph_data=graphs)
    for _ in range(2):
        runner.predict(image)

    runs, totals, models = [], [], []
    for _ in range(7):
        previous_runs = runner.model_runs
        runner.model_seconds = 0.0
        start = perf_counter()
        runner.predict(image)
        totals.append((perf_counter() - start) * 1000)
        models.append(runner.model_seconds * 1000)
        runs.append(runner.model_runs - previous_runs)

    return {
        "runtime": runner.detail,
        "effective_threads": int(runner.session.compiled_model.get_property("INFERENCE_NUM_THREADS")),
        "effective_streams": int(runner.session.compiled_model.get_property("NUM_STREAMS")),
        "model_calls_per_image": runs[0] if min(runs) == max(runs) else runs,
        "model_p50_ms": round(median(models), 2),
        "total_p50_ms": round(median(totals), 2),
    }


def measure_cpp_example(executable, package, key, image):
    import cv2
    import openvino

    # The existing example resolves paths next to its EXE. Stage only encrypted model
    # bytes and the supplied key, with the same 8-bit monochrome pixels as the BW8 ROI.
    with TemporaryDirectory(prefix="dvs-seg-probe-") as temporary:
        folder = Path(temporary)
        demo = Path(shutil.copy2(executable, folder))
        models = folder / "model"
        models.mkdir()
        shutil.copyfile(package, models / "model.dvsenc")
        shutil.copyfile(key, folder / "model.key")
        (folder / "device.txt").write_text("CPU\n", encoding="ascii")
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Cannot encode the input image for the C++ example")
        (folder / "image.png").write_bytes(encoded.tobytes())

        env = os.environ.copy()
        if os.name == "nt":
            dlls = Path(openvino.__file__).resolve().parent / "libs"
            if not (dlls / "openvino_c.dll").is_file():
                raise FileNotFoundError(f"OpenVINO C runtime missing from Python package: {dlls}")
            env["DVS_OPENVINO_BIN"] = str(dlls)
        process = subprocess.run(
            [str(demo)], cwd=folder, env=env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if process.returncode:
            raise RuntimeError(f"C++ example failed ({process.returncode}): {process.stderr.strip()}")
        line = next((line for line in process.stdout.splitlines() if line.startswith("load_ms=")), "")
        values = dict(part.split("=", 1) for part in line.split() if "=" in part)
        needed = ("model_ms", "frame_ms", "preprocess_ms", "postprocess_ms")
        if any(name not in values for name in needed):
            raise ValueError("The C++ example did not report separate inference timings")
        result = {name: float(values[name]) for name in needed}
        result.update({name: values[name] for name in ("roi", "input") if name in values})
        if "model_calls" in values:
            result["model_calls"] = int(values["model_calls"])
        if "wait_ms" in values:
            result["wait_ms"] = float(values["wait_ms"])
        for line in process.stdout.splitlines():
            if line.startswith("runtime "):
                result["runtime"] = line.removeprefix("runtime ")
                for part in result["runtime"].split():
                    name, _, value = part.partition("=")
                    if name in ("threads", "streams") and value.isdecimal():
                        result[f"effective_{name}"] = int(value)
                break
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path, help="8-bit grayscale image from the inspected BW8 ROI")
    parser.add_argument("--cpp-exe", type=Path, help="Optional Release/x64 seg_infer.exe from the C++ kit")
    args = parser.parse_args()

    import numpy as np
    import openvino
    from export.benchmark_ramp import precision_kind
    from export.model_crypto import load_package, read_key
    from export.precision_benchmark import _read_image

    image = _read_image(args.image)
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Choose an 8-bit grayscale image containing the same pixels as the BW8 ROI")
    config, graphs = load_package(args.package, read_key(args.key))
    if config.get("task") != "segment" or config.get("backend") == "sam2" or not config.get("cpp_supported"):
        raise ValueError("Choose a C++ semantic segmentation package. SAM2 uses a different prompt workload.")
    prep = config["preprocessing"]
    report = {
        "openvino_version": openvino.__version__,
        "precision": precision_kind(config.get("export", {})),
        "image_wh": [image.shape[1], image.shape[0]],
        "model_input_wh": [config["input_width"], config["input_height"]],
        "center_crop": prep.get("center_crop"),
        "tiling": prep.get("tiling"),
        "whole_image": prep.get("whole_image"),
        "export_path": measure_export_path(args.package, config, graphs, args.image),
    }
    if args.cpp_exe:
        report["standalone_cpp"] = measure_cpp_example(args.cpp_exe, args.package, args.key, image)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
