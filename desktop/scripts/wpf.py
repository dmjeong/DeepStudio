"""Build, publish, launch, or smoke-test the WPF development application."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
DESKTOP = ROOT / "desktop"
APP = DESKTOP / "src/DeepStudio.App/DeepStudio.App.csproj"
SOLUTION = DESKTOP / "DeepStudio.slnx"


def make_fixture(root):
    import numpy as np
    from PIL import Image

    for split_index, split in enumerate(("train", "val")):
        images = root / "data/images" / split
        masks = root / "data/masks" / split
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        for sample in range(2):
            y = 8 + 5 * (sample + 2 * split_index)
            mask = np.zeros((48, 64), dtype=np.uint8)
            mask[y:y + 3, 8:52] = 1
            pixels = np.full((48, 64, 3), (57, 69, 81), dtype=np.uint8)
            pixels[mask == 1] = (214, 172, 125)
            Image.fromarray(pixels).save(images / f"{sample}.png")
            Image.fromarray(mask).save(masks / f"{sample}.png")


def check_encrypted_export(root):
    import numpy as np
    import onnxruntime as ort

    sys.path.insert(0, str(ROOT / "python"))
    from export.model_crypto import load_package

    export = root / "exports"
    encrypted = export / "model.dvsenc"
    key = (export / "model.key").read_bytes()
    config, graphs = load_package(encrypted, key)
    if config.get("task") != "segment" or config.get("num_classes") != 2 or len(graphs) != 1:
        raise RuntimeError("Unexpected task, number of classes or graphs in the WPF export.")
    providers = ["CPUExecutionProvider"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    actual = ort.InferenceSession(graphs[config["model_path"]], options, providers=providers)
    reference = ort.InferenceSession(str(export / "model.onnx"), options, providers=providers)
    shape = (1, config["input_channels"], config["input_height"], config["input_width"])
    for seed in range(3):
        example = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        obtained = actual.run(None, {config["input_name"]: example})[0]
        expected = reference.run(None, {reference.get_inputs()[0].name: example})[0]
        if obtained.shape != expected.shape or obtained.ndim != 4 or obtained.shape[1] != 2:
            raise RuntimeError("Unexpected shape for the decrypted segmentation tensor.")
        if not np.isfinite(obtained).all():
            raise RuntimeError("Non-finite outputs from the decrypted graph.")
        np.testing.assert_array_equal(obtained, expected)
    wrong_key = bytes([key[0] ^ 1]) + key[1:]
    try:
        load_package(encrypted, wrong_key)
    except ValueError:
        pass
    else:
        raise RuntimeError("An incorrect key opened the WPF export.")
    print("PASS: WPF encrypted package authenticated and ran in ONNX Runtime (exact parity; 3 inputs).")


def check_cpp_example(root, segmenter):
    import numpy as np
    from PIL import Image

    directory = root / "C++ 검사"
    models = directory / "model"
    models.mkdir(parents=True)
    exe = Path(shutil.copy2(segmenter, directory))
    for dll in segmenter.parent.glob("*.dll"):
        shutil.copy2(dll, directory)
    image = root / "data/images/val/0.png"
    shutil.copy2(image, directory / "image.png")
    (directory / "device.txt").write_text("CPU\n", encoding="ascii")
    export = root / "exports"
    package = models / "model.dvsenc"
    shutil.copy2(export / "model.dvsenc", package)
    shutil.copy2(export / "model.key", directory / "model.key")
    subprocess.run([str(exe)], cwd=root, check=True, timeout=90)
    mask = directory / "mask_ids.png"
    with Image.open(mask) as saved:
        actual = np.array(saved)
    mask.unlink()
    package.unlink()
    config_path = export / "model.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    shutil.copy2(config_path, models)
    model = config["model_path"]
    shutil.copy2(export / model, models / model)
    subprocess.run([str(exe)], cwd=root, check=True, timeout=90)
    with Image.open(mask) as saved:
        np.testing.assert_array_equal(actual, np.asarray(saved))
    with Image.open(image) as original:
        if actual.shape != (original.height, original.width):
            raise RuntimeError("C++ output mask is not in the original image dimensions.")
    print("PASS: OpenVINO C++ example read the WPF package with exact original-size mask parity.")


def check_csharp_sdk(root, native):
    from PIL import Image

    environment = os.environ.copy()
    environment["DEEP_VISION_NATIVE_RUNTIME_DIR"] = str(native)
    pixels = root / "sample.bgr"
    with Image.open(root / "data/images/val/0.png") as image:
        width, height = image.size
        pixels.write_bytes(image.tobytes("raw", "BGR"))
    subprocess.run(["dotnet", "run", "--project", "tests/DeepStudio.Deployment.Smoke",
                    "-c", "Release", "--", str(root / "exports"), str(pixels), str(width), str(height)],
                   cwd=DESKTOP, env=environment, check=True, timeout=120)


def app_environment():
    env = os.environ.copy()
    env.setdefault("DEEPSTUDIO_PYTHON", sys.executable)
    env.setdefault("DEEPSTUDIO_ROOT", str(ROOT))
    return env


def smoke(args):
    log = args.log.resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    env = app_environment()
    exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="deepstudio-wpf-") as temporary:
        root = Path(temporary).resolve() / "한글과 공백"
        root.mkdir()
        env["DEEPSTUDIO_STATE_DIR"] = str(root / "작업 기록")
        env["DEEPSTUDIO_SMOKE_LOG"] = str(log)
        command = [str(exe), "--smoke-test"]
        if args.action == "smoke-e2e":
            make_fixture(root / "fixture")
            if env.get("DEEPSTUDIO_SMOKE_SCREENSHOTS"):
                from review_fixture import write_review_fixture
                write_review_fixture(root / "review-probe", ROOT)
            command = [str(exe), "--smoke-test-e2e", str(root)]
        try:
            subprocess.run(command, cwd=DESKTOP, env=env, check=True, timeout=240)
        finally:
            if log.is_file():
                print(log.read_text(encoding="utf-8-sig", errors="replace"))
        if args.action == "smoke-e2e":
            project = root / "project"
            check_encrypted_export(project)
            if args.native_kit:
                kit = args.native_kit.resolve(strict=True)
                check_cpp_example(project, kit / "openvino/bin/seg_infer.exe")
                check_csharp_sdk(project, kit / "sdk-native")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build", help="Build the XAML solution in Release mode.")
    commands.add_parser("run", help="Launch the WPF app with this Python environment.")
    publish = commands.add_parser("publish", help="Publish the self-contained Windows x64 app.")
    publish.add_argument("--output", required=True, type=Path)
    for action in ("smoke", "smoke-e2e"):
        child = commands.add_parser(action)
        child.add_argument("--exe", required=True, type=Path)
        child.add_argument("--log", required=True, type=Path)
        if action == "smoke-e2e":
            child.add_argument("--native-kit", type=Path, help="Optional kit built by wpf_native.py.")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run this command on Windows x64.")
    if args.action == "build":
        subprocess.run(["dotnet", "build", str(SOLUTION), "-c", "Release"], cwd=DESKTOP, check=True)
    elif args.action == "publish":
        subprocess.run(["dotnet", "publish", str(APP), "-c", "Release", "-r", "win-x64",
                        "--self-contained", "-o", str(args.output.resolve())], cwd=DESKTOP, check=True)
    elif args.action == "run":
        subprocess.run(["dotnet", "run", "--project", str(APP), "-c", "Release"],
                       cwd=DESKTOP, env=app_environment(), check=True)
    else:
        smoke(args)


if __name__ == "__main__":
    main()
