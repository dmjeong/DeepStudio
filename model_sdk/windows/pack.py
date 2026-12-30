"""Create or sign a DeepStudio Windows extension with a protected Ed25519 key."""
import argparse
import base64
import getpass
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "gui")]
from model_runtime.pack_builder import build_pack
from model_runtime.pack_installer import _sha256
from model_runtime.pack_signing import signature_payload
from model_runtime.windows_pack import validate_contract


def initialize(source, task):
    """Supply a runnable shape-specific example. Replace its model and metadata before release."""
    source.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("threshold.py"), source / "example_model.py")
    labels = {"classify": "binary brightness", "segment": "binary mask",
              "detect": "xywh of bright area", "anomaly": "normal brightness + maximum deviation"}
    manifest = {
        "schema_version": 1, "model_id": f"sample.bright_{task}", "pack_version": "1.0.0",
        "family": "SDK Example", "variant": task, "task": task, "runtimes": ["windows_native", "onnx"],
        "worker_entrypoint": "example_model:handlers",
        "capabilities": ["fit" if task == "anomaly" else "train", "infer", "export_onnx"],
        "input_size": [8, 8], "input_channels": [1],
        "license": {"spdx": "LicenseRef-Internal", "source": "DeepStudio SDK example", "revision": "1"},
        "runtime_requirements": {"windows_api": 1, "memory_mb": 512,
                                 "packages": {name: importlib.metadata.version(name)
                                              for name in ("pillow", "numpy", "onnx", "onnxruntime")}},
        "contracts": {"labels": "bright pixel > learned threshold", "outputs": labels[task],
                      "preprocess": "L, 8x8, float32 in [0,255]", "pretrained": "none", "losses": ["moment fit"],
                      "windows_options": {"margin": {"label": "정상 밝기 여유", "choices": ["10", "20", "40"], "default": "20"}},
                      "windows_test": {"train": {"cutoff": 40}, "infer": {"bright": 4},
                                       "export": {"onnx_agreement": True}}}
    }
    (source / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def sign(source, output, key_id, key):
    """The private key never enters the pack. IT provisions the trust list independently."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("An Ed25519 signing key is required")
    if source.is_symlink() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a regular source folder and place the output outside it.")
    manifest = json.loads((source / "manifest.json").read_bytes())
    validate_contract(manifest)
    hashes = {}
    for path in source.rglob("*"):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("Links are not allowed in the source.")
        if path.is_file() and path.relative_to(source).as_posix() not in {"manifest.json", "checksums.json"}:
            if path.suffix.lower() in {".key", ".pem", ".pyc", ".p12", ".dvmodel"}:
                raise ValueError(f"Keep private and generated files outside the source · {path.name}")
            hashes[path.relative_to(source).as_posix()] = _sha256(path)
    manifest["signature"] = {"algorithm": "ed25519", "key_id": key_id,
                             "value": base64.b64encode(key.sign(signature_payload(manifest, hashes))).decode("ascii")}
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    with TemporaryDirectory() as folder:
        signed = Path(folder) / "manifest.json"
        signed.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        build_pack(source, output, manifest=signed, trusted_keys={key_id: public})
    return {"schema_version": 1, "keys": {
        key_id: {"algorithm": "ed25519", "public_key": base64.b64encode(public).decode("ascii")}}}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("task", choices=["classify", "detect", "segment", "anomaly"])
    init.add_argument("source", type=Path)
    build = commands.add_parser("sign")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--key-id", required=True)
    build.add_argument("--key", required=True, type=Path)
    args = parser.parse_args()
    args.source = args.source.resolve()
    if args.command == "init":
        initialize(args.source, args.task)
        return
    if args.key.resolve().is_relative_to(args.source) or args.output.exists():
        parser.error("Use a private key outside the source and a new output path.")
    from cryptography.hazmat.primitives import serialization
    password = getpass.getpass("Ed25519 PEM password: ").encode()
    key = serialization.load_pem_private_key(args.key.read_bytes(), password=password)
    print(json.dumps(sign(args.source, args.output, args.key_id, key), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
