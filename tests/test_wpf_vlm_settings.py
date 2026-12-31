"""Exercise the native desktop RPCs and the isolated VLM process contract without GPU downloads."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import zipfile

import pytest
from PIL import Image

from tests.test_studio_bridge import RemoteError, connection, wait_for_job


def _pack(path, private_key=None, version="1.2.3"):
    from model_runtime.pack_signing import signature_payload

    manifest = {"schema_version": 1, "model_id": "vendor.desktop", "family": "Vendor", "variant": "Tiny",
                "pack_version": version, "task": "segment", "runtimes": ["container"],
                "capabilities": ["train", "infer"], "input_size": [64, 64], "input_channels": [3],
                "license": {"spdx": "MIT", "source": "local fixture", "revision": "test"}}
    files = {"README.ko.md": b"fixture", "model.onnx": b"dry-run asset"}
    checksums = {name: sha256(content).hexdigest() for name, content in files.items()}
    if private_key is not None:
        manifest["signature"] = {"algorithm": "ed25519", "key_id": "desktop-test",
                                 "value": base64.b64encode(private_key.sign(signature_payload(manifest, checksums))).decode()}
    files["manifest.json"] = json.dumps(manifest).encode()
    checksums["manifest.json"] = sha256(files["manifest.json"]).hexdigest()
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("checksums.json", json.dumps({"files": checksums}))


def test_real_settings_bridge_checks_imported_weights_and_signed_pack(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    weights = tmp_path / "사용자 가중치"
    packs = tmp_path / "설치 모델"
    monkeypatch.setenv("DVS_USER_WEIGHTS_DIR", str(weights))
    monkeypatch.setenv("DEEP_STUDIO_MODEL_ROOT", str(packs))
    secret = Ed25519PrivateKey.generate()
    public = secret.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    trust = tmp_path / "trust.json"
    trust.write_text(json.dumps({"schema_version": 1, "keys": {
        "desktop-test": {"algorithm": "ed25519", "public_key": base64.b64encode(public).decode()},
    }}), encoding="utf-8")
    monkeypatch.setenv("DEEPVISION_MODEL_PACK_TRUST_STORE", str(trust))
    signed, unsigned = tmp_path / "서명 모델.dvmodel", tmp_path / "미서명 모델.dvmodel"
    updated = tmp_path / "다음 버전 모델.dvmodel"
    _pack(signed, secret)
    _pack(unsigned)
    _pack(updated, secret, "1.3.0")
    local_weight = tmp_path / "사용자 공급 파일.pt"
    with zipfile.ZipFile(local_weight, "w") as archive:
        archive.writestr("fixture", b"synthetic local asset format")
    asset_id = "libreyolo_classify_mobilenetv4_small"
    monkeypatch.setenv("DEEPSTUDIO_NATIVE_TEST_KEYS", str(trust.resolve()))

    with connection(tmp_path / "settings jobs") as call:
        folder = tmp_path / "사전 학습 폴더"
        folder.mkdir()
        job = {"kind": "model_settings_job", "action": "weights_folder_set", "path": str(folder)}
        saved, _ = wait_for_job(call, call("start", job)["id"])
        assert saved["job"]["status"] == "completed"
        assert call("model_settings")["weights_folder"] == str(folder)
        scan, _ = wait_for_job(call, call("start", {"kind": "model_settings_job", "action": "weights_folder_import"})["id"])
        assert scan["job"]["status"] == "completed"
        assert all(row["folder_result"] == "missing" for row in scan["job"]["output"]["assets"])
        cleared, _ = wait_for_job(call, call("start", {"kind": "model_settings_job", "action": "weights_folder_clear"})["id"])
        assert cleared["job"]["status"] == "completed"
        initial = call("model_settings")
        assert initial["weights_folder"] == ""
        assert len(initial["models"]) >= 44
        assert bool(initial["assets"])
        output = {"kind": "model_settings_job", "action": "pack_install"}
        refused, _ = wait_for_job(call, call("start", {**output, "path": str(unsigned)})["id"])
        assert refused["job"]["status"] == "failed" and "unsigned" in refused["job"]["error"]
        installed, _ = wait_for_job(call, call("start", {**output, "path": str(signed)})["id"])
        assert installed["job"]["status"] == "completed", installed["job"]
        assert installed["job"]["output"]["signed"] is True
        rows = {row["id"]: row for row in call("model_settings")["models"]}
        assert rows["vendor.desktop"]["version"] == "1.2.3"
        install_update, _ = wait_for_job(call, call("start", {**output, "path": str(updated)})["id"])
        assert install_update["job"]["status"] == "completed"
        rows = {row["id"]: row for row in call("model_settings")["models"]}
        assert rows["vendor.desktop"]["versions"] == ["1.2.3", "1.3.0"]
        assert rows["vendor.desktop"]["version"] == "1.3.0"
        restored, _ = wait_for_job(call, call("start", {
            **output, "action": "pack_activate", "model_id": "vendor.desktop", "version": "1.2.3",
        })["id"])
        assert restored["job"]["status"] == "completed"
        rows = {row["id"]: row for row in call("model_settings")["models"]}
        assert rows["vendor.desktop"]["version"] == "1.2.3"
        weight_options = {"kind": "model_settings_job", "action": "weights_import",
                          "asset_id": asset_id, "path": str(local_weight)}
        refused, _ = wait_for_job(call, call("start", weight_options)["id"])
        # ZIP format alone cannot authorize a locally supplied checkpoint.
        assert refused["job"]["status"] == "failed"
        if sys.platform != "win32":
            # A Windows process can only use the IT policy under Program Files.
            # The direct test injects the policy for Windows without a machine-wide change.
            (tmp_path / "weights.json").write_text(json.dumps({
                asset_id: sha256(local_weight.read_bytes()).hexdigest()
            }), encoding="utf-8")
            imported, _ = wait_for_job(call, call("start", weight_options)["id"])
            assert imported["job"]["status"] == "completed", imported["job"]
            validated = imported["job"]["output"]["assets"][0]
            assert validated["status"] == "ready" and Path(validated["path"]).is_relative_to(weights)
            Path(validated["path"]).write_bytes(b"bad")
            checked, _ = wait_for_job(call, call("start", {
                "kind": "model_settings_job", "action": "verify", "asset_id": asset_id,
            })["id"])
            assert checked["job"]["output"]["assets"][0]["status"] == "invalid"
        archived, _ = wait_for_job(call, call("start", {
            **output, "action": "pack_archive", "model_id": "vendor.desktop",
        })["id"])
        assert archived["job"]["status"] == "completed"
        assert Path(archived["job"]["output"]["path"]).is_dir()
        assert all(row["id"] != "vendor.desktop" for row in call("model_settings")["models"])
        recovered, _ = wait_for_job(call, call("start", {
            **output, "action": "pack_restore", "path": archived["job"]["output"]["path"],
        })["id"])
        assert recovered["job"]["status"] == "completed", recovered["job"]
        rows = {row["id"]: row for row in call("model_settings")["models"]}
        assert rows["vendor.desktop"]["version"] == "1.2.3"


def test_model_pack_routes_project_contract_to_docker_worker(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from core.project import ProjectManager
    from model_runtime.pack_installer import PackInstaller
    from studio_bridge.model_settings import model_settings_job
    from webapp import worker
    from webapp.storage import project_view

    project = ProjectManager.create_new("팩 검사", "segment", str(tmp_path / "project"), ["부품"])
    ProjectManager.save(project)
    private = Ed25519PrivateKey.generate()
    key = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    source = tmp_path / "fixture.dvmodel"
    _pack(source, private)
    root = tmp_path / "models"
    monkeypatch.setenv("DEEP_STUDIO_MODEL_ROOT", str(root))
    pack = PackInstaller(root, trusted_keys={"desktop-test": key}).install(source).path
    intercepted = {}

    def run(context, options):
        intercepted.update(options)
        return {"status": "completed", "output": {"result": {"metadata": "local fixture"}}}

    class Context:
        def cancelled(self):
            return False

        def emit(self, event, args):
            assert event == "log_message"

    monkeypatch.setattr(worker, "model_pack_operation", run)
    job = {"action": "pack_run", "operation": "train", "model_id": "vendor.desktop", "project": project_view(project)}
    result = model_settings_job(Context(), job)
    assert result["status"] == "completed"
    assert Path(result["output"]["work_dir"]).is_dir()
    assert intercepted["pack_dir"] == str(pack) and intercepted["data_dir"] == project.data.root
    assert intercepted["request"]["model"]["model_id"] == "vendor.desktop"
    with pytest.raises(ValueError, match="제공하지 않습니다"):
        model_settings_job(Context(), {**job, "operation": "export"})


def test_vlm_bridge_preview_and_split_safe_sample(tmp_path):
    source = tmp_path / "세로 방향.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 42), (120, 30, 20)).save(source, exif=exif)
    with connection(tmp_path / "review jobs") as call:
        settings = call("vlm_settings")
        assert {model["id"] for model in settings["models"]} == {"gemma-4-e4b", "ministral-3-3b"}
        preview = call("vlm_preview", {"image": str(source)})
        assert (preview["width"], preview["height"]) == (42, 80)
        image = Image.open(BytesIO(base64.b64decode(preview["preview_base64"])))
        assert image.format == "PNG" and image.size == (42, 80)
        data = tmp_path / "분할 자료"
        sample = {"data": str(data), "image": str(source), "label": "크랙", "split": "train", "roi": [1, 4, 21, 36]}
        saved = Path(call("vlm_save_sample", sample)["path"])
        with Image.open(saved) as crop:
            assert crop.size == (20, 32)
        with pytest.raises(RemoteError, match="같은 원본"):
            call("vlm_save_sample", {**sample, "split": "val"})
        with pytest.raises(RemoteError, match="예약"):
            call("vlm_save_sample", {**sample, "label": "con"})


@pytest.mark.parametrize("size", [(64, 48), (1603, 1107), (1107, 1603)])
def test_vlm_preview_retains_single_pixel_features_without_resizing_small_images(tmp_path, size):
    from studio_bridge.vlm_settings import vlm_preview

    path = tmp_path / "fine.png"
    source = Image.new("RGB", size, (81, 82, 83))
    source.paste((83, 81, 84), (9, 0, 10, size[1]))
    source.putpixel((size[0] - 1, size[1] - 1), (255, 0, 0))
    source.save(path)
    result = vlm_preview(None, {"image": str(path)})
    with Image.open(BytesIO(base64.b64decode(result["preview_base64"]))) as preview:
        assert preview.format == "PNG" and preview.size == size
        assert preview.tobytes() == source.tobytes()


def test_vlm_large_preview_is_bounded_and_keeps_original_sample_and_review_coordinates(tmp_path):
    from studio_bridge.vlm_settings import runner_command

    # Noisy RGB stresses the largest PNG payload. The ROI is beyond the preview's right edge.
    path = tmp_path / "large.bmp"
    source = Image.frombytes("RGB", (2051, 2051), random.Random(17).randbytes(2051 * 2051 * 3))
    source.save(path)
    roi = [2048, 103, 2051, 110]
    with connection(tmp_path / "review jobs") as call:
        result = call("vlm_preview", {"image": str(path)})
        assert (result["width"], result["height"]) == source.size
        assert len(result["preview_base64"]) < 17 * 1024**2
        with Image.open(BytesIO(base64.b64decode(result["preview_base64"]))) as preview:
            assert preview.format == "PNG" and preview.size == (2048, 2048)
        sample = {"data": str(tmp_path / "data"), "image": str(path), "label": "점", "split": "train", "roi": roi}
        with Image.open(call("vlm_save_sample", sample)["path"]) as crop:
            assert crop.tobytes() == source.crop(roi).tobytes()
    args = runner_command({"action": "review", "model": "gemma-4-e4b", "budget": 280,
                           "image": str(path), "roi": roi}, sys.executable)
    assert args[args.index("--image") + 1] == str(path.resolve())
    assert args[args.index("--roi") + 1:args.index("--roi") + 5] == list(map(str, roi))
    assert args[args.index("--image-budget") + 1] == "280"


@pytest.mark.parametrize(("model", "budget"), [("gemma-4-e4b", 280), ("ministral-3-3b", 512)])
def test_vlm_worker_executes_local_cpu_child_with_offline_environment(tmp_path, model, budget):
    from studio_bridge.vlm_settings import run_child, runner_command

    class Context:
        events = []

        def cancelled(self):
            return False

        def emit(self, event, args):
            self.events.append((event, args))

    directory = tmp_path / "한글 어댑터"
    stub = tmp_path / "stub.py"
    stub.write_text('import os, sys\n'
                    'print("RESULT " + sys.argv[1])\n'
                    'print("OFFLINE " + os.environ["HF_HUB_OFFLINE"])\n', encoding="utf-8")
    context = Context()
    args = runner_command({"action": "train", "model": model, "budget": budget,
                           "data": str(tmp_path), "output": str(directory), "bits": 8}, sys.executable)
    assert args[args.index("--model") + 1] == model
    assert args[args.index("--bits") + 1] == "4"
    assert args[args.index("--image-budget") + 1] == str(budget)
    result = run_child(context, [sys.executable, "-X", "utf8", "-u", str(stub), str(directory)])
    assert result == {"status": "completed", "output": {"result_path": str(directory)}}
    assert ("log_message", ["OFFLINE 1"]) in context.events


def test_vlm_setup_and_comparison_require_explicit_weights_or_download(tmp_path, monkeypatch):
    from studio_bridge import vlm_settings

    class Context:
        def cancelled(self):
            return False

        def emit(self, event, args):
            raise AssertionError(event)

    context = Context()
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="다운로드"):
        vlm_settings.vlm_job(context, {"action": "setup"})
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="로컬 GGUF"):
        vlm_settings.vlm_job(context, {"action": "compare", "binary": str(binary)})
