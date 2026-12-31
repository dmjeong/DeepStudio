"""Exercise the actual signed Python worker, installation gate and project job path."""
from hashlib import sha256
import os
import json
from pathlib import Path
import zipfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image
import pytest

from core.model_registry import installed_model_path
from core.project import ProjectManager
from model_runtime import windows_pack
from model_sdk.windows.pack import initialize, sign
from studio_bridge.model_settings import model_settings_job, model_settings
from webapp.storage import project_view
from tests.test_studio_bridge import connection, wait_for_job


class Context:
    def cancelled(self):
        return False

    def emit(self, event, args):
        assert event == "log_message"


def job(action, **options):
    result = model_settings_job(Context(), {"action": action, **options})
    assert result["status"] == "completed"
    return result["output"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    trust = tmp_path / "keys.json"
    monkeypatch.setattr(windows_pack, "policy_path", lambda: trust.resolve())
    monkeypatch.setenv("DEEP_STUDIO_MODEL_ROOT", str(tmp_path / "installed"))
    monkeypatch.setenv("DEEPSTUDIO_NATIVE_TEST_KEYS", str(trust.resolve()))
    return trust, Ed25519PrivateKey.generate()


def make(setup, task="classify", version="1.0.0", fail=False):
    trust, key = setup
    source = (trust.parent / f"샘플 {version}").resolve()
    initialize(source, task)
    manifest = source / "manifest.json"
    definition = json.loads(manifest.read_bytes())
    definition["pack_version"] = version
    if fail:
        definition["contracts"]["windows_test"]["infer"]["bright"] = -1
    manifest.write_text(json.dumps(definition), encoding="utf-8")
    package = trust.parent / f"샘플 {version}.dvmodel"
    public = sign(source, package, "test", key)
    trust.write_text(json.dumps(public), encoding="utf-8")
    return str(package)


@pytest.mark.parametrize("task", ["classify", "segment", "detect", "anomaly"])
def test_real_windows_contract_runs_declared_commands_only(tmp_path, setup, task):
    path = make(setup, task)
    info = job("pack_preview", path=path)
    assert info["runtime"] == "Windows" and info["publisher"] == "test"
    assert installed_model_path(info["id"]) is None
    installed = job("pack_install", path=path, digest=info["digest"])
    assert installed["signed"] and Path(installed["path"]) == installed_model_path(info["id"])
    assert model_settings(None, {})["models"][-1]["id"] == info["id"]
    project = ProjectManager.create_new("Pack", task, str(tmp_path / "project"), ["OK", "NG"])
    for split, intensity in (("train", 23), ("test", 112)):
        images = tmp_path / split
        images.mkdir()
        setattr(project.data, split + "_dir", str(images))
        Image.new("L", (8, 8), intensity).save(images / "그림.png")
    ProjectManager.save(project)
    options = {"model_id": info["id"], "project": project_view(project), "version": installed["version"]}
    for name, field, expected in (("train", "cutoff", 43), ("infer", "bright", 64), ("export", "onnx_agreement", True)):
        output = job("pack_run", operation=name, **options)
        assert output["result"][field] == expected
    assert (Path(output["work_dir"]) / "bright.onnx").is_file()
    assert not list(Path(installed["path"]).rglob("*.pyc"))
    if task == "classify":
        with pytest.raises(ValueError, match="모델 설정"):
            job("pack_run", operation="train", **options, options={"margin": "400"})
        assert job("pack_run", operation="train", **options, options={"margin": "10"})["result"]["cutoff"] == 33
        with pytest.raises(ValueError, match="버전"):
            job("pack_run", operation="train", **{**options, "version": "9.0.0"})


def test_failed_smoke_rollback_tampering_and_revocation(tmp_path, setup):
    path = make(setup)
    info = job("pack_install", path=path)
    first = Path(info["path"])
    row = {"model_id": info["id"], "version": "1.0.0"}
    with pytest.raises(ValueError, match="예제 결과"):
        job("pack_install", path=make(setup, version="1.1.0", fail=True))
    assert installed_model_path(info["id"]) == first and not (first.parent / "1.1.0").exists()
    second = Path(job("pack_install", path=make(setup, version="2.0.0"))["path"])
    assert installed_model_path(info["id"]) == second
    job("pack_activate", **row)
    assert installed_model_path(info["id"]) == first
    archive = job("pack_archive", model_id=info["id"])
    job("pack_restore", path=archive["path"])
    assert installed_model_path(info["id"]) == first
    (second / "example_model.py").write_text("raise RuntimeError('unreachable')", encoding="utf-8")
    with pytest.raises(ValueError, match="변경"):
        job("pack_activate", model_id=info["id"], version="2.0.0")
    assert installed_model_path(info["id"]) == first
    (first / "shadow.py").write_text("raise RuntimeError('unreachable')", encoding="utf-8")
    with pytest.raises(ValueError, match="서명 파일 목록"):
        job("pack_activate", **row)
    (first / "shadow.py").unlink()
    trust, _ = setup
    forged = tmp_path / "local.json"
    trust.replace(forged)
    with pytest.raises(ValueError, match="IT"):
        job("pack_install", path=path, trust_store=str(forged))
    with pytest.raises(ValueError, match="IT"):
        job("pack_activate", **row)


def test_swapped_package_cannot_publish(tmp_path, setup):
    first = make(setup)
    info = job("pack_preview", path=first)
    second = make(setup, version="1.1.0")
    with pytest.raises(ValueError, match="미리보기"):
        job("pack_install", path=second, digest=info["digest"])
    assert installed_model_path(info["id"]) is None


@pytest.mark.skipif(os.name == "nt", reason="Windows native trust must come from Program Files")
def test_real_native_job_through_remote_bridge(tmp_path, setup):
    path = make(setup)
    with connection(tmp_path / "jobs") as call:
        options = {"kind": "model_settings_job", "path": path}
        preview, _ = wait_for_job(call, call("start", {**options, "action": "pack_preview"})["id"])
        assert preview["job"]["output"]["runtime"] == "Windows"
        installed, _ = wait_for_job(call, call("start", {**options, "action": "pack_install"})["id"])
        assert installed["job"]["status"] == "completed", installed["job"]
        project = ProjectManager.create_new("팩 검사", "classify", str(tmp_path / "project"), ["OK", "NG"])
        for split, intensity in (("train", 25), ("test", 73)):
            images = tmp_path / split
            images.mkdir()
            setattr(project.data, split + "_dir", str(images))
            Image.new("L", (8, 8), intensity).save(images / "sample.png")
        ProjectManager.save(project)
        run = {"kind": "model_settings_job", "action": "pack_run", "model_id": "sample.bright_classify",
               "project_path": project_view(project)["filepath"], "version": "1.0.0"}
        for operation, key, expected in (("train", "cutoff", 45), ("infer", "bright", 64),
                                         ("export", "onnx_agreement", True)):
            done, _ = wait_for_job(call, call("start", {**run, "operation": operation})["id"])
            assert done["job"]["status"] == "completed", done["job"]
            assert done["job"]["output"]["result"][key] == expected


def test_verified_weight_import_pins_exact_confirmed_file(tmp_path, monkeypatch):
    from models import builtin_assets

    monkeypatch.setenv("DVS_USER_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setenv("DVS_BUILTIN_ASSETS_DIR", str(tmp_path / "bundle"))
    model_id = "dinov2_vits14"
    source = tmp_path / "원본.bin"
    source.write_bytes(b"format fixture")
    name = Path(builtin_assets.ASSET_FILES[model_id]).name
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, name, sha256(source.read_bytes()).hexdigest())
    args = {"path": str(source), "asset_id": model_id}
    preview = job("model_preview", **args)
    assert preview["kind"] == "weight"
    with pytest.raises(ValueError, match="변경"):
        job("weights_add", **args, digest="0" * 64)
    asset = job("weights_add", **args, digest=preview["digest"])["assets"][0]
    assert asset["status"] == "ready"
    source.write_bytes(b"swapped")
    with pytest.raises(ValueError, match="해시"):
        job("weights_add", **args, digest=preview["digest"])
    assert Path(asset["path"]).read_bytes() == b"format fixture"


def test_import_recognizes_deployable_model_without_opening_foreign_code(tmp_path):
    import torch

    project = {"task": "classify", "data": {"class_names": ["OK", "NG"]}}
    checkpoint = tmp_path / "model.pt"
    torch.save({"task": "classify", "num_classes": 2, "class_names": ["OK", "NG"],
                "model_state_dict": {"weight": torch.ones(2)}, "input_size": 32,
                "in_channels": 1, "optimizer_state_dict": {"x": 1}}, checkpoint)
    preview = job("model_preview", path=str(checkpoint), project=project)
    assert preview["kind"] == "checkpoint"
    assert preview["resume_fields"] == ["optimizer_state_dict"]
    with zipfile.ZipFile(checkpoint, "w") as archive:
        archive.writestr("archive/constants.pkl", b"placeholder")
    with pytest.raises(ValueError, match="TorchScript"):
        job("model_preview", path=str(checkpoint), project=project)
    graph = tmp_path / "model.onnx"
    graph.write_bytes(b"preview does not execute graphs")
    config = {"task": "classify", "model_path": graph.name, "class_names": ["OK", "NG"],
              "cpp_supported": True, "input_height": 8, "input_width": 8, "input_channels": 1,
              "preprocessing": {"color_order": "GRAY"}}
    with pytest.raises(ValueError, match="JSON"):
        job("model_preview", path=str(graph), project=project)
    manifest = graph.with_suffix(".json")
    manifest.write_text(json.dumps(config), encoding="utf-8")
    assert job("model_preview", path=str(graph), project=project)["kind"] == "onnx"
    with pytest.raises(ValueError, match="클래스"):
        job("model_preview", path=str(graph), project={"task": "classify", "data": {"class_names": ["NG", "OK"]}})
    manifest.write_text(json.dumps({**config, "model_path": "../foreign.onnx"}), encoding="utf-8")
    with pytest.raises(ValueError, match="경로"):
        job("model_preview", path=str(graph), project=project)
    encrypted = tmp_path / "sample.dvsenc"
    encrypted.write_bytes(b"bad")
    with pytest.raises(ValueError, match="암호화"):
        job("model_preview", path=str(encrypted), project=project)


def test_unpinned_weight_requires_it_file_digest(tmp_path, monkeypatch, setup):
    monkeypatch.setenv("DVS_USER_WEIGHTS_DIR", str(tmp_path / "user-weights"))
    monkeypatch.setenv("DVS_BUILTIN_ASSETS_DIR", str(tmp_path / "bundle"))
    path = tmp_path / "local.pt"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("test", "fixture")
    asset_id = "libreyolo_classify_mobilenetv4_small"
    options = {"path": str(path), "asset_id": asset_id}
    with pytest.raises(ValueError, match="승인"):
        job("weights_import", **options)
    policy = tmp_path / "weights.json"
    policy.write_text(json.dumps({asset_id: sha256(path.read_bytes()).hexdigest()}), encoding="utf-8")
    saved = job("weights_import", **options)["assets"][0]
    assert saved["status"] == "ready"
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="해시"):
        job("weights_import", **options)
    Path(saved["path"]).write_bytes(b"changed")
    assert job("verify", asset_id=asset_id)["assets"][0]["status"] == "invalid"
