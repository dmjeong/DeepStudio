"""Verify first-use checkpoint preparation and licensed offline delivery boundaries."""

import hashlib
from pathlib import Path
from textwrap import dedent

import pytest

from models import builtin_assets
from studio_bridge import weights
from studio_bridge.model_settings import model_settings_job


class Context:
    def __init__(self, *, cancel_on_download=False):
        self.cancel_on_download = cancel_on_download
        self.events = []

    def cancelled(self):
        return self.cancel_on_download and bool(self.events)

    def emit(self, name, args):
        self.events.append((name, args))


@pytest.fixture
def asset_env(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    root = tmp_path / "가중치"
    monkeypatch.setenv("DVS_USER_WEIGHTS_DIR", str(root))
    monkeypatch.setenv("DVS_BUILTIN_ASSETS_DIR", str(tmp_path / "private-install"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch-home"))
    monkeypatch.setattr(weights, "__file__", str(runtime / "studio_bridge" / "weights.py"))
    return root, runtime / "prepare_builtin_assets.py"


def test_prep_registers_new_checkpoint_and_reuses_verified_cache(asset_env, monkeypatch):
    root, script = asset_env
    asset_id = "dinov2_vits14"
    relative = builtin_assets.ASSET_FILES[asset_id]
    data = b"fake pinned model fixture"
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, Path(relative).name, hashlib.sha256(data).hexdigest())
    script.write_text(dedent(f"""\
        import pathlib
        import sys
        args = sys.argv[1:]
        target = pathlib.Path(args[args.index('--output') + 1]) / {relative!r}
        assert args[args.index('--only') + 1] == {asset_id!r}
        target.parent.mkdir(parents=True)
        target.write_bytes({data!r})
        """), encoding="utf-8")
    context = Context()
    result = model_settings_job(context, {"action": "weights_prepare", "asset_id": asset_id})
    assert result["status"] == "completed"
    assert result["output"]["assets"][0]["status"] == "ready"
    assert builtin_assets.builtin_asset_path(asset_id) == root / relative
    assert (root / relative).read_bytes() == data
    assert len(context.events) == 2 and not list(root.glob(".prepare-*"))

    script.unlink()
    assert weights.prepare_weight(Context(), asset_id) == root / relative


def test_cancellation_removes_private_staging(asset_env):
    root, script = asset_env
    script.write_text("from time import sleep\nsleep(30)\n", encoding="utf-8")
    result = model_settings_job(Context(cancel_on_download=True), {
        "action": "weights_prepare", "asset_id": "dinov2_vits14",
    })
    assert result["status"] == "cancelled"
    assert not list(root.iterdir())


def test_failed_manifest_publish_keeps_previous_checkpoint(asset_env, monkeypatch):
    root, script = asset_env
    asset_id = "dinov2_vits14"
    relative = builtin_assets.ASSET_FILES[asset_id]
    source = script.with_name("download.pth")
    previous = b"previous verified checkpoint"
    source.write_bytes(previous)
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, Path(relative).name, hashlib.sha256(previous).hexdigest())
    target = builtin_assets.import_asset(asset_id, source)
    manifest = root / "manifest.json"
    entries = manifest.read_bytes()
    replacement = b"replacement checkpoint"
    source.write_bytes(replacement)
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, Path(relative).name, hashlib.sha256(replacement).hexdigest())

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(builtin_assets, "_write_manifest", fail)
    with pytest.raises(OSError, match="disk full"):
        builtin_assets.import_asset(asset_id, source)
    assert target.read_bytes() == previous
    assert manifest.read_bytes() == entries
    assert not list(target.parent.glob(".import-*"))


def test_dinov3_stays_user_supplied(asset_env):
    root, _ = asset_env
    with pytest.raises(ValueError, match="공개 배포처"):
        weights.prepare_weight(Context(), "dinov3_vitb16_seg")
    assert not root.exists()


@pytest.fixture
def installed(asset_env, monkeypatch):
    root, script = asset_env
    install = script.parents[1]
    (install / "release-manifest.json").write_text("{}", encoding="utf-8")
    setup = install / "설치 매체"
    monkeypatch.setattr(weights, "_setup_folder", lambda _: setup)
    monkeypatch.delenv("DEEPSTUDIO_WEIGHTS_SOURCE", raising=False)
    monkeypatch.setattr(weights.subprocess, "Popen", lambda *a, **kw: pytest.fail("no external download"))
    return root, setup


@pytest.mark.parametrize("explicit", [False, True])
def test_installed_share_and_setup_sidecar_verify_then_cache(installed, monkeypatch, explicit):
    root, setup = installed
    source = setup / "DeepStudio-Weights"
    if explicit:
        source = setup / "사내 공유"
        monkeypatch.setenv("DEEPSTUDIO_WEIGHTS_SOURCE", str(source))
    key = "dinov2_vits14"
    relative = builtin_assets.ASSET_FILES[key]
    path = source / relative
    path.parent.mkdir(parents=True)
    data = b"approved fixture"
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, path.name, hashlib.sha256(data).hexdigest())
    path.write_bytes(data)
    response = model_settings_job(Context(), {"action": "weights_prepare", "asset_id": key})
    assert response["output"]["assets"][0]["status"] == "ready"
    assert (root / relative).read_bytes() == data
    path.unlink()
    assert weights.prepare_weight(Context(), key) == root / relative
    assert not list(root.glob(".prepare-*"))


def test_installed_no_external_fallback_even_on_broken_install(installed):
    root, setup = installed
    (setup.parent / "release-manifest.json").unlink()
    (setup.parent / "wpf_runtime.py").touch()
    with pytest.raises(RuntimeError, match="ASSET-05.*dinov2_vits14"):
        weights.prepare_weight(Context(), "dinov2_vits14")
    assert not root.exists()


def test_offline_rejects_bad_sidecar_and_forged_local_manifest(installed):
    import json

    root, setup = installed
    key = "dinov2_vits14"
    relative = builtin_assets.ASSET_FILES[key]
    source = setup / "DeepStudio-Weights" / relative
    source.parent.mkdir(parents=True)
    data = b"unapproved"
    source.write_bytes(data)
    with pytest.raises(RuntimeError, match="해시"):
        weights.prepare_weight(Context(), key)
    assert not (root / relative).exists() and not list(root.glob(".prepare-*"))
    source.unlink()
    (root / relative).parent.mkdir(parents=True)
    (root / relative).write_bytes(data)
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "files": {relative: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
    }), encoding="utf-8")
    assert weights.checked_asset_status(key)[0] == "invalid"
    with pytest.raises(RuntimeError, match="ASSET-05"):
        weights.prepare_weight(Context(), key)


def test_offline_requires_administrator_for_unpinned_libre(installed, monkeypatch):
    import json
    import zipfile
    from model_runtime import windows_pack

    root, setup = installed
    policy = setup.parent / "admin" / "weights.json"
    monkeypatch.setattr(windows_pack, "policy_path", lambda: policy.with_name("windows-models.json"))
    key = "libreyolo_detect_9t"
    relative = builtin_assets.ASSET_FILES[key]
    source = setup / "DeepStudio-Weights" / relative
    source.parent.mkdir(parents=True)
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("test", "fixture")
    approval = json.dumps({key: hashlib.sha256(source.read_bytes()).hexdigest()})
    (source.parents[1] / "weights.json").write_text(approval, encoding="utf-8")
    with pytest.raises(RuntimeError, match="승인"):
        weights.prepare_weight(Context(), key)
    policy.parent.mkdir()
    policy.write_text(approval, encoding="utf-8")
    assert weights.prepare_weight(Context(), key) == root / relative
    policy.unlink()
    assert weights.checked_asset_status(key)[0] == "invalid"


def test_installed_vlm_requires_local_weights(installed):
    from studio_bridge.vlm_settings import vlm_job

    for action in ("compare", "train", "infer"):
        with pytest.raises(ValueError, match="ASSET-05"):
            vlm_job(Context(), {"action": action, "allow_download": True})


def test_preprovision_report_includes_missing_and_local_cache(installed, monkeypatch):
    import json

    root, setup = installed
    report = root.parent / "report.json"
    key = "dinov2_vits14"
    # RuntimeCache sits beside the versioned installation directory.
    install = setup.parent / "v1"
    monkeypatch.setattr(weights, "offline_install_root", lambda: install)
    path = setup.parent / "RuntimeCache" / "DeepStudio-Weights" / builtin_assets.ASSET_FILES[key]
    path.parent.mkdir(parents=True)
    data = b"approved"
    path.write_bytes(data)
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, path.name, hashlib.sha256(data).hexdigest())
    assert weights.provision_report([key, "dinov2_vitl14"], report) == 1
    rows = json.loads(report.read_bytes())
    assert rows[0]["status"] == "ready" and rows[0]["bytes"] == len(data)
    assert rows[1]["status"] == "unavailable" and "ASSET-05" in rows[1]["reason"]
    with pytest.raises(FileExistsError):
        weights.provision_report([key], report)


def folder_job(action, **kwargs):
    result = model_settings_job(Context(), {"action": f"weights_folder_{action}", **kwargs})
    assert result["status"] == "completed"
    return result["output"]


def test_folder_persists_imports_flat_and_nested_and_reports_rejections(installed, monkeypatch):
    from studio_bridge.model_settings import model_settings

    root, setup = installed
    source = setup / "공유 가중치"
    source.mkdir(parents=True)
    expected = {}
    for i, key in enumerate(("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14")):
        relative = Path(builtin_assets.ASSET_FILES[key])
        path = source / (relative.name if not i else relative)
        path.parent.mkdir(exist_ok=True)
        data = f"approved-{key}".encode()
        monkeypatch.setitem(builtin_assets.PINNED_SHA256, path.name, hashlib.sha256(data).hexdigest())
        expected[key] = data
        path.write_bytes(data if i < 2 else b"wrong weights")
    (source / "unrelated.pt").write_bytes(b"ignore me")
    (source / "manifest.json").write_text("not a trusted manifest", encoding="utf-8")
    assert folder_job("set", path=str(source))["weights_folder"] == str(source)
    assert model_settings(None, {})["weights_folder"] == str(source)
    assert not (root / "manifest.json").exists()
    rows = {row["id"]: row for row in folder_job("import")["assets"]}
    for key in ("dinov2_vits14", "dinov2_vitb14"):
        assert rows[key]["folder_result"] == "imported"
        assert builtin_assets.builtin_asset_path(key).read_bytes() == expected[key]
    assert rows["dinov2_vitl14"]["folder_result"] == "rejected"
    assert "해시" in rows["dinov2_vitl14"]["folder_detail"]
    assert not (root / builtin_assets.ASSET_FILES["dinov2_vitl14"]).exists()
    assert rows["resnet18"]["folder_result"] == "missing"
    assert not (root / "unrelated.pt").exists()
    source.rename(setup / "unplugged")
    cached = folder_job("import", asset_id="dinov2_vits14")["assets"][0]
    assert cached["folder_result"] == "existing"
    assert folder_job("clear")["weights_folder"] == ""
    assert weights.weight_folder() is None
    assert weights.prepare_weight(Context(), "dinov2_vitb14").read_bytes() == expected["dinov2_vitb14"]


def test_folder_prepare_checks_duplicates_and_uses_only_matching_checkpoint(asset_env, monkeypatch):
    root, script = asset_env
    key = "dinov2_vits14"
    relative = Path(builtin_assets.ASSET_FILES[key])
    source = script.parent / "PC"
    first, second = source / "A" / relative.name, source / "B" / relative.name
    data = b"approved"
    monkeypatch.setitem(builtin_assets.PINNED_SHA256, relative.name, hashlib.sha256(data).hexdigest())
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    folder_job("set", path=str(source))
    row = folder_job("import", asset_id=key)["assets"][0]
    assert row["folder_result"] == "rejected" and "2개" in row["folder_detail"]
    assert not (root / relative).exists()
    second.unlink()
    with pytest.raises(ValueError):
        folder_job("set", path="relative")
    assert weights.weight_folder() == source
    (source / "dinov2_vitb14_pretrain.pth").write_bytes(b"unused")
    assert weights.prepare_weight(Context(), key) == root / relative
    assert first.read_bytes() == data and not (root / builtin_assets.ASSET_FILES["dinov2_vitb14"]).exists()
    first.write_bytes(b"changed")
    assert weights.prepare_weight(Context(), key).read_bytes() == data


def test_folder_scan_cancels_without_publishing_or_downloading(installed):
    root, setup = installed
    source = setup / "drop"
    source.mkdir(parents=True)
    key = "dinov2_vits14"
    path = source / Path(builtin_assets.ASSET_FILES[key]).name
    path.write_bytes(b"cancel during staging")
    folder_job("set", path=str(source))
    result = model_settings_job(Context(cancel_on_download=True), {"action": "weights_folder_import", "asset_id": key})
    assert result["status"] == "cancelled"
    assert not (root / "manifest.json").exists() and not list(root.glob(".prepare-*"))
    assert path.exists()


def test_folder_ignores_links_and_unrelated_transfer_files(asset_env):
    root, script = asset_env
    source = script.parent / "folder"
    source.mkdir()
    key = "dinov2_vits14"
    relative = Path(builtin_assets.ASSET_FILES[key])
    target = script.parent / "custom.pth"
    target.write_bytes(b"outside")
    try:
        (source / relative.name).symlink_to(target)
    except OSError:
        pytest.skip("This Windows account cannot create symbolic links")
    folder_job("set", path=str(source))
    assert weights.folder_candidates(source, [key]) == {key: []}
    assert folder_job("import", asset_id=key)["assets"][0]["folder_result"] == "rejected"
    assert not (root / relative).exists()
