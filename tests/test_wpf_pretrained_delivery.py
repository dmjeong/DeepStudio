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
