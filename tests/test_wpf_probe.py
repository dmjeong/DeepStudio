from pathlib import Path

from studio_bridge.bridge import StudioBridge
from tools.verify_wpf_models import fill_fixture, request, run_job


def test_probe_uses_real_step_without_mutating_training_project(tmp_path):
    bridge = StudioBridge(tmp_path / "bridge")
    try:
        response = request(bridge, "project_create", path=str(tmp_path / "project"),
                           name="확인", task="segment", class_names=["crack"])
        project = response["project"]
        fill_fixture(project, 64)
        path = Path(project["filepath"])
        before = path.read_bytes()
        response = run_job(bridge, "training_probe", 90, project_path=str(path),
                           project_digest=response["project_digest"], options={
                               "model_id": "unet_lite", "training_mode": "builtin_scratch",
                               "batch_size": 2, "epochs": 100, "input_size": 64, "device": "cpu",
                               "use_amp": False, "in_channels": 3})
        result = response["job"]["output"]
        assert result["optimizer_step"] and result["device"] == "cpu"
        assert before == path.read_bytes()
        assert not list(tmp_path.rglob("*.pt"))
        assert not list(tmp_path.rglob("probe-*"))
    finally:
        bridge.close()


def test_builtin_layers_record_real_activations_and_gradients(tmp_path):
    bridge = StudioBridge(tmp_path / "bridge")
    try:
        response = request(bridge, "project_create", path=str(tmp_path / "project"),
                           name="레이어 관찰", task="segment", class_names=["crack"])
        project = response["project"]
        fill_fixture(project, 64)
        result = run_job(bridge, "train", 120, project_path=project["filepath"],
                         project_digest=response["project_digest"], options={
                             "model_id": "unet_lite", "training_mode": "builtin_scratch",
                             "batch_size": 2, "epochs": 1, "input_size": 64, "device": "cpu",
                             "use_amp": False, "in_channels": 3, "layer_debug_enabled": True,
                             "layer_debug_patterns": "auto", "layer_debug_batches": 2})
        run, = result["job"]["output"]["runs"]
        debug = run["config_snapshot"]["layer_debug"]
        assert debug["samples"] == 2 and Path(debug["path"]).is_file()
        assert debug["latest"]["run_id"] == run["run_id"]
        rows = list(debug["latest"]["layers"].values())
        assert 2 <= len(rows) <= 8
        assert any(row.get("gradient", {}).get("norm", 0) > 0 for row in rows)
        assert all(0 <= row["output"]["zero_fraction"] <= 1 and row["output"]["variance"] >= 0
                   for row in rows)
    finally:
        bridge.close()
