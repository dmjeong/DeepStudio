import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from core.project import ProjectManager
from core.run_analysis import export_epoch_csv, recorded_series
from core.training_journal import analysis_history, journal_root, recent_messages
from webapp.storage import digest, project_view, write_json
from webapp.worker import run_job


def project_with_images(tmp_path):
    from PIL import Image
    import numpy as np
    project = ProjectManager.create_new("검사", "segment", str(tmp_path / "project"), ["background", "crack"])
    project.model.model_id = "unet_lite"
    cfg = project.training
    cfg.training_mode = "builtin_scratch"
    cfg.device, cfg.epochs, cfg.batch_size, cfg.input_size = "cpu", 2, 2, 32
    cfg.augmentation.rotation = cfg.augmentation.horizontal_flip = cfg.augmentation.color_jitter = 0
    for split in ("train", "val"):
        for i in range(2):
            image = np.full((32, 32), 50 + i, np.uint8)
            mask = np.zeros_like(image)
            image[5:15, 10], mask[5:15, 10] = 220, 1
            for folder, data in (("images", image), ("masks", mask)):
                path = Path(project.data.root) / folder / split / f"{i}.png"
                Image.fromarray(data).save(path)
    ProjectManager.save(project)
    return project


def request_path(project, tmp_path, job_id):
    view = project_view(project)
    path = tmp_path / "jobs" / job_id / "request.json"
    write_json(path, {"kind": "train", "payload": {"project": view, "project_digest": digest(view["filepath"]),
                                                   "threads": 1, "class_report": True}})
    return path


def test_run_job_reopen_and_export_after_job_cleanup(tmp_path):
    project = project_with_images(tmp_path)
    path = request_path(project, tmp_path, "complete-1")
    result = run_job(path, monitor_parent=False)
    assert result["status"] == "completed", result
    shutil.rmtree(path.parent)
    from core.mlflow_viewer import load_history
    tracker = load_history(ProjectManager.get_active_filepath(project))
    observed, = tracker.client.search_runs([tracker.experiment_id])
    record = result["output"]["runs"][0]
    assert observed.info.status == "FINISHED" and observed.data.params["training.batch_size"] == "2"
    assert observed.data.metrics["best/mIoU"] == record["best_metric"]
    assert observed.data.metrics["best/class/crack/iou"] == record["eval_results"]["per_class"][1]["iou"]
    assert {m.step: m.value for m in tracker.client.get_metric_history(observed.info.run_id, "val_loss")} == dict(
        zip(record["metrics_history"]["epoch"], record["metrics_history"]["val_loss"]))
    # No duplication when the same result is in both the project and the archive.
    saved = ProjectManager.load(ProjectManager.get_active_filepath(project))
    for source in (saved, project):
        runs, folders, issues = analysis_history(source)
        assert not issues and len(runs) == 1
        run = runs[0]
        folder = folders["complete-1", run.run_id]
        assert {"run.json", "events.jsonl", "results.json", "inputs.json"} == {f.name for f in folder.iterdir()}
        from studio_bridge.experiments import fingerprint
        version = fingerprint(json.loads((folder / "inputs.json").read_text(encoding="utf-8")))
        assert version == run.config_snapshot["experiment"]["dataset_key"] == observed.data.tags["studio.dataset_key"]
        assert recent_messages(folder)
        assert run.metrics_history["epoch"] == [1, 2] and run.best_epoch in (1, 2)
        curves = recorded_series(run, folder)
        assert set(curves["class/crack/iou"]) == {1, 2} and set(curves["learning_rate"]) == {1, 2}
        output = tmp_path / "all.csv"
        export_epoch_csv(output, runs, folders)
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [r["epoch"] for r in rows] == ["1", "2"]
        assert rows[0]["metric.class/crack/support"] == "20"
        assert rows[1]["param.training.batch_size"] == "2" and rows[0]["task"] == "segment"


def test_unclean_exit_last_complete_epoch_and_torn_utf8(tmp_path):
    project = project_with_images(tmp_path)
    view = project_view(project)
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(root / "gui"), str(root)])
    # Lose the worker immediately, with no Python teardown or completed project result.
    code = """import json, os, sys
from core.training_journal import TrainingJournal
j = TrainingJournal(json.loads(sys.stdin.read()), "terminated")
j.event("lr_updated", [13, 0.01])
j.event("epoch_finished", [13, 0.4, None, {"mIoU": 0.0}])
j.event("epoch_finished", [13, 0.3, None, {"mIoU": 0.1}])
j.event("best_epoch_updated", [13, 0.3, None, {}])
j.event("lr_updated", [14, 0.009])
os._exit(17)
"""
    worker = subprocess.run([sys.executable, "-c", code], env=env, input=json.dumps(view), text=True)
    assert worker.returncode == 17
    folder = next(journal_root(view["filepath"]).iterdir())
    with (folder / "events.jsonl").open("ab") as stream:
        stream.write(b'{"event":"\xea\xb0')
    runs, _, issues = analysis_history(project)
    assert not issues and len(runs) == 1
    run = runs[0]
    assert run.status == "unclosed" and run.best_epoch == 13 and run.epochs_done == 1
    assert run.metrics_history["epoch"] == [13] and run.metrics_history["train_loss"] == [.3]
    assert run.metrics_history["val_loss"] == [None] and not project.runs


def test_worker_error_and_cancel_preserve_logs(tmp_path, monkeypatch):
    from webapp.worker import OPERATIONS
    project = project_with_images(tmp_path)
    def fail(ctx, payload):
        ctx.emit("log_message", ["첫 줄"])
        raise RuntimeError("훈련 중 오류")
    monkeypatch.setitem(OPERATIONS, "train", fail)
    assert run_job(request_path(project, tmp_path, "failed-1"), monitor_parent=False)["status"] == "failed"
    monkeypatch.setitem(OPERATIONS, "train", lambda *_: {"status": "cancelled"})
    assert run_job(request_path(project, tmp_path, "cancel-1"), monitor_parent=False)["status"] == "cancelled"
    runs, folders, issues = analysis_history(project)
    assert not issues and {r.status for r in runs} == {"failed", "cancelled"}
    failed = next(r for r in runs if r.status == "failed")
    text = recent_messages(folders["failed-1", failed.run_id])
    assert "첫 줄" in text and "훈련 중 오류" in text

def test_damaged_archive_does_not_hide_other_runs_or_mix_projects(tmp_path):
    from core.training_journal import TrainingJournal
    project = project_with_images(tmp_path)
    view = project_view(project)
    intact = TrainingJournal(view, "ok")
    broken = TrainingJournal(view, "damaged")
    (broken.directory / "results.json").write_text("[13]", encoding="utf-8")
    other = {**view, "filepath": str(Path(view["filepath"]).with_name("다른.dvproj"))}
    TrainingJournal(other, "other-project")
    runs, _, errors = analysis_history(project)
    assert len(runs) == 1 and runs[0].config_snapshot["job_id"] == "ok"
    assert len(errors) == 1 and broken.directory.name in errors[0]
    assert intact.directory.exists()


def test_analysis_screen_refreshes_first_failed_run_and_opens_csv(tmp_path, monkeypatch):
    import pytest
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from widgets.run_analysis import RunAnalysisDialog
    from widgets.training_results import ModelCompareWidget
    from core.training_journal import TrainingJournal
    app = widgets.QApplication.instance() or widgets.QApplication([])
    project = project_with_images(tmp_path)
    screen = ModelCompareWidget()
    screen.update_comparison(project)
    assert screen.reload_button.isEnabled() and not screen.analyze_button.isEnabled()
    journal = TrainingJournal(project_view(project), "test-quit")
    journal.event("epoch_finished", [5, .3, 0, {}])
    journal.finish({"status": "failed", "error": "메모리 부족"}, tmp_path)
    screen.reload_button.click()
    assert screen.analyze_button.isEnabled() and screen.compare_table.rowCount() == 1
    output = tmp_path / "saved.csv"
    monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", lambda *args: (str(output), "CSV"))
    def inspect(dialog):
        dialog.show()
        app.processEvents()
        assert not dialog.grab().isNull()
        assert dialog.open_folder.isEnabled() and "메모리 부족" in dialog.log_text.toPlainText()
        dialog.save_csv()
        dialog.close()
        dialog.deleteLater()
    monkeypatch.setattr(RunAnalysisDialog, "exec", inspect)
    screen.open_analysis()
    with output.open(encoding="utf-8-sig") as stream:
        assert next(csv.DictReader(stream))["metric.val_loss"] == "0"
    assert not project.runs
    screen.deleteLater()
    app.processEvents()


def test_train_normalization_stitched_validation_and_trace_after_job_cleanup(tmp_path):
    from studio_bridge.training import apply_training_options, training_options
    project = project_with_images(tmp_path)
    assert training_options(project)["modes"][0]["capabilities"]["domain_normalization"]
    apply_training_options(project, {"normalization_mode": "train", "patch_training": True,
                                     "patches_per_image": 2, "layer_debug_enabled": True,
                                     "layer_debug_patterns": "auto", "layer_debug_batches": 1,
                                     "layer_debug_per_epoch": True})
    ProjectManager.save(project)
    path = request_path(project, tmp_path, "trace")
    (path.parent / "console.log").write_text("stderr test\n", encoding="utf-8")
    result = run_job(path, monitor_parent=False)
    assert result["status"] == "completed", result
    shutil.rmtree(path.parent)
    record = result["output"]["runs"][0]
    applied = record["config_snapshot"]["training"]
    assert applied["normalization_mode"] == "train"
    assert applied["validation_basis"] == "stitched_original_v1"
    assert 0.19 < applied["normalization_mean"][0] < 0.22
    assert applied["normalization_std"][0] > 0
    folder, = [p.parent for p in journal_root(ProjectManager.get_active_filepath(project)).glob("*/run.json")]
    assert (folder / "console.log").read_text(encoding="utf-8") == "stderr test\n"
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    layers = [row["args"][0] for row in events if row["event"] == "layer_debug"]
    assert [(item["epoch"], item["phase"]) for item in layers] == [
        (1, "train"), (1, "validation"), (2, "train"), (2, "validation")]
    assert any("gradient" in layer for layer in layers[0]["layers"].values())
    assert any("eval_output" in layer for layer in layers[1]["layers"].values())
    messages = recent_messages(folder)
    assert "입력 정규화" in messages and "패치 검증" in messages
