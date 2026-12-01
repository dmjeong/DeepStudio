import pytest

from core.mlflow_tracking import database_path
from core.mlflow_viewer import load_history
from core.project import ProjectManager, RunRecord
from core.training_journal import TrainingJournal
from webapp.storage import project_view
from webapp.worker import run_job


def test_worker_records_before_finish_and_restores_old_project_runs(tmp_path, monkeypatch):
    from webapp.worker import OPERATIONS
    from webapp.storage import write_json

    project = ProjectManager.create_new("정밀 검사", "segment", str(tmp_path / "100% 검사"), ["배경", "crack"])
    old = RunRecord(run_id="legacy", started_at="2026-08-01T13:00:00", finished_at="2026-08-01T13:01:00",
                    status="completed", best_epoch=5, best_metric_name="mIoU", best_metric=.6,
                    metrics_history={"epoch": [3, 5], "mIoU": [0, .6]}, config_snapshot={"training": {"batch_size": 8}})
    project.runs = [old]
    ProjectManager.save(project)
    view = project_view(project)
    file = view["filepath"]
    path = tmp_path / "jobs" / "new" / "request.json"
    write_json(path, {"kind": "train", "payload": {"project": view, "threads": 1}})

    def train(context, payload):
        context.emit("lr_updated", [7, .0001])
        context.emit("validation_classes", [7, [{"name": "균열@A", "iou": 0.0, "dice": None}]])
        context.emit("epoch_finished", [7, 1.25, None, {"mIoU": .25}])
        tracking = context.mlflow
        assert tracking is not None
        running, = tracking.client.search_runs([tracking.experiment_id])
        assert running.info.status == "RUNNING" and running.data.metrics["mIoU"] == .25
        return {"status": "cancelled"}

    monkeypatch.setitem(OPERATIONS, "train", train)
    assert run_job(path, monitor_parent=False)["status"] == "cancelled"
    tracking = load_history(file)
    tracking = load_history(file)
    assert database_path(file).is_file()
    runs = tracking.client.search_runs([tracking.experiment_id])
    assert len(runs) == 2
    live = next(r for r in runs if "studio.job" in r.data.tags)
    legacy = next(r for r in runs if r.info.run_name == "legacy")
    assert live.info.status == "KILLED" and legacy.info.status == "FINISHED"
    assert legacy.data.params["training.batch_size"] == "8"
    assert {m.step: m.value for m in tracking.client.get_metric_history(legacy.info.run_id, "mIoU")} == {3: 0, 5: .6}
    assert live.data.metrics["learning_rate"] == .0001 and "val_loss" not in live.data.metrics
    key, = [k for k in live.data.metrics if k.startswith("class/균열_A/iou")]
    assert live.data.metrics[key] == 0
    metrics = tracking.client.get_metric_history(live.info.run_id, "train_loss")
    assert [(m.step, m.value) for m in metrics] == [(7, 1.25)]


def test_existing_journal_recovers_after_failed_mlflow_write(tmp_path, monkeypatch):
    from core.mlflow_tracking import ProjectTracking

    project = ProjectManager.create_new("예전 기록", "classify", str(tmp_path / "project"), ["ok", "ng"])
    ProjectManager.save(project)
    view = project_view(project)
    journal = TrainingJournal(view, "old")
    journal.event("epoch_finished", [1, .4, .6, {"accuracy": .8}])
    tracking = ProjectTracking(view["filepath"])
    original = tracking.client.log_batch

    def fail_once(run_id, **kwargs):
        if kwargs.get("tags"):
            raise OSError("interrupted after metrics")
        return original(run_id, **kwargs)

    monkeypatch.setattr(tracking.client, "log_batch", fail_once)
    with pytest.raises(OSError):
        tracking.sync(journal.directory)
    journal.finish({"status": "failed", "error": "out of memory"}, tmp_path)
    # An incomplete JSONL tail must not duplicate or hide the last complete epoch.
    with (journal.directory / "events.jsonl").open("ab") as stream:
        stream.write(b'{"time":"')
    tracking = load_history(view["filepath"])
    run, = tracking.client.search_runs([tracking.experiment_id])
    assert run.info.status == "FAILED" and run.data.tags["studio.error"] == "out of memory"
    assert len(tracking.client.get_metric_history(run.info.run_id, "accuracy")) == 1


def test_desktop_button_launches_the_official_project_ui(tmp_path, monkeypatch):
    from time import monotonic, sleep
    from urllib.request import urlopen
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QApplication, QMessageBox
    from widgets.mlflow_viewer import MlflowButton

    app = QApplication.instance() or QApplication([])
    project = ProjectManager.create_new("브라우저", "classify", str(tmp_path / "local"), ["ok", "ng"])
    ProjectManager.save(project)
    opened, warnings = [], []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(str(args[-1])))
    button = MlflowButton(None)
    button.use_project(ProjectManager.get_active_filepath(project))
    try:
        button.click()
        deadline = monotonic() + 60
        while not opened and not warnings and monotonic() < deadline:
            app.processEvents()
            sleep(.05)
        assert opened and not warnings, warnings
        assert opened[0].startswith("http://127.0.0.1:") and "/runs?workflowType=machine_learning" in opened[0]
        with urlopen(opened[0].split("#")[0], timeout=5) as response:
            assert b"<html" in response.read().lower()
        button.click()
        assert opened == [opened[0]] * 2
    finally:
        button.use_project("")
        assert not button.isEnabled()
        button.deleteLater()
        app.processEvents()
