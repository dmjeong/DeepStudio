import os

import pytest

from core.project import ProjectData, ProjectManager, RunRecord
from core.run_analysis import best_results, epoch_series, history_summary, run_settings


def seg(run_id, score, lr, classes):
    return RunRecord(
        run_id=run_id, status="completed", best_epoch=12, best_metric_name="mIoU", best_metric=score,
        metrics_history={"epoch": [11, 12, 13], "mIoU": [.3, score, None],
                         "train_loss": [.8, .6, .5], "val_loss": [1., .7, .85]},
        lr_history=[lr, lr, lr], config_snapshot={"engine": "builtin", "model_id": run_id,
             "training": {"learning_rate": lr, "patch_training": True},
             "data": {"val_dir": "validation", "class_names": ["crack", "fm"]},
             "best_selection": {"epoch": 12, "metrics": {"mIoU": score},
                                "hyperparameters": {"effective": {"input_size": 448}}}},
        eval_results={"per_class": classes})


def test_history_keeps_resume_epochs_missing_metrics_and_one_shot():
    run = seg("u", .7, .001, [])
    curves = epoch_series(run)
    assert curves["mIoU"] == {11: .3, 12: .7, 13: None}
    assert curves["learning_rate"][11] == .001
    assert "학습 손실은 감소" in history_summary(run, curves)
    del run.metrics_history["epoch"]
    run.config_snapshot["training"]["training_mode"] = "upstream_resume"
    assert epoch_series(run) == {}
    one = RunRecord(metrics_history={"epoch": [1], "auroc": [.96], "val_loss": [None]})
    assert epoch_series(one) == {"auroc": {1: .96}}
    assert best_results(RunRecord(), "classify") == {}


def test_best_metrics_and_settings_from_selected_run():
    run = seg("u", .7, .001, [{"name": "fm", "iou": None}, {"name": "crack", "iou": 0}])
    results = best_results(run, "segment")
    assert results["", "val_loss"] == .7 and results["", "mIoU"] == .7
    assert results["fm", "iou"] is None and results["crack", "iou"] == 0
    assert run_settings(run)["effective.input_size"] == 448
    assert run_settings(run)["data.val_dir"] == "validation"


def test_reopened_project_ui_compares_and_switches_runs(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    Qt = pytest.importorskip("PySide6.QtWidgets")
    from widgets.training_results import ModelCompareWidget
    from widgets.run_analysis import RunAnalysisDialog

    app = Qt.QApplication.instance() or Qt.QApplication([])
    project = ProjectData(name="chips", project_dir=str(tmp_path), task="segment")
    project.runs = [seg("unet", .65, .001, [{"name": "fm", "iou": None}, {"name": "crack", "iou": .5}]),
                    seg("dino", .77, .0003, [{"name": "crack", "iou": .7}, {"name": "fm", "iou": None}])]
    ProjectManager.save(project)
    project = ProjectManager.load(ProjectManager.get_active_filepath(project))
    view = ModelCompareWidget()
    view.update_comparison(project)
    view.compare_table.setCurrentCell(1, 0)
    opened = []
    def inspect(dialog):
        dialog.show()
        app.processEvents()
        assert not dialog.grab().isNull()
        opened.append(dialog.first.currentText())
        assert "unet" in opened[-1]
        assert dialog.second.currentData() == 0
        crack = next(i for i in range(dialog.scores.rowCount())
                     if dialog.scores.item(i, 0).text().lower() == "crack / iou")
        assert [dialog.scores.item(crack, c).text() for c in (1, 2)] == ["0.5", "0.7"]
        assert dialog.metric_combo.currentData() == "loss_pair" and dialog.points.columnCount() == 5
        curve = dialog.metric_combo.findData("val_loss")
        dialog.metric_combo.setCurrentIndex(curve)
        assert dialog.points.item(0, 0).text() == "11"
        keys = [dialog.settings_table.item(i, 0).text() for i in range(dialog.settings_table.rowCount())]
        assert "training.learning_rate" in keys and "training.patch_training" not in keys
        dialog.second.setCurrentIndex(0)
        assert dialog.scores.columnCount() == 2
        assert dialog.settings_table.rowCount() > len(keys)
        dialog.deleteLater()
    monkeypatch.setattr(RunAnalysisDialog, "exec", inspect)
    view.open_analysis()
    assert opened
    view.clear()
    assert not view.analyze_button.isEnabled()
    view.deleteLater()
    app.processEvents()
