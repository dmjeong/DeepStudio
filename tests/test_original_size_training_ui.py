"""The original-size mode stays exclusive through Qt controls and project reloads."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from core.dataset_regions import training_resolution_label, training_scale
from core.project import ProjectManager
from widgets.training_widget import TrainingWidget


def test_original_size_and_patch_modes_do_not_mix(tmp_path):
    app = QApplication.instance() or QApplication([])
    project = ProjectManager.create_new("segment", "segment", str(tmp_path / "native"), ["background", "crack"])
    patch_project = ProjectManager.create_new("patch", "segment", str(tmp_path / "patch"), ["background", "crack"])
    for candidate in (project, patch_project):
        candidate.model.model_id = "unet_resnet18"
        candidate.training.training_mode = "builtin_scratch"
        candidate.training.patch_training = True
        candidate.training.patch_scale = 0.25
    project.training.patchcore_crop_enabled = True
    project.training.patchcore_crop_width = 3500
    project.training.patchcore_crop_height = 1504
    widget = TrainingWidget()
    try:
        widget.set_project(project)
        assert widget.patch_check.isChecked()
        assert widget.input_size_spin.isEnabled()
        assert not widget.original_size_check.isHidden()

        widget.original_size_check.click()
        assert widget.original_size_check.isChecked()
        assert not widget.patch_check.isChecked() and not widget.patch_check.isEnabled()
        assert not widget.input_size_spin.isEnabled()
        assert widget.patch_scale_combo.isHidden() and widget.patch_count_spin.isHidden()
        assert "3500×1504" in widget.pc_crop_info.text()
        widget.collect_config()
        assert project.training.original_size_training and not project.training.patch_training
        assert training_resolution_label(project) == "원본 크기 학습"
        assert training_scale(project, (3840, 2160)) == (1.0, 1.0)
        saved = ProjectManager.save(project)

        widget.set_project(patch_project)
        assert not widget.original_size_check.isChecked()
        assert widget.patch_check.isChecked() and widget.patch_check.isEnabled()
        assert widget.input_size_spin.isEnabled()

        widget.set_project(ProjectManager.load(saved))
        assert widget.original_size_check.isChecked() and not widget.patch_check.isEnabled()
        widget._apply_advice({"patch_training": True})
        assert widget.patch_check.isChecked() and widget.patch_check.isEnabled()
        assert not widget.original_size_check.isChecked()
        assert not widget.project.training.original_size_training and widget.project.training.patch_training

        widget.original_size_check.click()
        widget.model_id_combo.setCurrentIndex(widget.model_id_combo.findData("sam2_hiera_tiny"))
        assert not widget.original_size_check.isHidden()
        if not widget.original_size_check.isChecked():
            widget.original_size_check.click()
        assert not widget.pc_crop_check.isEnabled() and not widget.pc_crop_check.isChecked()
        assert not widget.patch_check.isEnabled()
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


def test_original_size_available_for_every_shipped_model(tmp_path):
    from core.model_registry import builtin_model_specs

    app = QApplication.instance() or QApplication([])
    widget = TrainingWidget()
    try:
        for spec in builtin_model_specs():
            project = ProjectManager.create_new("native", spec.task, str(tmp_path / spec.model_id),
                                                ["background", "defect"])
            project.model.model_id = spec.model_id
            widget.set_project(project)
            assert widget.model_id_combo.currentData() == spec.model_id
            assert not widget.original_size_check.isHidden(), spec.model_id
            widget.original_size_check.click()
            widget.collect_config()
            assert project.training.original_size_training, spec.model_id
            assert not project.training.patch_training, spec.model_id
            assert not widget.input_size_spin.isEnabled(), spec.model_id
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


def test_vmamba_dense_modes_survive_project_reload_and_model_switch(tmp_path):
    from core.training_modes import DENSE_IDS, HYBRID_IDS, validate_training_options
    from python.models.vmamba_catalog import MODELS

    app = QApplication.instance() or QApplication([])
    widget = TrainingWidget()
    checkpoint = tmp_path / "기존 학습.pt"
    checkpoint.touch()
    try:
        for model_id in sorted(DENSE_IDS):
            task = MODELS[model_id][1]
            project = ProjectManager.create_new("vmamba", task, str(tmp_path / model_id), ["background", "crack"])
            project.model.model_id = model_id
            project.training.training_mode = "vmamba_transfer"
            project.model.pretrained_weights = str(checkpoint)
            widget.set_project(ProjectManager.load(ProjectManager.save(project)))
            assert not widget.mode_group.isHidden() and widget.mode_combo.isEnabled()
            assert widget.mode_combo.currentData() == "vmamba_transfer"
            assert not widget.resume_frame.isHidden() and widget.resume_edit.text() == str(checkpoint)
            assert (widget.mode_combo.findData("vmamba_finetune") < 0) == (model_id in HYBRID_IDS)
            widget.collect_config()
            assert widget.project.training.training_mode == "vmamba_transfer"
            assert widget.project.model.pretrained_weights == str(checkpoint)
            if task == "anomaly":
                assert not widget.anomaly_method_combo.isEnabled()
                assert widget.project.training.anomaly_method == "reconstruction"
            validate_training_options(widget.project)
            widget.mode_combo.setCurrentIndex(widget.mode_combo.findData("vmamba_scratch"))
            widget.collect_config()
            assert widget.project.training.training_mode == "vmamba_scratch"
            assert not widget.project.model.pretrained_weights and not widget.project.model.freeze_backbone
            if task == "anomaly":
                widget.model_id_combo.setCurrentIndex(widget.model_id_combo.findData("patchcore_resnet18"))
                widget.collect_config()
                assert widget.project.training.anomaly_method == "patchcore"
                assert widget.project.training.training_mode == "custom"
                assert widget.anomaly_method_combo.isEnabled()
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
