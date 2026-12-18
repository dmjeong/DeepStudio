"""학습 작업 조정과 화면 상태 관리. 폼과 결과 표시는 별도 모듈."""

import os
import time
import copy
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QWidget, QFileDialog, QMessageBox
from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QTextCursor

from core.project import ProjectData, ProjectManager, TrainingConfig
from core.best_metrics import (best_epoch_metrics, display_metrics, metric_label, saved_detection_evaluation,
                               selection_value_for_display)
from core.qt_training import TrainWorker, PatchCoreWorker
from core.training_modes import (training_engine_name, training_capabilities, MODE_LABELS,
                                 BUILTIN_ADAPTER_IDS, BUILTIN_SCRATCH_ONLY_IDS, LOCAL_TRANSFORMER_TEACHERS, UPSTREAM_ADAPTER_IDS,
                                 SAM2_ADAPTER_IDS)
from models.vmamba_catalog import DENSE_IDS as VMAMBA_DENSE_IDS, HYBRID_IDS as VMAMBA_HYBRID_IDS
from core.training_progress import remaining_seconds, run_description
from core.training_time import format_hms
# 마우스 휠로 하이퍼파라미터가 실수로 바뀌는 것을 막는 위젯


from widgets.training_results import _format_metric, _metric_info_for
from widgets.training_form import TrainingForm

class TrainingWidget(TrainingForm, QWidget):
    """학습 페이지 — 실시간 모니터링 + 종합 평가 + 모델 비교"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.worker = None
        self._pack_job = None
        self._pack_error = ""
        self._run_project = None
        self._run_snapshot = None
        self._pending_result = None
        self._pending_error = None
        self._cancel_requested = False
        self._start_time = None
        self._progress_start_epoch = None
        self._progress_total_epochs = 0
        self._init_ui()

    def _on_mode_changed(self, index: int):
        """
        학습 모드 변경 → UI 표시 전환

        모드별 가시 위젯:
        ┌──────────────────────┬─────────┬──────────┬──────────┐
        │                      │ 파인튜닝 │ 이어학습 │ 커스텀   │
        ├──────────────────────┼─────────┼──────────┼──────────┤
        │ 모델 피커            │    O    │    -     │    -     │
        │ 이어학습 경로        │    -    │    O     │    -     │
        │ 학습 전략 (freeze)   │    O    │    O     │    -     │
        │ 커스텀 트랜스퍼러닝  │    -    │    -     │    O     │
        └──────────────────────┴─────────┴──────────┴──────────┘
        """
        is_anomaly = self.project is not None and self.project.task == "anomaly"
        is_dinomaly = self.model_id_combo.currentData() == "dinomaly_vits14"
        # VMamba 탐지·이상 탐지도 Dinomaly처럼 초기화 방식(ImageNet / 로컬 / 처음부터)을 직접 고른다
        own_modes = is_dinomaly or self.model_id_combo.currentData() in VMAMBA_DENSE_IDS
        mode = "custom" if is_anomaly and not own_modes else self.mode_combo.currentData()
        self.mode_group.setVisible(not is_anomaly or own_modes)
        # 모델 피커: 파인튜닝에서만
        self.efficientnet_frame.setVisible(str(mode).startswith("efficientnet") and mode != "efficientnet_resume")
        self.efficientnet_model_combo.setEnabled(mode != "efficientnet_resume")
        # 이전 모델 경로: 이어학습에서만
        self.resume_frame.setVisible(mode in {"efficientnet_resume", "efficientnet_transfer", "builtin_transfer", "builtin_resume",
                                              "upstream_resume", "upstream_transfer", "sam2_transfer", "vmamba_transfer"})
        from core.training_modes import MODE_HELP
        help_text = MODE_HELP.get(mode, "지원하지 않는 학습 모드입니다. 현재 엔진을 선택하세요.")
        if mode == "custom" and self.model_id_combo.currentData() in BUILTIN_ADAPTER_IDS:
            help_text = "선택한 모델을 무작위 초기화합니다. 가중치를 지정하면 같은 모델의 가중치에서 학습합니다."
        if self._selected_container_spec()[0] is not None:
            help_text = "Settings에서 추가한 모델의 .dvmodel 팩에 포함된 학습 코드와 가중치를 사용합니다."
            if not self._selected_container_spec()[1]:
                help_text = "선택한 추가 모델 팩이 설치되지 않았습니다. Settings에서 .dvmodel을 설치하세요."
        elif self.project is not None:
            from models.builtin_assets import builtin_asset_path, required_pretrained_asset
            asset = required_pretrained_asset(
                self.project.task, str(mode), self.model_id_combo.currentData() or "",
                efficientnet_model=self.efficientnet_model_combo.currentData() or "efficientnet_b0")
            if asset:
                try:
                    path = builtin_asset_path(asset, verify=False)
                    help_text += f"\n기본 가중치 파일 있음: {path.name} (학습 시작 시 무결성 검사)"
                except (OSError, ValueError, RuntimeError):
                    help_text += (f"\n기본 가중치 준비 필요: {asset}. "
                                  "Python 실행은 gui/prepare_model_weights.bat을 먼저 실행하세요.")
        dino3_transfer = self.model_id_combo.currentData() == "dinov3_vitb16_seg" and mode == "builtin_transfer"
        if dino3_transfer:
            help_text = "공식 ViT-B/16 .pth, model.safetensors 또는 이 분할 모델의 기존 학습 결과(.pt)를 선택하세요."
        self.mode_help.setText(help_text)
        self.hp_group.setEnabled(True)
        self.aug_group.setEnabled(mode not in {"efficientnet_resume"})
        placeholder = "중단 시 last.pt" if str(mode).endswith("_resume") else "추가 학습할 best.pt"
        self.resume_edit.setPlaceholderText(".pth, model.safetensors 또는 best.pt" if dino3_transfer else placeholder)
        # 커스텀 트랜스퍼 러닝: 커스텀에서만
        self.tl_group.setVisible(mode == "custom")
        # EfficientNet 학습 전략 (freeze 등): 파인튜닝·이어학습에서만
        self.finetune_frame.setVisible(
            mode in ("efficientnet_finetune", "efficientnet_transfer", "builtin_finetune", "builtin_transfer",
                     "upstream_finetune", "upstream_transfer")
        )
        self._update_selection_options()
        # Refresh the metric list before settings callbacks validate its value.
        self._on_patchcore_settings_changed()
        self._update_pack_controls()

    def _populate_training_modes(self, preferred=None):
        """Only offer initialization paths that belong to the selected model."""
        model_id = self.model_id_combo.currentData() or ""
        name = self.model_id_combo.currentText()
        if model_id == "dinomaly_vits14":
            choices = [("builtin_finetune", "DINOv2 기본 가중치 + 새 재구성기"),
                       ("builtin_transfer", "로컬 Dinomaly / DINOv2 가중치로 시작"),
                       ("builtin_resume", "중단한 Dinomaly 학습 재개")]
            self.mode_desc.setText("정상 이미지만 에폭 학습. 인코더는 고정하고 재구성기를 학습합니다.")
        elif model_id in VMAMBA_DENSE_IDS:
            # VMamba 탐지·이상 탐지: 학습 경로가 vmamba_* 모드만 받는다 (기본 'custom'으로 두면 검증에서 막힘).
            # CNN + VSS 혼합은 ImageNet 가중치가 없어 처음부터 또는 로컬 가중치로만 시작한다.
            keys = ("vmamba_transfer", "vmamba_scratch") if model_id in VMAMBA_HYBRID_IDS else \
                ("vmamba_finetune", "vmamba_transfer", "vmamba_scratch")
            choices = [(key, MODE_LABELS[key]) for key in keys]
            self.mode_desc.setText(f"선택 모델: {name}\n" + (
                "이상 탐지는 정상 이미지 재구성 방식으로 학습합니다." if self.project.task == "anomaly" else
                "VMamba 백본에 탐지 헤드를 연결합니다."))
        elif model_id == "dinov3_vitb16_seg":
            choices = [("builtin_transfer", "DINOv3 공식 백본 또는 Studio 체크포인트로 시작"),
                       ("builtin_scratch", f"{name} 처음부터 학습"),
                       ("builtin_resume", f"{name} 중단한 학습 재개")]
            self.mode_desc.setOpenExternalLinks(True)
            self.mode_desc.setText('Meta DINOv3 License 적용. 승인받은 '
                                   '<a href="https://github.com/facebookresearch/dinov3#pretrained-models">'
                                   'Meta ViT-B/16 백본(.pth)</a> 또는 '
                                   '<a href="https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m">'
                                   'Hugging Face model.safetensors</a>를 선택하세요.')
        elif model_id in LOCAL_TRANSFORMER_TEACHERS:
            choices = [("builtin_scratch", f"{name} 처음부터 학습"),
                       ("builtin_transfer", f"{name} 로컬 가중치로 추가 학습"),
                       ("builtin_resume", f"{name} 중단한 학습 재개")]
            if model_id == "mask2former_swin_small":
                choices.insert(0, ("builtin_finetune", f"{name} Swin-Small ImageNet 백본으로 시작"))
            self.mode_desc.setText("프로젝트 마스크로 교사를 학습합니다. 사용 권한이 있는 같은 구조의 "
                                   "Hugging Face 가중치 또는 DeepStudio 체크포인트로 시작할 수 있습니다.")
        elif model_id in BUILTIN_SCRATCH_ONLY_IDS:
            # 사전학습 가중치가 없는 모델: 고를 수 없는 '사전학습으로 시작'은 보여 주지 않는다
            choices = [("builtin_scratch", f"{name} 처음부터 학습"),
                       ("builtin_transfer", f"{name} 이전 학습 결과(.pt)로 이어서"),
                       ("builtin_resume", f"{name} 중단한 학습 재개")]
            self.mode_desc.setText(f"선택 모델: {name}\n기본 사전학습 파일은 제공하지 않습니다. 내 데이터로 학습하거나 이전 학습 결과를 불러옵니다.")
        elif model_id in BUILTIN_ADAPTER_IDS:
            source = ("WebLI" if model_id.startswith("siglip2_") else
                      "LVD-142M" if model_id.startswith(("dinov2_", "eomt_")) else "ImageNet")
            choices = [("builtin_finetune", f"{name} {source} 가중치로 시작"),
                       ("builtin_transfer", f"{name} 로컬 가중치로 시작"),
                       ("builtin_scratch", f"{name} 처음부터 학습"),
                       ("builtin_resume", f"{name} 중단한 학습 재개")]
            scope = "백본 (프로젝트 클래스용 헤드는 새로 학습)"
            self.mode_desc.setText(f"선택 모델: {name}\n사전학습 범위: {scope}")
        elif model_id.startswith("efficientnet_") or (not model_id and self.project.task == "classify"):
            choices = [(key, MODE_LABELS[key]) for key in
                       ("efficientnet_finetune", "efficientnet_transfer", "efficientnet_resume", "efficientnet_scratch")]
            self.mode_desc.setText(f"선택 모델: {name or 'EfficientNet'}\nImageNet 가중치 또는 로컬 체크포인트를 사용합니다.")
        elif model_id in UPSTREAM_ADAPTER_IDS:
            choices = [(key, MODE_LABELS[key]) for key in
                       ("upstream_finetune", "upstream_transfer", "upstream_resume", "upstream_scratch")]
            self.mode_desc.setText(f"선택 모델: {name}\n같은 native 모델 구조로 직접 학습합니다.")
        elif self._selected_container_spec()[0] is not None:
            choices = [("custom", "모델 팩에서 학습" if model_id and not model_id.startswith("patchcore") else "Custom CSP")]
            self.mode_desc.setText(f"선택 모델: {name}\n해당 모델의 구현과 가중치가 포함된 .dvmodel 모델 팩이 필요합니다.")
        elif model_id in SAM2_ADAPTER_IDS:
            choices = [(key, MODE_LABELS[key]) for key in ("sam2_finetune", "sam2_transfer")]
            self.mode_desc.setText(
                f"선택 모델: {name}\n설치본의 SAM2.1 가중치에서 prompt mask 미세조정을 수행합니다. "
                "semantic mask의 전경 클래스별 객체 마스크와 양성 점을 만들어 학습하며, 결과 .pt는 SAM2 ONNX 내보내기에 사용할 수 있습니다."
            )
        else:
            choices = [("custom", "기본 내장 모델 학습")]
            self.mode_desc.setText(f"선택 모델: {name}\n설치본의 기본 내장 실행 경로를 사용합니다.")
        if preferred and preferred not in MODE_LABELS:
            choices.append((preferred, "지원하지 않는 저장된 학습 모드 — 다시 선택하세요"))
        self.mode_combo.blockSignals(True)
        try:
            self.mode_combo.clear()
            for key, label in choices:
                self.mode_combo.addItem(label, key)
            self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(preferred)))
        finally:
            self.mode_combo.blockSignals(False)
        self.mode_combo.setEnabled((self.project.task not in {"anomaly", "obb"} or model_id == "dinomaly_vits14"
                                    or model_id in VMAMBA_DENSE_IDS) and len(choices) > 1)

    def _set_model_options(self, project):
        """Filter the shared catalog to the current task and restore model_id."""
        if not hasattr(self, "model_id_combo"):
            return
        from core.model_registry import registry_with_installed_packs
        registry, _ = registry_with_installed_packs()
        model_id = getattr(project.model, "model_id", "")
        self.model_id_combo.blockSignals(True)
        try:
            self.model_id_combo.clear()
            for spec in registry.list(project.task, surface="desktop"):
                self.model_id_combo.addItem(
                    spec.display_name, spec.model_id)
            if project.task == "detect":
                self.model_id_combo.addItem("Custom CSP", "")
            if model_id and self.model_id_combo.findData(model_id) < 0:
                self.model_id_combo.addItem(f"저장된 모델 팩 · {model_id}", model_id)
            index = self.model_id_combo.findData(model_id)
            self.model_id_combo.setCurrentIndex(max(0, index))
        finally:
            self.model_id_combo.blockSignals(False)

    def refresh_model_catalog(self):
        """Settings에서 설치한 추가 모델을 현재 프로젝트 선택 목록에 반영한다."""
        if self.project is None:
            return
        self._set_model_options(self.project)
        self._on_model_id_changed(keep_mode=True)

    def _show_model_pack_help(self):
        message = QMessageBox(self)
        message.setWindowTitle("추가 모델 팩 방법")
        message.setText(
            "<b>기본 제공 모델은 모델 팩을 설치하지 않습니다.</b><br><br>"
            ".dvmodel은 사용자가 추가하는 모델의 학습·추론 코드, 가중치, Docker 이미지와 실행 명세를 묶은 설치 파일입니다. "
            ".pt의 확장자를 바꾸어 사용할 수 없습니다.<br><br>"
            "1. 모델 팩 제작자로부터 해당 모델의 완성된 .dvmodel과 공개키 설정을 받습니다.<br>"
            "2. Settings의 '모델 추가 (.dvmodel)'에서 파일을 선택합니다.<br>"
            "3. 컨테이너 실행 환경을 확인하고 '팩 학습 / 팩 추론 / 팩 ONNX export'로 실행합니다.<br><br>"
            "기본 제공 모델을 Docker 팩으로 설치하라고 안내하지 않습니다.<br><br>"
            '<a href="https://github.com/dmjeong/DeepStudio/blob/main/docs/LIBREYOLO_MODEL_PACKS.ko.md">구성물·Windows 설치 명령·팩 개발 절차</a>'
        )
        message.exec()

    def _install_model_pack(self):
        """Import and validate one offline Docker model pack from the GUI."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "모델 팩 가져오기", "", "Deep Vision model pack (*.dvmodel)"
        )
        if not filepath:
            return
        try:
            from core.model_registry import (default_installed_model_root,
                                             registry_with_installed_packs)
            from model_runtime.pack_installer import PackInstaller
            root = default_installed_model_root()
            installed = PackInstaller(root).install(filepath)
            registry, errors = registry_with_installed_packs(root)
            if errors:
                raise ValueError("; ".join(errors))
            if self.project is not None and registry.get(installed.model_id).task == self.project.task:
                # Importing a pack makes it the explicit model selection for
                # this project.  Persist the directory so the worker cannot
                # accidentally use the legacy native training engine.
                self.project.model.model_id = installed.model_id
                self.project.model.pack_path = str(installed.path)
                ProjectManager.save(self.project)
                self._set_model_options(self.project)
                self._on_model_id_changed()
            QMessageBox.information(
                self, "모델 팩 설치 완료",
                f"{installed.model_id} {installed.pack_version} 팩을 설치했습니다.\n{installed.path}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "모델 팩 설치 실패", str(exc))

    def _on_model_id_changed(self, *_, keep_mode=False):
        """Keep the legacy mode selector consistent with a catalog adapter."""
        if self.project is None or not hasattr(self, "model_id_combo"):
            return
        model_id = self.model_id_combo.currentData() or ""
        previous = getattr(self, "_displayed_model_id", None)
        if not keep_mode:
            preserve = self.mode_combo.currentData() if previous == model_id else None
            if previous in {"efficientnet_b0", "efficientnet_b1"} and model_id in {"efficientnet_b0", "efficientnet_b1"}:
                preserve = self.mode_combo.currentData()
            self._populate_training_modes(preserve)
            if previous != model_id:
                self.resume_edit.clear()
                self.weights_edit.clear()
        self._displayed_model_id = model_id
        mask2former = model_id == "mask2former_swin_small"
        if not mask2former and self.patience_spin.value() == 0:
            # Switching models must not turn "off" into a one-epoch patience.
            self.patience_spin.setValue(self.project.training.early_stop_patience or TrainingConfig.early_stop_patience)
        self.patience_spin.setMinimum(0 if mask2former else 1)
        self.patience_spin.setSpecialValueText("0 (사용 안 함)" if mask2former else "")
        self.patience_spin.setToolTip(
            "Mask2Former는 초기에 검증 손실이 줄어도 mIoU가 한동안 같을 수 있습니다. "
            "0이면 조기 종료 없이 설정한 에폭까지 학습합니다." if mask2former else "")
        if self.project.task == "anomaly":
            # VMamba 이상 탐지는 재구성 방식만 지원한다 (PatchCore로 두면 학습 검증에서 막힘)
            method = ("dinomaly" if model_id == "dinomaly_vits14" else
                      "reconstruction" if model_id in VMAMBA_DENSE_IDS else "patchcore")
            self.anomaly_method_combo.blockSignals(True)
            self.anomaly_method_combo.setCurrentIndex(self.anomaly_method_combo.findData(method))
            self.anomaly_method_combo.blockSignals(False)
            self.anomaly_method_combo.setEnabled(model_id != "dinomaly_vits14" and model_id not in VMAMBA_DENSE_IDS)
            self.project.training.anomaly_method = method

        # The selected catalog ID is the source of truth for the worker too.
        self.project.model.model_id = model_id
        try:
            from core.model_registry import installed_model_path, registry_with_installed_packs
            registry, _ = registry_with_installed_packs()
            spec = registry.get(model_id)
            if len(spec.input_channels) == 1:
                self.project.training.in_channels = spec.input_channels[0]
            if hasattr(self, "input_size_spin") and model_id not in {"efficientnet_b0", "efficientnet_b1"}:
                self.input_size_spin.setValue(spec.input_size[0])
            if "container" in spec.runtimes and "windows_native" not in spec.runtimes:
                installed = installed_model_path(model_id)
                self.project.model.pack_path = str(installed) if installed else ""
            else:
                self.project.model.pack_path = ""
        except ValueError:
            spec = None
        if model_id in {"efficientnet_b0", "efficientnet_b1"}:
            self.efficientnet_model_combo.blockSignals(True)
            self.efficientnet_model_combo.setCurrentIndex(self.efficientnet_model_combo.findData(model_id))
            self.efficientnet_model_combo.blockSignals(False)
            self.project.training.efficientnet_model = model_id
            if not keep_mode:
                self._on_efficientnet_model_changed()
        if model_id.startswith("patchcore_") and not keep_mode:
            self.pc_backbone_combo.setCurrentIndex(self.pc_backbone_combo.findData(model_id.removeprefix("patchcore_")))
        self._on_mode_changed(self.mode_combo.currentIndex())
        self._on_patchcore_settings_changed()
        self._update_pack_controls()

    def _selected_container_spec(self):
        """Return the selected container-only model and its installed pack path."""
        if self.project is None:
            return None, None
        model_id = getattr(self.project.model, "model_id", "")
        if not model_id:
            return None, None
        try:
            from core.model_registry import registry_with_installed_packs
            registry, _ = registry_with_installed_packs()
            spec = registry.get(model_id)
        except ValueError:
            return None, None
        if "container" not in spec.runtimes or "windows_native" in spec.runtimes:
            return None, None
        pack_path = Path(getattr(self.project.model, "pack_path", "")).expanduser()
        if not pack_path.is_absolute() or pack_path.is_symlink() or not pack_path.is_dir():
            return spec, None
        return spec, pack_path.resolve()

    def _update_pack_controls(self):
        """Show Docker pack actions only for an installed container-only model."""
        controls = getattr(self, "model_pack_train_button", None)
        if controls is None:
            return
        spec, pack_path = self._selected_container_spec()
        data_root = Path(getattr(getattr(self.project, "data", None), "root", "")).expanduser()
        data_ready = (data_root.is_absolute() and data_root.is_dir()
                      and not data_root.is_symlink())
        visible = (spec is not None and pack_path is not None and data_ready
                   and self._pack_job is None)
        for name in ("model_pack_train_button", "model_pack_infer_button", "model_pack_export_button"):
            getattr(self, name).setVisible(visible)
        if visible:
            self.model_pack_train_button.setToolTip(f"{spec.display_name} 팩의 학습 작업 실행\n{pack_path}")
            self.model_pack_infer_button.setToolTip(f"{spec.display_name} 팩의 추론 작업 실행\n{pack_path}")
            self.model_pack_export_button.setToolTip(f"{spec.display_name} 팩의 ONNX export 실행\n{pack_path}")

    def _start_model_pack_operation(self, operation: str):
        """Run a container model pack from the desktop training page."""
        if operation not in {"train", "infer", "export"} or self._pack_job is not None:
            return
        if self._run_project is not None or self._pack_job is not None or (self.worker and self.worker.isRunning()):
            QMessageBox.warning(self, "작업 진행 중", "현재 작업이 끝난 뒤 모델 팩 작업을 실행하세요.")
            return
        from core.job_manager import desktop_manager
        try:
            # Fail before saving or changing the page when an inference,
            # training, or dataset job already owns the process lock.
            desktop_manager().require_idle()
        except RuntimeError as exc:
            QMessageBox.warning(self, "작업 진행 중", str(exc))
            return
        spec, pack_path = self._selected_container_spec()
        if spec is None or pack_path is None:
            QMessageBox.warning(self, "모델 팩 필요", "서명된 컨테이너 모델 팩을 먼저 설치하고 선택하세요.")
            self._update_pack_controls()
            return
        data_dir = Path(getattr(self.project.data, "root", "")).expanduser()
        if not data_dir.is_absolute() or not data_dir.is_dir() or data_dir.is_symlink():
            QMessageBox.warning(self, "데이터 경로 확인", "모델 팩 작업에 사용할 데이터 루트가 없습니다.")
            return
        data_dir = data_dir.resolve()
        project_dir = Path(getattr(self.project, "project_dir", "")).expanduser()
        if not project_dir.is_absolute() or project_dir.is_symlink() or not project_dir.is_dir():
            project_dir = data_dir
        work_dir = (project_dir.resolve() / ".deepvision-model-pack-work")
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            ProjectManager.save(self.project)
            from core.desktop_jobs import DesktopJob
            request = {
                "task": self.project.task,
                "model": asdict(self.project.model),
                "training": asdict(self.project.training),
                "data": asdict(self.project.data),
                "project_path": ProjectManager.get_active_filepath(self.project),
            }
            payload = {
                "operation": operation,
                "pack_dir": str(pack_path),
                "data_dir": str(data_dir),
                "work_dir": str(work_dir),
                "request": request,
                "cpus": max(1, min(128, os.cpu_count() or 4)),
                "memory": "8g",
            }
            self._pack_error = ""
            self._pack_job = DesktopJob("pack_" + operation, payload, self)
            self._pack_job.event.connect(self._on_pack_event)
            self._pack_job.failed.connect(self._on_pack_failed)
            self._pack_job.completed.connect(self._on_pack_completed)
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.settings_panel.setEnabled(False)
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(f"{spec.display_name} 팩 {operation} 중...")
            self.run_identity_label.setText(f"팩 작업: {operation} · {pack_path}")
            self._on_log_message(f"모델 팩 작업 시작: {operation} / {spec.model_id}")
            self._pack_job.start()
        except Exception as exc:
            self._pack_job = None
            self.settings_panel.setEnabled(True)
            self.stop_btn.setEnabled(False)
            QMessageBox.critical(self, "팩 작업 시작 오류", str(exc))

    def _on_pack_event(self, event: str, args):
        if event == "log_message":
            self._on_log_message(str(args[0] if args else ""))
        elif event == "model_pack_prepared":
            self._on_log_message(f"팩 준비 완료: {args[0] if args else {}}")
        elif event == "model_pack_result":
            self._on_log_message(f"팩 결과 수신: {args[0] if args else {}}")

    def _on_pack_failed(self, message: str):
        self._pack_error = str(message)
        self._on_log_message(f"팩 작업 실패: {message}")

    def _on_pack_completed(self, job):
        """Release the desktop job and show its opaque pack result."""
        error = self._pack_error or str(job.get("error", ""))
        status = job.get("status", "failed")
        output = job.get("output") or {}
        current = self._pack_job
        self._pack_job = None
        if current is not None:
            current.deleteLater()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.settings_panel.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if status == "completed" and not error else 0)
        self.status_label.setText("팩 작업 완료" if status == "completed" and not error else "팩 작업 실패")
        self._update_pack_controls()
        if error or status != "completed":
            QMessageBox.critical(self, "팩 작업 실패", error or "모델 팩 작업이 실패했습니다.")
        else:
            QMessageBox.information(self, "팩 작업 완료", f"{output}")

    def _training_capabilities(self):
        if self.mode_combo.currentData() not in MODE_LABELS or (self.project and self.project.task == "obb"):
            return {"layer_debug": False, "layer_debug_reason": "지원하지 않는 모델 형식입니다.",
                    "augmentation": [], "default_layer_patterns": "features.0,features.1.*,classifier.1"}
        return training_capabilities(self.project.task if self.project else "classify",
                                     self.mode_combo.currentData(), self.anomaly_method_combo.currentData(),
                                     model_id=self.model_id_combo.currentData() or "")

    def _desktop_augmentation(self, capabilities):
        """데스크톱 학습이 실제로 적용하는 증강 항목 (이 항목만 화면에서 바꿀 수 있다).

        공용 capabilities(웹 서버도 씀)는 분류에만 증강을 열어 두지만, 데스크톱 분할 학습(core/trainer.py)은
        좌우반전·회전·색상을 모두 적용한다. 그래서 분할에서는 칸이 잠긴 채 기본값(0.5 · 15° · 0.2)이
        학습에 들어가 바꿀 방법이 없었다. 회전 자체가 불량인 클래스(시프트)에서는 15°가 학습을 망친다.

            분류            좌우반전 · 회전 · 색상  (그대로)
            분할(SAM2 제외)  좌우반전 · 회전 · 색상  ← 데스크톱에서만 연다
            SAM2            없음 (자체 학습 경로)
        """
        keys = list(capabilities.get("augmentation", []))
        mode = str(self.mode_combo.currentData() or "")
        if self.project is not None and self.project.task == "segment" and mode in MODE_LABELS \
                and not mode.startswith("sam2"):
            keys = ["horizontal_flip", "rotation", "color_jitter"]
        return keys

    def _reset_unsupported_augmentation(self):
        if self.project:
            self.project.training.augmentation.vertical_flip = 0.0
            self.project.training.augmentation.mixup_alpha = 0.0
            self.unsupported_aug_reset.hide()

    def _default_debug_patterns(self):
        self.debug_patterns.setText(self._training_capabilities()["default_layer_patterns"])

    def _on_layer_debug(self, snapshot):
        from PySide6.QtWidgets import QTableWidgetItem
        from core.layer_debug_session import debug_rows
        rows = debug_rows(snapshot)
        self.debug_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.debug_table.setItem(row, column, QTableWidgetItem(value))
        self.debug_table.resizeColumnsToContents()
        self._on_log_message(
            f"레이어 관찰 기록: 에폭 {snapshot.get('epoch')}, 배치 {snapshot.get('batch')}, "
            f"{len(rows)}개 레이어. 설정한 초기 배치만 기록하며 이후에는 마지막 결과를 유지합니다.")
        self.debug_table.setToolTip(f"Run {snapshot.get('run_id', '')}, epoch {snapshot.get('epoch', '')}, batch {snapshot.get('batch', '')}. Gradient는 AMP 배율 제거 후 통계입니다.")

    def _on_efficientnet_model_changed(self, *_):
        selected = self.efficientnet_model_combo.currentData()
        if self.project and self.model_id_combo.currentData() in {"efficientnet_b0", "efficientnet_b1"}:
            if self.model_id_combo.currentData() != selected:
                self.model_id_combo.setCurrentIndex(self.model_id_combo.findData(selected))
                return
        if hasattr(self, "input_size_spin"):
            self.input_size_spin.setValue(240 if self.efficientnet_model_combo.currentData() == "efficientnet_b1" else 224)

    def _on_patchcore_settings_changed(self, *_):
        """이상 탐지 방법에 실제로 적용되는 설정만 활성화."""
        if not hasattr(self, "tl_group"):
            return
        is_anomaly = self.project is not None and self.project.task == "anomaly"
        is_dinomaly = self.model_id_combo.currentData() == "dinomaly_vits14"
        if is_anomaly and not is_dinomaly and self.anomaly_method_combo.currentData() == "dinomaly":
            self.model_id_combo.setCurrentIndex(self.model_id_combo.findData("dinomaly_vits14"))
            return
        is_pc = is_anomaly and not is_dinomaly and self.anomaly_method_combo.currentData() == "patchcore"
        resume = (not is_anomaly or is_dinomaly) and str(self.mode_combo.currentData()).endswith("_resume")
        source = self.pc_source_combo.currentData()
        self.pc_backbone_combo.setEnabled(is_pc and source != "patchcore")
        self.pc_weights_edit.setEnabled(is_pc and source != "imagenet")
        self.pc_weights_browse.setEnabled(is_pc and source != "imagenet")
        self.pc_append_check.setEnabled(is_pc and source == "patchcore")
        for control in (self.pc_source_combo, self.pc_sampling_spin, self.pc_neighbors_spin,
                        self.pc_candidates_spin, self.pc_bank_spin, self.pc_seed_spin):
            control.setEnabled(is_pc)
        for control in (self.epochs_spin, self.lr_spin, self.wd_spin, self.optimizer_combo,
                        self.scheduler_combo, self.patience_spin):
            control.setEnabled(not is_pc and not resume)
        # Built-in trainers accept an extended total epoch count on resume.
        # EfficientNet/upstream resume restore their checkpoint schedule.
        self.epochs_spin.setEnabled(not is_pc and (not resume or self.mode_combo.currentData() == "builtin_resume"))
        for control in (self.pc_aug_views_label, self.pc_aug_views_spin, self.pc_aug_info):
            control.setVisible(is_pc)
        self.pc_aug_views_spin.setEnabled(is_pc)
        views = self.pc_aug_views_spin.value()
        self.pc_aug_info.setText(
            (f"원본 1장 + 증강 {views}장으로 특징 수집. " if views else "현재 증강 꺼짐: 추가 증강 수를 1 이상으로 설정하세요. ")
            + "반전·회전이 불량에 해당하면 아래 값을 0으로 두세요. 증강도 정상으로 저장됩니다.")
        for control in (self.batch_spin, self.class_weight_combo):
            control.setEnabled(not resume)
        # SAM2는 자체 prompt 손실을 쓰므로 분할 손실·가중치 선택이 적용되지 않는다.
        sam2 = str(self.mode_combo.currentData() or "").startswith("sam2")
        self.segmentation_loss_combo.setEnabled(not resume and not sam2)
        mask2former = self.model_id_combo.currentData() == "mask2former_swin_small"
        self.hp_group.layout().setRowVisible(self.mask2former_queries_spin, mask2former and not resume)
        self.hp_group.layout().setRowVisible(self.mask2former_resume_queries, mask2former and resume)
        self.finetune_freeze_check.setEnabled(not is_dinomaly)
        self.backbone_lr_spin.setEnabled(not is_dinomaly and not resume)
        self.amp_check.setEnabled(not is_dinomaly)
        if is_dinomaly:
            self.finetune_freeze_check.setChecked(True)
            self.amp_check.setChecked(False)

        if self.project and self.project.task == "segment" and sam2:
            self.class_weight_combo.setEnabled(False)
        capabilities = self._training_capabilities()
        self.distillation_group.setVisible(self.project is not None and capabilities.get("distillation", False))
        self._update_image_settings(capabilities, resume, is_dinomaly)
        self.selection_combo.setEnabled(not is_pc and not resume)
        self._selection_changed()
        for control in (self.debug_check, self.debug_patterns, self.debug_batches, self.debug_default):
            control.setEnabled(capabilities["layer_debug"])
        self.debug_info.setText("선택한 초기 배치만 관찰한 뒤 전체 학습을 계속합니다. Gradient는 AMP 배율을 제거합니다."
                                if capabilities["layer_debug"] else capabilities["layer_debug_reason"])
        applied = self._desktop_augmentation(capabilities)
        for key, control in (("horizontal_flip", self.hflip_spin), ("rotation", self.rotation_spin),
                             ("color_jitter", self.color_jitter_spin)):
            control.setEnabled(not resume and key in applied)
        self.amp_check.setEnabled(not is_pc and not resume and self._device_manager.cuda_available)
        self.tl_group.setVisible(not is_pc and self._selected_container_spec()[0] is None and
                                 (is_anomaly or self.mode_combo.currentData() == "custom"))

    def _update_image_settings(self, capabilities, resume, is_dinomaly):
        task = self.project.task if self.project is not None else ""
        segment = task == "segment"
        native = task in {"classify", "detect"} and capabilities.get("engine") == "upstream"
        original_available = capabilities.get("original_size_training", False)
        self.original_size_check.setVisible(original_available)
        self.original_size_check.setEnabled(original_available and not resume)
        if not original_available and self.original_size_check.isChecked():
            with QSignalBlocker(self.original_size_check):
                self.original_size_check.setChecked(False)
        original = self.original_size_check.isChecked()
        if original and self.patch_check.isChecked():
            with QSignalBlocker(self.patch_check):
                self.patch_check.setChecked(False)

        patch_available = capabilities.get("patch_training", False)
        patch = patch_available and self.patch_check.isChecked() and not original
        self.patch_check.setVisible(segment or native or is_dinomaly)
        self.patch_check.setEnabled(patch_available and not original and not resume)
        if original:
            self.patch_check.setToolTip("원본 크기로 학습을 해제하면 패치 학습을 선택할 수 있습니다.")
        elif native:
            self.patch_check.setToolTip("25% 겹침 격자로 전체 영역을 자릅니다. 학습한 배율과 패치 규칙을 추론과 배포에도 적용합니다.")
        else:
            self.patch_check.setToolTip("입력 크기만큼 잘라 학습합니다. 추론은 모델에 저장한 영역 처리 방식을 따릅니다.")

        if native:
            from models.upstream_models import get_upstream_spec
            with QSignalBlocker(self.input_size_spin):
                self.input_size_spin.setValue(get_upstream_spec(self.project.model.model_id).input_size)
        self.input_size_spin.setEnabled(not original and not native and not resume)
        self.advise_btn.setVisible(segment)
        self.advise_btn.setEnabled(segment and not resume and getattr(self, "_advice_scan", None) is None)
        for control in (self.patch_scale_combo, self.patch_count_spin, self.patch_info):
            self.image_layout.setRowVisible(control, patch)
        self.patch_count_spin.setSpecialValueText("전체 패치" if native else "자동 (이미지 면적 ÷ 패치 면적)")
        self.patch_count_spin.setToolTip("0=모든 격자 패치. 양수는 원본별 고정 표본 수. 검증은 항상 모든 패치." if native
                                        else "한 epoch에 이미지마다 자르는 패치 수. 0=자동(최대 64).")
        self.patch_count_spin.setEnabled(patch and not resume and not (native and task == "classify"))
        self.patch_scale_combo.setEnabled(patch and not resume)
        coverage_available = patch and capabilities.get("small_object_coverage", False)
        self.image_layout.setRowVisible(self.small_object_coverage_check, coverage_available)
        has_patch_limit = self.patch_count_spin.value() > 0
        self.small_object_coverage_check.setEnabled(coverage_available and has_patch_limit and not resume)
        self.image_layout.setRowVisible(self.detection_foreground_check,
                                        capabilities.get("detection_foreground_supervision", False))

        native_sam = original and capabilities.get("engine") == "sam2"
        if native_sam and self.pc_crop_check.isChecked():
            with QSignalBlocker(self.pc_crop_check):
                self.pc_crop_check.setChecked(False)
        self.pc_crop_check.setEnabled(not resume and not native_sam)
        cropped = self.pc_crop_check.isChecked()
        for control in (self.pc_crop_width_spin, self.pc_crop_height_spin):
            self.image_layout.setRowVisible(control, cropped)
            control.setEnabled(cropped and not resume)
        self.image_layout.setRowVisible(self.pc_crop_info, original or cropped)
        width, height = self.pc_crop_width_spin.value(), self.pc_crop_height_spin.value()
        size = self.input_size_spin.value()
        if native_sam:
            self.pc_crop_info.setText("SAM2는 같은 크기의 원본 이미지와 마스크를 사용합니다. 모델에 필요한 여백만 가장자리에 채웁니다.")
        elif original:
            area = f"중앙 {width}×{height} px" if cropped else "이미지 전체"
            self.pc_crop_info.setText(f"{area}를 원본 해상도로 학습합니다. 메모리가 부족하면 배치 크기를 줄이세요.")
        elif cropped:
            if patch:
                self.pc_crop_info.setText(f"중앙 {width}×{height} px 안에서 패치를 만듭니다.")
            else:
                self.pc_crop_info.setText(f"중앙 {width}×{height} px를 잘라 입력 크기 {size}×{size} px에 맞춥니다.")

        if not patch:
            return
        scale = float(self.patch_scale_combo.currentData() or 1.0)
        self.patch_info.setStyleSheet("")
        if native:
            self.patch_info.setText(
                f"{size}px · 배율 {scale:g} · 겹침 25% · "
                + ("모든 패치를 합쳐 원본 한 장의 클래스 학습/판정 (배치=패치 묶음)"
                   if task == "classify" else "박스도 함께 자름 · 추론 시 원본 좌표로 합침 · 검증 mAP는 패치 단위"))
            return
        area = "원본" + (f" × {scale:.0%}" if scale != 1 else "")
        if cropped:
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
            area = f"{width}×{height} px"
        small = cropped and size > min(width, height)
        self.patch_info.setText(
            f"{area}에서 {size}px 패치로 학습 · 배율 적용 면적은 원본의 {scale * scale:.0%}"
            + (f"\n⚠ 패치가 줄인 영역보다 큽니다. 입력 크기를 {min(width, height) // 32 * 32 or 32} 이하로 줄이세요."
               if small else ""))
        self.patch_info.setStyleSheet("color: #E5A832;" if small else "")

    def _update_selection_options(self):
        if not hasattr(self, "selection_combo") or not self.project:
            return
        from core.model_selection import available_metrics, LABELS
        if self.project.task == "obb" or self.mode_combo.currentData() not in MODE_LABELS:
            self.selection_combo.clear()
            self.selection_info.setText("현재 태스크 또는 저장된 학습 모드는 지원하지 않습니다.")
            return
        engine = "dinomaly" if self.model_id_combo.currentData() == "dinomaly_vits14" else training_engine_name(self.mode_combo.currentData())
        current = self.selection_combo.currentData() or "engine_default"
        self.selection_combo.blockSignals(True)
        self.selection_combo.clear()
        for metric in available_metrics(engine, self.project.task):
            self.selection_combo.addItem(LABELS[metric], metric)
        self.selection_combo.setCurrentIndex(max(0, self.selection_combo.findData(current)))
        self.selection_combo.blockSignals(False)
        self._selection_changed()

    def _selection_changed(self, *_):
        if not hasattr(self, "selection_info") or not self.project:
            return
        if self.project.task == "obb" or self.mode_combo.currentData() not in MODE_LABELS:
            self.selection_info.setText("현재 태스크 또는 저장된 학습 모드는 지원하지 않습니다.")
            return
        from core.model_selection import selection_policy
        from types import SimpleNamespace
        if self.project.task == "anomaly" and self.anomaly_method_combo.currentData() == "patchcore":
            self.selection_info.setText("PatchCore는 메모리 뱅크 1회 구축: 에폭별 Best 비교 없음")
            return
        engine = "dinomaly" if self.model_id_combo.currentData() == "dinomaly_vits14" else training_engine_name(self.mode_combo.currentData())
        policy = selection_policy(SimpleNamespace(selection_metric=self.selection_combo.currentData() or "engine_default"),
                                  engine, self.project.task)
        self.selection_info.setText(policy.describe() + "\nBest 저장과 조기 종료에 동일하게 적용")

    def _browse_teacher(self):
        path, _ = QFileDialog.getOpenFileName(self, "교사 체크포인트", "", "PyTorch (*.pt *.pth)")
        if path:
            self.teacher_edit.setText(path)

    def _browse_patchcore_weights(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "PatchCore 전이학습 가중치 선택", "", "PyTorch 체크포인트 (*.pt *.pth *.tar)"
        )
        if filepath:
            self.pc_weights_edit.setText(filepath)

    def _browse_resume_weights(self):
        """이어학습용 이전 체크포인트 선택"""
        supports_safe_tensors = self.model_id_combo.currentData() in (LOCAL_TRANSFORMER_TEACHERS | {"siglip2_so400m_cls"})
        local_backbone = supports_safe_tensors and self.mode_combo.currentData() == "builtin_transfer"
        formats = ("모델 가중치 (*.pt *.pth *.bin *.safetensors)" if local_backbone
                   else "PyTorch 체크포인트 (*.pt *.pth *.tar)")
        if local_backbone and self.model_id_combo.currentData() == "dinov3_vitb16_seg":
            formats = "DINOv3 백본 또는 Studio 체크포인트 (*.pth *.safetensors *.pt)"
        filepath, _ = QFileDialog.getOpenFileName(self, "이전 학습 모델 선택", "", formats)
        if filepath:
            self.resume_edit.setText(filepath)



    def set_project(self, project: ProjectData):
        """프로젝트 설정 → UI에 반영"""
        if self._run_project is not None:
            raise RuntimeError("학습 결과 반영 전 프로젝트 변경 불가")
        self.project = project
        if hasattr(self, "_set_model_options"):
            self._set_model_options(project)
        self.debug_table.setRowCount(0)
        cfg = project.training
        self.debug_check.setChecked(cfg.layer_debug_enabled)
        self.debug_patterns.setText(cfg.layer_debug_patterns)
        self.debug_batches.setValue(cfg.layer_debug_batches)

        # ── 학습 모드 복원 ──
        mode = "custom" if project.task == "anomaly" and project.model.model_id != "dinomaly_vits14" else getattr(cfg, "training_mode", "builtin_finetune")
        self._populate_training_modes(mode)
        if hasattr(self, "_on_model_id_changed"):
            self._on_model_id_changed(keep_mode=True)

        self.efficientnet_model_combo.setCurrentIndex(max(0, self.efficientnet_model_combo.findData(cfg.efficientnet_model)))

        # ── 하이퍼파라미터 복원 ──
        self._update_selection_options()
        self.selection_combo.setCurrentIndex(max(0, self.selection_combo.findData(cfg.selection_metric)))
        self.epochs_spin.setValue(cfg.epochs)
        self.batch_spin.setValue(cfg.batch_size)
        self.lr_spin.setValue(cfg.learning_rate)
        self.wd_spin.setValue(cfg.weight_decay)
        self.input_size_spin.setValue(cfg.input_size)
        self.patience_spin.setValue(cfg.early_stop_patience)
        self.mask2former_queries_spin.setValue(cfg.mask2former_num_queries)

        # 옵티마이저 매핑
        opt_map = {"adamw": 0, "sgd": 1, "adam": 2}
        self.optimizer_combo.setCurrentIndex(opt_map.get(cfg.optimizer, 0))

        sch_map = {"cosine": 0, "step": 1, "none": 2}
        self.scheduler_combo.setCurrentIndex(sch_map.get(cfg.scheduler, 0))

        # 클래스 가중치 설정 복원
        cw_mode = getattr(cfg, "class_weights", "none")
        for i in range(self.class_weight_combo.count()):
            if self.class_weight_combo.itemData(i) == cw_mode:
                self.class_weight_combo.setCurrentIndex(i)
                break
        loss_index = self.segmentation_loss_combo.findData(getattr(cfg, "segmentation_loss", "ce_dice"))
        self.segmentation_loss_combo.setCurrentIndex(max(loss_index, 0))
        self.teacher_edit.setText(cfg.teacher_checkpoint)
        self.kd_alpha.setValue(cfg.distillation_alpha)
        self.kd_temperature.setValue(cfg.distillation_temperature)
        original = bool(getattr(cfg, "original_size_training", False))
        self.original_size_check.blockSignals(True)
        self.patch_check.blockSignals(True)
        try:
            self.original_size_check.setChecked(original)
            self.patch_check.setChecked(not original and bool(getattr(cfg, "patch_training", False)))
        finally:
            self.original_size_check.blockSignals(False)
            self.patch_check.blockSignals(False)
        self.patch_count_spin.setValue(int(getattr(cfg, "patches_per_image", 0)))
        self.small_object_coverage_check.setChecked(getattr(cfg, "small_object_coverage", False))
        self.detection_foreground_check.setChecked(getattr(cfg, "detection_foreground_supervision", False))
        scale_index = self.patch_scale_combo.findData(float(getattr(cfg, "patch_scale", 1.0)))
        if scale_index < 0:  # 목록에 없는 값(직접 편집한 프로젝트)도 그대로 보여 준다
            self.patch_scale_combo.addItem(f"{float(cfg.patch_scale):.0%}", float(cfg.patch_scale))
            scale_index = self.patch_scale_combo.count() - 1
        self.patch_scale_combo.setCurrentIndex(scale_index)

        # 데이터 증강 설정 복원
        aug = cfg.augmentation
        self.unsupported_aug_reset.setVisible(bool(aug.vertical_flip or aug.mixup_alpha))
        self.hflip_spin.setValue(aug.horizontal_flip)
        self.rotation_spin.setValue(aug.rotation)
        self.color_jitter_spin.setValue(aug.color_jitter)

        # 디바이스 설정 복원
        device_mode = getattr(cfg, "device", "auto")
        for i in range(self.device_combo.count()):
            if self.device_combo.itemData(i) == device_mode:
                self.device_combo.setCurrentIndex(i)
                break

        self.amp_check.setChecked(getattr(cfg, "use_amp", True))

        # 트랜스퍼 러닝 설정 복원 (커스텀 모드용)
        mcfg = project.model
        self.weights_edit.setText(getattr(mcfg, "pretrained_weights", "") or "")
        freeze_val = getattr(mcfg, "freeze_backbone", False)
        self.freeze_check.setChecked(freeze_val)        # 커스텀 모드용
        self.finetune_freeze_check.setChecked(freeze_val)     # EfficientNet 모드용
        self.backbone_lr_spin.setValue(getattr(mcfg, "backbone_lr_mult", 0.1))

        # 이어학습 경로 복원
        self.resume_edit.setText(
            (getattr(mcfg, "pretrained_weights", "") or "")
            if mode in {"efficientnet_resume", "efficientnet_transfer", "builtin_transfer", "builtin_resume",
                        "upstream_resume", "upstream_transfer", "sam2_transfer"}
            else ""
        )

        # 태스크별 UI 갱신
        self._rebuild_metric_cards(project.task)
        self.metric_chart.set_task(project.task)

        # 클래스 가중치: classify(이미지 수 기준)와 segment(픽셀 수 기준) 지원
        # (detect/anomaly는 클래스 가중치 미지원)
        weighted = project.task in ("classify", "segment")
        self.class_weight_label.setVisible(weighted)
        self.class_weight_combo.setVisible(weighted)
        self.segmentation_loss_label.setVisible(project.task == "segment")
        self.segmentation_loss_combo.setVisible(project.task == "segment")

        # ── PatchCore 설정 복원 (이상 탐지 전용) ──────────
        # anomaly 태스크일 때만 PatchCore 옵션 그룹 표시
        is_anomaly = (project.task == "anomaly")
        self.patchcore_group.setVisible(is_anomaly)

        if is_anomaly:
            # 이상 탐지 방법 복원 (patchcore / reconstruction)
            method = getattr(cfg, "anomaly_method", "patchcore")
            idx = max(0, self.anomaly_method_combo.findData("dinomaly" if project.model.model_id == "dinomaly_vits14" else method))
            self.anomaly_method_combo.setCurrentIndex(idx)

            # 코어셋 비율 · kNN 이웃 수 복원
            self.pc_sampling_spin.setValue(
                getattr(cfg, "patchcore_sampling_ratio", 0.01)
            )
            self.pc_neighbors_spin.setValue(
                getattr(cfg, "patchcore_n_neighbors", 9)
            )
            for control, value in (
                (self.pc_backbone_combo, cfg.patchcore_backbone),
                (self.pc_source_combo, cfg.patchcore_weight_source),
            ):
                control.setCurrentIndex(max(0, control.findData(value)))
            self.pc_weights_edit.setText(cfg.patchcore_weights)
            self.pc_append_check.setChecked(cfg.patchcore_append)
            self.pc_candidates_spin.setValue(cfg.patchcore_max_candidates)
            self.pc_bank_spin.setValue(cfg.patchcore_max_memory_bank)
            self.pc_seed_spin.setValue(cfg.patchcore_seed)
            self.pc_aug_views_spin.setValue(getattr(cfg, "patchcore_augmentation_views", 0))

        self.pc_crop_check.setChecked(cfg.patchcore_crop_enabled)
        self.pc_crop_width_spin.setValue(cfg.patchcore_crop_width)
        self.pc_crop_height_spin.setValue(cfg.patchcore_crop_height)

        self._on_patchcore_settings_changed()

        self.efficientnet_no_decay_check.setChecked(cfg.efficientnet_no_decay)

        # 기존 학습 기록이 있으면 비교 테이블 갱신
        self.compare_widget.update_comparison(project)
        self.loss_chart.clear()
        self.metric_chart.clear()
        self.lr_chart.clear()
        self.cm_chart.clear()
        self.eval_widget.clear()
        self.log_text.clear()
        self.progress_bar.setValue(0)
        self.status_label.setText("대기 중")
        self.eta_label.setText("ETA: —")
        self.best_selection_label.setText("Best 선정 결과: 대기")
        self._start_time = None
        self._progress_start_epoch = None
        self._progress_total_epochs = 0
        self.progress_bar.setRange(0, 100)
        self.run_identity_label.setText("선택된 학습 결과 없음")
        if project.task == "detect":
            latest = next((run for run in reversed(project.runs) if run.status == "completed" and run.best_epoch > 0),
                          None)
            if latest:
                self.run_identity_label.setText(run_description(latest))
                self._display_finished_run(project, latest)

    def collect_config(self):
        """저장과 클래스 변경에서 호출하는 공개 설정 동기화 진입점."""
        self._sync_config()

    def _browse_weights(self):
        """사전학습 가중치 파일 선택"""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "가중치 파일 선택", "",
            "PyTorch 체크포인트 (*.pt *.pth *.tar)"
        )
        if filepath:
            self.weights_edit.setText(filepath)

    def _sync_config(self):
        """UI → 프로젝트 설정 동기화"""
        if self.project is None:
            return

        cfg = self.project.training
        cfg.epochs = self.epochs_spin.value()
        cfg.batch_size = self.batch_spin.value()
        cfg.learning_rate = self.lr_spin.value()
        cfg.weight_decay = self.wd_spin.value()
        cfg.input_size = self.input_size_spin.value()
        cfg.early_stop_patience = self.patience_spin.value()
        cfg.mask2former_num_queries = self.mask2former_queries_spin.value()
        cfg.selection_metric = self.selection_combo.currentData() or "engine_default"

        opt_map = {0: "adamw", 1: "sgd", 2: "adam"}
        cfg.optimizer = opt_map.get(self.optimizer_combo.currentIndex(), "adamw")

        sch_map = {0: "cosine", 1: "step", 2: "none"}
        cfg.scheduler = sch_map.get(self.scheduler_combo.currentIndex(), "cosine")

        # ── 학습 모드 ──
        own_modes = self.model_id_combo.currentData() == "dinomaly_vits14" or self.model_id_combo.currentData() in VMAMBA_DENSE_IDS
        cfg.training_mode = "custom" if self.project.task == "anomaly" and not own_modes else self.mode_combo.currentData()
        cfg.efficientnet_model = self.efficientnet_model_combo.currentData() or "efficientnet_b0"
        cfg.efficientnet_no_decay = self.efficientnet_no_decay_check.isChecked()
        capabilities = self._training_capabilities()
        cfg.layer_debug_enabled = self.debug_check.isChecked() and capabilities["layer_debug"]
        cfg.layer_debug_patterns = self.debug_patterns.text().strip()
        cfg.layer_debug_batches = self.debug_batches.value()

        # 트랜스퍼 러닝 설정 (모드에 따라 다른 소스)
        mcfg = self.project.model
        selected_model = self.model_id_combo.currentData() if hasattr(self, "model_id_combo") else None
        if selected_model:
            mcfg.model_id = selected_model
            if str(selected_model).startswith("sam2_hiera_"):
                from models.builtin_assets import builtin_asset_path
                try:
                    mcfg.pretrained_weights = str(builtin_asset_path(selected_model))
                except (FileNotFoundError, RuntimeError):
                    # 설치본에 없으면 설정 저장은 계속하고, 학습 시작 전 확인에서 받는 방법을 안내한다
                    mcfg.pretrained_weights = ""
        if mcfg.model_id not in {"efficientnet_b0", "efficientnet_b1"} and cfg.training_mode.startswith("efficientnet"):
            cfg.training_mode = "custom"
        if cfg.training_mode in {"efficientnet_resume", "efficientnet_transfer", "builtin_transfer", "builtin_resume",
                                 "upstream_resume", "upstream_transfer", "sam2_transfer", "vmamba_transfer"}:
            # 이어학습: resume_edit → pretrained_weights
            mcfg.pretrained_weights = self.resume_edit.text().strip()
        elif cfg.training_mode == "custom" and not str(mcfg.model_id).startswith("sam2_hiera_"):
            # 커스텀: weights_edit → pretrained_weights
            mcfg.pretrained_weights = self.weights_edit.text().strip()
        elif cfg.training_mode in {"efficientnet_finetune", "builtin_finetune", "efficientnet_scratch", "builtin_scratch",
                                   "upstream_finetune", "upstream_scratch", "sam2_finetune"}:
            # 파인튜닝: 프리트레인드 모델이 소스이므로 경로 불필요
            mcfg.pretrained_weights = ""

        # freeze_backbone: 모드에 따라 다른 체크박스에서 읽기
        # ┌──────────────────────┬──────────────────────────────┐
        # │ custom 모드          │ freeze_check (커스텀 TL)      │
        # └──────────────────────┴──────────────────────────────┘
        if cfg.training_mode in {"efficientnet_scratch", "builtin_scratch", "upstream_scratch"}:
            # Freezing random features is never a useful scratch-training mode.
            mcfg.freeze_backbone = False
        elif cfg.training_mode in ("sam2_finetune", "sam2_transfer"):
            # SAM2 native worker deliberately freezes its Hiera image encoder.
            mcfg.freeze_backbone = True
        elif cfg.training_mode in ("efficientnet_finetune", "efficientnet_transfer", "builtin_finetune", "builtin_transfer",
                                   "upstream_finetune", "upstream_transfer"):
            mcfg.freeze_backbone = self.finetune_freeze_check.isChecked()
        else:
            mcfg.freeze_backbone = self.freeze_check.isChecked()
        mcfg.backbone_lr_mult = self.backbone_lr_spin.value()

        # 디바이스 설정
        cfg.device = self.device_combo.currentData()
        cfg.use_amp = self.amp_check.isChecked()

        # 증강 설정
        cfg.class_weights = (self.class_weight_combo.currentData()
                             if self.project.task in ("classify", "segment") else "none")
        cfg.segmentation_loss = self.segmentation_loss_combo.currentData() or "ce_dice"
        cfg.teacher_checkpoint = (self.teacher_edit.text().strip()
                                  if capabilities.get("distillation") else "")
        cfg.distillation_alpha = self.kd_alpha.value()
        cfg.distillation_temperature = self.kd_temperature.value()
        native = self.project.task in {"classify", "detect"} and capabilities.get("engine") == "upstream"
        cfg.original_size_training = (capabilities.get("original_size_training", False)
                                      and self.original_size_check.isChecked())
        cfg.patch_training = (capabilities.get("patch_training", False)
                              and self.patch_check.isChecked() and not cfg.original_size_training)
        cfg.patches_per_image = 0 if native and self.project.task == "classify" else self.patch_count_spin.value()
        cfg.patch_scale = float(self.patch_scale_combo.currentData() or 1.0)
        cfg.small_object_coverage = bool(capabilities.get("small_object_coverage", False)
                                         and cfg.patch_training and cfg.patches_per_image
                                         and self.small_object_coverage_check.isChecked())
        cfg.detection_foreground_supervision = bool(capabilities.get("detection_foreground_supervision", False)
                                                    and self.detection_foreground_check.isChecked())
        cfg.augmentation.horizontal_flip = self.hflip_spin.value()
        cfg.augmentation.rotation = self.rotation_spin.value()
        cfg.augmentation.color_jitter = self.color_jitter_spin.value()

        # ── PatchCore 설정 동기화 (이상 탐지 전용) ──────
        if self.project and self.project.task == "anomaly":
            cfg.anomaly_method = "dinomaly" if mcfg.model_id == "dinomaly_vits14" else self.anomaly_method_combo.currentData()
            cfg.patchcore_sampling_ratio = self.pc_sampling_spin.value()
            cfg.patchcore_n_neighbors = self.pc_neighbors_spin.value()
            cfg.patchcore_backbone = self.pc_backbone_combo.currentData()
            cfg.patchcore_weight_source = self.pc_source_combo.currentData()
            cfg.patchcore_weights = self.pc_weights_edit.text().strip()
            cfg.patchcore_append = (
                cfg.patchcore_weight_source == "patchcore" and self.pc_append_check.isChecked()
            )
            cfg.patchcore_max_candidates = self.pc_candidates_spin.value()
            cfg.patchcore_max_memory_bank = self.pc_bank_spin.value()
            cfg.patchcore_seed = self.pc_seed_spin.value()
            cfg.patchcore_augmentation_views = self.pc_aug_views_spin.value()

        cfg.patchcore_crop_enabled = self.pc_crop_check.isChecked()
        cfg.patchcore_crop_width = self.pc_crop_width_spin.value()
        cfg.patchcore_crop_height = self.pc_crop_height_spin.value()

    # ── 데이터에 맞게 자동 설정 ─────────────────────
    def _known_dataset_index(self):
        """데이터셋 화면이 이미 스캔한 결과(같은 프로젝트일 때). 없으면 None."""
        page = getattr(self.window(), "dataset_page", None)
        if page is None or getattr(page, "project", None) is not self.project:
            return None
        return getattr(page, "_dataset_index", None)

    def _open_advisor(self):
        if self.project is None or self.project.task != "segment":
            return
        self._sync_config()
        index = self._known_dataset_index()
        if index is not None:
            self._show_advice(index)
            return
        from widgets.training_advice_dialog import AdviceScan
        self._advice_scan = AdviceScan(self.project, self)
        self._advice_scan.done.connect(self._advice_scanned)
        self.advise_btn.setEnabled(False)
        self.advise_btn.setText("데이터 분석 중…")
        self._advice_scan.start()

    def _advice_scanned(self, index, error):
        scan, self._advice_scan = self._advice_scan, None
        if scan is not None:
            scan.wait()
            scan.deleteLater()
        self.advise_btn.setText("데이터에 맞게 자동 설정…")
        self._on_patchcore_settings_changed()
        if error:
            QMessageBox.warning(self, "자동 설정", f"데이터를 분석하지 못했습니다: {error}")
            return
        self._show_advice(index)

    def _combo_labels(self):
        """추천 창에 보일 이름. 학습 방식 콤보 이름은 지금 모델 이름을 달고 있어('DeepLab V3+ … ImageNet 가중치로
        시작') 모델을 바꾸는 추천에서 틀린 이름이 되므로, 기본 모델 방식은 모델 없는 이름을 쓴다."""
        def labels(combo):
            return {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
        modes = {**labels(self.mode_combo), "builtin_finetune": "사전학습 가중치로 시작",
                 "builtin_transfer": "로컬 가중치로 시작", "builtin_scratch": "처음부터 학습"}
        return {"model_id": {"": "Custom CSP", **labels(self.model_id_combo)}, "training_mode": modes,
                "segmentation_loss": labels(self.segmentation_loss_combo),
                "class_weights": labels(self.class_weight_combo)}

    def _show_advice(self, index):
        from core.training_advisor import advise
        from widgets.training_advice_dialog import TrainingAdviceDialog
        advice = advise(self.project, index)
        if not advice["ok"]:
            QMessageBox.information(self, "자동 설정", advice["message"])
            return False
        dialog = TrainingAdviceDialog(advice, self._combo_labels(), self)
        if not dialog.exec():  # 닫기 = 0, 적용 = 1
            return False
        self._apply_advice(dialog.selected_settings())
        return True

    def _apply_advice(self, settings):
        """추천 값을 화면 컨트롤에 넣는다 (모델 → 학습 방식 순서: 방식 목록이 모델에 따라 바뀐다)."""
        def choose(combo, value):
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        if "model_id" in settings:
            choose(self.model_id_combo, settings["model_id"])
        if "training_mode" in settings:
            choose(self.mode_combo, settings["training_mode"])
        if "input_size" in settings:
            self.input_size_spin.setValue(int(settings["input_size"]))
        if "patch_training" in settings:
            if settings["patch_training"]:
                self.original_size_check.setChecked(False)
            self.patch_check.setChecked(bool(settings["patch_training"]))
        if "patch_scale" in settings:
            choose(self.patch_scale_combo, float(settings["patch_scale"]))
        if "segmentation_loss" in settings:
            choose(self.segmentation_loss_combo, settings["segmentation_loss"])
        if "class_weights" in settings:
            choose(self.class_weight_combo, settings["class_weights"])
        self._on_patchcore_settings_changed()
        self._sync_config()
        if settings:
            self.status_label.setText(f"자동 설정 적용: {len(settings)}개 항목")

    def _thin_defects_ok(self):
        """지금 설정에서 사라지는 가는 결함이 있으면 묻는다. 데이터셋 스캔 결과가 없으면 묻지 않는다."""
        index = self._known_dataset_index()
        if not index:
            return True
        from core.dataset_regions import training_resolution_label
        from core.training_advisor import thin_risk
        risk = thin_risk(self.project, index)
        if not risk["lost"]:
            return True
        box = QMessageBox(QMessageBox.Icon.Warning, "가는 결함이 학습에서 사라집니다",
                          f"라벨된 결함 {risk['regions']}개 중 {risk['lost']}개가 지금 학습 해상도"
                          f"({training_resolution_label(self.project)})에서 1px보다 가늘어집니다.\n"
                          f"가는 쪽 결함 굵기는 원본에서 {risk['thin_px']:.1f}px입니다. 이대로 학습하면 이런 결함"
                          "(미세 크랙 등)은 거의 검출되지 않습니다.", parent=self)
        advise_button = box.addButton("자동 설정 보기", QMessageBox.ButtonRole.ActionRole)
        keep_button = box.addButton("그대로 학습", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("취소", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is advise_button:
            self._show_advice(index)  # 적용 후 사용자가 다시 '학습 시작'을 누른다
            return False
        return box.clickedButton() is keep_button

    def _background_slot_ok(self):
        """분할 0번이 배경이 아니면 학습 전에 묻는다. 이대로 학습하면 칠하지 않은 픽셀(배경)이 0번 이름으로 학습되고
        0번 클래스 자체는 한 번도 학습되지 않는다 (추론에서 배경 전체가 그 이름으로 보인다)."""
        from core.class_management import ClassManager
        if not ClassManager.needs_background(self.project):
            return True
        first = self.project.data.class_names[0]
        box = QMessageBox(QMessageBox.Icon.Warning, "0번 클래스가 배경이 아닙니다",
                          f"분할에서 0번은 '칠하지 않은 픽셀 = 배경'입니다. 지금 0번은 '{first}'입니다.\n\n"
                          f"이대로 학습하면 배경 전체가 '{first}'(으)로 학습되고, 실제 '{first}' 결함은 학습되지 않습니다.\n\n"
                          "'배경 추가'를 누르면 0번에 background를 넣고 그려 둔 정답 번호를 한 칸씩 올립니다(원본 백업). "
                          "끝나면 학습 시작을 다시 누르세요.", parent=self)
        dataset_page = getattr(self.window(), "dataset_page", None)
        fix_button = (box.addButton("배경 추가", QMessageBox.ButtonRole.ActionRole)
                      if hasattr(dataset_page, "_insert_background") else None)
        keep_button = box.addButton("그대로 학습", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("취소", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(fix_button or keep_button)
        box.exec()
        if fix_button is not None and box.clickedButton() is fix_button:
            dataset_page._insert_background()  # 데이터셋 화면의 확인·진행 표시를 그대로 쓴다 (비동기)
            return False
        return box.clickedButton() is keep_button

    def _start_training(self):
        """
        학습 시작 — 선택된 모드에 따라 적절한 워커 생성

        ┌──────────────────────────────────────────────────────────┐
        │ anomaly + patchcore  → PatchCoreWorker (메모리 뱅크)     │
        │ custom               → TrainWorker (기존)                │
        └──────────────────────────────────────────────────────────┘
        """
        if self._run_project is not None or (self.worker and self.worker.isRunning()):
            return
        from core.job_manager import desktop_manager
        try:
            desktop_manager().require_idle()
        except RuntimeError as exc:
            QMessageBox.warning(self, "작업 진행 중", str(exc))
            return
        dataset_page = getattr(self.window(), "dataset_page", None)
        class_worker = getattr(dataset_page, "_class_worker", None)
        if class_worker is not None:
            QMessageBox.warning(self, "데이터 변경 중", "데이터 변경 완료 후 학습 시작 가능")
            return
        if self.project is None:
            QMessageBox.warning(self, "알림", "프로젝트를 먼저 열어 주세요.")
            return

        if not self.project.data.root:
            QMessageBox.warning(self, "알림", "데이터 경로를 먼저 설정해 주세요.")
            return

        # UI → 설정 동기화
        self._sync_config()

        try:
            from core.training_modes import validate_training_options
            validate_training_options(self.project)
        except ValueError as error:
            QMessageBox.warning(self, "학습 설정 확인", str(error))
            return

        # 사전학습 가중치가 설치본에 없으면 학습을 시작한 뒤가 아니라 지금 알리고 받는 방법을 안내한다
        cfg = self.project.training
        from models.builtin_assets import builtin_asset_path, required_pretrained_asset, missing_asset_help
        asset = required_pretrained_asset(
            self.project.task, cfg.training_mode,
            cfg.efficientnet_model if cfg.training_mode.startswith("efficientnet") else getattr(self.project.model, "model_id", ""),
            efficientnet_model=cfg.efficientnet_model, anomaly_method=cfg.anomaly_method,
            patchcore_source=cfg.patchcore_weight_source, patchcore_backbone=cfg.patchcore_backbone)
        if asset:
            try:
                # 손상·다른 파일도 지금 거른다 (해시는 파일마다 한 번만 계산)
                builtin_asset_path(asset)
            except (RuntimeError, ValueError, OSError) as exc:
                if not isinstance(exc, FileNotFoundError):
                    QMessageBox.warning(self, "사전학습 가중치 확인 실패", f"{exc}\n\n{missing_asset_help(asset)}")
                    return
                # 받는 주소·넣는 곳을 알리고 그 자리에서 가져오게 한다. 가져오면 그대로 학습을 시작한다.
                from widgets.pretrained_weights import offer_weight_import
                if not offer_weight_import(self, asset):
                    return
        # 0번이 배경이 아니면(배경 없이 만든 프로젝트) 시작 전에 고칠 수 있게 묻는다
        if self.project.task == "segment" and not self._background_slot_ok():
            return
        # 가는 결함이 학습 해상도에서 1px보다 가늘어지면(사라지면) 시작 전에 알린다
        if self.project.task == "segment" and not self._thin_defects_ok():
            return

        # ── 모드별 유효성 검사 ──
        mode = self.project.training.training_mode
        is_anomaly = self.project.task == "anomaly"
        is_patchcore = is_anomaly and self.project.training.anomaly_method == "patchcore"
        model_id = getattr(self.project.model, "model_id", "")
        if model_id:
            from core.model_registry import registry_with_installed_packs
            try:
                registry, _ = registry_with_installed_packs()
                spec = registry.get(model_id)
            except ValueError:
                spec = None
            if spec is not None and "container" in spec.runtimes and "windows_native" not in spec.runtimes:
                QMessageBox.warning(
                    self, "모델 팩 필요",
                    f"{spec.display_name}은 설치된 Docker 모델 팩 worker에서 학습해야 합니다.\n"
                    "모델 관리에서 .dvmodel 팩을 설치한 뒤 팩 작업으로 실행하세요."
                )
                return
        if is_patchcore and self.project.training.patchcore_weight_source != "imagenet":
            path = self.project.training.patchcore_weights
            if not path or not os.path.isfile(path):
                QMessageBox.warning(self, "가중치 파일 확인", f"전이학습 가중치 파일이 없습니다:\n{path}")
                return
        if not is_anomaly and mode in {"efficientnet_resume", "efficientnet_transfer", "builtin_transfer", "builtin_resume",
                                       "upstream_resume", "upstream_transfer", "sam2_transfer"}:
            resume_path = self.project.model.pretrained_weights
            if not resume_path:
                QMessageBox.warning(
                    self, "알림",
                    "추가 학습 또는 중단 재개에 사용할 가중치(.pt) 선택 필요"
                )
                return
            if not os.path.isfile(resume_path):
                QMessageBox.warning(
                    self, "알림",
                    f"이전 모델 파일 없음:\n{resume_path}"
                )
                return

        if self.project.task == "obb":
            QMessageBox.warning(self, "OBB 학습", "OBB 학습 엔진은 제공하지 않습니다")
            return

        if mode.startswith("efficientnet") and self.project.task != "classify":
            QMessageBox.warning(self, "EfficientNet 학습", "EfficientNet은 분류 태스크만 지원")
            return

        # Prepare persistence before clearing results or disabling Start.
        # A read-only project or snapshot error must leave the page usable.
        try:
            from webapp.storage import digest
            ProjectManager.save(self.project)
            run_file_digest = digest(ProjectManager.get_active_filepath(self.project))
            run_snapshot = copy.deepcopy(self.project)
            run_config = {"task": self.project.task, "training": asdict(self.project.training),
                          "model": asdict(self.project.model), "data": asdict(self.project.data)}
            device = self._device_manager.get_device(self.device_combo.currentData())
            device_label = self._device_manager.get_device_label(device)
        except Exception as exc:
            QMessageBox.critical(self, "학습 시작 오류", f"학습 준비 실패:\n{exc}")
            return

        # 차트 + 메트릭 카드 초기화
        self._rebuild_metric_cards(self.project.task)
        self.metric_chart.metric_labels = _metric_info_for(self.project).get("labels", {})
        # ┌──────────────────────────────────────────────────┐
        # │ 이전 학습 결과가 남아 있으면 혼동을 줄 수 있으므로 │
        # │ 차트·카드·로그·프로그레스를 모두 초기 상태로 리셋  │
        # └──────────────────────────────────────────────────┘
        self.loss_chart.clear()
        self.metric_chart.clear()
        self.lr_chart.clear()
        self.cm_chart.clear()
        self.eval_widget.clear()
        self.log_text.clear()
        self.progress_bar.setValue(0)
        self.best_selection_label.setText("Best 선정 결과: 대기")

        # 메트릭 카드 값 초기화 (Best Accuracy, Best Epoch, Loss 등)
        for val_label in self.metric_cards.values():
            val_label.setText("—")
            val_label.setStyleSheet("")  # 초록색 강조 제거

        # 버튼 상태 변경
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.settings_panel.setEnabled(False)

        # 모드 표시
        mode_labels = {
            "efficientnet_finetune": "EfficientNet 사전학습",
            "efficientnet_transfer": "EfficientNet 추가 학습",
            "efficientnet_resume": "EfficientNet 학습 재개",
            "efficientnet_scratch": "EfficientNet 처음부터 학습",
            "builtin_finetune": f"{self.model_id_combo.currentText()} 사전학습",
            "builtin_transfer": f"{self.model_id_combo.currentText()} 추가 학습",
            "builtin_scratch": f"{self.model_id_combo.currentText()} 처음부터 학습",
            "upstream_finetune": f"{self.model_id_combo.currentText()} 사전학습",
            "upstream_transfer": f"{self.model_id_combo.currentText()} 추가 학습",
            "upstream_resume": f"{self.model_id_combo.currentText()} 학습 재개",
            "upstream_scratch": f"{self.model_id_combo.currentText()} 처음부터 학습",
            "custom": "커스텀",
        }
        mode_label = mode_labels.get(mode, "학습")
        if is_patchcore:
            mode_label = "PatchCore 전이학습"
        self.status_label.setText(
            f"{mode_label} 중... ({device_label})"
        )
        self._start_time = None
        self._progress_start_epoch = None
        self._progress_total_epochs = 0
        self.progress_bar.setRange(0, 0)
        self.eta_label.setText("ETA: 준비 중")
        self.run_identity_label.setText("현재 작업: 모델 준비 중")

        # Loss 차트 탭으로 이동
        if self.project.training.layer_debug_enabled:
            self.chart_tabs.setCurrentWidget(self.debug_table)
            self._on_log_message(
                f"레이어 관찰 대기: 학습 시작 후 첫 {self.project.training.layer_debug_batches}개 배치를 기록합니다.")
        else:
            self.chart_tabs.setCurrentIndex(0)
        self.debug_table.setRowCount(0)

        # ── 모드에 따라 워커 생성 ──────────────────────
        # PatchCore는 일반 학습과 완전히 다른 파이프라인이므로
        # anomaly + patchcore 조합일 때 전용 워커를 사용
        self._run_file_digest = run_file_digest
        self._run_project = self.project
        self._run_snapshot = run_snapshot
        self._initial_run_count = len(self._run_snapshot.runs)
        self._run_config = run_config
        self._pending_result = None
        self._pending_error = None
        self._cancel_requested = False
        try:
            if is_patchcore:
                self.worker = PatchCoreWorker(self._run_snapshot)
            else:
                self.worker = TrainWorker(self._run_snapshot)
        except Exception as exc:
            self._pending_error = str(exc)
            self._on_worker_finished()
            return

        # 시그널 연결 (모든 워커가 동일한 인터페이스 사용)
        self.worker.signals.epoch_finished.connect(self._on_epoch_finished)
        self.worker.signals.best_epoch_updated.connect(self._on_best_epoch_updated)
        self.worker.signals.batch_finished.connect(self._on_batch_finished)
        self.worker.signals.lr_updated.connect(self._on_lr_updated)
        self.worker.signals.eval_finished.connect(self._on_eval_finished)
        self.worker.signals.layer_debug.connect(self._on_layer_debug)
        self.worker.signals.training_finished.connect(self._on_training_finished)
        self.worker.signals.training_error.connect(self._on_training_error)
        self.worker.signals.log_message.connect(self._on_log_message)
        self.worker.signals.progress_updated.connect(self._on_progress)
        self.worker.signals.early_stopped.connect(self._on_early_stop)
        self.worker.finished.connect(self._on_worker_finished)
        try:
            self.worker.start()
        except Exception as exc:
            self._pending_error = str(exc)
            self._on_worker_finished()

    def _stop_training(self):
        """학습 중지"""
        if self._pack_job is not None:
            self._pack_job.stop()
            self.status_label.setText("팩 작업 중지 요청 중...")
            self.stop_btn.setEnabled(False)
            return
        if self.worker:
            self._cancel_requested = True
            self.worker.stop()
            self.status_label.setText("중지 요청 중...")
            self.stop_btn.setEnabled(False)

    # ── 시그널 핸들러 ─────────────────────────────

    def _on_epoch_finished(self, epoch, train_loss, val_loss, metrics):
        """각 에폭의 손실과 메트릭 추이를 차트에 기록."""
        metrics = dict(metrics or {})
        # Loss 차트
        self.loss_chart.update_chart(epoch, train_loss, val_loss)

        # Metric 차트
        project = self._run_snapshot or self.project
        self.metric_chart.update_metrics(epoch, display_metrics(metrics, project.task) if project and
                                         project.task == "detect" else metrics)
        show_timing = getattr(self, "_show_epoch_timing", None)
        if callable(show_timing):
            show_timing(metrics)

    def _show_epoch_timing(self, values):
        """All native trainers publish these two values with epoch_finished."""
        for key, card in (("epoch_time_sec", "최근 에폭 시간"),
                          ("elapsed_time_sec", "누적 시간")):
            value = values.get(key) if isinstance(values, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                label = self.metric_cards.get(card)
                if label is not None:
                    label.setText(format_hms(value))

    def _render_best_metrics(self, epoch, values, project=None):
        project = project or self._run_snapshot or self.project
        task = project.task if project else "classify"
        values = display_metrics(values, task)
        timing = {key: self.metric_cards[key].text() for key in ("최근 에폭 시간", "누적 시간")
                  if key in self.metric_cards}
        self._rebuild_metric_cards(task, project=project, metrics=values)
        self._best_display_metrics, self._best_display_epoch = values, epoch
        self.metric_cards["Best Epoch"].setText(str(epoch) if epoch else "N/A")
        for key, name in self._metric_card_keys.items():
            value = values[key]
            count = task == "detect" and key.startswith("detection_")
            self.metric_cards[name].setText(str(int(value)) if count and value is not None else _format_metric(value))
        for key, value in timing.items():
            self.metric_cards[key].setText(value)
        if hasattr(self, "best_selection_label"):
            self.best_selection_label.setText(f"Best epoch {epoch} — 저장된 체크포인트 지표")

    def _on_best_epoch_updated(self, epoch, train_loss, val_loss, metrics):
        """Only a checkpoint-save event replaces the displayed best metrics."""
        values = {**(metrics or {}), "train_loss": train_loss, "val_loss": val_loss}
        self._render_best_metrics(epoch, values)
        project = self._run_snapshot or self.project
        results = {"task": project.task if project else "classify"}
        if project and project.task == "detect":
            details = values.get("detection_evaluation") or {}
            if not details and str(project.training.training_mode).startswith("upstream_"):
                details = {"unit": "patch" if project.training.patch_training else "image", "protocol": "coco"}
            results.update(detection_evaluation=details, per_class=values.get("detection_per_class") or [])
        self.eval_widget.update_results(results, metrics=self._best_display_metrics)

    def _on_batch_finished(self, epoch, batch_idx, total_batches, loss):
        """배치 완료"""
        total_epochs = self._progress_total_epochs
        if total_epochs <= 0 or total_batches <= 0:
            return
        completed = epoch - 1 + min(1, max(0, batch_idx / total_batches))
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(min(99, max(0, int(completed / total_epochs * 100))))
        if not self._cancel_requested:
            self.status_label.setText(f"Epoch {epoch}/{total_epochs} | Batch {batch_idx}/{total_batches}")

    def _on_lr_updated(self, epoch, lr):
        """Learning Rate 업데이트 → LR 차트 갱신"""
        self.lr_chart.update_lr(epoch, lr)

    def _on_eval_finished(self, eval_results):
        """
        종합 평가 완료 → 혼동 행렬 + 평가 테이블 업데이트

        학습 완료 후 호출되어 상세 지표를 표시
        """
        # 혼동 행렬 표시 (Classification / Anomaly)
        if "confusion_matrix" in eval_results:
            cm = eval_results["confusion_matrix"]
            if isinstance(cm, list):
                cm = np.array(cm)

            task = eval_results.get("task", "classify")
            if task == "classify":
                class_names = (
                    (self._run_snapshot or self.project).data.class_names if self.project else None
                )
            elif task == "anomaly":
                class_names = ["Normal", "Anomaly"]
            else:
                class_names = None

            if class_names:
                self.cm_chart.update_matrix(cm, class_names)

        # 평가 결과 테이블
        values = {**display_metrics(eval_results, eval_results.get("task")),
                  **getattr(self, "_best_display_metrics", {})}
        epoch = getattr(self, "_best_display_epoch", None)
        if epoch is not None:
            self._render_best_metrics(epoch, values)
        self.eval_widget.update_results(eval_results, metrics=values)

        # Confusion Matrix 탭으로 전환
        if "confusion_matrix" in eval_results:
            self.chart_tabs.setCurrentIndex(3)  # CM 탭

    def _on_progress(self, current_epoch, total_epochs):
        """진행률 업데이트"""
        now = time.monotonic()
        if self._progress_start_epoch is None:
            self._progress_start_epoch = current_epoch
            self._start_time = now
        self._progress_total_epochs = total_epochs
        self.progress_bar.setRange(0, 100)
        pct = int(current_epoch / max(total_epochs, 1) * 100)
        self.progress_bar.setValue(min(99, max(0, pct)))

        # ETA 계산
        remaining = remaining_seconds(now - self._start_time, current_epoch,
                                      total_epochs, self._progress_start_epoch)
        if remaining is not None:
            mins, secs = divmod(int(remaining), 60)
            self.eta_label.setText(f"ETA: {mins}m {secs}s")

        else:
            self.eta_label.setText("ETA: 첫 에폭 측정 중")
        if not self._cancel_requested:
            self.status_label.setText("최종 평가 및 저장 중" if current_epoch >= total_epochs
                                      else f"Epoch {current_epoch}/{total_epochs}")

    def _on_training_finished(self, best_metric, best_epoch, ckpt_path):
        """결과는 보관하고 실제 QThread 종료 후 프로젝트에 반영."""
        self._pending_result = (best_metric, best_epoch, ckpt_path)

    def _on_training_error(self, error_msg):
        self._pending_error = error_msg
        self.log_text.append(f"\n{error_msg}")

    def _on_worker_finished(self):
        """성공, 실패, 취소 모두 동일한 경로로 실행 상태 정리."""
        original = self._run_project
        snapshot = self._run_snapshot
        if original is None:
            return
        new_runs = snapshot.runs[self._initial_run_count:] if snapshot else []
        for run in new_runs:
            saved_run = copy.deepcopy(run)
            # Worker output is authoritative, including restored resume settings.
            saved_run.config_snapshot.setdefault("requested_config", copy.deepcopy(self._run_config))
            original.runs.append(saved_run)
        if snapshot is not None:
            original.data.class_names = list(snapshot.data.class_names)
            original.data.num_classes = snapshot.data.num_classes
        result = self._pending_result
        error = self._pending_error
        display_error = None
        status = "failed" if error else new_runs[-1].status if new_runs else (
            "cancelled" if self._cancel_requested else "failed")
        if new_runs:
            self.run_identity_label.setText(run_description(new_runs[-1]))
            try:
                self._display_finished_run(snapshot, new_runs[-1])
            except Exception as exc:
                # A rendering failure must not prevent persistence or unlock.
                display_error = str(exc)
                self.log_text.append(f"결과 화면 갱신 실패: {exc}")
        else:
            self.run_identity_label.setText("현재 작업의 저장된 학습 결과 없음")
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = None
        self._run_project = None
        self._run_snapshot = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.settings_panel.setEnabled(True)
        self._start_time = None
        self._progress_start_epoch = None
        self.progress_bar.setRange(0, 100)
        self.eta_label.setText("ETA: —")
        readiness = (new_runs[-1].config_snapshot.get("patchcore_readiness", {})
                     if new_runs else {})
        uncalibrated_patchcore = status == "completed" and readiness.get("state") == "uncalibrated"
        self.status_label.setText("특징 뱅크 구축 완료 / 판정 미보정" if uncalibrated_patchcore else
                                  {"completed": "학습 완료", "cancelled": "학습 중단",
                                   "failed": "학습 실패"}.get(status, "학습 종료"))
        try:
            self.compare_widget.update_comparison(original)
        except Exception as exc:
            display_error = str(exc)
            self.log_text.append(f"비교 화면 갱신 실패: {exc}")
        try:
            from webapp.storage import digest
            if isinstance(getattr(self, "_run_file_digest", None), str) and digest(ProjectManager.get_active_filepath(original)) != self._run_file_digest:
                raise RuntimeError("외부 프로젝트 변경 감지. 작업 기록의 project_result.json에 결과 보존. 프로젝트 다시 열기 필요")
            self.collect_config()
            ProjectManager.save(original)
        except Exception as exc:
            self.status_label.setText("결과 저장 실패")
            QMessageBox.critical(self, "결과 저장 오류", f"실행 결과 저장 실패:\n{exc}")
            return
        if status == "failed" and error:
            QMessageBox.critical(self, "학습 오류", error)
        elif display_error:
            self.status_label.setText("결과 저장됨 / 화면 갱신 실패")
            QMessageBox.warning(self, "결과 표시 오류", f"학습 기록은 저장되었습니다.\n{display_error}")
        elif status == "completed" and result:
            best_metric, best_epoch, ckpt_path = result
            metric_name = metric_label(new_runs[-1].best_metric_name, snapshot.task) if new_runs else "metric"
            if new_runs:
                best_metric = selection_value_for_display(new_runs[-1], snapshot.task)
            metric_text = "평가 불가" if metric_name == "unavailable" else _format_metric(best_metric)
            self.progress_bar.setValue(100)
            epoch_text = str(best_epoch) if best_epoch > 0 else "N/A"
            if "Best Epoch" in self.metric_cards:
                self.metric_cards["Best Epoch"].setText(epoch_text)
            if uncalibrated_patchcore:
                QMessageBox.warning(self, "특징 뱅크 구축 완료 / 판정 미보정",
                    "정상 특징 메모리 뱅크는 저장됐지만 자동 OK/NG 판정 임계값은 없습니다.\n"
                    "정상·불량이 모두 있는 val 또는 test 데이터로 다시 학습해 보정한 뒤 ONNX로 내보내세요.\n\n"
                    f"체크포인트: {ckpt_path}")
            else:
                QMessageBox.information(self, "학습 완료",
                    f"학습 완료\n\n{metric_name}: {metric_text}\n"
                    f"Best Epoch: {epoch_text}\n체크포인트: {ckpt_path}")

    def _display_finished_run(self, snapshot, run):
        """Render the completed record with the worker's class order and settings."""
        self._rebuild_metric_cards(snapshot.task, project=snapshot)
        self.metric_chart.metric_labels = _metric_info_for(snapshot).get("labels", {})
        if run.config_snapshot.get("layer_debug", {}).get("latest"):
            self._on_layer_debug(run.config_snapshot["layer_debug"]["latest"])
        history = run.metrics_history
        epochs = history.get("epoch", list(range(1, len(history.get("train_loss", [])) + 1)))
        self.loss_chart.clear()
        self.metric_chart.clear()
        self.lr_chart.clear()
        for index, epoch in enumerate(epochs):
            values = {key: sequence[index] if index < len(sequence) else None
                      for key, sequence in history.items() if key != "epoch"}
            redraw = index == len(epochs) - 1
            self.loss_chart.update_chart(epoch, values.get("train_loss"), values.get("val_loss"), redraw=redraw)
            self.metric_chart.update_metrics(epoch, {key: value for key, value in display_metrics(values, snapshot.task).items()
                                                   if key not in {"train_loss", "val_loss"}}, redraw=redraw)
            if index < len(run.lr_history):
                self.lr_chart.update_lr(epoch, run.lr_history[index], redraw=index == min(len(epochs), len(run.lr_history)) - 1)
        if epochs:
            last_index = len(epochs) - 1
            self._show_epoch_timing({
                key: values[last_index] if last_index < len(values) else None
                for key, values in history.items()
                if key in {"epoch_time_sec", "elapsed_time_sec"}
            })
        values = best_epoch_metrics(run, snapshot.task)
        self._render_best_metrics(run.best_epoch, values, project=snapshot)
        label = metric_label(run.best_metric_name, snapshot.task)
        selected = selection_value_for_display(run, snapshot.task)
        self.best_selection_label.setText(
            f"Best epoch {run.best_epoch} | 저장 기준: {label} = {_format_metric(selected)}")
        self.cm_chart.clear()
        self.eval_widget.clear()
        # Built-in, upstream and SAM2 runs need not have a separate full evaluation.
        # Their saved best-epoch history is still a complete display source.
        results = {"task": snapshot.task, **run.eval_results}
        if snapshot.task == "detect":
            results["detection_evaluation"] = saved_detection_evaluation(run)
        self.eval_widget.update_results(results, metrics=values)
        if "confusion_matrix" in results:
            names = snapshot.data.class_names if snapshot.task == "classify" else ["Normal", "Anomaly"]
            self.cm_chart.update_matrix(np.asarray(results["confusion_matrix"]), names)

    def _on_log_message(self, message):
        """로그 메시지"""
        self.log_text.append(message)
        # 자동 스크롤
        cursor = self.log_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_text.setTextCursor(cursor)

    def _on_early_stop(self, epoch, best_metric):
        """조기 종료"""
        self.status_label.setText(f"조기 종료 (epoch {epoch})")

from widgets.training_results import LossChart as LossChart, MetricChart as MetricChart, LRChart as LRChart, ConfusionMatrixChart as ConfusionMatrixChart, EvalResultsWidget as EvalResultsWidget, ModelCompareWidget as ModelCompareWidget
