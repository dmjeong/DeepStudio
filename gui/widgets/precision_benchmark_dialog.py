"""Compare deployment ONNX models on the desktop CPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from widgets.common import NoWheelComboBox, NoWheelSpinBox


_BACKEND_NAMES = {"onnxruntime": "ONNX Runtime", "openvino": "OpenVINO"}


class PrecisionBenchmarkWorker(QThread):
    progress = Signal(str)
    row_ready = Signal(dict)
    completed = Signal(int)
    failed = Signal(str)
    report_saved = Signal(str)
    report_failed = Signal(str)

    def __init__(self, options, report_source, parent):
        super().__init__(parent)
        self.options = options
        self.report_source = report_source

    def run(self):
        rows = []
        failure = ""

        def record(row):
            rows.append(row)
            self.row_ready.emit(row)

        try:
            from export.precision_benchmark import run_desktop_benchmark

            with TemporaryDirectory(prefix="dvs-cpu-compare-") as workspace:
                run_desktop_benchmark(self.options, workspace, log=self.progress.emit,
                                      on_row=record, cancelled=self.isInterruptionRequested)
        except Exception as exc:
            failure = str(exc)
        cancelled = self.isInterruptionRequested()
        if cancelled:
            state = "측정 중단"
        elif failure:
            state = "측정 실패 · " + failure
        elif any(row["status"] != "완료" for row in rows):
            count = sum(r["status"] == "완료" for r in rows)
            state = f"완료 {count}개 · 실패 {len(rows) - count}개"
        else:
            state = "측정 완료"
        try:
            from export.precision_report import save_report
            report = save_report(self.report_source, rows, self.options, state)
            self.report_saved.emit(str(report))
        except Exception as exc:
            self.report_failed.emit(f"{self.report_source.parent} · {exc}")
        if not cancelled:
            if failure:
                self.failed.emit(failure)
            else:
                self.completed.emit(len(rows))


class PrecisionBenchmarkDialog(QDialog):
    def __init__(self, parent=None, *, fp32_path="", fp16_path="", int8_path="", ramp_path="",
                 semantic_project=None, project_task=None, image_dir="", calibration_dir="", browse_dir="", checkpoint_export=None):
        super().__init__(parent)
        self.setWindowTitle("ONNX CPU 실행기·정밀도 비교")
        self.resize(1080, 720)
        self.worker = None
        self.report_path = None
        self._report_warning = ""
        self._cancel_requested = False
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._update_elapsed)
        self.browse_dir = browse_dir
        self.checkpoint_export = checkpoint_export
        self.semantic_project = semantic_project
        self.project_task = project_task
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "같은 ONNX와 이미지로 ONNX Runtime과 OpenVINO의 CPU 추론을 비교합니다. "
            "FP16 JSON을 비우면 비교용 모델을 만듭니다. EfficientNet·DINOv2 분류, 탐지·분할·Dinomaly는 "
            "보정 이미지로 비교용 INT8 모델을 만들 수 있습니다. 분류·분할 RAMP는 민감한 연산을 FP32로 남기는 혼합 정밀도입니다. 비교 보고서는 모델 폴더에 자동 저장됩니다."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        self.settings = QGroupBox("모델과 이미지")
        form = QFormLayout(self.settings)
        self.backend = NoWheelComboBox()
        self.backend.setAccessibleName("CPU 실행기")
        self.backend.addItem("ONNX Runtime + OpenVINO", ("onnxruntime", "openvino"))
        for engine, name in _BACKEND_NAMES.items():
            self.backend.addItem(name, (engine,))
        form.addRow("CPU 실행기", self.backend)
        fallback = ("비워 두면 선택한 체크포인트에서 임시 생성" if checkpoint_export else
                    "평문 ONNX의 배포 설정 (.json)")
        self.fp32, _ = self._path_row(form, "FP32 배포 JSON", fp32_path, fallback)
        choices = QHBoxLayout()
        self.run_fp16 = QCheckBox("FP16")
        self.run_int8 = QCheckBox("INT8")
        for choice in (self.run_fp16, self.run_int8):
            choice.setChecked(True)
            choices.addWidget(choice)
        self.run_ramp = QCheckBox("RAMP (INT8 + FP32)")
        self.run_ramp.setToolTip("기존 RAMP 모델을 측정하거나, 보정 영상으로 연속 INT8 구간을 찾습니다. 새 후보는 ONNX Runtime CPU에서 정수 연산이 실제로 이어지는지 확인합니다.")
        choices.addWidget(self.run_ramp)
        choices.addStretch()
        form.addRow("비교 정밀도 (FP32 포함)", choices)
        self.fp16, fp16_row = self._path_row(form, "FP16 배포 JSON", fp16_path, "비워 두면 FP32 모델에서 생성")
        self.int8, int8_row = self._path_row(form, "INT8 배포 JSON", int8_path, "비워 두면 보정 이미지로 생성")
        self.ramp, self.ramp_row = self._path_row(form, "RAMP 배포 JSON", ramp_path, "비워 두면 보정 이미지로 임시 RAMP 모델 생성")
        self.images, _ = self._path_row(form, "시험 이미지 폴더", image_dir, "모든 비교에 공통으로 사용할 이미지", folder=True)
        self.masks, self.mask_row = self._path_row(form, "시험 정답 마스크 (선택)", "",
            "시험 이미지와 상대 경로·이름이 같은 클래스 번호 마스크 폴더", folder=True)
        self.calibration, self.calibration_row = self._path_row(
            form, "보정 이미지 폴더", calibration_dir, "시험과 별도의 이미지 · INT8과 RAMP 임시 생성 시 범위 공유", folder=True,
        )
        self.sensitivity, self.sensitivity_row = self._path_row(
            form, "RAMP 민감도 이미지 (선택)", "", "검증 이미지 권장 · 비우면 보정 이미지 사용", folder=True)
        self.sensitivity_masks, self.sensitivity_mask_row = self._path_row(
            form, "RAMP 민감도 정답 마스크 (선택)", "", "민감도 이미지와 같은 상대 경로·이름 · 비우면 FP32 예측 사용", folder=True)
        self.ramp.textChanged.connect(self._update_precision_fields)
        self.run_fp16.toggled.connect(fp16_row.setEnabled)
        self.run_int8.toggled.connect(int8_row.setEnabled)
        self.run_ramp.toggled.connect(self._update_precision_fields)
        self.run_int8.toggled.connect(self._update_precision_fields)
        self.fp32.textChanged.connect(self._update_supported_task)
        self._update_supported_task()
        self.run_ramp.setChecked(bool(ramp_path) and self.run_ramp.isEnabled())
        self._update_precision_fields()
        self.threads = QLineEdit("4")
        self.threads.setToolTip("여러 스레드 수를 비교하려면 1, 2, 4, 8처럼 입력하세요. 0은 자동입니다.")
        form.addRow("CPU 스레드 수 (0=자동)", self.threads)
        counts = QHBoxLayout()
        self.image_count = self._count(counts, "이미지 수", 1, 100, 5)
        self.repeats = self._count(counts, "반복", 1, 30, 2)
        self.warmup = self._count(counts, "워밍업", 0, 20, 2)
        counts.addStretch()
        form.addRow("측정 설정", counts)
        from export.precision_benchmark import DEFAULT_STAGE_TIMEOUT

        self.stage_timeout = NoWheelSpinBox()
        self.stage_timeout.setRange(5, 600)
        self.stage_timeout.setValue(DEFAULT_STAGE_TIMEOUT)
        self.stage_timeout.setSuffix(" 초")
        self.stage_timeout.setToolTip("한 단계가 이 시간 안에 끝나지 않으면 해당 조합을 중단하고 다음 조합을 측정합니다.")
        form.addRow("단계별 제한 시간", self.stage_timeout)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setMinimumHeight(190)
        settings_scroll.setWidget(self.settings)
        layout.addWidget(settings_scroll, 2)

        scope = QLabel(
            "전체 시간은 이미지 읽기, 전처리, 추론, 후처리를 포함합니다. "
            "p50은 중앙값이고 p95는 전체 측정의 95%가 이 안에 끝난 시간입니다. "
            "출력은 같은 스레드 수의 FP32(두 실행기를 고르면 ONNX Runtime)를 기준으로 비교합니다. "
            "분류는 클래스 이름별 하위 폴더를 주면 정답 정확도를 계산합니다. 분할은 정답 마스크로 결함 mIoU를 계산합니다. 마우스를 올리면 클래스별 IoU를 볼 수 있습니다."
        )
        scope.setWordWrap(True)
        layout.addWidget(scope)

        headers = ["CPU 실행기", "정밀도", "CPU 스레드", "전체 p50 (ms)", "전체 p95 (ms)",
                   "모델 p50 (ms)", "모델 p95 (ms)", "기준 FP32 대비", "상태", "정답 전경 mIoU"]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(155)
        layout.addWidget(self.table, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(104)
        self.log.setAccessibleName("비교 진행 로그")
        layout.addWidget(self.log)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)

        controls = QHBoxLayout()
        self.report_button = QPushButton("보고서 열기")
        self.report_button.setEnabled(False)
        self.report_button.clicked.connect(self._open_report)
        controls.addWidget(self.report_button)
        controls.addStretch()
        self.start_button = QPushButton("비교 시작")
        self.start_button.setProperty("cssClass", "primary")
        self.start_button.clicked.connect(self._start)
        controls.addWidget(self.start_button)
        self.cancel_button = QPushButton("중단")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        controls.addWidget(self.cancel_button)
        close_button = QPushButton("닫기")
        close_button.clicked.connect(self.reject)
        controls.addWidget(close_button)
        layout.addLayout(controls)

    def _update_supported_task(self):
        from export.benchmark_ramp import supports_ramp

        task = self.project_task
        supported = True if task == "classify" else self.semantic_project
        path = self.fp32.text().strip()
        if path and Path(path).suffix.lower() == ".json" and Path(path).is_file():
            try:
                cfg = json.loads(Path(path).read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and "task" in cfg:
                    supported = supports_ramp(cfg)
                    task = cfg["task"]
            except (OSError, ValueError):
                pass
        self.run_ramp.setEnabled(supported is not False)
        if supported is False:
            self.run_ramp.setChecked(False)
        self.mask_row.setEnabled(supported is not False and task != "classify")
        self.classification = task == "classify"
        self._update_precision_fields()

    def _update_precision_fields(self):
        self.ramp_row.setEnabled(self.run_ramp.isChecked())
        generating = self.run_ramp.isChecked() and not self.ramp.text().strip()
        self.sensitivity_row.setEnabled(generating)
        self.sensitivity_mask_row.setEnabled(generating and not getattr(self, "classification", False))
        self.calibration_row.setEnabled(self.run_int8.isChecked() or self.run_ramp.isChecked())

    @staticmethod
    def _count(layout, label, low, high, value):
        spin = NoWheelSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setAccessibleName(label)
        layout.addWidget(QLabel(label))
        layout.addWidget(spin)
        return spin

    def _path_row(self, form, label, value, placeholder, *, folder=False):
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        field = QLineEdit(value)
        field.setPlaceholderText(placeholder)
        field.setAccessibleName(label)
        row.addWidget(field, 1)
        button = QPushButton("찾아보기…")
        button.setAccessibleName(f"{label} 찾아보기")
        button.clicked.connect(lambda: self._browse(field, label, folder))
        row.addWidget(button)
        form.addRow(label, container)
        return field, container

    def _browse(self, field, label, folder):
        current = field.text().strip() or self.browse_dir
        if folder:
            path = QFileDialog.getExistingDirectory(self, label, current)
        else:
            path, _ = QFileDialog.getOpenFileName(self, label, current, "ONNX 배포 설정 (*.json)")
        if path:
            field.setText(path)

    def _start(self):
        if self.worker is not None:
            return
        try:
            from export.precision_benchmark import parse_thread_counts

            thread_counts = parse_thread_counts(self.threads.text())
            fp32_path = self.fp32.text().strip()
            image_dir = self.images.text().strip()
            fp16_path = self.fp16.text().strip() if self.run_fp16.isChecked() else ""
            int8_path = self.int8.text().strip() if self.run_int8.isChecked() else ""
            run_ramp = self.run_ramp.isChecked()
            ramp_path = self.ramp.text().strip() if run_ramp else ""
            mask_dir = self.masks.text().strip() if self.mask_row.isEnabled() else ""
            for name, path in (("FP32", fp32_path), ("FP16", fp16_path), ("INT8", int8_path), ("RAMP", ramp_path)):
                if (path or (name == "FP32" and not self.checkpoint_export)) and (
                    not Path(path).is_file() or Path(path).suffix.lower() != ".json"
                ):
                    raise ValueError(f"{name} ONNX 배포 JSON을 선택하세요.")
            if not image_dir or not Path(image_dir).is_dir():
                raise ValueError("시험 이미지 폴더를 선택하세요.")
            if mask_dir and not Path(mask_dir).is_dir():
                raise ValueError("정답 마스크 폴더를 확인하세요.")
            sensitivity = self.sensitivity.text().strip() if run_ramp and not ramp_path else ""
            sensitivity_masks = self.sensitivity_masks.text().strip() if self.sensitivity_mask_row.isEnabled() else ""
            for folder in (sensitivity, sensitivity_masks):
                if folder and not Path(folder).is_dir():
                    raise ValueError(f"민감도 이미지·마스크 폴더를 확인하세요: {folder}")
            needs_calibration = (self.run_int8.isChecked() and not int8_path) or (run_ramp and not ramp_path)
            calibration_dir = self.calibration.text().strip() if needs_calibration else ""
            if run_ramp and not ramp_path and not calibration_dir:
                raise ValueError("기존 RAMP JSON 또는 시험 영상과 별도의 보정 이미지 폴더를 선택하세요.")
            if calibration_dir and not Path(calibration_dir).is_dir():
                raise ValueError("보정 이미지 폴더를 확인하세요.")
        except (ImportError, ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        options = {
            "fp32_path": fp32_path, "image_dir": image_dir, "thread_counts": thread_counts,
            "backends": tuple(self.backend.currentData()),
            "fp16_path": fp16_path or None, "int8_path": int8_path or None,
            "run_ramp": run_ramp, "ramp_path": ramp_path or None, "mask_dir": mask_dir or None,
            "sensitivity_dir": sensitivity or None, "sensitivity_mask_dir": sensitivity_masks or None,
            "calibration_dir": calibration_dir or None,
            "run_fp16": self.run_fp16.isChecked(), "run_int8": self.run_int8.isChecked(),
            "image_count": self.image_count.value(), "repeats": self.repeats.value(), "warmup": self.warmup.value(),
            "stage_timeout": self.stage_timeout.value(),
        }
        if not fp32_path:
            options["checkpoint_export"] = self.checkpoint_export
        self.table.horizontalHeaderItem(9).setText("정답 정확도" if self.classification else "정답 전경 mIoU")
        self.table.setRowCount(0)
        self.log.clear()
        self._success_count = 0
        self._cancel_requested = False
        self._show_progress("비교 프로세스 시작 중")
        self._timer.start()
        if fp32_path:
            source = Path(fp32_path)
        else:
            checkpoint = Path(self.checkpoint_export["checkpoint_path"])
            source = Path(self.browse_dir or checkpoint.parent) / checkpoint.name
        self.report_path = None
        self.report_button.setEnabled(False)
        self.report_button.setToolTip("")
        self._report_warning = ""
        self.worker = PrecisionBenchmarkWorker(options, source, self)
        self.worker.report_saved.connect(self._report_saved)
        self.worker.report_failed.connect(self._report_failed)
        self.worker.progress.connect(self._show_progress)
        self.worker.row_ready.connect(self._append_result)
        self.worker.completed.connect(self._show_results)
        self.worker.failed.connect(self._show_failure)
        self.worker.finished.connect(self._finished)
        self.settings.setEnabled(False)
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.show()
        self.worker.start()

    @staticmethod
    def _format_ms(value):
        return f"{value:.2f}" if isinstance(value, (int, float)) else "—"

    def _show_progress(self, message):
        if self._cancel_requested:
            return
        self._stage = message if len(message) <= 180 else message[:177] + "…"
        self._stage_start = monotonic()
        self.log.appendPlainText(message)
        self._update_elapsed()

    def _update_elapsed(self):
        elapsed = int(monotonic() - self._stage_start)
        self.status.setText(f"{self._stage} · 경과 {elapsed}초 / 단계 제한 {self.stage_timeout.value()}초")

    def _append_result(self, row):
        index = self.table.rowCount()
        self.table.insertRow(index)
        threads = row["threads"]
        thread_label = "—" if threads is None else str(threads or "자동")
        engine = row.get("backend", "onnxruntime")
        engine_label = _BACKEND_NAMES.get(engine, engine)
        values = (
            engine_label, row["precision"], thread_label,
            *(self._format_ms(row.get(key)) for key in ("p50_ms", "p95_ms", "model_p50_ms", "model_p95_ms")),
            str(row.get("comparison") or "—"), row["status"],
            f"{row['foreground_miou']:.2%}" if row.get("foreground_miou") is not None else "—",
        )
        if row.get("task") == "classify":
            values = (*values[:9], f"{row['accuracy']:.2%}" if row.get("accuracy") is not None else "—")
        if row.get("ramp_comparison"):
            text = " · ".join(filter(None, (row.get("ramp_selection"), row["ramp_comparison"])))
            self.log.appendPlainText(text)
            label = "품질·보정 경고" if "경고" in text or "주의" in text else "RAMP 비교"
            values = (*values[:7], values[7] + " · " + label, *values[8:])
        for column, value in enumerate(values):
            cell = QTableWidgetItem(value)
            if column == 9 and row.get("task") == "classify":
                cell.setToolTip(f"클래스 폴더 정답 {row.get('label_count', 0)}장")
            elif column == 9 and row.get("gt_images"):
                details = [f"시험 정답 {row['gt_images']}장 · 배경 및 무시 픽셀 제외"]
                details.extend(f"{name}  {iou:.2%}" for name, iou in row["class_iou"].items())
                cell.setToolTip("\n".join(details))
            elif column == 7 and row.get("ramp_comparison"):
                cell.setToolTip(text)
            elif row.get("detail"):
                cell.setToolTip(row["detail"])
            self.table.setItem(index, column, cell)
        self._success_count += int(row["status"] == "완료")
        self.log.appendPlainText(f"{engine_label} · {row['precision']} · 스레드 {thread_label} · "
                                 f"{row['status']} · {row.get('detail', '')}")

    def _report_saved(self, path):
        self.report_path = path
        self.report_button.setToolTip(path)
        self.report_button.setEnabled(True)
        self.log.appendPlainText("비교 보고서 저장 · " + path)

    def _report_failed(self, message):
        self._report_warning = "보고서 저장 실패 · " + message
        self.log.appendPlainText(self._report_warning)

    def _open_report(self):
        if self.report_path and not QDesktopServices.openUrl(QUrl.fromLocalFile(self.report_path)):
            self.log.appendPlainText("보고서를 열 수 없습니다. " + self.report_path)

    def _show_failure(self, message):
        self._timer.stop()
        self.status.setText(f"{self._stage} · {message}")
        self.log.appendPlainText(self.status.text())

    def _show_results(self, count):
        self._timer.stop()
        if self._success_count == count:
            self.status.setText("측정 완료")
        else:
            self.status.setText(f"성공 {self._success_count}개 · 실패 {count - self._success_count}개. 자세한 내용은 로그를 확인하세요.")

    def _cancel(self):
        if self.worker is not None and self.worker.isRunning():
            self._cancel_requested = True
            self._timer.stop()
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("비교를 중단하는 중…")

    def _finished(self):
        worker, self.worker = self.worker, None
        self._timer.stop()
        if self._cancel_requested:
            self.status.setText("측정을 중단했습니다.")
        if self._report_warning:
            self.status.setText(self.status.text() + "\n" + self._report_warning)
        worker.deleteLater()
        self.settings.setEnabled(True)
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.hide()

    def isRunning(self):
        return self.worker is not None

    def reject(self):
        if self.worker is not None:
            self._cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self._cancel()
            event.ignore()
            return
        super().closeEvent(event)
