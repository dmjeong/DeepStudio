"""Run and inspect the same held-out examples across three local GGUFs."""
import csv
import json
from pathlib import Path
import shutil

from PySide6.QtCore import QSettings, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from vlm_review.comparison import CANDIDATES, Comparison
from vlm_review.data import samples


class ComparisonWorker(QThread):
    progress = Signal(str)

    def __init__(self, options, parent):
        super().__init__(parent)
        self.job = Comparison()
        self.options = options
        self.folder = None
        self.error = None

    def run(self):
        try:
            self.folder = self.job.run(**self.options, log=self.progress.emit)
        except Exception as exc:
            self.error = str(exc)


class VlmComparisonDialog(QDialog):
    def __init__(self, data, output, classes, reference, roi, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Instruct · Reasoning · Inkling 비교")
        self.resize(900, 670)
        self.worker = None
        self.folder = None
        self.settings = QSettings("DeepVisionStudio", "VlmComparison")
        rows = samples(data, "test")
        names = classes or sorted({label for _, label in rows})
        self.options = dict(data=data, output=output, classes=names, reference=reference or None, roi=roi)
        layout = QVBoxLayout(self)
        intro = QLabel(f"시험 사진 {len(rows)}장에 세 모델이 차례로 답합니다. "
                       "처음 실행하면 가중치 약 22 GB를 내려받습니다. 로컬 GGUF 폴더도 사용할 수 있습니다.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        release = QLabel('<a href="https://github.com/ggml-org/llama.cpp/releases/tag/b12921">Windows CUDA 실행 파일 받기</a>')
        release.setOpenExternalLinks(True)
        layout.addWidget(release)
        form = QFormLayout()
        layout.addLayout(form)
        self.binary = self.path_field(form, "llama-server 실행 파일", "server", shutil.which("llama-server") or "")
        self.weights = self.path_field(form, "로컬 GGUF 폴더 (선택)", "weights", "")
        self.normal = QComboBox()
        self.normal.addItem("지정하지 않음", None)
        for name in names:
            self.normal.addItem(name, name)
            if name.casefold() in {"정상", "양품", "ok", "normal", "good"}:
                self.normal.setCurrentIndex(self.normal.count() - 1)
        form.addRow("미검·오검 집계용 정상 클래스", self.normal)
        actions = QHBoxLayout()
        self.start = QPushButton("세 모델 비교 시작")
        self.start.clicked.connect(self.launch)
        self.stop = QPushButton("중단")
        self.stop.clicked.connect(self.cancel)
        self.stop.setEnabled(False)
        self.open_folder = QPushButton("결과 폴더 열기")
        self.open_folder.setEnabled(False)
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
        for button in (self.start, self.stop, self.open_folder):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.summary = self.table(layout, ["모델", "완료", "정답/평가", "미검", "오검", "보류", "응답 오류",
                                           "중앙값 ms", "p95 ms", "GPU 전체 최대 MiB"])
        self.images = self.table(layout, ["시험 사진", "정답", *(m.title for m in CANDIDATES)])
        self.log = QPlainTextEdit()
        self.log.setMaximumBlockCount(300)
        self.log.setReadOnly(True)
        layout.addWidget(self.log)

    def path_field(self, form, title, key, default):
        edit = QLineEdit(str(self.settings.value(key, default)))
        line = QHBoxLayout()
        browse = QPushButton("찾기")

        def choose():
            if key == "server":
                path = QFileDialog.getOpenFileName(self, title, edit.text(), "실행 파일 (*)")[0]
            else:
                path = QFileDialog.getExistingDirectory(self, title, edit.text())
            if path:
                edit.setText(path)

        browse.clicked.connect(choose)
        line.addWidget(edit)
        line.addWidget(browse)
        form.addRow(title, line)
        return edit

    @staticmethod
    def table(layout, headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        return table

    def launch(self):
        binary = Path(self.binary.text().strip())
        if not binary.is_file():
            QMessageBox.warning(self, "실행 파일", "Windows CUDA용 llama-server.exe를 선택하세요.")
            return
        self.settings.setValue("server", str(binary))
        self.settings.setValue("weights", self.weights.text().strip())
        opts = dict(self.options, binary=binary.resolve(), weights=self.weights.text().strip() or None,
                    normal=self.normal.currentData())
        self.worker = ComparisonWorker(opts, self)
        self.worker.progress.connect(self.log.appendPlainText)
        self.worker.finished.connect(self.finished_run)
        self.summary.setRowCount(0)
        self.images.setRowCount(0)
        self.log.clear()
        self.start.setEnabled(False)
        self.open_folder.setEnabled(False)
        self.stop.setEnabled(True)
        self.worker.start()

    def cancel(self):
        if self.worker:
            self.stop.setEnabled(False)
            self.worker.job.cancel()
            self.log.appendPlainText("중단 중…")

    def reject(self):
        if self.worker:
            self.cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker:
            self.cancel()
            event.ignore()
        else:
            super().closeEvent(event)

    @staticmethod
    def append(table, values):
        row = table.rowCount()
        table.insertRow(row)
        for i, val in enumerate(values):
            table.setItem(row, i, QTableWidgetItem(str(val) if val is not None else "—"))

    def finished_run(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        if worker.error:
            self.log.appendPlainText(worker.error)
            return
        self.folder = worker.folder
        self.open_folder.setEnabled(True)
        try:
            report = json.loads((self.folder / "metrics.json").read_text(encoding="utf-8"))
            for candidate in CANDIDATES:
                row = report["models"].get(candidate.key)
                if row is None:
                    continue
                vram = ", ".join(f"GPU {k}: {v}" for k, v in row["peak_device_mib"].items())
                self.append(self.summary, [candidate.title, "완료" if row["complete"] else "미완료",
                            f'{row["correct"]}/{row["evaluated"]}', row["false_accept"], row["false_reject"],
                            row["abstain"], row["invalid"], row["p50_ms"], row["p95_ms"], vram or None])
            statuses = {"abstain": "판독 보류", "incomplete": "응답 잘림", "invalid": "형식 오류"}
            with (self.folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                for item in csv.DictReader(stream):
                    self.append(self.images, [item["image"], item["expected"], *[
                        item[f"{m.key}_predicted"] or statuses.get(item[f"{m.key}_status"], "미평가")
                        for m in CANDIDATES]])
            self.summary.resizeColumnsToContents()
            self.images.resizeColumnsToContents()
            self.log.appendPlainText("세 모델 비교 완료" if report["complete"] else "일부 모델 미완료 · 실행 로그를 확인하세요.")
        except (OSError, ValueError) as exc:
            self.log.appendPlainText(f"결과를 읽을 수 없습니다 · {exc}")
