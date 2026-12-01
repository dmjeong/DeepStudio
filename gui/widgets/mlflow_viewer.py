"""Manage one project-local MLflow browser session for the desktop window."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PySide6.QtCore import QProcess, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from core.paths import GUI_DIR
from webapp.storage import read_json


class MlflowButton(QPushButton):
    def __init__(self, parent):
        super().__init__("MLflow 열기", parent)
        self.project_file = ""
        self.url = ""
        self.workdir = None
        self.process = QProcess(self)
        self.poll = QTimer(self, interval=150)
        self.poll.timeout.connect(self._ready)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.clicked.connect(self.open)
        QApplication.instance().aboutToQuit.connect(self.stop)
        self.setEnabled(False)

    def use_project(self, project_file):
        if self.project_file != project_file:
            self.stop()
            self.project_file = project_file
        self.setEnabled(bool(project_file) and (bool(self.url) or self.process.state() == QProcess.ProcessState.NotRunning))

    def open(self):
        if self.url:
            if not QDesktopServices.openUrl(QUrl(self.url)):
                QMessageBox.information(self, "MLflow 주소", self.url)
            return
        self.workdir = TemporaryDirectory(prefix="studio-mlflow-")
        self.status = Path(self.workdir.name) / "viewer.json"
        # A Windows --windowed executable can have no stdout, including as a child.
        self.process.setStandardOutputFile(QProcess.nullDevice())
        self.process.setStandardErrorFile(QProcess.nullDevice())
        args = [] if getattr(sys, "frozen", False) else [str(Path(GUI_DIR) / "main.py")]
        self.setText("MLflow 여는 중…")
        self.setEnabled(False)
        self.process.start(sys.executable, [*args, "--mlflow-ui", self.project_file, str(self.status)])
        self.poll.start()

    def _ready(self):
        if self.workdir and self.status.is_file():
            state = read_json(self.status)
            self.poll.stop()
            if state.get("url"):
                self.url = state["url"]
                self.setText("MLflow 열기")
                self.setEnabled(True)
                self.open()
                if state["issues"]:
                    QMessageBox.warning(self, "일부 MLflow 기록을 읽을 수 없습니다", "\n".join(state["issues"]))

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finished(1)

    def _finished(self, code, *_):
        self.poll.stop()
        self.url = ""
        self.setText("MLflow 열기")
        self.setEnabled(bool(self.project_file))
        detail = self.process.errorString()
        if self.workdir:
            if self.status.is_file():
                detail = read_json(self.status).get("error") or detail
            self.workdir.cleanup()
            self.workdir = None
        if code and self.project_file:
            QMessageBox.warning(self, "MLflow 실행 실패", detail)

    def stop(self):
        self.project_file = self.url = ""
        self.poll.stop()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
