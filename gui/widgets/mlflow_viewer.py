"""Manage one project-local MLflow browser session for the desktop window."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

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
        self.installer = None
        self.install_log = None
        self.install_project = ""
        self.install_poll = QTimer(self, interval=250)
        self.install_poll.timeout.connect(self._installed)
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
        self.setEnabled(bool(project_file) and self.installer is None and
                        (bool(self.url) or self.process.state() == QProcess.ProcessState.NotRunning))

    def open(self):
        if self.url:
            if not QDesktopServices.openUrl(QUrl(self.url)):
                QMessageBox.information(self, "MLflow 주소", self.url)
            return
        self._open_viewer(allow_install=True)

    def _open_viewer(self, *, allow_install):
        self.allow_install = allow_install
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
        state = {}
        detail = self.process.errorString()
        if self.workdir:
            if self.status.is_file():
                state = read_json(self.status)
                detail = state.get("error") or detail
            self.workdir.cleanup()
            self.workdir = None
        if not code or not self.project_file:
            return
        missing = (state.get("missing_module") or "").split(".")[0]
        if missing in {"mlflow", "filelock", "sqlalchemy", "alembic", "uvicorn", "flask", "pyarrow", "pandas"}:
            if getattr(sys, "frozen", False):
                detail += "\n설치본의 MLflow 구성 파일이 누락되었습니다. 최신 DeepStudio 설치본으로 다시 설치하세요."
            elif self.allow_install:
                box = QMessageBox(self)
                box.setWindowTitle("MLflow 설치")
                box.setText(f"이 앱의 Python에 MLflow 구성 요소({missing})가 없습니다.")
                box.setInformativeText(f"{sys.executable}\n여기에 설치한 뒤 기존 학습 기록을 엽니다.")
                install = box.addButton("설치하고 열기", QMessageBox.ButtonRole.AcceptRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.exec()
                if box.clickedButton() == install:
                    self._install()
                return
        QMessageBox.warning(self, "MLflow 실행 실패", detail)

    def _install(self):
        try:
            self.install_log = TemporaryFile()
            # Finish installing even if the user closes the app or changes projects.
            self.installer = subprocess.Popen(
                [sys.executable, str(Path(GUI_DIR) / "repair_mlflow.py")],
                stdin=subprocess.DEVNULL, stdout=self.install_log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            if self.install_log is not None:
                self.install_log.close()
                self.install_log = None
            QMessageBox.warning(self, "MLflow 설치 실패", str(exc))
            return
        self.install_project = self.project_file
        self.setText("MLflow 설치 중…")
        self.setEnabled(False)
        self.install_poll.start()

    def _installed(self):
        code = self.installer.poll()
        if code is None:
            return
        self.install_poll.stop()
        self.installer = None
        with self.install_log as log:
            size = log.seek(0, os.SEEK_END)
            log.seek(max(0, size - 5000))
            detail = log.read().decode("utf-8", errors="replace")
        self.install_log = None
        self.setText("MLflow 열기")
        self.setEnabled(bool(self.project_file))
        if code:
            QMessageBox.warning(self, "MLflow 설치 실패", f"사용한 Python\n{sys.executable}\n\n{detail}")
        elif self.project_file and self.project_file == self.install_project:
            self._open_viewer(allow_install=False)

    def stop(self):
        self.project_file = self.url = ""
        self.poll.stop()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
