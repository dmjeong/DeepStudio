"""Optional local visual-language review and adapter training."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QVBoxLayout, QWidget)
from core.paths import PYTHON_DIR
from core.class_management import validate_class_name
from widgets.vlm_region_dialog import VlmRegionDialog
from widgets.vlm_comparison_dialog import VlmComparisonDialog
from vlm_review.data import save_review_sample
from vlm_review.models import MODELS, read_adapter
from vlm_review.setup_runtime import home as runtime_home


def setup_python_candidates(managed):
    paths = [managed]
    if not getattr(sys, "frozen", False):
        app_python = Path(sys.executable)
        paths.append(app_python.with_name("python.exe") if app_python.name.lower() == "pythonw.exe" else app_python)
    for env, suffix in (("LOCALAPPDATA", "Programs/Python/Python311"), ("ProgramFiles", "Python311")):
        if os.environ.get(env):
            paths.append(Path(os.environ[env]) / suffix / "python.exe")
    commands = [(str(path),) for path in paths if path.is_file()]
    launcher = shutil.which("py")
    if launcher:
        commands.append((launcher, "-3.11"))
    for name in ("python3.11", "python"):
        found = shutil.which(name)
        if found and Path(found).parent.name.lower() != "windowsapps":
            commands.append((found,))
    return list(dict.fromkeys(commands))


class VlmReviewWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.process = None
        self.comparison_dialog = None
        self.pending = b""
        self.script_dir = Path(PYTHON_DIR) / "vlm_review"
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        body = QVBoxLayout(panel)
        body.addWidget(QLabel("이미지 불량 검토"))
        help_text = QLabel("학습·시험 영상은 train, val, test 아래에 클래스 이름별로 넣으세요. "
                           "정상 기준 영상은 검사 대상과 같은 위치를 잘라 선택하세요.")
        help_text.setWordWrap(True)
        body.addWidget(help_text)
        form = QFormLayout()
        body.addLayout(form)
        self.model = QComboBox()
        for key, spec in MODELS.items():
            self.model.addItem(spec.title, key)
        form.addRow("VLM 모델", self.model)
        self.data = self.path_row(form, "데이터 폴더")
        self.out = self.path_row(form, "저장 폴더")
        self.base = self.path_row(form, "원본 가중치 폴더 (선택)")
        self.base.setToolTip("다른 PC로 옮긴 경우 학습에 사용한 원본 가중치가 있는 폴더를 선택하세요.")
        self.adapter = self.path_row(form, "학습한 모델 폴더 (선택)")
        self.adapter.setPlaceholderText("비우면 사전학습 모델로 시험")
        self.classes = QLineEdit()
        self.classes.setPlaceholderText("예: 정상, 크랙, 트레이 파손 · 비우면 train에서 읽음")
        form.addRow("원본 모델 시험 클래스", self.classes)
        self.reference = self.path_row(form, "정상 기준 이미지 (선택)", image=True)
        self.image = self.path_row(form, "검사 이미지", image=True)
        self.roi = QLineEdit()
        self.roi.setPlaceholderText("전체 이미지 또는 x1,y1,x2,y2 (원본 픽셀)")
        roi_row = QHBoxLayout()
        roi_row.addWidget(self.roi)
        draw = QPushButton("그림에서 선택")
        draw.clicked.connect(self.pick_roi)
        roi_row.addWidget(draw)
        form.addRow("한 장 검사 영역", roi_row)
        sample_row = QHBoxLayout()
        self.split = QComboBox()
        self.split.addItems(["train", "val", "test"])
        self.label = QComboBox()
        self.label.setEditable(True)
        self.label.lineEdit().setPlaceholderText("확인한 클래스 이름")
        save = QPushButton("확인한 영역 저장")
        save.clicked.connect(self.save_sample)
        for widget in (self.split, self.label, save):
            sample_row.addWidget(widget)
        form.addRow("학습·평가 데이터 만들기", sample_row)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 200)
        self.epochs.setValue(3)
        form.addRow("학습 에폭", self.epochs)
        self.budget = QComboBox()
        form.addRow("이미지 한 장 처리량", self.budget)
        self.bits = QComboBox()
        self.bits.addItems(["4", "8"])
        form.addRow("테스트 가중치 정밀도 (비트)", self.bits)
        self.explain = QCheckBox("한 장 검사 시 모델의 관찰 설명도 생성")
        form.addRow(self.explain)
        row = QHBoxLayout()
        self.actions = []
        for text, action in [("VLM 환경 준비", "setup"), ("4비트 어댑터 학습", "train"),
                             ("시험 폴더 평가", "test"), ("한 장 검사", "review")]:
            btn = QPushButton(text)
            btn.clicked.connect(lambda checked=False, op=action: self.start(op))
            row.addWidget(btn)
            self.actions.append(btn)
        self.stop = QPushButton("작업 중단")
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.cancel)
        row.addWidget(self.stop)
        body.addLayout(row)
        compare = QPushButton("Instruct · Reasoning · Inkling 비교")
        compare.clicked.connect(self.compare_models)
        body.addWidget(compare)
        self.actions.append(compare)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(600)
        body.addWidget(self.log)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        self.model.currentIndexChanged.connect(self.model_changed)
        self.set_project(None)

    def path_row(self, form, label, image=False):
        editor = QLineEdit()
        browse = QPushButton("찾기")
        def choose():
            start = editor.text()
            if not start and hasattr(self, "out"):
                start = self.out.text()
            path = (QFileDialog.getOpenFileName(self, label, start, "이미지 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)")[0]
                    if image else QFileDialog.getExistingDirectory(self, label, start))
            if path:
                editor.setText(path)
        browse.clicked.connect(choose)
        row = QHBoxLayout()
        row.addWidget(editor)
        row.addWidget(browse)
        form.addRow(label, row)
        return editor

    def set_project(self, project):
        project_root = Path(project.project_dir) if project else Path.home() / "Documents" / "DeepStudio VLM"
        data = Path(project.data.train_dir).parent if project and project.task == "classify" and project.data.train_dir else project_root / "vlm-data"
        self.data.setText(str(data))
        output = project_root / "runs" / "vlm"
        self.out.setText(str(output))
        self.model_changed()
        self.image.clear()
        self.roi.clear()
        self.reference.clear()
        self.classes.setText(", ".join(project.data.class_names) if project and project.task == "classify" else "")
        self.label.clear()
        if project:
            self.label.addItems(project.data.class_names)
        self.label.setCurrentIndex(-1)

    def model_changed(self):
        key = self.model.currentData()
        spec = MODELS[key]
        self.base.clear()
        self.base.setPlaceholderText(f"비우면 {spec.repository} 사용")
        self.budget.clear()
        for value in spec.budgets:
            label = f"{value} 토큰" if spec.architecture == "gemma4" else f"긴 변 {value} px"
            self.budget.addItem(label, value)
        self.budget.setCurrentIndex(self.budget.findData(spec.default_budget))
        self.adapter.clear()
        for manifest in sorted(Path(self.out.text()).glob(f"model-{key}-*/review.json"),
                               key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                read_adapter(manifest.parent, key)
            except ValueError:
                continue
            self.adapter.setText(str(manifest.parent))
            break

    def show_image(self, path):
        self.image.setText(path)
        self.roi.clear()

    def compare_models(self):
        try:
            if not self.out.text().strip() or not self.data.text().strip():
                raise ValueError("데이터 폴더와 저장 폴더를 선택하세요.")
            names = [value.strip() for value in self.classes.text().split(",") if value.strip()]
            dialog = VlmComparisonDialog(Path(self.data.text().strip()), Path(self.out.text().strip()),
                                         names, self.reference.text().strip(), self.coordinates(), self)
            self.comparison_dialog = dialog
            try:
                dialog.exec()
            finally:
                self.comparison_dialog = None
                dialog.deleteLater()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "세 모델 비교", str(exc))

    def pick_roi(self):
        try:
            dialog = VlmRegionDialog(self.image.text(), self)
            if dialog.exec() == QDialog.DialogCode.Accepted and dialog.box:
                self.roi.setText(",".join(map(str, dialog.box)))
        except ValueError as exc:
            QMessageBox.warning(self, "영역 선택", str(exc))

    def save_sample(self):
        try:
            if self.process is not None:
                raise ValueError("현재 작업이 끝나면 데이터를 추가하세요.")
            label = self.label.currentText().strip()
            validate_class_name(label)
            if not self.data.text().strip() or not Path(self.image.text()).is_file():
                raise ValueError("데이터 폴더와 검사 이미지를 선택하세요.")
            box = self.coordinates()
            saved = save_review_sample(self.data.text(), self.split.currentText(), label, self.image.text(), box)
            self.log.appendPlainText("저장: " + str(saved))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "데이터 저장", str(exc))

    def coordinates(self):
        coords = self.roi.text().replace(",", " ").split()
        if not coords:
            return None
        if len(coords) != 4 or not all(c.isdecimal() for c in coords):
            raise ValueError("x1,y1,x2,y2를 원본 픽셀 단위로 입력하세요.")
        return tuple(map(int, coords))

    def cancel(self):
        if self.process is not None:
            self.process.kill()

    def start(self, action):
        if self.process is not None:
            return
        external = runtime_home() / "Scripts/python.exe"
        args = ["-X", "utf8", "-u", "-s"]
        if action == "setup":
            if sys.platform != "win32":
                QMessageBox.information(self, "VLM 환경", "이 설치 버튼은 Windows NVIDIA GPU용입니다.")
                return
            self.log.clear()
            self.probe_next(iter(setup_python_candidates(external)))
            return
        program = os.environ.get("DVS_VLM_PYTHON") or str(external)
        if not Path(program).is_file():
            QMessageBox.warning(self, "실행 환경", "먼저 ‘VLM 환경 준비’를 누르세요.")
            return
        args.extend([str(self.script_dir / "runner.py"), action, "--model", self.model.currentData(),
                     "--bits", self.bits.currentText(), "--image-budget", str(self.budget.currentData()), "--epochs", str(self.epochs.value())])
        for flag, editor in [("--data", self.data), ("--output", self.out), ("--base", self.base)]:
            if editor.text().strip():
                args.extend([flag, editor.text().strip()])
        if self.adapter.text().strip() and action != "train":
            args.extend(["--adapter", self.adapter.text().strip()])
        elif self.reference.text().strip():
            args.extend(["--reference", self.reference.text().strip()])
        if action != "train" and not self.adapter.text().strip() and self.classes.text().strip():
            args.extend(["--classes", *[name.strip() for name in self.classes.text().split(",") if name.strip()]])
        if action == "review":
            if not Path(self.image.text()).is_file():
                QMessageBox.warning(self, "이미지", "검사할 이미지 파일을 선택하세요.")
                return
            args.extend(["--image", self.image.text()])
            if self.explain.isChecked():
                args.append("--explain")
            try:
                box = self.coordinates()
            except ValueError as exc:
                QMessageBox.warning(self, "검사 영역", str(exc))
                return
            if box:
                args.extend(["--roi", *map(str, box)])
        self.log.clear()
        self.run_process(action, program, args)

    def probe_next(self, candidates):
        command = next(candidates, None)
        if command is None:
            message = ("VLM용 Windows x64 Python 3.11을 찾지 못했습니다. 이미 설치했다면 "
                       "‘python.exe 선택’을 누르세요. 설치가 필요하면 아래 공식 페이지에서 "
                       "Windows installer (64-bit)를 설치한 뒤 ‘VLM 환경 준비’를 다시 누르세요.")
            self.log.appendPlainText(message)
            box = QMessageBox(self)
            box.setWindowTitle("VLM 환경 준비")
            box.setText(message)
            box.setInformativeText('<a href="https://www.python.org/downloads/release/python-3119/">Python 3.11 다운로드</a>')
            select = box.addButton("python.exe 선택", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() == select:
                path, _ = QFileDialog.getOpenFileName(self, "Python 3.11 x64 실행 파일 선택", "", "Python (python.exe)")
                if path:
                    self.probe_next(iter([(path,)]))
            return
        self.candidates = candidates
        self.setup_command = command
        self.log.appendPlainText("Python 확인 중 · " + " ".join(command))
        self.run_process("probe", command[0], [*command[1:], "-I", "-X", "utf8",
                                              str(self.script_dir / "setup_runtime.py"), "--check-python"])

    def run_process(self, action, program, args):
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for key in ["PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"]:
            env.remove(key)
        if action == "probe":
            env.remove("PYLAUNCHER_ALLOW_INSTALL")
            env.remove("PYLAUNCHER_ALWAYS_INSTALL")
            env.insert("PYTHON_MANAGER_AUTOMATIC_INSTALL", "false")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("HF_HUB_DISABLE_TELEMETRY", "1")
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self.drain)
        process.finished.connect(lambda code, status: self.finish(process, code))
        process.errorOccurred.connect(lambda err: self.failed(process, err))
        self.pending = b""
        self.action = action
        self.process = process
        self.model.setEnabled(False)
        for btn in self.actions:
            btn.setEnabled(False)
        self.stop.setEnabled(action not in {"setup", "probe"})
        if action == "probe":
            self.probe_ok = False
            timer = QTimer(process)
            timer.setSingleShot(True)
            timer.timeout.connect(process.kill)
            timer.start(8000)
        else:
            self.log.appendPlainText("실행 중…")
        process.start(program, args)

    def drain(self, final=False):
        if self.process is None:
            return
        lines = (self.pending + bytes(self.process.readAllStandardOutput())).split(b"\n")
        self.pending = b"" if final else lines.pop()
        for line in lines:
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                if self.action == "probe" and text == "DVS_VLM_PYTHON_OK":
                    self.probe_ok = True
                    continue
                self.log.appendPlainText(text)
                if self.action == "train" and text.startswith("RESULT "):
                    self.adapter.setText(text[7:])

    def failed(self, proc, err):
        if proc is self.process and err == QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText(proc.errorString())
            self.finish(proc, -1)

    def finish(self, proc, code):
        if proc is not self.process:
            return
        self.drain(final=True)
        self.process = None
        proc.deleteLater()
        self.model.setEnabled(True)
        for btn in self.actions:
            btn.setEnabled(True)
        self.stop.setEnabled(False)
        if self.action == "probe":
            if code == 0 and self.probe_ok:
                program, *prefix = self.setup_command
                self.run_process("setup", program, [*prefix, "-I", "-X", "utf8", "-u",
                                                   str(self.script_dir / "setup_runtime.py")])
            else:
                self.probe_next(self.candidates)
        else:
            self.log.appendPlainText("완료" if code == 0 else f"종료 코드 {code} · 위 로그를 확인하세요.")
