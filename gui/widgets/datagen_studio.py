"""Data Gen (신규) 화면: 어떤 이미지든 학습 → 유사 이미지 · 지정 불량 생성 → 검수 → 프로젝트에 추가.

    ① 데이터   이미지 폴더 / 현재 프로젝트(분류·탐지·분할·이상검출) 가져오기, 만들고 싶은 불량만 라벨링
    ② 학습     픽셀 확산 생성 모델 (사전학습 가중치·별도 Python 환경 불필요, GPU 권장)
    ③ 생성     유사 이미지(실제 이미지 변형 / 처음부터) · 불량(자동 배치 / 직접 그린 영역)
    ④ 결과     미리보기(불량 윤곽), 승인·제외, 프로젝트 작업 종류에 맞춰 추가

    계산(학습·생성)은 앱과 분리된 작업 프로세스에서 한다 (webapp.worker gen_studio_*).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import uuid

import cv2
import numpy as np
from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from gen.diffgen.workspace import Workspace, read_image, write_png


def _pixmap(image, label=None, size=200):
    """미리보기: 불량 라벨 윤곽을 빨간 선으로."""
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    if label is not None and label.any():
        contours, _ = cv2.findContours(((label > 0) & (label != 255)).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(view, contours, -1, (0, 0, 255), max(1, view.shape[1] // 300))
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimage).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class DataGenStudio(QWidget):
    generation_finished = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project, self.ws, self._job, self._job_kind = None, None, None, ""
        self.regions = []                                   # 직접 그린 불량 영역 요청
        layout = QVBoxLayout(self)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Data Gen</b> · 어떤 이미지든 학습해 유사 이미지와 원하는 불량을 생성 "
                              "(작업 종류·클래스 무관)"), 1)
        self.summary = QLabel()
        head.addWidget(self.summary)
        layout.addLayout(head)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._build_data()
        self._build_train()
        self._build_generate()
        self._build_results()
        self.progress = QProgressBar()
        self.message = QLabel("프로젝트를 여세요")
        self.message.setWordWrap(True)
        bottom = QHBoxLayout()
        bottom.addWidget(self.progress, 1)
        self.stop_btn = self._button("작업 중단", self.stop)
        self.stop_btn.setEnabled(False)
        bottom.addWidget(self.stop_btn)
        layout.addLayout(bottom)
        layout.addWidget(self.message)
        self.setEnabled(False)

    # ── 공통 ──────────────────────────────────────────────
    def _button(self, title, callback):
        button = QPushButton(title)
        button.clicked.connect(lambda _=False: self._guard(callback))
        return button

    def _guard(self, callback):
        try:
            return callback()
        except Exception as exc:                                       # 화면에 원인 표시
            self.message.setText(f"⚠ {exc}")

    def set_project(self, project):
        if self._job is not None:
            return
        self.project = project
        self.ws = Workspace.for_project(project) if project is not None else None
        self.setEnabled(project is not None)
        self.regions = []
        if project is not None:
            self.refresh()
            self.message.setText(f"작업 공간: {self.ws.root}")

    def refresh(self):
        if self.ws is None:
            return
        self.ws = Workspace(self.ws.root)
        s = self.ws.summary()
        self.summary.setText(f"이미지 {s['images']} (학습 {s['train']} · 검증 {s['val']}) · 라벨 {s['labeled']} · "
                             f"불량 클래스 {s['classes']} · 이미지 클래스 {s['image_classes']}")
        self.class_list.setText(" · ".join(f"{i + 1} {n}" for i, n in enumerate(self.ws.classes)) or "(없음)")
        self.table.setRowCount(0)
        for entry in self.ws.images:
            row = self.table.rowCount()
            self.table.insertRow(row)
            defects = int(entry.get("defects") or 0) if entry.get("mask") else 0
            cells = [Path(entry["path"]).name, "학습" if entry["split"] == "train" else "검증",
                     entry.get("image_class") or "", str(defects) if defects else ""]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, entry["id"])
                item.setToolTip(entry["path"])
                self.table.setItem(row, column, item)
        self._refresh_runs()
        self._refresh_batches()
        self.image_class_combo.clear()
        self.image_class_combo.addItem("지정 안 함", "")
        for name in self.ws.image_classes:
            self.image_class_combo.addItem(name, name)
        self.defect_class_list.clear()
        for name in self.ws.classes:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.defect_class_list.addItem(item)

    def selected_ids(self):
        return list(dict.fromkeys(self.table.item(i.row(), 0).data(Qt.UserRole)
                                  for i in self.table.selectedIndexes()))

    # ── ① 데이터 ──────────────────────────────────────────
    def _build_data(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        row.addWidget(self._button("폴더 추가 (학습)", lambda: self.add_folder("train")))
        row.addWidget(self._button("폴더 추가 (검증)", lambda: self.add_folder("val")))
        row.addWidget(self._button("현재 프로젝트 가져오기", self.import_project))
        row.addStretch(1)
        row.addWidget(self._button("학습/검증 바꾸기", self.toggle_split))
        row.addWidget(self._button("선택 삭제", self.remove_selected))
        layout.addLayout(row)
        classes = QHBoxLayout()
        classes.addWidget(QLabel("불량 클래스:"))
        self.class_list = QLabel()
        classes.addWidget(self.class_list, 1)
        self.class_edit = QLineEdit()
        self.class_edit.setPlaceholderText("새 불량 이름 (예: 미세크랙, 이물, 찍힘 — 자유)")
        classes.addWidget(self.class_edit)
        classes.addWidget(self._button("클래스 추가", self.add_class))
        layout.addLayout(classes)
        hint = QLabel("라벨이 없는 이미지는 '유사 이미지' 학습에 쓰입니다. 만들고 싶은 미세 불량은 이미지를 열어 "
                      "그 영역만 칠하세요 (정밀하지 않아도 되며 원본 이미지는 바뀌지 않습니다).")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["이미지", "구분", "이미지 클래스", "불량 라벨 수"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._guard(lambda: self.label_image(
            self.table.item(r, 0).data(Qt.UserRole))))
        layout.addWidget(self.table, 1)
        label_row = QHBoxLayout()
        label_row.addWidget(self._button("선택 이미지 불량 라벨링 (더블클릭)", lambda: self.label_image(
            (self.selected_ids() or [None])[0])))
        label_row.addStretch(1)
        layout.addLayout(label_row)
        self.tabs.addTab(page, "① 데이터")

    def add_folder(self, split):
        folder = QFileDialog.getExistingDirectory(self, "학습할 이미지 폴더")
        if folder:
            added = self.ws.add_folder(folder, split=split)
            self.refresh()
            self.message.setText(f"{added}장 추가 ({'학습' if split == 'train' else '검증'})")

    def import_project(self):
        added = self.ws.import_project(self.project)
        self.refresh()
        self.message.setText(f"현재 프로젝트({self.project.task})에서 {added}장 가져옴 "
                             "(분할 마스크·탐지 상자는 불량 라벨로, 분류 폴더는 이미지 클래스로)")

    def add_class(self):
        name = self.class_edit.text().strip()
        if not name:
            raise ValueError("불량 클래스 이름을 입력하세요")
        self.ws.add_class(name)
        self.class_edit.clear()
        self.refresh()

    def toggle_split(self):
        ids = self.selected_ids()
        if not ids:
            raise ValueError("이미지를 선택하세요")
        first = self.ws.find(ids[0])["split"]
        self.ws.set_split(ids, "val" if first == "train" else "train")
        self.refresh()

    def remove_selected(self):
        ids = self.selected_ids()
        if ids and QMessageBox.question(self, "삭제", f"{len(ids)}장을 작업 공간에서 뺄까요? (원본 파일은 그대로)") \
                == QMessageBox.Yes:
            self.ws.remove(ids)
            self.refresh()

    def _annotate(self, image_path, label, on_save):
        from PIL import Image
        from core.mask_annotations import MaskDocument
        from widgets.segmentation_annotation import SegmentationAnnotationDialog
        names = ["background"] + self.ws.classes
        height, width = label.shape
        document = MaskDocument.from_image(Image.fromarray(label), width, height, len(names))

        def save(payload):
            on_save(MaskDocument.from_payload(payload, width, height, len(names)).render())
        SegmentationAnnotationDialog(str(image_path), names, document, save, self).exec()

    def label_image(self, image_id):
        if not image_id:
            raise ValueError("이미지를 선택하세요")
        if not self.ws.classes:
            raise ValueError("먼저 불량 클래스를 추가하세요 (이름은 자유)")
        entry = self.ws.find(image_id)
        image = read_image(entry["path"])
        label = self.ws.read_label(entry, image.shape)
        self._annotate(entry["path"], label, lambda pixels: self.ws.save_label(image_id, pixels))
        self.refresh()

    # ── ② 학습 ────────────────────────────────────────────
    def _build_train(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.patch_combo = QComboBox()
        for size in (64, 96, 128, 192, 256):
            self.patch_combo.addItem(f"{size} px", size)
        self.patch_combo.setCurrentIndex(2)
        self.patch_combo.setToolTip("학습·생성 창 크기 (원본 해상도). 미세 불량은 128, 넓은 질감·배열을 닮게 하려면 256")
        self.size_combo = QComboBox()
        for title, base in (("작게 (빠름)", 32), ("기본", 64), ("크게", 96)):
            self.size_combo.addItem(title, base)
        self.size_combo.setCurrentIndex(1)
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(100, 500000)
        self.steps_spin.setSingleStep(1000)
        self.steps_spin.setValue(20000)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(1e-5, 1e-2)
        self.lr_spin.setSingleStep(1e-4)
        self.lr_spin.setValue(2e-4)
        self.device_combo = QComboBox()
        for title, value in (("자동 (GPU 우선)", "auto"), ("GPU", "cuda"), ("CPU", "cpu")):
            self.device_combo.addItem(title, value)
        self.resume_check = QCheckBox("선택한 학습 이어서 (last.pt)")
        form.addRow("패치 크기:", self.patch_combo)
        form.addRow("모델 크기:", self.size_combo)
        form.addRow("학습 step:", self.steps_spin)
        form.addRow("배치:", self.batch_spin)
        form.addRow("학습률:", self.lr_spin)
        form.addRow("장치:", self.device_combo)
        form.addRow("", self.resume_check)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.train_btn = self._button("학습 시작", self.start_training)
        row.addWidget(self.train_btn)
        row.addStretch(1)
        layout.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        self.tabs.addTab(page, "② 학습")

    def _refresh_runs(self):
        current = self.model_combo.currentData() if hasattr(self, "model_combo") else None
        self.model_combo.clear()
        runs = sorted((self.ws.root / "runs").glob("*/best.pt"), reverse=True) if self.ws else []
        for path in runs:
            self.model_combo.addItem(path.parent.name, str(path))
        if current:
            index = self.model_combo.findData(current)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)

    def start_training(self):
        if not any(e["split"] == "train" for e in self.ws.images):
            raise ValueError("학습 이미지가 없습니다 (① 데이터에서 폴더 추가)")
        resume = self.resume_check.isChecked()
        if resume:
            if not self.model_combo.currentData():
                raise ValueError("이어할 학습을 ③ 생성 탭의 모델 목록에서 선택하세요")
            run = Path(self.model_combo.currentData()).parent.name
        else:
            run = datetime.now().strftime("%y%m%d_%H%M%S")
        settings = {"patch": self.patch_combo.currentData(), "base": self.size_combo.currentData(),
                    "steps": self.steps_spin.value(), "batch": self.batch_spin.value(), "lr": self.lr_spin.value(),
                    "device": self.device_combo.currentData(), "resume": resume}
        self.log.clear()
        self._launch("gen_studio_train", {"run": run, "settings": settings}, "학습 중…")

    # ── ③ 생성 ────────────────────────────────────────────
    def _build_generate(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.model_combo = QComboBox()
        form.addRow("생성 모델:", self.model_combo)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("불량 생성 (지정 영역에만)", "defect")
        self.mode_combo.addItem("유사 이미지 생성", "similar")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        form.addRow("생성 종류:", self.mode_combo)
        self.base_edit = QLineEdit()
        self.base_edit.setPlaceholderText("바탕/참조 이미지 (비우면 ① 데이터에서 선택한 이미지)")
        browse = QHBoxLayout()
        browse.addWidget(self.base_edit, 1)
        browse.addWidget(self._button("파일 선택", self.pick_bases))
        form.addRow("이미지:", browse)
        # 불량
        self.place_combo = QComboBox()
        self.place_combo.addItem("자동 배치 (학습한 실제 불량 모양)", "auto")
        self.place_combo.addItem("직접 그린 영역", "drawn")
        form.addRow("불량 위치:", self.place_combo)
        self.defect_class_list = QListWidget()
        self.defect_class_list.setMaximumHeight(90)
        form.addRow("불량 클래스:", self.defect_class_list)
        self.per_image_spin = QSpinBox()
        self.per_image_spin.setRange(1, 50)
        self.per_image_spin.setValue(3)
        form.addRow("이미지당 불량 수:", self.per_image_spin)
        draw = QHBoxLayout()
        draw.addWidget(self._button("바탕 이미지에 영역 그리기", self.draw_regions))
        draw.addWidget(self._button("그린 영역 비우기", self.clear_regions))
        self.region_label = QLabel("그린 영역 0개")
        draw.addWidget(self.region_label)
        form.addRow("", draw)
        # 유사 이미지
        self.source_combo = QComboBox()
        self.source_combo.addItem("실제 이미지 변형 (배치 유지, 세부 변화)", "variation")
        self.source_combo.addItem("처음부터 (질감 유사, 배치 자유)", "noise")
        form.addRow("유사 방식:", self.source_combo)
        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(0.05, 1.0)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setValue(0.3)
        self.strength_spin.setToolTip("클수록 원본과 많이 달라짐 (1.0 = 처음부터와 같음). 0.2~0.35 권장: 0.5 이상은 규칙 배치가 끊길 수 있음.\n"
                                      "참조에 불량 라벨이 있으면 그 불량은 그대로 두고 라벨도 함께 옮깁니다.")
        form.addRow("변형 강도:", self.strength_spin)
        self.image_class_combo = QComboBox()
        form.addRow("이미지 클래스:", self.image_class_combo)
        size = QHBoxLayout()
        self.width_spin, self.height_spin = QSpinBox(), QSpinBox()
        for spin, value in ((self.width_spin, 512), (self.height_spin, 512)):
            spin.setRange(32, 16384)
            spin.setValue(value)
            size.addWidget(spin)
        form.addRow("처음부터 크기 (가로·세로):", size)
        # 공통
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 1000)
        self.count_spin.setValue(8)
        form.addRow("생성 개수:", self.count_spin)
        self.sample_steps = QSpinBox()
        self.sample_steps.setRange(5, 1000)
        self.sample_steps.setValue(50)
        self.sample_steps.setToolTip("많을수록 품질↑ 시간↑")
        form.addRow("생성 단계:", self.sample_steps)
        self.guidance_spin = QDoubleSpinBox()
        self.guidance_spin.setRange(0.0, 10.0)
        self.guidance_spin.setSingleStep(0.25)
        self.guidance_spin.setValue(1.5)
        self.guidance_spin.setToolTip("클래스 특징 강도 (1 = 학습 그대로, 클수록 뚜렷)")
        form.addRow("클래스 강도:", self.guidance_spin)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2 ** 31 - 1)
        form.addRow("시드:", self.seed_spin)
        layout.addLayout(form)
        self.generate_btn = self._button("생성", self.start_generation)
        layout.addWidget(self.generate_btn)
        layout.addStretch(1)
        self.tabs.addTab(page, "③ 생성")
        self._mode_changed()

    def _mode_changed(self, *_):
        defect = self.mode_combo.currentData() == "defect"
        for widget in (self.place_combo, self.defect_class_list, self.per_image_spin, self.region_label):
            widget.setEnabled(defect)
        for widget in (self.source_combo, self.strength_spin, self.image_class_combo, self.width_spin,
                       self.height_spin):
            widget.setEnabled(not defect)
        self.guidance_spin.setValue(1.5 if defect else 1.0)

    def pick_bases(self):
        files, _ = QFileDialog.getOpenFileNames(self, "바탕/참조 이미지", "",
                                                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if files:
            self.base_edit.setText(";".join(files))

    def _bases(self):
        text = self.base_edit.text().strip()
        if text:
            return [p for p in text.split(";") if p]
        return [self.ws.find(i)["path"] for i in self.selected_ids()]

    def draw_regions(self):
        bases = self._bases()
        if not bases:
            raise ValueError("영역을 그릴 바탕 이미지를 고르세요 (파일 선택 또는 ① 데이터에서 선택)")
        if not self.ws.classes:
            raise ValueError("불량 클래스가 없습니다")
        base = bases[0]
        image = read_image(base)
        blank = np.zeros(image.shape[:2], np.uint8)

        def save(pixels):
            folder = self.ws.root / "requests"
            for value in np.unique(pixels):
                if value in (0, 255):
                    continue
                path = folder / f"{uuid.uuid4().hex[:12]}.png"
                write_png(path, ((pixels == value) * 255).astype(np.uint8))
                self.regions.append({"base": base, "mask": str(path), "class": self.ws.classes[int(value) - 1]})
            self.region_label.setText(f"그린 영역 {len(self.regions)}개")
        self._annotate(base, blank, save)
        self.place_combo.setCurrentIndex(1)

    def clear_regions(self):
        self.regions = []
        self.region_label.setText("그린 영역 0개")

    def start_generation(self):
        model = self.model_combo.currentData()
        if not model:
            raise ValueError("생성 모델이 없습니다 (② 학습 먼저)")
        mode = self.mode_combo.currentData()
        request = {"mode": mode, "count": self.count_spin.value(), "steps": self.sample_steps.value(),
                   "guidance": self.guidance_spin.value(), "seed": self.seed_spin.value()}
        if mode == "defect":
            if self.place_combo.currentData() == "drawn":
                if not self.regions:
                    raise ValueError("그린 영역이 없습니다")
                request["regions"] = list(self.regions)
            else:
                bases = self._bases()
                if not bases:
                    raise ValueError("불량을 넣을 바탕 이미지를 고르세요")
                request.update(bases=bases, per_image=self.per_image_spin.value(),
                               classes=[self.defect_class_list.item(i).text()
                                        for i in range(self.defect_class_list.count())
                                        if self.defect_class_list.item(i).checkState() == Qt.Checked])
        else:
            if self.source_combo.currentData() == "variation":
                references = self._bases()
                if not references:
                    raise ValueError("변형할 실제 이미지를 고르세요")
                request.update(references=references, strength=self.strength_spin.value())
            else:
                request["size"] = [self.width_spin.value(), self.height_spin.value()]
            request["image_class"] = self.image_class_combo.currentData() or None
        self._launch("gen_studio_generate", {"model": model, "request": request}, "생성 중…")

    # ── ④ 결과 ────────────────────────────────────────────
    def _build_results(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.batch_combo = QComboBox()
        self.batch_combo.currentIndexChanged.connect(lambda *_: self._guard(self.show_batch))
        row.addWidget(QLabel("생성 묶음:"))
        row.addWidget(self.batch_combo, 1)
        layout.addLayout(row)
        self.gallery = QListWidget()
        self.gallery.setViewMode(QListWidget.IconMode)
        self.gallery.setIconSize(QSize(200, 200))
        self.gallery.setResizeMode(QListWidget.Adjust)
        self.gallery.setSelectionMode(QAbstractItemView.ExtendedSelection)
        layout.addWidget(self.gallery, 1)
        actions = QHBoxLayout()
        actions.addWidget(self._button("승인", lambda: self.review("approved")))
        actions.addWidget(self._button("제외", lambda: self.review("rejected")))
        actions.addStretch(1)
        self.split_combo = QComboBox()
        self.split_combo.addItem("학습(train)에 추가", "train")
        self.split_combo.addItem("검증(val)에 추가", "val")
        actions.addWidget(self.split_combo)
        actions.addWidget(self._button("승인 항목을 프로젝트에 추가", self.publish))
        layout.addLayout(actions)
        self.tabs.addTab(page, "④ 결과")

    def _refresh_batches(self):
        current = self.batch_combo.currentData()
        self.batch_combo.blockSignals(True)
        self.batch_combo.clear()
        for path in sorted((self.ws.root / "batches").glob("*/batch.json"), reverse=True):
            self.batch_combo.addItem(path.parent.name, str(path.parent))
        index = self.batch_combo.findData(current) if current else 0
        self.batch_combo.setCurrentIndex(max(0, index))
        self.batch_combo.blockSignals(False)
        self.show_batch()

    def show_batch(self):
        from gen.diffgen.publish import load_batch
        self.gallery.clear()
        folder = self.batch_combo.currentData()
        if not folder:
            return
        batch = load_batch(folder)
        mark = {"approved": "✔ ", "rejected": "✖ ", "pending": ""}
        for item in batch["items"]:
            image = read_image(Path(folder) / item["image"])
            label = cv2.imdecode(np.fromfile(str(Path(folder) / item["mask"]), np.uint8), cv2.IMREAD_UNCHANGED)
            defects = ", ".join(sorted({d["class_name"] for d in item["defects"]}))
            entry = QListWidgetItem(QIcon(_pixmap(image, label)),
                                    f"{mark.get(item['status'], '')}{item['id']}\n{defects or item.get('mode', '')}")
            entry.setData(Qt.UserRole, item["id"])
            self.gallery.addItem(entry)

    def review(self, status):
        from gen.diffgen.publish import set_status
        ids = [i.data(Qt.UserRole) for i in self.gallery.selectedItems()]
        if not ids:
            raise ValueError("결과를 선택하세요")
        set_status(self.batch_combo.currentData(), ids, status)
        self.show_batch()

    def publish(self):
        from gen.diffgen.publish import load_batch, publish, published_in
        folder = self.batch_combo.currentData()
        if not folder:
            raise ValueError("생성 묶음이 없습니다")
        ids = [i["id"] for i in load_batch(folder)["items"]
               if i["status"] == "approved" and not published_in(i, self.project)]
        if not ids:
            raise ValueError("승인했고 아직 이 프로젝트에 추가하지 않은 항목이 없습니다")
        split = self.split_combo.currentData()
        if QMessageBox.question(self, "프로젝트에 추가",
                                f"{len(ids)}개를 현재 프로젝트({self.project.task})의 {split}에 추가할까요? "
                                "(기존 파일은 덮어쓰지 않습니다)") != QMessageBox.Yes:
            return
        written = publish(folder, self.project, ids, split=split)
        self.show_batch()
        self.message.setText(f"프로젝트에 {len(ids)}개 추가 (파일 {len(written)}개)")
        self.generation_finished.emit(len(ids))

    # ── 작업 프로세스 ─────────────────────────────────────
    def _launch(self, kind, payload, text):
        from core.desktop_jobs import DesktopJob
        from webapp.storage import project_view
        if self._job is not None:
            raise RuntimeError("다른 Data Gen 작업이 진행 중입니다")
        self._job_kind = kind
        self._job = DesktopJob(kind, {**payload, "project": project_view(self.project)}, self)
        self._job.event.connect(self._on_event)
        self._job.failed.connect(lambda error: self.message.setText(f"⚠ {error}"))
        self._job.completed.connect(self._on_completed)
        self._job.finished.connect(self._on_finished)
        for widget in (self.train_btn, self.generate_btn):
            widget.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setValue(0)
        self.message.setText(text)
        self._job.start()

    def stop(self):
        if self._job is not None:
            self._job.stop()
            self.message.setText("중단 요청…")

    def _on_event(self, name, args):
        if name == "progress_updated" and args and args[1]:
            self.progress.setValue(round(100 * args[0] / args[1]))
        elif name == "log_message" and args:
            self.log.appendPlainText(str(args[0]))

    def _on_completed(self, result):
        status = (result or {}).get("status")
        output = (result or {}).get("output") or {}
        if status == "completed" and self._job_kind == "gen_studio_generate":
            self.message.setText(f"생성 완료: {output.get('count', 0)}장 → ④ 결과에서 검수하세요")
            self.refresh()
            self.tabs.setCurrentIndex(3)
        elif status == "completed":
            self.message.setText("학습 완료: ③ 생성에서 모델을 고르세요")
            self.refresh()
        elif status == "cancelled":
            self.message.setText("중단했습니다 (학습은 이어학습으로 계속 가능)")
            self.refresh()
        elif result and result.get("error"):
            self.message.setText(f"⚠ {result['error']}")

    def _on_finished(self):
        self._job = None
        for widget in (self.train_btn, self.generate_btn):
            widget.setEnabled(True)
        self.stop_btn.setEnabled(False)
