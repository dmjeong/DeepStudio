from math import ceil, floor

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QGraphicsScene, QGraphicsView, QLabel,
                               QRubberBand, QVBoxLayout)


class RegionView(QGraphicsView):
    box_changed = Signal(object)

    def __init__(self, scene):
        super().__init__(scene)
        self.start = None
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, self.viewport())

    def update_box(self, pos):
        self.band.setGeometry(QRect(self.start, pos).normalized())
        a, b = self.mapToScene(self.start), self.mapToScene(pos)
        bounds = self.sceneRect()
        box = (max(0, floor(min(a.x(), b.x()))), max(0, floor(min(a.y(), b.y()))),
               min(int(bounds.width()), ceil(max(a.x(), b.x()))), min(int(bounds.height()), ceil(max(a.y(), b.y()))))
        valid = pos != self.start and box[2] > box[0] and box[3] > box[1]
        self.box_changed.emit(box if valid else None)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.position().toPoint()
            self.update_box(self.start)
            self.band.show()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.update_box(event.position().toPoint())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.start is not None and event.button() == Qt.MouseButton.LeftButton:
            self.update_box(event.position().toPoint())
            self.start = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class VlmRegionDialog(QDialog):
    """Select a crop in the same EXIF-oriented pixel space as the worker."""
    def __init__(self, path, parent):
        super().__init__(parent)
        self.setWindowTitle("검사할 영역을 드래그하세요")
        self.resize(800, 620)
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        pixmap = QPixmap.fromImage(reader.read())
        if pixmap.isNull():
            raise ValueError("이미지를 열 수 없습니다: " + str(path))
        self.box = None
        self.scene = QGraphicsScene(self)
        self.scene.addPixmap(pixmap)
        self.view = RegionView(self.scene)
        self.view.box_changed.connect(self.select)
        self.label = QLabel("마우스로 검사할 영역을 드래그하세요.")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        layout = QVBoxLayout(self)
        for w in (self.view, self.label, self.buttons):
            layout.addWidget(w)

    def showEvent(self, event):
        super().showEvent(event)
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def select(self, box):
        self.box = box
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(box is not None)
        self.label.setText(str(box or "이미지 안에서 선택하세요."))
