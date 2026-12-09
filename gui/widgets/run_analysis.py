"""Project-local comparison of saved runs in the desktop training screen."""
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFormLayout, QHeaderView,
                               QFileDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.best_metrics import metric_label
from core.run_analysis import (best_results, epoch_series, recorded_series, evaluation_scope, export_epoch_csv, history_summary,
                               result_label, run_settings, value_text)
from core.training_progress import run_description, run_model_name
from core.training_journal import recent_messages
from widgets.training_results import CHART_COLORS, HAS_MATPLOTLIB, _BaseChart


def _table():
    table = QTableWidget()
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _fill(table, headers, rows):
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = QTableWidgetItem(str(value))
            cell.setToolTip(str(value))
            table.setItem(i, j, cell)
    table.setColumnWidth(0, min(340, max(100, table.sizeHintForColumn(0) + 12)))
    for column in range(1, len(headers) - 1):
        table.setColumnWidth(column, min(300, max(145, table.sizeHintForColumn(column) + 12)))


class RunAnalysisDialog(QDialog):
    def __init__(self, project, selected=0, parent=None, *, runs=None, archive_paths=None):
        super().__init__(parent)
        self.runs = list(reversed(project.runs if runs is None else runs))
        self.archive_paths = archive_paths or {}
        self.task = project.task
        self.setWindowTitle("학습 로그 분석")
        self.resize(940, 740)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.first, self.second = QComboBox(), QComboBox()
        self.second.addItem("단일 실행 분석", None)
        for i, run in enumerate(self.runs):
            for combo in (self.first, self.second):
                combo.addItem(f"{run_model_name(run)} · {run.run_id} · {run.started_at[:16]}", i)
                combo.setItemData(combo.count() - 1, run_description(run), Qt.ItemDataRole.ToolTipRole)
        self.first.setCurrentIndex(selected)
        if len(self.runs) > 1:
            self.second.setCurrentIndex(2 if selected == 0 else 1)
        form.addRow("실행 A", self.first)
        form.addRow("실행 B", self.second)
        layout.addLayout(form)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        curves = QWidget()
        box = QVBoxLayout(curves)
        self.metric_combo = QComboBox()
        box.addWidget(self.metric_combo)
        self.chart = _BaseChart()
        self.chart.setToolTip("마름모는 이 모델의 Best 에폭에서 기록된 값입니다.")
        box.addWidget(self.chart, 2)
        self.points = _table()
        box.addWidget(self.points, 1)
        tabs.addTab(curves, "에폭별 추이")
        self.scores = _table()
        tabs.addTab(self.scores, "Best 및 클래스별 지표")
        config = QWidget()
        box = QVBoxLayout(config)
        self.only_changes = QCheckBox("서로 다른 설정만 표시")
        self.only_changes.setChecked(True)
        box.addWidget(self.only_changes)
        self.settings_table = _table()
        box.addWidget(self.settings_table)
        tabs.addTab(config, "학습 설정")
        logs = QWidget()
        box = QVBoxLayout(logs)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        box.addWidget(self.log_text)
        self.open_folder = QPushButton("실행 A의 로그 폴더 열기")
        self.open_folder.clicked.connect(self.open_log_folder)
        box.addWidget(self.open_folder)
        tabs.addTab(logs, "실행 A 로그 · 최근 200건")
        export = QPushButton("전체 실행 에폭 CSV 저장…")
        export.clicked.connect(self.save_csv)
        layout.addWidget(export, alignment=Qt.AlignmentFlag.AlignRight)
        self.first.currentIndexChanged.connect(self.refresh)
        self.second.currentIndexChanged.connect(self.refresh)
        self.metric_combo.currentIndexChanged.connect(self.draw_series)
        self.only_changes.toggled.connect(self.show_settings)
        self.refresh()

    def open_log_folder(self):
        if self.log_dir is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log_dir)))

    def save_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "전체 실행 에폭 지표 저장", "training_history.csv", "CSV (*.csv)")
        if path:
            try:
                export_epoch_csv(path, self.runs, self.archive_paths)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, "CSV 저장 오류", str(exc))

    def refresh(self):
        if self.second.currentData() == self.first.currentData():
            self.second.blockSignals(True)
            self.second.setCurrentIndex(0)
            self.second.blockSignals(False)
        indices = [self.first.currentData(), self.second.currentData()]
        self.selected = [self.runs[i] for i in dict.fromkeys(indices) if i is not None]
        first = self.selected[0]
        self.log_dir = self.archive_paths.get((first.config_snapshot.get("job_id"), first.run_id))
        self.open_folder.setEnabled(self.log_dir is not None)
        try:
            text = recent_messages(self.log_dir) if self.log_dir is not None else "이 실행의 원문 로그가 없습니다."
        except (OSError, ValueError, KeyError, TypeError) as exc:
            text = f"로그를 읽을 수 없습니다. {exc}"
        self.log_text.setPlainText(text or "아직 기록된 메시지가 없습니다.")
        self.series = []
        for run in self.selected:
            directory = self.archive_paths.get((run.config_snapshot.get("job_id"), run.run_id))
            try:
                self.series.append(recorded_series(run, directory))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.series.append(epoch_series(run))
                self.log_text.appendPlainText(f"{run.run_id} 클래스별 기록 읽기 오류: {exc}")
        self.settings = [run_settings(run) for run in self.selected]
        lines = []
        for name, run, series in zip("AB", self.selected, self.series):
            lines.append(f"{name} · {history_summary(run, series)}\n    {evaluation_scope(run, self.task)}")
        self.summary.setText("\n".join(lines))
        previous = self.metric_combo.currentData()
        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        keys = sorted(set().union(*(s.keys() for s in self.series)),
                      key=lambda key: (key not in ("val_loss", "train_loss"), key != "val_loss", key))
        if "train_loss" in keys and "val_loss" in keys:
            self.metric_combo.addItem("학습·검증 손실 함께 보기", "loss_pair")
        if not keys:
            self.metric_combo.addItem("기록된 에폭별 지표가 없습니다", None)
        for key in keys:
            self.metric_combo.addItem(metric_label(key, self.task), key)
        index = self.metric_combo.findData(previous) if previous is not None else -1
        if index >= 0:
            self.metric_combo.setCurrentIndex(index)
        self.metric_combo.blockSignals(False)
        self.draw_series()
        scores = [best_results(run, self.task) for run in self.selected]
        rows = [[result_label(k, self.task), *(value_text(s.get(k)) for s in scores)]
                for k in sorted(set().union(*(s.keys() for s in scores)))]
        _fill(self.scores, ["지표", *"AB"[:len(scores)]], rows)
        self.only_changes.setEnabled(len(self.selected) > 1)
        self.show_settings()

    def show_settings(self):
        changed = len(self.settings) == 2 and self.only_changes.isChecked()
        rows = []
        for key in sorted(set().union(*(s.keys() for s in self.settings))):
            if changed and key in self.settings[0] and key in self.settings[1] and self.settings[0][key] == self.settings[1][key]:
                continue
            rows.append([key, *(value_text(s.get(key)) if key in s else "미기록" for s in self.settings)])
        _fill(self.settings_table, ["설정", *"AB"[:len(self.settings)]], rows)

    def draw_series(self):
        key = self.metric_combo.currentData()
        lines = []
        for name, history, run, color in zip("AB", self.series, self.selected,
                                             (CHART_COLORS["train_loss"], CHART_COLORS["val_loss"])):
            metrics = ("train_loss", "val_loss") if key == "loss_pair" else (key,)
            for metric in metrics:
                label = f"{name} {metric_label(metric, self.task)}" if key == "loss_pair" else name
                style = "--" if key == "loss_pair" and metric == "train_loss" else "-"
                lines.append((label, history.get(metric, {}), run.best_epoch, color, style))
        epochs = sorted({e for _, points, _, _, _ in lines for e in points})
        _fill(self.points, ["에폭", *(line[0] for line in lines)],
              [[e, *(value_text(points.get(e)) for _, points, _, _, _ in lines)] for e in epochs])
        if not HAS_MATPLOTLIB:
            return
        ax = self.chart.ax
        ax.clear()
        self.chart._style_axes()
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch", color=CHART_COLORS["subtext"])
        for label, points, best_epoch, color, style in lines:
            if points:
                # NaN breaks the curve where the engine did not report the metric.
                ax.plot(epochs, [float("nan") if points.get(e) is None else points[e] for e in epochs],
                        color=color, linestyle=style, marker=".", label=label)
                if points.get(best_epoch) is not None:
                    ax.plot(best_epoch, points[best_epoch], marker="D", color=color, markersize=5)
        if ax.lines:
            ax.legend()
        self.chart._draw()
