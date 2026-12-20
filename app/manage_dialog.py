# -*- coding: utf-8 -*-
"""模型管理与运行环境窗口（独立页面）。

两个页签：
- 模型管理：语音编辑（F5-TTS 权重 / vocos / 词表）、语音识别（Whisper）、
  人声分离（RoFormer / MDX23C / UVR-FT / Demucs）的下载、删除与目录迁移；
- 运行环境：检测、安装、修复与卸载独立 Python 3.11 + PyTorch + 依赖。

耗时操作（下载、pip 安装）在后台线程执行，通过 Qt 信号回传进度与日志，
窗口保持响应，可随时取消。样式由应用级主题统一提供，这里不单独设样式表。
"""
import os
import threading

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from . import environment
from . import models
from . import paths
from . import utils as utils_mod


class TaskSignals(QObject):
    log = Signal(str)
    progress = Signal(int, str)
    done = Signal(object)
    error = Signal(str)
    cancelled = Signal()
    finished = Signal()


class BackgroundTask:
    """在守护线程里执行 fn(log, progress, cancel_event)，结果通过信号回传。"""

    def __init__(self, fn):
        self.signals = TaskSignals()
        self.cancel_event = threading.Event()
        self._fn = fn
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def cancel(self):
        self.cancel_event.set()

    def _run(self):
        try:
            result = self._fn(self.signals.log.emit, self.signals.progress.emit,
                               self.cancel_event)
        except Exception as exc:  # noqa: BLE001 - 统一显示给用户
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.error.emit(str(exc))
        else:
            self.signals.done.emit(result)
        finally:
            self.signals.finished.emit()


class DetailsDialog(QDialog):
    """模型文件详情窗口（普通对话框，不播放系统提示音）。"""

    def __init__(self, title, text, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(560, 420)
        icon_path = paths.resource_path("assets", "icon.png")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)
        body = QTextEdit()
        body.setObjectName("log")
        body.setReadOnly(True)
        body.setPlainText(text)
        layout.addWidget(body, stretch=1)
        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        layout.addLayout(footer)


class ModelRow(QFrame):
    """一个模型条目：名称、说明、状态与下载 / 删除按钮。"""

    action_requested = Signal(object, str)

    def __init__(self, entry, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("modelRow")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(7)

        head = QHBoxLayout()
        head.setSpacing(8)
        name = QLabel(entry["name"])
        name.setObjectName("cardTitle")
        head.addWidget(name)
        if entry.get("required"):
            head.addWidget(self._tag("必需", "tagGold"))
        if entry.get("quality"):
            head.addWidget(self._tag(f"质量 {entry['quality']}", "tag"))
        if entry.get("speed"):
            head.addWidget(self._tag(f"速度 {entry['speed']}", "tag"))
        head.addStretch(1)
        self.status_label = QLabel("")
        head.addWidget(self.status_label)
        layout.addLayout(head)

        desc = QLabel(entry["desc"])
        desc.setObjectName("hint")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("cardHint")
        self.meta_label.setWordWrap(True)
        foot.addWidget(self.meta_label, stretch=1)
        self.details_btn = QPushButton("详情")
        self.details_btn.setObjectName("small")
        self.details_btn.setCursor(Qt.PointingHandCursor)
        self.details_btn.clicked.connect(self._show_details)
        foot.addWidget(self.details_btn)
        self.action_btn = QPushButton("")
        self.action_btn.setObjectName("small")
        self.action_btn.setCursor(Qt.PointingHandCursor)
        self.action_btn.clicked.connect(self._on_action)
        foot.addWidget(self.action_btn)
        layout.addLayout(foot)
        self.refresh()

    @staticmethod
    def _tag(text, kind):
        label = QLabel(text)
        label.setObjectName(kind)
        return label

    def refresh(self):
        installed = models.entry_installed(self.entry)
        expected = models.entry_expected_size(self.entry)
        if installed:
            self.status_label.setText(
                f"已安装 · {utils_mod.format_size(models.entry_size(self.entry))}")
            self.status_label.setObjectName("statusOk")
            self.action_btn.setText("删除")
            self.action_btn.setObjectName("danger")
        else:
            self.status_label.setText(f"未安装 · 约 {utils_mod.format_size(expected)}")
            self.status_label.setObjectName("statusOff")
            self.action_btn.setText("下载")
            self.action_btn.setObjectName("actionPrimary")
        self.action_btn.style().unpolish(self.action_btn)
        self.action_btn.style().polish(self.action_btn)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        files = "、".join(item["name"] for item in self.entry["files"])
        self.meta_label.setText(f"文件：{files}")

    def set_busy(self, busy, text=""):
        self.action_btn.setEnabled(not busy)
        self.details_btn.setEnabled(not busy)
        if busy and text:
            self.status_label.setText(text)
            self.status_label.setObjectName("statusOff")

    def _on_action(self):
        action = "delete" if models.entry_installed(self.entry) else "download"
        self.action_requested.emit(self.entry, action)

    def _show_details(self):
        lines = [self.entry["desc"], "", f"存放目录：{models.entry_dir(self.entry)}"]
        for item, path in zip(self.entry["files"], models.entry_paths(self.entry)):
            exists = os.path.isfile(path)
            state = utils_mod.format_size(os.path.getsize(path)) if exists else "未下载"
            lines.append(f"· {item['name']}  ({state})")
        lines.append("")
        lines.append("模型权重由发布方提供，请遵守各自的许可与使用条款。")
        dialog = DetailsDialog(self.entry["name"], "\n".join(lines), self)
        dialog.exec()
        dialog.deleteLater()


class ModelTab(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._task = None
        self._busy_entry = None
        self._rows = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.summary_label = QLabel("")
        self.summary_label.setObjectName("hint")
        self.summary_label.setWordWrap(True)
        head.addWidget(self.summary_label, stretch=1)
        open_btn = QPushButton("打开目录")
        open_btn.setObjectName("small")
        open_btn.setCursor(Qt.PointingHandCursor)
        open_btn.clicked.connect(self._open_folder)
        head.addWidget(open_btn)
        change_btn = QPushButton("更改目录…")
        change_btn.setObjectName("small")
        change_btn.setCursor(Qt.PointingHandCursor)
        change_btn.setToolTip("把模型目录改到其它磁盘，已下载的模型会自动迁移")
        change_btn.clicked.connect(self._change_folder)
        head.addWidget(change_btn)
        refresh_btn = QPushButton("刷新")
        refresh_btn.setObjectName("small")
        refresh_btn.setCursor(Qt.PointingHandCursor)
        refresh_btn.clicked.connect(self.refresh)
        head.addWidget(refresh_btn)
        layout.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self.rows_layout = QVBoxLayout(content)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(8)
        scroll.setWidget(content)
        layout.addWidget(scroll, stretch=1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        footer.addWidget(self.progress, stretch=1)
        self.status_label = QLabel("")
        self.status_label.setObjectName("hint")
        footer.addWidget(self.status_label)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("small")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel)
        footer.addWidget(self.cancel_btn)
        layout.addLayout(footer)

        self._build_rows()
        self.refresh()

    def _build_rows(self):
        for row in self._rows:
            row.deleteLater()
        self._rows = []
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        def add_group(text):
            label = QLabel(text)
            label.setObjectName("sectionTitle")
            label.setContentsMargins(2, 6, 0, 0)
            self.rows_layout.addWidget(label)

        add_group("语音编辑（必需）")
        for entry in models.MODEL_CATALOG:
            if entry["group"] == "edit":
                self._add_row(entry)
        add_group("语音识别（Whisper 转写）")
        for entry in models.MODEL_CATALOG:
            if entry["group"] == "asr":
                self._add_row(entry)
        add_group("人声分离（按质量从高到低）")
        for entry in models.MODEL_CATALOG:
            if entry["group"] == "separation":
                self._add_row(entry)
        self.rows_layout.addStretch(1)

    def _add_row(self, entry):
        row = ModelRow(entry)
        row.action_requested.connect(self._on_action)
        self.rows_layout.addWidget(row)
        self._rows.append(row)

    def refresh(self):
        total = models.total_size()
        self.summary_label.setText(
            f"模型目录：{models.models_root()}\n"
            f"已占用 {utils_mod.format_size(total)}；下载的模型可在断网后离线使用。")
        for row in self._rows:
            row.refresh()

    def _open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(models.models_root()))

    def _change_folder(self):
        if self._task is not None:
            return
        current = models.models_root()
        path = QFileDialog.getExistingDirectory(self, "选择模型目录", current)
        if not path:
            return
        if os.path.normcase(os.path.abspath(path)) == \
                os.path.normcase(os.path.abspath(current)):
            return
        ret = QMessageBox.question(
            self, "更改模型目录",
            f"将把模型目录从：\n{current}\n\n迁移到：\n{path}\n\n"
            "已下载的模型会自动移动；迁移失败会回滚到原目录。继续吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return
        self._set_all_busy("迁移模型目录…")

        def work(log, progress, cancel_event):
            return models.set_models_root(
                path, on_log=log, on_progress=progress, cancel_event=cancel_event)

        self._start_task(work, "迁移模型目录")

    def _set_all_busy(self, text):
        self._busy_entry = None
        for row in self._rows:
            row.set_busy(True, "")
        self.status_label.setText(text)

    def _on_action(self, entry, action):
        if self._task is not None:
            return
        if action == "delete":
            self._delete(entry)
        else:
            self._download(entry)

    def _delete(self, entry):
        ret = QMessageBox.question(
            self, "删除模型",
            f"确定删除“{entry['name']}”吗？\n"
            "删除后下次使用需要重新下载（可能需要数 GB 流量）。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return
        try:
            models.delete_entry(entry)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "删除失败", str(exc))
            return
        self.refresh()
        self.changed.emit()

    def _download(self, entry):
        self._set_busy(entry, f"准备下载 {entry['name']}…")

        def work(log, progress, cancel_event):
            def on_progress(done, total):
                if total:
                    pct = int(done * 100 / total)
                    progress(pct, f"下载 {entry['name']}  "
                                  f"{utils_mod.format_size(done)} / "
                                  f"{utils_mod.format_size(total)}")
            models.ensure_entry(entry["id"], on_log=log, on_progress=on_progress,
                                cancel_event=cancel_event)
            return entry

        self._start_task(work, f"下载 {entry['name']}")

    def _start_task(self, work, title):
        task = BackgroundTask(work)
        self._task = task
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status_label.setText(title)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        task.signals.progress.connect(self._on_progress)
        task.signals.log.connect(self._on_log)
        task.signals.done.connect(self._on_done)
        task.signals.error.connect(self._on_error)
        task.signals.cancelled.connect(self._on_cancelled)
        task.signals.finished.connect(self._on_finished)
        task.start()

    def _set_busy(self, entry, text):
        self._busy_entry = entry
        for row in self._rows:
            row.set_busy(True, text if row.entry is entry else "")
        self.status_label.setText(text)

    def _on_progress(self, pct, text):
        self.progress.setValue(int(pct))
        self.status_label.setText(text)

    def _on_log(self, text):
        self.status_label.setText(str(text)[-160:])

    def _on_done(self, entry):
        self.progress.setValue(100)
        self.status_label.setText("完成")
        self.refresh()
        self.changed.emit()

    def _on_error(self, message):
        self.progress.setVisible(False)
        self.status_label.setText("失败")
        QMessageBox.critical(self, "操作失败", message[-2000:])
        self.refresh()

    def _on_cancelled(self):
        self.progress.setVisible(False)
        self.status_label.setText("已取消")
        self.refresh()

    def _on_finished(self):
        self._task = None
        self._busy_entry = None
        self.cancel_btn.setVisible(False)
        self.progress.setVisible(False)
        for row in self._rows:
            row.set_busy(False)
        self.status_label.setText("")

    def _cancel(self):
        if self._task is not None:
            self.status_label.setText("正在取消…")
            self.cancel_btn.setEnabled(False)
            self._task.cancel()

    def busy(self):
        return self._task is not None

    def cancel(self):
        if self._task is not None:
            self._task.cancel()

    def detach(self):
        if self._task is not None:
            self._task.signals.blockSignals(True)
            self._task.cancel()


class EnvironmentTab(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._task = None
        self._task_kind = None
        self._size_task = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        card = QFrame()
        card.setObjectName("modelRow")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(6)
        title_row = QHBoxLayout()
        title = QLabel("运行环境")
        title.setObjectName("cardTitle")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.state_label = QLabel("")
        self.state_label.setObjectName("statusOff")
        title_row.addWidget(self.state_label)
        card_layout.addLayout(title_row)
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("hint")
        self.detail_label.setWordWrap(True)
        card_layout.addWidget(self.detail_label)
        self.path_label = QLabel("")
        self.path_label.setObjectName("cardHint")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        card_layout.addWidget(self.path_label)
        self.size_label = QLabel("")
        self.size_label.setObjectName("cardHint")
        card_layout.addWidget(self.size_label)
        layout.addWidget(card)

        self.cpu_check = QCheckBox("使用 CPU 版 PyTorch（体积更小，不安装 CUDA 组件）")
        self.cpu_check.setToolTip(
            "勾选后即使检测到 NVIDIA 显卡也安装 CPU 版，适合显存较小或只想节省空间的用户。")
        self.cpu_check.toggled.connect(self.refresh)
        layout.addWidget(self.cpu_check)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.install_btn = QPushButton("安装运行环境")
        self.install_btn.setCursor(Qt.PointingHandCursor)
        self.install_btn.clicked.connect(self._install)
        btn_row.addWidget(self.install_btn)
        self.verify_btn = QPushButton("检测")
        self.verify_btn.setObjectName("small")
        self.verify_btn.setCursor(Qt.PointingHandCursor)
        self.verify_btn.clicked.connect(self._verify)
        btn_row.addWidget(self.verify_btn)
        self.uninstall_btn = QPushButton("卸载")
        self.uninstall_btn.setObjectName("danger")
        self.uninstall_btn.setCursor(Qt.PointingHandCursor)
        self.uninstall_btn.clicked.connect(self._uninstall)
        btn_row.addWidget(self.uninstall_btn)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("small")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch(1)
        open_btn = QPushButton("打开目录")
        open_btn.setObjectName("small")
        open_btn.setCursor(Qt.PointingHandCursor)
        open_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(environment.runtime_dir())))
        btn_row.addWidget(open_btn)
        layout.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        log_title = QLabel("安装日志")
        log_title.setObjectName("hint")
        layout.addWidget(log_title)
        self.log_edit = QTextEdit()
        self.log_edit.setObjectName("log")
        self.log_edit.setReadOnly(True)
        self.log_edit.setPlaceholderText("安装 / 检测日志会显示在这里…")
        layout.addWidget(self.log_edit, stretch=1)

        self.refresh()

    def refresh(self):
        info = environment.probe()
        self.cpu_check.setEnabled(info["mode"] == "packaged")
        if info["mode"] == "dev":
            self.state_label.setText("开发模式")
            self.state_label.setObjectName("statusOff")
            self.detail_label.setText(
                "源码运行：使用项目 venv。请在项目目录运行 setup.bat 安装依赖；"
                "安装版会在此处按本机显卡安装独立运行环境。")
            self.path_label.setText(f"当前解释器：{info['python']}")
            self.size_label.setText("")
            self.install_btn.setText("安装运行环境")
            self.install_btn.setEnabled(False)
            self.verify_btn.setEnabled(True)
            self.uninstall_btn.setEnabled(False)
        elif info["ready"]:
            backend = "CUDA 12.1" if info["backend"] == "cuda" else "CPU"
            gpu = info["gpu"]
            if info["backend"] == "cuda":
                device_note = (f"GPU：{gpu}" if gpu
                               else "未检测到 NVIDIA 显卡，修复会回退到 CPU")
            elif gpu:
                device_note = (f"GPU：{gpu}（当前为 CPU 版 PyTorch；"
                               "如需 GPU 加速，请确认未勾选 CPU 版后点“修复”）")
            else:
                device_note = "未检测到 NVIDIA 显卡"
            parts = [f"计算后端：{backend}", device_note]
            if info["torch_version"]:
                parts.append(f"PyTorch {info['torch_version']}")
            if info["python_version"]:
                parts.append(f"Python {info['python_version']}")
            self.state_label.setText("就绪")
            self.state_label.setObjectName("statusOk")
            self.detail_label.setText(" · ".join(parts))
            self.path_label.setText(f"安装位置：{info['path']}")
            self.install_btn.setText("修复")
            self.install_btn.setEnabled(True)
            self.verify_btn.setEnabled(True)
            self.uninstall_btn.setEnabled(True)
        else:
            self.state_label.setText("未安装")
            self.state_label.setObjectName("statusOff")
            gpu = info["gpu"]
            if self.cpu_check.isChecked():
                plan = "已选择 CPU 版"
                size_hint = "约 2–3 GB"
            elif gpu:
                plan = f"检测到 {gpu}，将安装 CUDA 12.1 版"
                size_hint = "约 5–7 GB"
            else:
                plan = "未检测到 NVIDIA 显卡，将安装 CPU 版"
                size_hint = "约 2–3 GB"
            self.detail_label.setText(
                f"{plan} PyTorch 2.5.1、F5-TTS、Whisper 与分离依赖（{size_hint}，需联网）。"
                "安装完成后即可开始转写与修复。")
            self.path_label.setText(f"安装位置：{info['path']}")
            self.install_btn.setText("安装运行环境")
            self.install_btn.setEnabled(True)
            self.verify_btn.setEnabled(False)
            self.uninstall_btn.setEnabled(os.path.isdir(environment.runtime_dir()))
        self.state_label.style().unpolish(self.state_label)
        self.state_label.style().polish(self.state_label)
        self._refresh_size()

    def _refresh_size(self):
        if self._size_task is not None:
            return
        path = environment.runtime_dir()
        if not os.path.isdir(path):
            self.size_label.setText("")
            return
        task = BackgroundTask(lambda log, progress, cancel: environment.disk_usage())
        self._size_task = task

        def done(size):
            self.size_label.setText(f"占用空间：{utils_mod.format_size(size)}")

        def finished():
            self._size_task = None

        task.signals.done.connect(done)
        task.signals.finished.connect(finished)
        task.start()

    def _install(self):
        if self._task is not None:
            return
        if environment.is_ready():
            ret = QMessageBox.question(
                self, "修复运行环境",
                "修复会删除并重新安装运行环境（模型文件不受影响），继续吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                return
        use_cpu = self.cpu_check.isChecked()
        self.log_edit.clear()
        self._start_task(
            lambda log, progress, cancel: environment.install(
                "auto", use_cpu=use_cpu, on_log=log, on_progress=progress,
                cancel_event=cancel),
            "安装运行环境", "install")

    def _verify(self):
        if self._task is not None:
            return
        self._start_task(
            lambda log, progress, cancel: environment.verify(on_log=log),
            "检测运行环境", "verify")

    def _uninstall(self):
        if self._task is not None:
            return
        ret = QMessageBox.question(
            self, "卸载运行环境",
            "确定删除运行环境吗？模型文件会保留。\n"
            "卸载后需要重新安装才能继续转写与修复。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return
        self._start_task(
            lambda log, progress, cancel: environment.uninstall(
                on_log=log, cancel_event=cancel),
            "卸载运行环境", "uninstall")

    def _start_task(self, work, title, kind="install"):
        task = BackgroundTask(work)
        self._task = task
        self._task_kind = kind
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.log_edit.clear()
        self.log_edit.append(title + "…")
        self.install_btn.setEnabled(False)
        self.verify_btn.setEnabled(False)
        self.uninstall_btn.setEnabled(False)
        self.cpu_check.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        task.signals.progress.connect(self._on_progress)
        task.signals.log.connect(self._on_log)
        task.signals.done.connect(self._on_done)
        task.signals.error.connect(self._on_error)
        task.signals.cancelled.connect(self._on_cancelled)
        task.signals.finished.connect(self._on_finished)
        task.start()

    def _cancel(self):
        if self._task is not None:
            self.log_edit.append("正在取消…")
            self.cancel_btn.setEnabled(False)
            self._task.cancel()

    def _on_progress(self, pct, text):
        self.progress.setValue(int(pct))
        self.log_edit.append(f"[{int(pct)}%] {text}")

    def _on_log(self, text):
        self.log_edit.append(str(text))
        document = self.log_edit.document()
        if document.blockCount() > 1500:
            cursor = self.log_edit.textCursor()
            cursor.movePosition(cursor.Start)
            cursor.movePosition(cursor.Down, cursor.KeepAnchor,
                                document.blockCount() - 1500)
            cursor.removeSelectedText()

    def _on_done(self, result):
        self.progress.setValue(100)
        if self._task_kind == "install":
            self.log_edit.append("运行环境已就绪，现在可以开始转写与修复了。")
            self.changed.emit()
            self.refresh()
        elif self._task_kind == "uninstall":
            self.log_edit.append("运行环境已卸载，模型文件已保留。")
            self.size_label.setText("")
            self.changed.emit()
            self.refresh()
        else:
            # verify() 返回 (ok, output, torch, cuda)
            ok, output, torch_version, cuda_version = result
            self.log_edit.append("")
            if ok:
                self.log_edit.append(
                    f"检测通过：PyTorch {torch_version}（{cuda_version}）")
            else:
                self.log_edit.append("检测失败：")
                self.log_edit.append(output[-1500:])

    def _on_error(self, message):
        self.progress.setVisible(False)
        self.log_edit.append("")
        self.log_edit.append("失败：" + message[-2000:])
        QMessageBox.critical(self, "操作失败", message[-2000:])
        self.refresh()

    def _on_cancelled(self):
        self.progress.setVisible(False)
        self.log_edit.append("已取消。")
        self.refresh()

    def _on_finished(self):
        self._task = None
        self._task_kind = None
        self.progress.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.refresh()

    def busy(self):
        return self._task is not None

    def cancel(self):
        if self._task is not None:
            self._task.cancel()

    def detach(self):
        if self._task is not None:
            self._task.signals.blockSignals(True)
            self._task.cancel()
        if self._size_task is not None:
            self._size_task.signals.blockSignals(True)


class ManageDialog(QDialog):
    changed = Signal()

    def __init__(self, parent=None, tab="models"):
        super().__init__(parent)
        self.setWindowTitle("模型与运行环境")
        icon_path = paths.resource_path("assets", "icon.png")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.setMinimumSize(760, 620)
        self.resize(840, 700)
        self._closed = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        head = QHBoxLayout()
        title = QLabel("模型与运行环境")
        title.setObjectName("cardTitle")
        head.addWidget(title)
        head.addStretch(1)
        layout.addLayout(head)

        self.tabs = QTabWidget()
        self.model_tab = ModelTab()
        self.env_tab = EnvironmentTab()
        self.tabs.addTab(self.model_tab, "模型管理")
        self.tabs.addTab(self.env_tab, "运行环境")
        layout.addWidget(self.tabs, stretch=1)

        self.model_tab.changed.connect(self.changed)
        self.env_tab.changed.connect(self.changed)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.close)
        footer.addWidget(close_btn)
        layout.addLayout(footer)

        self.show_tab(tab)

    def show_tab(self, tab):
        self.tabs.setCurrentIndex(1 if tab == "env" else 0)
        self._on_tab_changed(self.tabs.currentIndex())

    def _on_tab_changed(self, index):
        if index == 1:
            self.env_tab.refresh()

    def _confirm_close(self):
        if self.model_tab.busy() or self.env_tab.busy():
            ret = QMessageBox.question(
                self, "确认", "有下载或安装任务正在进行，确定取消并关闭吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                return False
            self.model_tab.cancel()
            self.env_tab.cancel()
        self.model_tab.detach()
        self.env_tab.detach()
        return True

    def closeEvent(self, event):
        if not self._confirm_close():
            event.ignore()
            return
        self._closed = True
        event.accept()

    def reject(self):
        if not self._confirm_close():
            return
        self._closed = True
        super().reject()
