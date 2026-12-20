# -*- coding: utf-8 -*-
"""F5-TTS 语音编辑 — PySide6 主界面。

版式：左侧为可滚动的步骤区（原文稿 / 改后文本左右并排），右侧为日志与成品。
所有控件都设了最小高度，窗口再小也只会出现滚动条，不会把文字压扁。
顶部提供“模型管理 / 运行环境”入口；运行环境与模型均按需在线安装 / 下载。
"""
import os
import sys
import threading

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QDragEnterEvent, QDropEvent,
                           QIcon, QPainter)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QTextBrowser,
    QTextEdit, QVBoxLayout, QWidget,
)

from . import __version__
from . import environment, models, paths, subtitles, utils as utils_mod
from .manage_dialog import ManageDialog
from .paths import resource_path
from .theme import ensure_theme
from .utils import build_diff_html, find_edit_spans, plan_edits, probe_media
from .worker import EditWorker, TranscribeWorker

# 尺寸常量：统一控件高度，避免布局把控件压扁
CTRL_H = 32          # 输入框 / 下拉框 / 普通按钮
TEXT_H = 148         # 原文稿 / 改后文本多行框
DIFF_H = 132         # 检测结果：彩色标注视图的默认高度（可拖动调整）
DIFF_MIN_H = 64      # 检测结果最小高度
DIFF_MAX_H = 640     # 检测结果最大高度
ACTION_H = 40        # 主操作按钮


def _device_status_text(ready, gpu, backend, dev=False):
    if dev:
        if gpu:
            return f"开发模式：使用项目 venv（检测到 GPU：{gpu}）"
        return "开发模式：使用项目 venv（未检测到 NVIDIA 显卡，将使用 CPU）"
    if not ready:
        return "运行环境未安装：请点击右上角“运行环境”完成安装后再开始。"
    if backend == "cuda":
        if gpu:
            return f"运行环境就绪：CUDA 版 PyTorch · GPU：{gpu}"
        return "运行环境就绪：CUDA 版 PyTorch · 未检测到 NVIDIA 显卡，将回退 CPU"
    if gpu:
        return (f"运行环境就绪：CPU 版 PyTorch · 检测到 GPU：{gpu}（可在“运行环境”中"
                "取消勾选 CPU 版后点“修复”安装 CUDA 版）")
    return "运行环境就绪：CPU 版 PyTorch · 未检测到 NVIDIA 显卡"


class _EnvSignals(QObject):
    done = Signal(bool, str, str, str)   # ready, device_text, ffmpeg_text, log_text


class DropLineEdit(QLineEdit):
    """支持拖放文件的输入框。"""
    fileDropped = None  # 由外部赋值回调

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls and self.fileDropped:
            self.fileDropped(urls[0].toLocalFile())


class ResizeHandle(QWidget):
    """可上下拖动调整上方控件高度的细横条（双击恢复默认高度）。"""

    def __init__(self, target, min_h, max_h, default_h, on_changed=None, parent=None):
        super().__init__(parent)
        self._target = target
        self._min_h = min_h
        self._max_h = max_h
        self._default_h = default_h
        self._on_changed = on_changed
        self._drag_y = None
        self._drag_h = 0
        self._hover = False
        self.setFixedHeight(14)
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip("上下拖动调整检测结果区域高度，双击恢复默认")
        self.setObjectName("resizeHandle")

    def _apply(self, height):
        height = max(self._min_h, min(self._max_h, int(height)))
        if height != self._target.height():
            self._target.setFixedHeight(height)
        return height

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_y = event.globalPosition().y()
            self._drag_h = self._target.height()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_y is not None:
            self._apply(self._drag_h + (event.globalPosition().y() - self._drag_y))
            event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag_y is not None:
            self._drag_y = None
            if self._on_changed:
                self._on_changed(self._target.height())
            event.accept()

    def mouseDoubleClickEvent(self, event):
        self._apply(self._default_h)
        if self._on_changed:
            self._on_changed(self._default_h)
        event.accept()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#7c88a6") if self._hover else QColor("#4a4f60"))
        grip_w = 46
        p.drawRoundedRect((w - grip_w) // 2, (h - 4) // 2, grip_w, 4, 2, 2)
        p.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # 主题装在 QApplication 上：只有这样，Qt 自己绘制的弹窗（QMessageBox）
        # 才会用同一套深色配色，否则会出现“白底浅字”。
        ensure_theme()
        self.setWindowTitle("F5-TTS 语音编辑 — 修复读错的词")
        icon_file = resource_path("assets", "icon.png")
        if os.path.exists(icon_file):
            self.setWindowIcon(QIcon(icon_file))
        self.setMinimumSize(1000, 660)
        self.resize(1280, 900)
        self.input_path = ""
        self.words = []          # Whisper 词级时间戳
        self.origin_text = ""
        self.parts = []          # [[start, end], ...]
        self._manual_span_error = False  # 手动时段解析失败时为 True
        self._detected_texts = None      # 上次检测改动时的 (原文稿, 改后文本)
        self._last_summary = ("muted", "尚未检测改动")
        self._subtitle_loaded = False    # 改后文本是否来自导入的字幕
        self._subtitle_auto = False      # 字幕是选文件时自动匹配的（换文件时可清掉），还是手动导入的
        self._subtitle_path = ""
        self.output_path = ""
        self._transcribe_worker = None
        self._edit_worker = None
        self._manage_dialog = None
        self._env_ready = False
        self._env_signals = None
        self._build_ui()
        self.setAcceptDrops(True)   # 支持把字幕 / 媒体文件直接拖进窗口
        self._center_on_screen()
        self._detect_env_async()

    # ---------------- 版式 ----------------
    def _build_ui(self):
        # 样式由 QApplication 统一安装（见 app/theme.py 的 ensure_theme），
        # 这里不再单独 setStyleSheet：窗口级样式会覆盖弹窗的配色。
        page = QWidget()
        page.setObjectName("page")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(10)

        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        head = QVBoxLayout()
        head.setSpacing(2)
        title = QLabel("F5-TTS 语音编辑")
        title.setProperty("role", "title")
        subtitle = QLabel("把视频 / 音频里读错的词改成正确的发音，音色、语调、语气保持不变")
        subtitle.setProperty("role", "subtitle")
        subtitle.setWordWrap(True)
        head.addWidget(title)
        head.addWidget(subtitle)
        head_row.addLayout(head, 1)

        version = QLabel(f"v{__version__}")
        version.setProperty("role", "hint")
        head_row.addWidget(version, alignment=Qt.AlignTop)
        for text, tip, tab in (
                ("模型管理", "查看、下载或删除模型文件", "models"),
                ("运行环境", "安装 / 修复运行环境（Python、PyTorch 与依赖）", "env")):
            btn = QPushButton(text)
            btn.setObjectName("flat")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, t=tab: self._open_manage(t))
            head_row.addWidget(btn, alignment=Qt.AlignTop)
        about_btn = QPushButton("关于")
        about_btn.setObjectName("flat")
        about_btn.setCursor(Qt.PointingHandCursor)
        about_btn.clicked.connect(self._on_about)
        head_row.addWidget(about_btn, alignment=Qt.AlignTop)
        outer.addLayout(head_row)

        # 运行环境状态条（未安装时高亮提示并提供入口）
        self.env_banner = QFrame()
        self.env_banner.setObjectName("notice")
        banner_row = QHBoxLayout(self.env_banner)
        banner_row.setContentsMargins(12, 7, 12, 7)
        banner_row.setSpacing(10)
        self.env_banner_label = QLabel("正在检测运行环境…")
        self.env_banner_label.setWordWrap(True)
        banner_row.addWidget(self.env_banner_label, stretch=1)
        self.env_banner_btn = QPushButton("安装运行环境")
        self.env_banner_btn.setObjectName("small")
        self.env_banner_btn.setCursor(Qt.PointingHandCursor)
        self.env_banner_btn.clicked.connect(lambda: self._open_manage("env"))
        self.env_banner_btn.setVisible(False)
        banner_row.addWidget(self.env_banner_btn)
        outer.addWidget(self.env_banner)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(12)

        # 左栏放在滚动区里：窗口变小时出现滚动条，而不是压扁控件
        left = QScrollArea()
        left.setWidgetResizable(True)
        left.setFrameShape(QFrame.NoFrame)
        left.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_body = QWidget()
        left_body.setObjectName("page")
        col = QVBoxLayout(left_body)
        col.setContentsMargins(0, 0, 8, 8)
        col.setSpacing(10)
        col.addWidget(self._group_input())
        col.addWidget(self._group_text())
        col.addWidget(self._group_settings())
        col.addLayout(self._action_row())
        col.addWidget(self._progress_block())
        col.addStretch(1)
        left.setWidget(left_body)
        left.setMinimumWidth(560)

        right = QWidget()
        right.setObjectName("page")
        rcol = QVBoxLayout(right)
        rcol.setContentsMargins(0, 0, 0, 0)
        rcol.setSpacing(10)
        rcol.addWidget(self._group_log(), 1)
        rcol.addWidget(self._group_output())
        right.setMinimumWidth(300)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([800, 440])
        outer.addWidget(splitter, 1)

        self.setCentralWidget(page)

    def _group_input(self):
        g = QGroupBox("① 选择视频 / 音频文件")
        v = QVBoxLayout(g)
        v.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.file_edit = DropLineEdit()
        self.file_edit.setPlaceholderText("把视频或音频文件拖到这里，或点右侧按钮选择…")
        self.file_edit.setMinimumHeight(CTRL_H)
        self.file_edit.fileDropped = self.set_input_file
        self.file_edit.textChanged.connect(lambda t: self.set_input_file(t, quiet=True))
        btn_browse = QPushButton("选择文件")
        btn_browse.setProperty("variant", "secondary")
        btn_browse.setMinimumHeight(CTRL_H)
        btn_browse.clicked.connect(self.browse_file)
        row.addWidget(self.file_edit, 1)
        row.addWidget(btn_browse)
        v.addLayout(row)
        self.file_info = QLabel("尚未选择文件")
        self.file_info.setProperty("role", "muted")
        self.file_info.setWordWrap(True)
        v.addWidget(self.file_info)
        return g

    def _group_text(self):
        g = QGroupBox("② 转写并修正读错的词")
        v = QVBoxLayout(g)
        v.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_transcribe = QPushButton("开始转写")
        self.btn_transcribe.setMinimumHeight(CTRL_H)
        self.btn_transcribe.clicked.connect(self.start_transcribe)
        self.btn_transcribe.setEnabled(False)
        self.whisper_combo = QComboBox()
        self.whisper_combo.addItem("small（推荐，快）", "small")
        self.whisper_combo.addItem("medium（更准，慢）", "medium")
        self.whisper_combo.setMinimumHeight(CTRL_H)
        self.whisper_combo.setMinimumWidth(170)
        row.addWidget(self.btn_transcribe)
        row.addWidget(self.whisper_combo)
        row.addStretch(1)
        v.addLayout(row)

        # 原文稿 / 改后文本并排，方便对照
        cols = QHBoxLayout()
        cols.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.setSpacing(5)
        left_lab = QLabel("原文稿（Whisper 识别结果，可修改）")
        left_lab.setProperty("role", "field")
        left_col.addWidget(left_lab)
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setProperty("role", "script")
        self.transcript_edit.setAcceptRichText(False)
        self.transcript_edit.setPlaceholderText("转写结果会显示在这里。")
        self.transcript_edit.setFixedHeight(TEXT_H)
        self.transcript_edit.textChanged.connect(self._on_origin_changed)
        left_col.addWidget(self.transcript_edit)
        cols.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(5)
        right_lab = QLabel("改后文本（只改读错的词，其余照抄）")
        right_lab.setProperty("role", "field")
        right_col.addWidget(right_lab)
        self.target_edit = QTextEdit()
        self.target_edit.setProperty("role", "script")
        self.target_edit.setAcceptRichText(False)
        self.target_edit.setPlaceholderText(
            "把读错的词改正确，或点下方“导入字幕”自动填入（也可把字幕文件拖进窗口）。")
        self.target_edit.setFixedHeight(TEXT_H)
        self.target_edit.textChanged.connect(self._on_target_changed)
        right_col.addWidget(self.target_edit)
        cols.addLayout(right_col, 1)

        v.addLayout(cols)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.btn_detect = QPushButton("检测改动")
        self.btn_detect.setProperty("variant", "secondary")
        self.btn_detect.setMinimumHeight(CTRL_H)
        self.btn_detect.clicked.connect(self.detect_spans)
        self.btn_detect.setEnabled(False)
        self.btn_import_sub = QPushButton("导入字幕")
        self.btn_import_sub.setProperty("variant", "secondary")
        self.btn_import_sub.setMinimumHeight(CTRL_H)
        self.btn_import_sub.setToolTip(
            "把字幕文件导入“改后文本”（支持 .srt / .vtt / .ass / .ssa，也可把字幕拖进窗口）\n"
            "自动识别编码和格式；选择视频时会自动匹配同名字幕")
        self.btn_import_sub.clicked.connect(self.import_subtitle)
        self.span_label = QLabel("尚未检测改动")
        self.span_label.setProperty("role", "muted")
        self.span_label.setWordWrap(True)
        row2.addWidget(self.btn_detect)
        row2.addWidget(self.btn_import_sub)
        row2.addWidget(self.span_label, 1)
        v.addLayout(row2)

        # 检测结果：以原文稿为底，用不同底色 / 字色标注改动（替代原来的时间段文本）
        self.diff_legend = QLabel(
            '<span style="color:#9195a1;">图例：</span> '
            '<span style="color:#ff9a9e; background-color:#4a2326; '
            'text-decoration:line-through;">&nbsp;原读错的字&nbsp;</span>  '
            '<span style="color:#7ee2a8; background-color:#1f3a2c; font-weight:600;">'
            '&nbsp;改后的字&nbsp;</span>  '
            '<span style="color:#8fb0ff; background-color:#23324d; '
            'text-decoration:underline;">&nbsp;同音字 / 标点（不重生成）&nbsp;</span>')
        self.diff_legend.setProperty("role", "legend")
        self.diff_legend.setTextFormat(Qt.RichText)
        self.diff_legend.setWordWrap(True)
        self.diff_legend.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.diff_legend.setVisible(False)
        v.addWidget(self.diff_legend)

        self.diff_view = QTextBrowser()
        self.diff_view.setProperty("role", "diff")
        self.diff_view.setReadOnly(True)
        self.diff_view.setOpenLinks(False)
        # 高度可调：初始用上次拖动保存的高度（默认 DIFF_H），拖动下方横条即可改变
        self.diff_view.setFixedHeight(self._saved_diff_height())
        self.diff_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.diff_view.setHtml(self._diff_placeholder_html())
        v.addWidget(self.diff_view)
        self.diff_handle = ResizeHandle(
            self.diff_view, DIFF_MIN_H, DIFF_MAX_H, DIFF_H,
            on_changed=self._save_diff_height)
        v.addWidget(self.diff_handle)

        row3 = QHBoxLayout()
        row3.setSpacing(8)
        span_lab = QLabel("手动指定时段（高级，可选；如 5.95-6.67，多个用逗号隔开）：")
        span_lab.setProperty("role", "muted")
        span_lab.setWordWrap(True)
        row3.addWidget(span_lab, 0)
        self.span_edit = QLineEdit()
        self.span_edit.setPlaceholderText("留空则用自动检测的结果")
        self.span_edit.setMinimumHeight(CTRL_H)
        self.span_edit.setMinimumWidth(200)
        self.span_edit.textChanged.connect(self._refresh_start)
        row3.addWidget(self.span_edit, 1)
        v.addLayout(row3)
        return g

    def _group_settings(self):
        g = QGroupBox("③ 设置")
        v = QVBoxLayout(g)
        v.setSpacing(8)
        self.separate_check = QCheckBox(
            "分离人声后编辑（推荐：先把人声和背景分开，只改人声，背景不动）")
        self.separate_check.setChecked(True)
        self.separate_check.toggled.connect(self._on_separate_toggled)
        v.addWidget(self.separate_check)

        row = QHBoxLayout()
        row.setSpacing(8)
        sep_lab = QLabel("人声分离模型：")
        sep_lab.setProperty("role", "muted")
        row.addWidget(sep_lab)
        self.sep_combo = QComboBox()
        for key in models.separation_model_keys():
            info = models.get_separation_info(key)
            self.sep_combo.addItem(info["label"], key)
            self.sep_combo.setItemData(self.sep_combo.count() - 1,
                                       info["desc"], Qt.ToolTipRole)
        saved = paths.get_setting("sep_model", models.DEFAULT_SEPARATION_MODEL)
        idx = self.sep_combo.findData(saved)
        if idx >= 0:
            self.sep_combo.setCurrentIndex(idx)
        self.sep_combo.setMinimumHeight(CTRL_H)
        self.sep_combo.setMinimumWidth(250)
        self.sep_combo.setToolTip("按分离效果从高到低排列；效果越好通常越慢。")
        self.sep_combo.currentIndexChanged.connect(self._on_sep_model_changed)
        row.addWidget(self.sep_combo)
        sep_manage_btn = QPushButton("管理")
        sep_manage_btn.setObjectName("small")
        sep_manage_btn.setCursor(Qt.PointingHandCursor)
        sep_manage_btn.setToolTip("下载、查看或删除分离模型")
        sep_manage_btn.clicked.connect(lambda: self._open_manage("models"))
        row.addWidget(sep_manage_btn)
        row.addStretch(1)
        v.addLayout(row)

        self.sep_desc = QLabel("")
        self.sep_desc.setProperty("role", "hint")
        self.sep_desc.setWordWrap(True)
        v.addWidget(self.sep_desc)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        dev_lab = QLabel("设备：")
        dev_lab.setProperty("role", "muted")
        row2.addWidget(dev_lab)
        self.device_combo = QComboBox()
        self.device_combo.addItem("auto（有 GPU 用 GPU，没有用 CPU）", "auto")
        self.device_combo.addItem("cuda（强制 GPU）", "cuda")
        self.device_combo.addItem("cpu（强制 CPU，较慢）", "cpu")
        saved_dev = paths.get_setting("device", "auto")
        idx = self.device_combo.findData(saved_dev)
        if idx >= 0:
            self.device_combo.setCurrentIndex(idx)
        self.device_combo.currentIndexChanged.connect(
            lambda: paths.set_setting("device", self.device_combo.currentData()))
        self.device_combo.setMinimumHeight(CTRL_H)
        self.device_combo.setMinimumWidth(260)
        row2.addWidget(self.device_combo)
        row2.addStretch(1)
        v.addLayout(row2)

        self.device_info = QLabel("正在检测运行环境…")
        self.device_info.setProperty("role", "hint")
        self.device_info.setWordWrap(True)
        v.addWidget(self.device_info)

        hint = QLabel("提示：CPU 上 10 秒音频约需几分钟；有 NVIDIA GPU 会快很多。"
                      "模型与运行环境可在右上角按需下载，无需随安装包分发。")
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self._on_sep_model_changed()
        return g

    def _action_row(self):
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_start = QPushButton("开始修复")
        self.btn_start.setProperty("variant", "primary")
        self.btn_start.setMinimumHeight(ACTION_H)
        self.btn_start.clicked.connect(self.start_edit)
        self.btn_start.setEnabled(False)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setProperty("variant", "danger")
        self.btn_cancel.setMinimumHeight(ACTION_H)
        self.btn_cancel.setMinimumWidth(110)
        self.btn_cancel.clicked.connect(self.cancel_all)
        self.btn_cancel.setEnabled(False)
        row.addWidget(self.btn_start, 1)
        row.addWidget(self.btn_cancel)
        return row

    def _progress_block(self):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(6)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setMinimumHeight(18)
        self.progress.setMaximumHeight(18)
        v.addWidget(self.progress)
        self.status_label = QLabel("就绪")
        self.status_label.setProperty("role", "muted")
        self.status_label.setWordWrap(True)
        v.addWidget(self.status_label)
        return box

    def _group_log(self):
        g = QGroupBox("运行日志")
        v = QVBoxLayout(g)
        v.setContentsMargins(8, 8, 8, 8)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMinimumHeight(160)
        self.log_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.log_edit.setPlaceholderText("转写与修复的进度会显示在这里。")
        v.addWidget(self.log_edit)
        return g

    def _group_output(self):
        g = QGroupBox("成品")
        v = QVBoxLayout(g)
        v.setSpacing(8)
        self.output_label = QLabel("尚未生成成品")
        self.output_label.setProperty("role", "muted")
        self.output_label.setWordWrap(True)
        v.addWidget(self.output_label)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_open_folder = QPushButton("打开所在文件夹")
        self.btn_open_folder.setProperty("variant", "secondary")
        self.btn_open_folder.setMinimumHeight(CTRL_H)
        self.btn_open_folder.clicked.connect(self.open_folder)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_file = QPushButton("打开成品")
        self.btn_open_file.setProperty("variant", "secondary")
        self.btn_open_file.setMinimumHeight(CTRL_H)
        self.btn_open_file.clicked.connect(self.open_file)
        self.btn_open_file.setEnabled(False)
        row.addWidget(self.btn_open_folder)
        row.addWidget(self.btn_open_file)
        row.addStretch(1)
        v.addLayout(row)
        return g

    def _center_on_screen(self):
        """窗口居中，并保证在小屏 / 高缩放下不超出可用区域。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        w = min(self.width(), int(geo.width() * 0.94))
        h = min(self.height(), int(geo.height() * 0.94))
        self.resize(max(self.minimumWidth(), w), max(self.minimumHeight(), h))
        self.move(max(geo.left(), geo.center().x() - self.width() // 2),
                  max(geo.top(), geo.center().y() - self.height() // 2))

    # ---------------- 环境检测 ----------------
    def _detect_env_async(self):
        self._env_signals = _EnvSignals(self)
        self._env_signals.done.connect(self._on_env_probed)
        threading.Thread(target=self._probe_env, daemon=True).start()

    def _probe_env(self):
        ffmpeg = utils_mod.get_ffmpeg()
        ffmpeg_ok = bool(ffmpeg) and (ffmpeg != "ffmpeg" and os.path.isfile(ffmpeg))
        ffmpeg_text = "ffmpeg 就绪" if ffmpeg_ok else "未找到 ffmpeg，请重新安装程序"
        log_text = f"ffmpeg：{ffmpeg}" if ffmpeg_ok else "警告：找不到 ffmpeg。"
        try:
            gpu = utils_mod.get_nvidia_gpu_name()
        except Exception as exc:  # noqa: BLE001
            gpu = None
            log_text += f"\n显卡检测失败：{exc}"
        try:
            ready = environment.is_ready()
        except Exception as exc:  # noqa: BLE001
            ready = False
            log_text += f"\n运行环境检测失败：{exc}"
        dev = environment.mode() == "dev"
        backend = ""
        if ready and not dev:
            try:
                backend = environment.installed_backend()
            except Exception as exc:  # noqa: BLE001
                log_text += f"\n后端检测失败：{exc}"
        device_text = _device_status_text(ready, gpu, backend, dev=dev)
        try:
            self._env_signals.done.emit(ready, device_text, ffmpeg_text, log_text)
        except RuntimeError:
            pass  # 窗口已关闭

    def _on_env_probed(self, ready, device_text, ffmpeg_text, log_text):
        self._env_ready = bool(ready)
        self.device_info.setText(device_text)
        self._update_env_banner(ready)
        self.log_edit.appendPlainText(log_text)

    def _update_env_banner(self, ready):
        if ready:
            self.env_banner_label.setText(
                "运行环境已就绪。模型可在“模型管理”中预下载，"
                "首次转写 / 修复时也会自动下载缺失模型。")
            self.env_banner_btn.setVisible(False)
            self.env_banner.setObjectName("notice")
        else:
            if environment.mode() == "dev":
                self.env_banner_label.setText(
                    "开发模式：未检测到 PyTorch。请先在项目目录运行 setup.bat 安装依赖。")
                self.env_banner_btn.setText("查看运行环境")
            else:
                self.env_banner_label.setText(
                    "首次使用：运行环境尚未安装。程序会按本机显卡安装 CPU 或 CUDA 版 "
                    "PyTorch 与 F5-TTS / Whisper / 分离依赖（CUDA 版约 5–7 GB，"
                    "CPU 版约 2–3 GB，需联网）。")
                self.env_banner_btn.setText("安装运行环境")
            self.env_banner_btn.setVisible(True)
            self.env_banner.setObjectName("noticeWarn")
        self.env_banner.style().unpolish(self.env_banner)
        self.env_banner.style().polish(self.env_banner)

    # ---------------- 模型与运行环境 ----------------
    def open_environment(self):
        """供 --setup-runtime 调用：直接打开运行环境页。"""
        self._open_manage("env")

    def _open_manage(self, tab="models"):
        if self._edit_worker is not None or self._transcribe_worker is not None:
            QMessageBox.information(self, "提示", "任务正在进行，请完成或取消后再管理模型与运行环境。")
            return
        dialog = ManageDialog(self, tab=tab)
        dialog.changed.connect(self._on_manage_changed)
        self._manage_dialog = dialog
        dialog.exec()
        self._manage_dialog = None
        self._on_manage_changed()

    def _on_manage_changed(self):
        self._on_sep_model_changed()
        self._detect_env_async()

    def _on_about(self):
        QMessageBox.about(
            self, "关于",
            f"F5-TTS 语音编辑 v{__version__}\n\n"
            "把视频 / 音频里读错的词改成正确的发音，保留音色、语调、语气。\n\n"
            "技术：Python + PySide6（Qt）\n"
            "分离：Mel-Band RoFormer / MDX23C / UVR-FT / Demucs\n"
            "编辑：F5-TTS（流匹配）+ vocos 声码器 · 转写：Whisper\n"
            "运行环境与模型按需在线安装 / 下载，安装包不再内置数 GB 运行时。")

    # ---------------- ① 输入文件 ----------------
    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频或音频文件", "",
            "媒体文件 (*.mp4 *.mov *.mkv *.webm *.mp3 *.wav *.m4a *.flac *.aac);;"
            "视频 (*.mp4 *.mov *.mkv *.webm);;音频 (*.mp3 *.wav *.m4a *.flac *.aac);;所有文件 (*)")
        if path:
            self.set_input_file(path)

    def set_input_file(self, path, quiet=False):
        path = path.strip()
        if not path or not os.path.exists(path):
            return
        if path == self.input_path:
            return
        self.input_path = path
        if self.file_edit.text() != path:
            self.file_edit.setText(path)
        try:
            info = probe_media(path)
            kind = "视频" if info["kind"] == "video" else "音频"
            extra = (f"，{info['width']}x{info['height']}，{info['fps']:.0f}fps"
                     if info["kind"] == "video" else "")
            self.file_info.setText(
                f"{kind}，时长 {info['duration']:.1f} 秒{extra}，"
                f"{'有音频' if info['has_audio'] else '无音频轨道'}")
        except Exception:
            self.file_info.setText("已选择文件（未能读取媒体信息）")
        # 选择文件后自动匹配同目录字幕，找到就导入“改后文本”
        matched = self._auto_match_subtitle(path)
        if matched:
            self.file_info.setText(
                self.file_info.text() + f"，已匹配字幕：{os.path.basename(matched)}")
        self.btn_transcribe.setEnabled(True)
        self._refresh_start()

    # ---------------- 字幕导入 ----------------
    def import_subtitle(self):
        """手动选择字幕文件导入“改后文本”。"""
        start_dir = os.path.dirname(self.input_path) if self.input_path else ""
        if not start_dir:
            try:
                start_dir = paths.get_setting("subtitle_dir", "")
            except Exception:
                start_dir = ""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择字幕文件", start_dir,
            "字幕文件 (*.srt *.vtt *.ass *.ssa);;SRT 字幕 (*.srt);;VTT 字幕 (*.vtt);;"
            "ASS / SSA 字幕 (*.ass *.ssa);;所有文件 (*)")
        if not path:
            return
        try:
            paths.set_setting("subtitle_dir", os.path.dirname(path))
        except Exception:
            pass
        self._apply_subtitle(path, auto=False)

    def _auto_match_subtitle(self, media_path):
        """媒体文件同目录有匹配字幕时自动导入；没有匹配则清掉上一个文件导入的字幕文本。"""
        found = subtitles.find_sidecar_subtitle(media_path)
        if found and self._apply_subtitle(found, auto=True):
            return found
        if self._subtitle_loaded and self._subtitle_auto:
            # 换成了没有字幕的新文件：清掉上一个文件自动匹配的改后文本，避免张冠李戴；
            # 手动导入的字幕保留不动
            self._subtitle_loaded = False
            self._subtitle_auto = False
            self._subtitle_path = ""
            self.target_edit.clear()
            self.parts = []
            self._detected_texts = None
            self.btn_import_sub.setToolTip(
                "把字幕文件导入“改后文本”（支持 .srt / .vtt / .ass / .ssa，也可把字幕拖进窗口）\n"
                "自动识别编码和格式；选择视频时会自动匹配同名字幕")
            self._set_summary("muted", "尚未检测改动")
            self._refresh_start()
        return None

    def _apply_subtitle(self, path, auto=False):
        """读取字幕并填入“改后文本”；auto=True 时失败只写日志不弹窗。"""
        try:
            info = subtitles.load_subtitle(path)
        except Exception as exc:  # noqa: BLE001
            msg = f"无法读取字幕文件：{path}\n{exc}"
            self.log_edit.appendPlainText("[字幕] " + msg)
            if not auto:
                QMessageBox.warning(self, "导入字幕失败", msg)
            return False
        text = info["text"]
        self._subtitle_loaded = True
        self._subtitle_auto = bool(auto)
        self._subtitle_path = path
        self.parts = []
        self._detected_texts = None
        self.target_edit.setPlainText(text)
        name = os.path.basename(path)
        how = "自动识别并导入" if auto else "导入"
        detail = (f"{info['format'].upper()} · {info['encoding']} · "
                  f"{info['n_cues']} 条 · {len(text)} 字")
        self.log_edit.appendPlainText(f"[字幕] 已{how}字幕：{path}（{detail}）")
        self.btn_import_sub.setToolTip(f"当前字幕：{name}\n点击可更换字幕文件")
        has_origin = bool(self.transcript_edit.toPlainText().strip())
        tail = "可点“检测改动”查看差异。" if has_origin else "转写后可点“检测改动”查看差异。"
        self._set_summary("accent" if has_origin else "muted",
                          f"已{how}字幕 {name}（{detail}），{tail}")
        self._refresh_start()
        return True

    # ---------------- ② 转写 ----------------
    def _require_env(self):
        """运行环境没装好时给出提示并打开“运行环境”页，返回 False。"""
        if environment.is_ready():
            return True
        if environment.mode() == "dev":
            QMessageBox.warning(self, "提示",
                                "开发环境缺少 PyTorch，请先运行 setup.bat 安装依赖。")
        else:
            QMessageBox.warning(self, "提示",
                                "运行环境尚未安装。请先在“运行环境”中完成安装，再开始。")
            self._open_manage("env")
        return False

    def start_transcribe(self):
        if not self.input_path:
            return
        if not self._require_env():
            return
        model = self.whisper_combo.currentData() or "small"
        self._set_busy(True)
        self.progress.setValue(0)
        self.status_label.setText("正在转写…")
        self.log_edit.appendPlainText(f"[转写] Whisper {model} 开始…")
        self._transcribe_worker = TranscribeWorker(self.input_path, model)
        self._transcribe_worker.finished.connect(self._on_transcribed)
        self._transcribe_worker.failed.connect(self._on_failed)
        self._transcribe_worker.cancelled.connect(self._on_cancelled)
        self._transcribe_worker.log.connect(lambda s: self.log_edit.appendPlainText(s))
        self._transcribe_worker.start()

    def _on_transcribed(self, transcript, words):
        self.words = words
        self.origin_text = transcript
        self.parts = []
        self._detected_texts = None
        # 已从字幕导入改后文本时保留它，只填原文稿；否则默认两栏都是转写结果
        keep_target = self._subtitle_loaded and bool(self.target_edit.toPlainText().strip())
        self.transcript_edit.setPlainText(transcript)
        if not keep_target:
            self.target_edit.setPlainText(transcript)
        self._transcribe_worker = None
        self._set_busy(False)
        if keep_target:
            self.status_label.setText(
                f"转写完成，共 {len(words)} 个词。改后文本已由字幕导入，点“检测改动”查看差异。")
            self._set_summary(
                "muted", "转写完成：改后文本来自导入的字幕，请点“检测改动”查看差异。")
        else:
            self.status_label.setText(
                f"转写完成，共 {len(words)} 个词。把“改后文本”里读错的词改正确，再点“检测改动”。")
            self._set_summary(
                "muted", "尚未检测改动：改好“改后文本”后点“检测改动”，改动会用颜色标在这里。")
        self.log_edit.appendPlainText(f"[转写] 完成：{transcript}")
        self.btn_detect.setEnabled(True)
        self._refresh_start()

    def _on_origin_changed(self):
        self.origin_text = self.transcript_edit.toPlainText().strip()
        self._render_diff()
        self._refresh_start()

    def _on_target_changed(self):
        self._render_diff()
        self._refresh_start()

    @staticmethod
    def _diff_placeholder_html():
        return ('<span style="color:#7f8492;">检测或修改文本后，这里会在原文稿上'
                '用颜色标出改动：红色删除线是原读错的字，绿色是改后的字，'
                '蓝色下划线是同音字 / 标点（发音不变，不会重生成音频）。</span>')

    @staticmethod
    def _saved_diff_height():
        """读取上次拖动保存的检测结果高度，并限制在合理范围内。"""
        try:
            height = int(paths.get_setting("diff_height", DIFF_H))
        except (TypeError, ValueError):
            height = DIFF_H
        return max(DIFF_MIN_H, min(DIFF_MAX_H, height))

    @staticmethod
    def _save_diff_height(height):
        try:
            paths.set_setting("diff_height", int(height))
        except Exception:  # noqa: BLE001
            pass

    def _render_diff(self, origin=None, target=None):
        """按当前原文稿 / 改后文本刷新彩色改动标注（以原文稿为底）。"""
        if origin is None:
            origin = self.transcript_edit.toPlainText().strip()
        if target is None:
            target = self.target_edit.toPlainText().strip()
        if not origin or not target:
            self.diff_view.setHtml(self._diff_placeholder_html())
            self.diff_legend.setVisible(False)
            return
        html, stats = build_diff_html(origin, target)
        if not stats["changed"] and not stats["neutral"]:
            self.diff_view.setHtml(
                '<span style="color:#9195a1;">两段文本相同，没有需要标注的改动。</span>')
            self.diff_legend.setVisible(False)
            return
        self.diff_view.setHtml(html)
        self.diff_legend.setVisible(True)

    def _set_summary(self, role, text):
        """更新检测结果摘要（并记住它，手动时段出错恢复后能显示回来）。"""
        self._last_summary = (role, text)
        self._set_role(self.span_label, role)
        self.span_label.setText(text)

    @staticmethod
    def _extract_mono16(path, sr=16000):
        """用内置 ffmpeg 把媒体文件转成 16k 单声道 16bit wav 并读成 int16 数组。

        界面壳没有 numpy / soundfile，用标准库 wave + array 读取，供能量包络使用。
        失败时返回 (None, sr)，调用方退回纯文本估算。
        """
        import tempfile
        import wave
        from array import array

        from .utils import get_ffmpeg, run_hidden

        tmp = os.path.join(tempfile.gettempdir(), f"f5se_spans_{os.getpid()}.wav")
        try:
            r = run_hidden([get_ffmpeg(), "-y", "-v", "error", "-i", path,
                            "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", tmp])
            if r.returncode != 0 or not os.path.isfile(tmp):
                return None, sr
            with wave.open(tmp, "rb") as handle:
                frames = handle.readframes(handle.getnframes())
            samples = array("h")
            samples.frombytes(frames)
            return samples, sr
        except Exception:
            return None, sr
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass

    # ---------------- ③ 检测改动 ----------------
    def detect_spans(self):
        origin = self.transcript_edit.toPlainText().strip()
        target = self.target_edit.toPlainText().strip()
        if not origin or not target:
            QMessageBox.warning(self, "提示", "原文稿与改后文本都不能为空。")
            return
        self._render_diff(origin, target)
        if origin == target:
            self.parts = []
            self._detected_texts = (origin, target)
            self._set_summary("muted", "两段文本完全相同，没有需要改动的词。")
            self._refresh_start()
            return
        if not self.words:
            QMessageBox.warning(self, "提示", "还没有词级时间戳，请先点“开始转写”。")
            return
        # 用原音频的能量包络精修改动时段（与修复阶段一致，避免界面显示的时段被
        # Whisper 拉长到静音里）；提取音频失败时退回纯文本 + 词时间戳估算
        audio, audio_sr = self._extract_mono16(self.input_path)
        plan = plan_edits(origin, target, self.words, pad=0.05,
                          audio=audio, sr=audio_sr)
        spans = plan.spans
        self._detected_texts = (origin, target)
        if not spans:
            self.parts = []
            if plan.inserts:
                ins = plan.inserts[0]
                self._set_summary(
                    "muted",
                    f"补写的文字「{ins['text']}」对应原声里已有的语音，无需重生成音频"
                    "（可直接修改，不必点“开始修复”）。")
            else:
                self._set_summary(
                    "muted",
                    "改动只涉及同音字或标点，发音不变，无需重生成音频"
                    "（可直接修改，不必点“开始修复”）。")
        else:
            self.parts = spans
            extra = f"，已忽略 {plan.skipped} 处同音字 / 标点" if plan.skipped else ""
            self._set_summary(
                "accent",
                f"将重生成 {len(spans)} 处发音{extra}；下方已按原文稿标出改动位置。")
        self._refresh_start()

    def _effective_parts(self):
        """优先用手动时段，其次用自动检测。

        手动时段解析失败时返回 []，不抛异常（Qt 槽里抛出的异常会被
        PySide6 静默吞掉，点“开始修复”会没有任何反应）。失败原因记在
        self._manual_span_error，调用方据此给提示。
        """
        self._manual_span_error = False
        manual = self.span_edit.text().strip()
        if manual:
            parts = []
            try:
                for item in manual.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    a, b = item.split("-")
                    start, end = float(a), float(b)
                    if start < 0 or end <= start:
                        raise ValueError("时段不合法")
                    parts.append([start, end])
            except ValueError:
                self._manual_span_error = True
                return []
            if not parts:
                self._manual_span_error = True
                return []
            return parts
        return self.parts

    def _refresh_start(self):
        parts = self._effective_parts()
        if self._manual_span_error:
            self._set_role(self.span_label, "muted")
            self.span_label.setText("手动时段格式不对，例如 5.95-6.67（多个用逗号分隔）。")
        elif self._last_summary:
            role, text = self._last_summary
            if self.span_label.text() != text:
                self._set_role(self.span_label, role)
                self.span_label.setText(text)
        ok = bool(self.input_path and self.transcript_edit.toPlainText().strip()
                  and self.target_edit.toPlainText().strip()
                  and parts)
        self.btn_start.setEnabled(ok and self._edit_worker is None)

    @staticmethod
    def _set_role(widget, role):
        """切换 QSS 属性后需要重新 polish，否则样式不会立刻刷新。"""
        if widget.property("role") == role:
            return
        widget.setProperty("role", role)
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ---------------- 设置项 ----------------
    def _on_separate_toggled(self, checked):
        self.sep_combo.setEnabled(checked)

    def _on_sep_model_changed(self, *_args):
        key = self.sep_combo.currentData()
        info = models.get_separation_info(key)
        state = "已下载" if models.sep_model_installed(key) else "首次使用时自动下载"
        self.sep_desc.setText(f"{info['desc']}  （{state}）")
        self.sep_desc.setToolTip(info["desc"])
        if key:
            try:
                paths.set_setting("sep_model", key)
            except Exception:
                pass

    # ---------------- ④ 开始修复 ----------------
    def start_edit(self):
        parts = self._effective_parts()
        if self._manual_span_error:
            QMessageBox.warning(self, "提示", "手动时段格式不对，例如 5.95-6.67（多个用逗号分隔）。")
            return
        origin = self.transcript_edit.toPlainText().strip()
        target = self.target_edit.toPlainText().strip()
        auto_spans = not self.span_edit.text().strip()
        # 检测之后又改了文本：按最新文本重新定位一次（不用重新提取音频，
        # 真正的能量包络精修会在流水线里做），避免沿用旧的改动段。
        if auto_spans and self.words and origin and target and \
                self._detected_texts != (origin, target):
            parts = find_edit_spans(origin, target, self.words, pad=0.05)
            self.parts = parts
            self._detected_texts = (origin, target)
            if not parts:
                self._set_summary(
                    "muted",
                    "改动只涉及同音字或标点，发音不变，无需重生成音频"
                    "（可直接修改，不必点“开始修复”）。")
                QMessageBox.information(
                    self, "提示", "当前改动只涉及同音字或标点，发音不变，无需重生成音频。")
                self._refresh_start()
                return
        if not parts:
            QMessageBox.warning(self, "提示", "请先点“检测改动”，或在“手动指定时段”里填写要改的时间段。")
            return
        if not self._require_env():
            return
        device = self.device_combo.currentData() or "auto"
        separate = self.separate_check.isChecked()
        sep_model = self.sep_combo.currentData() if separate else None
        out_dir = os.path.dirname(os.path.abspath(self.input_path))
        self._set_busy(True)
        self.progress.setValue(0)
        self.status_label.setText("正在修复…（首次运行需下载模型，请耐心等）")
        self.log_edit.appendPlainText(
            f"[修复] 改动时段：{parts}（{'自动定位，修复时按实际语音精修' if auto_spans else '手动指定'}），"
            f"设备：{device}，分离模型：{sep_model if separate else '不分离'}")
        self._edit_worker = EditWorker(
            self.input_path, origin, target, parts, out_dir,
            separate=separate, device=device, words=self.words, sep_model=sep_model,
            auto_spans=auto_spans)
        self._edit_worker.finished.connect(self._on_edit_done)
        self._edit_worker.failed.connect(self._on_failed)
        self._edit_worker.cancelled.connect(self._on_cancelled)
        self._edit_worker.log.connect(lambda s: self.log_edit.appendPlainText(s))
        self._edit_worker.progress.connect(self._on_progress)
        self._edit_worker.start()

    def _on_progress(self, value, text):
        self.progress.setValue(int(value * 100))
        self.status_label.setText(text)

    def _on_edit_done(self, out_path):
        self.output_path = out_path
        self._edit_worker = None
        self._set_busy(False)
        self.progress.setValue(100)
        self.status_label.setText("完成")
        self._set_role(self.output_label, "accent")
        self.output_label.setText(f"成品：{out_path}")
        self.btn_open_folder.setEnabled(True)
        self.btn_open_file.setEnabled(True)
        self.log_edit.appendPlainText(f"[完成] {out_path}")
        QMessageBox.information(self, "完成", f"修复完成！\n\n成品：\n{out_path}")

    def _on_failed(self, msg):
        self._transcribe_worker = None
        self._edit_worker = None
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("失败")
        self.log_edit.appendPlainText("[失败] " + msg)
        QMessageBox.critical(self, "失败", "运行失败：\n\n" + msg[:1500])

    def _on_cancelled(self):
        """取消完成：恢复界面并清理线程引用。"""
        self._transcribe_worker = None
        self._edit_worker = None
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("已取消")
        self.log_edit.appendPlainText("[取消] 已停止当前任务")

    def cancel_all(self):
        """请求取消：终止子进程并等线程退出。"""
        running = False
        for w in (self._transcribe_worker, self._edit_worker):
            if w is not None and w.isRunning():
                w.cancel()
                running = True
        self.btn_cancel.setEnabled(False)
        self.status_label.setText("正在取消…" if running else "已取消")
        if not running:
            self._on_cancelled()

    # ---------------- 拖放导入 ----------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        """把字幕拖进窗口即导入“改后文本”；把视频 / 音频拖进来等同选择文件。"""
        if self._edit_worker is not None or self._transcribe_worker is not None:
            return
        dropped = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not dropped:
            return
        media_exts = (".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".flac", ".aac")
        media = next((p for p in dropped if p.lower().endswith(media_exts)), None)
        sub = next((p for p in dropped if p.lower().endswith(subtitles.SUBTITLE_EXTS)), None)
        if media:
            self.set_input_file(media)
        if sub:
            self._apply_subtitle(sub, auto=False)
        event.acceptProposedAction()

    def closeEvent(self, event):
        """关窗口时先请求取消，避免残留子进程。"""
        for w in (self._transcribe_worker, self._edit_worker):
            if w is not None and w.isRunning():
                w.cancel()
                w.wait(5000)
        super().closeEvent(event)

    def _set_busy(self, busy):
        """运行中禁用输入，避免中途改文件或改文本导致结果混乱。"""
        for w in (self.file_edit, self.whisper_combo, self.device_combo,
                  self.separate_check, self.span_edit,
                  self.transcript_edit, self.target_edit):
            w.setEnabled(not busy)
        self.sep_combo.setEnabled(not busy and self.separate_check.isChecked())
        self.btn_transcribe.setEnabled(not busy and bool(self.input_path))
        self.btn_detect.setEnabled(not busy and bool(self.words))
        self.btn_import_sub.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        if busy:
            self.btn_start.setEnabled(False)
            self.btn_open_folder.setEnabled(False)
            self.btn_open_file.setEnabled(False)
        else:
            self._refresh_start()

    # ---------------- 成品 ----------------
    def open_folder(self):
        if self.output_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.output_path)))

    def open_file(self):
        if self.output_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.output_path))


def main():
    from PySide6.QtCore import QTimer

    app = QApplication(sys.argv)
    app.setApplicationName("F5-TTS 语音编辑")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("F5SpeechEdit")
    app.setWindowIcon(QIcon(resource_path("assets", "icon.png")))
    # 必须在建窗口之前：QMessageBox 等 Qt 自带弹窗只认应用级调色板/样式
    ensure_theme(app)
    w = MainWindow()
    w.show()
    if "--setup-runtime" in sys.argv:
        QTimer.singleShot(200, w.open_environment)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
