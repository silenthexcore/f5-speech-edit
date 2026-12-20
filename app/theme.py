# -*- coding: utf-8 -*-
"""统一主题：深色 QPalette + 应用级 QSS。

为什么要放在应用级而不是主窗口级：
`QMessageBox` 是 Qt 自己绘制的弹窗，它的文字标签是普通 `QLabel`。主窗口上设置
`QLabel { color: 浅色 }` 之后，弹窗文字会跟着变浅，但弹窗背景仍由系统样式
绘制成浅色（#efefef），于是变成“白底白字”，对比度约 1:1，几乎看不清。
把样式装到 QApplication 上，再显式给 QDialog / QMessageBox 指定深色背景，
两边的配色才会一致。
"""
import os

from PySide6.QtGui import QColor, QPalette

# 配色
BG = "#1b1c21"          # 窗口底
PANEL = "#23242b"       # 卡片 / 弹窗底
FIELD = "#2a2b33"       # 输入框底
BORDER = "#3a3b45"
TEXT = "#eceef2"
TEXT_STRONG = "#ffffff"
TEXT_MUTED = "#9195a1"
TEXT_FIELD = "#b9bcc6"
ACCENT = "#5b8cff"

STYLE = """
* {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 10pt;
}
QMainWindow, QWidget#page, QScrollArea, QSplitter { background: #1b1c21; }
QScrollArea { border: none; }

QGroupBox {
    background: #23242b;
    border: 1px solid #31323a;
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 14px 12px 14px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #8fb0ff;
    font-weight: bold;
}

/* ---- 弹窗（提示 / 错误 / 完成 / 文件对话框）----
   Qt 自己绘制的弹窗背景来自调色板/样式，不会继承主窗口的深色底；
   而 QSS 里 `QLabel { color: 浅色 }` 会让弹窗文字变浅，于是出现“白底浅字”。
   这里显式给弹窗指定深色背景，保证文字与背景都是深色主题。 */
QDialog, QMessageBox, QInputDialog {
    background-color: #23242b;
    color: #eceef2;
}
QMessageBox QLabel, QDialog QLabel {
    color: #eceef2;
    background: transparent;
}
/* 正文（标题那行）提亮加粗，和下面的详细说明分层 */
QMessageBox QLabel#qt_msgbox_label {
    color: #ffffff;
    font-weight: bold;
}
/* 详细信息（异常堆栈、路径等）：次要色，仍满足对比度要求 */
QMessageBox QLabel#qt_msgbox_informativelabel {
    color: #c3c7d1;
}
QMessageBox QTextEdit {
    background: #1b1c21;
    color: #d8dbe3;
    border: 1px solid #3a3b45;
    border-radius: 6px;
}
QDialogButtonBox { background: transparent; }
/* 弹窗里非默认按钮（如“隐藏详情…”）用次要样式，默认按钮保持蓝色主色 */
QMessageBox QPushButton:!default,
QDialogButtonBox QPushButton:!default {
    background: #2f3039;
    border: 1px solid #3a3b45;
    color: #e6e7eb;
    font-weight: normal;
}
QMessageBox QPushButton:!default:hover,
QDialogButtonBox QPushButton:!default:hover { background: #3a3b45; }

QLabel { color: #e6e7eb; background: transparent; }
QLabel[role="muted"] { color: #9195a1; }
QLabel[role="accent"] { color: #8fb0ff; font-weight: bold; }
QLabel[role="title"] { font-size: 17pt; font-weight: bold; color: #ffffff; }
QLabel[role="subtitle"] { color: #9195a1; }
QLabel[role="hint"] { color: #9195a1; font-size: 9pt; }
QLabel[role="field"] { color: #c6cad4; font-size: 10pt; font-weight: 600; }
QLabel[role="legend"] { color: #9195a1; font-size: 9pt; background: transparent; }

QLineEdit, QComboBox {
    background: #2a2b33;
    border: 1px solid #3a3b45;
    border-radius: 6px;
    padding: 0 10px;
    min-height: 30px;
    color: #eceef2;
    selection-background-color: #3b5bdb;
}
QLineEdit:focus, QComboBox:focus { border-color: #5b8cff; }
QLineEdit:disabled, QComboBox:disabled { color: #7b7f8a; }
QComboBox::drop-down { border: none; background: transparent; width: 26px; }
/* 自定义箭头图片：Fusion 自带的小三角在深色底上几乎看不见 */
QComboBox::down-arrow { image: url("{arrow}"); width: 20px; height: 20px; }
QComboBox QAbstractItemView {
    background: #2a2b33; border: 1px solid #3a3b45;
    selection-background-color: #3b5bdb; color: #eceef2;
}

QTextEdit, QPlainTextEdit {
    background: #2a2b33;
    border: 1px solid #3a3b45;
    border-radius: 6px;
    padding: 8px;
    color: #eceef2;
    selection-background-color: #3b5bdb;
}
QTextEdit:focus, QPlainTextEdit:focus { border-color: #5b8cff; }
QPlainTextEdit[readOnly="true"] { background: #202127; color: #b9bcc6; }
/* 原文稿 / 改后文本：字号略大于正文、内边距稍宽，方便阅读和逐字修改 */
QTextEdit[role="script"] {
    background: #2d2e38;
    border: 1px solid #42444f;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 11pt;
    color: #f3f5f9;
}
QTextEdit[role="script"]:focus { border-color: #5b8cff; }
QTextEdit[role="script"]:disabled { background: #26272e; color: #8f939e; }
/* 检测改动结果：以原文稿为底的彩色标注视图 */
QTextBrowser[role="diff"] {
    background: #202127;
    border: 1px solid #34353f;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12pt;
    color: #d7dae2;
    selection-background-color: #3b5bdb;
    selection-color: #ffffff;
}

QPushButton {
    background: #5b8cff;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 0 18px;
    min-height: 30px;
    font-weight: bold;
}
QPushButton:hover { background: #6f9bff; }
QPushButton:pressed { background: #4a78e0; }
QPushButton:disabled { background: #33343c; color: #777b86; }
QPushButton[variant="secondary"] {
    background: #2f3039; border: 1px solid #3a3b45; color: #e6e7eb;
}
QPushButton[variant="secondary"]:hover { background: #3a3b45; }
QPushButton[variant="secondary"]:disabled { color: #777b86; }
QPushButton[variant="danger"] { background: #c0433a; }
QPushButton[variant="danger"]:hover { background: #d24d43; }
QPushButton[variant="danger"]:disabled { background: #33343c; color: #777b86; }
QPushButton[variant="primary"] { min-height: 38px; font-size: 11pt; }

/* 弹窗按钮统一宽度，避免中文按钮被挤成一条 */
QMessageBox QPushButton, QDialogButtonBox QPushButton { min-width: 76px; }

QProgressBar {
    background: #2a2b33; border: 1px solid #3a3b45; border-radius: 6px;
    min-height: 18px; max-height: 18px; text-align: center; color: #cfd2da;
}
QProgressBar::chunk { background: #5b8cff; border-radius: 5px; }

QCheckBox { color: #e6e7eb; spacing: 8px; min-height: 24px; }
QCheckBox::indicator { width: 16px; height: 16px; }

QScrollBar:vertical {
    background: transparent; width: 12px; margin: 2px;
}
QScrollBar::handle:vertical {
    background: #3f414c; border-radius: 5px; min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #4d5060; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal {
    background: transparent; height: 12px; margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #3f414c; border-radius: 5px; min-width: 30px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: #2b2c34; }

QToolTip {
    background: #2a2b33; color: #eceef2;
    border: 1px solid #3a3b45; padding: 4px 6px;
}

/* ---- 模型与运行环境窗口（独立页面） ---- */
QFrame#modelRow {
    background: #2a2b33;
    border: 1px solid #3a3b45;
    border-radius: 10px;
}
QLabel#cardTitle { font-size: 10.5pt; font-weight: bold; color: #ffffff; }
QLabel#cardHint { color: #9195a1; font-size: 9pt; }
QLabel#hint { color: #9195a1; font-size: 9pt; }
QLabel#sectionTitle { color: #8fb0ff; font-size: 9.5pt; font-weight: bold; }
QLabel#statusOk { color: #7ee2a8; font-size: 9pt; font-weight: bold; }
QLabel#statusOff { color: #9195a1; font-size: 9pt; }
QLabel#tag {
    background: #2f3b55; color: #9cc4ff; border-radius: 8px;
    padding: 1px 7px; font-size: 8.5pt;
}
QLabel#tagGold {
    background: #3a3220; color: #e3c26a; border-radius: 8px;
    padding: 1px 7px; font-size: 8.5pt;
}
QFrame#notice {
    background: #1e2a3f; border: 1px solid #2f4468; border-radius: 8px;
}
QFrame#notice QLabel { color: #a9c7f0; }
QFrame#noticeWarn {
    background: #2b2418; border: 1px solid #5a4626; border-radius: 8px;
}
QFrame#noticeWarn QLabel { color: #e3b877; }
QPushButton#small {
    background: #2f3039; border: 1px solid #3a3b45; color: #e6e7eb;
    padding: 0 12px; min-height: 26px; font-size: 9pt; font-weight: normal;
}
QPushButton#small:hover { background: #3a3b45; }
QPushButton#small:disabled {
    background: #2a2b33; color: #6b6f7a; border-color: #33343c;
}
QPushButton#flat {
    background: transparent; border: none; color: #9195a1;
    padding: 0 8px; min-height: 26px; font-weight: normal;
}
QPushButton#flat:hover { color: #ffffff; background: transparent; }
QPushButton#actionPrimary {
    background: #5b8cff; color: #ffffff; padding: 0 14px;
    min-height: 26px; font-size: 9pt;
}
QPushButton#actionPrimary:hover { background: #6f9bff; }
QPushButton#actionPrimary:disabled { background: #33343c; color: #777b86; }
QPushButton#danger {
    background: #3a2a2c; border: 1px solid #5a3438; color: #ff9a9e;
    padding: 0 14px; min-height: 26px; font-size: 9pt; font-weight: normal;
}
QPushButton#danger:hover { background: #4a3235; }
QPushButton#danger:disabled {
    background: #2a2325; border-color: #3a2c2e; color: #7a5c5e;
}
QTextEdit#log, QPlainTextEdit#log {
    background: #1b1c21; border: 1px solid #3a3b45; border-radius: 8px;
    color: #c9d1d9; font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 9pt;
}
QTabWidget::pane {
    border: 1px solid #3a3b45; border-radius: 8px; top: -1px;
    background: #23242b;
}
QTabBar::tab {
    background: #1b1c21; color: #9195a1; border: 1px solid #3a3b45;
    border-bottom: none; border-top-left-radius: 8px; border-top-right-radius: 8px;
    padding: 7px 18px; margin-right: 4px;
}
QTabBar::tab:selected { background: #23242b; color: #ffffff; font-weight: bold; }
QTabBar::tab:hover { color: #ffffff; }
"""


def dark_palette():
    """深色 QPalette：让 Qt 自己绘制的控件（弹窗、菜单、滚动条等）也用深色。"""
    p = QPalette()
    c = QColor

    p.setColor(QPalette.Window, c(BG))
    p.setColor(QPalette.WindowText, c(TEXT))
    p.setColor(QPalette.Base, c(FIELD))
    p.setColor(QPalette.AlternateBase, c(PANEL))
    p.setColor(QPalette.ToolTipBase, c(PANEL))
    p.setColor(QPalette.ToolTipText, c(TEXT))
    p.setColor(QPalette.Text, c(TEXT))
    p.setColor(QPalette.Button, c(PANEL))
    p.setColor(QPalette.ButtonText, c(TEXT))
    p.setColor(QPalette.BrightText, c("#ff7b72"))
    p.setColor(QPalette.Link, c(ACCENT))
    p.setColor(QPalette.Highlight, c("#3b5bdb"))
    p.setColor(QPalette.HighlightedText, c(TEXT_STRONG))
    p.setColor(QPalette.PlaceholderText, c(TEXT_MUTED))
    p.setColor(QPalette.Light, c("#3a3b45"))
    p.setColor(QPalette.Midlight, c("#31323a"))
    p.setColor(QPalette.Mid, c("#2a2b33"))
    p.setColor(QPalette.Dark, c("#15161a"))
    p.setColor(QPalette.Shadow, c("#0e0f12"))

    # 禁用态：别用系统默认的浅灰，深色底上会糊成一片
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c("#6b6f7a"))
    p.setColor(QPalette.Disabled, QPalette.Base, c("#232429"))
    p.setColor(QPalette.Disabled, QPalette.Button, c("#2a2b33"))
    return p


def _install_translator(app):
    """加载 Qt 自带的中文翻译，让 OK / Cancel 等按钮显示为“确定 / 取消”。

    PySide6 打包时会带上 translations 目录，但 Qt 默认不加载。
    """
    try:
        from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

        dirs = [QLibraryInfo.path(QLibraryInfo.TranslationsPath)]
        try:
            import PySide6
            dirs.append(os.path.join(os.path.dirname(PySide6.__file__), "translations"))
        except Exception:
            pass

        locales = [QLocale(QLocale.Chinese, QLocale.China),
                   QLocale(QLocale.Chinese, QLocale.Taiwan)]
        for path in dirs:
            if not path or not os.path.isdir(path):
                continue
            translator = QTranslator(app)
            for loc in locales:
                if translator.load(loc, "qtbase", "_", path):
                    app.installTranslator(translator)
                    app._f5_translator = translator      # 持有引用，防止被回收
                    return True
    except Exception:
        pass
    return False


def _arrow_url():
    """下拉箭头图片的 QSS url（打包后在解包目录，源码运行时在项目 assets/）。"""
    from .paths import resource_path
    return resource_path("assets", "arrow_down.png").replace("\\", "/")


def apply_theme(app):
    """给 QApplication 装主题：Fusion 风格 + 深色调色板 + QSS + 中文翻译。

    Fusion 是 Qt 自带的跨平台风格，完全由调色板驱动，深色配色下最稳定；
    Windows 原生风格（windowsvista）会忽略大部分调色板设置。
    """
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    qss = STYLE.replace("{arrow}", _arrow_url())
    app.setStyleSheet(qss)
    _install_translator(app)
    app.setProperty("f5_theme_applied", True)
    return app


def ensure_theme(app=None):
    """保证当前 QApplication 已装上主题（重复调用无副作用）。

    单独构造窗口的测试 / 脚本也能自动获得正确配色。
    """
    if app is None:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
    if app is None:
        return None
    if not app.property("f5_theme_applied"):
        apply_theme(app)
    return app
