# -*- coding: utf-8 -*-
"""首次运行环境准备：把 stdout/stderr 接到日志文件，并兜底显示未捕获异常。

PyInstaller 的窗口模式（--windowed）没有控制台，sys.stdout / sys.stderr 是 None，
第三方库里的 print / tqdm 输出会丢掉甚至报错，所以统一重定向到日志文件。
"""
import os
import sys
import traceback
from datetime import datetime

from .paths import logs_dir

_log_file = None


def setup_logging():
    """无控制台时把输出写进日志文件，返回日志路径。"""
    global _log_file
    path = os.path.join(logs_dir(), "app.log")
    try:
        # 只保留一份上一轮日志，避免无限增长
        if os.path.exists(path) and os.path.getsize(path) > 4 * 1024 * 1024:
            os.replace(path, path + ".1")
        if sys.stdout is None or sys.stderr is None:
            _log_file = open(path, "a", encoding="utf-8", buffering=1)
            if sys.stdout is None:
                sys.stdout = _log_file
            if sys.stderr is None:
                sys.stderr = _log_file
            print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} 启动 =====", flush=True)
    except Exception:
        pass
    return path


def install_excepthook():
    """把未捕获异常写进日志，并弹窗提示，避免程序无声退出。"""

    def hook(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            print(text, file=sys.stderr, flush=True)
        except Exception:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None:
                box = QMessageBox()
                box.setIcon(QMessageBox.Critical)
                box.setWindowTitle("程序出错")
                box.setText("程序遇到未处理的错误，已写入日志。\n\n" + str(exc_value)[:400])
                box.setDetailedText(text)
                box.exec()
        except Exception:
            pass

    sys.excepthook = hook
