# -*- coding: utf-8 -*-
"""F5-TTS 语音编辑 — Windows 桌面程序入口。

用法：
  F5SpeechEdit.exe                 正常启动图形界面
  F5SpeechEdit.exe --setup-runtime 启动后直接打开“运行环境”页
  F5SpeechEdit.exe --selftest      环境自检（结果写入日志目录，退出码 0/1）
  F5SpeechEdit.exe --selftest --deep
                                   额外通过运行环境跑一段 3 秒推理（需已安装且权重已缓存）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from app.paths import configure_environment, configure_stdio
    from app.logging_setup import install_excepthook, setup_logging

    configure_stdio()
    configure_environment()
    setup_logging()
    if "--selftest" in sys.argv:
        from app.selftest import run_selftest
        return run_selftest(deep="--deep" in sys.argv)

    install_excepthook()
    from app.main_window import main as run_gui
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
