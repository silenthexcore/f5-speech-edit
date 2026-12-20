# -*- coding: utf-8 -*-
"""后台工作线程：转写与修复都在 QThread 里跑，界面不卡顿，可取消。

流水线本身在独立运行环境的子进程中执行（见 app/jobs.py），界面进程
不加载 torch / faster-whisper；这里只负责转发进度、日志与结果。
取消时终止子进程树，不会留下半截任务。
"""
import threading
import traceback

from PySide6.QtCore import QThread, Signal

from .jobs import JobCancelled, run_edit, run_transcribe


class _CancellableThread(QThread):
    finished_ok = Signal()
    failed = Signal(str)
    log = Signal(str)
    cancelled = Signal()

    def __init__(self):
        super().__init__()
        self._cancel_event = threading.Event()

    def cancel(self):
        self._cancel_event.set()

    def run(self):
        try:
            self._work()
        except JobCancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001 - 错误要原样报给界面
            self.failed.emit(f"{e}\n{traceback.format_exc(limit=5)}")

    def _work(self):
        raise NotImplementedError


class TranscribeWorker(_CancellableThread):
    """转写线程：跑 Whisper，返回原文稿与词级时间戳。"""
    finished = Signal(str, list)   # transcript, words

    def __init__(self, audio_path, model_size="small"):
        super().__init__()
        self.audio_path = audio_path
        self.model_size = model_size

    def _work(self):
        text, words = run_transcribe(
            self.audio_path, self.model_size,
            on_log=self.log.emit, cancel_event=self._cancel_event)
        self.finished.emit(text, words)


class EditWorker(_CancellableThread):
    """编辑线程：跑完整流水线（分离 -> F5-TTS 编辑 -> 混音 -> 合成 -> 核实）。"""
    finished = Signal(str)         # 成品路径
    progress = Signal(float, str)  # 0..1, 说明

    def __init__(self, input_path, origin_text, target_text, parts_to_edit,
                 output_dir, separate=True, device="auto", words=None,
                 sep_model=None, auto_spans=True):
        super().__init__()
        self.input_path = input_path
        self.origin_text = origin_text
        self.target_text = target_text
        self.parts_to_edit = parts_to_edit
        self.output_dir = output_dir
        self.separate = separate
        self.device = device
        self.sep_model = sep_model
        self.words = words or []
        self.auto_spans = auto_spans

    def _on_progress(self, pct, text):
        self.progress.emit(pct / 100.0, text)

    def _work(self):
        out = run_edit(
            self.input_path, self.origin_text, self.target_text,
            self.parts_to_edit, self.output_dir,
            separate=self.separate, device=self.device, sep_model=self.sep_model,
            words=self.words, on_log=self.log.emit,
            on_progress=self._on_progress, cancel_event=self._cancel_event,
            auto_spans=self.auto_spans)
        self.finished.emit(out)
