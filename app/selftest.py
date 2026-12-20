# -*- coding: utf-8 -*-
"""打包自检：验证界面壳、运行环境与模型缓存是否就绪。

窗口模式没有控制台，结果写到
%LOCALAPPDATA%/F5SpeechEdit/logs/selftest.txt，并用退出码表示成败：
0 = 全部通过，1 = 有失败项。运行环境 / 模型尚未安装不算失败（按需安装）。
"""
import os
import sys
import traceback

from .paths import logs_dir


def _check(name, func):
    try:
        detail = func()
        return True, f"[OK]   {name}" + (f" — {detail}" if detail else "")
    except Exception as e:
        tb = traceback.format_exc(limit=4)
        return False, f"[FAIL] {name}: {e}\n{tb}"


def run_selftest(deep=False):
    """deep=True 时额外通过运行环境跑一次 3 秒真实推理（需环境与权重已就绪）。"""
    results = []

    def _qt():
        from PySide6 import QtCore
        return QtCore.qVersion()

    def _theme():
        """界面主题：下拉箭头图标与 Qt 中文翻译是否随包分发。"""
        from .paths import resource_path

        arrow = resource_path("assets", "arrow_down.png")
        assert os.path.isfile(arrow), f"缺少下拉箭头图标：{arrow}"
        assert os.path.getsize(arrow) > 100, f"箭头图标异常：{arrow}"

        from PySide6.QtCore import QLibraryInfo
        tr = QLibraryInfo.path(QLibraryInfo.TranslationsPath)
        assert os.path.isdir(tr), f"缺少 Qt 翻译目录：{tr}"
        assert os.path.isfile(os.path.join(tr, "qtbase_zh_CN.qm")), "缺少 qtbase_zh_CN.qm"
        return f"箭头 {os.path.getsize(arrow)}B，中文翻译就绪"

    def _ffmpeg():
        from .utils import get_ffmpeg
        ff = get_ffmpeg()
        assert ff != "ffmpeg" and os.path.exists(ff), f"未找到内置 ffmpeg：{ff}"
        r = __import__("subprocess").run([ff, "-version"], capture_output=True)
        assert r.returncode == 0, "ffmpeg 无法运行"
        return ff

    def _runtime():
        from . import environment
        info = environment.probe()
        if info["mode"] == "dev":
            assert info["ready"], "开发环境缺少 PyTorch，请先运行 setup.bat"
            ok, output, torch_version, cuda_version = environment.verify()
            assert ok, "开发环境检测失败：\n" + output[-800:]
            return (f"开发模式（项目 venv），PyTorch {torch_version}（{cuda_version}），"
                    f"Python {info['python_version'] or sys.version.split()[0]}")
        if not info["ready"]:
            return f"未安装（首次使用时在“运行环境”中安装到 {info['path']}）"
        ok, output, torch_version, cuda_version = environment.verify()
        assert ok, "运行环境检测失败：\n" + output[-800:]
        return (f"{'CUDA 12.1' if info['backend'] == 'cuda' else 'CPU'} 版，"
                f"PyTorch {torch_version}（{cuda_version}），Python {info['python_version']}")

    def _models():
        from . import models
        base = models.models_root()
        installed = []
        missing = []
        for entry in models.MODEL_CATALOG:
            if models.entry_installed(entry):
                installed.append(entry["id"])
            else:
                missing.append(entry["id"])
        return (f"模型目录 {base}；已安装：{', '.join(installed) or '无'}；"
                f"未安装：{', '.join(missing) or '无'}")

    def _memory():
        """提交内存水位：低于 3GB 时 F5 权重很可能加载失败（WinError 1455）。"""
        from .memory import GB, commit_info
        limit, avail = commit_info()
        assert limit, "无法读取系统提交内存（GlobalMemoryStatusEx 失败）"
        note = "，偏紧，建议调大虚拟内存" if avail < 3 * GB else ""
        return f"可用提交 {avail / GB:.1f} GB / 上限 {limit / GB:.1f} GB{note}"

    def _edit_plan():
        """改动定位（同音字判断 / 能量包络 / 窗口文本映射）在打包环境可用。"""
        import math

        from .utils import plan_edits, pron_key, to_simplified

        assert pron_key("接搏") == pron_key("接驳"), "pypinyin 数据未随包分发"
        assert pron_key("5点50") == pron_key("五点五十")
        assert pron_key("2分钟") == pron_key("两分钟")
        assert pron_key("小玲") != pron_key("小林"), "pypinyin 未区分不同读音"
        assert to_simplified("測試都蠻穩的") == "测试都蛮稳的", "繁转简映射缺失"
        sr = 16000
        samples = []
        for i in range(sr * 3):
            t = i / sr
            if 0.5 <= t < 1.0 or 1.05 <= t < 1.6 or 2.0 <= t < 2.6:
                samples.append(int(6000 * math.sin(2 * math.pi * 180 * t)))
            else:
                samples.append(0)
        words = [{"start": 0.5, "end": 1.0, "word": "我是"},
                 {"start": 1.05, "end": 1.6, "word": "小玲"},
                 {"start": 2.0, "end": 2.6, "word": "今天"}]
        plan = plan_edits("我是小玲今天", "我是小林今天", words,
                          pad=0.05, audio=samples, sr=sr)
        assert len(plan.items) == 1, plan.items
        assert "小林" in plan.window_text(0, 2), plan.window_text(0, 2)
        plan2 = plan_edits("接搏", "接驳", [{"start": 0.5, "end": 1.0, "word": "接搏"}],
                           pad=0.05, audio=samples, sr=sr)
        assert not plan2.items and plan2.skipped == 1, plan2.items
        # 繁体原文 + 简体改后文稿，只是繁简不同（同音）不能触发重生成
        plan3 = plan_edits("都蠻穩的", "都蛮稳的",
                           [{"start": 1.05, "end": 1.6, "word": "都蠻穩的"}],
                           pad=0.05, audio=samples, sr=sr)
        assert not plan3.items, plan3.items
        return "同音字 / 繁简统一 / 能量包络 / 窗口文本正常"

    def _subtitle():
        """字幕解析（SRT / VTT / ASS、繁体转简体、去标签）在打包环境可用。"""
        from .subtitles import parse_subtitle_text

        srt = ("1\n00:00:00,300 --> 00:00:02,000\n<i>你好</i>，世界\n\n"
               "2\n00:00:03,000 --> 00:00:04,000\n測試字幕\n")
        info = parse_subtitle_text(srt)
        assert info["n_cues"] == 2, info
        assert info["text"] == "你好，世界测试字幕", info["text"]
        vtt = ("WEBVTT\n\nNOTE 注释\n\n00:00:01.000 --> 00:00:02.000 align:start\n"
               "Hello world\n")
        assert parse_subtitle_text(vtt)["text"] == "Hello world"
        ass = ("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
               "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\an8}第一句\\N第二句\n")
        assert parse_subtitle_text(ass)["text"] == "第一句第二句"
        return "SRT / VTT / ASS 解析与繁转简正常"

    checks = [
        ("Qt (PySide6)", _qt),
        ("界面主题", _theme),
        ("ffmpeg", _ffmpeg),
        ("改动定位", _edit_plan),
        ("字幕解析", _subtitle),
        ("运行环境", _runtime),
        ("模型缓存", _models),
        ("内存", _memory),
    ]
    for name, func in checks:
        results.append(_check(name, func))

    if deep:
        def _deep_edit():
            import math
            import struct
            import tempfile
            import wave

            from . import environment, jobs, models

            if not environment.is_ready():
                raise RuntimeError("运行环境尚未安装，跳过深度检查")
            if not models.ckpt_cached():
                raise RuntimeError("F5-TTS 权重尚未下载，跳过深度检查")

            tmp = os.path.join(tempfile.gettempdir(), "f5_selftest")
            os.makedirs(tmp, exist_ok=True)
            wav = os.path.join(tmp, "probe.wav")
            sr = 24000
            with wave.open(wav, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sr)
                frames = bytearray()
                for i in range(int(sr * 3.0)):
                    value = int(0.05 * 32767 * math.sin(2 * math.pi * 220 * i / sr))
                    frames += struct.pack("<h", value)
                handle.writeframes(bytes(frames))
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir, exist_ok=True)
            out = jobs.run_edit(wav, "测试", "测试", [[1.0, 1.6]], out_dir,
                                separate=False, device="auto", words=[],
                                on_log=lambda m: None)
            from .utils import probe_media
            info = probe_media(out)
            return f"{bool(os.path.exists(out))}, {info['duration']:.2f}s"
        results.append(_check("深度推理（3 秒，走运行环境）", _deep_edit))

    ok = all(r[0] for r in results)
    lines = [
        f"F5-TTS 语音编辑 自检   frozen={bool(getattr(sys, 'frozen', False))}",
        f"Python {sys.version.split()[0]}   exe={sys.executable}",
        "-" * 60,
    ] + [r[1] for r in results] + ["-" * 60, "结论：" + ("全部通过" if ok else "存在失败项")]
    report = "\n".join(lines)

    path = os.path.join(logs_dir(), "selftest.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    return 0 if ok else 1
