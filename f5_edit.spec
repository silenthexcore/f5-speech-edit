# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：F5-TTS 语音编辑（瘦客户端）。

安装包只包含界面壳与程序源码：
- F5SpeechEdit.exe   GUI 入口（PySide6 + 程序逻辑 + 内置 ffmpeg + 模型下载）

PyTorch、F5-TTS、Whisper、Demucs、audio-separator 等重型依赖不在这里打包：
首次使用时由 app/environment.py 按本机显卡安装到安装目录的独立运行环境
（<安装目录>/runtime），模型由 app/models.py 按需下载到用户数据目录。
安装包体积因此从约 1.5 GB 降到约 100 MB。

流水线代码（app/pipeline.py 等）不进入 exe，由安装目录里的 app/*.py 源码
在独立运行环境中执行（见 app/jobs.py）。
"""
import os

from PyInstaller.utils.hooks import collect_data_files

ROOT = os.path.abspath(os.path.dirname(SPEC))

# 这些依赖只在独立运行环境里使用，不能进入界面壳
RUNTIME_ONLY = [
    "torch", "torchaudio", "torchvision", "torchgen",
    "numpy", "scipy", "soundfile", "librosa", "numba", "llvmlite",
    "demucs", "audio_separator", "faster_whisper", "ctranslate2",
    "onnxruntime", "onnx", "onnx2torch", "onnx_weekly", "ml_dtypes",
    "f5_tts", "vocos", "transformers", "safetensors", "tokenizers",
    "encodec", "julius", "sphn", "lameenc", "resampy", "samplerate",
    "pydub", "av", "einx", "einops", "x_transformers", "assoc_scan",
    "torch_einops_utils", "ema_pytorch", "rjieba",
    "omegaconf", "hydra", "torchdiffeq", "sympy", "networkx",
    "matplotlib", "gradio", "gradio_client", "wandb", "datasets",
    "pyarrow", "pandas", "bitsandbytes", "accelerate", "sklearn",
    "scikit-learn", "PIL", "hf_xet", "hf-xet", "aiohttp", "botocore",
    "boto3", "s3transfer", "fastapi", "uvicorn", "starlette",
]


def _datas():
    data = [
        ("assets/icon.png", "assets"),
        ("assets/icon.ico", "assets"),
        ("assets/arrow_down.png", "assets"),
        ("README.md", "."),
        ("requirements-runtime.txt", "."),
    ]
    # imageio-ffmpeg 只提供静态 ffmpeg 二进制，界面与运行环境都用它
    try:
        data += collect_data_files("imageio_ffmpeg")
    except Exception as exc:  # noqa: BLE001
        print(f"[spec] 跳过 imageio_ffmpeg 数据文件：{exc}")
    # 界面进程用 pypinyin 判断改动是否只是同音字（不需要重生成音频）
    try:
        data += collect_data_files("pypinyin")
    except Exception as exc:  # noqa: BLE001
        print(f"[spec] 跳过 pypinyin 数据文件：{exc}")
    return data


a = Analysis(
    ["main.py"],
    pathex=[ROOT],
    binaries=[],
    datas=_datas(),
    hiddenimports=[
        "app", "app.environment", "app.errors", "app.jobs", "app.logging_setup",
        "app.main_window", "app.manage_dialog", "app.memory", "app.models",
        "app.paths", "app.selftest", "app.subtitles", "app.theme", "app.utils",
        "app.worker", "app.zh_simp", "requests", "huggingface_hub", "pypinyin",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter", "pytest", "IPython", "notebook", "jupyter",
        "PyQt5", "PyQt6", "PySide2", "wx",
        "app.pipeline", "app.f5_shim",
    ] + RUNTIME_ONLY,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="F5SpeechEdit",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon="assets/icon.ico",
    version="version_info.txt",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="F5SpeechEdit",
)
