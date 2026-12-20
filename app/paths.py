# -*- coding: utf-8 -*-
"""路径、用户配置与运行环境变量。

- 安装版（PyInstaller 瘦壳）与源码运行使用同一套目录规则；
- 模型、缓存、日志放在用户数据目录（可用 F5SPEECHEDIT_HOME 改为便携模式）；
- 模型目录可在“模型管理”里改到其它磁盘，记录在 config.json。
"""
import json
import os
import sys

APP_NAME = "F5SpeechEdit"


def is_frozen():
    return bool(getattr(sys, "frozen", False))


def app_root():
    """程序根目录：安装目录（打包）或项目根目录（源码）。"""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_path(*parts):
    """随程序分发的只读资源（图标、内置 ffmpeg 等）。"""
    if is_frozen():
        base = getattr(sys, "_MEIPASS", app_root())
    else:
        base = app_root()
    return os.path.join(base, *parts)


def app_data_dir():
    """可写的用户数据目录：%LOCALAPPDATA%/F5SpeechEdit。"""
    custom = os.environ.get("F5SPEECHEDIT_HOME")
    if custom:
        return os.path.abspath(os.path.expanduser(custom))
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, APP_NAME)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ---------------- 用户配置（config.json） ----------------

def config_path():
    return os.path.join(app_data_dir(), "config.json")


def load_config():
    try:
        with open(config_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(data):
    ensure_dir(app_data_dir())
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, config_path())


def get_setting(key, default=None):
    return load_config().get(key, default)


def set_setting(key, value):
    data = load_config()
    if value is None:
        data.pop(key, None)
    else:
        data[key] = value
    save_config(data)


# ---------------- 目录 ----------------

def default_models_dir():
    return os.path.join(app_data_dir(), "models")


def models_dir():
    """模型根目录；可在“模型管理”中改到其它位置（记录在 config.json）。

    自定义目录不可用时（如移动硬盘未连接）退回默认目录，保证程序仍能启动。
    """
    custom = get_setting("models_dir")
    if custom:
        path = os.path.abspath(os.path.expanduser(str(custom)))
        try:
            os.makedirs(path, exist_ok=True)
            return path
        except OSError:
            pass
    return ensure_dir(default_models_dir())


def cache_dir():
    return ensure_dir(os.path.join(app_data_dir(), "cache"))


def logs_dir():
    return ensure_dir(os.path.join(app_data_dir(), "logs"))


def configure_cache_env():
    """把第三方库的下载缓存集中到用户目录，并统一模型目录环境变量。

    - HF_HUB_DISABLE_SYMLINKS：禁止 hub 在 snapshots/ 下建符号链接。
      Windows 上建符号链接需要开发者模式/管理员权限，失败时会留下 0 字节
      假文件或悬空链接，读模型时直接报 OSError / Unable to open file。
    - AUDIO_SEPARATOR_MODEL_DIR：audio-separator 的模型目录，必须覆盖从父进程
      继承的旧值（用户可能在“模型管理”里改过目录）。
    """
    models = models_dir()
    cache = cache_dir()
    os.environ.setdefault("TORCH_HOME", os.path.join(cache, "torch"))
    os.environ.setdefault("HF_HOME", os.path.join(cache, "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = os.path.join(models, "audio-separator")
    os.makedirs(os.environ["AUDIO_SEPARATOR_MODEL_DIR"], exist_ok=True)
    return models


def configure_stdio():
    """把标准输出统一为 UTF-8；无控制台的 GUI 版用 devnull 兜底。"""
    if sys.stdout is None or sys.stderr is None:
        null = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = null
            sys.__stdout__ = null
        if sys.stderr is None:
            sys.stderr = null
            sys.__stderr__ = null
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def _prepend_path(directory):
    if not directory or not os.path.isdir(directory):
        return
    current = os.environ.get("PATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if os.path.normcase(directory) not in {os.path.normcase(p) for p in parts}:
        os.environ["PATH"] = directory + (os.pathsep + current if current else "")


def ensure_ffmpeg_on_path():
    """以 ffmpeg.exe 名称暴露内置 ffmpeg，供 audio-separator 等第三方库调用。"""
    try:
        import imageio_ffmpeg
        source = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
    if not source or not os.path.isfile(source):
        return None
    bin_dir = ensure_dir(os.path.join(app_data_dir(), "bin"))
    target = os.path.join(bin_dir, "ffmpeg.exe")
    if not (os.path.isfile(target) and os.path.getsize(target) == os.path.getsize(source)):
        if os.path.exists(target):
            try:
                os.remove(target)
            except OSError:
                pass
        try:
            os.link(source, target)   # 同盘硬链接，避免复制约 90 MB 的 ffmpeg
        except OSError:
            import shutil
            shutil.copy2(source, target)
    _prepend_path(bin_dir)
    return target


def configure_environment():
    """在导入 torch / 分离库之前调用，统一缓存目录、编码与环境变量。"""
    os.makedirs(app_data_dir(), exist_ok=True)
    cache_dir()
    models = configure_cache_env()
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    ensure_ffmpeg_on_path()
    return {"home": app_data_dir(), "models": models, "cache": cache_dir()}


# torch 的 cudnn 子库（cuDNN 9 拆成了多个 DLL，缺一个就会加载失败）
_CUDNN_DLLS = (
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn64_9.dll",
)


def preload_cuda_libs():
    """提前把 torch 的 cuDNN 库装进进程，避免与 ctranslate2 的同名 DLL 冲突。

    faster-whisper 依赖 ctranslate2，而后者的安装目录里也带了一个精简的
    cudnn64_9.dll（只是加载器，不含 cudnnGetLibConfig 等符号）。Windows 按
    模块名去重：一旦先加载了 ctranslate2 那份，torch 之后再调用 cuDNN 就会
    报 “Could not load symbol cudnnGetLibConfig. Error code 127” 并 native crash。
    在导入 ctranslate2 之前先把 torch 的一整套 cudnn 预加载即可。
    """
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        import torch
    except Exception:
        return
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    if not os.path.isdir(lib_dir):
        return
    try:
        os.add_dll_directory(lib_dir)
    except Exception:
        pass
    for name in _CUDNN_DLLS:
        path = os.path.join(lib_dir, name)
        if not os.path.exists(path):
            continue
        try:
            ctypes.WinDLL(path)
        except OSError:
            pass
