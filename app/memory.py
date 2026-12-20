# -*- coding: utf-8 -*-
"""Windows“提交内存”水位探测与友好报错。

Windows 的提交上限 = 物理内存 + 页面文件。程序每 new / malloc / torch 分配
都要先从这口井里扣额度，井干了系统就返回：

    OSError: [WinError 1455] 页面文件太小，无法完成操作。

F5-TTS 在这台机器上的峰值来自三块：Whisper 模型（medium 约 1.5GB）、F5 模型
本身（1.35GB）、safetensors 读盘时的第二份权重（1.35GB）。前两块靠及时释放，
最后一块靠“逐张量拷进模型”（见 pipeline._load_model_weights）。本模块只负责
把水位读出来，并在真的不够时给一句能照着做的提示，而不是抛原始 errno。
"""
import ctypes
from ctypes import wintypes

GB = 1024 ** 3

# WinError 1455 = ERROR_COMMITMENT_LIMIT：提交内存（物理内存 + 页面文件）用尽
ERR_COMMITMENT_LIMIT = 1455


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def commit_info():
    """返回 (提交上限, 当前可用)，单位字节；读不到时返回 (0, 0)。

    注意 ullTotalPageFile 在 Windows 上表示“物理内存 + 页面文件”的提交上限，
    不是页面文件自身的大小。
    """
    st = _MemoryStatusEx()
    st.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    except Exception:
        return 0, 0
    if not ok:
        return 0, 0
    return int(st.ullTotalPageFile), int(st.ullAvailPageFile)


def _log(msg, emit=None):
    if emit:
        emit(msg)
    else:
        print(msg, flush=True)


def log_commit(emit=None, tag="内存"):
    """打印一行水位，便于用户日志里直接看出是不是内存问题。"""
    limit, avail = commit_info()
    if not limit:
        return None
    _log(f"{tag}：可用提交 {avail / GB:.1f} GB / 上限 {limit / GB:.1f} GB", emit)
    return avail


def is_commit_error(exc):
    """判断异常是不是“提交内存不足”。"""
    return isinstance(exc, OSError) and getattr(exc, "winerror", None) == ERR_COMMITMENT_LIMIT


def commit_error(need_bytes=0, cause=None):
    """把 WinError 1455 变成一句用户能照着做的中文说明。"""
    limit, avail = commit_info()
    if limit:
        head = (f"系统可用提交内存不足：本次约需 {need_bytes / GB:.1f} GB，"
                f"当前只剩 {avail / GB:.1f} GB（上限 {limit / GB:.1f} GB）。")
    else:
        head = f"系统可用提交内存不足：本次约需 {need_bytes / GB:.1f} GB。"
    lines = [
        head,
        "Windows 的提交内存 = 物理内存 + 页面文件；页面文件太小就会报"
        "“页面文件太小，无法完成操作 (os error 1455)”。",
        "解决办法（任选其一）：",
        "  1. 先关掉浏览器、聊天软件等占内存的程序，再点一次“开始修复”；",
        "  2. 调大虚拟内存：此电脑 → 属性 → 高级系统设置 → 性能“设置” → 高级 →"
        " 虚拟内存“更改”，勾选“自动管理所有驱动器的分页文件大小”，"
        "或把自定义大小设为 16384 MB 以上，确定后重启。",
    ]
    if cause is not None:
        lines.append(f"（原始错误：{cause}）")
    return RuntimeError("\n".join(lines))


def require_commit(need_bytes, emit=None, tag="内存"):
    """检查提交内存是否够用：先打水位，不够就抛出可操作的错误。

    need_bytes 只算“本次新增”的部分，调用方自己估。
    """
    limit, avail = commit_info()
    if not limit:
        return
    _log(f"{tag}：可用提交 {avail / GB:.1f} GB / 上限 {limit / GB:.1f} GB"
         f"（本次约需 {need_bytes / GB:.1f} GB）", emit)
    if avail < need_bytes:
        raise commit_error(need_bytes)


def free_memory():
    """尽量把能还的内存还给系统：先回收循环引用，再清 CUDA 缓存。

    注意：这里不主动 import torch —— 在只做转写的阶段把 torch 拉起来
    反而会多占几百 MB 提交内存。torch 已经加载时才清它的显存缓存。
    """
    import gc
    import sys
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
