# -*- coding: utf-8 -*-
"""提交内存与权重加载的回归测试。

背景：用户用 Whisper medium 转写后点“开始修复”，在加载 F5 权重时崩溃：
    OSError: [WinError 1455] 页面文件太小，无法完成操作。
原因是 Windows 的提交内存（物理内存 + 页面文件）被三块同时占满：
Whisper medium（约 1.5GB，转写后一直缓存）、F5 模型（1.35GB）、
safetensors.load_file 一次读出的第二份权重（又是 1.35GB）。

修复：
  1. 转写结束就释放 Whisper（_release_whisper）；
  2. 权重改成 safe_open 逐张量 copy_ 进模型，不再生成整份副本；
  3. 加载前先查提交水位，不够时给可操作的提示。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from safetensors.torch import save_file

import app.pipeline as pipeline
from app.memory import (GB, commit_error, commit_info, is_commit_error,
                        require_commit)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)
        self.scale = nn.Parameter(torch.zeros(2))


def _write_ckpt(path, *, drop_scale=False, bad_shape=False, extra=True):
    sd = {
        "ema_model.fc.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "ema_model.fc.bias": torch.ones(3),
        "initted": torch.tensor(True),
        "step": torch.tensor(1250000),
        # 旧版权重里的 STFT 常量，模型里没有，必须被跳过
        "ema_model.mel_spec.mel_stft.mel_scale.fb": torch.zeros(2, 2),
    }
    if not drop_scale:
        shape = (3, 2) if bad_shape else (2,)
        sd["ema_model.scale"] = torch.ones(shape)
    if extra:
        sd["ema_model.ghost"] = torch.zeros(1)
    save_file(sd, path)
    return sd


def test_commit_info():
    limit, avail = commit_info()
    assert limit > 0, "Windows 上应能读到提交上限"
    assert 0 <= avail <= limit, f"可用 {avail} 不应超过上限 {limit}"


def test_is_commit_error():
    e = OSError("页面文件太小，无法完成操作。")
    e.winerror = 1455
    assert is_commit_error(e)
    assert not is_commit_error(OSError("别的错误"))
    assert not is_commit_error(ValueError("1455"))


def test_commit_error_message():
    msg = str(commit_error(need_bytes=2 * GB, cause="os error 1455"))
    for word in ("页面文件", "虚拟内存", "1455", "GB"):
        assert word in msg, f"提示里应包含 {word}：{msg}"


def test_require_commit_raises_when_short():
    limit, _ = commit_info()
    if not limit:
        return
    try:
        require_commit(limit * 10)
    except RuntimeError as e:
        assert "页面文件" in str(e)
        return
    raise AssertionError("需求远超上限时必须抛错")


def test_release_whisper_clears_cache():
    pipeline._whisper_cache["small"] = object()
    pipeline._whisper_cache["medium"] = object()
    pipeline._release_whisper()
    assert pipeline._whisper_cache == {}
    # 空缓存再调一次不能报错
    pipeline._release_whisper()


def test_streaming_load_copies_values():
    tmp = tempfile.mkdtemp(prefix="f5w_")
    path = os.path.join(tmp, "model.safetensors")
    sd = _write_ckpt(path)
    model = _Toy()
    out = pipeline._load_model_weights(model, path, "cpu")
    assert out is model
    assert torch.allclose(model.fc.weight, sd["ema_model.fc.weight"])
    assert torch.allclose(model.fc.bias, torch.ones(3))
    assert torch.allclose(model.scale, torch.ones(2))


def test_streaming_load_reports_missing():
    tmp = tempfile.mkdtemp(prefix="f5w_")
    path = os.path.join(tmp, "model.safetensors")
    _write_ckpt(path, drop_scale=True)
    try:
        pipeline._load_model_weights(_Toy(), path, "cpu")
    except RuntimeError as e:
        assert "缺少" in str(e) and "scale" in str(e), str(e)
        return
    raise AssertionError("缺张量时必须报错")


def test_streaming_load_reports_bad_shape():
    tmp = tempfile.mkdtemp(prefix="f5w_")
    path = os.path.join(tmp, "model.safetensors")
    _write_ckpt(path, bad_shape=True)
    try:
        pipeline._load_model_weights(_Toy(), path, "cpu")
    except RuntimeError as e:
        assert "形状不匹配" in str(e), str(e)
        return
    raise AssertionError("形状不对时必须报错")


if __name__ == "__main__":
    for fn in (test_commit_info, test_is_commit_error, test_commit_error_message,
               test_require_commit_raises_when_short, test_release_whisper_clears_cache,
               test_streaming_load_copies_values, test_streaming_load_reports_missing,
               test_streaming_load_reports_bad_shape):
        fn()
        print(f"{fn.__name__} 通过")
    print("提交内存测试全部通过")
