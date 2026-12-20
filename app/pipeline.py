# -*- coding: utf-8 -*-
"""F5-TTS 语音编辑流水线。

流程：提取音频 -> 按所选分离模型（RoFormer / MDX23C / UVR-MDX-NET-Voc_FT /
      Demucs）分离人声与背景 -> F5-TTS 只重生成改动段
      -> 段内电平匹配 -> 与背景混音 -> 合成回视频/保存音频。

F5-TTS 只重生成遮掉的梅尔帧，其余原样保留，所以音色、语调、
语气、房间混响都和原来一致；整轨会经过 vocos 声码器重建。

本模块在独立运行环境的子进程中执行（见 app/jobs.py），界面进程不会加载这些库；
也可用命令行直接运行：
  python -m app.pipeline edit --input 视频.mp4 --origin 原文 --target 改后 --spans 5.95-6.67
  python -m app.pipeline transcribe --input 视频.mp4 --model small
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

from . import models as models_mod
from .utils import (get_ffmpeg, level_match_span, no_window_kwargs, plan_edits,
                    probe_media, run_hidden, to_simplified_words,
                    unique_output_path)
from .errors import Cancelled
from .memory import (GB, commit_error, free_memory, is_commit_error,
                     log_commit, require_commit)

EVENT_PREFIX = "@@F5SE@@"
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

SR = 24000
TARGET_RMS = 0.1

# 没有词级时间戳（手动时段）时整段生成的上限；超过就按改动段分段生成
FULL_TRACK_MAX_FRAMES = 9000      # 约 96 秒
# 自动定位改动时，每个改动段两侧最多带多少秒上下文、单窗最长多少秒。
# F5-TTS 在 10 秒左右的短句上对齐最稳，窗口太大既慢又容易串词。
WINDOW_CONTEXT_SEC = 2.5
WINDOW_MAX_SEC = 12.0
WINDOW_MAX_FRAMES = int(WINDOW_MAX_SEC * SR / 256)   # 约 1125 帧
# 窗口里至少要有这么多秒“没改动”的原声当音色参考，否则 F5-TTS 拿不到原声特征，
# 会按训练数据的平均音色生成（常变成男声）。改动段前后是长静音时，允许跨过静音
# 把相邻词带进窗口（最多跨 WINDOW_REF_MAX_GAP_SEC 秒）。
WINDOW_MIN_REF_SEC = 1.6
WINDOW_REF_MAX_GAP_SEC = 6.0
WINDOW_MIN_REF_FRAMES = int(0.35 * SR / 256)
SPAN_PAD = 0.05
MAX_EDIT_ATTEMPTS = 3             # 生成结果异常（静音/乱码）时的最大尝试次数


def log(msg, emit=None):
    if emit:
        emit(msg)
    else:
        print(msg, flush=True)


def _ffmpeg(args):
    """调用 ffmpeg，窗口模式下不会闪黑框。"""
    return run_hidden([get_ffmpeg()] + args, check=True)


# ---------------- 1. 提取音频 ----------------

def extract_audio(media_path, out_wav, emit=None):
    _ffmpeg(["-y", "-v", "error", "-i", media_path,
             "-ac", "1", "-ar", str(SR), out_wav])
    return out_wav


# ---------------- 2. Whisper 转写 ----------------

_whisper_cache = {}   # model_size -> WhisperModel（同一次运行里重复转写不必重载）


def _release_whisper():
    """释放缓存的 Whisper 模型，把提交内存还给系统。

    medium 在 CPU 上（int8）常驻约 1.5GB，是整条流水线里最大的单块常驻内存。
    转写完就还掉：否则后面 Demucs、F5 权重接连加载时，很容易撞上系统的
    提交上限，报“页面文件太小 (os error 1455)”。
    代价是下次再点“转写”要重新读盘（几秒），比整单失败划算。
    """
    import gc
    if not _whisper_cache:
        return
    _whisper_cache.clear()
    gc.collect()



def _load_whisper(model_size, emit=None):
    """加载并缓存 Whisper 模型；缓存损坏时自动重建一次。"""
    from faster_whisper import WhisperModel

    from .models import ensure_whisper, purge_whisper

    if model_size in _whisper_cache:
        return _whisper_cache[model_size]

    # 模型目录用“真实文件”，不用 hub 的符号链接快照：
    # ctranslate2 用 C++ 打开文件，悬空链接会直接报 model.bin 打不开。
    model_path = ensure_whisper(model_size, emit=emit)
    log(f"Whisper 模型：{model_path}", emit)
    try:
        model = WhisperModel(model_path, device="cpu", compute_type="int8",
                             local_files_only=True)
    except Exception as e:
        # 提交内存不足不是缓存坏了，重建只会白下载 1.5GB，必须直接报清楚
        if is_commit_error(e):
            raise commit_error(need_bytes=2 * GB, cause=e) from e
        # 缓存被外部破坏（杀毒隔离、磁盘写满、下载残留）时清掉重来
        log(f"模型加载失败（{e}），正在重建缓存后重试 …", emit)
        _whisper_cache.pop(model_size, None)
        purge_whisper(model_size)
        model_path = ensure_whisper(model_size, emit=emit)
        model = WhisperModel(model_path, device="cpu", compute_type="int8",
                             local_files_only=True)
    _whisper_cache[model_size] = model
    return model


def transcribe(audio_path, model_size="small", emit=None, cancel=None):
    """转写并返回 (transcript, words)。

    words: [{'start': float, 'end': float, 'word': str}]
    为避开 faster-whisper 的 av 解码问题，传 numpy 数组（16kHz）。
    """
    import soundfile as sf

    log(f"正在转写（Whisper {model_size}）…", emit)
    # 先转成 16kHz 单声道 wav，再用 soundfile 读成数组
    tmp = audio_path + ".16k.wav"
    _ffmpeg(["-y", "-v", "error", "-i", audio_path,
             "-ac", "1", "-ar", "16000", tmp])
    audio, _ = sf.read(tmp, dtype="float32")
    try:
        os.remove(tmp)
    except OSError:
        pass

    model = _load_whisper(model_size, emit)
    # condition_on_previous_text=False：长音频里有大段静音时，默认设置会让 Whisper
    # 反复“复读”上一句（幻觉），词级时间戳也会塌缩在静音里，导致后续改错位置。
    segments, _ = model.transcribe(audio, language="zh", word_timestamps=True,
                                   condition_on_previous_text=False)
    transcript = ""
    words = []
    for seg in segments:
        if cancel is not None and cancel():
            raise Cancelled()
        transcript += seg.text
        for w in (seg.words or []):
            words.append({"start": float(w.start), "end": float(w.end), "word": w.word})
    transcript = transcript.strip()
    # Whisper 对同一段音频有时输出简体、有时输出繁体；统一转成简体。
    # 转换是等长 1:1 替换，词级时间戳与文稿字符位置保持对齐。
    transcript, words = to_simplified_words(transcript, words)
    log(f"转写完成：{transcript}", emit)
    # 词级时间戳已经拿到，Whisper 本身（medium 约 1.5GB）没必要继续占着
    _release_whisper()
    return transcript, words


# ---------------- 3. 人声分离 ----------------

# audio_separator 没有 __main__.py，不能用 `python -m audio_separator`
_AUDIO_SEPARATOR_BOOTSTRAP = (
    "import sys; from audio_separator.utils.cli import main; "
    "sys.argv[0] = 'audio-separator'; main()"
)
_CUDA_ERROR_TOKENS = ("cuda", "cudnn", "out of memory", "cublas", "nvml",
                      "device-side")


class _CancelFlag:
    """把 pipeline 的 cancel 回调适配成 is_set() 接口（models/environment 使用）。"""

    def __init__(self, cancel):
        self._cancel = cancel

    def is_set(self):
        return bool(self._cancel and self._cancel())


def _clean_tool_line(text):
    """去掉第三方进度条与 ANSI 颜色，避免刷满日志。"""
    text = _ANSI_RE.sub("", text).strip()
    if not text:
        return ""
    if "%|" in text and any(tok in text for tok in ("it/s", "s/it", "seconds/s")):
        return ""
    return text


def _run_tool(cmd, emit=None, cancel=None, env=None):
    """运行分离子进程并逐行转发日志；返回 (退出码, 最后若干行)。"""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        env=env, **no_window_kwargs())
    tail = []
    try:
        for raw in proc.stdout:
            if cancel is not None and cancel():
                proc.kill()
                raise Cancelled()
            line = _clean_tool_line(raw)
            if not line:
                continue
            tail.append(line)
            if len(tail) > 30:
                tail.pop(0)
            if emit:
                emit(line)
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    return rc, tail


def _is_cuda_error(text):
    low = text.lower()
    return any(token in low for token in _CUDA_ERROR_TOKENS)


def separate_vocals(audio_path, out_dir, model_key=None, emit=None, cancel=None,
                    on_download_progress=None):
    """按所选模型分离人声，返回 (vocals_wav, bed_wav)，均为 24kHz 单声道。

    - Demucs：走 demucs 命令行，固定 CPU（4GB 显卡上 GPU 会与 F5 抢显存，
      且 torch 2.5 + cuDNN 9 下 demucs 在 GPU 上会 native crash）；
    - RoFormer / MDX23C / UVR-FT：走 audio-separator，有 CUDA 时自动用 GPU，
      GPU 失败（显存不足等）自动退回 CPU 重试。
    模型缺失时先自动下载。
    """
    info = models_mod.get_separation_info(
        model_key or models_mod.DEFAULT_SEPARATION_MODEL)
    key = info["id"]
    os.makedirs(out_dir, exist_ok=True)

    log(f"正在分离人声（{info['short']}）…", emit)
    if not models_mod.sep_model_installed(key):
        total_mb = sum(item.get("size") or 0 for item in models_mod._sep_files(key)) // (1024 * 1024)
        log(f"首次使用 {info['short']}，正在下载分离模型（约 {total_mb} MB）…", emit)
        models_mod.ensure_separation_model(
            key, on_log=emit, on_progress=on_download_progress,
            cancel_event=_CancelFlag(cancel))

    raw_dir = os.path.join(out_dir, "raw_" + key)
    shutil.rmtree(raw_dir, ignore_errors=True)
    os.makedirs(raw_dir, exist_ok=True)

    if info["kind"] == "demucs":
        cmd = [sys.executable, "-m", "demucs", "-n", "htdemucs",
               "--two-stems=vocals", "-d", "cpu", "-o", raw_dir,
               "--repo", models_mod.demucs_repo_dir(), audio_path]
        rc, tail = _run_tool(cmd, emit=emit, cancel=cancel)
        if rc != 0:
            raise RuntimeError("Demucs 分离失败：\n" + "\n".join(tail[-6:]))
        base = os.path.splitext(os.path.basename(audio_path))[0]
        vocals = os.path.join(raw_dir, "htdemucs", base, "vocals.wav")
        bed = os.path.join(raw_dir, "htdemucs", base, "no_vocals.wav")
    else:
        cmd = [sys.executable, "-c", _AUDIO_SEPARATOR_BOOTSTRAP,
               "--model_filename", info["model_file"],
               "--model_file_dir", models_mod.audio_separator_dir(),
               "--output_dir", raw_dir,
               "--output_format", "wav", "--log_level", "warning",
               audio_path]
        rc, tail = _run_tool(cmd, emit=emit, cancel=cancel)
        if rc != 0 and _is_cuda_error("\n".join(tail)):
            log("GPU 分离失败，改用 CPU 重试…", emit)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            rc, tail = _run_tool(cmd, emit=emit, cancel=cancel, env=env)
        if rc != 0:
            raise RuntimeError(f"{info['short']} 分离失败：\n" + "\n".join(tail[-6:]))
        vfiles = sorted(glob.glob(os.path.join(raw_dir, "*Vocals*.wav")))
        bfiles = sorted(glob.glob(os.path.join(raw_dir, "*Instrumental*.wav")))
        if not vfiles or not bfiles:
            raise RuntimeError("分离未输出人声轨 / 背景轨")
        vocals, bed = vfiles[0], bfiles[0]

    for path in (vocals, bed):
        if not os.path.isfile(path):
            raise RuntimeError("分离未输出人声轨 / 背景轨")

    # 统一转成 24kHz 单声道
    vocals_24k = os.path.join(out_dir, "vocals_24k.wav")
    bed_24k = os.path.join(out_dir, "bed_24k.wav")
    for src, dst in ((vocals, vocals_24k), (bed, bed_24k)):
        _ffmpeg(["-y", "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR), dst])
    log("人声分离完成", emit)
    return vocals_24k, bed_24k


# ---------------- 4. F5-TTS 编辑 ----------------

def _load_vocab_map(vocab_file):
    """读取词表成 f5_tts 需要的 {字符: 索引} 映射。

    pip 包不带词表，且冻结成 exe 后不能写 site-packages，
    所以直接读缓存目录里的词表，自己构造映射，不调用 get_tokenizer()。
    下载文件可能是 CRLF，必须去掉 \r，否则每个键都是脏的。
    """
    vocab_char_map = {}
    with open(vocab_file, "r", encoding="utf-8", newline="") as f:
        for i, line in enumerate(f):
            vocab_char_map[line.rstrip("\r\n")] = i
    if not vocab_char_map or vocab_char_map.get(" ") != 0:
        raise RuntimeError("词表格式不对（首行应为空格），请删除缓存目录后重试")
    return vocab_char_map, len(vocab_char_map)


def _load_vocoder(mel_spec_type, device):
    """加载声码器（当前模型配置用 vocos，权重来自缓存目录）。"""
    import torch

    from .models import ensure_vocoder

    if mel_spec_type != "vocos":
        # 只支持 vocos；bigvgan 需要额外的第三方子模块，这里明确报错而不是静默失败
        raise RuntimeError(f"暂不支持的声码器类型：{mel_spec_type}（仅支持 vocos）")

    from vocos import Vocos
    config_path, model_path = ensure_vocoder()
    vocoder = Vocos.from_hparams(config_path)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    vocoder.load_state_dict(state_dict)
    return vocoder.eval().to(device)


def _load_backbone(name):
    """按名字取骨干网络类（DiT / UNetT / MMDiT）。

    不能再用 hydra 的 get_class("f5_tts.model.DiT")：我们为了让 f5_tts.model
    不加载训练依赖，已经把它换成空的命名空间包，属性自然不存在。
    """
    from importlib import import_module
    table = {
        "DiT": ("f5_tts.model.backbones.dit", "DiT"),
        "UNetT": ("f5_tts.model.backbones.unett", "UNetT"),
        "MMDiT": ("f5_tts.model.backbones.mmdit", "MMDiT"),
    }
    if name not in table:
        raise RuntimeError(f"未知的模型结构：{name}")
    module_name, attr = table[name]
    return getattr(import_module(module_name), attr)


_SAFETENSORS_DTYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
    "U8": "uint8", "BOOL": "bool",
}


def _iter_safetensors(path):
    """按 safetensors 格式逐张量读出 (名字, 张量)，内存只多出当前这一个张量。

    为什么不用 safetensors.safe_open：0.8 起它打开文件时就把整份权重读进内存，
    实测 1.29GB 的权重峰值要多占 2.5GB（读一份 + 副本一份），在页面文件偏小的
    机器上照样报 WinError 1455。这里直接用 memmap：文件页由文件本身支持，
    不计入提交内存，读过的页系统随时可以回收。
    """
    import json
    import struct
    import warnings

    import numpy as np
    import torch

    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise RuntimeError(f"权重文件不完整：{path}")
        header_len = struct.unpack("<Q", head)[0]
        if not 0 < header_len <= 256 * 1024 * 1024:
            raise RuntimeError(f"权重文件头异常（{header_len} 字节）：{path}")
        header = json.loads(fh.read(header_len).decode("utf-8"))

    base = 8 + header_len
    data = np.memmap(path, dtype=np.uint8, mode="r")
    try:
        with warnings.catch_warnings():
            # memmap 是只读的，torch 会提醒“不可写”；这里只是拷进模型，忽略即可
            warnings.filterwarnings("ignore",
                                    message="The given buffer is not writable")
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                kind = info.get("dtype")
                dtype_name = _SAFETENSORS_DTYPES.get(kind)
                if dtype_name is None:
                    raise RuntimeError(f"不支持的权重类型：{kind}（{name}）")
                dtype = getattr(torch, dtype_name)
                shape = tuple(info.get("shape") or ())
                start, end = info["data_offsets"]
                count = (end - start) // dtype.itemsize
                tensor = torch.frombuffer(data, dtype=dtype, count=count,
                                          offset=base + start).reshape(shape)
                yield name, tensor
    finally:
        del data


def _load_model_weights(model, ckpt_path, device, dtype=None):
    """把 safetensors 权重（EMA）逐张量载入 CFM 模型。

    要点一：用 memmap 逐张量读取权重（见 _iter_safetensors），峰值只多出最大的单个张量。
    不能用 safetensors.load_file / safe_open 一次性读权重：0.8 起打开文件时就会把整份
    1.35GB 读进内存，很容易顶到系统提交上限，报 WinError 1455（页面文件太小）。

    要点二：先把空模型搬到目标设备，再逐张量从 CPU 拷进模型参数——系统提交内存里
    始终只有一份模型。旧做法先在 CPU 载满权重再整体 .to(device)，峰值会同时压着
    CPU + GPU 两份 1.35GB 模型，在提交内存偏紧的机器上同样会 WinError 1455。
    """
    import gc

    import torch

    if dtype is None:
        dtype = (torch.float16
                 if device == "cuda" and torch.cuda.get_device_properties(0).major >= 7
                 else torch.float32)

    model = model.to(dtype)
    # 先搬空模型到目标设备（GPU 上只占一份），权重逐个从 memmap 拷进去
    model = model.to(device)
    params = model.state_dict()   # 与模型共享存储，copy_ 就是写进模型

    # 旧版权重里的 STFT 常量由代码自己算，留着反而会报“多余的键”
    skipped = {"mel_spec.mel_stft.mel_scale.fb",
               "mel_spec.mel_stft.spectrogram.window"}

    ckpt_bytes = os.path.getsize(ckpt_path)
    seen = set()
    unexpected = 0
    gc.collect()
    try:
        for key, tensor in _iter_safetensors(ckpt_path):
            name = key[len("ema_model."):] if key.startswith("ema_model.") else key
            if name in ("initted", "step") or name in skipped:
                continue
            target = params.get(name)
            if target is None:
                unexpected += 1
                continue
            if tuple(tensor.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"权重形状不匹配：{name} 权重 {tuple(tensor.shape)}，"
                    f"模型 {tuple(target.shape)}。缓存可能已损坏，"
                    f"请删除 {os.path.dirname(ckpt_path)} 后重试")
            target.copy_(tensor)
            seen.add(name)
    except OSError as e:
        if is_commit_error(e):
            raise commit_error(need_bytes=ckpt_bytes, cause=e) from e
        raise
    except MemoryError as e:
        # 少数情况下 Windows 的 1455 会被 CPython 包装成 MemoryError
        raise commit_error(need_bytes=ckpt_bytes, cause=e) from e

    missing = [k for k in params if k not in seen]
    if missing:
        raise RuntimeError(
            f"权重缺少 {len(missing)} 个张量（例如 {missing[0]}）。"
            f"缓存可能已损坏，请删除 {os.path.dirname(ckpt_path)} 后重试")
    if unexpected:
        log(f"权重里有 {unexpected} 个多余的张量，已忽略", None)
    del params
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return model


def _slice_text(origin, target, words, t0, t1):
    """取 [t0, t1] 这段音频对应的“改后文本”片段。

    长音频要分段生成，不能把整篇台词喂给一小段音频，否则内容和时长都对不上。
    这里用 Whisper 的词级时间戳把时间映射回原文稿的字符区间，
    再通过 difflib 的比对结果映射到改后文本。
    """
    import difflib

    from .utils import build_word_offsets

    if not words or not origin or not target:
        return target
    offsets = build_word_offsets(origin, words)
    if not offsets:
        return target

    c0 = c1 = None
    for (a, b, s, e) in offsets:
        if e <= t0 or s >= t1:
            continue
        c0 = a if c0 is None else min(c0, a)
        c1 = b if c1 is None else max(c1, b)
    if c0 is None:
        return target

    sm = difflib.SequenceMatcher(a=origin, b=target, autojunk=False)
    spans = []
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "insert":
            if c0 <= a0 <= c1:
                spans.append((b0, b1))
            continue
        if a1 <= c0 or a0 >= c1:
            continue
        if tag == "equal":
            lo, hi = max(a0, c0), min(a1, c1)
            spans.append((b0 + (lo - a0), b0 + (hi - a0)))
        else:
            spans.append((b0, b1))
    if not spans:
        return target
    lo = min(x for x, _ in spans)
    hi = max(y for _, y in spans)
    snippet = target[lo:hi].strip()
    return snippet or target


def _plan_windows(parts_to_edit, total_frames, hop_length, sr):
    """把改动段扩成带前后文的分段生成窗口，控制单次生成的帧数。

    4GB 显存上整段 3 分钟的梅尔（约 1.7 万帧）会让注意力/矩阵乘超出可用显存，
    所以长音频改为“每次只生成改动段 + 前后各几秒上下文”。
    单个改动段本身超过单窗上限时（比如整段重写），会再按上限切开逐段生成。
    返回 [(w0, w1, [(s, e), ...]), ...]，多个改动段落在同一窗口时合并。
    """
    ctx = int(WINDOW_CONTEXT_SEC * sr / hop_length)
    raw = []
    for part in parts_to_edit:
        s = int(round(float(part[0]) * sr / hop_length))
        e = int(round(float(part[1]) * sr / hop_length))
        s = max(0, min(s, total_frames - 1))
        e = max(s + 1, min(e, total_frames))

        if e - s > WINDOW_MAX_FRAMES:
            # 改动段本身就超长：按上限切片，每片两侧各留一点上下文
            ctx_half = min(ctx, max(1, (WINDOW_MAX_FRAMES - 1) // 8))
            pos = s
            while pos < e:
                chunk_end = min(e, pos + WINDOW_MAX_FRAMES - 2 * ctx_half)
                small_s = max(0, pos - ctx_half)
                small_e = min(total_frames, chunk_end + ctx_half)
                raw.append((small_s, small_e, (pos, chunk_end)))
                pos = chunk_end
            continue

        w0 = max(0, s - ctx)
        w1 = min(total_frames, e + ctx)
        if w1 - w0 > WINDOW_MAX_FRAMES:
            # 上下文太长就优先保留改动段两侧
            half = max(1, (WINDOW_MAX_FRAMES - (e - s)) // 2)
            w0 = max(0, s - half)
            w1 = min(total_frames, w0 + WINDOW_MAX_FRAMES)
            w0 = max(0, w1 - WINDOW_MAX_FRAMES)
        raw.append((w0, w1, (s, e)))

    raw.sort()
    merged = []
    for w0, w1, span in raw:
        if (merged and w0 <= merged[-1][1]
                and max(merged[-1][1], w1) - merged[-1][0] <= WINDOW_MAX_FRAMES):
            p0, p1, spans = merged[-1]
            merged[-1] = (p0, max(p1, w1), spans + [span])
        else:
            merged.append((w0, w1, [span]))
    return merged


def _vocode_mel(vocoder, mel, mel_spec_type, device, chunk=4000, overlap=64):
    """把整条梅尔谱（[b, frames, mel]）解码成波形。

    分块解码并做线性交叉淡化：3 分钟音频一次性走声码器在 4GB 显卡上容易 OOM，
    直接硬切又会在接缝处“咔哒”一声。
    """
    import torch

    mel = mel.permute(0, 2, 1)     # -> [b, mel, frames]，声码器要求这个布局
    total = mel.shape[-1]

    def decode(seg):
        with torch.inference_mode():
            if mel_spec_type == "vocos":
                return vocoder.decode(seg.to(device)).cpu()
            return vocoder(seg.to(device)).squeeze(0).cpu()

    if total <= chunk:
        return decode(mel)

    pieces = []
    pos = 0
    hop_out = None
    while pos < total:
        start = max(0, pos - overlap)
        end = min(total, pos + chunk)
        wave = decode(mel[:, :, start:end])
        if wave.dim() == 1:
            wave = wave.unsqueeze(0)
        hop_out = wave.shape[-1] / max(1, end - start)
        if pieces:
            # 与上一块交叉淡化
            fade_len = int(round((pos - start) * hop_out))
            if fade_len > 0 and fade_len * 2 <= wave.shape[-1] and fade_len <= pieces[-1].shape[-1]:
                w = torch.linspace(0.0, 1.0, fade_len)
                head = wave[..., :fade_len]
                prev = pieces[-1]
                pieces[-1] = prev.clone()
                pieces[-1][..., -fade_len:] = prev[..., -fade_len:] * (1 - w) + head * w
                wave = wave[..., fade_len:]
        pieces.append(wave)
        pos = end
    return torch.cat(pieces, dim=-1)


def _plan_edit_windows(plan, total_frames, hop_length, sample_rate):
    """把自动检测出的改动段扩成带上下文的短窗口。

    关键：窗口文本必须覆盖整个窗口的音频（含前后文），F5-TTS 才能把文字和语音对齐。
    返回 [{"w0", "w1", "spans": [(s, e)], "text"}]，帧为绝对帧号。
    """
    offsets = plan.offsets
    extents = plan.extents
    n_words = len(offsets)

    def to_frame(t):
        return int(round(t * sample_rate / hop_length))

    raw = []
    for item in plan.items:
        changed_set = set(item.get("changed") or [])
        valid = [k for k in range(item["first"], item["last"] + 1)
                 if extents[k] is not None]
        if not valid:
            continue
        # base_a / base_b 固定为改动段本身的范围；a / b 是加入上下文词后的窗口范围。
        # 上下文判断必须用 base_*，否则会顺着连续语音一直往两边扩到 12 秒，
        # 窗口太长时 F5-TTS 容易对齐错位、漏字。
        base_a = min(extents[k][0] for k in valid)
        base_b = max(extents[k][1] for k in valid)
        a, b = base_a, base_b
        left, right = valid[0], valid[-1]
        # 向左带上下文词，直到超出上下文秒数或窗口上限
        while left > 0:
            prev = extents[left - 1]
            if prev is None:
                break
            if base_a - prev[0] > WINDOW_CONTEXT_SEC or base_b - prev[0] > WINDOW_MAX_SEC:
                break
            left -= 1
            a = min(a, prev[0])
        # 向右带上下文词
        while right + 1 < n_words:
            nxt = extents[right + 1]
            if nxt is None:
                break
            if nxt[1] - base_b > WINDOW_CONTEXT_SEC or nxt[1] - base_a > WINDOW_MAX_SEC:
                break
            right += 1
            b = max(b, nxt[1])
        # 音色参考兜底：改动段前后如果是长静音，上面按普通上下文可能一个词都带不进来，
        # 窗口里全是遮罩帧，F5-TTS 拿不到原声参考就会换成别人的音色（例如男声）。
        # 继续按“由近到远”把相邻词带进窗口（允许跨过长静音），直到未改动的原声
        # 够 WINDOW_MIN_REF_SEC，同时窗口总长不超过 WINDOW_MAX_SEC。
        def unmasked_speech(l, r, wa, wb):
            total = 0.0
            for k in range(l, r + 1):
                if k in changed_set:
                    continue
                ext = extents[k]
                if ext is None:
                    continue
                lo, hi = max(ext[0], wa), min(ext[1], wb)
                if hi > lo:
                    total += hi - lo
            return total

        while unmasked_speech(left, right, a, b) < WINDOW_MIN_REF_SEC:
            cands = []
            if left > 0 and extents[left - 1] is not None:
                ext = extents[left - 1]
                gap = max(0.0, a - ext[1])
                na, nb = min(a, ext[0]), b
                if gap <= WINDOW_REF_MAX_GAP_SEC and nb - na <= WINDOW_MAX_SEC:
                    cands.append((gap, 0, left - 1, na, nb))
            if right + 1 < n_words and extents[right + 1] is not None:
                ext = extents[right + 1]
                gap = max(0.0, ext[0] - b)
                na, nb = a, max(b, ext[1])
                if gap <= WINDOW_REF_MAX_GAP_SEC and nb - na <= WINDOW_MAX_SEC:
                    cands.append((gap, 1, right + 1, na, nb))
            if not cands:
                break
            cands.sort(key=lambda c: (c[0], c[1]))
            _, side, k, na, nb = cands[0]
            if side == 0:
                left = k
            else:
                right = k
            a, b = na, nb
        span_frames = (to_frame(item["span"][0]), to_frame(item["span"][1]))
        # 窗口边界紧挨着窗口外的相邻词（连续语音中间）时不再多切 40ms，
        # 否则窗口开头/结尾会带进半个不属于窗口文本的字
        pad_l = 0.04
        if left > 0 and extents[left - 1] is not None and \
                extents[left - 1][1] > extents[left][0] - 0.05:
            pad_l = 0.0
        pad_r = 0.04
        if right + 1 < n_words and extents[right + 1] is not None and \
                extents[right + 1][0] < extents[right][1] + 0.05:
            pad_r = 0.0
        w0 = max(0, min(to_frame(a - pad_l), span_frames[0]))
        w1 = min(total_frames, max(to_frame(b + pad_r), span_frames[1]))
        if w1 <= w0:
            continue
        raw.append({"first": left, "last": right, "w0": w0, "w1": w1,
                    "spans": [span_frames], "text": plan.window_text(left, right)})

    # 时间重叠或很接近、词范围相邻的窗口合并
    raw.sort(key=lambda w: (w["w0"], w["first"]))
    merged = []
    for win in raw:
        if merged:
            prev = merged[-1]
            close = win["w0"] <= prev["w1"] + to_frame(0.35)
            words_ok = win["first"] <= prev["last"] + 1
            if close and words_ok and \
                    max(prev["w1"], win["w1"]) - min(prev["w0"], win["w0"]) <= \
                    to_frame(WINDOW_MAX_SEC + 1.5):
                first = min(prev["first"], win["first"])
                last = max(prev["last"], win["last"])
                prev["first"], prev["last"] = first, last
                prev["w0"] = max(0, min(prev["w0"], win["w0"]))
                prev["w1"] = min(total_frames, max(prev["w1"], win["w1"]))
                prev["spans"].extend(win["spans"])
                prev["text"] = plan.window_text(first, last)
                continue
        merged.append(win)

    out = []
    for win in merged:
        spans = []
        for s, e in sorted(set(win["spans"])):
            s = max(s, win["w0"])
            e = min(e, win["w1"])
            if e > s:
                spans.append((s, e))
        if spans and (win["text"] or "").strip():
            win["spans"] = spans
            out.append(win)
    return out


def _check_generated_span(orig_win, gen_win, s, e):
    """检查改动段 [s, e) 的生成结果是否像正常语音，返回 (ok, 原因)。

    梅尔谱是 log 刻度：正常语音逐帧均值约 -3~0，静音约 -11.5。
    除了整体电平与标准差，还逐帧检查覆盖率：原来有声的地方生成后不能成片
    变静音，否则模型可能只念出第一个字、后面全是静音（听感上就是字消失了）。
    """
    import torch
    o = orig_win[0, s:e, :]
    g = gen_win[0, s:e, :]
    if not bool(torch.isfinite(g).all()):
        return False, "包含非法数值"
    o_mean, o_std = float(o.mean()), float(o.std())
    g_mean, g_std = float(g.mean()), float(g.std())
    if o_mean > -7.0 and o_std > 1.5:
        # 原来是有声的语音：生成结果不能几乎无声，也不能突然响很多
        active = float((g > -8.0).float().mean())
        if g_mean < -8.0 or g_std < 1.0 or active < 0.25:
            return False, "生成结果接近静音"
        if g_mean > o_mean + 4.5:
            return False, "生成结果电平异常"
        # 逐帧覆盖率：原来有声的帧里，生成结果也要有声；连续漏掉超过约 0.15 秒也算失败
        o_act = o.mean(dim=-1) > -6.5
        g_act = g.mean(dim=-1) > -7.5
        n_act = int(o_act.sum())
        if n_act >= 4:
            miss = (~g_act) & o_act
            cover = float((g_act & o_act).float().sum()) / n_act
            if cover < 0.65:
                return False, "生成结果漏字（部分时段变静音）"
            run = longest = 0
            for flag in miss.tolist():
                run = run + 1 if flag else 0
                if run > longest:
                    longest = run
            if longest >= 15:
                return False, "生成结果有整段漏字"
        # 尾部检查：生成结果在段尾成片静音，而原声这里还有字（通常是最后一个字被截掉）
        o_tail = o.mean(dim=-1) > -8.5
        g_quiet = g.mean(dim=-1) <= -9.5
        trail = 0
        for i in range(len(o_tail) - 1, -1, -1):
            if bool(o_tail[i]) and bool(g_quiet[i]):
                trail += 1
            else:
                break
        if trail >= 14:
            return False, "生成结果结尾漏字"
    elif g_std < 0.3:
        return False, "生成结果异常平坦"
    return True, ""


def edit_speech(audio_path, origin_text, target_text, parts_to_edit,
                device="auto", fix_duration=None, emit=None, progress=None,
                words=None, auto_spans=True, meta=None):
    """用 F5-TTS 重生成需要改发音的时段，返回编辑后的人声 wav 路径。

    - auto_spans=True（默认）：按原文稿 / 改后文稿 / 词级时间戳重新定位改动时段，
      只改真正影响发音的词（同音字、标点、Whisper 幻觉词自动忽略），并用能量包络
      修正 Whisper 词时间戳；按“改动段 + 前后文词”切成短窗口逐窗生成，窗口文本
      覆盖整个窗口，保证文字与语音对齐。
    - auto_spans=False：按 parts_to_edit 指定的时段生成（手动时段 / 命令行 --spans）。
    device: 'auto' | 'cuda' | 'cpu'。CPU 上 10 秒音频约需几分钟。
    """
    import torch
    import torchaudio
    from omegaconf import OmegaConf
    from importlib.resources import files

    from .f5_shim import patch_f5tts
    patch_f5tts()   # 先绕开 f5_tts.model.__init__，别把训练依赖拉进来
    from f5_tts.model.cfm import CFM
    from f5_tts.model.utils import convert_char_to_pinyin

    from .models import EXP_NAME, ckpt_cached, ensure_checkpoint, ensure_vocab

    # 关掉 cuDNN：F5-TTS 的计算主要是矩阵乘（走 cuBLAS），卷积只有几层 1D conv，
    # 关掉 cuDNN 影响很小；但能彻底避开与 ctranslate2 自带精简 cudnn64_9.dll 的
    # 符号冲突（否则采样时会 native crash：cudnnGetLibConfig Error code 127）。
    try:
        import torch.backends.cudnn as _cudnn
        _cudnn.enabled = False
    except Exception:
        pass

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        log("未检测到可用的 CUDA，改用 CPU。", emit)
        device = "cpu"
    log(f"设备：{device}" + ("（CPU 较慢，10 秒音频约需几分钟）" if device == "cpu" else ""), emit)
    if device == "cuda":
        log("GPU：" + torch.cuda.get_device_name(0), emit)
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    # 模型配置（只读 yaml，很快；真正加载 1.35GB 权重放到确认有改动之后）
    model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{EXP_NAME}.yaml")))
    model_cls = _load_backbone(model_cfg.model.backbone)
    model_arc = model_cfg.model.arch
    tokenizer = model_cfg.model.tokenizer
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    target_sample_rate = model_cfg.model.mel_spec.target_sample_rate
    n_mel_channels = model_cfg.model.mel_spec.n_mel_channels
    hop_length = model_cfg.model.mel_spec.hop_length
    win_length = model_cfg.model.mel_spec.win_length
    n_fft = model_cfg.model.mel_spec.n_fft

    # 先读音频、用能量包络 + 文稿规划改动时段：不需要模型。
    # 若改动只是同音字 / 标点（或没有可改的时段），直接返回原声，省掉加载模型的时间。
    audio, sr = torchaudio.load(audio_path)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    rms = torch.sqrt(torch.mean(torch.square(audio)))
    if rms < TARGET_RMS:
        audio = audio * TARGET_RMS / rms
    if sr != target_sample_rate:
        audio = torchaudio.transforms.Resample(sr, target_sample_rate)(audio)
    log(f"音频：{audio.shape[1] / target_sample_rate:.2f}s", emit)
    # 能量包络用 CPU 波形（与梅尔谱同一时间轴）
    audio_cpu = audio.detach().cpu().numpy().reshape(-1)

    use_auto = bool(auto_spans and words and origin_text and target_text)
    manual_spans = [[float(a), float(b)] for a, b in (parts_to_edit or [])
                    if float(b) > float(a)]
    plan = None
    if use_auto:
        plan = plan_edits(origin_text, target_text, words, pad=SPAN_PAD,
                          audio=audio_cpu, sr=target_sample_rate)
        if not plan.items:
            if plan.skipped:
                log(f"改动只涉及同音字 / 标点（{plan.skipped} 处），发音不变，无需重生成音频。", emit)
            else:
                log("没有检测到需要改发音的改动，保持原声。", emit)
            if meta is not None:
                meta["spans"] = []
            return audio_path
    elif not manual_spans:
        log("没有需要重生成的时段，保持原声。", emit)
        if meta is not None:
            meta["spans"] = []
        return audio_path

    log("正在加载 F5-TTS 模型…" if ckpt_cached()
        else "正在准备 F5-TTS 模型（首次运行需下载约 1.35GB 权重）…", emit)
    vocab_file = ensure_vocab()
    ckpt_path = ensure_checkpoint()
    vocoder = _load_vocoder(mel_spec_type, device)
    vocab_char_map, vocab_size = _load_vocab_map(vocab_file)
    # 组网 + 载权重大约要 1.6GB 提交内存（模型 1.35GB + 最大的单个张量）。
    # 先看一眼水位：不够就直接给可操作的提示，而不是让 torch 抛 WinError 1455。
    require_commit(int(1.8 * GB), emit)
    # 直接在目标设备上组网（CUDA 用 torch.device 上下文），再逐张量从 CPU 拷权重：
    # 系统提交内存里始终只有一份模型。旧做法先在 CPU 组网 + 载满权重再整体 .to(device)，
    # 峰值要同时压着 CPU + GPU 两份 1.35GB 模型，提交内存偏紧时会 OOM / WinError 1455。
    def build_model():
        return CFM(
            transformer=model_cls(**model_arc, text_num_embeds=vocab_size, mel_dim=n_mel_channels),
            mel_spec_kwargs=dict(n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                                 n_mel_channels=n_mel_channels,
                                 target_sample_rate=target_sample_rate,
                                 mel_spec_type=mel_spec_type),
            odeint_kwargs=dict(method="euler"),
            vocab_char_map=vocab_char_map,
        )

    if device == "cuda":
        with torch.device(device):
            model = build_model()
    else:
        model = build_model()
    model = _load_model_weights(model, ckpt_path, device)
    log("模型已加载", emit)

    audio = audio.to(device)
    with torch.inference_mode():
        original_mel = model.mel_spec(audio).permute(0, 2, 1)
    total_frames = original_mel.shape[1]
    del audio
    if device == "cuda":
        torch.cuda.empty_cache()

    def pinyin(text):
        return convert_char_to_pinyin([text]) if tokenizer == "pinyin" else [[text]]

    def run_sample(cond, text, mask, duration, seed=None):
        return model.sample(cond=cond, text=pinyin(text), duration=duration,
                            steps=32, cfg_strength=2.0, sway_sampling_coef=-1.0,
                            seed=seed, edit_mask=mask)

    # ---------- 1) 规划改动时段与生成窗口 ----------
    if use_auto:
        spans = plan.spans
        if meta is not None:
            meta["spans"] = [list(s) for s in spans]
        log(f"梅尔总帧数 {total_frames}，需重生成 {len(spans)} 处"
            + (f"（已忽略 {plan.skipped} 处同音字 / 标点改动）" if plan.skipped else ""), emit)
        for ins in getattr(plan, "inserts", []) or []:
            dur = float(ins["span"][1]) - float(ins["span"][0])
            log(f"补写的文字「{ins['text']}」落在原声里一段未被识别的真实语音上"
                f"（{ins['span'][0]:.2f}-{ins['span'][1]:.2f}s，约 {dur:.2f} 秒），"
                f"保留原声不重生成", emit)
        windows = _plan_edit_windows(plan, total_frames, hop_length, target_sample_rate)
        log(f"分 {len(windows)} 段生成（每段约 {WINDOW_MAX_SEC:.0f} 秒左右）", emit)
    else:
        spans = manual_spans
        log(f"梅尔总帧数 {total_frames}，手动指定 {len(spans)} 处", emit)
        if meta is not None:
            meta["spans"] = [list(s) for s in spans]
        windows = []
        if not words or total_frames <= FULL_TRACK_MAX_FRAMES:
            # 没有词级时间戳或音频较短：整段一次生成（官方 speech_edit 流程）
            frame_spans = []
            for part in spans:
                s = max(0, min(round(part[0] * target_sample_rate / hop_length),
                               total_frames - 1))
                e = max(s + 1, min(round(part[1] * target_sample_rate / hop_length),
                                   total_frames))
                frame_spans.append((s, e))
            windows.append({"w0": 0, "w1": total_frames, "spans": frame_spans,
                            "text": target_text})
        else:
            for w0, w1, frame_spans in _plan_windows(spans, total_frames, hop_length,
                                                     target_sample_rate):
                text = _slice_text(origin_text, target_text, words,
                                   w0 * hop_length / target_sample_rate,
                                   w1 * hop_length / target_sample_rate)
                windows.append({"w0": w0, "w1": w1,
                                "spans": list(frame_spans), "text": text})
        log(f"分 {len(windows)} 段生成（每段约 {WINDOW_MAX_SEC:.0f} 秒左右）", emit)

    if not windows:
        log("没有可用的生成窗口，保持原声。", emit)
        if meta is not None:
            meta["spans"] = []
        del model, vocoder
        free_memory()
        return audio_path

    # ---------- 2) 逐窗生成 ----------
    edited_mel = original_mel.clone()
    kept_original = 0
    n_win = len(windows)
    for idx, win in enumerate(windows, 1):
        w0, w1 = int(win["w0"]), int(win["w1"])
        text = (win["text"] or "").strip()
        desc = "、".join(
            f"{s * hop_length / target_sample_rate:.2f}-"
            f"{e * hop_length / target_sample_rate:.2f}s"
            for s, e in win["spans"])
        if not text:
            log(f"第 {idx}/{n_win} 段（{desc}）缺少对应文本，保留原声", emit)
            kept_original += len(win["spans"])
            continue
        if progress:
            progress(0.5 + 0.3 * (idx - 1) / max(1, n_win), f"正在生成第 {idx}/{n_win} 段…")
        log(f"第 {idx}/{n_win} 段：{desc}，窗口 "
            f"{w0 * hop_length / target_sample_rate:.2f}-"
            f"{w1 * hop_length / target_sample_rate:.2f}s，"
            f"文本（{len(text)} 字）：{text}", emit)
        cond = original_mel[:, w0:w1, :].clone()
        mask = torch.ones(1, w1 - w0, dtype=torch.bool, device=device)
        rel_spans = []
        for (s, e) in win["spans"]:
            lo = max(w0, min(int(s), w1 - 1))
            hi = max(lo + 1, min(int(e), w1))
            cond[:, lo - w0:hi - w0, :] = 0.0
            mask[:, lo - w0:hi - w0] = False
            rel_spans.append((lo - w0, hi - w0))
        orig_win = original_mel[:, w0:w1, :]
        # 窗口里没遮罩的有声原声太少时，模型没有足够的音色参考，生成结果容易换音色；
        # 这种情况下宁可保留原声（不把音色改坏）。正常规划下窗口至少带 1.6 秒参考原声。
        ref_speech = int(((orig_win[0].mean(dim=-1) > -6.5) & mask[0]).sum())
        if ref_speech < WINDOW_MIN_REF_FRAMES:
            log(f"第 {idx}/{n_win} 段（{desc}）前后缺少可参考的原声，"
                f"为避免音色变化保留原声", emit)
            kept_original += len(win["spans"])
            del cond, mask, orig_win
            if device == "cuda":
                torch.cuda.empty_cache()
            continue
        gen = None
        results = []
        best = None   # (失败段数, gen, results)：多次尝试都不完美时用最好的那次
        for attempt in range(MAX_EDIT_ATTEMPTS):
            seed = None
            if attempt > 0:
                seed = int(torch.randint(1, 2 ** 31 - 1, (1,)).item())
            with torch.inference_mode():
                gen, _ = run_sample(cond, text, mask, w1 - w0, seed=seed)
            gen = gen.to(torch.float32)
            results = [_check_generated_span(orig_win, gen, s, e) for (s, e) in rel_spans]
            fails = sum(1 for ok, _ in results if not ok)
            if best is None or fails < best[0]:
                best = (fails, gen, results)
            if fails == 0:
                break
            if attempt < MAX_EDIT_ATTEMPTS - 1:
                why = next(reason for ok, reason in results if not ok)
                log(f"第 {idx}/{n_win} 段生成异常（{why}），换随机种子重试…", emit)
        _, gen, results = best
        for (s, e), (ok, why) in zip(rel_spans, results):
            if ok:
                edited_mel[:, w0 + s:w0 + e, :] = gen[:, s:e, :]
            else:
                kept_original += 1
                log(f"第 {idx}/{n_win} 段 "
                    f"{(w0 + s) * hop_length / target_sample_rate:.2f}-"
                    f"{(w0 + e) * hop_length / target_sample_rate:.2f}s "
                    f"多次生成仍异常（{why}），已保留原声", emit)
        del cond, mask, gen, orig_win
        if device == "cuda":
            torch.cuda.empty_cache()

    if kept_original:
        log(f"注意：有 {kept_original} 处未能生成合格结果，已保留原声（没有改坏原音频）", emit)

    # ---------- 3) 声码器还原 ----------
    if progress:
        progress(0.82, "正在还原波形…")
    with torch.inference_mode():
        generated_wave = _vocode_mel(vocoder, edited_mel, mel_spec_type, device)
        if rms < TARGET_RMS:
            generated_wave = generated_wave * rms / TARGET_RMS
    # 声码器输出会比 frames*hop 略短（边界窗），补齐到梅尔长度，混音时不会截掉尾巴。
    expect = edited_mel.shape[1] * hop_length
    got = generated_wave.shape[-1]
    if got < expect:
        generated_wave = torch.nn.functional.pad(generated_wave, (0, expect - got))
    elif got > expect:
        generated_wave = generated_wave[..., :expect]
    out_wav = os.path.splitext(audio_path)[0] + "_edited.wav"
    torchaudio.save(out_wav, generated_wave, target_sample_rate)
    log(f"已保存编辑后人声：{out_wav}", emit)
    # 模型和声码器只为这一次生成服务，用完立刻还给系统（显存 + 提交内存），
    # 下次点“开始修复”才不会越跑越紧。
    del model, vocoder
    free_memory()
    return out_wav


# ---------------- 5. 混音与合成 ----------------

def remix_and_mux(edited_vocals, bed_wav, source_media, out_path,
                  parts_to_edit, orig_vocals=None, emit=None):
    """段内电平匹配 -> 与背景混音 -> 合成回视频或保存音频。"""
    import numpy as np
    import soundfile as sf

    edit, _ = sf.read(edited_vocals, dtype="float32")
    bed, _ = sf.read(bed_wav, dtype="float32") if bed_wav and os.path.exists(bed_wav) else (None, None)
    n = len(edit) if bed is None else min(len(edit), len(bed))
    edit = edit[:n]
    if bed is not None:
        bed = bed[:n]
    # 段内电平匹配（以原人声为基准）
    if orig_vocals and os.path.exists(orig_vocals) and parts_to_edit:
        orig, _ = sf.read(orig_vocals, dtype="float32")
        orig = orig[:n]
        for (s, e) in parts_to_edit:
            edit = level_match_span(edit, orig, float(s), float(e), SR)
        log("已做改动段电平匹配", emit)
    mixed = edit if bed is None else edit + bed
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.89:
        mixed = mixed * (0.89 / peak)
    info = probe_media(source_media)
    out_path = unique_output_path(out_path)
    if info["kind"] == "video":
        tmp_wav = out_path + ".mix.wav"
        sf.write(tmp_wav, mixed, SR)
        _ffmpeg(["-y", "-v", "error", "-i", source_media, "-i", tmp_wav,
                 "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0",
                 "-c:a", "aac", "-b:a", "192k", out_path])
        try:
            os.remove(tmp_wav)
        except OSError:
            pass
    else:
        sf.write(out_path, mixed, SR)
    log(f"成品已保存：{out_path}", emit)
    return out_path


def _remux_original(input_path, out_path, kind):
    """原声不需要改动时直接封装：视频复制音视频流，音频转成 wav。失败返回 False。"""
    try:
        if kind == "video":
            r = run_hidden([get_ffmpeg(), "-y", "-v", "error", "-i", input_path,
                            "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", out_path])
        else:
            r = run_hidden([get_ffmpeg(), "-y", "-v", "error", "-i", input_path,
                            "-c:a", "pcm_s16le", out_path])
        return r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception:
        return False


def verify_media(path, emit=None):
    """全片解码核实，返回 (ok, info)。"""
    r = run_hidden([get_ffmpeg(), "-v", "error", "-i", path, "-f", "null", "-"])
    info = probe_media(path)
    ok = r.returncode == 0
    log(f"核实：{'全片解码通过' if ok else '解码失败'}，时长 {info['duration']:.2f}s", emit)
    return ok, info


# ---------------- 主流程 ----------------

def run_pipeline(input_path, origin_text, target_text, parts_to_edit,
                 output_dir, separate=True, device="auto", sep_model=None,
                 emit=None, progress=None, cancel=None, words=None,
                 auto_spans=True):
    """一键跑完：提取 -> 分离 -> 编辑 -> 混音 -> 合成 -> 核实。返回成品路径。

    sep_model: 人声分离模型 key（见 models.SEPARATION_MODELS），None 用默认。
    cancel: 可选回调，返回 True 时尽快中断（每个阶段之间检查一次）。
    words: Whisper 词级时间戳，用于定位改动时段与切出窗口对应文本。
    auto_spans: True 表示 parts_to_edit 来自自动检测，编辑阶段会用音频能量重新精修。
    """
    def tick():
        if cancel is not None and cancel():
            raise Cancelled()

    from .paths import ensure_dir, app_data_dir

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    # 中间文件放进用户缓存目录，避免在用户素材旁边堆一堆 wav
    work = ensure_dir(os.path.join(app_data_dir(), "work", stem))
    # 起始水位写进日志：用户反馈“页面文件太小”时能直接看出基线
    log_commit(emit, "内存")
    info = probe_media(input_path)
    if progress:
        progress(0.05, "正在提取音频…")
    tick()
    audio_24k = os.path.join(work, "audio_24k.wav")
    extract_audio(input_path, audio_24k, emit)

    ext = ".mp4" if info["kind"] == "video" else ".wav"
    out_path = os.path.join(output_dir, stem + "_修复" + ext)

    # 先用提取出的音频 + 文稿预检：如果改动只涉及同音字 / 标点（发音不变），
    # 不用分离人声、不用加载 F5，直接输出原声，几秒就能完成。
    if auto_spans and words and origin_text and target_text and origin_text != target_text:
        pre = None
        try:
            import soundfile as sf
            raw, raw_sr = sf.read(audio_24k, dtype="float32")
            if raw.ndim > 1:
                raw = raw.mean(axis=1)
            pre = plan_edits(origin_text, target_text, words, pad=SPAN_PAD,
                             audio=raw, sr=raw_sr)
        except Exception:
            pre = None
        if pre is not None and not pre.items and pre.skipped > 0:
            log(f"改动只涉及同音字 / 标点（{pre.skipped} 处），发音不变，无需分离人声和重生成音频。", emit)
            _release_whisper()
            free_memory()
            out_path = unique_output_path(out_path)
            if not _remux_original(input_path, out_path, info["kind"]):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
                out_path = remix_and_mux(audio_24k, None, input_path, out_path,
                                         [], orig_vocals=None, emit=emit)
            ok, _ = verify_media(out_path, emit)
            if not ok:
                raise RuntimeError("成品解码核实失败")
            if progress:
                progress(1.0, "完成")
            return out_path

    if separate:
        if progress:
            progress(0.15, "正在分离人声…")
        tick()

        def _sep_download(done, total):
            if progress and total:
                progress(0.15 + 0.12 * min(1.0, done / total), "正在下载分离模型…")

        vocals, bed = separate_vocals(
            audio_24k, os.path.join(work, "sep"), model_key=sep_model,
            emit=emit, cancel=cancel, on_download_progress=_sep_download)
        edit_input = vocals
        orig_vocals = vocals
    else:
        vocals, bed, orig_vocals = audio_24k, None, audio_24k
        edit_input = audio_24k

    tick()
    if progress:
        progress(0.35, "正在准备模型…")
    # 转写用的 Whisper 已经没用了（medium 常驻约 1.5GB），先还给系统，
    # 否则接着加载 F5 权重很容易把提交内存用尽（WinError 1455）。
    _release_whisper()
    free_memory()
    meta = {}
    edited = edit_speech(edit_input, origin_text, target_text, parts_to_edit,
                         device=device, emit=emit, progress=progress,
                         words=words, auto_spans=auto_spans, meta=meta)
    tick()
    if progress:
        progress(0.85, "正在混音与合成…")
    used_spans = meta.get("spans") or []
    out_path = unique_output_path(out_path)
    if not used_spans:
        log("本次没有改动人声（发音无需修改或已保留原声），成品保持原声。", emit)
        if not _remux_original(input_path, out_path, info["kind"]):
            try:
                os.remove(out_path)
            except OSError:
                pass
            out_path = remix_and_mux(edited, bed, input_path, out_path,
                                     [], orig_vocals=orig_vocals, emit=emit)
    else:
        out_path = remix_and_mux(edited, bed, input_path, out_path,
                                 used_spans, orig_vocals=orig_vocals, emit=emit)
    ok, _ = verify_media(out_path, emit)
    if not ok:
        raise RuntimeError("成品解码核实失败")
    if progress:
        progress(1.0, "完成")
    return out_path


def _emit_event(event):
    print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def main(argv=None):
    from .paths import configure_environment

    configure_environment()

    p = argparse.ArgumentParser(description="F5-TTS 语音编辑：修复读错的词")
    p.add_argument("task", nargs="?", default="edit", choices=["edit", "transcribe"],
                   help="edit=修复发音（默认）；transcribe=只转写")
    p.add_argument("--input", required=True, help="视频/音频文件")
    p.add_argument("--origin", help="原文稿（按实际说的写）")
    p.add_argument("--target", help="改后文稿")
    p.add_argument("--spans", help="改动时段，如 5.95-6.67 或 5.95-6.67,8.1-8.9")
    p.add_argument("--job-file", help="JSON 任务文件（origin/target/parts/words），供界面调用")
    p.add_argument("--output-dir", default=".", help="成品输出目录")
    p.add_argument("--separate", default="1", choices=["0", "1"], help="是否先分离人声")
    p.add_argument("--sep-model", default=None, help="人声分离模型 key")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--model", default="small", help="转写用的 Whisper 型号")
    p.add_argument("--json", action="store_true", help="以 JSON 行汇报进度（供界面子进程调用）")
    args = p.parse_args(argv)

    def emit_log(msg):
        if args.json:
            _emit_event({"type": "log", "text": str(msg)})
        else:
            print(msg, flush=True)

    def emit_progress(value, stage):
        pct = int(round(float(value) * 100))
        if args.json:
            _emit_event({"type": "progress", "pct": pct, "stage": str(stage)})
        else:
            print(f"[{pct}%] {stage}", flush=True)

    try:
        if args.task == "transcribe":
            text, words = transcribe(args.input, args.model, emit=emit_log)
            if args.json:
                _emit_event({"type": "transcript", "text": text, "words": words})
            else:
                print(text)
            return 0

        origin, target, parts, words = args.origin, args.target, [], []
        auto_spans = True
        if args.job_file:
            with open(args.job_file, "r", encoding="utf-8") as handle:
                job = json.load(handle)
            origin = job.get("origin", "")
            target = job.get("target", "")
            parts = [[float(a), float(b)] for a, b in job.get("parts", [])]
            words = job.get("words") or []
            auto_spans = bool(job.get("auto_spans", True))
        if args.spans:
            parts = []
            for item in args.spans.split(","):
                a, b = item.split("-")
                parts.append([float(a), float(b)])
            auto_spans = False
        if not origin or not target:
            p.error("需要 --origin / --target 或 --job-file")

        out = run_pipeline(args.input, origin, target, parts, args.output_dir,
                           separate=(args.separate == "1"), device=args.device,
                           sep_model=args.sep_model, emit=emit_log,
                           progress=emit_progress, words=words,
                           auto_spans=auto_spans)
        if args.json:
            _emit_event({"type": "done", "path": os.path.abspath(out)})
        else:
            print("成品：", out)
        return 0
    except Cancelled:
        if args.json:
            _emit_event({"type": "cancelled"})
        return 2
    except Exception as exc:
        if args.json:
            _emit_event({"type": "error", "message": str(exc)})
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
