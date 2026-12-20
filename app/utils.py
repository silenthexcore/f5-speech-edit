# -*- coding: utf-8 -*-
"""通用工具：媒体探测、文本比对找时段、电平匹配。"""
import difflib
import os
import re
import subprocess
import sys

from .zh_simp import to_simplified


def get_ffmpeg():
    """返回可用的 ffmpeg 可执行文件路径（优先 imageio-ffmpeg 自带）。"""
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.exists(p):
            return p
    except Exception:
        pass
    return "ffmpeg"


def no_window_kwargs():
    """窗口模式下调用子进程时不弹黑框（仅 Windows 有效）。"""
    if sys.platform.startswith("win"):
        return {"creationflags": 0x08000000}  # CREATE_NO_WINDOW
    return {}


def format_size(num_bytes):
    """字节数转成 '1.2 GB' 这类可读文本。"""
    if num_bytes is None:
        return ""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def get_nvidia_gpu_name():
    """通过 nvidia-smi 获取显卡名称；不在界面线程初始化 CUDA。"""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=5, **no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    return lines[0] if lines else None


def run_hidden(cmd, **kwargs):
    """统一封装 subprocess.run：隐藏控制台窗口，并按字节解码输出。"""
    kwargs.setdefault("capture_output", True)
    kwargs.update(no_window_kwargs())
    r = subprocess.run(cmd, **kwargs)
    if isinstance(r.stdout, bytes):
        r.stdout = r.stdout.decode("utf-8", "replace")
    if isinstance(r.stderr, bytes):
        r.stderr = r.stderr.decode("utf-8", "replace")
    return r


def probe_media(path):
    """探测媒体文件，返回 dict(kind, duration, width, height, fps, has_audio)。"""
    ff = get_ffmpeg()
    # ffmpeg 的信息在 stderr；中文系统上可能是 GBK，按字节取再容错解码
    r = run_hidden([ff, "-hide_banner", "-i", path])
    text = r.stderr or ""
    info = {"kind": "audio", "duration": 0.0, "width": 0, "height": 0,
            "fps": 0.0, "has_audio": False}
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", text)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if "Video:" in text:
        info["kind"] = "video"
        # 只认 "宽x高" 这种独立数字对，别把 codec tag（0x31637661）当成分辨率
        m = re.search(r"(?<![0-9A-Za-z])(\d{2,5})x(\d{2,5})(?![0-9A-Za-z])", text)
        if m:
            info["width"], info["height"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
        if m:
            info["fps"] = float(m.group(1))
    if "Audio:" in text:
        info["has_audio"] = True
    return info


def unique_output_path(path):
    """避免覆盖：若文件已存在，生成 ' (2)' / ' (3)' 后缀。"""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while True:
        cand = f"{root} ({i}){ext}"
        if not os.path.exists(cand):
            return cand
        i += 1


def to_simplified_words(transcript, words):
    """把整段转写和词级时间戳统一转成简体。

    转换是等长 1:1 替换，所以词在原文稿里的字符位置不变；按原位置从转换后的
    整段文稿里切出对应的词，保证词与文稿逐字一致（短语级转换也不会因词边界断开）。
    """
    conv = to_simplified(transcript)
    items = words or []
    if len(conv) != len(transcript):
        # 理论上不会发生（映射表只保留等长替换），兜底逐个转换
        return conv, [dict(w, word=to_simplified(w.get("word") or "")) for w in items]
    out = []
    pos = 0
    for w in items:
        raw = w.get("word") or ""
        text = raw.strip()
        idx = transcript.find(text, pos) if text else -1
        if idx >= 0:
            word = conv[idx:idx + len(text)]
            pos = idx + len(text)
        else:
            word = to_simplified(raw)
        item = dict(w)
        item["word"] = word
        out.append(item)
    return conv, out


def build_word_offsets(transcript, words):
    """把 Whisper 词级时间戳映射到原文稿的字符位置。

    words: [{'start': float, 'end': float, 'word': str}, ...]
    返回 [(char_start, char_end, start, end), ...]。
    """
    offsets = []
    pos = 0
    for w in words:
        text = (w.get("word") or "").strip()
        if not text:
            continue
        idx = transcript.find(text, pos)
        if idx < 0:
            # 词在文稿里找不到（标点/空格差异），跳过该词
            continue
        offsets.append((idx, idx + len(text), float(w["start"]), float(w["end"])))
        pos = idx + len(text)
    return offsets


# ---------------- 发音比对：区分“真的读错”与同音字 / 标点改动 ----------------

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ["", "十", "百", "千", "万", "亿"]


def int_to_zh(n):
    """整数转中文读法，用于判断 “5” 与 “五”、“50” 与 “五十” 是否同音。"""
    n = int(n)
    if n == 0:
        return "零"
    s = str(n)
    if len(s) > len(_CN_UNITS):
        return s
    parts = []
    zero = False
    length = len(s)
    for i, ch in enumerate(s):
        digit = int(ch)
        pos = length - 1 - i
        if digit == 0:
            zero = True
            continue
        if zero and parts:
            parts.append("零")
        zero = False
        if digit == 1 and pos == 1 and not parts:
            parts.append("十")
        else:
            parts.append(_CN_DIGITS[digit] + _CN_UNITS[pos])
    return "".join(parts)


def pron_key(text):
    """把文本转成发音键（带声调拼音 / 字母 / 数字中文读法），忽略标点与空白。

    例如 “接搏→接驳”“鱼→渔”“线→限”“5→五”“50→五十”“2→两” 发音键相同，
    只需改文字、不必重生成音频；只改标点或空格也返回相同结果。
    繁体与简体、数字与中文读法先统一换算再比拼音（如 測試→测试 视为同音）。
    """
    text = to_simplified(text or "")
    text = re.sub(r"\d+", lambda m: int_to_zh(int(m.group(0))), text)
    try:
        from pypinyin import Style, lazy_pinyin
    except Exception:
        # 没有 pypinyin（极简环境）时退化为按字比较，至少能过滤标点改动
        return tuple(ch.lower() for ch in text
                     if ("\u4e00" <= ch <= "\u9fff") or (ch.isascii() and ch.isalnum()))
    keys = []
    buf = []

    def flush():
        if buf:
            for k in lazy_pinyin("".join(buf), style=Style.TONE3, tone_sandhi=False):
                # 数字 2 在量词前读“两”(liang3)、单独读“二”(er4)，都归到同一个键，
                # 这样 “2分钟→两分钟”“2000→两千” 不会被当成发音改动。
                keys.append("2" if k in ("er4", "liang3") else k)
            buf.clear()

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            buf.append(ch)
        else:
            flush()
            if ch.isascii() and ch.isalnum():
                keys.append(ch.lower())
    flush()
    return tuple(keys)


def _map_range(opcodes, c0, c1):
    """原文稿字符区间 [c0, c1] 映射到改后文稿的字符区间（含落在边界上的插入）。

    用于判断单个词被改成了什么；区间内没有对应文本（纯删除）时返回零长度区间。
    """
    b0 = b1 = None
    for tag, a0, a1, t0, t1 in opcodes:
        if tag == "equal":
            lo, hi = max(a0, c0), min(a1, c1)
            if lo < hi:
                s, e = t0 + (lo - a0), t0 + (hi - a0)
                b0 = s if b0 is None else min(b0, s)
                b1 = e if b1 is None else max(b1, e)
        elif tag == "replace":
            lo, hi = max(a0, c0), min(a1, c1)
            if lo < hi:
                # 按字符比例把词映射到替换块内的对应片段，不能把整块都算给每个词：
                # 例如 “測試→测试” 是一个 replace 块，逐词返回整块 “测试” 会让
                # “測” 的拼音（ce4）和 “测试”（ce4,shi4）不等，误判成发音改动，
                # 导致只是繁体→简体的词也被重生成。
                a_len = a1 - a0
                t_len = t1 - t0
                if t_len <= 0:
                    s = e = t0
                else:
                    s = t0 + int(round((lo - a0) * t_len / a_len))
                    e = t0 + int(round((hi - a0) * t_len / a_len))
                    if e <= s:
                        s = min(t1 - 1, max(t0, s))
                        e = min(t1, s + 1)
                b0 = s if b0 is None else min(b0, s)
                b1 = e if b1 is None else max(b1, e)
        elif tag == "delete":
            if a0 < c1 and a1 > c0:
                b0 = t0 if b0 is None else min(b0, t0)
                b1 = t0 if b1 is None else max(b1, t0)
        elif tag == "insert":
            if c0 <= a0 <= c1:
                b0 = t0 if b0 is None else min(b0, t0)
                b1 = t1 if b1 is None else max(b1, t1)
    if b0 is None:
        return None
    return b0, b1


def _refine_opcodes(origin, target):
    """字符级比对，并用“先繁转简再比”细化 replace 块。

    difflib 直接比繁体原文和简体改后文稿时，会把成片的字当成整块替换
    （如 “測試→测试”“扔點對齊→锚点对齐”），按比例切给每个词会错位。
    先把原块转成简体再比一次，繁体/简体对应的同音字就能对齐成 equal，
    词边界和替换片段才准确，也不会把只是繁简转换的词误判成发音改动。
    """
    out = []
    for tag, a0, a1, t0, t1 in difflib.SequenceMatcher(
            a=origin, b=target, autojunk=False).get_opcodes():
        if tag != "replace":
            out.append((tag, a0, a1, t0, t1))
            continue
        src = to_simplified(origin[a0:a1])
        dst = target[t0:t1]
        if len(src) == len(dst) and src == dst:
            out.append(("equal", a0, a1, t0, t1))
            continue
        for stag, sa0, sa1, sb0, sb1 in difflib.SequenceMatcher(
                a=src, b=dst, autojunk=False).get_opcodes():
            if stag == "equal":
                # 转简体后相同（如 點→点、測試→测试）：发音不变，按等长对齐
                out.append(("equal", a0 + sa0, a0 + sa1, t0 + sb0, t0 + sb1))
            else:
                out.append((stag, a0 + sa0, a0 + sa1, t0 + sb0, t0 + sb1))
    return out


def _is_pron_char(ch):
    """是否发音字符（汉字或 ASCII 字母数字），与 pron_key 保留的字符一致。"""
    return ("\u4e00" <= ch <= "\u9fff") or (ch.isascii() and ch.isalnum())


def _split_pron_segments(text):
    """把文本切成 [(是否发音字符, 片段), ...]；标点、空白等非发音字符单独成段。"""
    segs = []
    for ch in text or "":
        flag = _is_pron_char(ch)
        if segs and segs[-1][0] == flag:
            segs[-1][1].append(ch)
        else:
            segs.append((flag, [ch]))
    return [(flag, "".join(chars)) for flag, chars in segs]


def build_diff_html(origin, target):
    """生成“以原文稿为底”的彩色改动标注 HTML，供界面展示检测结果。

    样式约定（与界面图例一致）：
    - 原读错的字：浅红字 + 深红底 + 删除线；
    - 改后的字：浅绿字 + 深绿底 + 加粗；
    - 同音字 / 标点 / 繁简 / 数字读法等发音不变的改动：浅蓝字 + 深蓝底 + 下划线
      （只改文字，不会重生成音频）。
    发音改动块里夹带的标点 / 空白（如 “背永→。备用”“罗顺→螺栓，”）不参与发音，
    同样按“标点（不重生成）”标蓝，不会跟着读错的字一起标成绿色“改后的字”。
    返回 (html, stats)，stats = {"changed": 发音改动块数, "neutral": 同音/标点改动块数}。
    """
    import html as _html

    def esc(text):
        return (_html.escape(text or "").replace(" ", "&nbsp;")
                .replace("\n", "<br>"))

    parts = []
    changed_blocks = 0
    neutral_blocks = 0
    for tag, a0, a1, t0, t1 in _refine_opcodes(origin or "", target or ""):
        oa, tb = (origin or "")[a0:a1], (target or "")[t0:t1]
        if tag == "equal":
            parts.append(esc(tb))
            continue
        if pron_key(oa) == pron_key(tb):
            # 纯标点删除等目标为空的情况不用标出来，避免整段标点都变红
            if tb:
                neutral_blocks += 1
                parts.append(
                    '<span style="color:#8fb0ff; background-color:#23324d; '
                    'text-decoration:underline;">' + esc(tb) + "</span>")
            continue
        changed_blocks += 1
        # 原读错的字：只把发音字符标红删除线，标点 / 空格不算读错
        for is_pron, seg in _split_pron_segments(oa):
            if is_pron:
                parts.append(
                    '<span style="color:#ff9a9e; background-color:#4a2326; '
                    'text-decoration:line-through;">' + esc(seg) + "</span>")
        # 改后的字：发音字符标绿；夹在前后的标点单独标成“标点（不重生成）”
        for is_pron, seg in _split_pron_segments(tb):
            if is_pron:
                parts.append(
                    '<span style="color:#7ee2a8; background-color:#1f3a2c; '
                    'font-weight:600;">' + esc(seg) + "</span>")
            elif seg:
                neutral_blocks += 1
                parts.append(
                    '<span style="color:#8fb0ff; background-color:#23324d; '
                    'text-decoration:underline;">' + esc(seg) + "</span>")
    html = '<div style="line-height:150%;">' + "".join(parts) + "</div>"
    return html, {"changed": changed_blocks, "neutral": neutral_blocks}


def map_window_text(opcodes, target, c0, c1):
    """取原文稿字符区间 [c0, c1] 在改后文稿里对应的文本（用于窗口的完整文本）。

    替换块按字符比例切分，保证相邻窗口各自取到的文本能拼回完整改后文稿。
    """
    parts = []
    for tag, a0, a1, t0, t1 in opcodes:
        if tag == "equal":
            lo, hi = max(a0, c0), min(a1, c1)
            if lo < hi:
                parts.append((t0 + lo - a0, t0 + hi - a0))
        elif tag == "insert":
            # 落在窗口开头边界上的插入（a0 == c0）属于窗口音频之前的内容，不能算进
            # 这个窗口的文本（否则窗口音频里没这句话，文字和语音对不上）；
            # 落在窗口结尾边界上的插入（a0 == c1）由这个窗口负责生成，保留。
            if c0 <= a0 <= c1 and not (a0 == c0 and c0 > 0):
                parts.append((t0, t1))
        elif tag == "replace":
            lo, hi = max(a0, c0), min(a1, c1)
            if lo < hi:
                a_len = a1 - a0
                t_len = t1 - t0
                b_start = t0 + int(round((lo - a0) * t_len / a_len))
                b_end = t0 + int(round((hi - a0) * t_len / a_len))
                if b_end > b_start:
                    parts.append((b_start, b_end))
    if not parts:
        return ""
    parts.sort()
    pieces = []
    cur_s, cur_e = parts[0]
    for s, e in parts[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            pieces.append(target[cur_s:cur_e])
            cur_s, cur_e = s, e
    pieces.append(target[cur_s:cur_e])
    return "".join(pieces)


# ---------------- 能量包络：修正 Whisper 词时间戳 ----------------

class _Envelope:
    """10ms 短时能量包络，把词边界吸附到真实语音并去掉拉长到静音里的尾巴。"""

    HOP = 0.01
    WIN = 0.02
    GAP = 0.15          # 连续语音内部允许的短暂停顿（爆破音、塞擦音）

    def __init__(self, audio, sr):
        try:
            import numpy as np
        except Exception:
            np = None
        self._np = np
        self.sr = int(sr)
        self.duration = len(audio) / float(sr) if sr else 0.0
        hop = max(1, int(self.HOP * sr))
        win = max(1, int(self.WIN * sr))
        if np is not None:
            x = np.asarray(audio, dtype=np.float64).reshape(-1)
            if len(x) < win:
                x = np.pad(x, (0, win - len(x)))
            cs = np.concatenate(([0.0], np.cumsum(x * x)))
            n = max(1, (len(x) - win) // hop + 1)
            idx = np.arange(n) * hop
            rms = np.sqrt(np.maximum(0.0, (cs[idx + win] - cs[idx]) / win))
            p95 = float(np.percentile(rms, 95)) if n else 0.0
        else:
            # 纯 Python 兜底（界面壳没有 numpy）：audio 为 wave 读出的 int16 序列
            import math
            x = list(audio)
            if len(x) < win:
                x = x + [0] * (win - len(x))
            n = max(1, (len(x) - win) // hop + 1)
            rms = []
            scale = 1.0 / 32768.0
            for k in range(n):
                s0 = k * hop
                seg = x[s0:s0 + win]
                rms.append(math.sqrt(sum(v * v for v in seg) / win) * scale)
            ordered = sorted(rms)
            p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
        self.rms = rms
        # 语音峰值约 0.15~0.3；静音/分离残留远低于该阈值
        self.thr = max(0.008, 0.12 * p95)
        self.step = hop / float(sr)
        self.clusters = self._clusters()

    def _clusters(self):
        if self._np is not None:
            active = self.rms >= self.thr
        else:
            active = [v >= self.thr for v in self.rms]
        gap = int(round(self.GAP / self.step))
        out = []
        i, n = 0, len(active)
        while i < n:
            if not active[i]:
                i += 1
                continue
            last = j = i
            while j < n:
                if active[j]:
                    last = j
                elif j - last > gap:
                    break
                j += 1
            out.append((i * self.step, (last + 1) * self.step))
            i = j
        return out

    def valley(self, t_lo, t_hi, prefer):
        """在 [t_lo, t_hi] 内找能量最低点，用来避开在音节中间下刀。"""
        lo = max(0, int(round(t_lo / self.step)))
        hi = min(len(self.rms), int(round(t_hi / self.step)))
        if hi <= lo:
            return prefer
        if self._np is not None:
            best = int(self._np.argmin(self.rms[lo:hi]))
        else:
            seg = self.rms[lo:hi]
            best = min(range(len(seg)), key=seg.__getitem__)
        return (lo + best) * self.step

    def _local_minima(self, lo, hi):
        """返回 rms[lo:hi] 内部的局部极小点下标（平底谷取中心，不含区间端点）。"""
        n = len(self.rms)
        lo = max(0, min(n, lo))
        hi = max(lo, min(n, hi))
        if hi - lo < 3:
            return []
        rms = self.rms
        out = []
        i = lo + 1
        while i < hi - 1:
            j = i
            while j + 1 < hi - 1 and rms[j + 1] == rms[i]:
                j += 1
            if rms[i - 1] > rms[i] and rms[j + 1] > rms[j]:
                out.append((i + j) // 2)
            i = j + 1
        return out

    def valley_near(self, t_lo, t_hi, target, fallback=None):
        """在 [t_lo, t_hi] 内找离 target 最近的“像样的”能量谷（音节边界）。

        只认真实下凹的谷（深度至少为两侧峰值的 40% 或低于静音阈值），
        排除音节内部幅度抖动造成的小凹坑。
        """
        n = len(self.rms)
        lo = max(0, min(n, int(round(t_lo / self.step))))
        hi = max(lo, min(n, int(round(t_hi / self.step))))
        cands = self._local_minima(lo, hi)
        if not cands:
            if fallback is not None:
                return fallback
            return self.valley(t_lo, t_hi, target)
        span = max(3, int(round(0.25 / self.step)))
        rms = self.rms
        n = len(rms)
        good, weak = [], []
        for idx in cands:
            # 向左右走到最近的峰，只认“相对两侧峰值明显下凹”的谷
            i = idx
            while i > 0 and rms[i - 1] >= rms[i]:
                i -= 1
            j = idx
            while j + 1 < n and rms[j + 1] >= rms[j]:
                j += 1
            v = rms[idx]
            peak = min(rms[i], rms[j])
            if v <= 0.6 * peak or v < self.thr:
                good.append(idx)
            elif v <= 0.82 * peak:
                weak.append(idx)
        pool = good or weak or cands
        best = min(pool, key=lambda idx: abs(idx * self.step - target))
        # 合格的谷离目标太远（>0.12s，例如两个音节连读得很紧、中间只是浅谷）时，
        # 退一步在目标附近 ±0.12s 内找浅谷，避免把下一个没改的词一起吞进改动段
        if abs(best * self.step - target) > 0.12 and weak:
            near = [idx for idx in weak if abs(idx * self.step - target) <= 0.12]
            if near:
                best = min(near, key=lambda idx: abs(idx * self.step - target))
        return best * self.step

    def pad_span(self, a, b, pad):
        """按 pad 向两侧留余量；但簇内音节边界不外扩，避免切进相邻音节的半个字。"""
        s, e = a - pad, b + pad
        for ca, cb in self.clusters:
            if ca >= b:
                break
            if cb <= a:
                continue
            if ca < a - 0.005 and cb > a + 0.005:
                s = a
            if ca < b - 0.005 and cb > b + 0.005:
                e = b
        return max(0.0, s), min(self.duration, e)

    def refine(self, off):
        """返回词对应的真实语音区间 (a, b)；整词落在静音里（Whisper 幻觉）返回 None。"""
        s, e = float(off["s"]), float(off["e"])
        n_chars = max(1, off["c1"] - off["c0"])
        dur = e - s
        if dur > 0.95 + 0.25 * n_chars:
            # Whisper 常把词尾拉长到后面的静音里，起点也可能偏晚：
            # 往前多留一点余量，向后只取开头一小段作为探测区间
            probe_a = max(0.0, s - 0.30)
            probe_b = s + max(0.45, 0.32 * n_chars) + 0.20
        else:
            probe_a = max(0.0, s - 0.12)
            probe_b = e + 0.05
        probe_b = min(probe_b, self.duration)
        hits = [(a, b) for (a, b) in self.clusters if b > probe_a and a < probe_b]
        if not hits:
            # 只在起点附近（略向前、主要向后）找，避免把紧挨在前面的上一句话抓过来。
            # 有些词 Whisper 给的时间整体偏早（如“上”标 170.02，实际 170.66 才说），
            # 向后至少找 0.9 秒，不然真实说出的词会被当成静音幻觉词丢掉。
            fallback_end = min(self.duration, max(probe_b, s + 0.9))
            hits = [(a, b) for (a, b) in self.clusters
                    if b > s - 0.12 and a < fallback_end]
            if not hits:
                return None
        # 取离词起点最近的一簇，避免把远处另一句话或前一个词并进来
        def _dist(ab):
            a, b = ab
            if a <= s <= b:
                return 0.0
            return min(abs(a - s), abs(b - s))

        hits.sort(key=_dist)
        ca, cb = hits[0]
        a, b = ca, cb
        if ca < probe_a - 0.05:
            # 簇内词边界：取离词起点最近的局部能量谷，别选到更前面那个音节的谷
            lo = max(ca, s - 0.30)
            hi = min(cb, s + 0.08)
            if hi <= lo:
                a = max(ca, min(cb, s))
            else:
                a = self.valley_near(lo, hi, s, fallback=max(ca, min(cb, s)))
        # 词尾：簇还在往后延伸（后面紧跟着别的词）时在预计词尾附近找能量谷。
        # 预计词尾至少比起点晚 0.12s：时间戳偏早时 a 可能已经超过 probe_b。
        eff_b = max(probe_b, a + 0.12)
        if cb > eff_b + 0.20:
            lo = max(a, eff_b - 0.10)
            hi = min(cb, eff_b + 0.28)
            if hi <= lo:
                b = min(cb, eff_b)
            else:
                b = self.valley_near(lo, hi, eff_b, fallback=min(cb, eff_b))
        if b - a < 0.04:
            b = min(cb, a + 0.12) if cb > a + 0.04 else min(e + 0.05, a + 0.12)
        return round(a, 3), round(max(b, a + 0.04), 3)


def _guess_word_time(off):
    """没有音频时按字数估算词时长，至少截断明显被拉长的尾巴。

    时长为 0（Whisper 在静音里补出来的词）返回 None，直接丢弃。
    """
    s, e = float(off["s"]), float(off["e"])
    if e - s < 0.02:
        return None
    n_chars = max(1, off["c1"] - off["c0"])
    if e - s > 1.15 + 0.25 * n_chars:
        e = s + max(0.45, 0.32 * n_chars) + 0.12
    return round(s, 3), round(e, 3)


class EditPlan:
    """一次改动的完整规划：要重生成的时段、对应词下标，以及窗口文本映射。"""

    def __init__(self, origin, target, offsets, opcodes, items, extents, skipped,
                 inserts=None):
        self.origin = origin
        self.target = target
        self.offsets = offsets          # [{'c0','c1','s','e','word'}, ...]
        self.opcodes = opcodes
        self.items = items              # [{'span':[s,e], 'first':k, 'last':k, 'changed':[k...]}]
        self.extents = extents          # 每个词修正后的语音区间 (a,b) 或 None
        self.skipped = skipped          # 因同音/标点被忽略的词数
        # 补写到文稿里的新词对应的原声语音（Whisper 漏识别）：[{'span':[s,e], 'text':...}]
        self.inserts = inserts or []

    @property
    def spans(self):
        return [list(item["span"]) for item in self.items]

    def window_text(self, first, last):
        """取词下标 [first, last] 这段连续词在改后文稿里的完整文本。"""
        if not self.offsets or first < 0 or last >= len(self.offsets):
            return ""
        c0 = self.offsets[first]["c0"]
        c1 = self.offsets[last]["c1"]
        return map_window_text(self.opcodes, self.target, c0, c1)


def plan_edits(origin_text, target_text, words, pad=0.05, audio=None, sr=24000,
               merge_gap=0.25):
    """规划语音编辑：找出真正影响发音的改动词，修正时间戳并合并成时段。

    - 只改标点 / 空格 / 同音字的改动不会触发音频重生成；
    - audio（人声波形）可选：提供时用能量包络校正 Whisper 词时间戳，
      去掉拉长到静音里的尾巴，并跳过落在静音里的 Whisper 幻觉词；
    - 返回 EditPlan。
    """
    origin = origin_text or ""
    target = target_text or ""
    offsets = [{"c0": c0, "c1": c1, "s": s, "e": e, "word": origin[c0:c1]}
               for (c0, c1, s, e) in build_word_offsets(origin, words or [])]
    if not offsets or origin == target:
        return EditPlan(origin, target, [], [], [], [], 0)

    env = _Envelope(audio, sr) if audio is not None else None
    extents = [env.refine(off) if env is not None else _guess_word_time(off)
               for off in offsets]

    # 在完整原文稿上对齐（不删幻觉词）：删掉静音里的词会让改后文稿里对应的字
    # 没有原文可配（如 “測試→测试” 里的“試”被删后变成 “測→测试”），把同音字
    # 误判成发音改动。没有真实语音的词（extents 为 None）在下面按词跳过即可。
    opcodes = _refine_opcodes(origin, target)
    # 整块替换前后发音相同的块（数字→中文：2→两、标点差异等）直接当作没改
    neutral = set()
    for op in opcodes:
        tag, a0, a1, t0, t1 = op
        if tag != "equal" and pron_key(origin[a0:a1]) == pron_key(target[t0:t1]):
            neutral.add(op)
    changed = {}
    skipped = 0
    # Whisper 偶尔会漏掉一整句（音频里有人说话，但文稿里没有对应词）。用户在改后文稿里
    # 补上这句时，如果插入的文字直接挂在相邻词上，会把好几个字硬塞进相邻词很短的时长里。
    # 若插入点前后两个词之间确实有一段没被任何词覆盖的真实语音，那多半就是 Whisper
    # 漏掉的那句话，原声里已经说了：保留原声不重生成（硬塞/重生成容易丢字或变音色），
    # 也不牵连相邻词。F5-TTS 的时长固定，没法凭空把一句新话塞进 0.2 秒的缝里。
    inserts = []
    synthetic_ops = set()
    if env is not None:
        for op in opcodes:
            tag, a0, a1, t0, t1 = op
            if tag != "insert" or op in neutral:
                continue
            ins_text = target[t0:t1]
            if not pron_key(ins_text):
                continue
            prev_k = next_k = None
            for k, off in enumerate(offsets):
                if extents[k] is None:
                    continue
                if off["c1"] <= a0:
                    prev_k = k
                elif off["c0"] >= a0 and next_k is None:
                    next_k = k
            if prev_k is None or next_k is None:
                continue
            gap_a, gap_b = extents[prev_k][1], extents[next_k][0]
            if gap_b - gap_a < 0.35:
                continue
            cands = [(ca, cb) for (ca, cb) in env.clusters
                     if ca >= gap_a - 0.02 and cb <= gap_b + 0.02 and cb - ca >= 0.2]
            if not cands:
                continue
            ca, cb = max(cands, key=lambda c: c[1] - c[0])
            inserts.append({
                "span": [round(max(0.0, ca - pad), 3),
                         round(min(env.duration, cb + pad), 3)],
                "text": ins_text.strip(),
            })
            synthetic_ops.add(op)
    for k, off in enumerate(offsets):
        if extents[k] is None:
            continue
        affected = False
        neutral_hit = False
        for op in opcodes:
            tag, a0, a1, t0, t1 = op
            if tag == "equal":
                continue
            hit = ((tag in ("replace", "delete") and a0 < off["c1"] and a1 > off["c0"])
                   or (tag == "insert" and off["c0"] <= a0 <= off["c1"]))
            if not hit:
                continue
            if op in neutral:
                neutral_hit = True
                continue
            if op in synthetic_ops:
                continue
            affected = True
            break
        if not affected:
            if neutral_hit:
                skipped += 1
            continue
        rng = _map_range(opcodes, off["c0"], off["c1"])
        snippet = target[rng[0]:rng[1]] if rng else ""
        if pron_key(off["word"]) == pron_key(snippet):
            skipped += 1
            continue
        changed[k] = snippet

    items = []
    if changed:
        # 纯删除的词（如“揭发垫机”→“发电机”里的“揭”）：带上后面 1~2 个词一起重生成，
        # 让多出来的时长自然分摊到整段，而不是把某个音节拖得很长
        for k in sorted(changed):
            if changed[k] != "":
                continue
            added = 0
            for j in range(k + 1, len(offsets)):
                if added >= 2:
                    break
                if extents[j] is None:
                    continue
                if j not in changed:
                    rng = _map_range(opcodes, offsets[j]["c0"], offsets[j]["c1"])
                    changed[j] = target[rng[0]:rng[1]] if rng else ""
                added += 1

        # 先按相邻改动词分组，再合并时间上重叠或很接近的组
        groups = []
        for k in sorted(changed):
            ext = extents[k]
            if ext is None:
                continue
            if groups and k == groups[-1]["last"] + 1:
                prev_b = max(extents[x][1] for x in groups[-1]["ks"])
                if ext[0] - prev_b <= 0.30:
                    groups[-1]["ks"].append(k)
                    groups[-1]["last"] = k
                    continue
            groups.append({"ks": [k], "first": k, "last": k})

        def group_span(g):
            return (min(extents[k][0] for k in g["ks"]),
                    max(extents[k][1] for k in g["ks"]))

        merged = []
        for g in groups:
            a, b = group_span(g)
            if merged:
                pa, pb = group_span(merged[-1])
                if a - pb <= merge_gap:
                    merged[-1]["ks"].extend(g["ks"])
                    merged[-1]["last"] = max(merged[-1]["last"], g["last"])
                    continue
            merged.append(g)

        duration = env.duration if env is not None else None
        for g in merged:
            a, b = group_span(g)
            if env is not None:
                s, e = env.pad_span(a, b, pad)
            else:
                s = max(0.0, a - pad)
                e = b + pad
            if duration is not None:
                e = min(e, duration)
            items.append({
                "span": [round(s, 3), round(e, 3)],
                "first": g["first"],
                "last": g["last"],
                "changed": sorted(g["ks"]),
            })
    items.sort(key=lambda it: it["span"][0])
    return EditPlan(origin, target, offsets, opcodes, items, extents, skipped,
                    inserts=inserts)


def find_edit_spans(origin_text, target_text, words, pad=0.05, audio=None, sr=24000):
    """比对原文稿与改后文稿，找出需要重生成的发音时段。

    返回 [[start, end], ...]（秒，已按 pad 向外扩展）；同音字 / 标点改动会被忽略，
    找不到需要改发音的时段返回 []。
    """
    plan = plan_edits(origin_text, target_text, words, pad=pad, audio=audio, sr=sr)
    return plan.spans


def merge_spans(spans, gap=0.05):
    """合并时间上重叠或接近的段（供外部调用）。"""
    spans = sorted([list(map(float, s)) for s in spans])
    out = []
    for s, e in spans:
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def db_rms(samples):
    """均方根电平（dB），samples 为 numpy float32 数组。"""
    import numpy as np
    v = float(np.sqrt(np.mean(np.square(samples))) + 1e-12)
    return 20.0 * np.log10(v)


def level_match_span(edit, orig, start, end, sr, fade=0.03, min_gain=0.25, max_gain=4.0):
    """把 edit 中 [start, end) 段缩放到与 orig 同段相近的 RMS，两端平滑过渡。

    - 增益限制在 [min_gain, max_gain]：生成结果几乎无声时绝不放大噪声；
    - 生成段与原始段电平差太多时不做硬拉，交给上层重试 / 保留原声。
    返回修改后的 edit 副本（numpy float32）。
    """
    import numpy as np
    out = edit.copy()
    s, e = int(start * sr), int(end * sr)
    s = max(0, s)
    e = min(len(edit), len(orig), e)
    if e <= s:
        return out
    rms_o = float(np.sqrt(np.mean(np.square(orig[s:e]))))
    rms_e = float(np.sqrt(np.mean(np.square(edit[s:e]))))
    if rms_o <= 1e-6 or rms_e <= 1e-6:
        return out
    g = min(max(rms_o / rms_e, min_gain), max_gain)
    if abs(g - 1.0) < 0.03:
        return out
    out[s:e] = edit[s:e] * g
    # 边界做增益渐变，避免接缝处音量突变
    f = max(1, int(fade * sr))
    for (a, b, ga, gb) in [(s - f, s, 1.0, g), (e, e + f, g, 1.0)]:
        a = max(0, a)
        b = min(len(out), b)
        if b > a:
            w = np.linspace(ga, gb, b - a, dtype=np.float32)
            out[a:b] = edit[a:b] * w
    return out
