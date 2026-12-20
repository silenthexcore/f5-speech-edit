# -*- coding: utf-8 -*-
"""字幕文件解析与自动匹配：把 .srt / .vtt / .ass / .ssa 字幕导入为“改后文本”。

参考行业常见做法：
- 编码自动识别：BOM（UTF-8 / UTF-16）优先，其次严格 UTF-8、GB18030、Big5，
  按“像不像正常中文文本”挑最可信的一种，不要求用户手动选编码；
- 格式按内容嗅探（不只看扩展名）：ASS/SSA、WebVTT、SRT 都能解析；
- 去掉序号、时间轴、ASS 特效标签（{\\an8} 等）、HTML 标签（<i>、<font>）、
  VTT 注记 / 样式块，只保留台词，并把多行 / 多条字幕按中文习惯拼成连续文稿；
- 统一转成简体中文（复用内置繁→简映射表，等长替换）；
- 选择视频 / 音频时，按文件名自动匹配同目录（及 Subs / Subtitles / 字幕 子目录）
  下最像的字幕文件，例如：
      小林的探险之旅 · EP003 天坑电梯_clone_hehuanshan_reftext.mp4
   ↔  小林的探险之旅 · EP003 天坑电梯_字幕.srt
"""
import difflib
import html
import os
import re
import unicodedata

from .zh_simp import to_simplified

SUBTITLE_EXTS = (".srt", ".vtt", ".ass", ".ssa")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_TIME_ARROW_RE = re.compile(
    r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


# ---------------- 编码识别 ----------------

def _plausibility(text):
    """估计一段解码结果像不像正常字幕文本（中文 / 英文 / 常用标点占比）。"""
    sample = text[:4000]
    if not sample:
        return 0.0
    good = 0
    for ch in sample:
        o = ord(ch)
        if ch in "\r\n\t " or 32 <= o < 127 or 0x4E00 <= o <= 0x9FFF:
            good += 1
        elif ch in "，。！？；：、“”‘’（）《》【】—…·～":
            good += 1
        elif ch == "\ufffd":
            good -= 3
    return good / len(sample)


def decode_bytes(raw):
    """自动识别字幕文件编码，返回 (文本, 编码名)。"""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", "replace"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", "replace"), "utf-16"
    # 没有 BOM 的 UTF-16：ASCII 字符高位是 NUL，文件里会有大量 \x00
    if raw and raw.count(b"\x00") > len(raw) // 4:
        enc = "utf-16-le" if raw[1:2] == b"\x00" else "utf-16-be"
        try:
            return raw.decode(enc), "utf-16"
        except UnicodeDecodeError:
            pass
    # UTF-8 严格解码成功基本可以确定（GBK/Big5 字节几乎不可能恰好组成合法 UTF-8 中文）
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    best = None
    for enc in ("gb18030", "big5"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        score = _plausibility(text)
        if best is None or score > best[2]:
            best = (text, enc, score)
    if best is not None:
        return best[0], best[1]
    return raw.decode("utf-8", "replace"), "utf-8(容错)"


# ---------------- 格式识别与解析 ----------------

def detect_format(text):
    """按内容判断字幕格式，返回 'ass' / 'vtt' / 'srt'。"""
    low = text.lower()
    if "[script info]" in low or "[events]" in low or re.search(r"^\s*dialogue\s*:", low, re.M):
        return "ass"
    head = text.lstrip("\ufeff \t\r\n").splitlines()[:3]
    if head and head[0].strip().upper().startswith("WEBVTT"):
        return "vtt"
    return "srt"


def _clean_line(line):
    line = _ZERO_WIDTH_RE.sub("", line)
    line = _HTML_TAG_RE.sub("", line)
    line = html.unescape(line)
    line = re.sub(r"[ \t\u3000]+", " ", line).strip()
    return line


def _need_space(left, right):
    """拼接两段文本时是否需要空格：只对英文 / 数字单词之间加空格，中文直接相连。"""
    if not left or not right:
        return False
    a, b = left[-1], right[0]
    return a.isascii() and a.isalnum() and b.isascii() and b.isalnum()


def _join_pieces(pieces):
    out = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if out and _need_space(out, piece):
            out += " "
        out += piece
    return out


def _parse_timed_text(text):
    """解析 SRT / WebVTT：返回每条字幕的文本列表（不含时间轴 / 序号 / 标记）。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text.strip())
    cues = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        first_up = lines[0].upper()
        # WEBVTT 头：可能单独成块，也可能和第一条字幕挤在同一块里
        if first_up.startswith("WEBVTT"):
            lines = lines[1:]
            if not lines:
                continue
            first_up = lines[0].upper()
        # NOTE 注释块、STYLE / REGION 样式块都不是台词
        if first_up.startswith(("NOTE", "STYLE", "REGION")):
            continue
        ts_indices = [i for i, ln in enumerate(lines)
                      if "-->" in ln and _TIME_ARROW_RE.search(ln)]
        # 同一块里可能有多条字幕（不规范的 SRT 漏了空行），按时间轴逐条切开
        for n, k in enumerate(ts_indices):
            end = ts_indices[n + 1] if n + 1 < len(ts_indices) else len(lines)
            seg = lines[k + 1:end]
            # 漏空行的下一条序号（纯数字 + 紧跟时间轴）不算台词
            if end < len(lines) and seg and seg[-1].isdigit():
                seg = seg[:-1]
            cue_lines = []
            for ln in seg:
                if "-->" in ln:
                    break
                cleaned = _clean_line(ln)
                if cleaned:
                    cue_lines.append(cleaned)
            if cue_lines:
                cues.append(_join_pieces(cue_lines))
    return cues


def _parse_ass(text):
    """解析 ASS / SSA 的 [Events] Dialogue 行。"""
    cues = []
    section = ""
    fields = None
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line.strip("[]").strip().lower()
            continue
        if section != "events":
            continue
        low = line.lower()
        if low.startswith("format:"):
            fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            continue
        if not low.startswith("dialogue:"):
            continue
        body = line.split(":", 1)[1]
        if fields and "text" in fields:
            idx = fields.index("text")
            parts = body.split(",", len(fields) - 1)
            raw_text = parts[idx] if len(parts) > idx else parts[-1]
        else:
            raw_text = body.split(",", 9)[-1]
        raw_text = _ASS_TAG_RE.sub("", raw_text)
        raw_text = raw_text.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
        lines = [_clean_line(p) for p in raw_text.split("\n")]
        joined = _join_pieces([p for p in lines if p])
        if joined:
            cues.append(joined)
    return cues


def parse_subtitle_text(text):
    """解析字幕文本，返回 dict(format, cues, n_cues, text)。

    text 是拼好的连续文稿（已转简体），可直接填入“改后文本”。
    """
    text = (text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    fmt = detect_format(text)
    if fmt == "ass":
        cues = _parse_ass(text)
    else:
        cues = _parse_timed_text(text)
    cues = [re.sub(r"[ \t\u3000]+", " ", _ZERO_WIDTH_RE.sub("", c)).strip() for c in cues]
    cues = [c for c in cues if c]
    joined = _join_pieces(cues)
    joined = to_simplified(joined)
    return {"format": fmt, "cues": cues, "n_cues": len(cues), "text": joined}


def load_subtitle(path):
    """读取字幕文件（自动识别编码和格式），返回解析结果并带上 path / encoding。"""
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.strip():
        raise ValueError("字幕文件是空的")
    text, encoding = decode_bytes(raw)
    info = parse_subtitle_text(text)
    if not info["text"]:
        raise ValueError("字幕文件里没有可用的台词文本")
    info["path"] = path
    info["encoding"] = encoding
    return info


# ---------------- 同目录字幕自动匹配 ----------------

# 字幕文件名里常见的语言 / 修饰词（会从末尾反复去掉后再和视频名比对）
_DECOR_TOKENS = (
    "字幕", "中字", "中文", "简体", "繁体", "双语", "中英", "简中", "繁中",
    "subtitle", "subtitles", "subs", "sub", "default", "forced", "sdh",
    "zh-cn", "zh-hans", "zh-hant", "zh-tw", "zh", "chs", "cht", "cn", "chinese",
    "en", "eng", "english",
)
_ZH_TOKENS = {
    "zh", "zh-cn", "zh-hans", "zh-hant", "zh-tw", "chs", "cht", "cn", "chinese",
    "中文", "中字", "简体", "繁体", "双语", "中英", "简中", "繁中",
}
_EN_TOKENS = {"en", "eng", "english"}
_SEPS = "._- \u00b7"


def _norm_stem(stem):
    """归一化文件名主干：小写、全角转半角、去掉语言 / “字幕”等后缀和分隔符。"""
    s = unicodedata.normalize("NFKC", stem).lower()
    changed = True
    while changed:
        changed = False
        s = s.strip(_SEPS + "[]()（）【】")
        for tok in _DECOR_TOKENS:
            for sep in _SEPS:
                suffix = sep + tok
                if s.endswith(suffix) and len(s) > len(suffix):
                    s = s[:-len(suffix)]
                    changed = True
                    break
            if changed:
                break
        if not changed and s.endswith("字幕") and len(s) > 2:
            s = s[:-2]
            changed = True
    return re.sub(r"[\s\u00b7_\-.,，、（）()【】\[\]]+", "", s)


def _lang_bonus(name):
    low = unicodedata.normalize("NFKC", name).lower()
    parts = set(re.split(r"[._\-\s()（）\[\]\u00b7]+", low))
    if parts & _ZH_TOKENS or any(k in low for k in ("简体", "繁体", "中文", "中字", "双语")):
        return 0.06
    if parts & _EN_TOKENS:
        return -0.06
    return 0.0


def _boundary_ok(longer, idx, length):
    """子串边界不能把数字从中间切开（避免 EP003 误配 EP0030）。"""
    before = longer[idx - 1] if idx > 0 else ""
    after = longer[idx + length] if idx + length < len(longer) else ""
    return not (before.isascii() and before.isdigit()) and not (after.isascii() and after.isdigit())


def _contains_token(longer, shorter):
    if len(shorter) < 2:
        return False
    start = 0
    while True:
        idx = longer.find(shorter, start)
        if idx < 0:
            return False
        if _boundary_ok(longer, idx, len(shorter)):
            return True
        start = idx + 1


def _match_score(media_stem, sub_stem):
    a, b = _norm_stem(media_stem), _norm_stem(sub_stem)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # 包含关系：带前后缀（成片 / clone / 修复）、或字幕只写了集名 / 副标题
    if _contains_token(a, b):
        return 0.82 + 0.18 * (len(b) / len(a))
    if _contains_token(b, a):
        return 0.82 + 0.18 * (len(a) / len(b))
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    return 0.8 * ratio if ratio >= 0.75 else 0.0


def find_sidecar_subtitle(media_path):
    """在媒体文件同目录（及常见字幕子目录）里找最匹配的字幕文件；没有返回 None。"""
    if not media_path:
        return None
    media_abs = os.path.abspath(media_path)
    media_dir = os.path.dirname(media_abs)
    if not os.path.isdir(media_dir):
        return None
    media_stem = os.path.splitext(os.path.basename(media_abs))[0]
    search_dirs = [media_dir]
    for sub in ("Subs", "subs", "Subtitles", "subtitles", "字幕"):
        d = os.path.join(media_dir, sub)
        if os.path.isdir(d):
            search_dirs.append(d)
    best = None
    seen = set()
    for depth, folder in enumerate(search_dirs):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            stem, ext = os.path.splitext(name)
            if ext.lower() not in SUBTITLE_EXTS:
                continue
            full = os.path.join(folder, name)
            if full in seen or not os.path.isfile(full):
                continue
            seen.add(full)
            score = _match_score(media_stem, stem)
            if score < 0.78:
                continue
            score += _lang_bonus(stem)
            if ext.lower() == ".srt":
                score += 0.01
            if depth == 0:
                score += 0.005      # 同目录优先于子目录
            if best is None or score > best[0]:
                best = (score, full)
    return best[1] if best else None
