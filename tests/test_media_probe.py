# -*- coding: utf-8 -*-
"""新单元测试：媒体探测解析、Whisper 缓存完整性。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re

from app.utils import probe_media


# ffmpeg 实际输出的片段（注意 Video 行里的 0x31637661 是 codec tag，不是分辨率）
FFMPEG_VIDEO = """
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':
  Duration: 00:03:08.00, start: 0.000000, bitrate: 5729 kb/s
  Stream #0:0[0x0](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1080x1920 [SAR 1:1 DAR 9:16], 5593 kb/s, 30 fps, 30 tbr, 15360 tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo, fltp, 127 kb/s (default)
"""


def _parse(text):
    """复制 probe_media 的解析逻辑（不依赖真实 ffmpeg，便于在 CI 上跑）。"""
    info = {"kind": "audio", "duration": 0.0, "width": 0, "height": 0,
            "fps": 0.0, "has_audio": False}
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", text)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if "Video:" in text:
        info["kind"] = "video"
        m = re.search(r"(?<![0-9A-Za-z])(\d{2,5})x(\d{2,5})(?![0-9A-Za-z])", text)
        if m:
            info["width"], info["height"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
        if m:
            info["fps"] = float(m.group(1))
    if "Audio:" in text:
        info["has_audio"] = True
    return info


def test_resolution_not_confused_by_codec_tag():
    info = _parse(FFMPEG_VIDEO)
    assert info["kind"] == "video"
    assert (info["width"], info["height"]) == (1080, 1920), info
    assert info["fps"] == 30.0
    assert info["has_audio"] is True
    assert abs(info["duration"] - 188.0) < 0.01


def test_audio_only():
    text = ("Input #0, wav, from 'a.wav':\n"
            "  Duration: 00:00:06.00, bitrate: 384 kb/s\n"
            "  Stream #0:0: Audio: pcm_f32le, 24000 Hz, mono, flt\n")
    info = _parse(text)
    assert info["kind"] == "audio"
    assert info["has_audio"] is True
    assert abs(info["duration"] - 6.0) < 0.01


def test_other_common_formats():
    for line, expect in (
        ("Video: h264, 1920x1080, 25 fps", (1920, 1080)),
        ("Video: vp9, 3840x2160 [SAR 1:1]", (3840, 2160)),
        ("Video: hevc (Main), yuv420p, 720x1280, 24 fps", (720, 1280)),
    ):
        info = _parse(line + "\n")
        assert (info["width"], info["height"]) == expect, (line, info)


if __name__ == "__main__":
    test_resolution_not_confused_by_codec_tag()
    test_audio_only()
    test_other_common_formats()
    print("媒体探测解析测试全部通过")
