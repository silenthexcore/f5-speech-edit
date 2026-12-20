# -*- coding: utf-8 -*-
"""分段生成与梅尔切片的单元测试（不加载模型，纯逻辑）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline import (_plan_windows, _slice_text, FULL_TRACK_MAX_FRAMES,
                          WINDOW_MAX_FRAMES)


WORDS = [
    {"start": 0.0, "end": 0.5, "word": "今天"},
    {"start": 0.5, "end": 1.0, "word": "天气"},
    {"start": 1.0, "end": 1.5, "word": "很好"},
    {"start": 1.5, "end": 2.0, "word": "我们"},
    {"start": 2.0, "end": 2.5, "word": "去"},
    {"start": 2.5, "end": 3.0, "word": "公园"},
]


def test_plan_windows_short_audio_single_window():
    # 10 秒音频（938 帧）：改动段前后带 2.5 秒上下文，合成一个窗口
    wins = _plan_windows([[4.0, 4.5]], 938, 256, 24000)
    assert len(wins) == 1
    w0, w1, spans = wins[0]
    assert w0 <= 375 and w1 >= 422
    assert w1 - w0 <= WINDOW_MAX_FRAMES
    assert spans == [(375, 422)]


def test_plan_windows_caps_window_frames():
    # 188 秒音频（17625 帧），两个改动段天各一方 → 两个窗口，且都不超上限
    wins = _plan_windows([[10.0, 11.0], [100.0, 101.0]], 17625, 256, 24000)
    assert len(wins) == 2
    for w0, w1, spans in wins:
        assert 0 <= w0 < w1 <= 17625
        assert w1 - w0 <= WINDOW_MAX_FRAMES
        assert spans


def test_plan_windows_merges_close_spans():
    # 两个相邻改动段会并进同一个窗口
    wins = _plan_windows([[30.0, 30.5], [31.0, 31.5]], 11251, 256, 24000)
    assert len(wins) == 1
    _, _, spans = wins[0]
    assert len(spans) == 2


def test_plan_windows_clamps_out_of_range():
    wins = _plan_windows([[0.0, 0.1], [999.0, 1000.0]], 938, 256, 24000)
    for w0, w1, spans in wins:
        assert w0 >= 0 and w1 <= 938
        for s, e in spans:
            assert 0 <= s < e <= 938


def test_full_track_threshold_sane():
    # 阈值必须明显低于 188 秒的 17625 帧，否则用户的长视频仍会整段生成
    assert FULL_TRACK_MAX_FRAMES < 17625
    assert WINDOW_MAX_FRAMES <= FULL_TRACK_MAX_FRAMES


def test_plan_windows_splits_oversized_span():
    """单个改动段本身超长（如整段重写）时也要切成多个窗口，且不重叠编辑区。"""
    total = 17625              # 188 秒
    wins = _plan_windows([[0.0, 188.0]], total, 256, 24000)
    assert len(wins) > 1
    for w0, w1, spans in wins:
        assert w1 - w0 <= WINDOW_MAX_FRAMES
    # 编辑区间必须首尾相接、不重不漏，且覆盖全片
    covered = [sp for _, _, spans in wins for sp in spans]
    covered.sort()
    assert covered[0][0] == 0
    assert covered[-1][1] == total
    for (a0, a1), (b0, b1) in zip(covered, covered[1:]):
        assert a1 == b0, (a0, a1, b0, b1)


def test_slice_text_picks_matching_part():
    origin = "今天天气很好我们去公园"
    target = "今天天气很差我们去海边"
    got = _slice_text(origin, target, WORDS, 0.9, 1.7)
    # 覆盖“很好/很差”这一段，不应混进结尾的“公园/海边”
    assert "很差" in got
    assert "海边" not in got
    assert "今天" not in got


def test_slice_text_without_words_falls_back():
    assert _slice_text("abc", "abd", [], 0, 1) == "abd"
    assert _slice_text("", "abd", WORDS, 0, 1) == "abd"


if __name__ == "__main__":
    for fn in (test_plan_windows_short_audio_single_window,
               test_plan_windows_caps_window_frames,
               test_plan_windows_merges_close_spans,
               test_plan_windows_clamps_out_of_range,
               test_full_track_threshold_sane,
               test_plan_windows_splits_oversized_span,
               test_slice_text_picks_matching_part,
               test_slice_text_without_words_falls_back):
        fn()
        print(fn.__name__, "通过")
    print("分段逻辑测试全部通过")
