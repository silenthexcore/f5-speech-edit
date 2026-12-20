# -*- coding: utf-8 -*-
"""utils 辅助函数单元测试：文本比对找时段、电平匹配、输出路径。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.utils import build_word_offsets, find_edit_spans, level_match_span, merge_spans, unique_output_path


def test_find_edit_spans_basic():
    origin = "所以我先做一层载荷翻参钢板1.2米乘2.4米"
    target = "所以我先做一层载荷分散钢板1.2米乘2.4米"
    words = [
        {"start": 4.48, "end": 4.88, "word": "所以"},
        {"start": 4.88, "end": 5.00, "word": "我"},
        {"start": 5.00, "end": 5.14, "word": "先"},
        {"start": 5.14, "end": 5.28, "word": "做"},
        {"start": 5.28, "end": 5.42, "word": "一"},
        {"start": 5.42, "end": 5.58, "word": "层"},
        {"start": 5.58, "end": 5.78, "word": "载"},
        {"start": 5.78, "end": 6.00, "word": "荷"},
        {"start": 6.00, "end": 6.26, "word": "翻"},
        {"start": 6.26, "end": 6.62, "word": "参"},
        {"start": 7.26, "end": 7.66, "word": "钢"},
        {"start": 7.66, "end": 7.92, "word": "板"},
    ]
    spans = find_edit_spans(origin, target, words, pad=0.05)
    assert len(spans) == 1, spans
    s, e = spans[0]
    # “翻参” 6.00-6.62，前后各留 0.05
    assert abs(s - 5.95) < 0.01, spans
    assert abs(e - 6.67) < 0.01, spans
    print("test_find_edit_spans_basic 通过:", spans)


def test_find_edit_spans_no_change():
    words = [{"start": 0.0, "end": 1.0, "word": "你好"}]
    assert find_edit_spans("你好", "你好", words) == []
    print("test_find_edit_spans_no_change 通过")


def test_find_edit_spans_multi():
    origin = "今天天气很好我们去公园"
    target = "今天天气很差我们去海边"
    words = [
        {"start": 0.0, "end": 0.5, "word": "今天"},
        {"start": 0.5, "end": 1.0, "word": "天气"},
        {"start": 1.0, "end": 1.5, "word": "很好"},
        {"start": 1.5, "end": 2.0, "word": "我们"},
        {"start": 2.0, "end": 2.5, "word": "去"},
        {"start": 2.5, "end": 3.0, "word": "公园"},
    ]
    spans = find_edit_spans(origin, target, words, pad=0.0)
    # “很好”->“很差” 与 “公园”->“海边” 两处
    assert len(spans) == 2, spans
    print("test_find_edit_spans_multi 通过:", spans)


def test_merge_spans():
    assert merge_spans([[1.0, 2.0], [2.04, 3.0]]) == [[1.0, 3.0]]
    assert merge_spans([[1.0, 2.0], [3.0, 4.0]]) == [[1.0, 2.0], [3.0, 4.0]]
    print("test_merge_spans 通过")


def test_level_match_span():
    sr = 24000
    rng = np.random.default_rng(0)
    orig = rng.standard_normal(sr * 2).astype(np.float32) * 0.1
    edit = rng.standard_normal(sr * 2).astype(np.float32) * 0.2  # 两倍响
    out = level_match_span(edit, orig, 0.5, 1.5, sr)
    rms_o = float(np.sqrt(np.mean(orig[int(0.5 * sr):int(1.5 * sr)] ** 2)))
    rms_n = float(np.sqrt(np.mean(out[int(0.5 * sr):int(1.5 * sr)] ** 2)))
    assert abs(rms_n - rms_o) / rms_o < 0.05, (rms_o, rms_n)
    print("test_level_match_span 通过")


def test_unique_output_path(tmp_path=None):
    import tempfile
    tmp_path = tmp_path or tempfile.gettempdir()
    p = os.path.join(tmp_path, "f5_test_out_12345.mp4")
    assert unique_output_path(p) == p
    open(p, "w").close()
    assert unique_output_path(p).endswith(" (2).mp4")
    os.remove(p)
    print("test_unique_output_path 通过")


if __name__ == "__main__":
    test_find_edit_spans_basic()
    test_find_edit_spans_no_change()
    test_find_edit_spans_multi()
    test_merge_spans()
    test_level_match_span()
    test_unique_output_path()
    print("全部通过")
