# -*- coding: utf-8 -*-
"""改动定位与窗口规划的单元测试（不加载模型）。

覆盖：同音字 / 标点忽略、数字读法、Whisper 拉长到静音的词尾修正、
静音里的 Whisper 幻觉重复词剔除、窗口文本按比例映射、窗口规划。
"""
import html as _html
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline import WINDOW_MAX_SEC, _plan_edit_windows  # noqa: E402
from app.utils import (build_diff_html, find_edit_spans, level_match_span,  # noqa: E402
                       plan_edits, pron_key, to_simplified)

SR = 24000
HOP = 256


def _make_audio(duration, bursts):
    """生成带“语音”能量段的合成音频：bursts 为 [(start, end), ...] 秒。"""
    n = int(duration * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = np.zeros(n, dtype=np.float32)
    for a, b in bursts:
        i0, i1 = int(a * SR), int(b * SR)
        seg = t[i0:i1]
        x[i0:i1] = 0.25 * np.sin(2 * np.pi * 180 * seg) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * seg))
    return x


def test_pron_key_homophones_and_punctuation():
    assert pron_key("接搏") == pron_key("接驳")
    assert pron_key("鱼") == pron_key("渔")
    assert pron_key("线位器") == pron_key("限位器")
    assert pron_key("双鱼人节") == pron_key("双渔人结")
    assert pron_key("5点50") == pron_key("五点五十")
    assert pron_key("再跑") == pron_key("载跑")
    # 声调不同 / 读音不同必须能识别出来
    assert pron_key("小玲") != pron_key("小林")
    assert pron_key("倒柜") != pron_key("导轨")
    assert pron_key("雕栏") != pron_key("吊篮")
    assert pron_key("U1") != pron_key("五一")
    # 只改标点、空格不算发音改动
    assert pron_key("你好,世界!") == pron_key("你好 世界")
    print("test_pron_key_homophones_and_punctuation 通过")


def test_find_edit_spans_ignores_homophones_and_punctuation():
    origin = "双鱼人节固定绳梯,四段接搏太慢"
    target = "双渔人结固定绳梯，四段接驳太慢"
    words = [
        {"start": 0.0, "end": 0.2, "word": "双"}, {"start": 0.2, "end": 0.4, "word": "鱼"},
        {"start": 0.4, "end": 0.6, "word": "人"}, {"start": 0.6, "end": 0.8, "word": "节"},
        {"start": 0.8, "end": 1.0, "word": "固定"}, {"start": 1.0, "end": 1.2, "word": "绳梯,"},
        {"start": 1.2, "end": 1.4, "word": "四段"}, {"start": 1.4, "end": 1.6, "word": "接"},
        {"start": 1.6, "end": 1.8, "word": "搏"}, {"start": 1.8, "end": 2.0, "word": "太慢"},
    ]
    assert find_edit_spans(origin, target, words) == []
    print("test_find_edit_spans_ignores_homophones_and_punctuation 通过")


def test_plan_refines_stretched_word_with_audio():
    # “玲”被 Whisper 拉长到 3.0s（实际只说到 1.25s），后面 3.0s 才是“今天”
    origin = "我是小玲今天"
    target = "我是小林今天"
    words = [
        {"start": 0.6, "end": 0.9, "word": "我是"},
        {"start": 0.9, "end": 1.0, "word": "小"},
        {"start": 1.0, "end": 3.0, "word": "玲"},
        {"start": 3.0, "end": 3.4, "word": "今天"},
    ]
    audio = _make_audio(4.0, [(0.6, 0.85), (1.05, 1.25), (3.0, 3.4)])
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    assert len(plan.items) == 1, plan.items
    s, e = plan.items[0]["span"]
    assert 0.95 <= s <= 1.15, (s, e)
    assert 1.2 <= e <= 1.4, (s, e)
    assert e < 2.0, "不能把后面的静音也当成要重生成的语音"
    # 窗口文本覆盖上下文，且是改后文稿
    wt = plan.window_text(0, 3)
    assert wt == "我是小林今天", wt
    print("test_plan_refines_stretched_word_with_audio 通过", (s, e))


def test_plan_skips_hallucinated_repeats_in_silence():
    # Whisper 在静音里幻觉出重复的“倒柜没有异响”，真实语音只有一遍
    origin = "测试倒柜没有异响倒柜没有异响倒柜没有异响"
    target = "测试导轨没有异响"
    words = [
        {"start": 0.0, "end": 0.4, "word": "测试"},
        {"start": 0.5, "end": 0.7, "word": "倒"}, {"start": 0.7, "end": 0.9, "word": "柜"},
        {"start": 0.9, "end": 1.2, "word": "没有"}, {"start": 1.2, "end": 1.35, "word": "异"},
        {"start": 1.35, "end": 1.5, "word": "响"},
        # 幻觉重复：时间戳塌缩 / 落在静音里
        {"start": 1.5, "end": 1.52, "word": "倒"}, {"start": 1.52, "end": 1.52, "word": "柜"},
        {"start": 1.52, "end": 1.52, "word": "没有"}, {"start": 1.52, "end": 1.52, "word": "异"},
        {"start": 1.52, "end": 1.52, "word": "响"},
        {"start": 2.5, "end": 3.1, "word": "倒"}, {"start": 3.1, "end": 3.7, "word": "柜"},
        {"start": 3.7, "end": 6.0, "word": "没有"},
    ]
    audio = _make_audio(6.0, [(0.0, 0.4), (0.5, 1.3)])
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    assert len(plan.items) == 1, plan.items
    s, e = plan.items[0]["span"]
    assert 0.35 <= s <= 0.55 and 0.9 <= e <= 1.1, (s, e)
    assert plan.window_text(0, len(words) - 1) == "测试导轨没有异响", plan.window_text(0, len(words) - 1)
    print("test_plan_skips_hallucinated_repeats_in_silence 通过", (s, e))


def test_plan_keeps_mapping_for_replace_and_insert():
    # “铝钢银倒柜”→“铝槽钢导轨”：替换块 + 插入字，窗口文本必须能正确取到对应片段
    origin = "铝钢银倒柜一米"
    target = "铝槽钢导轨一米"
    words = [
        {"start": 0.0, "end": 0.2, "word": "铝"}, {"start": 0.2, "end": 0.4, "word": "钢"},
        {"start": 0.4, "end": 0.6, "word": "银"}, {"start": 0.6, "end": 0.8, "word": "倒"},
        {"start": 0.8, "end": 1.0, "word": "柜"}, {"start": 1.0, "end": 1.4, "word": "一米"},
    ]
    plan = plan_edits(origin, target, words, pad=0.0)
    assert len(plan.items) == 1, plan.items
    assert plan.items[0]["first"] == 0 and plan.items[0]["last"] == 4, plan.items
    # 插入的“槽”落在“钢”的开头边界：从“钢”开始的窗口音频里没有“槽”这个字，
    # 所以窗口文本不包含它（实际改动词组从“铝”开始，会带上“槽”）
    assert plan.window_text(1, 4) == "钢导轨", plan.window_text(1, 4)
    assert plan.window_text(0, 4) == "铝槽钢导轨", plan.window_text(0, 4)
    print("test_plan_keeps_mapping_for_replace_and_insert 通过")


def test_plan_edit_windows_cover_spans_and_text():
    origin = "嗨,我是小玲今天在天坑底下主绳断了"
    target = "嗨,我是小林今天在天坑底下主绳断了"
    words = [
        {"start": 0.4, "end": 0.8, "word": "嗨,"}, {"start": 0.8, "end": 1.0, "word": "我是"},
        {"start": 1.0, "end": 1.2, "word": "小"}, {"start": 1.2, "end": 1.7, "word": "玲"},
        {"start": 1.7, "end": 2.4, "word": "今天"}, {"start": 2.4, "end": 3.0, "word": "在"},
        {"start": 3.0, "end": 4.0, "word": "天坑底下"}, {"start": 4.0, "end": 5.0, "word": "主绳断了"},
    ]
    audio = _make_audio(5.5, [(0.4, 5.0)])
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    total_frames = int(5.5 * SR / HOP)
    wins = _plan_edit_windows(plan, total_frames, HOP, SR)
    assert len(wins) == 1, wins
    win = wins[0]
    s, e = win["spans"][0]
    assert win["w0"] <= s < e <= win["w1"]
    assert (win["w1"] - win["w0"]) * HOP / SR <= WINDOW_MAX_SEC + 0.5
    # 文本覆盖整个窗口（含前后文），而不是只有“林”一个字
    assert "小林" in win["text"] and "我是" in win["text"], win["text"]
    print("test_plan_edit_windows_cover_spans_and_text 通过:", win["text"])


def test_level_match_does_not_amplify_silence():
    orig = np.full(SR, 0.2, dtype=np.float32)
    edit = np.full(SR, 0.0005, dtype=np.float32)   # 几乎无声的异常生成
    out = level_match_span(edit, orig, 0.2, 0.8, SR)
    peak = float(np.max(np.abs(out)))
    assert peak <= 0.0005 * 4.0 + 1e-6, (peak, "接近无声的生成结果不能被大幅放大成噪声")
    print("test_level_match_does_not_amplify_silence 通过")


def test_edit_windows_cap_context_on_continuous_speech():
    # 连续语音里只改中间一个词：窗口上下文不能顺着连续语音一直扩到十几秒
    chars = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"
    words = [{"start": i * 0.4, "end": i * 0.4 + 0.32, "word": ch}
             for i, ch in enumerate(chars)]
    origin = "".join(chars)
    target = origin[:11] + "好" + origin[12:]
    bursts = [(i * 0.4, i * 0.4 + 0.32) for i in range(len(chars))]
    audio = _make_audio(len(chars) * 0.4, bursts)
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    assert len(plan.items) == 1, plan.items
    wins = _plan_edit_windows(plan, int(len(audio) * SR / HOP), HOP, SR)
    assert len(wins) == 1, wins
    win = wins[0]
    dur = (win["w1"] - win["w0"]) * HOP / SR
    assert dur <= 2.5 + 2.5 + 0.6, dur
    assert len(win["text"]) <= 14, win["text"]
    print("test_edit_windows_cap_context_on_continuous_speech 通过", round(dur, 2), win["text"])


def test_check_generated_span_catches_missing_words():
    import torch
    from app.pipeline import _check_generated_span
    # 合成梅尔：语音帧均值约 -2、标准差约 2，静音帧 -11.5
    torch.manual_seed(0)
    orig = -2.0 + torch.randn(1, 60, 100) * 2.0
    gen_ok = -2.0 + torch.randn(1, 60, 100) * 2.0
    assert _check_generated_span(orig, gen_ok, 0, 60)[0]
    # 生成结果只有前 3/5 有声，后面全是静音（整体电平还过得去，但后半段漏字）
    gen_bad = torch.full((1, 60, 100), -11.5)
    gen_bad[:, :36, :] = -2.0 + torch.randn(1, 36, 100) * 2.0
    ok, why = _check_generated_span(orig, gen_bad, 0, 60)
    assert not ok and "漏字" in why, (ok, why)
    print("test_check_generated_span_catches_missing_words 通过:", why)


def test_to_simplified_and_traditional_homophones():
    raw = "嗨,我是小玲今天先打楞點軒上羅順測試都蠻穩的載人測試2000瓦"
    simp = to_simplified(raw)
    assert len(simp) == len(raw), "繁转简必须等长，词级时间戳才不会错位"
    assert simp == "嗨,我是小玲今天先打楞点轩上罗顺测试都蛮稳的载人测试2000瓦", simp
    # 繁体与简体、数字与中文读法（2→两）都视为同音
    assert pron_key("測試") == pron_key("测试")
    assert pron_key("都蠻穩的") == pron_key("都蛮稳的")
    assert pron_key("2分钟") == pron_key("两分钟")
    assert pron_key("2000") == pron_key("两千")
    # 整段只是繁简 / 标点 / 数字写法不同：不应触发任何重生成
    origin = "石頭都蠻穩的載人測試2分鐘到頂"
    target = "石头都蛮稳的,载人测试两分钟到顶"
    words = []
    t = 0.0
    for ch in origin:
        words.append({"start": t, "end": t + 0.2, "word": ch})
        t += 0.2
    plan = plan_edits(origin, target, words, pad=0.0)
    assert not plan.items, plan.items
    print("test_to_simplified_and_traditional_homophones 通过")


def test_plan_maps_replace_block_per_word():
    # 旧实现把整个 replace 块的改后文本都算给块里每个词：換電動座位盤→换电动绞盘,
    # 会把 換/電/動 也判成发音改动；正确结果只改 座位→绞盘（盤→盘 同音）
    origin = "換電動座位盤"
    target = "换电动绞盘,"
    words = []
    t = 0.0
    for ch in origin:
        words.append({"start": t, "end": t + 0.2, "word": ch})
        t += 0.2
    plan = plan_edits(origin, target, words, pad=0.0)
    assert len(plan.items) == 1, plan.items
    changed = [origin[k] for k in plan.items[0]["changed"]]
    assert changed == ["座", "位"], changed
    assert plan.window_text(0, len(origin) - 1) == "换电动绞盘,", plan.window_text(0, len(origin) - 1)
    # 繁体原文 + 简体目标里同音的字（測→测、試→试）不能被当成改动
    origin2 = "載人測試"
    target2 = "载人测试"
    words2 = [{"start": i * 0.2, "end": i * 0.2 + 0.2, "word": ch}
              for i, ch in enumerate(origin2)]
    plan2 = plan_edits(origin2, target2, words2, pad=0.0)
    assert not plan2.items, plan2.items
    print("test_plan_maps_replace_block_per_word 通过")


def test_edit_windows_keep_voice_reference_across_silence():
    # 改动段前后都是长静音（>2.5s）：旧实现窗口 = 改动段本身，全部是遮罩帧，
    # F5-TTS 拿不到原声参考会换成别人的音色。新实现应跨过静音带相邻词当音色参考。
    origin = "前文都满稳的后文"
    target = "前文都蛮稳的后文"
    words = [
        {"start": 0.5, "end": 1.3, "word": "前文"},
        {"start": 4.6, "end": 4.8, "word": "都"},
        {"start": 4.8, "end": 5.0, "word": "满"},
        {"start": 5.0, "end": 5.2, "word": "稳"},
        {"start": 5.2, "end": 5.4, "word": "的"},
        {"start": 8.0, "end": 9.2, "word": "后文"},
    ]
    audio = _make_audio(9.6, [(0.5, 1.3), (4.6, 5.4), (8.0, 9.2)])
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    assert len(plan.items) == 1, plan.items
    assert [words[k]["word"] for k in plan.items[0]["changed"]] == ["满"], plan.items
    wins = _plan_edit_windows(plan, int(len(audio) * SR / HOP), HOP, SR)
    assert len(wins) == 1, wins
    win = wins[0]
    # 旧实现窗口只有 “满稳的” 自己（0 秒参考原声）；新实现跨过静音带入相邻词
    assert "都" in win["text"] and "后文" in win["text"], win["text"]
    assert len(win["text"]) > 4, win["text"]
    # 窗口里未遮罩的有声原声至少 1.6 秒（两段相邻词 0.8 + 1.2 = 2.0 秒）
    w0s, w1s = win["w0"] * HOP / SR, win["w1"] * HOP / SR
    ref = sum(max(0.0, min(e, w1s) - max(s, w0s))
              for k, (s, e) in enumerate(plan.extents)
              if k not in plan.items[0]["changed"] and e is not None)
    assert ref >= 1.6, ref
    print("test_edit_windows_keep_voice_reference_across_silence 通过", round(ref, 2), win["text"])


def test_plan_keeps_inserted_phrase_on_untranscribed_speech():
    # Whisper 漏掉一句（音频 6.0-6.7s 有说话但没有对应词），用户在改后文稿补上：
    # 这段真实语音原声里已经说了，应保留原声不重生成，也不牵连相邻词；
    # 后面别的改动（水→谁）取窗口文本时不能把补写的字算进窗口开头（音频里没有它）
    origin = "到顶上来的时候水已经"
    target = "到顶五点五十,上来的时候水已经"
    words = [
        {"start": 0.1, "end": 0.3, "word": "到"},
        {"start": 0.3, "end": 0.5, "word": "顶"},
        {"start": 8.0, "end": 8.3, "word": "上"},
        {"start": 8.3, "end": 8.6, "word": "来"},
        {"start": 8.6, "end": 8.9, "word": "的"},
        {"start": 8.9, "end": 9.2, "word": "时"},
        {"start": 9.2, "end": 9.5, "word": "候"},
        {"start": 9.5, "end": 9.8, "word": "水"},
        {"start": 9.8, "end": 10.1, "word": "已"},
        {"start": 10.1, "end": 10.4, "word": "经"},
    ]
    audio = _make_audio(10.8, [(0.1, 0.5), (6.0, 6.7), (8.0, 10.4)])
    plan = plan_edits(origin, target, words, pad=0.05, audio=audio, sr=SR)
    assert not plan.items, plan.items
    assert len(plan.inserts) == 1, plan.inserts
    ins = plan.inserts[0]
    assert 5.9 <= ins["span"][0] <= 6.1 and 6.65 <= ins["span"][1] <= 6.8, ins["span"]
    assert ins["text"] == "五点五十,", ins["text"]
    # 后续还有一处真实改动：窗口文本从“上”开始，不能包含补写的“五点五十”
    target2 = target.replace("水", "谁")
    plan2 = plan_edits(origin, target2, words, pad=0.05, audio=audio, sr=SR)
    assert len(plan2.items) == 1 and len(plan2.inserts) == 1, (plan2.items, plan2.inserts)
    wins = _plan_edit_windows(plan2, int(len(audio) * SR / HOP), HOP, SR)
    assert len(wins) == 1, wins
    win = wins[0]
    assert "五点五十" not in win["text"], win["text"]
    assert win["text"].startswith("上来的时候"), win["text"]
    assert win["w0"] * HOP / SR > 7.5, win["w0"] * HOP / SR
    print("test_plan_keeps_inserted_phrase_on_untranscribed_speech 通过", ins["span"], win["text"])


def _diff_spans(html):
    """从标注 HTML 里取出 [(颜色, 文本), ...]，方便断言每段标成了什么颜色。"""
    out = []
    for m in re.finditer(r'<span style="color:(#[0-9a-f]+)[^"]*">(.*?)</span>', html):
        out.append((m.group(1), _html.unescape(m.group(2)).replace("\xa0", " ")))
    return out


def test_build_diff_html_marks_styles():
    html, stats = build_diff_html("我是小玲,接搏", "我是小琳,接驳")
    assert stats == {"changed": 1, "neutral": 1}, stats
    assert "line-through" in html and ">玲<" in html and ">琳<" in html
    assert "#8fb0ff" in html and ">驳<" in html
    # 同音字只显示改后的写法（蓝色下划线），原字不标红
    assert ">搏<" not in html
    # 只改标点 / 数字写法：没有发音改动块
    html2, stats2 = build_diff_html("你好,世界2点", "你好，世界两点")
    assert stats2["changed"] == 0, stats2
    # 替换块前后的标点属于“标点（不重生成）”，不能跟着读错的字标成绿色“改后的字”：
    # 例如 “背永→。备用”“罗顺→螺栓，”
    html3, stats3 = build_diff_html("背永", "。备用")
    assert stats3 == {"changed": 1, "neutral": 1}, stats3
    assert _diff_spans(html3) == [
        ("#ff9a9e", "背永"), ("#8fb0ff", "。"), ("#7ee2a8", "备用")], _diff_spans(html3)
    html4, stats4 = build_diff_html("罗顺", "螺栓，")
    assert stats4 == {"changed": 1, "neutral": 1}, stats4
    assert _diff_spans(html4) == [
        ("#ff9a9e", "罗顺"), ("#7ee2a8", "螺栓"), ("#8fb0ff", "，")], _diff_spans(html4)
    # 替换块中间的标点同样标蓝；原文稿里的空格不算“读错的字”，不标红
    html5, _ = build_diff_html("钢晕倒柜1 U1结 扔", "合金导轨，一五一节，锚")
    spans5 = _diff_spans(html5)
    assert ("#8fb0ff", "，") in spans5, spans5
    assert all(t.strip() for c, t in spans5 if c == "#ff9a9e"), spans5
    # 整块只是同音 / 数字 / 标点改动时仍整块标蓝
    html6, stats6 = build_diff_html("只有30米", "只有。三十米")
    assert stats6["changed"] == 0, stats6
    assert _diff_spans(html6) == [("#8fb0ff", "。三十")], _diff_spans(html6)
    print("test_build_diff_html_marks_styles 通过")


if __name__ == "__main__":
    for fn in (test_pron_key_homophones_and_punctuation,
               test_find_edit_spans_ignores_homophones_and_punctuation,
               test_plan_refines_stretched_word_with_audio,
               test_plan_skips_hallucinated_repeats_in_silence,
               test_plan_keeps_mapping_for_replace_and_insert,
               test_plan_edit_windows_cover_spans_and_text,
               test_level_match_does_not_amplify_silence,
               test_edit_windows_cap_context_on_continuous_speech,
               test_check_generated_span_catches_missing_words,
               test_to_simplified_and_traditional_homophones,
               test_plan_maps_replace_block_per_word,
               test_edit_windows_keep_voice_reference_across_silence,
               test_plan_keeps_inserted_phrase_on_untranscribed_speech,
               test_build_diff_html_marks_styles):
        fn()
    print("改动定位与窗口规划测试全部通过")
