# -*- coding: utf-8 -*-
"""字幕导入测试：编码识别、SRT / VTT / ASS 解析、同目录字幕自动匹配。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import subtitles


def test_decode_encodings():
    text = "1\n00:00:00,300 --> 00:00:02,000\n嗨，我是小林。\n"
    assert subtitles.decode_bytes(text.encode("utf-8")) == (text, "utf-8")
    assert subtitles.decode_bytes(b"\xef\xbb\xbf" + text.encode("utf-8")) == (text, "utf-8-sig")
    assert subtitles.decode_bytes(text.encode("utf-16")) == (text, "utf-16")
    assert subtitles.decode_bytes(text.encode("gb18030")) == (text, "gb18030")
    big5 = "1\n00:00:00,300 --> 00:00:02,000\n嗨，我是小林。測試\n"
    got, enc = subtitles.decode_bytes(big5.encode("big5"))
    assert got == big5 and enc == "big5", (got, enc)


def test_parse_srt_multiline_and_tags():
    srt = (
        "\ufeff1\r\n00:00:00,300 --> 00:00:04,500\r\n<i>嗨，我是小林。</i>\r\n今天在天坑底下。\r\n\r\n"
        "2\r\n00:00:10,300 --> 00:00:16,000\r\n主绳断了 &amp; 备用绳不够。\r\n\r\n"
        "3\r\n00:00:20,300 --> 00:00:26,000\r\n測試繁體\r\n")
    info = subtitles.parse_subtitle_text(srt)
    assert info["format"] == "srt"
    assert info["n_cues"] == 3
    assert info["cues"][0] == "嗨，我是小林。今天在天坑底下。", info["cues"]
    assert info["cues"][1] == "主绳断了 & 备用绳不够。", info["cues"]
    # 繁体统一转简体；多行、多条字幕直接拼成连续文稿
    assert info["text"] == "嗨，我是小林。今天在天坑底下。主绳断了 & 备用绳不够。测试繁体", info["text"]


def test_parse_srt_missing_blank_line():
    srt = ("1\n00:00:01,000 --> 00:00:02,000\n第一句\n"
           "2\n00:00:03,000 --> 00:00:04,000\n第二句\n")
    info = subtitles.parse_subtitle_text(srt)
    assert info["cues"] == ["第一句", "第二句"], info["cues"]
    assert info["text"] == "第一句第二句"


def test_parse_vtt():
    vtt = (
        "WEBVTT - 示例\n\n"
        "NOTE 这是注释\n不是台词\n\n"
        "STYLE\n::cue { color: white }\n\n"
        "cue-1\n00:00:00.300 --> 00:00:04.500 align:start position:10%\n"
        "Hello <v 小林>world</v>\n第二行\n\n"
        "00:00:10.300 --> 00:00:16.000\n测试字幕\n")
    info = subtitles.parse_subtitle_text(vtt)
    assert info["format"] == "vtt"
    assert info["n_cues"] == 2, info["cues"]
    assert info["cues"][0] == "Hello world第二行", info["cues"]
    assert info["text"] == "Hello world第二行测试字幕", info["text"]

    # WEBVTT 头和第一条字幕之间没有空行：第一条不能丢
    tight = "WEBVTT\n00:00:01.000 --> 00:00:02.000\n你好\n"
    info2 = subtitles.parse_subtitle_text(tight)
    assert info2["n_cues"] == 1 and info2["text"] == "你好", info2


def test_parse_ass():
    ass = (
        "[Script Info]\nTitle: 示例\nScriptType: v4.00+\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,注释行不导入\n"
        "Dialogue: 0,0:00:00.30,0:00:04.50,Default,,0,0,0,,{\\an8}嗨，我是小林。\\N今天在天坑底下。\n"
        "Dialogue: 0,0:00:10.30,0:00:16.00,Default,,0,0,0,,{\\pos(10,20)}主绳断了,备用绳不够。\\h测试\n")
    info = subtitles.parse_subtitle_text(ass)
    assert info["format"] == "ass"
    assert info["n_cues"] == 2, info["cues"]
    assert info["cues"][0] == "嗨，我是小林。今天在天坑底下。", info["cues"]
    # 台词里的半角逗号保留（不能被字段分隔逗号切坏），\h 变空格
    assert info["cues"][1] == "主绳断了,备用绳不够。 测试", info["cues"]
    assert info["text"] == "嗨，我是小林。今天在天坑底下。主绳断了,备用绳不够。 测试"


def test_load_subtitle_errors():
    tmp = tempfile.mkdtemp(prefix="f5sub_")
    empty = os.path.join(tmp, "empty.srt")
    open(empty, "wb").close()
    try:
        subtitles.load_subtitle(empty)
        raise AssertionError("空字幕应报错")
    except ValueError:
        pass
    junk = os.path.join(tmp, "junk.srt")
    with open(junk, "w", encoding="utf-8") as f:
        f.write("这不是字幕文件\n没有任何时间轴\n")
    try:
        subtitles.load_subtitle(junk)
        raise AssertionError("没有台词的字幕应报错")
    except ValueError:
        pass


def test_find_sidecar_subtitle():
    tmp = tempfile.mkdtemp(prefix="f5match_")
    ep = "小林的探险之旅 · EP003 天坑电梯"
    media = os.path.join(tmp, ep + "_clone_hehuanshan_reftext.mp4")
    sub_zh = os.path.join(tmp, ep + "_字幕.srt")
    sub_en = os.path.join(tmp, ep + "_en.vtt")
    other = os.path.join(tmp, "另一部片子_字幕.srt")
    for p in (media, sub_zh, sub_en, other):
        with open(p, "wb") as f:
            f.write(b"x")
    # 同名 + 中文字幕优先于英文字幕
    assert subtitles.find_sidecar_subtitle(media) == sub_zh
    # 没有匹配字幕的媒体返回 None
    assert subtitles.find_sidecar_subtitle(os.path.join(tmp, "别的视频.mp4")) is None
    # Subs 子目录里的字幕也能匹配
    os.remove(sub_zh)
    os.makedirs(os.path.join(tmp, "Subs"))
    moved = os.path.join(tmp, "Subs", "EP003 天坑电梯.chs.srt")
    open(moved, "wb").close()
    assert subtitles.find_sidecar_subtitle(media) == moved
    # 只有英文字幕时不至于误配给别的片子
    assert subtitles.find_sidecar_subtitle(os.path.join(tmp, "另一部片子.mp4")) == other
    # 集数数字不能被切开：EP003 的字幕不能配给 EP0030
    assert subtitles._match_score("剧集 EP0030", "剧集 EP003_字幕") < 0.78
    assert subtitles._match_score("剧集 EP003", "剧集 EP003_字幕") == 1.0


def test_user_sample_srt_if_present():
    """用户提供的 EP003 字幕（存在时验证）：19 条、UTF-8、转简体后可读。"""
    path = r"E:\AiVideo\xiaolin\finial_videos\小林的探险之旅 · EP003 天坑电梯_字幕.srt"
    if not os.path.isfile(path):
        print("（跳过：未找到用户示例字幕）")
        return
    info = subtitles.load_subtitle(path)
    assert info["format"] == "srt" and info["encoding"] == "utf-8"
    assert info["n_cues"] == 19, info["n_cues"]
    assert "今天在天坑底下，主绳断了。" in info["text"]
    assert "都蛮稳的。" in info["text"]
    # 与转写稿做彩色差异标注：应同时有发音改动与同音 / 标点改动
    from app.utils import build_diff_html
    origin = "嗨,我是小玲今天在天坑底下主绳断了主绳断在这里背永绳只有30米差得远"
    html, stats = build_diff_html(origin, info["text"][: len(origin)])
    assert "line-through" in html and stats["changed"] > 0


def main():
    test_decode_encodings()
    test_parse_srt_multiline_and_tags()
    test_parse_srt_missing_blank_line()
    test_parse_vtt()
    test_parse_ass()
    test_load_subtitle_errors()
    test_find_sidecar_subtitle()
    test_user_sample_srt_if_present()
    print("字幕导入测试通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
