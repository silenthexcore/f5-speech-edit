# -*- coding: utf-8 -*-
"""给 Inno Setup 的 .iss / .isl 加 UTF-8 BOM。

Inno Setup 6 只有在文件带 BOM 时才按 UTF-8 解析，否则中文会变乱码。
这个脚本可重复执行，构建脚本调用它保证编码正确。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = [
    os.path.join(ROOT, "installer", "f5_speech_edit.iss"),
    os.path.join(ROOT, "installer", "ChineseSimplified.isl"),
]


def ensure_bom(path):
    if not os.path.exists(path):
        return False
    data = open(path, "rb").read()
    if data.startswith(b"\xef\xbb\xbf"):
        return False
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return False  # UTF-16，保持原样
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("gbk")
        data = text.encode("utf-8")
    open(path, "wb").write(b"\xef\xbb\xbf" + data)
    return True


def main():
    changed = [p for p in TARGETS if ensure_bom(p)]
    for p in changed:
        print("added BOM:", os.path.relpath(p, ROOT))
    if not changed:
        print("BOM 已存在，无需处理")
    return 0


if __name__ == "__main__":
    sys.exit(main())
