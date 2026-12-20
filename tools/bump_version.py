# -*- coding: utf-8 -*-
"""统一修改版本号（exe 版本信息 / 安装包 / 程序内 __version__）。

用法：
    python tools/bump_version.py 1.1.2
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if len(sys.argv) < 2:
        print("用法：python tools/bump_version.py <版本号，如 1.1.2>")
        return 1
    version = sys.argv[1]
    parts = version.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        print("版本号格式应为 x.y.z")
        return 1
    quad = "(%s, 0)" % ", ".join(parts)

    # version_info.txt：filevers/prodvers 与字符串版本
    p = os.path.join(ROOT, "version_info.txt")
    text = open(p, encoding="utf-8").read()
    text = re.sub(r"filevers=\(\d+(?:, \d+)+\)", "filevers=" + quad, text)
    text = re.sub(r"prodvers=\(\d+(?:, \d+)+\)", "prodvers=" + quad, text)
    text = re.sub(r"u'FileVersion', u'[\d.]+'", "u'FileVersion', u'%s.0'" % version, text)
    text = re.sub(r"u'ProductVersion', u'[\d.]+'", "u'ProductVersion', u'%s.0'" % version, text)
    open(p, "w", encoding="utf-8", newline="\n").write(text)

    # 安装脚本（保持 UTF-8 BOM，Inno 6 需要）
    p = os.path.join(ROOT, "installer", "f5_speech_edit.iss")
    raw = open(p, "rb").read()
    bom = raw[:3] == b"\xef\xbb\xbf"
    body = raw[3:] if bom else raw
    body = body.decode("utf-8")
    body = re.sub(r'#define MyAppVersion "[^"]*"',
                  '#define MyAppVersion "%s"' % version, body)
    open(p, "wb").write((b"\xef\xbb\xbf" if bom else b"") + body.encode("utf-8"))

    # 应用内版本号
    p = os.path.join(ROOT, "app", "__init__.py")
    body = open(p, encoding="utf-8").read()
    body = re.sub(r'__version__ = "[^"]+"', '__version__ = "%s"' % version, body)
    open(p, "w", encoding="utf-8", newline="\n").write(body)

    print("版本号已改为", version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
