# -*- coding: utf-8 -*-
"""批处理文件编码与内容检查。

Windows 的 cmd.exe 是按“当前控制台代码页”逐行解码 .bat 文件的，中文 Windows
默认 936(GBK)。这些脚本若被存成 UTF-8，中文字节会被 936 拆断，出现
    '涘缓铏氭嫙鐜' 不是内部或外部命令
这类乱码报错；纯 LF 换行也会让 cmd 把多条命令粘成一行。

本测试锁死三条规则：
  1. setup.bat / run.bat / build_exe.bat 必须是 GBK(cp936) 编码、CRLF 换行、无 BOM；
  2. 除 echo / rem / title 之外，命令行里不允许出现中文（防止代码页不匹配时命令被切碎）；
  3. 不允许再出现 `chcp 65001`（UTF-8 代码页会与 GBK 文件内容打架）。
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAT_FILES = ("setup.bat", "run.bat", "build_exe.bat")


def _read(name):
    path = os.path.join(ROOT, name)
    assert os.path.isfile(path), f"缺少 {name}"
    return open(path, "rb").read()


def test_bat_encoding_is_gbk_with_crlf():
    for name in BAT_FILES:
        data = _read(name)
        assert not data.startswith(b"\xef\xbb\xbf"), f"{name} 不应带 UTF-8 BOM"
        text = data.decode("gbk")  # 解不开说明不是 GBK
        assert "\r\n" in text, f"{name} 必须使用 CRLF 换行"
        assert data.count(b"\n") == data.count(b"\r\n"), f"{name} 存在裸 LF 换行"
        print(f"{name} 编码检查通过（GBK + CRLF，{len(data)} 字节）")


def test_bat_is_not_utf8():
    for name in BAT_FILES:
        data = _read(name)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            continue  # 正常：含中文的 GBK 文件解不成 UTF-8
        raise AssertionError(f"{name} 看起来是 UTF-8，请改存为 ANSI/GBK")


def test_no_chcp_65001():
    for name in BAT_FILES:
        text = _read(name).decode("gbk").lower()
        assert "chcp 65001" not in text, f"{name} 不应切换到 65001 代码页"


def test_commands_are_ascii_only():
    """命令本身必须是纯 ASCII；中文只允许出现在 echo / rem / title 里。

    `if ... echo 中文` 这种末尾带 echo 的行也算“显示文本”，允许中文。
    """
    allow_prefix = ("echo", "rem", "title", "::")
    for name in BAT_FILES:
        text = _read(name).decode("gbk")
        for lineno, line in enumerate(text.split("\r\n"), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith(allow_prefix):
                continue
            # 形式如：if <条件> echo 中文 / if <条件> ( ... )
            if " echo " in stripped or stripped.rstrip().endswith("echo"):
                continue
            bad = [ch for ch in line if ord(ch) > 127]
            assert not bad, (
                f"{name} 第 {lineno} 行是命令却含中文 {bad}：{stripped[:60]}"
            )
        print(f"{name} 命令行均为 ASCII")


def test_python_and_pip_use_venv_python():
    """依赖必须装进 venv（venv\\Scripts\\python.exe），不能装到系统 Python 里。"""
    setup = _read("setup.bat").decode("gbk")
    for line in setup.split("\r\n"):
        if "-m pip" in line or "-m venv" in line or "-m ensurepip" in line:
            stripped = line.strip()
            assert stripped.startswith(("call %PY_CMD%", '"%PY%"')), (
                f"这条命令没有走 venv/指定的 Python：{stripped[:80]}"
            )


def test_run_bat_mentions_setup():
    run = _read("run.bat").decode("gbk")
    assert "setup.bat" in run and "未找到虚拟环境" in run
    build = _read("build_exe.bat").decode("gbk")
    assert "setup.bat" in build


if __name__ == "__main__":
    test_bat_encoding_is_gbk_with_crlf()
    test_bat_is_not_utf8()
    test_no_chcp_65001()
    test_commands_are_ascii_only()
    test_python_and_pip_use_venv_python()
    test_run_bat_mentions_setup()
    print("批处理文件检查全部通过")
