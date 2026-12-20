# -*- coding: utf-8 -*-
"""主题回归测试：弹窗（提示/错误/完成）必须是深底浅字，不能白底浅字。

历史问题：样式只装在 QMainWindow 上，`QLabel { color: 浅色 }` 让 QMessageBox 的文字
变浅，但弹窗背景仍由 Qt 样式绘成 #efefef，对比度只有 1.07:1，文字几乎看不见。
现在主题装在 QApplication 上，并对 QMessageBox 显式指定深色背景。
"""
import os
import sys
from collections import Counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QTextEdit  # noqa: E402

MIN_CONTRAST = 4.5      # WCAG AA 正文对比度


def _lum(c):
    def f(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(c.red()) + 0.7152 * f(c.green()) + 0.0722 * f(c.blue())


def _contrast(a, b):
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _region_colors(img, rect):
    """返回（背景色, 文字色）：背景取众数，文字取与背景亮度差最大的常见色。"""
    counts = Counter()
    for y in range(rect.top(), rect.bottom() + 1):
        for x in range(rect.left(), rect.right() + 1):
            if 0 <= y < img.height() and 0 <= x < img.width():
                counts[img.pixelColor(x, y).name()] += 1
    if not counts:
        return None, None
    bg = QColor(counts.most_common(1)[0][0])
    text, best = None, 0.0
    for hexv, n in counts.items():
        cand = QColor(hexv)
        d = abs(_lum(cand) - _lum(bg))
        if d > best and n >= 3:      # 过滤抗锯齿噪点
            best, text = d, cand
    return bg, text


def _check_box(box, name):
    box.show()
    QApplication.processEvents()
    img = box.grab().toImage()

    bg = box.palette().color(QPalette.Window)
    assert _lum(bg) < 0.10, f"{name} 弹窗背景仍是浅色：{bg.name()}"

    for child in ("qt_msgbox_label", "qt_msgbox_informativelabel"):
        lbl = box.findChild(QLabel, child)
        if lbl is None:
            continue
        r_bg, r_text = _region_colors(img, lbl.geometry())
        assert r_bg is not None and r_text is not None, f"{name} 无法取样：{child}"
        ratio = _contrast(r_bg, r_text)
        assert ratio >= MIN_CONTRAST, (
            f"{name} 的 {child} 对比度过低：{ratio:.2f}:1"
            f"（底色 {r_bg.name()}，文字 {r_text.name()}）")

    # 详细堆栈框（异常兜底弹窗用）也必须是深底浅字
    edit = box.findChild(QTextEdit)
    if edit is not None and edit.isVisible():
        r_bg, r_text = _region_colors(img, edit.geometry())
        if r_bg is not None and r_text is not None:
            ratio = _contrast(r_bg, r_text)
            assert ratio >= MIN_CONTRAST, (
                f"{name} 的详细文本框对比度过低：{ratio:.2f}:1"
                f"（底色 {r_bg.name()}，文字 {r_text.name()}）")
    box.close()


def main():
    app = QApplication(sys.argv)

    # 1) 主题必须装在应用级（否则 Qt 自绘弹窗拿不到深色配色）
    from app.theme import ensure_theme
    ensure_theme(app)
    assert app.styleSheet(), "QApplication 没有安装样式表"
    assert "QMessageBox" in app.styleSheet(), "样式表里没有给弹窗指定配色"
    win_color = app.palette().color(QPalette.Window)
    assert _lum(win_color) < 0.10, f"应用调色板不是深色：{win_color.name()}"
    # 装了 QSS 后 Qt 会把真实风格包一层代理，name() 会变空，这里只看调色板与样式表
    print(f"应用主题：Window={win_color.name()}，样式表 {len(app.styleSheet())} 字符")

    # 2) 三种弹窗都要看得清
    from app.main_window import MainWindow
    win = MainWindow()
    win.show()
    app.processEvents()

    cases = (
        ("提示", QMessageBox.Warning, "请先点“检测改动”，或填写要改的时间段。", ""),
        ("完成", QMessageBox.Information, "修复完成！", "成品：E:\\out\\a_修复.mp4"),
        ("失败", QMessageBox.Critical, "修复失败：",
         "OSError: [Errno 22] Invalid argument: '...\\snapshots\\...\\config.yaml'"),
    )
    for name, icon, text, info in cases:
        box = QMessageBox(win)
        box.setIcon(icon)
        box.setWindowTitle(name)
        box.setText(text)
        if info:
            box.setInformativeText(info)
        box.setStandardButtons(QMessageBox.Ok)
        _check_box(box, name)
        print(f"{name} 弹窗对比度检查通过")

    # 3) 异常兜底弹窗（带详细堆栈）同样走应用级主题
    from app.logging_setup import install_excepthook
    install_excepthook()
    assert sys.excepthook is not None

    detail = QMessageBox(win)
    detail.setIcon(QMessageBox.Critical)
    detail.setWindowTitle("程序出错")
    detail.setText("程序遇到未处理的错误，已写入日志。")
    detail.setDetailedText("Traceback (most recent call last):\n"
                           "  File \"pipeline.py\", line 206, in _load_vocoder\n"
                           "OSError: [Errno 22] Invalid argument: '...config.yaml'")
    detail.setStandardButtons(QMessageBox.Ok)
    _check_box(detail, "异常兜底")

    text_edit = detail.findChild(QTextEdit)
    assert text_edit is not None, "详细堆栈应使用 QTextEdit 显示"
    print(f"异常兜底弹窗检查通过（详细框底色 "
          f"{text_edit.palette().color(QPalette.Base).name()}）")

    # 4) Qt 自带按钮文字应为中文（中文翻译已加载）
    ok_btn = detail.button(QMessageBox.Ok)
    if ok_btn is not None:
        label = ok_btn.text().replace("&", "")
        assert label == "确定", f"弹窗按钮未汉化：{label!r}"
        print(f"弹窗按钮：{label}")

    # 5) 下拉框箭头图标必须存在（Fusion 自带的小三角在深底上看不见）
    from app.paths import resource_path
    arrow = resource_path("assets", "arrow_down.png")
    assert os.path.isfile(arrow), f"缺少下拉箭头图标：{arrow}"
    assert os.path.getsize(arrow) > 100, f"箭头图标异常：{arrow}"
    assert arrow.replace("\\", "/") in app.styleSheet(), "样式表没有引用箭头图标"
    print(f"下拉箭头图标：{os.path.getsize(arrow)} 字节")

    # 6) 重复调用 ensure_theme 不应破坏已有样式（保持幂等）
    before = app.styleSheet()
    ensure_theme(app)
    assert app.styleSheet() == before, "ensure_theme 重复调用改动了样式表"

    win.close()
    print("主题测试全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
