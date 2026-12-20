# -*- coding: utf-8 -*-
"""界面冒烟测试：离屏启动主窗口，检查关键控件存在且初始状态正确。
用 QT_QPA_PLATFORM=offscreen 运行，不弹真实窗口。"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 隔离用户配置：测试不改动真实的 config.json / 模型目录
os.environ.setdefault("F5SPEECHEDIT_HOME", tempfile.mkdtemp(prefix="f5ui_"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest import mock

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox


def main():
    app = QApplication(sys.argv)
    # 避免弹窗阻塞测试
    QMessageBox.information = lambda *a, **k: None
    QMessageBox.warning = lambda *a, **k: None
    QMessageBox.critical = lambda *a, **k: None

    from app.main_window import MainWindow
    w = MainWindow()
    w.show()

    # 关键控件存在
    assert w.file_edit is not None
    assert w.btn_transcribe is not None
    assert w.transcript_edit is not None
    assert w.target_edit is not None
    assert w.btn_detect is not None
    assert w.btn_start is not None
    assert w.btn_cancel is not None
    assert w.progress is not None
    assert w.log_edit is not None
    assert w.separate_check.isChecked(), "默认应开启分离人声"
    # 初始状态：未选文件时开始按钮禁用
    assert not w.btn_start.isEnabled()
    assert not w.btn_transcribe.isEnabled()
    # 布局回归：任何控件都不允许被压到低于最小高（此前界面文字被挤扁的根因）
    app.processEvents()
    for size in ((960, 640), (1140, 820), (1440, 1000)):
        w.resize(*size)
        app.processEvents()
        for name in ("file_edit", "btn_transcribe", "whisper_combo",
                     "transcript_edit", "target_edit", "btn_detect", "btn_import_sub",
                     "span_edit", "sep_combo", "device_combo", "btn_start", "btn_cancel",
                     "log_edit", "diff_view", "diff_handle"):
            widget = getattr(w, name)
            assert widget.height() + 1 >= widget.minimumSizeHint().height(), (
                f"{name} 在 {size} 下被压扁："
                f"{widget.height()} < {widget.minimumSizeHint().height()}")
    print("布局检查通过：控件高度均不低于最小高度")
    # 填入一段假文本，检测改动应能工作（不依赖模型）
    assert w.transcript_edit.height() >= 140, "原文稿输入框应加高"
    assert w.target_edit.height() >= 140, "改后文本输入框应加高"
    assert w.diff_view is not None and w.diff_legend is not None
    w.words = [
        {"start": 6.00, "end": 6.26, "word": "翻"},
        {"start": 6.26, "end": 6.62, "word": "参"},
        {"start": 6.62, "end": 6.9, "word": "接"},
        {"start": 6.9, "end": 7.2, "word": "搏"},
    ]
    w.transcript_edit.setPlainText("载荷翻参接搏")
    w.target_edit.setPlainText("载荷分散接驳")
    w.detect_spans()
    assert w.parts, "应检测到一处改动"
    print("检测到的时段:", w.parts)
    # 检测结果改成“原文稿 + 彩色标注”，不再把时间段写进结果文本
    summary = w.span_label.text()
    assert "将重生成" in summary and "秒" not in summary, summary
    diff_html = w.diff_view.toHtml()
    assert "line-through" in diff_html and "载荷" in diff_html
    assert "分散" in diff_html and "#8fb0ff" in diff_html
    assert w.diff_legend.isVisible(), "有改动时应显示图例"
    # 检测结果框高度可调：拖动下方横条改变高度并记住，双击恢复默认
    from app import main_window as mw_mod
    from app import paths as paths_mod
    assert w.diff_handle is not None and w.diff_view.height() >= mw_mod.DIFF_MIN_H

    class _Pos:
        def __init__(self, y):
            self._y = y
        def y(self):
            return self._y

    class _DragEvent:
        def __init__(self, y, button=None):
            self._y = y
            self._button = button
        def globalPosition(self):
            return _Pos(self._y)
        def button(self):
            return self._button
        def accept(self):
            pass

    base_h = w.diff_view.height()
    w.diff_handle.mousePressEvent(_DragEvent(100, Qt.LeftButton))
    w.diff_handle.mouseMoveEvent(_DragEvent(100 + 60))
    w.diff_handle.mouseReleaseEvent(_DragEvent(160))
    assert w.diff_view.height() == base_h + 60, w.diff_view.height()
    assert paths_mod.get_setting("diff_height") == base_h + 60, "拖动后的高度应保存"
    # 上下限钳制
    w.diff_handle.mousePressEvent(_DragEvent(100, Qt.LeftButton))
    w.diff_handle.mouseMoveEvent(_DragEvent(-5000))
    w.diff_handle.mouseReleaseEvent(_DragEvent(-5000))
    assert w.diff_view.height() == mw_mod.DIFF_MIN_H, w.diff_view.height()
    w.diff_handle.mousePressEvent(_DragEvent(100, Qt.LeftButton))
    w.diff_handle.mouseMoveEvent(_DragEvent(5000))
    w.diff_handle.mouseReleaseEvent(_DragEvent(5000))
    assert w.diff_view.height() == mw_mod.DIFF_MAX_H, w.diff_view.height()
    # 双击恢复默认高度
    w.diff_handle.mouseDoubleClickEvent(_DragEvent(100))
    assert w.diff_view.height() == mw_mod.DIFF_H, w.diff_view.height()
    assert paths_mod.get_setting("diff_height") == mw_mod.DIFF_H
    print("检测结果区域可调高度检查通过")
    # 手动时段解析
    w.span_edit.setText("5.95-6.67")
    assert w._effective_parts() == [[5.95, 6.67]]
    assert not w._manual_span_error
    # 手动时段写错时不抛异常、不静默失败：返回 [] 并标记错误
    # （缺横杠、非数字、起止颠倒都算错；清空后恢复自动检测结果）
    for bad in ("5.95", "abc-def", "6.67-5.95", "5.95-6.67,7"):
        w.span_edit.setText(bad)
        assert w._effective_parts() == [], bad
        assert w._manual_span_error, bad
    w.span_edit.setText("")
    assert w._effective_parts() == w.parts
    assert not w._manual_span_error

    # 字幕导入：手动导入 → 填入改后文本并实时标出差异；自动匹配同名字幕；拖放导入；
    # 转写后保留字幕文本，再检测改动仍能定位到发音改动
    assert w.btn_import_sub is not None and w.btn_import_sub.isEnabled()
    sub_dir = tempfile.mkdtemp(prefix="f5subui_")
    media = os.path.join(sub_dir, "示例片 · EP003 天坑电梯_成片.mp4")
    sub_path = os.path.join(sub_dir, "示例片 · EP003 天坑电梯_字幕.srt")
    open(media, "wb").close()
    with open(sub_path, "w", encoding="utf-8") as f:
        f.write("1\n00:00:00,300 --> 00:00:04,500\n<i>载荷</i>分散接驳\n\n"
                "2\n00:00:10,000 --> 00:00:12,000\n主绳断了\n")
    w.transcript_edit.setPlainText("载荷翻参接搏")
    assert w._apply_subtitle(sub_path, auto=False)
    assert w.target_edit.toPlainText() == "载荷分散接驳主绳断了", w.target_edit.toPlainText()
    assert w._subtitle_loaded and w._subtitle_path == sub_path
    assert "字幕" in w.span_label.text()
    assert "SRT" in w.span_label.text() and "2 条" in w.span_label.text(), w.span_label.text()
    diff_html = w.diff_view.toHtml()
    assert "line-through" in diff_html and "分散" in diff_html, "导入字幕后应实时显示彩色差异"
    assert w.diff_legend.isVisible()
    # 先手动导入字幕、再选没有同名字幕的视频：手动导入的改后文本应保留
    other_media = os.path.join(sub_dir, "没有字幕的视频.mp4")
    open(other_media, "wb").close()
    assert w._auto_match_subtitle(other_media) is None
    assert w.target_edit.toPlainText() == "载荷分散接驳主绳断了", "手动导入的字幕不应被清掉"
    # 选择同目录带字幕的视频：自动匹配并导入
    matched = w._auto_match_subtitle(media)
    assert matched == sub_path, matched
    assert w.target_edit.toPlainText() == "载荷分散接驳主绳断了"
    assert w._subtitle_auto
    # 再换成没有匹配字幕的视频：清掉自动匹配的改后文本
    assert w._auto_match_subtitle(other_media) is None
    assert w.target_edit.toPlainText() == ""
    assert not w._subtitle_loaded and not w._subtitle_auto
    # 把字幕文件拖进窗口：等同导入
    class _FakeUrl:
        def __init__(self, p):
            self.p = p
        def isLocalFile(self):
            return True
        def toLocalFile(self):
            return self.p
    class _FakeEvent:
        def __init__(self, p):
            self.p = p
        def mimeData(self):
            outer = self
            class _Mime:
                def hasUrls(self):
                    return True
                def urls(self):
                    return [_FakeUrl(outer.p)]
            return _Mime()
        def acceptProposedAction(self):
            pass
    w.dropEvent(_FakeEvent(sub_path))
    assert w.target_edit.toPlainText() == "载荷分散接驳主绳断了"
    # 转写完成：保留字幕改后文本，只更新原文稿；检测改动仍能定位
    w._on_transcribed("载荷翻参接搏", list(w.words))
    assert w.target_edit.toPlainText() == "载荷分散接驳主绳断了", "转写后应保留字幕导入的改后文本"
    assert "字幕" in w.status_label.text()
    w.target_edit.setPlainText("载荷分散接驳")
    w.detect_spans()
    assert w.parts, "导入字幕后检测改动应能定位发音改动"
    print("字幕导入检查通过")

    # 人声分离模型下拉：与 openvoice-vc 相同的 4 个可选模型
    assert w.sep_combo.count() == 4, w.sep_combo.count()
    assert w.sep_combo.currentData() == "mdx23c"
    assert [w.sep_combo.itemData(i) for i in range(4)] == \
        ["roformer", "mdx23c", "uvrft", "demucs"]
    assert w.sep_desc.text(), "应显示所选分离模型的说明"
    assert w.env_banner is not None

    # 独立的“模型管理与运行环境”页面：模型页签按目录生成全部条目，环境页签可刷新
    from app import models
    from app.manage_dialog import ManageDialog
    dlg = ManageDialog(w, tab="models")
    assert len(dlg.model_tab._rows) == len(models.MODEL_CATALOG)
    assert dlg.tabs.count() == 2
    assert dlg.tabs.tabText(0) == "模型管理" and dlg.tabs.tabText(1) == "运行环境"
    dlg.show_tab("env")
    assert dlg.env_tab.state_label.text(), "运行环境状态应已刷新"
    assert dlg.env_tab.install_btn.text() in ("安装运行环境", "修复", "安装运行环境")
    dlg.close()
    print("模型管理与运行环境页面检查通过")
    print("UI 冒烟测试通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
