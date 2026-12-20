# -*- coding: utf-8 -*-
"""Whisper 模型缓存的单元测试（不联网、不下载）。

覆盖：
  * 缓存的目录里必须是真实文件，不能是符号链接（ctranslate2 打不开悬空链接，
    会报 "Unable to open file 'model.bin' in model '...'"）；
  * 文件缺失 / 被清空时，完整性检查必须能识别出来；
  * 旧版 hub 符号链接缓存能被采纳成普通目录；
  * 采纳后旧的 hub 残留会被清理。
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import models

FAKE_SIZE = models.WHISPER_MIN_BYTES + 1


def _make_files(dst, real=True):
    os.makedirs(dst, exist_ok=True)
    for name in models.WHISPER_REQUIRED:
        size = FAKE_SIZE if name == "model.bin" else 16
        with open(os.path.join(dst, name), "wb") as f:
            f.write(b"x" * size)
    with open(os.path.join(dst, "vocabulary.txt"), "wb") as f:
        f.write(b"x" * 16)


def test_files_ok_detects_incomplete(tmp_path):
    ok_dir = os.path.join(tmp_path, "ok")
    _make_files(ok_dir)
    assert models._whisper_files_ok(ok_dir)

    # model.bin 被清空
    open(os.path.join(ok_dir, "model.bin"), "wb").close()
    assert not models._whisper_files_ok(ok_dir)

    # 缺少文件
    _make_files(ok_dir)
    os.remove(os.path.join(ok_dir, "vocabulary.txt"))
    assert not models._whisper_files_ok(ok_dir)


def test_dangling_symlink_is_rejected(tmp_path):
    d = os.path.join(tmp_path, "dangling")
    _make_files(d)
    os.remove(os.path.join(d, "model.bin"))
    os.symlink(os.path.join(d, "missing.bin"), os.path.join(d, "model.bin"))
    # 悬空链接：isfile 为 False，必须判为不完整
    assert not models._whisper_files_ok(d)


def test_flatten_symlinks(tmp_path):
    src = os.path.join(tmp_path, "src")
    _make_files(src)
    link_dir = os.path.join(tmp_path, "links")
    os.makedirs(link_dir)
    names = models.WHISPER_REQUIRED + ["vocabulary.txt"]
    for name in names:
        os.symlink(os.path.join(src, name), os.path.join(link_dir, name))
    assert all(os.path.islink(os.path.join(link_dir, n)) for n in names)
    assert models._flatten_symlinks(link_dir)
    assert not any(os.path.islink(os.path.join(link_dir, n)) for n in names)
    assert models._whisper_files_ok(link_dir)


def test_adopt_legacy_cache(tmp_path, monkeypatch):
    """旧 hub 缓存（snapshots 全是符号链接）应被复制成普通目录并清理残留。"""
    models_root = os.path.join(tmp_path, "models")
    monkeypatch.setattr(models, "models_dir", lambda: models_root)

    blobs = os.path.join(models_root, "whisper",
                         "models--Systran--faster-whisper-small", "blobs")
    snap = os.path.join(models_root, "whisper",
                        "models--Systran--faster-whisper-small", "snapshots", "abc123")
    os.makedirs(blobs, exist_ok=True)
    os.makedirs(snap, exist_ok=True)
    names = models.WHISPER_REQUIRED + ["vocabulary.txt"]
    for name in names:
        size = FAKE_SIZE if name == "model.bin" else 16
        blob = os.path.join(blobs, "b_" + name)
        with open(blob, "wb") as f:
            f.write(b"x" * size)
        os.symlink(os.path.join("..", "..", "blobs", "b_" + name),
                   os.path.join(snap, name))

    dst = models.ensure_whisper("small")
    assert dst == os.path.join(models_root, "whisper-small")
    assert models._whisper_files_ok(dst)
    assert not any(os.path.islink(os.path.join(dst, n)) for n in names)
    # 旧 hub 残留被清掉，避免磁盘上多一份几百 MB 的重复文件
    assert not os.path.isdir(os.path.join(models_root, "whisper",
                                          "models--Systran--faster-whisper-small"))


def test_purge_whisper(tmp_path, monkeypatch):
    models_root = os.path.join(tmp_path, "models")
    monkeypatch.setattr(models, "models_dir", lambda: models_root)
    dst = os.path.join(models_root, "whisper-small")
    _make_files(dst)
    assert os.path.isdir(dst)
    models.purge_whisper("small")
    assert not os.path.isdir(dst)


if __name__ == "__main__":
    import tempfile
    import types

    class _FakeMonkey:
        """极简 monkeypatch，支持 setattr 后自动还原。"""

        def __init__(self):
            self._undo = []

        def setattr(self, obj, name, value):
            self._undo.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        def undo(self):
            while self._undo:
                obj, name, old = self._undo.pop()
                setattr(obj, name, old)

    def _run(name, fn):
        tmp = tempfile.mkdtemp(prefix="f5test_")
        monkey = _FakeMonkey()
        try:
            fn(tmp, monkey)
        finally:
            monkey.undo()
            shutil.rmtree(tmp, ignore_errors=True)

    _run("files", lambda t, m: test_files_ok_detects_incomplete(t))
    _run("dangling", lambda t, m: test_dangling_symlink_is_rejected(t))
    _run("flatten", lambda t, m: test_flatten_symlinks(t))
    _run("purge", test_purge_whisper)
    _run("adopt", test_adopt_legacy_cache)
    print("Whisper 缓存测试全部通过")
