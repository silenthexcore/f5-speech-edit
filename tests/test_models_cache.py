# -*- coding: utf-8 -*-
"""模型缓存单元测试：验证“落地成真实文件”的 materialize 逻辑。

背景：huggingface_hub 在 Windows 上建符号链接需要开发者模式/管理员权限，
失败时会留下 0 字节假文件或悬空链接，导致
  OSError: [Errno 22] Invalid argument: '...\\snapshots\\...\\config.yaml'
本模块保证交给 torch / yaml / ctranslate2 的模型文件都是可读的真实文件。
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import models


def test_materialize_copies_real_file(tmp_path=None):
    import tempfile
    tmp_path = tmp_path or tempfile.mkdtemp(prefix="f5mat_")
    src = os.path.join(tmp_path, "blob")
    with open(src, "wb") as f:
        f.write(b"x" * 64)
    dst = os.path.join(tmp_path, "out", "config.yaml")
    models.materialize(src, dst, min_bytes=32)
    assert os.path.isfile(dst) and not os.path.islink(dst)
    assert os.path.getsize(dst) == 64
    with open(dst, "rb") as f:
        assert f.read() == b"x" * 64


def test_materialize_follows_symlink(tmp_path=None):
    """hub 的 snapshots 是符号链接，materialize 要能顺着链接拿到真实内容。"""
    import tempfile
    tmp_path = tmp_path or tempfile.mkdtemp(prefix="f5mat_")
    real = os.path.join(tmp_path, "blobs", "abc")
    os.makedirs(os.path.dirname(real))
    with open(real, "wb") as f:
        f.write(b"y" * 100)
    link = os.path.join(tmp_path, "snapshots", "config.yaml")
    os.makedirs(os.path.dirname(link))
    os.symlink(real, link)
    dst = os.path.join(tmp_path, "vocos", "config.yaml")
    models.materialize(link, dst, min_bytes=50)
    assert os.path.isfile(dst) and not os.path.islink(dst)
    assert os.path.getsize(dst) == 100


def test_materialize_rejects_dangling_link(tmp_path=None):
    import tempfile
    tmp_path = tmp_path or tempfile.mkdtemp(prefix="f5mat_")
    link = os.path.join(tmp_path, "dangling.yaml")
    os.symlink(os.path.join(tmp_path, "nope.yaml"), link)
    dst = os.path.join(tmp_path, "out.yaml")
    try:
        models.materialize(link, dst)
    except OSError:
        return
    raise AssertionError("悬空链接必须抛 OSError，而不是产出坏文件")


def test_materialize_rejects_truncated_file(tmp_path=None):
    """0 字节 / 明显偏小的文件视为没下完。"""
    import tempfile
    tmp_path = tmp_path or tempfile.mkdtemp(prefix="f5mat_")
    src = os.path.join(tmp_path, "model.bin")
    with open(src, "wb") as f:
        f.write(b"x" * 10)
    dst = os.path.join(tmp_path, "out.bin")
    try:
        models.materialize(src, dst, min_bytes=1024)
    except OSError:
        return
    raise AssertionError("偏小的文件必须抛 OSError")


def test_readable():
    import tempfile
    tmp_path = tempfile.mkdtemp(prefix="f5mat_")
    p = os.path.join(tmp_path, "a.bin")
    open(p, "wb").close()
    assert not models._readable(p)            # 0 字节
    open(p, "wb").write(b"x" * 64)
    assert models._readable(p, 32)
    assert not models._readable(p, 128)
    link = os.path.join(tmp_path, "l.bin")
    os.symlink(p, link)
    assert not models._readable(link)         # 符号链接不算


def test_download_clears_broken_hub_cache():
    """hub 缓存损坏时要自动清空重下一次，而不是把坏路径交给 torch。"""
    import tempfile

    tmp = tempfile.mkdtemp(prefix="f5dl_")
    cache = os.path.join(tmp, "hf")
    repo_cache = models._hf_repo_cache(cache, "charactr/vocos-mel-24khz")
    os.makedirs(repo_cache)
    open(os.path.join(repo_cache, "stale"), "w").write("x")

    calls = []

    def fake_download(repo_id, filename, cache_dir):
        calls.append((repo_id, filename))
        # 第一次返回坏文件（触发清缓存重试），第二次返回好文件
        p = os.path.join(tmp, "blob_%d" % len(calls))
        if len(calls) == 1:
            open(p, "wb").close()          # 0 字节
        else:
            with open(p, "wb") as f:
                f.write(b"y" * 128)
        return p

    import huggingface_hub
    real = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = fake_download
    try:
        dst = os.path.join(tmp, "out", "config.yaml")
        got = models._download_and_materialize(
            "charactr/vocos-mel-24khz", "config.yaml", cache, dst, min_bytes=64)
    finally:
        huggingface_hub.hf_hub_download = real

    assert len(calls) == 2, "第一次失败后应重试一次"
    assert not os.path.isdir(repo_cache), "损坏的 hub 缓存目录应被清掉"
    assert got == dst and os.path.getsize(dst) == 128


def test_download_raises_after_two_failures():
    """两次都失败要给中文可操作提示，而不是抛裸 OSError。"""
    import tempfile

    tmp = tempfile.mkdtemp(prefix="f5dl_")

    def fake_download(repo_id, filename, cache_dir):
        p = os.path.join(tmp, "always_bad")
        open(p, "wb").close()
        return p

    import huggingface_hub
    real = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = fake_download
    try:
        models._download_and_materialize(
            "charactr/vocos-mel-24khz", "config.yaml",
            os.path.join(tmp, "hf"), os.path.join(tmp, "o.yaml"), min_bytes=64)
    except RuntimeError as e:
        assert "无法读取" in str(e)
        return
    finally:
        huggingface_hub.hf_hub_download = real
    raise AssertionError("两次失败后必须抛 RuntimeError")


if __name__ == "__main__":
    for fn in (test_materialize_copies_real_file, test_materialize_follows_symlink,
               test_materialize_rejects_dangling_link, test_materialize_rejects_truncated_file,
               test_readable, test_download_clears_broken_hub_cache,
               test_download_raises_after_two_failures):
        fn()
        print(f"{fn.__name__} 通过")
    print("模型落地测试全部通过")
