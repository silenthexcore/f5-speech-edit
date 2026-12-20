# -*- coding: utf-8 -*-
"""分离模型列表、统一模型目录与运行环境探测的测试。"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import environment, models, paths  # noqa: E402


def test_separation_model_list_matches_openvoice():
    keys = list(models.separation_model_keys())
    assert keys == ["roformer", "mdx23c", "uvrft", "demucs"], keys
    assert models.DEFAULT_SEPARATION_MODEL == "mdx23c"
    for key in keys:
        info = models.get_separation_info(key)
        assert info["label"] and info["desc"] and info["model_file"], key
        files = models._sep_files(key)
        assert files and all(f["name"] for f in files), key
    # 质量标签按从高到低排列
    assert (models.SEPARATION_MODELS["roformer"]["quality"].count("★")
            > models.SEPARATION_MODELS["demucs"]["quality"].count("★"))


def test_catalog_has_three_groups():
    groups = {}
    for entry in models.MODEL_CATALOG:
        groups.setdefault(entry["group"], []).append(entry["id"])
    assert set(groups) == {"edit", "asr", "separation"}
    assert groups["edit"] == ["f5tts", "vocos", "vocab"]
    assert groups["asr"] == ["whisper-small", "whisper-medium"]
    assert groups["separation"] == ["roformer", "mdx23c", "uvrft", "demucs"]
    assert all(e["required"] for e in models.MODEL_CATALOG if e["group"] == "edit")


def test_entry_state_and_delete_with_temp_models_dir():
    tmp = tempfile.mkdtemp(prefix="f5cat_")
    old = models.models_dir
    models.models_dir = lambda: tmp
    try:
        entry = models.CATALOG_BY_ID["uvrft"]
        assert not models.entry_installed(entry)
        assert models.entry_missing(entry)
        path = models.entry_path(entry, entry["files"][0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"x" * 10)
        assert not models.entry_installed(entry), "大小不足的文件不能算已安装"
        expected = entry["files"][0]["size"]
        with open(path, "r+b") as handle:
            handle.truncate(expected)
        assert models.entry_installed(entry)
        assert models.entry_size(entry) == expected
        assert models.delete_entry(entry) == 1
        assert not models.entry_installed(entry)
    finally:
        models.models_dir = old


def test_demucs_entry_writes_yaml_without_network():
    tmp = tempfile.mkdtemp(prefix="f5cat_")
    old = models.models_dir
    models.models_dir = lambda: tmp
    try:
        # 先放一个满足校验的假 .th，ensure 只会写入 yaml
        th = models.sep_model_paths("demucs")[0]
        os.makedirs(os.path.dirname(th), exist_ok=True)
        with open(th, "wb") as handle:
            handle.truncate(models._sep_files("demucs")[0]["size"])
        assert not models.sep_model_installed("demucs")
        models.ensure_separation_model("demucs")
        assert models.sep_model_installed("demucs")
        yaml = models.sep_model_paths("demucs")[1]
        assert open(yaml, encoding="utf-8").read() == models.DEMUCS_YAML
    finally:
        models.models_dir = old


def test_set_models_root_migrates_models():
    tmp = tempfile.mkdtemp(prefix="f5root_")
    home = os.path.join(tmp, "home")
    old_dir = os.path.join(home, "models")
    new_dir = os.path.join(tmp, "newmodels")
    os.makedirs(os.path.join(old_dir, "vocos"))
    with open(os.path.join(old_dir, "vocos", "config.yaml"), "w", encoding="utf-8") as f:
        f.write("x")
    old_data, old_models = paths.app_data_dir, models.models_dir
    paths.app_data_dir = lambda: home
    models.models_dir = lambda: old_dir
    try:
        models.set_models_root(new_dir)
        assert os.path.isfile(os.path.join(new_dir, "vocos", "config.yaml"))
        assert not os.path.exists(os.path.join(old_dir, "vocos"))
        with open(paths.config_path(), encoding="utf-8") as f:
            assert json.load(f)["models_dir"] == os.path.abspath(new_dir)
        # 目标目录非空时拒绝迁移
        models.models_dir = lambda: new_dir
        other = os.path.join(tmp, "other")
        os.makedirs(other)
        with open(os.path.join(other, "a.txt"), "w") as f:
            f.write("x")
        try:
            models.set_models_root(other)
        except RuntimeError as exc:
            assert "空目录" in str(exc)
        else:
            raise AssertionError("非空目录必须拒绝")
    finally:
        paths.app_data_dir, models.models_dir = old_data, old_models


def test_runtime_requirements_has_no_torch_pins():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "requirements-runtime.txt")
    assert os.path.isfile(path)
    for line in open(path, encoding="utf-8"):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        name = text.split("=")[0].split(">")[0].split("<")[0].strip().lower()
        assert name not in ("torch", "torchaudio", "torchvision"), \
            f"torch 版本由 environment.py 单独安装，不应写在 requirements-runtime.txt：{text}"
        assert not name.startswith("f5-tts"), "f5-tts 本体由 environment.py 用 --no-deps 安装"


def test_environment_probe_and_constants():
    info = environment.probe()
    for key in ("mode", "ready", "python", "backend", "gpu", "path"):
        assert key in info, key
    assert environment.mode() == "dev"  # 测试在源码环境运行
    assert environment.TORCH_VERSION == "2.5.1"
    assert set(environment.TORCH_INDEX) == {"cuda", "cpu"}
    assert environment.runtime_dir().endswith("runtime")


def test_embed_pth_and_verify_code_include_app_root():
    # 便携版 Python 的 ._pth 会忽略 PYTHONPATH，必须把安装目录写进去
    tmp = tempfile.mkdtemp(prefix="f5pth_")
    pth = os.path.join(tmp, "python311._pth")
    with open(pth, "w", encoding="utf-8") as handle:
        handle.write("python311.zip\n.\n#import site\n")
    environment._patch_embed_pth(tmp)
    lines = [line.strip() for line in open(pth, encoding="utf-8") if line.strip()]
    assert "Lib\\site-packages" in lines and "import site" in lines and "..\\.." in lines, lines
    # 重复调用不应重复追加
    environment._patch_embed_pth(tmp)
    lines = [line.strip() for line in open(pth, encoding="utf-8") if line.strip()]
    assert lines.count("..\\..") == 1, lines
    code = environment._verify_code()
    assert "sys.path.insert(0," in code and "F5SE_OK" in code
    assert repr(paths.app_root()) in code


if __name__ == "__main__":
    for fn in (test_separation_model_list_matches_openvoice,
               test_catalog_has_three_groups,
               test_entry_state_and_delete_with_temp_models_dir,
               test_demucs_entry_writes_yaml_without_network,
               test_set_models_root_migrates_models,
               test_runtime_requirements_has_no_torch_pins,
               test_environment_probe_and_constants,
               test_embed_pth_and_verify_code_include_app_root):
        fn()
        print(f"{fn.__name__} 通过")
    print("模型目录与运行环境测试全部通过")
