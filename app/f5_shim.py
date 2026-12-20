# -*- coding: utf-8 -*-
"""精简导入 f5_tts 的推理部分。

f5_tts.model.__init__ 会顺带导入 trainer / dataset，
进而拉起 wandb、datasets、accelerate 等训练依赖，推理时完全用不到，
既拖慢启动，也让打包体积与出错概率都变大。
这里把 f5_tts.model 当作纯命名空间包注册进 sys.modules，绕开它的 __init__。
"""
import importlib.util
import os
import sys
import types


def _model_dir():
    """定位 f5_tts/model 目录，源码与 PyInstaller 冻结环境都适用。"""
    try:
        spec = importlib.util.find_spec("f5_tts.model")
        if spec is not None and spec.submodule_search_locations:
            return list(spec.submodule_search_locations)[0]
    except (ImportError, ValueError):
        pass
    try:
        import f5_tts
        pkg_file = getattr(f5_tts, "__file__", None)
        if pkg_file:
            cand = os.path.join(os.path.dirname(pkg_file), "model")
            if os.path.isdir(cand):
                return cand
    except ImportError:
        pass
    return None


def patch_f5tts():
    """必须在 import f5_tts.model.xxx 之前调用。"""
    if "f5_tts.model.cfm" in sys.modules:
        return True
    path = _model_dir()
    if not path:
        return False
    # 已经加载过真正的 __init__ 就不必再处理（例如别的库先导入了它）
    existing = sys.modules.get("f5_tts.model")
    if existing is not None and getattr(existing, "__file__", None):
        return True
    pkg = types.ModuleType("f5_tts.model")
    pkg.__path__ = [path]
    sys.modules["f5_tts.model"] = pkg
    return True
