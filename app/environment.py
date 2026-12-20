# -*- coding: utf-8 -*-
"""运行环境的检测、安装与卸载。

安装包只携带界面壳（PySide6 + 程序源码 + ffmpeg），不再把 4 GB 的
PyTorch / F5-TTS / Whisper / 分离库打进安装文件。首次使用时按本机配置：

- 有 NVIDIA 显卡：安装 CUDA 12.1 版 PyTorch 2.5.1，编辑与分离可走 GPU；
- 没有 NVIDIA 显卡：安装 CPU 版 PyTorch，体积更小、兼容性最好。

运行环境与程序放在同一安装目录，升级程序时不会重复下载数 GB 依赖：
    <安装目录>\\runtime\\
        venv\\        由系统 Python 3.11 创建（没有时下载便携版 3.11）
        python\\      便携版 3.11
        runtime.json 安装状态（后端、Python、PyTorch 版本）

运行环境只支持 Python 3.11：f5-tts 在 3.10 上要求 numpy<=1.26.4，
而 audio-separator 要求 numpy>=2，两者在 3.10 上无法共存。
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile

import requests

from . import paths
from . import utils

PY_VERSION = "3.11.9"
PY_EMBED_SHA256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
PY_EMBED_URLS = (
    f"https://www.python.org/ftp/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip",
    f"https://mirrors.huaweicloud.com/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip",
    f"https://registry.npmmirror.com/-/binary/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip",
)
GET_PIP_URLS = (
    "https://bootstrap.pypa.io/get-pip.py",
    "https://bootstrap.pypa.io/pip/get-pip.py",
)
TORCH_VERSION = "2.5.1"
TORCHVISION_VERSION = "0.20.1"
TORCH_INDEX = {
    "cuda": "https://download.pytorch.org/whl/cu121",
    "cpu": "https://download.pytorch.org/whl/cpu",
}
F5_TTS_VERSION = "1.2.0"
STATE_NAME = "runtime.json"
CONSTRAINTS_NAME = "runtime-constraints.txt"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 在目标解释器里导入全部核心库，确认运行环境真的可用。
# 显式把程序目录加入 sys.path：便携版 Python 的 ._pth 会忽略 PYTHONPATH。
_VERIFY_BODY = (
    "import torch, torchaudio, torchvision, faster_whisper, demucs, demucs.api, "
    "audio_separator.utils.cli, vocos, soundfile, librosa, onnxruntime, "
    "imageio_ffmpeg, requests; "
    "from app.f5_shim import patch_f5tts; patch_f5tts(); "
    "from f5_tts.model.cfm import CFM; "
    "from f5_tts.model.utils import convert_char_to_pinyin; "
    "print('F5SE_OK', torch.__version__, torch.version.cuda or 'cpu')"
)


def _verify_code():
    return f"import sys; sys.path.insert(0, {paths.app_root()!r}); {_VERIFY_BODY}"


def runtime_dir():
    """运行环境与程序放在同一目录，卸载 / 升级行为可预期。"""
    return os.path.join(paths.app_root(), "runtime")


def _legacy_runtime_dir():
    return os.path.join(paths.app_data_dir(), "runtime")


def _adopt_legacy_runtime():
    """把旧版放在用户数据目录的 runtime 原子搬到安装目录。"""
    if mode() != "packaged":
        return
    target = runtime_dir()
    legacy = _legacy_runtime_dir()
    if os.path.normcase(target) == os.path.normcase(legacy):
        return
    if os.path.isdir(target) or not os.path.isdir(legacy):
        return
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.rename(legacy, target)
    except OSError:
        pass


def state_path():
    return os.path.join(runtime_dir(), STATE_NAME)


def load_state():
    _adopt_legacy_runtime()
    try:
        with open(state_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state):
    os.makedirs(runtime_dir(), exist_ok=True)
    tmp = state_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, state_path())


def mode():
    """dev = 源码运行（使用项目 venv）；packaged = 安装版（使用独立运行环境）。"""
    return "packaged" if paths.is_frozen() else "dev"


def detect_backend():
    return "cuda" if utils.get_nvidia_gpu_name() else "cpu"


def python_exe():
    if mode() == "dev":
        return sys.executable
    state = load_state()
    candidates = [
        state.get("python"),
        os.path.join(runtime_dir(), "venv", "Scripts", "python.exe"),
        os.path.join(runtime_dir(), "python", "python.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _site_packages(python):
    folder = os.path.dirname(os.path.abspath(python))
    base = os.path.dirname(folder) if os.path.basename(folder).lower() == "scripts" else folder
    return os.path.join(base, "Lib", "site-packages")


def _has_torch(python):
    return bool(python) and os.path.isdir(os.path.join(_site_packages(python), "torch"))


def is_ready():
    """运行环境是否可用。源码模式直接看当前 venv 是否装了 torch。"""
    if mode() == "dev":
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    state = load_state()
    return bool(state.get("ready")) and _has_torch(python_exe())


def installed_backend():
    state = load_state()
    return state.get("backend") or detect_backend()


def _dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def disk_usage():
    return _dir_size(runtime_dir())


def probe():
    state = load_state()
    return {
        "mode": mode(),
        "ready": is_ready(),
        "python": python_exe(),
        "backend": state.get("backend") or detect_backend(),
        "gpu": utils.get_nvidia_gpu_name(),
        "python_version": state.get("python_version") or "",
        "torch_version": state.get("torch_version") or "",
        "installed_at": state.get("installed_at") or 0,
        "path": runtime_dir(),
    }


def _env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    env["PIP_RETRIES"] = "5"
    env["PIP_TIMEOUT"] = "60"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


def _stop_process(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=_NO_WINDOW)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run(cmd, on_log, cancel_event, env=None, cwd=None, capture=None):
    """运行安装命令，流式回显输出；取消时终止整棵进程树。"""
    on_log("+ " + " ".join(str(part) for part in cmd))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        env=env or _env(), cwd=cwd, creationflags=_NO_WINDOW)
    tail = []

    def watch():
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _stop_process(proc)
                return
            time.sleep(0.3)

    threading.Thread(target=watch, daemon=True).start()
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
            if capture is not None:
                capture.append(line)
            on_log("  " + line[:300])
        rc = proc.wait()
    except Exception:
        _stop_process(proc)
        raise
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("已取消")
    if rc != 0:
        detail = "\n".join(tail[-8:])
        raise RuntimeError(f"命令执行失败（退出码 {rc}）：\n{detail}")


def _pip(python, args, on_log, cancel_event):
    cmd = [python, "-m", "pip", "install", "--no-warn-script-location",
           "--disable-pip-version-check", "--retries", "5", "--timeout", "60"]
    _run(cmd + list(args), on_log, cancel_event)


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(urls, dest, on_log, cancel_event):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    errors = []
    for url in urls:
        on_log(f"下载 {os.path.basename(dest)}：{url}")
        try:
            with requests.get(url, stream=True, timeout=(20, 120),
                              headers={"User-Agent": "F5SpeechEdit"}) as response:
                response.raise_for_status()
                with open(part, "wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("已取消")
                        if chunk:
                            handle.write(chunk)
            os.replace(part, dest)
            return
        except Exception as exc:  # noqa: BLE001 - 逐个镜像汇总错误
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            try:
                if os.path.exists(part):
                    os.remove(part)
            except OSError:
                pass
    raise RuntimeError("下载失败：\n" + "\n".join(errors[-2:]))


def _system_python_candidates():
    """只接受 64 位 Python 3.11（见模块说明）。"""
    seen = set()
    if os.name == "nt":
        yield ["py", "-3.11"]
    for name in ("python3.11", "python"):
        exe = shutil.which(name)
        if exe and exe not in seen:
            seen.add(exe)
            yield [exe]


def find_system_python():
    """返回 ([命令, 参数], 版本号)；没有合适的 64 位 Python 3.11 时返回 (None, '')。"""
    code = (
        "import struct, sys; "
        "ok = sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8; "
        "print(sys.version.split()[0] if ok else 'NO')"
    )
    for cmd in _system_python_candidates():
        try:
            proc = subprocess.run(
                cmd + ["-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, timeout=20, creationflags=_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            continue
        version = (proc.stdout or "").strip()
        if proc.returncode == 0 and version and version != "NO":
            return cmd, version
    return None, ""


def _patch_embed_pth(python_dir):
    """便携版 Python 默认不加载 site-packages，也不认 PYTHONPATH；补上路径。

    ..\\.. 是安装目录（runtime\\python 往上两级），流水线 app 包从这里导入，
    使用相对路径，整个安装目录移动后依然有效。
    """
    names = [name for name in os.listdir(python_dir)
             if name.endswith("._pth") and name.startswith("python")]
    if not names:
        raise RuntimeError("便携版 Python 缺少 ._pth 配置文件")
    path = os.path.join(python_dir, names[0])
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    required = ["Lib\\site-packages", "import site", "..\\.."]
    changed = False
    for line in required:
        if line not in lines:
            lines.append(line)
            changed = True
    if changed:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")


def _prepare_python(on_log, on_progress, cancel_event):
    """创建独立 Python 3.11：优先系统 Python，失败或缺失时下载官方便携版。"""
    base = runtime_dir()
    venv_dir = os.path.join(base, "venv")
    system_cmd, version = find_system_python()
    if system_cmd:
        on_progress(8, "创建 Python 虚拟环境")
        on_log(f"使用系统 Python {version}：{' '.join(system_cmd)}")
        try:
            _run(system_cmd + ["-m", "venv", venv_dir], on_log, cancel_event)
            python = os.path.join(venv_dir, "Scripts", "python.exe")
            if not os.path.isfile(python):
                python = os.path.join(venv_dir, "bin", "python")
            if not os.path.isfile(python):
                raise RuntimeError("找不到 Python 解释器")
            return python, version
        except Exception as exc:  # noqa: BLE001 - 系统 Python 不可用时回退
            if cancel_event is not None and cancel_event.is_set():
                raise
            on_log(f"系统 Python 创建环境失败，改用便携版：{exc}")
            shutil.rmtree(venv_dir, ignore_errors=True)

    on_progress(8, "下载便携版 Python")
    on_log(f"未找到 Python 3.11，下载便携版 Python {PY_VERSION}…")
    embed_dir = os.path.join(base, "python")
    zip_path = os.path.join(base, "python-embed.zip")
    _download(PY_EMBED_URLS, zip_path, on_log, cancel_event)
    if _file_sha256(zip_path) != PY_EMBED_SHA256:
        try:
            os.remove(zip_path)
        except OSError:
            pass
        raise RuntimeError("便携版 Python 校验失败，请重试或检查网络代理")
    on_progress(12, "解压便携版 Python")
    if os.path.isdir(embed_dir):
        shutil.rmtree(embed_dir, ignore_errors=True)
    os.makedirs(embed_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(embed_dir)
    try:
        os.remove(zip_path)
    except OSError:
        pass
    _patch_embed_pth(embed_dir)
    python = os.path.join(embed_dir, "python.exe")
    get_pip = os.path.join(base, "get-pip.py")
    _download(GET_PIP_URLS, get_pip, on_log, cancel_event)
    on_progress(15, "初始化 pip")
    _run([python, get_pip, "--no-warn-script-location"], on_log, cancel_event)
    try:
        os.remove(get_pip)
    except OSError:
        pass
    return python, PY_VERSION


def _requirements_path():
    for base in (paths.resource_path(), paths.app_root()):
        path = os.path.join(base, "requirements-runtime.txt")
        if os.path.isfile(path):
            return path
    raise RuntimeError("缺少 requirements-runtime.txt，请重新安装程序")


def _write_constraints(target):
    """锁定 PyTorch 三件套，防止其它依赖把 torch 升级掉。"""
    path = os.path.join(target, CONSTRAINTS_NAME)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f"torch=={TORCH_VERSION}\n"
            f"torchaudio=={TORCH_VERSION}\n"
            f"torchvision=={TORCHVISION_VERSION}\n")
    return path


def verify(on_log=None):
    """在目标解释器里导入核心库，返回 (是否成功, 输出, torch 版本, CUDA 版本)。"""
    python = python_exe()
    if not python:
        return False, "找不到 Python 解释器", "", ""
    lines = []

    def log(text):
        if on_log:
            on_log(text)

    env = _env()
    env["PYTHONPATH"] = paths.app_root()
    env["F5SPEECHEDIT_HOME"] = paths.app_data_dir()
    try:
        _run([python, "-c", _verify_code()], log, None, env=env,
             cwd=paths.app_root(), capture=lines)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc), "", ""
    output = "\n".join(lines)
    torch_version = cuda_version = ""
    for line in lines:
        if "F5SE_OK" in line:
            parts = line.split()
            if len(parts) >= 3:
                torch_version, cuda_version = parts[1], parts[2]
    return True, output, torch_version, cuda_version


def install(backend="auto", use_cpu=False, on_log=None, on_progress=None,
            cancel_event=None):
    """安装 / 修复运行环境；阻塞执行，调用方应放在后台线程。"""
    def log(text):
        if on_log:
            on_log(str(text))

    def progress(pct, text):
        if on_progress:
            on_progress(int(pct), str(text))

    if mode() == "dev":
        raise RuntimeError("源码运行模式使用项目 venv，请运行 setup.bat 安装依赖")

    if use_cpu:
        backend = "cpu"
    elif backend == "auto":
        backend = detect_backend()
    if backend not in TORCH_INDEX:
        backend = "cpu"

    progress(1, "准备安装目录")
    target = runtime_dir()
    if os.path.isdir(target):
        log("清理旧的运行环境…")
        shutil.rmtree(target, ignore_errors=True)
    try:
        os.makedirs(target, exist_ok=True)
        probe_file = os.path.join(target, ".write-test")
        with open(probe_file, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe_file)
    except OSError as exc:
        raise RuntimeError(
            f"无法写入安装目录：{target}\n"
            "请把程序安装到当前用户可写的位置，或以管理员身份运行。") from exc

    state = {"ready": False, "backend": backend, "started_at": int(time.time())}
    _save_state(state)

    try:
        python, python_version = _prepare_python(log, progress, cancel_event)
        state.update({"python": python, "python_version": python_version})
        _save_state(state)

        progress(17, "升级 pip")
        _pip(python, ["--upgrade", "pip", "setuptools", "wheel"], log, cancel_event)

        label = "CUDA 12.1" if backend == "cuda" else "CPU"
        progress(22, f"安装 PyTorch {TORCH_VERSION}（{label}）")
        log(f"安装 PyTorch {TORCH_VERSION}（{label} 版）…")
        _pip(python, [f"torch=={TORCH_VERSION}", f"torchaudio=={TORCH_VERSION}",
                      f"torchvision=={TORCHVISION_VERSION}",
                      "--index-url", TORCH_INDEX[backend]], log, cancel_event)

        progress(55, "安装 F5-TTS / Whisper / 分离依赖")
        requirements = _requirements_path()
        constraints = _write_constraints(target)
        log(f"安装依赖：{requirements}")
        log(f"锁定 PyTorch 版本：{constraints}")
        _pip(python, ["-r", requirements, "-c", constraints,
                      "--extra-index-url", TORCH_INDEX[backend]], log, cancel_event)

        progress(88, "安装 F5-TTS 本体")
        # f5-tts 的依赖里带着训练 / 界面库（gradio、wandb、datasets、torchcodec），
        # 推理用不到，还会把 torch 升级掉；这里只装本体，依赖由 requirements 精确列出。
        _pip(python, [f"f5-tts=={F5_TTS_VERSION}", "--no-deps"], log, cancel_event)

        progress(94, "验证运行环境")
        ok, output, torch_version, cuda_version = verify(on_log=log)
        if not ok:
            raise RuntimeError("运行环境验证失败：\n" + output[-1200:])

        state.update({
            "ready": True,
            "python": python,
            "python_version": python_version,
            "torch_version": torch_version,
            "cuda_version": cuda_version,
            "backend": backend,
            "installed_at": int(time.time()),
        })
        _save_state(state)
        legacy = _legacy_runtime_dir()
        if os.path.normcase(legacy) != os.path.normcase(target) and os.path.isdir(legacy):
            log("清理旧版运行环境…")
            shutil.rmtree(legacy, ignore_errors=True)
        progress(100, "安装完成")
        log(f"运行环境就绪：PyTorch {torch_version}（{cuda_version}）")
        return state
    except Exception as exc:
        state["error"] = str(exc)
        _save_state(state)
        raise


def _rmtree_force(path):
    """删除只读/被占用的文件；Windows 上 pip 缓存常带只读属性。"""
    def on_error(func, target, _exc_info):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    if os.path.isdir(path):
        shutil.rmtree(path, onerror=on_error)


def uninstall(on_log=None, cancel_event=None):
    """删除运行环境；阻塞执行，调用方应放在后台线程。"""
    if mode() == "dev":
        raise RuntimeError("源码运行模式不管理运行环境")

    def log(text):
        if on_log:
            on_log(str(text))

    removed = []
    for path in (runtime_dir(), _legacy_runtime_dir()):
        if os.path.normcase(path) in {os.path.normcase(p) for p in removed}:
            continue
        if not os.path.isdir(path):
            continue
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消")
        log(f"删除 {path} …")
        _rmtree_force(path)
        if os.path.isdir(path):
            raise RuntimeError(f"部分文件无法删除，请关闭正在使用运行环境的程序后重试：\n{path}")
        removed.append(path)
    if not removed:
        log("运行环境未安装，无需删除。")
    return True
