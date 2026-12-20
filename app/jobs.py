# -*- coding: utf-8 -*-
"""在独立运行环境的子进程中执行流水线（转写 / 修复）。

界面进程只负责交互，不导入 torch / faster-whisper / demucs：

    <运行环境>\python.exe -m app.pipeline --json transcribe --input ...
    <运行环境>\python.exe -m app.pipeline --json edit --input ... --job-file ...

流水线通过带前缀的 JSON 行汇报日志、进度与结果；本模块负责启动子进程、
解析事件、转发日志并处理取消（终止整棵进程树）。
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

from . import environment
from . import paths

EVENT_PREFIX = "@@F5SE@@"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class JobCancelled(Exception):
    """用户取消任务。"""


class JobError(RuntimeError):
    """流水线子进程失败。"""


def pipeline_python():
    if not paths.is_frozen():
        return sys.executable
    return environment.python_exe()


def pipeline_env():
    """子进程环境：复用同一套用户数据目录与模型目录。"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["F5SPEECHEDIT_HOME"] = paths.app_data_dir()
    env["AUDIO_SEPARATOR_MODEL_DIR"] = os.path.join(paths.models_dir(), "audio-separator")
    env["HF_HUB_DISABLE_SYMLINKS"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    root = paths.app_root()
    env["PYTHONPATH"] = root
    path = env.get("PATH", "")
    if root not in path.split(os.pathsep):
        env["PATH"] = root + (os.pathsep + path if path else "")
    env.pop("PYTHONHOME", None)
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


def _reader(stream, events):
    try:
        for line in stream:
            events.put(line)
    finally:
        events.put(None)


def _run_job(args, on_log=None, on_progress=None, cancel_event=None):
    """启动子进程并解析事件；返回结果 dict（done / transcript）。"""
    python = pipeline_python()
    if not python:
        raise JobError("运行环境尚未安装，请先在“运行环境”中完成安装。")

    cmd = [python, "-m", "app.pipeline", "--json"] + [str(a) for a in args]
    if on_log:
        on_log("+ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=paths.app_root(), env=pipeline_env(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        creationflags=_NO_WINDOW)

    events = queue.Queue()
    threading.Thread(target=_reader, args=(proc.stdout, events), daemon=True).start()

    result = None
    error = None
    tail = []
    cancelled = False
    while True:
        if cancel_event is not None and cancel_event.is_set() and not cancelled:
            cancelled = True
            _stop_process(proc)
        try:
            line = events.get(timeout=0.2)
        except queue.Empty:
            continue
        if line is None:
            break
        line = line.rstrip("\r\n")
        if not line:
            continue
        if line.startswith(EVENT_PREFIX):
            try:
                event = json.loads(line[len(EVENT_PREFIX):])
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "log":
                if on_log:
                    on_log(str(event.get("text", "")))
            elif kind == "progress":
                if on_progress:
                    on_progress(int(event.get("pct", 0)), str(event.get("stage", "")))
            elif kind == "transcript":
                result = {"transcript": str(event.get("text", "")),
                          "words": event.get("words") or []}
            elif kind == "done":
                result = {"path": event.get("path")}
            elif kind == "error":
                error = str(event.get("message") or "未知错误")
            elif kind == "cancelled":
                cancelled = True
            continue
        tail.append(line)
        if len(tail) > 20:
            tail.pop(0)
        if on_log:
            on_log(line)

    rc = proc.wait()
    if cancelled or (cancel_event is not None and cancel_event.is_set()):
        raise JobCancelled("已取消")
    if error:
        raise JobError(error)
    if rc != 0:
        detail = "\n".join(tail[-8:])
        raise JobError(f"处理失败（退出码 {rc}）：\n{detail}")
    if not result:
        raise JobError("流水线未返回结果，请查看日志。")
    return result


def run_transcribe(input_path, model_size="small", on_log=None, on_progress=None,
                   cancel_event=None):
    """转写视频/音频，返回 (transcript, words)。"""
    result = _run_job(["transcribe", "--input", input_path, "--model", model_size],
                      on_log=on_log, on_progress=on_progress,
                      cancel_event=cancel_event)
    return result.get("transcript", ""), result.get("words", [])


def run_edit(input_path, origin_text, target_text, parts, output_dir, separate=True,
             device="auto", sep_model=None, words=None, on_log=None,
             on_progress=None, cancel_event=None, auto_spans=True):
    """执行完整修复流水线，返回成品路径。"""
    job = {
        "origin": origin_text,
        "target": target_text,
        "parts": [list(map(float, p)) for p in parts],
        "words": words or [],
        "auto_spans": bool(auto_spans),
    }
    work = os.path.join(paths.app_data_dir(), "work")
    os.makedirs(work, exist_ok=True)
    job_file = os.path.join(work, f"job_{os.getpid()}_{int(time.time() * 1000)}.json")
    with open(job_file, "w", encoding="utf-8") as handle:
        json.dump(job, handle, ensure_ascii=False)
    args = ["edit", "--input", input_path, "--output-dir", output_dir,
            "--job-file", job_file,
            "--separate", "1" if separate else "0",
            "--device", device]
    if sep_model:
        args += ["--sep-model", sep_model]
    try:
        result = _run_job(args, on_log=on_log, on_progress=on_progress,
                          cancel_event=cancel_event)
    finally:
        try:
            os.remove(job_file)
        except OSError:
            pass
    return result.get("path", "")
