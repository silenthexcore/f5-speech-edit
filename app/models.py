# -*- coding: utf-8 -*-
"""模型目录、下载与删除。

模型统一放在用户数据目录的 models 下（可在“模型管理”里改到其它磁盘）：
    models/
    ├── f5tts/F5TTS_v1_Base/model_1250000.safetensors   F5-TTS 主权重
    ├── vocos/                                          vocos 声码器
    ├── data/Emilia_ZH_EN_pinyin/vocab.txt              中文拼音词表
    ├── whisper-small/ whisper-medium/                  Whisper 转写模型（真实文件）
    ├── audio-separator/                                RoFormer / MDX23C / UVR-FT
    └── demucs/                                         Demucs htdemucs

下载统一走 requests 流式写入 .part，校验大小 / SHA-256 后原子替换，
断网或取消不会留下半截文件；huggingface_hub 只作为备用下载通道。
"""
import hashlib
import os
import shutil

from .paths import models_dir

USER_AGENT = "F5SpeechEdit/1.3"
CHUNK_SIZE = 1024 * 1024
HF_MIRRORS = ("https://huggingface.co", "https://hf-mirror.com")

REPO_ID = "SWivid/F5-TTS"
EXP_NAME = "F5TTS_v1_Base"
CKPT_STEP = 1250000
CKPT_FILE = f"{EXP_NAME}/model_{CKPT_STEP}.safetensors"

# 词表目录名与 f5_tts 的 get_tokenizer() 一致：{dataset_name}_{tokenizer}
DATASET_NAME = "Emilia_ZH_EN"
TOKENIZER = "pinyin"
VOCAB_DIR_NAME = f"{DATASET_NAME}_{TOKENIZER}"
VOCAB_URL = (f"https://raw.githubusercontent.com/SWivid/F5-TTS/main/"
             f"data/{VOCAB_DIR_NAME}/vocab.txt")

VOCODER_REPO = "charactr/vocos-mel-24khz"

# ---- Whisper（faster-whisper）----
# 说明：不再把 faster-whisper 指到 HuggingFace 的符号链接缓存里。
# hub 会在 snapshots/ 下建符号链接指向 blobs/，而 ctranslate2 用 C++ 的 ifstream
# 打开文件，遇到符号链接/下载残留时会直接报
#   Unable to open file 'model.bin' in model '...\snapshots\...'
# 这里改成下载到普通目录（local_dir，真实文件），并自己做完整性校验与重建。
WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}
WHISPER_REQUIRED = ["config.json", "model.bin", "tokenizer.json"]
# 词表名因模型而异：small/medium 是 vocabulary.txt，large-v3 是 vocabulary.json
WHISPER_VOCAB_CANDIDATES = ("vocabulary.txt", "vocabulary.json")
WHISPER_FILES = WHISPER_REQUIRED + ["vocabulary.*"]
WHISPER_MIN_BYTES = 10 * 1024 * 1024   # model.bin 至少 10MB，明显偏小说明没下完
# 各型号的磁盘占用（下载进度与界面展示用，约数）
WHISPER_SIZES = {
    "tiny": 75_000_000,
    "base": 145_000_000,
    "small": 486_252_372,
    "medium": 1_531_591_735,
    "large-v3": 3_090_000_000,
}


def _hf_urls(repo, path):
    """HuggingFace 直链（官方 + 国内镜像）。"""
    return tuple(f"{base}/{repo}/resolve/main/{path}" for base in HF_MIRRORS)


def _whisper_download_files(model_size):
    vocab = "vocabulary.json" if model_size == "large-v3" else "vocabulary.txt"
    return ("config.json", "model.bin", "tokenizer.json", vocab)


def _hub_available():
    import importlib.util
    return importlib.util.find_spec("huggingface_hub") is not None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_file(urls, dest, on_log=None, on_progress=None, cancel_event=None,
                   expected_size=0, sha256=None, name=None):
    """依次尝试镜像，成功后校验大小 / SHA-256，再原子替换目标文件。

    on_progress(已下载字节, 总字节)；取消时抛 RuntimeError("已取消")。
    """
    import requests

    def log(text):
        if on_log:
            on_log(text)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    errors = []
    for url in urls:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消")
        log(f"下载 {os.path.basename(dest)}：{url}")
        try:
            with requests.get(url, stream=True, timeout=(20, 120),
                              headers={"User-Agent": USER_AGENT}) as response:
                response.raise_for_status()
                total = expected_size or int(response.headers.get("Content-Length") or 0)
                done = 0
                with open(part, "wb") as handle:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("已取消")
                        if not chunk:
                            continue
                        handle.write(chunk)
                        done += len(chunk)
                        if on_progress:
                            on_progress(done, total)
            actual = os.path.getsize(part)
            if expected_size and actual < expected_size * 0.98:
                raise RuntimeError(f"文件不完整：{actual} / {expected_size} 字节")
            if sha256 and _sha256(part) != sha256:
                raise RuntimeError("SHA-256 校验失败，文件可能已损坏")
            os.replace(part, dest)
            log(f"已保存 {os.path.basename(dest)}")
            return dest
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            try:
                if os.path.exists(part):
                    os.remove(part)
            except OSError:
                pass
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消") from exc
    raise RuntimeError(f"下载 {name or os.path.basename(dest)} 失败：\n"
                       + "\n".join(errors[-2:]))


def whisper_dir(model_size):
    """Whisper 模型的本地目录（普通文件，不含符号链接）。"""
    return os.path.join(models_dir(), "whisper-" + model_size)


def _whisper_vocab(path):
    for name in WHISPER_VOCAB_CANDIDATES:
        f = os.path.join(path, name)
        if os.path.isfile(f) and os.path.getsize(f) > 0:
            return f
    return None


def _whisper_files_ok(path):
    """检查目录里的模型文件是否齐全、大小合理，且不是符号链接。"""
    if not os.path.isdir(path):
        return False
    # 还在下载中的残留（hub 会先写 *.incomplete）一律视为不可用
    try:
        names = os.listdir(path)
    except OSError:
        return False
    for name in names:
        if name.endswith(".incomplete") or name.endswith(".tmp"):
            return False
    for name in WHISPER_REQUIRED:
        f = os.path.join(path, name)
        if not os.path.isfile(f) or os.path.islink(f):
            return False
        size = os.path.getsize(f)
        if size == 0:
            return False
        if name == "model.bin" and size < WHISPER_MIN_BYTES:
            return False
    return _whisper_vocab(path) is not None


def _flatten_symlinks(path):
    """把目录里的符号链接替换成真实文件副本。

    hub 在某些版本/配置下仍会在 local_dir 里建符号链接，这里统一转成真实文件。
    """
    import shutil

    for name in os.listdir(path):
        f = os.path.join(path, name)
        if not os.path.islink(f):
            continue
        real = os.path.realpath(f)
        if not os.path.isfile(real):
            return False
        tmp = f + ".tmp"
        shutil.copyfile(real, tmp)
        os.remove(f)
        os.replace(tmp, f)
    return True


def _adopt_legacy_whisper(model_size):
    """把旧版 hub 缓存（snapshots 里全是符号链接）复制成普通目录，省一次重下。

    成功后会把旧的 hub 缓存删掉，避免磁盘上多一份几百 MB 的重复文件。
    """
    import shutil

    legacy_root = os.path.join(models_dir(), "whisper")
    repo_dir = os.path.join(legacy_root,
                            "models--" + WHISPER_REPOS[model_size].replace("/", "--"))
    snapshots = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots):
        return None
    for snap in os.listdir(snapshots):
        src = os.path.join(snapshots, snap)
        if not os.path.isdir(src):
            continue
        dst = whisper_dir(model_size)
        os.makedirs(dst, exist_ok=True)
        try:
            for name in WHISPER_FILES:
                # WHISPER_FILES 里的 "vocabulary.*" 是通配，按实际存在的文件名复制
                if "*" in name:
                    matches = [n for n in os.listdir(src)
                               if n.startswith("vocabulary.")]
                    if not matches:
                        raise OSError("缺少 " + name)
                    names = matches
                else:
                    names = [name]
                for n in names:
                    s = os.path.join(src, n)
                    if not os.path.isfile(s):
                        raise OSError("缺少 " + n)
                    real = os.path.realpath(s)
                    if not os.path.isfile(real):
                        raise OSError("符号链接失效：" + n)
                    shutil.copyfile(real, os.path.join(dst, n))
        except OSError:
            _rmtree(dst)
            return None
        if _whisper_files_ok(dst):
            _rmtree(repo_dir)
            _prune_empty_legacy(legacy_root)
            return dst
        _rmtree(dst)
    return None


def _rmtree(path):
    """删除目录；先摘掉符号链接，避免 Windows 上悬空链接让 shutil.rmtree 失败。"""
    import shutil

    if not os.path.exists(path) and not os.path.islink(path):
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=False):
        for name in filenames + dirnames:
            f = os.path.join(dirpath, name)
            try:
                if os.path.islink(f) or os.path.isfile(f):
                    os.chmod(f, 0o666)
                    os.unlink(f)
                    continue
            except OSError:
                pass
            try:
                if os.path.isdir(f) and not os.path.islink(f):
                    os.rmdir(f)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def _prune_empty_legacy(legacy_root):
    """旧 hub 缓存清理：删掉只剩空壳 / 全是失效链接的残留目录，并回收孤立 blob。

    旧版把模型下到 hub 的符号链接缓存里，一旦下载中断就会留下悬空链接，
    ctranslate2 会报 "Unable to open file 'model.bin'"，这些残留没有保留价值。
    """

    try:
        entries = [n for n in os.listdir(legacy_root) if not n.startswith(".")]
    except OSError:
        return
    for name in entries:
        repo = os.path.join(legacy_root, name)
        if not os.path.isdir(repo) or not name.startswith("models--"):
            continue
        usable = False
        snapshots = os.path.join(repo, "snapshots")
        if os.path.isdir(snapshots):
            for snap in os.listdir(snapshots):
                model_bin = os.path.join(snapshots, snap, "model.bin")
                # 我们只用“真实文件”形式的模型目录；hub 的符号链接快照一律清掉
                if (os.path.isfile(model_bin) and not os.path.islink(model_bin)
                        and os.path.getsize(model_bin) > WHISPER_MIN_BYTES):
                    usable = True
                    break
        if not usable:
            _rmtree(repo)

    _gc_legacy_blobs(legacy_root)

    # hub 自己留下的元数据文件也一并清掉
    for name in ("CACHEDIR.TAG", "version.txt"):
        f = os.path.join(legacy_root, name)
        try:
            if os.path.isfile(f):
                os.remove(f)
        except OSError:
            pass

    try:
        rest = [n for n in os.listdir(legacy_root) if not n.startswith(".")]
    except OSError:
        return
    # 没有任何 model 仓库了 → 整个旧缓存目录（blobs / .locks / 标记文件）都是残留
    repos_left = [n for n in os.listdir(legacy_root)
                  if n.startswith("models--") and os.path.isdir(os.path.join(legacy_root, n))]
    if not repos_left:
        _rmtree(legacy_root)


def _gc_legacy_blobs(legacy_root):
    """删掉没有任何 snapshot 引用的 blob（下载中断后留下的垃圾，动辄上百 MB）。"""

    referenced = set()
    repos = [n for n in os.listdir(legacy_root)
             if n.startswith("models--") and os.path.isdir(os.path.join(legacy_root, n))]
    for repo in repos:
        snapshots = os.path.join(legacy_root, repo, "snapshots")
        if not os.path.isdir(snapshots):
            continue
        for snap in os.listdir(snapshots):
            snap_dir = os.path.join(snapshots, snap)
            if not os.path.isdir(snap_dir):
                continue
            for name in os.listdir(snap_dir):
                f = os.path.join(snap_dir, name)
                if os.path.islink(f) or os.path.isfile(f):
                    referenced.add(os.path.normcase(os.path.realpath(f)))

    # 共享 blob 目录 + 各 repo 自己的 blob 目录
    candidates = []
    shared = os.path.join(legacy_root, "blobs")
    if os.path.isdir(shared):
        candidates.append(shared)
    for repo in repos:
        b = os.path.join(legacy_root, repo, "blobs")
        if os.path.isdir(b):
            candidates.append(b)

    for root in candidates:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                f = os.path.join(dirpath, name)
                if os.path.islink(f) or name.endswith(".refs"):
                    continue
                if os.path.normcase(os.path.realpath(f)) in referenced:
                    continue
                try:
                    os.remove(f)
                except OSError:
                    pass
        # 空了就整目录删掉
        try:
            if not os.listdir(root):
                _rmtree(root)
        except OSError:
            pass
    # 空的 trees 目录
    for repo in repos:
        trees = os.path.join(legacy_root, repo, "trees")
        if os.path.isdir(trees):
            try:
                if not os.listdir(trees):
                    _rmtree(trees)
            except OSError:
                pass


def ensure_whisper(model_size="small", emit=None, on_log=None, on_progress=None,
                   cancel_event=None):
    """准备 Whisper 模型目录，返回可直接交给 WhisperModel 的路径。

    顺序：本地目录可用 → 采纳旧缓存 → 直接 HTTP 下载（可取消、带进度、有镜像）
    → 回退 huggingface_hub。每次都会校验文件是否完整，坏掉的缓存会被清掉重建。
    """
    if model_size not in WHISPER_REPOS:
        raise ValueError(f"不支持的 Whisper 型号：{model_size}")

    def log(msg):
        for cb in (emit, on_log):
            if cb:
                cb(msg)

    dst = whisper_dir(model_size)
    if os.path.isdir(dst):
        # 老版本/某些 hub 版本可能在目录里留下符号链接，统一换成真实文件
        try:
            if any(os.path.islink(os.path.join(dst, n)) for n in os.listdir(dst)):
                _flatten_symlinks(dst)
        except OSError:
            pass
    if _whisper_files_ok(dst):
        return dst

    if os.path.isdir(dst):
        log("检测到不完整的 Whisper 缓存，正在清理后重新下载 …")
        _rmtree(dst)

    adopted = _adopt_legacy_whisper(model_size)
    if adopted:
        log("已复用旧的 Whisper 缓存")
        return adopted

    repo = WHISPER_REPOS[model_size]
    total = WHISPER_SIZES.get(model_size, 0)
    tmp = dst + ".tmp"
    _rmtree(tmp)
    os.makedirs(tmp, exist_ok=True)

    # 1) 直接 HTTP 下载：有字节进度，也能随时取消
    log(f"正在下载 Whisper {model_size} 模型（约 {total / 1024 / 1024:.0f} MB）…")
    try:
        done_bytes = 0
        for filename in _whisper_download_files(model_size):
            base = done_bytes

            def report(done, _total, base=base):
                if on_progress and total:
                    on_progress(min(total, base + done), total)

            _download_file(_hf_urls(repo, filename), os.path.join(tmp, filename),
                           on_log=on_log, on_progress=report,
                           cancel_event=cancel_event, name=filename)
            done_bytes += os.path.getsize(os.path.join(tmp, filename))
        _flatten_symlinks(tmp)
        if not _whisper_files_ok(tmp):
            raise RuntimeError("下载完成但文件不完整（可能被杀毒软件拦截或网络中断）")
        os.replace(tmp, dst)
        if on_progress and total:
            on_progress(total, total)
        return dst
    except Exception as e:
        _rmtree(tmp)
        if cancel_event is not None and cancel_event.is_set():
            raise
        log(f"直连下载失败：{e}")
        if not _hub_available():
            raise RuntimeError(f"Whisper {model_size} 模型下载失败：{e}\n请检查网络后重试。")

    # 2) 回退 huggingface_hub（重试两次）
    from huggingface_hub import snapshot_download

    last_error = None
    for attempt in (1, 2):
        log(f"正在下载 Whisper {model_size} 模型（第 {attempt} 次，约需几分钟）…")
        tmp = dst + ".tmp"
        _rmtree(tmp)
        os.makedirs(tmp, exist_ok=True)
        try:
            snapshot_download(repo, local_dir=tmp,
                              allow_patterns=list(WHISPER_FILES) + ["preprocessor_config.json"])
            _flatten_symlinks(tmp)
            if not _whisper_files_ok(tmp):
                raise RuntimeError("下载完成但文件不完整（可能被杀毒软件拦截或网络中断）")
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            last_error = e
            _rmtree(tmp)
            log(f"下载失败：{e}")
    raise RuntimeError(
        f"Whisper {model_size} 模型下载失败：{last_error}\n"
        f"请检查网络后重试；也可以手动把模型文件放到：{dst}\n"
        f"（需要的文件：{', '.join(WHISPER_FILES)}）")


def purge_whisper(model_size="small"):
    """删除本地 Whisper 缓存（加载失败时用于自动重建）。"""
    _rmtree(whisper_dir(model_size))


def vocab_path():
    """本地词表路径：models/data/<词表目录>/vocab.txt。"""
    return os.path.join(models_dir(), "data", VOCAB_DIR_NAME, "vocab.txt")


# ---- 通用：把缓存里的文件“落地”成普通目录里的真实文件 ----
# 背景：huggingface_hub 默认在 snapshots/ 下建符号链接指向 blobs/。Windows 上
# 符号链接需要开发者模式或管理员权限，权限不足/跨盘/被杀软改写时会留下 0 字节
# 假文件或悬空链接，之后 torch / yaml / ctranslate2 读取时会抛
#   OSError: [Errno 22] Invalid argument: '...\snapshots\...\config.yaml'
#   Unable to open file 'model.bin' in model '...\snapshots\...'
# 所以凡是交给第三方库去读的模型文件，都先复制（同盘优先硬链接）到普通目录。

def _readable(path, min_bytes=1):
    """文件存在、不是符号链接、大小达标、且能真正读出来。"""
    try:
        if not os.path.isfile(path) or os.path.islink(path):
            return False
        if os.path.getsize(path) < min_bytes:
            return False
        with open(path, "rb") as f:
            f.read(16)
        return True
    except OSError:
        return False


def materialize(src, dst, min_bytes=1):
    """把 src 落地成 dst（真实文件）。

    同盘优先用硬链接（不占额外空间、瞬间完成），失败则复制。
    返回 dst；src 不可读时抛 OSError。
    """
    import shutil

    if _readable(dst, min_bytes):
        return dst
    if not _readable(src):
        # 跟随一次符号链接再判断，兼容旧缓存
        real = os.path.realpath(src)
        if not _readable(real):
            raise OSError(f"缓存文件不可读：{src}")
        src = real

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    try:
        os.link(os.path.realpath(src), tmp)   # 同盘硬链接
    except OSError:
        shutil.copyfile(os.path.realpath(src), tmp)
    os.replace(tmp, dst)
    if not _readable(dst, min_bytes):
        raise OSError(f"落盘后仍不可读：{dst}")
    return dst


def ensure_vocab(on_log=None, cancel_event=None):
    """补齐 pip 包缺失的中文拼音词表，返回本地路径。

    pip 安装的 f5-tts 不带 data/<词表目录>/vocab.txt，
    这里按官方仓库下载一次到缓存目录，之后复用（带 jsdelivr 镜像）。
    """
    path = vocab_path()
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    urls = (
        VOCAB_URL,
        f"https://cdn.jsdelivr.net/gh/SWivid/F5-TTS@main/data/{VOCAB_DIR_NAME}/vocab.txt",
    )
    _download_file(urls, path, on_log=on_log, cancel_event=cancel_event,
                   name="vocab.txt")
    return path


def _hf_repo_cache(cache_dir, repo_id):
    """hub 里某个仓库的缓存目录：<cache>/models--org--name。"""
    return os.path.join(cache_dir, "models--" + repo_id.replace("/", "--"))


def _download_and_materialize(repo_id, filename, cache_dir, dst, min_bytes):
    """下载 → 落地成真实文件，缓存损坏时自动清空重下。"""
    from huggingface_hub import hf_hub_download

    last = None
    for attempt in (1, 2):
        try:
            src = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
            return materialize(src, dst, min_bytes=min_bytes)
        except OSError as e:
            last = e
            if attempt == 2:
                break
            # 旧版留下的符号链接缓存可能已经悬空/被截断，清掉重下一次
            _rmtree(_hf_repo_cache(cache_dir, repo_id))
    raise RuntimeError(
        f"模型下载后无法读取：{filename}（{repo_id}）\n"
        f"原因：{last}\n"
        f"请检查磁盘空间与网络后重试；也可以手动删除 {_hf_repo_cache(cache_dir, repo_id)}")


CKPT_SIZE = 1_348_435_761


def ensure_checkpoint(progress=None, on_log=None, on_progress=None,
                      cancel_event=None):
    """下载 F5TTS_v1_Base 权重（约 1.35GB），返回可用于 torch 加载的本地路径。

    优先直接 HTTP 下载（可取消、带进度、有国内镜像），失败时回退 huggingface_hub。
    progress / on_progress 都是 fn(已下载字节, 总字节)。
    """
    dst = os.path.join(models_dir(), "f5tts", CKPT_FILE)
    if _readable(dst, 100 * 1024 * 1024):
        return dst

    def report(done, total):
        for cb in (progress, on_progress):
            if cb:
                cb(done, total)

    error = None
    try:
        _download_file(_hf_urls(REPO_ID, CKPT_FILE), dst, on_log=on_log,
                       on_progress=report, cancel_event=cancel_event,
                       expected_size=CKPT_SIZE, name="F5-TTS 权重")
        return dst
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise
        error = exc
        if on_log:
            on_log(f"直连下载失败：{exc}")

    if not _hub_available():
        raise RuntimeError(f"F5-TTS 权重下载失败：{error}\n请检查网络后重试。")
    if on_log:
        on_log("改用 huggingface_hub 重试 …")
    path = _download_and_materialize(REPO_ID, CKPT_FILE,
                                     os.path.join(models_dir(), "hf"), dst,
                                     min_bytes=100 * 1024 * 1024)
    if progress is not None:
        try:
            size = os.path.getsize(path)
            progress(size, size)
        except Exception:
            pass
    return path


VOCODER_FILES = (("config.yaml", 100, 461),
                 ("pytorch_model.bin", 1024 * 1024, 54_365_991))


def ensure_vocoder(on_log=None, on_progress=None, cancel_event=None):
    """下载/复用 vocos 声码器，返回 (config_path, model_path)。

    同样落地到普通目录（models/vocos），避免符号链接导致的
    `OSError: [Errno 22] Invalid argument`。
    """
    cache = os.path.join(models_dir(), "hf")
    out_dir = os.path.join(models_dir(), "vocos")
    paths = []
    for filename, min_bytes, size in VOCODER_FILES:
        dst = os.path.join(out_dir, filename)
        if _readable(dst, min_bytes):
            paths.append(dst)
            continue
        try:
            _download_file(_hf_urls(VOCODER_REPO, filename), dst, on_log=on_log,
                           on_progress=on_progress, cancel_event=cancel_event,
                           expected_size=size, name=filename)
            if not _readable(dst, min_bytes):
                raise RuntimeError("下载完成但文件不完整")
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise
            if on_log:
                on_log(f"直连下载失败：{exc}")
            if not _hub_available():
                raise RuntimeError(f"vocos 声码器下载失败：{exc}\n请检查网络后重试。")
            dst = _download_and_materialize(VOCODER_REPO, filename, cache, dst, min_bytes)
        paths.append(dst)
    return paths[0], paths[1]


def ensure_all(progress=None):
    """一次准备好权重与词表，返回 (checkpoint_path, vocab_path)。"""
    ckpt = ensure_checkpoint(progress=progress)
    vocab = ensure_vocab()
    return ckpt, vocab


def ckpt_cached():
    """权重是否已在本地缓存（不触发下载），供自检判断能否做深度检查。"""
    # 优先看落地后的普通文件
    if _readable(os.path.join(models_dir(), "f5tts", CKPT_FILE), 100 * 1024 * 1024):
        return True
    from huggingface_hub import try_to_load_from_cache
    try:
        found = try_to_load_from_cache(REPO_ID, CKPT_FILE,
                                       cache_dir=os.path.join(models_dir(), "hf"))
    except Exception:
        return False
    return isinstance(found, str) and os.path.exists(found)

# ===================== 人声分离模型（与 openvoice-vc 相同的可选列表） =====================

DEMUCS_YAML = "models: ['955717e8']\n"

_MODEL_REPO = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
_VIP_REPO = "https://github.com/Anjok0109/ai_magic/releases/download/v5"
_CONFIG_RAW = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs"
_CONFIG_CDN = "https://cdn.jsdelivr.net/gh/TRvlvr/application_data@main/mdx_model_data/mdx_c_configs"


def _config_urls(name):
    return (f"{_CONFIG_RAW}/{name}", f"{_CONFIG_CDN}/{name}")


# key 同时用作下拉框数据、命令行参数与设置键；按质量从高到低排列
SEPARATION_MODELS = {
    "roformer": {
        "label": "Mel-Band RoFormer（最干净）",
        "short": "RoFormer",
        "kind": "audio-separator",
        "model_file": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        "quality": "★★★★★",
        "speed": "★☆☆☆☆",
        "desc": "分离质量最好：人声残留最低，背景里几乎听不到漏出的人声。"
                "CPU 上最慢（84 秒音频约 2 小时），有 NVIDIA 显卡会快很多。",
    },
    "mdx23c": {
        "label": "MDX23C（干净，均衡）",
        "short": "MDX23C",
        "kind": "audio-separator",
        "model_file": "MDX23C-8KFFT-InstVoc_HQ_2.ckpt",
        "quality": "★★★★☆",
        "speed": "★★☆☆☆",
        "desc": "比 Demucs 干净约 5 dB，适合大多数素材。由 ONNX Runtime 在 CPU 上"
                "推理，长音频较慢；对白、访谈类素材很稳。",
    },
    "uvrft": {
        "label": "UVR-MDX-NET-Voc_FT（轻量）",
        "short": "UVR-FT",
        "kind": "audio-separator",
        "model_file": "UVR-MDX-NET-Voc_FT.onnx",
        "quality": "★★★☆☆",
        "speed": "★★★☆☆",
        "desc": "体积最小的深度分离模型（约 64 MB），质量介于 MDX23C 与 Demucs 之间，"
                "CPU 上也能接受；适合先快速预览。",
    },
    "demucs": {
        "label": "Demucs（最快）",
        "short": "Demucs",
        "kind": "demucs",
        "model_file": "htdemucs",
        "quality": "★★☆☆☆",
        "speed": "★★★★★",
        "desc": "htdemucs 混合 Transformer，速度最快，CPU 也能跑；"
                "水流、风声等宽带环境声容易漏进人声。",
    },
}

DEFAULT_SEPARATION_MODEL = "mdx23c"


def _sep_files(key):
    info = SEPARATION_MODELS[key]
    if key == "roformer":
        ckpt = info["model_file"]
        yaml = ckpt.replace(".ckpt", ".yaml")
        return (
            {"name": ckpt, "urls": (f"{_MODEL_REPO}/{ckpt}",),
             "size": 1007816988,
             "sha256": "21b9d0958e35b8ebfbe2afe69bbd5444e5ffe2f5d80ae0d583b833d2f3c0d139"},
            {"name": yaml, "urls": _config_urls(yaml), "size": 854,
             "sha256": "d9b083b48dfdd0bd10f8a29a9c18777b0419496d938827f48a1db31bf0193aa3"},
        )
    if key == "mdx23c":
        ckpt = info["model_file"]
        yaml = "model_2_stem_full_band_8k.yaml"
        return (
            {"name": ckpt, "urls": (f"{_VIP_REPO}/{ckpt}",),
             "size": 448093770,
             "sha256": "7d960d8e40a458120412c1bd807e013d2dbca7b959cc9da2bbcb0eb203d1daea"},
            {"name": yaml, "urls": _config_urls(yaml), "size": 389,
             "sha256": "451765e869b78dcb9ca9188a74da31f581b7254ff0e8b532aa76b974148de947"},
        )
    if key == "uvrft":
        onnx = info["model_file"]
        return (
            {"name": onnx, "urls": (f"{_MODEL_REPO}/{onnx}",), "size": 66762490,
             "sha256": "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"},
        )
    return (
        {"name": "955717e8-8726e21a.th",
         "urls": ("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",),
         "size": 84141911, "sha256": None},
        {"name": "htdemucs.yaml", "content": DEMUCS_YAML, "size": len(DEMUCS_YAML)},
    )


def models_root():
    return models_dir()


def audio_separator_dir():
    path = os.path.join(models_dir(), "audio-separator")
    os.makedirs(path, exist_ok=True)
    return path


def demucs_repo_dir():
    path = os.path.join(models_dir(), "demucs")
    os.makedirs(path, exist_ok=True)
    return path


def sep_model_dir(key):
    return demucs_repo_dir() if key == "demucs" else audio_separator_dir()


def sep_model_paths(key):
    return tuple(os.path.join(sep_model_dir(key), f["name"]) for f in _sep_files(key))


def _sep_file_ok(file_info, path):
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    expected = file_info.get("size") or 0
    if expected and size < expected * 0.98:
        return False
    return size > 0


def sep_model_missing(key):
    return [f for f in _sep_files(key)
            if not _sep_file_ok(f, os.path.join(sep_model_dir(key), f["name"]))]


def sep_model_installed(key):
    return not sep_model_missing(key)


def sep_model_size(key):
    total = 0
    for path in sep_model_paths(key):
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return total


def ensure_separation_model(key, on_log=None, on_progress=None, cancel_event=None):
    """下载所选分离模型；只下缺失文件，可取消，带字节进度。"""
    if key not in SEPARATION_MODELS:
        raise KeyError(f"未知的分离模型：{key}")
    missing = sep_model_missing(key)
    if not missing:
        return key

    def log(text):
        if on_log:
            on_log(text)

    total = sum(item.get("size") or 0 for item in missing)
    done = [0]
    log(f"准备下载分离模型：{SEPARATION_MODELS[key]['short']}（{len(missing)} 个文件）")
    for item in missing:
        dest = os.path.join(sep_model_dir(key), item["name"])
        if "content" in item:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(item["content"])
            log(f"已写入 {item['name']}")
            done[0] += item.get("size") or 0
            if on_progress and total:
                on_progress(min(done[0], total), total)
            continue
        base = done[0]

        def report(chunk_done, _total, base=base):
            if on_progress and total:
                on_progress(min(total, base + chunk_done), total)

        _download_file(item["urls"], dest, on_log=on_log, on_progress=report,
                       cancel_event=cancel_event,
                       expected_size=item.get("size") or 0,
                       sha256=item.get("sha256"), name=item["name"])
        done[0] += os.path.getsize(dest)
    if on_progress and total == 0:
        on_progress(1, 1)
    return key


def delete_separation_model(key):
    removed = 0
    for path in sep_model_paths(key):
        try:
            if os.path.isfile(path):
                os.remove(path)
                removed += 1
        except OSError:
            pass
    return removed


def get_separation_info(key):
    if key not in SEPARATION_MODELS:
        key = DEFAULT_SEPARATION_MODEL
    info = dict(SEPARATION_MODELS[key])
    info["id"] = key
    return info


def separation_model_keys():
    """分离模型 key，按质量从高到低。"""
    return tuple(SEPARATION_MODELS)


# ===================== 统一模型目录（模型管理页使用） =====================

def _entry(entry_id, group, name, desc, files, **extra):
    item = {"id": entry_id, "group": group, "name": name, "desc": desc,
            "files": tuple(files), "required": False}
    item.update(extra)
    return item


def _rel(*parts):
    return os.path.join(*parts)


def _whisper_entry_files(model_size):
    total = WHISPER_SIZES.get(model_size, 0)
    model_bytes = max(total - 2_700_000, 1)
    return (
        {"name": "model.bin", "rel": _rel("whisper-" + model_size, "model.bin"),
         "size": model_bytes, "min_bytes": WHISPER_MIN_BYTES},
        {"name": "config.json", "rel": _rel("whisper-" + model_size, "config.json"),
         "size": 2370, "min_bytes": 100},
        {"name": "tokenizer.json", "rel": _rel("whisper-" + model_size, "tokenizer.json"),
         "size": 2203239, "min_bytes": 1000},
        {"name": "vocabulary.txt", "rel": _rel("whisper-" + model_size, "vocabulary.txt"),
         "size": 459861, "min_bytes": 1000},
    )


def _sep_entry_files(key):
    folder = "demucs" if key == "demucs" else "audio-separator"
    return tuple({"name": f["name"], "rel": _rel(folder, f["name"]),
                  "size": f.get("size") or 0, "min_bytes": 1}
                 for f in _sep_files(key))


MODEL_CATALOG = (
    _entry(
        "f5tts", "edit", "F5-TTS 主权重（F5TTS_v1_Base）",
        "语音编辑核心权重（约 1.35 GB）。没有它无法修复发音。",
        ({"name": "F5TTS_v1_Base/model_1250000.safetensors",
          "rel": _rel("f5tts", "F5TTS_v1_Base", "model_1250000.safetensors"),
          "size": CKPT_SIZE, "min_bytes": 100 * 1024 * 1024},),
        required=True, expected=CKPT_SIZE,
    ),
    _entry(
        "vocos", "edit", "vocos 声码器",
        "把梅尔谱还原成波形（约 52 MB），F5-TTS 必需。",
        ({"name": "config.yaml", "rel": _rel("vocos", "config.yaml"),
          "size": 461, "min_bytes": 100},
         {"name": "pytorch_model.bin", "rel": _rel("vocos", "pytorch_model.bin"),
          "size": 54365991, "min_bytes": 1024 * 1024}),
        required=True, expected=54366452,
    ),
    _entry(
        "vocab", "edit", "中文拼音词表",
        "F5-TTS 的拼音词表（约 14 KB），pip 包里不带，单独下载。",
        ({"name": "vocab.txt",
          "rel": _rel("data", VOCAB_DIR_NAME, "vocab.txt"),
          "size": 13800, "min_bytes": 1000},),
        required=True, expected=13800,
    ),
    _entry(
        "whisper-small", "asr", "Whisper small（转写，快）",
        "转写准确度够用、速度快（约 464 MB），推荐大多数场景。",
        _whisper_entry_files("small"),
        expected=WHISPER_SIZES["small"], model_size="small",
    ),
    _entry(
        "whisper-medium", "asr", "Whisper medium（转写，更准）",
        "转写更准确，占用约 1.46 GB 磁盘，建议 16 GB 内存。",
        _whisper_entry_files("medium"),
        expected=WHISPER_SIZES["medium"], model_size="medium",
    ),
) + tuple(
    _entry(
        key, "separation", info["label"], info["desc"], _sep_entry_files(key),
        quality=info["quality"], speed=info["speed"], model_key=key,
        expected=sum(f.get("size") or 0 for f in _sep_files(key)),
    )
    for key, info in SEPARATION_MODELS.items()
)

CATALOG_BY_ID = {item["id"]: item for item in MODEL_CATALOG}


def entry_for_model(key):
    return CATALOG_BY_ID.get(key, CATALOG_BY_ID[DEFAULT_SEPARATION_MODEL])


def entry_path(entry, file_info):
    return os.path.join(models_dir(), file_info["rel"])


def entry_paths(entry):
    return tuple(entry_path(entry, item) for item in entry["files"])


def entry_dir(entry):
    if entry["group"] == "separation":
        return sep_model_dir(entry["model_key"])
    if entry.get("model_size"):
        return whisper_dir(entry["model_size"])
    return os.path.dirname(entry_paths(entry)[0])


def _dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def entry_installed(entry):
    if entry["group"] == "separation":
        return sep_model_installed(entry["model_key"])
    if entry.get("model_size"):
        return _whisper_files_ok(whisper_dir(entry["model_size"]))
    return all(_readable(entry_path(entry, item), item.get("min_bytes", 1))
               for item in entry["files"])


def entry_missing(entry):
    if entry["group"] == "separation":
        return [f["name"] for f in sep_model_missing(entry["model_key"])]
    if entry.get("model_size"):
        ok = _whisper_files_ok(whisper_dir(entry["model_size"]))
        return [] if ok else ["model.bin 等文件"]
    return [item["name"] for item in entry["files"]
            if not _readable(entry_path(entry, item), item.get("min_bytes", 1))]


def entry_size(entry):
    if entry["group"] == "separation":
        return sep_model_size(entry["model_key"])
    if entry.get("model_size"):
        return _dir_size(whisper_dir(entry["model_size"]))
    total = 0
    for path in entry_paths(entry):
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return total


def entry_expected_size(entry):
    return entry.get("expected") or sum(item.get("size") or 0 for item in entry["files"])


def total_size():
    return _dir_size(models_dir())


def ensure_entry(entry_id, on_log=None, on_progress=None, cancel_event=None):
    """确保模型条目完整；只下载缺失部分。on_progress(已下载字节, 总字节)。"""
    entry = CATALOG_BY_ID.get(entry_id)
    if entry is None:
        raise KeyError(f"未知模型：{entry_id}")
    if entry_installed(entry):
        if on_progress:
            on_progress(1, 1)
        return entry

    def log(text):
        if on_log:
            on_log(text)

    if entry["group"] == "separation":
        ensure_separation_model(entry["model_key"], on_log=log,
                                on_progress=on_progress, cancel_event=cancel_event)
        return entry

    if entry_id == "f5tts":
        ensure_checkpoint(on_log=log, on_progress=on_progress, cancel_event=cancel_event)
    elif entry_id == "vocos":
        ensure_vocoder(on_log=log, on_progress=on_progress, cancel_event=cancel_event)
    elif entry_id == "vocab":
        ensure_vocab(on_log=log, cancel_event=cancel_event)
    elif entry.get("model_size"):
        ensure_whisper(entry["model_size"], on_log=log, on_progress=on_progress,
                       cancel_event=cancel_event)
    if on_progress:
        on_progress(1, 1)
    return entry


def delete_entry(entry):
    """删除该条目的文件，并清理空目录；不影响其它模型。"""
    if entry["group"] == "separation":
        return delete_separation_model(entry["model_key"])
    if entry.get("model_size"):
        size = entry["model_size"]
        purge_whisper(size)
        repo = WHISPER_REPOS.get(size)
        if repo:
            _rmtree(_hf_repo_cache(os.path.join(models_dir(), "whisper"), repo))
            _rmtree(_hf_repo_cache(os.path.join(models_dir(), "hf"), repo))
        return 1
    removed = 0
    for path in entry_paths(entry):
        try:
            if os.path.isfile(path):
                os.remove(path)
                removed += 1
        except OSError:
            pass
    if entry["id"] == "f5tts":
        _rmtree(_hf_repo_cache(os.path.join(models_dir(), "hf"), REPO_ID))
    elif entry["id"] == "vocos":
        _rmtree(_hf_repo_cache(os.path.join(models_dir(), "hf"), VOCODER_REPO))
    return removed


# ===================== 更改模型目录（迁移已有模型，失败回滚） =====================

def _normalized(path):
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def _is_within(child, parent):
    try:
        return os.path.commonpath([_normalized(child), _normalized(parent)]) \
            == _normalized(parent)
    except ValueError:
        return False


def _has_entries(path):
    try:
        return bool(os.listdir(path))
    except OSError:
        return False


def _remove_partial(path):
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _rollback_moves(moved, log):
    for src, dst in reversed(moved):
        try:
            if os.path.exists(dst) and not os.path.exists(src):
                os.makedirs(os.path.dirname(src), exist_ok=True)
                shutil.move(dst, src)
        except OSError:
            log(f"回滚失败：{dst}")


def set_models_root(new_root, on_log=None, on_progress=None, cancel_event=None):
    """切换模型根目录，并把已有模型迁移过去；失败时回滚。"""
    from . import paths

    def log(text):
        if on_log:
            on_log(str(text))

    def progress(pct, text):
        if on_progress:
            on_progress(int(pct), str(text))

    old = os.path.abspath(models_root())
    new = os.path.abspath(os.path.expanduser(str(new_root)))
    if _normalized(old) == _normalized(new):
        return new
    if _is_within(new, old) or _is_within(old, new):
        raise RuntimeError("新目录不能位于当前模型目录内部，也不能包含当前模型目录。")
    if os.path.isfile(new):
        raise RuntimeError("目标路径是一个文件，请选择文件夹。")

    old_has = os.path.isdir(old) and _has_entries(old)
    if old_has and os.path.isdir(new) and _has_entries(new):
        raise RuntimeError("目标目录不是空目录，请选择一个空文件夹。")

    os.makedirs(new, exist_ok=True)
    moved = []
    if old_has:
        items = sorted(os.listdir(old))
        total = max(len(items), 1)
        try:
            for index, name in enumerate(items, 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("已取消")
                src = os.path.join(old, name)
                dst = os.path.join(new, name)
                log(f"迁移 {name} …")
                try:
                    shutil.move(src, dst)
                except Exception:
                    if os.path.exists(src):
                        _remove_partial(dst)
                    raise
                moved.append((src, dst))
                progress(int(index * 100 / total), f"已迁移 {index}/{total}")
        except Exception:
            log("迁移失败，正在回滚到原目录…")
            _rollback_moves(moved, log)
            raise
        try:
            os.rmdir(old)
        except OSError:
            pass
    else:
        progress(100, "没有需要迁移的模型")

    try:
        paths.set_setting("models_dir", new)
    except Exception:
        log("保存设置失败，正在回滚到原目录…")
        _rollback_moves(moved, log)
        raise
    os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = os.path.join(new, "audio-separator")
    log(f"模型目录已切换到：{new}")
    return new
