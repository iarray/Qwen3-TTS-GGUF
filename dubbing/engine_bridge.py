"""引擎对接层：替代原 C# 项目的 GptSoVitsClient HTTP 调用，直接本地调用 TTSEngine 配音。

核心职责：
  1. 进程内加载一次 TTSEngine（常驻），所有配音复用
  2. 音色锚点缓存（参考音频 + 参考文本 -> TTSResult），命中时零成本
  3. 逐条字幕：set_voice(锚点) -> clone(text) -> 返回 TTSResult（含 audio numpy）
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from . import app_paths

logger = logging.getLogger(__name__)

# ── Vulkan 性能关键开关（必须在 ggml-vulkan.dll 加载前设置）────────────────
# 实测：GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM 未设置时，predictor 每次读 logits
# 要走 ~9ms 的慢路径（RTF 1.97）；显式设为 "0" 走 host-visible 快路径，
# logits 读取降到 ~0.5ms，RTF 回到 0.47（约 4× 提速）。
# 注意：设为 "1" 才是负优化（此前踩过坑）；这里必须显式 "0"，不能 leave unset。
os.environ.setdefault("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "0")

# 音色缓存（与 ServerApi.py 的 VOICE_CACHE 同思路）
_VOICE_CACHE: "OrderedDict[Tuple[str, float, str], object]" = OrderedDict()
_VOICE_CACHE_MAX = 16

# ── 引擎池（多实例并发）───────────────────────────────────────────────
# 每个槽位持有独立的 TTSEngine（自己的 llama 上下文与 ONNX 会话）与独立音色缓存；
# 不同槽位可真正并行推理，同一槽位由 slot.lock 串行。槽位数由设置「并发引擎数」控制，
# 首个任务只用 0 号槽位，出现并发需求时按需懒加载更多槽位（避免无谓占用显存）。
_DEFAULT_POOL_SIZE = 2
_MAX_POOL_SIZE = 4


class EngineSlot:
    """引擎池中的一个槽位。"""

    def __init__(self, index: int):
        self.index = index
        self.engine = None
        self.spec: Optional[tuple] = None
        self.busy = False
        self.voice_cache: "OrderedDict[Tuple[str, float, str], object]" = OrderedDict()
        self.lock = threading.RLock()
        self.last_used = 0


_pool_cond = threading.Condition(threading.RLock())
_slots: list = []
_pool_spec: Optional[tuple] = None
_pool_size: int = _DEFAULT_POOL_SIZE
_load_lock = threading.Lock()
_round_robin = 0

# Talker 量化默认优先级：保持 q5_k 为默认，用户放入 q8_0 等其他量化后可在设置里下拉切换
DEFAULT_TALKER_GGUF = "qwen3_tts_talker.q5_k.gguf"
_TALKER_PATTERN = "qwen3_tts_talker.*.gguf"


def discover_talker_files(model_dir: str) -> list:
    """扫描模型目录下可用的 talker GGUF 文件名（按 q5_k / q8_0 / 其他排序）。"""
    try:
        d = Path(model_dir)
        if not d.is_absolute():
            d = app_paths.BASE_DIR / d
        names = [p.name for p in d.glob(_TALKER_PATTERN) if p.is_file()]
    except Exception:
        names = []

    def _order(name: str):
        low = name.lower()
        if low == DEFAULT_TALKER_GGUF.lower():
            return (0, name)
        if "q8_0" in low:
            return (1, name)
        return (2, name)

    names.sort(key=_order)
    if not names:
        return [DEFAULT_TALKER_GGUF]
    return names


def resolve_talker_gguf(model_dir: str, preferred: Optional[str] = None) -> str:
    """返回实际使用的 talker GGUF 文件名；首选配置值，不存在则回退默认/首个可用文件。"""
    available = discover_talker_files(model_dir)
    want = str(preferred or "").strip()
    if want:
        p = Path(want)
        if p.is_absolute() and p.exists():
            return str(p)
        if want in available:
            return want
    if DEFAULT_TALKER_GGUF in available:
        return DEFAULT_TALKER_GGUF
    return available[0]


# ── 参考音频规范化（修复「超长/高采样率参考音频」合成崩溃）────────────────
# 实测：44.1k 立体声参考音频首次重采样约 18 秒；超过 8 秒的参考音频（如
# 9.47 秒 = 119 个 codec 帧）会超过引擎上下文长度，在合成时触发 ntdll 堆
# 损坏崩溃（0xc0000374，退出码 127）；8 秒及以内正常、6 秒稳定。
# 首次使用某参考音频时规范化为 24k 单声道并限制在前 8 秒，缓存到
# record/voice_cache；已经是 24k 单声道且不超长的文件直接使用，不做复制。
_REF_TARGET_SR = 24000
_REF_MAX_SECONDS = 8.0
_VOICE_CACHE_DIR = app_paths.RECORD_DIR / "voice_cache"

# 解码子进程记录（崩溃残留清理）
_WORKERS_FILE = app_paths.RECORD_DIR / "decoder_workers.json"
_SELF_IMAGE_NAMES = {"python.exe", "pythonw.exe",
                     os.path.basename(sys.executable).lower()}
_workers_atexit_registered = False


def _process_image(pid: int) -> str:
    """返回进程可执行文件的完整路径；进程不存在/无权限返回空串（仅 Windows）"""
    if os.name != "nt" or pid <= 0:
        return ""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buf))
            if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return buf.value
            return ""
        finally:
            k32.CloseHandle(h)
    except Exception:
        return ""


def _terminate_pid(pid: int) -> bool:
    """强制终止进程（仅 Windows）"""
    if os.name != "nt" or pid <= 0:
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x0001, False, int(pid))  # PROCESS_TERMINATE
        if not h:
            return False
        try:
            return bool(k32.TerminateProcess(h, 1))
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def _is_self_process(image_path: str) -> bool:
    if not image_path:
        return False
    return os.path.basename(image_path).lower() in _SELF_IMAGE_NAMES


def cleanup_stale_workers() -> int:
    """清理上次崩溃残留的解码/播放子进程，返回清理数量。

    只有记录的「主进程已不存在」时才清理，避免误杀另一个正在运行的实例；
    正常退出时会删掉记录文件。
    """
    try:
        data = json.loads(_WORKERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return 0
    try:
        main_pid = int(data.get("main") or 0)
        workers = [int(x) for x in (data.get("workers") or [])]
    except Exception:
        return 0
    if main_pid and _is_self_process(_process_image(main_pid)):
        return 0  # 主进程还活着：不是崩溃残留
    killed = 0
    my_pid = os.getpid()
    for pid in workers:
        if pid == my_pid:
            continue
        if not _is_self_process(_process_image(pid)):
            continue
        if _terminate_pid(pid):
            killed += 1
    try:
        _WORKERS_FILE.unlink()
    except Exception:
        pass
    if killed:
        logger.warning(f"[Bridge] 已清理上次崩溃残留的解码子进程 {killed} 个")
    return killed


def _clear_workers_file() -> None:
    try:
        _WORKERS_FILE.unlink()
    except Exception:
        pass


def _record_workers() -> None:
    """记录引擎池中各引擎的解码/播放子进程 PID，供崩溃后下次启动清理"""
    global _workers_atexit_registered
    try:
        with _pool_cond:
            engines = [st.engine for st in _slots if st.engine is not None]
        pids = []
        for eng in engines:
            dec = getattr(eng, "decoder", None)
            for attr in ("decoder_proc", "play_proc"):
                pid = getattr(getattr(dec, attr, None), "pid", None)
                if pid:
                    p = int(pid)
                    if p not in pids:
                        pids.append(p)
        if not pids:
            _clear_workers_file()
            return
        _WORKERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _WORKERS_FILE.write_text(
            json.dumps({"main": os.getpid(), "workers": pids}), encoding="utf-8")
        if not _workers_atexit_registered:
            atexit.register(_clear_workers_file)
            _workers_atexit_registered = True
    except Exception as e:
        logger.warning(f"[Bridge] 记录解码子进程失败：{e}")


def _ffmpeg_normalize(src: Path, dst: Path) -> bool:
    """用 ffmpeg 把任意格式参考音频转为 24k 单声道、最多 8 秒的 wav"""
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    try:
        r = subprocess.run(
            [ff, "-y", "-v", "error", "-i", str(src),
             "-t", f"{_REF_MAX_SECONDS:.3f}", "-ac", "1", "-ar", str(_REF_TARGET_SR),
             str(dst)],
            capture_output=True, timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW
            if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
        return r.returncode == 0 and dst.exists() and dst.stat().st_size > 44
    except Exception as e:
        logger.warning(f"[Bridge] ffmpeg 规范化参考音频失败：{e}")
        return False


def _normalize_ref_audio(path: str,
                         on_log: Optional[Callable[[str], None]] = None) -> str:
    """规范化参考音频为 24k 单声道、最多 8 秒，返回实际使用路径。

    - 已是 24k 单声道且 <= 8s：直接返回原路径（不复制、不缓存）
    - 否则写入 record/voice_cache 缓存并返回缓存路径，同时通过 on_log 提示
      （截断时提醒同步修改参考文本）
    - 读取失败：回退原路径（保持旧行为）
    """
    p = Path(path)
    if not p.exists():
        return path
    try:
        import soundfile as sf
        info = None
        dur = 0.0
        try:
            info = sf.info(str(p))
            dur = info.frames / float(info.samplerate) if info.samplerate else 0.0
            if (info.samplerate == _REF_TARGET_SR and info.channels == 1
                    and dur <= _REF_MAX_SECONDS + 1e-6):
                return path
        except Exception:
            info = None

        st = p.stat()
        key = hashlib.md5(str(p.resolve()).encode("utf-8")).hexdigest()[:12]
        cache = _VOICE_CACHE_DIR / f"{key}_{st.st_mtime_ns}_{st.st_size}.wav"
        if not cache.exists():
            _VOICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp.wav")
            ok = False
            if info is not None:
                try:
                    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
                    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
                    if sr != _REF_TARGET_SR and sr > 0:
                        from scipy.signal import resample_poly
                        g = math.gcd(int(sr), _REF_TARGET_SR)
                        mono = resample_poly(
                            mono, _REF_TARGET_SR // g, int(sr) // g).astype("float32")
                    max_frames = int(_REF_MAX_SECONDS * _REF_TARGET_SR)
                    if len(mono) > max_frames:
                        mono = mono[:max_frames]
                    sf.write(str(tmp), mono, _REF_TARGET_SR, subtype="PCM_16")
                    ok = tmp.exists()
                except Exception as e:
                    logger.warning(f"[Bridge] soundfile 规范化失败：{e}")
            if not ok:
                ok = _ffmpeg_normalize(p, tmp)
            if not ok:
                return path
            try:
                tmp.replace(cache)
            except Exception:
                return str(tmp)

        notes = []
        if info is None:
            notes.append(f"已转为 {_REF_TARGET_SR // 1000}k 单声道并限制在前 "
                         f"{_REF_MAX_SECONDS:.0f} 秒")
        else:
            if info.samplerate != _REF_TARGET_SR or info.channels != 1:
                notes.append(f"已由 {info.samplerate}Hz/{info.channels} 声道转为 "
                             f"{_REF_TARGET_SR // 1000}k 单声道")
            if dur > _REF_MAX_SECONDS + 1e-6:
                notes.append(f"原长 {dur:.2f}s 超过 {_REF_MAX_SECONDS:.0f}s 安全上限，"
                             f"已截取前 {_REF_MAX_SECONDS:.0f} 秒，请同步修改参考文本为对应内容")
        if notes and on_log:
            on_log(f"参考音频「{p.name}」{'；'.join(notes)}（已缓存）")
        return str(cache)
    except Exception as e:
        logger.warning(f"[Bridge] 参考音频规范化失败，回退原文件：{e}")
        return path



def _normalize_spec(model_dir: Optional[str] = None,
                    onnx_provider: Optional[str] = None,
                    predictor_use_gpu: Optional[bool] = None,
                    talker_gguf: Optional[str] = None) -> tuple:
    """构造/补全引擎规格 (model_dir, onnx_provider, predictor_use_gpu, talker)。"""
    with _pool_cond:
        cur = _pool_spec
    md = str(model_dir or (cur[0] if cur else "model-base"))
    onnx = str(onnx_provider or (cur[1] if cur else "DML"))
    pgpu = bool(cur[2]) if (predictor_use_gpu is None and cur) else (
        True if predictor_use_gpu is None else bool(predictor_use_gpu))
    tk = (cur[3] if cur else None) if talker_gguf is None else (talker_gguf or None)
    talker = resolve_talker_gguf(md, tk)
    return (md, onnx, pgpu, talker)


def configure_pool(size: Optional[int] = None,
                   model_dir: Optional[str] = None,
                   onnx_provider: Optional[str] = None,
                   predictor_use_gpu: Optional[bool] = None,
                   talker_gguf: Optional[str] = None) -> dict:
    """配置引擎池（槽位数 / 模型规格）。

    - 规格变化时不打断正在运行的槽位：空闲槽位在下次使用前重建，运行中的槽位
      等当前任务结束归还时自动退役，新任务按新规格加载。
    - 池缩容时回收空闲的多余槽位。
    """
    global _pool_size, _pool_spec
    spec = _normalize_spec(model_dir, onnx_provider, predictor_use_gpu, talker_gguf)
    with _pool_cond:
        if size is not None:
            _pool_size = max(1, min(_MAX_POOL_SIZE, int(size)))
        changed = (_pool_spec is not None and _pool_spec != spec)
        _pool_spec = spec
        drop = []
        while len(_slots) > _pool_size:
            pick = None
            for i in range(len(_slots) - 1, -1, -1):
                if not _slots[i].busy:
                    pick = i
                    break
            if pick is None:
                break
            drop.append(_slots.pop(pick))
        _pool_cond.notify_all()
    for st in drop:
        _shutdown_slot(st)
    if changed:
        logger.info(f"[Bridge] 引擎池规格变更：{spec}（并发槽位 {_pool_size}）")
    return pool_status()


def pool_status() -> dict:
    """引擎池状态：{size, loaded, busy, slots, spec}"""
    with _pool_cond:
        size = _pool_size
        loaded = sum(1 for st in _slots if st.engine is not None
                     and getattr(st.engine, "ready", False))
        busy = sum(1 for st in _slots if st.busy)
        spec = _pool_spec
        nslots = len(_slots)
    return {"size": size, "loaded": loaded, "busy": busy,
            "slots": nslots, "spec": spec}


def _ensure_slot_loaded(slot: EngineSlot, spec: tuple):
    """在 slot.lock 保护下加载/复用该槽位的引擎（全局串行加载，避免同时抢占显存）。"""
    if (slot.engine is not None and slot.spec == spec
            and getattr(slot.engine, "ready", False)):
        return slot.engine
    if slot.engine is not None:
        try:
            slot.engine.shutdown()
        except Exception:
            pass
        slot.engine = None
        slot.spec = None
        slot.voice_cache.clear()
    model_dir, onnx_provider, predictor_use_gpu, talker = spec
    with _load_lock:
        if (slot.engine is not None and slot.spec == spec
                and getattr(slot.engine, "ready", False)):
            return slot.engine
        cleanup_stale_workers()
        from qwen3_tts_gguf.inference.engine import TTSEngine
        logger.info(f"[Bridge] 引擎池加载 {slot.index + 1} 号槽位: model_dir={model_dir}, "
                    f"talker={talker}, onnx={onnx_provider}")
        engine = TTSEngine(
            model_dir=model_dir,
            onnx_provider=onnx_provider,
            llm_use_gpu=True,
            verbose=False,
            subprocess_decoder=False,
            predictor_use_gpu=predictor_use_gpu,
            talker_gguf=talker,
        )
        if not engine:
            raise RuntimeError("引擎加载失败，请检查模型目录")
        slot.engine = engine
        slot.spec = spec
        slot.voice_cache.clear()
        _record_workers()
        return engine


def _shutdown_slot(slot: EngineSlot) -> None:
    with slot.lock:
        try:
            if slot.engine is not None:
                slot.engine.shutdown()
        except Exception:
            pass
        slot.engine = None
        slot.spec = None
        slot.voice_cache.clear()
    _record_workers()


def _checkout_slot(spec: tuple) -> EngineSlot:
    """取一个空闲槽位：优先复用已加载且规格匹配的热槽位；不足则懒创建；
    达到并发上限且全忙时等待。"""
    global _round_robin
    with _pool_cond:
        while True:
            n = len(_slots)
            order = [(i + _round_robin) % n for i in range(n)] if n else []
            warm = [i for i in order
                    if not _slots[i].busy and _slots[i].engine is not None
                    and _slots[i].spec == spec
                    and getattr(_slots[i].engine, "ready", False)]
            if warm:
                slot = _slots[warm[0]]
                slot.busy = True
                _round_robin += 1
                slot.last_used = _round_robin
                return slot
            if len(_slots) < _pool_size:
                slot = EngineSlot(len(_slots))
                slot.busy = True
                _slots.append(slot)
                _round_robin += 1
                slot.last_used = _round_robin
                return slot
            free = [i for i in order if not _slots[i].busy]
            if free:
                slot = _slots[free[0]]
                slot.busy = True
                _round_robin += 1
                slot.last_used = _round_robin
                return slot
            _pool_cond.wait(timeout=0.2)


def _checkin_slot(slot: EngineSlot) -> None:
    retire = False
    with _pool_cond:
        slot.busy = False
        if slot not in _slots or _pool_spec is None or slot.spec != _pool_spec:
            if slot in _slots:
                _slots.remove(slot)
            retire = True
        _pool_cond.notify_all()
    if retire:
        _shutdown_slot(slot)


@contextmanager
def engine_slot(model_dir: Optional[str] = None,
                onnx_provider: Optional[str] = None,
                predictor_use_gpu: Optional[bool] = None,
                talker_gguf: Optional[str] = None):
    """独占借用一个引擎槽位：`with engine_slot() as (slot, engine): ...`。"""
    global _pool_spec
    spec = _normalize_spec(model_dir, onnx_provider, predictor_use_gpu, talker_gguf)
    with _pool_cond:
        if _pool_spec != spec:
            _pool_spec = spec
    slot = _checkout_slot(spec)
    try:
        with slot.lock:
            engine = _ensure_slot_loaded(slot, spec)
            yield slot, engine
    finally:
        _checkin_slot(slot)


def preload_engines(count: Optional[int] = None) -> int:
    """预加载引擎槽位（阻塞；供「加载模型」与配音启动预热用），返回已就绪槽位数。"""
    spec = _normalize_spec()
    n = _pool_size if count is None else max(1, min(int(count), _pool_size))
    with _pool_cond:
        while len(_slots) < n:
            _slots.append(EngineSlot(len(_slots)))
        targets = list(_slots[:n])
    loaded = 0
    for slot in targets:
        with _pool_cond:
            while slot.busy and slot in _slots:
                _pool_cond.wait(0.1)
            if slot not in _slots:
                continue
        with slot.lock:
            if slot not in _slots:
                continue
            _ensure_slot_loaded(slot, spec)
            loaded += 1
    return loaded


def get_engine(model_dir: Optional[str] = None,
               onnx_provider: str = "DML",
               predictor_use_gpu: bool = True,
               talker_gguf: Optional[str] = None):
    """兼容旧接口：返回 0 号槽位的引擎。
    - 显式传 model_dir：按该规格配置引擎池并确保 0 号槽位加载好；
    - 不传：沿用当前池规格。新代码请改用 engine_slot()/synthesize()。"""
    if model_dir is not None:
        configure_pool(model_dir=model_dir, onnx_provider=onnx_provider,
                       predictor_use_gpu=predictor_use_gpu, talker_gguf=talker_gguf)
    spec = _normalize_spec()
    with _pool_cond:
        if not _slots:
            _slots.append(EngineSlot(0))
        slot = _slots[0]
    with slot.lock:
        return _ensure_slot_loaded(slot, spec)


def is_loaded() -> bool:
    """引擎池中是否已有就绪的引擎实例。"""
    return pool_status()["loaded"] > 0


def shutdown_engine() -> None:
    """卸载全部引擎并释放显存。"""
    global _pool_spec
    with _pool_cond:
        slots = list(_slots)
        _slots.clear()
        _pool_spec = None
        deadline = time.time() + 8.0
        while any(st.busy for st in slots) and time.time() < deadline:
            _pool_cond.wait(0.1)
    for st in slots:
        _shutdown_slot(st)
    _clear_workers_file()


def current_talker() -> Optional[str]:
    """当前已加载引擎使用的 talker GGUF 文件名（未加载返回 None）"""
    st = pool_status()
    spec = st.get("spec")
    return spec[3] if (st["loaded"] > 0 and spec) else None


def _get_voice_on(slot: EngineSlot, engine, ref_audio_path: str, prompt_text: str,
                  on_log: Optional[Callable[[str], None]] = None):
    """在指定槽位上取出（或构建）音色锚点（调用方需持有 slot 独占权）。"""
    use_path = _normalize_ref_audio(ref_audio_path, on_log=on_log)
    try:
        mtime = os.path.getmtime(use_path)
    except OSError:
        return None
    key = (os.path.abspath(use_path), mtime, prompt_text or "")
    hit = slot.voice_cache.get(key)
    if hit is not None:
        slot.voice_cache.move_to_end(key)
        return hit
    tmp = engine.create_stream()
    if tmp is None:
        return None
    try:
        res = tmp.set_voice(use_path, prompt_text)
    finally:
        tmp.shutdown()
    if not res:
        return None
    slot.voice_cache[key] = res
    while len(slot.voice_cache) > _VOICE_CACHE_MAX:
        slot.voice_cache.popitem(last=False)
    return res


def get_voice(ref_audio_path: str, prompt_text: str,
              on_log: Optional[Callable[[str], None]] = None):
    """兼容旧接口：临时借用一个槽位构建/读取音色锚点。"""
    with engine_slot() as (slot, engine):
        return _get_voice_on(slot, engine, ref_audio_path, prompt_text, on_log=on_log)


# 引擎的 max_steps 上限（TTSConfig.max_steps=300），生成到这个帧数说明没采到 EOS
_MAX_FRAMES = 300
# 卡死重试时的温度偏移序列（用户经验：微调温度即可绕开偶发的无限生成）
_RETRY_TEMP_DELTAS = (-0.05, +0.10, -0.15, +0.20)


def _frames_of(result) -> int:
    try:
        if result is not None and result.codes is not None:
            return int(result.codes.shape[0])
    except Exception:
        pass
    return -1


def synthesize(text: str,
               ref_audio_path: str,
               prompt_text: str,
               language: str = "chinese",
               temperature: float = 0.8,
               top_k: int = 50,
               top_p: float = 1.0,
               min_p: float = 0.0,
               sub_temperature: float = 0.8,
               seed: Optional[int] = None,
               sub_seed: Optional[int] = None,
               max_retries: int = 4,
               on_log: Optional[Callable[[str], None]] = None):
    """合成一段音频（线程安全）：从引擎池借一个独占槽位完成推理，多槽位可真正并行。"""
    with engine_slot() as (slot, engine):
        return _synthesize_on(
            engine, slot, text=text, ref_audio_path=ref_audio_path,
            prompt_text=prompt_text, language=language, temperature=temperature,
            top_k=top_k, top_p=top_p, min_p=min_p, sub_temperature=sub_temperature,
            seed=seed, sub_seed=sub_seed, max_retries=max_retries, on_log=on_log)


def _synthesize_on(engine, slot: EngineSlot,
                   text: str,
                   ref_audio_path: str,
                   prompt_text: str,
                   language: str = "chinese",
                   temperature: float = 0.8,
                   top_k: int = 50,
                   top_p: float = 1.0,
                   min_p: float = 0.0,
                   sub_temperature: float = 0.8,
                   seed: Optional[int] = None,
                   sub_seed: Optional[int] = None,
                   max_retries: int = 4,
                   on_log: Optional[Callable[[str], None]] = None):
    """在已独占的 (engine, slot) 上合成一段音频，返回 TTSResult（失败返回 None）。

    针对引擎偶发的「无限生成」bug（生成到 max_steps=300 帧 ≈ 24 秒仍不收敛）：
    检测到卡死时自动微调温度 + 换种子重试，直到正常结束或用尽重试次数。
    """
    from qwen3_tts_gguf.inference.config import TTSConfig

    def _log(msg: str) -> None:
        if on_log:
            on_log(msg)
        logger.info(f"[Bridge] {msg}")

    voice = _get_voice_on(slot, engine, ref_audio_path, prompt_text, on_log=_log)
    if voice is None:
        logger.error(f"[Bridge] 音色构建失败: {ref_audio_path}")
        return None

    base_seed = seed if seed is not None else 42
    base_sub_seed = sub_seed if sub_seed is not None else 45

    last_result = None
    for attempt in range(max_retries + 1):
        if attempt == 0:
            temp, s, ss = temperature, base_seed, base_sub_seed
        else:
            delta = _RETRY_TEMP_DELTAS[(attempt - 1) % len(_RETRY_TEMP_DELTAS)]
            temp = max(0.1, min(1.5, temperature + delta))
            s = base_seed + attempt * 7919
            ss = base_sub_seed + attempt * 104729
            _log(f"检测到上一段卡死（生成到 {_MAX_FRAMES} 帧），"
                 f"第 {attempt} 次重试：温度 {temp:.2f}，种子 {s}")

        stream = engine.create_stream(n_ctx=512)
        if stream is None:
            return None
        try:
            stream.voice = voice
            cfg = TTSConfig(
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                seed=s,
                sub_seed=ss,
                sub_temperature=sub_temperature,
                streaming=False,
            )
            result = stream.clone(text=text, language=language, config=cfg)
            last_result = result
            frames = _frames_of(result)
            if frames < _MAX_FRAMES:
                return result
            _log(f"本段生成卡死（{frames} 帧 = {frames / 12.5:.1f}s），准备重试")
        finally:
            stream.shutdown()

    if last_result is not None and _frames_of(last_result) >= _MAX_FRAMES:
        if max_retries > 0:
            _log(f"已重试 {max_retries} 次仍卡死，本条跳过。建议：微调温度或换参考音频/补参考文本")
        return None
    return last_result


def voice_similarity(ref_audio_path: str, prompt_text: str, audio) -> Optional[float]:
    """计算生成音频与角色锚点 spk_emb 的余弦相似度（与音色锚点在同一槽位内完成）。

    返回 None 表示 speaker_encoder 不可用 / 锚点构建失败 / 计算异常（调用方跳过自检）。"""
    import numpy as np
    try:
        with engine_slot() as (slot, engine):
            enc = getattr(engine, "speaker_encoder", None)
            if enc is None or audio is None:
                return None
            x = np.asarray(audio, dtype=np.float32).ravel()
            if x.size == 0:
                return None
            anchor = _get_voice_on(slot, engine, ref_audio_path, prompt_text or "")
            anchor_spk = getattr(anchor, "spk_emb", None) if anchor else None
            if anchor_spk is None:
                return None
            emb = np.asarray(enc.encode_audio(x), dtype=np.float32).ravel()
            ref = np.asarray(anchor_spk, dtype=np.float32).ravel()
            return float(np.dot(emb, ref) /
                         (np.linalg.norm(emb) * np.linalg.norm(ref) + 1e-9))
    except Exception as e:
        logger.warning(f"[Bridge] 音色相似度计算失败：{e}")
        return None


def save_result_wav(result, path: str) -> None:
    """把 TTSResult 的音频落盘（按扩展名决定格式：.wav PCM16 / .flac 无损压缩）"""
    import numpy as np
    import soundfile as sf
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(result.audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.reshape(-1)
    if p.suffix.lower() == ".flac":
        sf.write(str(p), audio, int(result.sample_rate), format="FLAC", subtype="PCM_16")
    else:
        sf.write(str(p), audio, int(result.sample_rate), format="WAV", subtype="PCM_16")
