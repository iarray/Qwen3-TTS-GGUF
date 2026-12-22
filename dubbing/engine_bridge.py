"""引擎对接层：替代原 C# 项目的 GptSoVitsClient HTTP 调用，直接本地调用 TTSEngine 配音。

核心职责：
  1. 进程内加载一次 TTSEngine（常驻），所有配音复用
  2. 音色锚点缓存（参考音频 + 参考文本 -> TTSResult），命中时零成本
  3. 逐条字幕：set_voice(锚点) -> clone(text) -> 返回 TTSResult（含 audio numpy）
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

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

_engine = None
_engine_lock = threading.Lock()
_engine_model_dir: Optional[str] = None  # 当前引擎使用的模型目录，切换时自动重建


def get_engine(model_dir: Optional[str] = None,
               onnx_provider: str = "DML",
               predictor_use_gpu: bool = True):
    """获取（或首次创建）常驻引擎。
    - model_dir=None（默认）：复用当前引擎；若尚无引擎则回退到 "model-base"。
      内部调用（get_voice/synthesize）用此模式，避免误触发目录重建。
    - model_dir=<路径>：显式指定，若与当前实例不同则关闭旧引擎并按新目录重建。
    """
    global _engine, _engine_model_dir
    with _engine_lock:
        # 复用模式：已有可用引擎直接返回，不做目录检查
        if model_dir is None and _engine is not None and _engine.ready:
            return _engine
        model_dir = str(model_dir or "model-base")
        # 模型目录切换：释放旧引擎（音色缓存也要清，锚点绑定旧模型）
        if _engine is not None and _engine_model_dir != model_dir:
            logger.info(f"[Bridge] 模型目录变更 {_engine_model_dir} -> {model_dir}，重建引擎")
            try:
                _engine.shutdown()
            except Exception:
                pass
            _engine = None
            _VOICE_CACHE.clear()
            _engine_model_dir = None
        if _engine is None or not _engine.ready:
            from qwen3_tts_gguf.inference.engine import TTSEngine
            logger.info(f"[Bridge] 加载引擎: model_dir={model_dir}, onnx={onnx_provider}")
            _engine = TTSEngine(
                model_dir=model_dir,
                onnx_provider=onnx_provider,
                llm_use_gpu=True,
                verbose=False,
                subprocess_decoder=True,
                predictor_use_gpu=predictor_use_gpu,
            )
            if not _engine:
                raise RuntimeError("引擎加载失败，请检查模型目录")
            _engine_model_dir = model_dir
        return _engine


def is_loaded() -> bool:
    """查询引擎是否已加载并就绪（供 GUI 加载/卸载按钮状态同步）。"""
    with _engine_lock:
        return bool(_engine is not None and getattr(_engine, "ready", False))


def shutdown_engine() -> None:
    global _engine, _engine_model_dir
    with _engine_lock:
        if _engine is not None:
            try:
                _engine.shutdown()
            except Exception:
                pass
            _engine = None
        _engine_model_dir = None
        _VOICE_CACHE.clear()


def get_voice(ref_audio_path: str, prompt_text: str):
    """取出（或首次构建）音色锚点，带进程内缓存。
    构建音色锚点包含 CodecEncoder/SpeakerEncoder 编码 + 一次预解码，约 430ms/次，
    缓存命中时几乎零成本。"""
    try:
        mtime = os.path.getmtime(ref_audio_path)
    except OSError:
        return None
    key = (os.path.abspath(ref_audio_path), mtime, prompt_text or "")

    hit = _VOICE_CACHE.get(key)
    if hit is not None:
        _VOICE_CACHE.move_to_end(key)
        return hit

    engine = get_engine()
    tmp = engine.create_stream()
    if tmp is None:
        return None
    try:
        res = tmp.set_voice(ref_audio_path, prompt_text)
    finally:
        tmp.shutdown()
    if not res:
        return None

    _VOICE_CACHE[key] = res
    while len(_VOICE_CACHE) > _VOICE_CACHE_MAX:
        _VOICE_CACHE.popitem(last=False)
    return res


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
               seed: Optional[int] = None,
               sub_seed: Optional[int] = None,
               max_retries: int = 4,
               on_log: Optional[Callable[[str], None]] = None):
    """合成一段音频，返回 TTSResult（.audio 为 numpy float32, .sample_rate 为采样率）。

    针对引擎偶发的「无限生成」bug（生成到 max_steps=300 帧 ≈ 24 秒仍不收敛）：
    检测到卡死时自动微调温度 + 换种子重试，直到正常结束或用尽重试次数。
    这与用户经验一致——微调温度即可绕开。

    失败返回 None。"""
    from qwen3_tts_gguf.inference.config import TTSConfig

    def _log(msg: str) -> None:
        if on_log:
            on_log(msg)
        logger.info(f"[Bridge] {msg}")

    voice = get_voice(ref_audio_path, prompt_text)
    if voice is None:
        logger.error(f"[Bridge] 音色构建失败: {ref_audio_path}")
        return None

    engine = get_engine()
    base_seed = seed if seed is not None else 42
    base_sub_seed = sub_seed if sub_seed is not None else 45

    last_result = None
    for attempt in range(max_retries + 1):
        # 第 0 次用原参数；之后每次微调温度 + 换种子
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
                seed=s,
                sub_seed=ss,
                sub_temperature=0.8,
                streaming=False,
            )
            result = stream.clone(text=text, language=language, config=cfg)
            last_result = result
            frames = _frames_of(result)
            if frames < _MAX_FRAMES:
                # 正常结束
                return result
            _log(f"本段生成卡死（{frames} 帧 = {frames / 12.5:.1f}s），准备重试")
        finally:
            stream.shutdown()

    # 重试耗尽：如果最后一次仍然卡死，返回 None 让调用方跳过该条并记日志
    if last_result is not None and _frames_of(last_result) >= _MAX_FRAMES:
        _log(f"已重试 {max_retries} 次仍卡死，本条跳过。建议：微调温度或换参考音频/补参考文本")
        return None
    return last_result


def save_result_wav(result, path: str) -> None:
    """把 TTSResult 的音频落盘为 wav"""
    import soundfile as sf
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), result.audio, result.sample_rate)