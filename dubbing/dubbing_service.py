"""配音流程：按角色循环调用本地引擎，逐条生成并保存分段音频与 .rec 记录
（移植自 DubbingService.cs，HTTP 调用替换为 engine_bridge 本地调用）"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

from . import app_paths, audio_tools, engine_bridge, record_service
from .app_config import AppConfig
from .chinese_number import process_text
from .srt_parser import SubtitleItem
from .word_replacement import WordReplacement


class DubProgress:
    def __init__(self, current: int = 0, total: int = 0, message: str = "",
                 rtf: float = 0.0, elapsed: float = 0.0, audio_sec: float = 0.0):
        self.current = current
        self.total = total
        self.message = message
        self.rtf = rtf              # 端到端 RTF（累计配音耗时 / 累计音频时长）
        self.elapsed = elapsed      # 累计配音耗时（秒）
        self.audio_sec = audio_sec  # 累计生成音频时长（秒）


class DubbingService:
    def __init__(self):
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_progress: Optional[Callable[[DubProgress], None]] = None
        self.on_error: Optional[Callable[[DubProgress], None]] = None

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def run(self, srt_path: str,
            items: List[SubtitleItem],
            cfg: AppConfig,
            replacement: WordReplacement,
            player=None,
            cancel_event: Optional[threading.Event] = None,
            model_dir: str = "model-base",
            onnx_provider: str = "DML") -> None:
        app_paths.ensure_dirs()
        seg_dir = app_paths.segment_dir_for(srt_path)
        seg_dir.mkdir(parents=True, exist_ok=True)

        ordered = sorted(items, key=lambda x: x.index)
        if not ordered:
            self._log("字幕为空。")
            return
        start = cfg.start_index if cfg.start_index > 0 else ordered[0].index
        end = cfg.end_index if cfg.end_index > 0 else ordered[-1].index
        rng = [x for x in ordered if start <= x.index <= end]
        if not rng:
            self._log(f"区间 {start}-{end} 内没有字幕。")
            return

        # 语言映射：界面中文 -> 引擎 language 参数
        language = _map_lang(cfg.text_lang)

        self._log(f"开始配音：区间 {start}-{end}，共 {len(rng)} 条，本地引擎直调（{model_dir}）")

        # 预加载引擎（阻塞一次，之后复用）
        try:
            engine_bridge.get_engine(model_dir=model_dir, onnx_provider=onnx_provider)
        except Exception as e:
            self._log(f"❌ 引擎加载失败：{e}")
            return

        done = 0
        cum_elapsed = 0.0   # 累计推理耗时（秒，不含引擎加载）
        cum_audio = 0.0     # 累计生成音频时长（秒）
        for item in rng:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("配音已停止")
            if self.on_progress:
                rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
                self.on_progress(DubProgress(current=done, total=len(rng),
                                             message=f"正在配音第 {item.index} 条…",
                                             rtf=rtf, elapsed=cum_elapsed, audio_sec=cum_audio))
            out_file = app_paths.segment_file(srt_path, item.index)
            try:
                if not item.text.strip():
                    self._log(f"第 {item.index} 条文本为空，跳过。")
                    continue

                ref = _resolve_ref(cfg, item.role)
                if ref is None:
                    self._log(f"第 {item.index} 条：角色『{item.role}』未配置有效声音（参考音频缺失），跳过。")
                    continue

                txt = replacement.replace(item.text)
                fix_text = process_text(txt)
                self._log(f"第 {item.index} 条：请求 TTS（角色『{item.role}』→ {ref.name}） 说：{fix_text}")

                t0 = time.perf_counter()
                result = engine_bridge.synthesize(
                    text=fix_text,
                    ref_audio_path=ref.audio_path,
                    prompt_text=ref.text or "",
                    language=language,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    on_log=self._log,  # 卡死重试日志
                )
                if result is None or result.audio is None or len(result.audio) == 0:
                    raise RuntimeError("TTS 返回空音频")
                cum_elapsed += time.perf_counter() - t0
                cum_audio += len(result.audio) / result.sample_rate

                engine_bridge.save_result_wav(result, str(out_file))

                if cfg.strict_duration and item.duration_seconds > 0.05:
                    audio_tools.adjust_duration(
                        cfg.ffmpeg_path, str(out_file), str(out_file),
                        item.duration_seconds, cfg.max_speed_factor,
                        lambda m: self._log(f"第 {item.index} 条：{m}"),
                    )

                if player is not None:
                    player.add_audio(str(out_file))

                item.audio_path = str(out_file)
                item.done = True
                record_service.save(srt_path, items)
                dur = audio_tools.get_duration(cfg.ffmpeg_path, str(out_file))
                done += 1
                rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
                self._log(f"第 {item.index} 条完成：{out_file}（实际 {dur:.2f}s / 字幕 {item.duration_seconds:.2f}s）"
                          f"  累计 RTF={rtf:.3f}")
                if self.on_progress:
                    self.on_progress(DubProgress(current=done, total=len(rng),
                                                 message=f"第 {item.index} 条完成  RTF {rtf:.3f}",
                                                 rtf=rtf, elapsed=cum_elapsed, audio_sec=cum_audio))
                if ((dur - item.duration_seconds > item.duration_seconds and item.duration_seconds > 1)
                        or dur - item.duration_seconds > 3):
                    if self.on_error:
                        self.on_error(DubProgress(current=item.index,
                                                  message=f"第 {item.index} 条合成异常"))
                    break
            except InterruptedError:
                raise
            except Exception as e:
                self._log(f"第 {item.index} 条失败：{e}")

        final_rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
        self._log(f"配音完成：共 {done} 条，音频 {cum_audio:.2f}s，推理耗时 {cum_elapsed:.2f}s，"
                  f"端到端 RTF={final_rtf:.3f}")
        if self.on_progress:
            self.on_progress(DubProgress(current=done, total=len(rng), message="完成",
                                         rtf=final_rtf, elapsed=cum_elapsed, audio_sec=cum_audio))


def _resolve_ref(cfg: AppConfig, role: str):
    """角色优先使用自己的映射，未配置时回退到默认角色；只支持参考音频"""
    setting = cfg.role_settings.get(role)
    if setting and setting.enabled and setting.name:
        for r in cfg.ref_audios:
            if r.name == setting.name:
                return r
    if cfg.default_role_name:
        for r in cfg.ref_audios:
            if r.name == cfg.default_role_name:
                return r
    return None


_LANG_MAP = {
    "中文": "chinese",
    "英文": "english",
    "日文": "japanese",
    "粤语": "chinese",   # 引擎无独立粤语 ID，回退中文
    "韩文": "korean",
    "多语种": "chinese",  # 引擎无 auto，回退中文
}


def _map_lang(name: str) -> str:
    return _LANG_MAP.get(name, "chinese")