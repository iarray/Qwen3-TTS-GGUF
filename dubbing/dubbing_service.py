"""配音流程：按角色循环调用本地引擎，逐条生成并保存分段音频与 .rec 记录
（移植自 DubbingService.cs，HTTP 调用替换为 engine_bridge 本地调用）"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import app_paths, audio_tools, engine_bridge, prosody, record_service
from .app_config import (AppConfig, SHORT_MERGE_MAX_GAP_SEC,
                         SHORT_MERGE_MAX_LINES)
from .chinese_number import process_text
from .polyphone import SentenceCorrection
from .prosody import build_tts_pieces, describe_plan
from .srt_parser import SubtitleItem, join_subtitle_texts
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
        # 异常回调：音色离群重试后仍不达标、配音时长明显超长、整条失败跳过等
        # 需要人工复查的事件；GUI 会把这些写进单独的「异常日志」栏。
        self.on_issue: Optional[Callable[[str], None]] = None

    def _synthesize_pieces(self, pieces, ref, cfg: AppConfig, temp: float,
                           base_language: str, cancel_event=None,
                           item_index: int = 0, sampling: Optional[Dict] = None):
        """按合成计划逐段合成并拼接（段间插入配置的静音）。

        - 英文片段（language=english）失败时自动回退 base_language 重试一次；
        - 任一片段失败返回 None（由外层按温度序列重试整条）；
        - 只有一段时直接返回原始 TTSResult，不经拼接。
        返回 (result, 音频时长秒) 或 None。
        """
        import numpy as np
        from types import SimpleNamespace

        results = []
        sample_rate = 24000
        for pi, piece in enumerate(pieces):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("配音已停止")
            langs = [piece.language]
            if piece.language != base_language:
                langs.append(base_language)  # 英文片段失败回退主语言
            r = None
            used_lang = piece.language
            for li, lang in enumerate(langs):
                if li > 0:
                    self._log(f"第 {item_index} 条片段 {pi + 1}/{len(pieces)} 以 "
                              f"{piece.language} 模式失败，回退 {base_language} 模式重试：{piece.text}")
                sp = sampling or {}
                r = engine_bridge.synthesize(
                    text=piece.text,
                    ref_audio_path=ref.audio_path,
                    prompt_text=ref.text or "",
                    language=lang,
                    temperature=float(sp.get("temperature", temp)),
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    min_p=float(sp.get("min_p", getattr(cfg, "min_p", 0.0))),
                    sub_temperature=float(sp.get(
                        "sub_temperature", getattr(cfg, "sub_temperature", 0.8))),
                    seed=sp.get("seed"),
                    sub_seed=sp.get("sub_seed"),
                    max_retries=0,  # 关掉 bridge 内置重试，由本层统一按温度序列尝试
                    on_log=self._log,
                )
                if r is not None and r.audio is not None and len(r.audio) > 0:
                    used_lang = lang
                    break
                r = None
            if r is None:
                self._log(f"第 {item_index} 条片段 {pi + 1}/{len(pieces)}（{used_lang}）"
                          f"合成失败：{piece.text}")
                return None
            results.append((r, piece.pause_after_ms))
            sample_rate = int(getattr(r, "sample_rate", sample_rate) or sample_rate)

        if len(results) == 1:
            r = results[0][0]
            return r, len(r.audio) / r.sample_rate

        parts = []
        for k, (r, pause_ms) in enumerate(results):
            parts.append(np.asarray(r.audio, dtype=np.float32).reshape(-1))
            if k < len(results) - 1 and pause_ms > 0:
                sr = int(getattr(r, "sample_rate", sample_rate) or sample_rate)
                parts.append(np.zeros(int(sr * pause_ms / 1000.0), dtype=np.float32))
        audio = np.concatenate(parts)
        merged = SimpleNamespace(audio=audio, sample_rate=sample_rate)
        return merged, len(audio) / sample_rate

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def _issue(self, msg: str, audio: Optional[str] = None,
               index: Optional[int] = None) -> None:
        """异常事件：既写入运行日志（带 ⚠ 前缀），也回调 on_issue 进异常日志栏。

        audio / index：可选的关联音频路径与字幕序号，供 GUI 异常日志点击播放。
        """
        self._log(f"⚠ {msg}")
        if self.on_issue:
            self.on_issue(msg, audio=audio, index=index)

    @staticmethod
    def _duration_is_too_long(dur: float, target: float) -> bool:
        """判断生成音频是否明显超长（供异常日志人工排查）。
        允许正常喘气/语速波动：超出超过 max(1.0s, 字幕时长*60%) 才算异常。"""
        if target <= 0:
            return False
        return (dur - target) > max(1.0, 0.6 * target)

    @staticmethod
    def _guard_short_comma(pieces, item_index: int, on_log) -> None:
        """≤5 字短句带逗号时，仅对送 TTS 的文本去掉逗号。

        实测：Qwen3-TTS 的 ICL prompt 中，参考锚点约 86~119 帧远大于短句
        token 数，trailing_text_pool 为 None；逗号落在 prefill 末尾/生成起点
        附近，容易被当成换句话或换说话人（短句带逗号说话人相似度显著低于
        无逗号长句，如「啊，真的」0.911 -> 去逗号 0.958）。
        字幕原文、.rec 记录与右侧列表均不变。
        """
        for p in pieces:
            t = p.text or ""
            if len(t) > 5 or p.language == "english":
                continue
            if "，" not in t and "," not in t and "、" not in t:
                continue
            cleaned = t.replace("，", "").replace(",", "").replace("、", "").strip()
            if cleaned:
                p.text = cleaned
                if on_log:
                    on_log(f"第 {item_index} 条短句「{t}」送 TTS 前去掉逗号"
                           f"（降低音色漂移，字幕原文不变）")

    @staticmethod
    def _build_short_groups(rng: List[SubtitleItem], cfg: AppConfig
                            ) -> List[List[SubtitleItem]]:
        """把极短句与下一行同角色字幕归为一组，共用一次 TTS 合成。

        - 含标点字数 <= short_merge_chars（默认 5）且下一行同角色、时间相邻时
          先合并一次；之后仅当「下一行自身也是短句」且「合并后仍 <= 阈值」
          才继续并入，最多 3 行，避免吞掉正常长度的句子。
        - 同组所有字幕都指向同一个 wav（以首行序号命名），因此不会重复合成，
          .rec 中会出现多行指向同一路径；audio_merger 按路径去重。
        """
        enabled = bool(getattr(cfg, "short_merge_enabled", True))
        threshold = int(getattr(cfg, "short_merge_chars", 5)) if enabled else 0
        groups: List[List[SubtitleItem]] = []
        i, n = 0, len(rng)
        while i < n:
            grp = [rng[i]]
            if threshold > 0 and 0 < len(rng[i].text.strip()) <= threshold:
                while len(grp) < SHORT_MERGE_MAX_LINES and i + len(grp) < n:
                    nxt = rng[i + len(grp)]
                    if nxt.role != grp[0].role or not nxt.text.strip():
                        break
                    if nxt.start - grp[-1].end > SHORT_MERGE_MAX_GAP_SEC:
                        break
                    if len(grp) >= 2:
                        if len(nxt.text.strip()) > threshold:
                            break
                        combined = join_subtitle_texts(
                            [x.text.strip() for x in grp])
                        if len(combined) > threshold:
                            break
                    grp.append(nxt)
            groups.append(grp)
            i += len(grp)
        return groups

    @staticmethod
    def _should_voice_check(pieces, cfg: AppConfig) -> bool:
        """是否对该条做音色离群自检。

        早期只对 ≤8 字短句和含英文片段做自检，实测长句同样会掉到低相似度
        （如 13 字带逗号的「战前油价大概70美元一桶，」q8_0 仅 0.9605，
        低于同角色 0.976 的均值 2σ 以上），因此改为启用开关后**每行都检测**。
        自检本身只是 SpeakerEncoder 一次编码（约 70ms），只有低于阈值才触发重试。
        """
        return bool(getattr(cfg, "voice_check_enabled", True))

    @staticmethod
    def _voice_similarity(ref_audio_path: str, prompt_text: str, audio) -> Optional[float]:
        """生成音频与角色锚点 spk_emb 的余弦相似度（从引擎池借槽位完成，None=不可用）。"""
        return engine_bridge.voice_similarity(ref_audio_path, prompt_text or "", audio)

    @staticmethod
    def _voice_check_sampling(cfg: AppConfig, attempt: int) -> Dict:
        """离群重试的采样阶梯：逐步收紧温度/min_p/sub_temperature 并换种子。

        第 1 次不动种子，只收紧采样；第 2/3 次进一步收紧并换种子，
        跳出固定 seed=42 的坏采样轨迹。sub_seed 同步跟随种子变化。
        """
        base_temp = float(cfg.temperature)
        base_min_p = float(getattr(cfg, "min_p", 0.0))
        base_sub = float(getattr(cfg, "sub_temperature", 0.8))
        if attempt <= 1:
            temp, min_p, sub = max(0.3, base_temp - 0.15), max(base_min_p, 0.05), min(base_sub, 0.6)
            seed = 42
        elif attempt == 2:
            temp, min_p, sub = max(0.3, base_temp - 0.30), max(base_min_p, 0.10), min(base_sub, 0.5)
            seed = 42 + 7919
        else:
            temp, min_p, sub = max(0.3, base_temp - 0.30), max(base_min_p, 0.10), min(base_sub, 0.5)
            seed = 42 + 7919 * (attempt - 1)
        return {"temperature": temp, "min_p": min_p, "sub_temperature": sub,
                "seed": seed, "sub_seed": 45 + (seed - 42)}

    def run(self, srt_path: str,
            items: List[SubtitleItem],
            cfg: AppConfig,
            replacement: WordReplacement,
            player=None,
            cancel_event: Optional[threading.Event] = None,
            model_dir: str = "model-base",
            onnx_provider: str = "DML",
            polyphone_results: Optional[Dict[int, SentenceCorrection]] = None) -> None:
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
        if bool(getattr(cfg, "voice_check_enabled", True)):
            _thr = float(getattr(cfg, "voice_check_threshold", 0.965))
            if _thr < 0.95:
                self._log(f"⚠ 音色自检阈值 {_thr:.3f} 偏低：同一角色正常句实测多在 0.976~0.983，"
                          f"掉到 ~0.960 听感已明显不同；建议在设置里调到 0.965~0.97")
        try:
            _pkind, _plabel = prosody.backend_status(cfg)
            self._log(f"[韵律断句] 当前后端：{_plabel}")
        except Exception as e:
            self._log(f"[韵律断句] 后端检测失败：{e}")

        # 配置引擎池并预热 1 个槽位（其余槽位在有并发任务时按需懒加载）
        pool_size = max(1, min(4, int(getattr(cfg, "engine_pool_size", 2) or 2)))
        try:
            st = engine_bridge.configure_pool(
                size=pool_size, model_dir=model_dir, onnx_provider=onnx_provider,
                talker_gguf=getattr(cfg, "talker_gguf", ""))
            engine_bridge.preload_engines(1)
            self._log(f"[引擎池] 并发槽位 {pool_size} 路（已加载 {engine_bridge.pool_status()['loaded']} 路）")
        except Exception as e:
            self._issue(f"引擎加载失败：{e}")
            return

        # 多音字替换由界面上的「多音字替换」按钮单独触发，结果通过
        # polyphone_results 传入（{字幕序号: SentenceCorrection}）；未传或某条
        # 没有结果时，该条只套手动词典。
        poly_map: Dict[int, SentenceCorrection] = dict(polyphone_results or {})

        groups = self._build_short_groups(rng, cfg)
        merged_groups = [g for g in groups if len(g) > 1]
        if merged_groups:
            preview = "、".join(
                "+".join(str(it.index) for it in g) for g in merged_groups[:8])
            self._log(f"[极短句合并] 阈值 ≤{cfg.short_merge_chars} 字（同角色）："
                      f"{len(merged_groups)} 组共用合成 → {preview}"
                      + ("…" if len(merged_groups) > 8 else ""))

        done = 0
        cum_elapsed = 0.0   # 累计推理耗时（秒，不含引擎加载）
        cum_audio = 0.0     # 累计生成音频时长（秒）
        failed_items: List[int] = []
        for group in groups:
            item = group[0]
            label = ("第 " + "+".join(str(it.index) for it in group) + " 条"
                     if len(group) > 1 else f"第 {item.index} 条")
            target_dur = sum(it.duration_seconds for it in group)
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("配音已停止")
            if self.on_progress:
                rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
                self.on_progress(DubProgress(current=done, total=len(rng),
                                             message=f"正在配音{label}…",
                                             rtf=rtf, elapsed=cum_elapsed, audio_sec=cum_audio))
            # 同组多条字幕共用首行序号命名的 wav/flac，只合成一次（格式由音频质量设置决定）
            seg_ext = str(getattr(cfg, "audio_segment_format", "wav") or "wav").lower()
            out_file = app_paths.segment_file(srt_path, item.index, seg_ext)
            try:
                if not item.text.strip():
                    self._log(f"{label}文本为空，跳过。")
                    continue

                ref = _resolve_ref(cfg, item.role)
                if ref is None:
                    self._log(f"{label}：角色『{item.role}』未配置有效声音（参考音频缺失），跳过。")
                    continue

                corrected_texts = []
                for it in group:
                    res = poly_map.get(it.index)
                    corrected_texts.append(
                        res.corrected if res is not None else replacement.replace(it.text))
                txt = join_subtitle_texts(corrected_texts)
                # 韵律断句（#1~#4）+ 中英混读：先在原文上分段，再对中文片段做数字/符号
                # 规范化（英文片段保留原数字，交给 english 模式读 fifteen 等）
                pieces = build_tts_pieces(txt, language, cfg)
                for p in pieces:
                    if p.language != "english":
                        p.text = process_text(p.text)
                pieces = [p for p in pieces if p.text.strip()]
                self._guard_short_comma(pieces, item.index, self._log)
                if not pieces:
                    self._log(f"{label}文本为空，跳过。")
                    continue
                fix_text = process_text(txt)
                # 实际送 TTS 的文本（韵律断句插入的标点/分段、中英混读、数字规范化都体现在这里）
                self._log(f"{label}：请求 TTS（角色『{item.role}』→ {ref.name}） 说："
                          f"{describe_plan(pieces)}")

                # 温度重试序列：先用配置温度，异常时按 0.6~1.0 每次 +0.1 逐个尝试
                temps = [cfg.temperature] + [
                    t for t in (0.6, 0.7, 0.8, 0.9, 1.0)
                    if abs(t - cfg.temperature) > 1e-6
                ]
                result = None
                raw_dur = 0.0
                last_err = ""
                for ti, temp in enumerate(temps):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("配音已停止")
                    t0 = time.perf_counter()
                    try:
                        built = self._synthesize_pieces(
                            pieces, ref, cfg, temp, language,
                            cancel_event=cancel_event, item_index=item.index)
                    except InterruptedError:
                        raise
                    except Exception as ex:
                        cum_elapsed += time.perf_counter() - t0
                        last_err = str(ex)
                        self._log(f"{label}温度 {temp:.1f} 异常：{last_err}，换温度重试…")
                        continue
                    cum_elapsed += time.perf_counter() - t0
                    if built is None:
                        last_err = "TTS 返回空音频或片段合成失败（可能触发无限生成卡死）"
                        self._log(f"{label}温度 {temp:.1f} 失败：{last_err}，换温度重试…")
                        continue
                    r, dur_raw = built
                    abnormal = ((dur_raw - target_dur > target_dur
                                 and target_dur > 1)
                                or dur_raw - target_dur > 3)
                    if abnormal:
                        last_err = (f"合成音频时长异常（{dur_raw:.2f}s / 字幕 "
                                    f"{target_dur:.2f}s）")
                        self._log(f"{label}温度 {temp:.1f} {last_err}，换温度重试…")
                        continue
                    result = r
                    raw_dur = dur_raw
                    if ti > 0:
                        self._log(f"{label}在温度 {temp:.1f} 下配音正常。")
                    break

                # 音色离群自检（短句 / 中英混读）：与角色锚点 spk_emb 比对余弦相似度，
                # 低于阈值时逐步收紧采样并换种子重试，取相似度最高的一版落盘。
                if result is not None and self._should_voice_check(pieces, cfg):
                    try:
                        t_chk = time.perf_counter()
                        threshold = float(getattr(cfg, "voice_check_threshold", 0.965))
                        max_retries = int(getattr(cfg, "voice_check_max_retries", 3))
                        sim0 = self._voice_similarity(ref.audio_path, ref.text or "", result.audio)
                        if sim0 is not None:
                            best_sim = sim0
                            cum_elapsed += time.perf_counter() - t_chk
                            best_result, best_dur = result, raw_dur
                            self._log(f"{label}音色自检：sim={best_sim:.4f}"
                                      f"（阈值 {threshold:.3f}）")
                            tried = 0
                            if best_sim < threshold and max_retries > 0:
                                for attempt in range(1, max_retries + 1):
                                    tried = attempt
                                    if cancel_event and cancel_event.is_set():
                                        raise InterruptedError("配音已停止")
                                    sp = self._voice_check_sampling(cfg, attempt)
                                    t0 = time.perf_counter()
                                    try:
                                        built = self._synthesize_pieces(
                                            pieces, ref, cfg, sp["temperature"], language,
                                            cancel_event=cancel_event, item_index=item.index,
                                            sampling=sp)
                                    except InterruptedError:
                                        raise
                                    except Exception as ex:
                                        cum_elapsed += time.perf_counter() - t0
                                        self._log(f"{label}音色自检第 {attempt} 次"
                                                  f"重试异常：{ex}")
                                        continue
                                    cum_elapsed += time.perf_counter() - t0
                                    if built is None:
                                        self._log(f"{label}音色自检第 {attempt} 次"
                                                  f"重试合成失败")
                                        continue
                                    r_try, dur_try = built
                                    abnormal = ((dur_try - target_dur > target_dur
                                                 and target_dur > 1)
                                                or dur_try - target_dur > 3)
                                    if abnormal:
                                        self._log(f"{label}音色自检第 {attempt} 次"
                                                  f"重试时长异常（{dur_try:.2f}s / 字幕 "
                                                  f"{target_dur:.2f}s）")
                                        continue
                                    t_sim = time.perf_counter()
                                    sim_v = self._voice_similarity(
                                        ref.audio_path, ref.text or "", r_try.audio)
                                    cum_elapsed += time.perf_counter() - t_sim
                                    if sim_v is None:
                                        self._log(f"{label}音色自检第 {attempt} 次"
                                                  f"重试相似度不可用，保留当前结果")
                                        break
                                    sim = sim_v
                                    self._log(f"{label}音色自检第 {attempt} 次重试"
                                              f"（temp={sp['temperature']:.2f}, "
                                              f"min_p={sp['min_p']:.2f}, "
                                              f"sub_temp={sp['sub_temperature']:.2f}, "
                                              f"seed={sp['seed']}）：sim={sim:.4f}")
                                    if sim > best_sim:
                                        best_sim, best_result, best_dur = sim, r_try, dur_try
                                    if best_sim >= threshold:
                                        break
                                if best_result is not result:
                                    self._log(f"{label}音色自检采用相似度最高的一版："
                                              f"sim={best_sim:.4f}")
                            if best_sim < threshold:
                                if tried > 0:
                                    self._issue(
                                        f"{label}音色离群未达标：已重试 {tried} 次，最高相似度 "
                                        f"{best_sim:.4f} 仍低于阈值 {threshold:.3f}"
                                        f"（已保留最高分版本，建议人工复查或手动重配）",
                                        index=item.index)
                                else:
                                    self._issue(
                                        f"{label}音色离群未达标：相似度 {best_sim:.4f} 低于阈值 "
                                        f"{threshold:.3f}（未开启重试，建议人工复查或手动重配）",
                                        index=item.index)
                            result, raw_dur = best_result, best_dur
                    except InterruptedError:
                        raise
                    except Exception as ex:
                        self._log(f"{label}音色自检不可用，跳过：{ex}")

                if result is None:
                    failed_items.extend(it.index for it in group)
                    self._issue(f"{label}配音失败：已尝试 0.6~1.0 全部温度仍失败"
                                f"（{last_err}），已跳过该条，请人工检查参考音频/文本或手动重配",
                                index=item.index)
                    continue

                cum_audio += raw_dur
                engine_bridge.save_result_wav(result, str(out_file))

                if cfg.strict_duration and target_dur > 0.05:
                    audio_tools.adjust_duration(
                        cfg.ffmpeg_path, str(out_file), str(out_file),
                        target_dur, cfg.max_speed_factor,
                        lambda m: self._log(f"{label}：{m}"),
                    )

                dur = audio_tools.get_duration(cfg.ffmpeg_path, str(out_file))
                if self._duration_is_too_long(dur, target_dur):
                    self._issue(f"{label}配音时长异常偏长：实际 {dur:.2f}s / 字幕 "
                                f"{target_dur:.2f}s（超出 {dur - target_dur:.2f}s，"
                                f"建议人工复查或调整该条）",
                                audio=str(out_file), index=item.index)
                if player is not None:
                    # 只入队一次（同组多条字幕共享这个 wav）；播完才切下一条
                    player.add_audio(str(out_file), index=item.index,
                                     duration_hint=dur)

                for it in group:
                    it.audio_path = str(out_file)
                    it.done = True
                record_service.save(srt_path, items)
                done += len(group)
                rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
                self._log(f"{label}完成：{out_file}（实际 {dur:.2f}s / 字幕 {target_dur:.2f}s）"
                          f"  累计 RTF={rtf:.3f}")
                if self.on_progress:
                    self.on_progress(DubProgress(current=done, total=len(rng),
                                                 message=f"{label}完成  RTF {rtf:.3f}",
                                                 rtf=rtf, elapsed=cum_elapsed, audio_sec=cum_audio))
            except InterruptedError:
                raise
            except Exception as e:
                self._issue(f"{label}配音异常：{e}", index=item.index)

        final_rtf = cum_elapsed / cum_audio if cum_audio > 0 else 0.0
        self._log(f"配音完成：共 {done} 条，音频 {cum_audio:.2f}s，推理耗时 {cum_elapsed:.2f}s，"
                  f"端到端 RTF={final_rtf:.3f}")
        if self.on_progress:
            self.on_progress(DubProgress(current=done, total=len(rng), message="完成",
                                         rtf=final_rtf, elapsed=cum_elapsed, audio_sec=cum_audio))
        if failed_items:
            preview = "、".join(str(i) for i in failed_items[:15])
            if len(failed_items) > 15:
                preview += f" 等 {len(failed_items)} 条"
            msg = (f"以下字幕已按温度 0.6~1.0（每次 0.1）逐个尝试仍失败，"
                   f"已跳过：\n{preview}\n\n可检查参考音频/参考文本，或手动调整后重新配音。")
            self._log(f"⚠ {msg}")
            if self.on_error:
                self.on_error(DubProgress(message=msg))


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