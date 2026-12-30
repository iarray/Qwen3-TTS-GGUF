"""按序号拼接所有分段音频，支持片段间插入静音，并输出时间轴映射表（移植自 AudioMerger.cs）

【根本原则】音频波形和 mapping 时间轴必须共用同一份"整数样本数"：
  1) 每段先归一化为 32000Hz/单声道/pcm_s16le，再用 ffprobe 的 duration_ts 取精确样本数；
  2) 静音文件生成后回读它自己的样本数，插进去多少就记多少；
  3) cursor 用 int 样本累加，不再用浮点秒；
  4) 拼完后回读成品的真实样本数，与推算值核对，差值补到最后一行。
"""
from __future__ import annotations

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import app_paths, audio_tools
from .srt_parser import SubtitleItem, join_subtitle_texts

SAMPLE_RATE = 32000
GAP_MODE_ORIGINAL = "OriginalGap"


@dataclass
class _Segment:
    index: int                      # 首行序号（输出 SRT 的序号）
    source_path: str
    concat_path: str = ""
    samples: int = 0
    start_samples: int = 0
    gap_samples_after: int = 0
    item: Optional[SubtitleItem] = None  # 首行字幕（用于 OriginalGap 对齐）
    indexes: List[int] = field(default_factory=list)  # 共享该 wav 的所有原字幕序号
    items: List[SubtitleItem] = field(default_factory=list)  # 对应字幕项


def _seconds_to_samples(ts: float) -> int:
    return round(ts * SAMPLE_RATE)


def _sec(samples: int) -> str:
    return f"{samples / SAMPLE_RATE:.3f}"


def _escape_concat(path: str) -> str:
    """concat 列表：统一用正斜杠，单引号按 ffmpeg 规则转义"""
    return path.replace("\\", "/").replace("'", "'\\''")


def _trim_trailing_punctuation(text: str) -> str:
    if len(text) <= 1:
        return text
    last = text[-1]
    return text[:-1] if last in "，。；：.,，" else text


def _format_ts(samples: int) -> str:
    ms = round(samples * 1000.0 / SAMPLE_RATE)
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _format_srt_ts(samples: int) -> str:
    ms = round(samples * 1000.0 / SAMPLE_RATE)
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def merge(srt_path: str,
          items: List[SubtitleItem],
          record: Dict[int, str],
          ffmpeg_path: str,
          silence_ms: int,
          gap_mode: str,
          log: Optional[Callable[[str], None]] = None,
          ) -> Tuple[str, str, int]:
    """返回 (输出音频, 映射文件, 段数)"""
    app_paths.ensure_dirs()

    item_by_index = {it.index: it for it in items}

    # 极短句合并配音时，.rec 中多行会指向同一个 wav；按物理路径去重，
    # 保证只拼接一次，同时在时间轴里把这几行字幕合并成一行输出。
    seen_paths: Dict[str, _Segment] = {}
    for idx, path in sorted(record.items()):
        p = Path(path)
        if not p.exists():
            if log:
                log(f"跳过第 {idx} 条：音频文件不存在 {path}")
            continue
        key = str(p.resolve())
        seg = seen_paths.get(key)
        if seg is None:
            it = item_by_index.get(idx)
            seg = _Segment(index=idx, source_path=path, item=it,
                           indexes=[idx], items=[it] if it is not None else [])
            seen_paths[key] = seg
        else:
            seg.indexes.append(idx)
            it = item_by_index.get(idx)
            if it is not None:
                seg.items.append(it)
    segments = list(seen_paths.values())
    if not segments:
        raise RuntimeError("记录中没有可用的音频文件")
    merged = [s for s in segments if len(s.indexes) > 1]
    if merged and log:
        log(f"共享音频去重：{len(merged)} 组多行共用一个 wav，"
            f"共 {len(record)} 条字幕 → {len(segments)} 段音频（不重复拼接）")

    work_dir = Path(tempfile.gettempdir()) / f"qwen3tts_merge_{uuid.uuid4().hex}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        # silence_ms 作为【最小行间间隙】
        min_gap_samples = round(max(0, silence_ms) / 1000.0 * SAMPLE_RATE)
        align_original = gap_mode.lower() == GAP_MODE_ORIGINAL.lower()

        # ============ 1. 逐段归一化 + 取精确样本数 ============
        norm_dir = work_dir / "norm"
        norm_dir.mkdir(exist_ok=True)
        reencoded = 0

        for i, seg in enumerate(segments):
            info = audio_tools.probe(ffmpeg_path, seg.source_path, SAMPLE_RATE)
            trusted = (info is not None
                       and info.is_plain_pcm(SAMPLE_RATE)
                       and info.samples_at_target > 0
                       and info.is_header_consistent
                       and info.is_size_plausible(Path(seg.source_path).stat().st_size))

            if trusted:
                seg.concat_path = seg.source_path
                seg.samples = info.samples_at_target
            else:
                norm = norm_dir / f"{i:05d}.wav"
                try:
                    audio_tools.normalize(ffmpeg_path, seg.source_path, str(norm), SAMPLE_RATE)
                except Exception as ex:
                    tail = str(ex).split("\n")[-1].strip() or str(ex)
                    raise RuntimeError(
                        f"第 {seg.index} 条分段音频无法解码，请重新配音该条：{seg.source_path}（{tail}）")
                norm_info = audio_tools.probe(ffmpeg_path, str(norm), SAMPLE_RATE)
                seg.concat_path = str(norm)
                seg.samples = norm_info.samples_at_target if norm_info else 0
                reencoded += 1

            if seg.samples <= 0:
                if log:
                    log(f"第 {seg.index} 条样本数异常（{seg.samples}），已按 1 个样本处理：{seg.source_path}")
                seg.samples = max(1, seg.samples)

            done_count = i + 1
            if done_count % 200 == 0 or done_count == len(segments):
                if log:
                    log(f"  已处理分段 {done_count}/{len(segments)}…")

        total_seg_samples = sum(s.samples for s in segments)
        if log:
            log(f"分段归一化完成：共 {len(segments)} 段（{reencoded} 段转码），总时长 {_sec(total_seg_samples)}s")

        # ============ 2. 静音：生成一次，回读真实样本数，按样本数缓存 ============
        silence_cache: Dict[int, Tuple[str, int]] = {}

        def get_silence(want_samples: int) -> Optional[Tuple[str, int]]:
            nonlocal silence_cache
            if want_samples <= 0:
                return None
            if want_samples in silence_cache:
                return silence_cache[want_samples]
            path = work_dir / f"silence_{want_samples}.wav"
            audio_tools.create_silence(ffmpeg_path, str(path), want_samples / SAMPLE_RATE, SAMPLE_RATE)
            si = audio_tools.probe(ffmpeg_path, str(path), SAMPLE_RATE)
            actual = si.samples_at_target if (si and si.samples_at_target > 0) else want_samples
            silence_cache[want_samples] = (str(path), actual)
            return silence_cache[want_samples]

        # ============ 3. 组装 concat 列表：边拼边算 cursor ============
        list_file = work_dir / "list.txt"
        concat_lines: List[str] = []
        cursor = 0

        for i, seg in enumerate(segments):
            seg.start_samples = cursor
            concat_lines.append(f"file '{_escape_concat(seg.concat_path)}'")
            cursor += seg.samples
            if i >= len(segments) - 1:
                continue

            nxt = segments[i + 1]
            if seg.item is None or nxt.item is None:
                continue  # 无字幕信息的段不插静音

            if align_original:
                # 绝对对齐：补到「原字幕下一行的起点」为止，误差不逐行累积
                want = _seconds_to_samples(nxt.item.start) - cursor
                if want < 0:
                    want = 0
            else:
                want = min_gap_samples

            silence = get_silence(want)
            if silence is None:
                continue
            seg.gap_samples_after = silence[1]
            cursor += seg.gap_samples_after
            concat_lines.append(f"file '{_escape_concat(silence[0])}'")

        list_file.write_text("\n".join(concat_lines), encoding="utf-8")

        # ============ 4. 拼接 ============
        output = app_paths.output_file_for(srt_path)
        audio_tools.run_ffmpeg(ffmpeg_path, [
            "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1", "-c:a", "pcm_s16le",
            str(output),
        ])

        # ============ 5. 生成时间轴 ============
        # 每行 tuple: (显示序号标签, 起始样本, 结束样本, 角色, 合并后文本, 源音频)
        lines: List[Tuple[str, int, int, str, str, str]] = []
        for seg in segments:
            label = "+".join(str(i) for i in seg.indexes)
            parts = [(it.text or "").replace("\r", " ").replace("\n", " ")
                     for it in seg.items]
            text = join_subtitle_texts(parts)
            if seg.items:
                sub_dur = sum(it.duration_seconds for it in seg.items)
                real_dur = seg.samples / SAMPLE_RATE
                if abs(sub_dur - real_dur) > 0.01 and log:
                    log(f"字幕行 {label}，字幕时长：{sub_dur:.3f}s；实际时长：{real_dur:.3f}s；"
                        f"偏差 {abs(sub_dur - real_dur):.3f}s")
            lines.append((label, seg.start_samples, seg.start_samples + seg.samples,
                          seg.item.role if seg.item else "未知", text, seg.source_path))

        # 用成品真实样本数核对，把残余差值补到最后一行
        out_info = audio_tools.probe(ffmpeg_path, str(output), SAMPLE_RATE)
        real_samples = out_info.samples_at_target if out_info else 0
        if real_samples > 0:
            delta = real_samples - cursor
            if delta != 0 and lines:
                last = lines[-1]
                new_end = max(last[1] + 1, last[2] + delta)
                lines[-1] = (last[0], last[1], new_end, last[3], last[4], last[5])
                cursor = new_end
            if log:
                log(f"时间轴核对：推算 {_sec(cursor)}s / 音频实测 {_sec(real_samples)}s / 差 {_sec(delta)}s"
                    + ("（完全一致）" if delta == 0 else "（已修正末行）"))
            if abs(delta) > SAMPLE_RATE / 10:
                if log:
                    log(f"⚠ 推算与实测偏差超过 100ms，请检查分段音频是否被外部修改过：{output}")
        else:
            if log:
                log(f"⚠ 无法读取成品音频时长，mapping 时间轴未校验：{output}")

        # ============ 6. 输出三个时间轴文件 ============
        mapping_lines: List[str] = []
        srt_new_audio_lines: List[str] = []
        srt2_lines: List[str] = []

        for seq, (label, start, end, role, text, source) in enumerate(lines, 1):
            srt_idx = str(seq)  # 输出 SRT 序号连续（避免合并后出现 1、3 跳号）
            mapping_lines.append(
                f"{label} | {_format_ts(start)} - {_format_ts(end)} | [{role}] {text} | {source}")
            srt_new_audio_lines.append(srt_idx)
            srt_new_audio_lines.append(f"{_format_srt_ts(start)} --> {_format_srt_ts(end)}")
            srt_new_audio_lines.append(_trim_trailing_punctuation(text))
            srt_new_audio_lines.append("")
            srt2_lines.append(srt_idx)
            srt2_lines.append(f"{_format_srt_ts(start)} --> {_format_srt_ts(end)}")
            srt2_lines.append(f"[{role}] {text}")
            srt2_lines.append("")

        map_file = app_paths.mapping_file_for(srt_path)
        srt_file = app_paths.mapping_srt_for(srt_path)
        srt2_file = app_paths.rule_srt_for(srt_path)

        map_file.write_text("\n".join(mapping_lines), encoding="utf-8")
        srt_file.write_text("\n".join(srt_new_audio_lines), encoding="utf-8")
        srt2_file.write_text("\n".join(srt2_lines), encoding="utf-8")

        if log:
            log(f"已合并 {len(segments)} 段 → {output}（总时长 {_sec(cursor)}s）；")
        return (str(output), str(map_file), len(segments))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)