"""角色字幕视频合成（移植自 D:\\code\\srt-video-merger）：
读取带 [角色] 标记的字幕 → 为每个角色关联视频 → 按角色连续说话的段落时长切视频
（源视频不够长则循环，够长则取中段）→ 拼接为完整视频。

依赖 ffmpeg/ffprobe（路径取自 AppConfig.ffmpeg_path）。
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import app_paths, video_render
from .app_config import CharacterVideoSetting
from .srt_parser import SubtitleItem
from .video_render import WatermarkSpec

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".ts", ".m4v")


@dataclass
class RenderOptions:
    """成片后期参数（合并视频时生效）：配音音轨 / 烧录字幕 / 右上角水印"""
    dubbing_audio: str = ""
    subtitle_items: Optional[List[SubtitleItem]] = None
    watermark: Optional[WatermarkSpec] = None


@dataclass
class SpeakingSegment:
    seq_no: int
    character: str
    start_cue_index: int
    end_cue_index: int
    start_seconds: float
    end_seconds: float
    text: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass
class VideoSegmentRecord:
    seq_no: int
    character: str
    start_cue_index: int
    end_cue_index: int
    start_seconds: float
    end_seconds: float
    source_video: str
    source_video_start: float
    source_video_end: float
    output_path: str


# ---------------------------------------------------------------- 切分计划（EDL）

@dataclass
class PlanCut:
    """切分计划里的一个镜头：从 source 的 [src_start, src_end) 取画面。

    frames>0 时以帧数（30fps）为准，保证拼接后时长精确到帧；duration 由它换算。
    """
    source: str
    src_start: float
    src_end: float
    has_audio: bool = False
    frames: int = 0

    @property
    def duration(self) -> float:
        if self.frames and self.frames > 0:
            return float(self.frames) / 30.0
        return max(0.0, float(self.src_end) - float(self.src_start))


@dataclass
class PlanSegment:
    """一个说话段落在成片时间轴上的位置（由 1..N 个 PlanCut 拼成）。"""
    seq_no: int
    character: str
    start_cue_index: int
    end_cue_index: int
    start_seconds: float
    end_seconds: float
    output_start: float
    output_end: float
    text: str
    source_video: str
    cuts: List[PlanCut] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, float(self.output_end) - float(self.output_start))


@dataclass
class EditPlan:
    """切分计划（类 EDL）：只描述「成片的哪一段取哪个源视频的哪一区间」。
    生成计划只写 JSON、不渲染视频；真正点击合并视频时按计划一次成片。"""
    srt_path: str
    created_at: str
    width: int = 1920
    height: int = 1080
    fps: int = 30
    total_duration: float = 0.0
    segments: List[PlanSegment] = field(default_factory=list)


# ---------------------------------------------------------------- 段落构建

def build_segments(items: List[SubtitleItem]) -> List[SpeakingSegment]:
    """把同一角色连续出现的字幕行合并为一个说话段落。
    段落顺序按全局出现顺序，每个角色的段落编号从 1 开始。"""
    ordered = sorted(items, key=lambda it: (it.start, it.index))
    segments: List[SpeakingSegment] = []
    current: List[SubtitleItem] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        first, last = current[0], current[-1]
        role = (first.role or "默认").strip() or "默认"
        segments.append(SpeakingSegment(
            seq_no=0,
            character=role,
            start_cue_index=first.index,
            end_cue_index=last.index,
            start_seconds=first.start,
            end_seconds=last.end,
            text=" ".join(c.text for c in current),
        ))
        current = []

    for cue in ordered:
        role = (cue.role or "默认").strip() or "默认"
        if current and ((current[0].role or "默认").strip() or "默认") != role:
            flush()
        current.append(cue)
    flush()

    counters: Dict[str, int] = {}
    for seg in segments:
        n = counters.get(seg.character, 0) + 1
        counters[seg.character] = n
        seg.seq_no = n
    return segments


def filter_segments_by_range(items: List[SubtitleItem], segments: List[SpeakingSegment],
                             start_index: int, end_index: int) -> List[SpeakingSegment]:
    """把段落裁剪到字幕序号区间 [start_index, end_index]（0,0 表示全部）。"""
    if start_index <= 0 and end_index <= 0:
        return list(segments)
    lo = min(start_index, end_index)
    hi = max(start_index, end_index)
    if lo <= 0:
        lo = 1
    if hi < lo:
        hi = lo
    by_index = {it.index: it for it in items}
    out: List[SpeakingSegment] = []
    for s in segments:
        if s.end_cue_index < lo or s.start_cue_index > hi:
            continue
        sc = by_index.get(max(s.start_cue_index, lo))
        ec = by_index.get(min(s.end_cue_index, hi))
        if sc is None or ec is None:
            continue
        out.append(SpeakingSegment(
            seq_no=s.seq_no,
            character=s.character,
            start_cue_index=sc.index,
            end_cue_index=ec.index,
            start_seconds=max(s.start_seconds, sc.start),
            end_seconds=min(s.end_seconds, ec.end),
            text=s.text,
        ))
    return [s for s in out if s.duration > 0.001]


# ---------------------------------------------------------------- 记录文件

def save_records(srt_path: str, records: List[VideoSegmentRecord]) -> Path:
    app_paths.ensure_dirs()
    p = app_paths.video_record_file_for(srt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r.start_seconds, r.seq_no))
    p.write_text(json.dumps([asdict(r) for r in ordered], ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def load_records(srt_path: str) -> List[VideoSegmentRecord]:
    p = app_paths.video_record_file_for(srt_path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return [VideoSegmentRecord(**d) for d in data]
    except Exception:
        return []


def save_plan(srt_path: str, plan: EditPlan) -> Path:
    app_paths.ensure_dirs()
    p = app_paths.video_plan_file_for(srt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_plan(srt_path: str) -> Optional[EditPlan]:
    p = app_paths.video_plan_file_for(srt_path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        segs: List[PlanSegment] = []
        for s in d.get("segments", []) or []:
            cuts: List[PlanCut] = []
            for c in s.get("cuts", []) or []:
                cuts.append(PlanCut(
                    source=str(c.get("source", "")),
                    src_start=float(c.get("src_start", 0.0)),
                    src_end=float(c.get("src_end", 0.0)),
                    has_audio=bool(c.get("has_audio", False)),
                    frames=int(c.get("frames", 0) or 0)))
            segs.append(PlanSegment(
                seq_no=int(s.get("seq_no", 0)),
                character=str(s.get("character", "")),
                start_cue_index=int(s.get("start_cue_index", 0)),
                end_cue_index=int(s.get("end_cue_index", 0)),
                start_seconds=float(s.get("start_seconds", 0.0)),
                end_seconds=float(s.get("end_seconds", 0.0)),
                output_start=float(s.get("output_start", 0.0)),
                output_end=float(s.get("output_end", 0.0)),
                text=str(s.get("text", "")),
                source_video=str(s.get("source_video", "")),
                cuts=cuts))
        return EditPlan(
            srt_path=str(d.get("srt_path", "")),
            created_at=str(d.get("created_at", "")),
            width=int(d.get("width", 1920) or 1920),
            height=int(d.get("height", 1080) or 1080),
            fps=int(d.get("fps", 30) or 30),
            total_duration=float(d.get("total_duration", 0.0)),
            segments=segs)
    except Exception:
        return None


# ---------------------------------------------------------------- ffmpeg/ffprobe

def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _ffprobe_for(ffmpeg_path: str) -> str:
    if not ffmpeg_path or ffmpeg_path.strip().lower() == "ffmpeg":
        return "ffprobe"
    sib = Path(ffmpeg_path).resolve().parent / "ffprobe.exe"
    return str(sib) if sib.exists() else "ffprobe"


_active_proc = None


def cancel_active() -> None:
    """立即终止当前视频合成正在执行的 ffmpeg/ffprobe 子进程。"""
    global _active_proc
    p = _active_proc
    if p is not None and p.poll() is None:
        try:
            p.terminate()
        except Exception:
            pass


def _run_tool(exe: str, args: List[str], cwd: Optional[str] = None) -> Tuple[int, str, str]:
    global _active_proc
    proc = subprocess.Popen([exe, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=_no_window(),
                            cwd=str(cwd) if cwd else None)
    _active_proc = proc
    try:
        out, err = proc.communicate()
    finally:
        _active_proc = None
    return (proc.returncode,
            out.decode("utf-8", errors="replace"),
            err.decode("utf-8", errors="replace"))


def probe_duration(ffmpeg_path: str, media: str) -> Optional[float]:
    code, out, _ = _run_tool(_ffprobe_for(ffmpeg_path), [
        "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", media,
    ])
    if code != 0:
        return None
    try:
        v = float(out.strip())
        return v if v > 0 else None
    except ValueError:
        return None


def probe_video_size(ffmpeg_path: str, media: str) -> Optional[Tuple[int, int]]:
    code, out, _ = _run_tool(_ffprobe_for(ffmpeg_path), [
        "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0", media,
    ])
    if code != 0:
        return None
    parts = out.strip().split(",")
    if len(parts) >= 2:
        try:
            w, h = int(parts[0]), int(parts[1])
            if w > 0 and h > 0:
                return (w, h)
        except ValueError:
            pass
    return None


def probe_has_audio(ffmpeg_path: str, media: str) -> bool:
    """媒体是否带音频轨（决定原声模式该取 [i:a] 还是补静音）。"""
    code, out, _ = _run_tool(_ffprobe_for(ffmpeg_path), [
        "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", media,
    ])
    return code == 0 and bool(out.strip())


def _concat_line(path: str) -> str:
    safe = str(path).replace("\\", "/").replace("'", "'\\''")
    return f"file '{safe}'"


def _tail(s: str, n: int = 800) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[-n:]


def resolve_role_sources(video_path: str) -> List[str]:
    """角色关联的视频来源列表：支持单文件 / `;` 或换行分隔的多文件 / 一个目录（AI 剪辑片段目录）。

    目录会按文件名排序收集其中的全部视频文件；目录为空或路径不存在返回空列表。
    """
    raw = str(video_path or "").strip()
    if not raw:
        return []
    tokens: List[str] = []
    for part in raw.replace("\r", "\n").split("\n"):
        tokens.extend(part.split(";"))
    out: List[str] = []
    for tok in tokens:
        tok = tok.strip().strip('"').strip("'")
        if not tok:
            continue
        p = Path(tok)
        try:
            if p.is_dir():
                out.extend(str(f) for f in sorted(p.iterdir())
                           if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
            elif p.exists():
                out.append(str(p))
        except Exception:
            continue
    seen = set()
    uniq: List[str] = []
    for f in out:
        k = str(Path(f).resolve()).lower()
        if k not in seen:
            seen.add(k)
            uniq.append(f)
    return uniq


def render_segment(ffmpeg_path: str, source_video: str,
                   seg_start: float, seg_end: float, out_path: str,
                   log: Optional[Callable[[str], None]] = None,
                   pool: Optional[List[str]] = None,
                   pool_start: int = 0) -> Tuple[float, float]:
    """渲染一个说话段落的视频。返回 (源视频起点, 源视频终点)。

    · 单源视频：比段落短 → 循环；比段落长 → 取中段（40% 偏移处）。
    · 片段池（pool 多条，如 AI 剪辑出来的同角色说话片段）：从 pool_start 起按顺序
      轮换片段拼接覆盖段落时长，避免同一画面反复循环。
    """
    duration = seg_end - seg_start
    if duration <= 0.001:
        raise ValueError(f"段落时长无效: {duration:.3f}s")
    sources = [s for s in (pool or [source_video]) if s and Path(s).exists()]
    if not sources:
        raise FileNotFoundError(f"关联视频不存在: {source_video}")
    source_video = sources[pool_start % len(sources)]
    if not Path(source_video).exists():
        raise FileNotFoundError(f"关联视频不存在: {source_video}")

    tmp_dir = Path(tempfile.gettempdir()) / f"videocut_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    concat_list = tmp_dir / "loop.txt"
    try:
        seek = 0.0
        total = 0.0
        use_concat = False
        if len(sources) == 1:
            src_duration = probe_duration(ffmpeg_path, source_video)
            if not src_duration:
                raise RuntimeError(f"无法读取视频时长: {source_video}")
            total = src_duration
            if src_duration >= duration - 0.05:
                max_seek = src_duration - duration
                seek = max_seek * 0.4 if max_seek > 0.2 else 0.0
            else:
                needed = int(math.ceil(duration / src_duration)) + 1
                concat_list.write_text("\n".join(_concat_line(source_video)
                                                   for _ in range(needed)),
                                       encoding="utf-8")
                total = src_duration * needed
                use_concat = True
            first_source = source_video
        else:
            # 片段池：从 pool_start 起轮换多个片段，拼够比目标时长略长即可
            picked: List[str] = []
            n = len(sources)
            for i in range(min(200, n * 40)):
                cand = sources[(pool_start + i) % n]
                d = probe_duration(ffmpeg_path, cand)
                if not d:
                    continue
                picked.append(cand)
                total += d
                if total >= duration + 0.15:
                    break
            if not picked or total <= 0:
                raise RuntimeError(f"片段池内视频均无法读取时长: {sources[pool_start % n]}")
            first_source = picked[0]
            concat_list.write_text("\n".join(_concat_line(f) for f in picked),
                                   encoding="utf-8")
            use_concat = True

        w, h = probe_video_size(ffmpeg_path, first_source) or (1920, 1080)
        scale = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                 f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1")
        args: List[str] = ["-y"]
        if use_concat:
            args += ["-f", "concat", "-safe", "0", "-i", str(concat_list), "-ss", "0"]
        else:
            args += ["-ss", f"{seek:.3f}", "-i", source_video]
        args += [
            "-t", f"{duration:.3f}",
            "-vf", scale + ",format=yuv420p",
            "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart", "-shortest", out_path,
        ]
        if log:
            if len(sources) > 1:
                log(f"[ffmpeg] 合成段落 {Path(out_path).name}: 片段池起始={Path(first_source).name} "
                    f"目标={duration:.2f}s 可用素材总时长={total:.2f}s")
            else:
                log(f"[ffmpeg] 合成段落 {Path(out_path).name}: 源={Path(source_video).name} "
                    f"源时长={total:.2f}s 目标={duration:.2f}s 起点={seek:.2f}s")
        code, _, err = _run_tool(ffmpeg_path, args)
        if code != 0:
            raise RuntimeError(f"ffmpeg 合成失败: {Path(out_path).name}\n{_tail(err)}")
        rendered = probe_duration(ffmpeg_path, out_path)
        if not rendered or rendered <= 0:
            raise RuntimeError(f"ffmpeg 输出异常（无有效时长）: {out_path}\n{_tail(err)}")
        if use_concat and len(sources) > 1:
            return (0.0, min(duration, total))
        return seek, min(seek + duration, total)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def merge_videos(ffmpeg_path: str, files: List[str], out_path: str,
                 log: Optional[Callable[[str], None]] = None) -> str:
    """拼接视频片段（同格式无损 concat）。"""
    if not files:
        raise RuntimeError("没有可合并的视频片段。")
    if len(files) == 1:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[0], out_path)
        return out_path
    tmp_dir = Path(tempfile.gettempdir()) / f"videocut_merge_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        lst = tmp_dir / "list.txt"
        lst.write_text("\n".join(_concat_line(f) for f in files), encoding="utf-8")
        args = ["-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                "-c", "copy", "-movflags", "+faststart", out_path]
        if log:
            log(f"[ffmpeg] 合并 {len(files)} 个片段 -> {Path(out_path).name}")
        code, _, err = _run_tool(ffmpeg_path, args)
        if code != 0:
            raise RuntimeError(f"ffmpeg 合并失败:\n{_tail(err)}")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------- 业务流程

def _safe_filename(name: str) -> str:
    bad = set('<>:"/\\|?*')
    out = "".join("_" if c in bad else c for c in name).strip()
    return out or "角色"


def _select_speaking_segments(items: List[SubtitleItem],
                              character_videos: Dict[str, CharacterVideoSetting],
                              start_index: int, end_index: int,
                              log: Optional[Callable[[str], None]] = None
                              ) -> Tuple[List[SpeakingSegment], Dict[str, List[str]]]:
    """按字幕序号区间筛出要合成的说话段落，并解析每个角色可用的视频来源列表。"""
    all_segments = build_segments(items)
    segments = filter_segments_by_range(items, all_segments, start_index, end_index)

    enabled: Dict[str, List[str]] = {}
    for role, s in character_videos.items():
        if not (s.enabled and (s.video_path or "").strip()):
            continue
        srcs = resolve_role_sources(s.video_path)
        if not srcs:
            if log:
                log(f"跳过角色『{role}』：未找到有效视频（{s.video_path}）")
            continue
        enabled[role] = srcs
    selected: List[SpeakingSegment] = []
    for seg in sorted(segments, key=lambda s: (s.start_seconds, s.seq_no)):
        if seg.character not in enabled:
            if log:
                log(f"跳过 {seg.character} 第{seg.seq_no}段: 未启用或未配置有效视频。")
            continue
        selected.append(seg)
    return selected, enabled


def synthesize_segments(srt_path: str,
                        items: List[SubtitleItem],
                        character_videos: Dict[str, CharacterVideoSetting],
                        start_index: int,
                        end_index: int,
                        ffmpeg_path: str,
                        log: Optional[Callable[[str], None]] = None,
                        cancel_event=None,
                        on_progress: Optional[Callable[[int, int, str], None]] = None,
                        ) -> List[VideoSegmentRecord]:
    """【旧流程·导出实体片段】逐段 re-encode 写出 mp4 片段到 record/<字幕名>_video/。

    新流程请用 plan_segments() 只出切分计划、merge_all() 按计划一次成片（不产生片段文件）。
    """
    app_paths.ensure_dirs()
    seg_dir = app_paths.video_segment_dir_for(srt_path)
    seg_dir.mkdir(parents=True, exist_ok=True)

    selected, enabled = _select_speaking_segments(items, character_videos,
                                                  start_index, end_index, log)

    if not selected:
        raise RuntimeError("所选区间/角色内没有可合成的说话段落（请为角色配置有效视频）。")

    if log:
        log(f"待合成段落: {len(selected)}（区间 "
            f"{'全部' if start_index <= 0 and end_index <= 0 else f'{start_index}-{end_index}'}）")

    stem = Path(srt_path).stem
    records: List[VideoSegmentRecord] = []
    total = len(selected)
    cursors: Dict[str, int] = {}
    for i, seg in enumerate(selected, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("视频合成已停止")
        pool = enabled[seg.character]
        cursor = cursors.get(seg.character, 0)
        video = pool[cursor % len(pool)]
        cursors[seg.character] = cursor + 1
        out_path = seg_dir / f"{stem}_{_safe_filename(seg.character)}_{seg.seq_no:04d}.mp4"
        if on_progress:
            on_progress(i - 1, total, f"视频分段合成 {i}/{total}: {seg.character} #{seg.seq_no}")
        src_start, src_end = render_segment(
            ffmpeg_path, video, seg.start_seconds, seg.end_seconds, str(out_path),
            log=log, pool=pool, pool_start=cursor)
        records.append(VideoSegmentRecord(
            seq_no=seg.seq_no,
            character=seg.character,
            start_cue_index=seg.start_cue_index,
            end_cue_index=seg.end_cue_index,
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
            source_video=video,
            source_video_start=src_start,
            source_video_end=src_end,
            output_path=str(out_path),
        ))
        if on_progress:
            on_progress(i, total, f"视频分段合成完成 {i}/{total}: {seg.character} #{seg.seq_no}")

    save_records(srt_path, records)
    if log:
        log(f"已保存 {len(records)} 条视频分段记录 -> {app_paths.video_record_file_for(srt_path)}")
    return records


# ---------------------------------------------------------------- 切分计划生成

_PLAN_FPS = 30
_CUT_SAFETY = 0.10   # 每个镜头从源视频多留的余量（秒）：避开源尾帧不足与精准 seek 误差


class _MediaInfoCache:
    def __init__(self, ffmpeg_path: str):
        self.ffmpeg = ffmpeg_path
        self._d: Dict[str, dict] = {}

    def get(self, path: str) -> dict:
        key = str(Path(path).resolve()).lower()
        if key not in self._d:
            dur = probe_duration(self.ffmpeg, path) or 0.0
            size = probe_video_size(self.ffmpeg, path)
            self._d[key] = {"duration": dur, "size": size,
                            "has_audio": probe_has_audio(self.ffmpeg, path)}
        return self._d[key]


def _quantize_cuts(raw: List[Tuple[str, float, float, bool]],
                   fps: int = _PLAN_FPS) -> List[PlanCut]:
    """把 (source, src_start, 原始时长, has_audio) 的镜头按帧数分配时长。

    每个镜头的输出帧数取整后，同一段落的总帧数仍等于 round(段落时长*fps)，
    这样多镜头拼接不会因逐镜头取整累积偏差（ASS 字幕/配音音轨才对得上）。
    """
    raw = [r for r in raw if r[2] > 0.002]
    if not raw:
        return []
    total_frames = max(1, int(round(sum(r[2] for r in raw) * fps)))
    n = len(raw)
    if n > total_frames:
        raw = raw[:total_frames]
        n = len(raw)
    counts = [1] * n
    remain = total_frames - n
    if remain > 0:
        wsum = sum(r[2] for r in raw) or 1.0
        exact = [remain * r[2] / wsum for r in raw]
        add = [int(x) for x in exact]
        left = remain - sum(add)
        order = sorted(range(n), key=lambda i: (exact[i] - add[i]), reverse=True)
        for i in order[:left]:
            add[i] += 1
        counts = [c + a for c, a in zip(counts, add)]
    out: List[PlanCut] = []
    for (src, s0, _rd, has_a), f in zip(raw, counts):
        if f <= 0:
            continue
        out.append(PlanCut(
            source=src,
            src_start=round(float(s0), 3),
            src_end=round(float(s0) + f / float(fps), 3),
            has_audio=bool(has_a),
            frames=int(f)))
    return out


def _plan_cuts_for(pool: List[str], cursor: int, duration: float,
                   info: _MediaInfoCache) -> List[PlanCut]:
    """按旧 render_segment 的规则（单片取中段 40% / 不够就循环 / 片段池轮换）
    算出该段落对应的镜头切点列表，但不渲染任何视频。"""
    n = len(pool)
    duration = float(duration)
    if n <= 0 or duration <= 0.001:
        return []
    raw: List[Tuple[str, float, float, bool]] = []
    if n == 1:
        src = pool[0]
        mi = info.get(src)
        d = float(mi["duration"] or 0.0)
        has_a = bool(mi["has_audio"])
        if d <= 0.05:
            raise RuntimeError(f"无法读取视频时长: {src}")
        usable = d - _CUT_SAFETY
        if usable >= duration:
            extra = max(0.0, usable - duration)
            seek = extra * 0.4 if extra > 0.2 else 0.0
            raw.append((src, seek, duration, has_a))
        else:
            remaining = duration
            guard = 0
            while remaining > 0.002 and guard < 10000:
                guard += 1
                take = min(usable, remaining)
                if take <= 0.002:
                    break
                raw.append((src, 0.0, take, has_a))
                remaining -= take
            if remaining > 0.01:
                raise RuntimeError(f"源视频无法覆盖段落时长: {src}")
    else:
        remaining = duration
        limit = min(400, n * 40)
        i = 0
        while remaining > 0.002 and i < limit:
            cand = pool[(cursor + i) % n]
            i += 1
            mi = info.get(cand)
            d = float(mi["duration"] or 0.0)
            usable = d - _CUT_SAFETY
            if usable <= 0.05:
                continue
            take = min(usable, remaining)
            raw.append((cand, 0.0, take, bool(mi["has_audio"])))
            remaining -= take
        if remaining > 0.05:
            raise RuntimeError(
                f"片段池素材不足：需要 {duration:.2f}s，只拼出 {duration - remaining:.2f}s"
                f"（起始 {pool[cursor % n]}）")
    return _quantize_cuts(raw, _PLAN_FPS)


def plan_segments(srt_path: str,
                  items: List[SubtitleItem],
                  character_videos: Dict[str, CharacterVideoSetting],
                  start_index: int,
                  end_index: int,
                  ffmpeg_path: str,
                  log: Optional[Callable[[str], None]] = None,
                  cancel_event=None,
                  on_progress: Optional[Callable[[int, int, str], None]] = None,
                  ) -> EditPlan:
    """生成切分计划（不渲染视频、不写任何片段文件）。

    只探测各源视频的时长/分辨率并计算每个说话段落该用哪个源视频的哪一段，
    结果写入 record/<字幕名>.vplan.json；点击『合并视频』时由 render_plan 一次成片。
    """
    app_paths.ensure_dirs()
    selected, enabled = _select_speaking_segments(items, character_videos,
                                                  start_index, end_index, log)
    if not selected:
        raise RuntimeError("所选区间/角色内没有可合成的说话段落（请为角色配置有效视频）。")
    if log:
        log(f"规划切分计划: {len(selected)} 段（区间 "
            f"{'全部' if start_index <= 0 and end_index <= 0 else f'{start_index}-{end_index}'}）"
            "，只计算切点不渲染视频…")

    info = _MediaInfoCache(ffmpeg_path)
    segs: List[PlanSegment] = []
    cursors: Dict[str, int] = {}
    total = len(selected)
    timeline = 0.0
    width, height = 0, 0
    for i, seg in enumerate(selected, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("视频合成已停止")
        if on_progress:
            on_progress(i - 1, total, f"规划切分 {i}/{total}: {seg.character} #{seg.seq_no}")
        pool = enabled[seg.character]
        cursor = cursors.get(seg.character, 0)
        cursors[seg.character] = cursor + 1
        base_src = pool[cursor % len(pool)]
        if width <= 0 or height <= 0:
            size = info.get(base_src).get("size")
            if size:
                width, height = int(size[0]), int(size[1])
        cuts = _plan_cuts_for(pool, cursor, seg.duration, info)
        if not cuts:
            continue
        dur = sum(c.duration for c in cuts)
        segs.append(PlanSegment(
            seq_no=seg.seq_no,
            character=seg.character,
            start_cue_index=seg.start_cue_index,
            end_cue_index=seg.end_cue_index,
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
            output_start=round(timeline, 3),
            output_end=round(timeline + dur, 3),
            text=seg.text,
            source_video=base_src,
            cuts=cuts))
        timeline += dur
        if on_progress:
            on_progress(i, total, f"规划切分完成 {i}/{total}: {seg.character} #{seg.seq_no}")

    if not segs:
        raise RuntimeError("没有规划出可用的视频段落（请检查角色关联的视频是否有效）。")
    if width <= 0 or height <= 0:
        width, height = 1920, 1080
    plan = EditPlan(
        srt_path=str(srt_path),
        created_at=datetime.now().isoformat(timespec="seconds"),
        width=int(width), height=int(height), fps=_PLAN_FPS,
        total_duration=round(timeline, 3),
        segments=segs)
    p = save_plan(srt_path, plan)
    n_cuts = sum(len(s.cuts) for s in segs)
    if log:
        log(f"切分计划已生成：{len(segs)} 段 / {n_cuts} 个镜头切点，总时长 {timeline:.2f}s，"
            f"输出 {width}x{height}@{_PLAN_FPS}fps（只写计划文件，不生成视频片段）")
        log(f"切分计划：{p}")
    return plan


def _compose_final(ffmpeg_path: str, merged_video: str, out_path: str,
                   options: RenderOptions, size: Tuple[int, int],
                   log: Optional[Callable[[str], None]] = None) -> None:
    """在已拼接好的无声/原声成片上：烧录字幕 + 叠加右上角水印 + 换配音音轨。"""
    tmp_dir = Path(tempfile.gettempdir()) / f"videocut_post_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        w, h = size
        subs = None
        if options.subtitle_items:
            subs = video_render.build_ass(options.subtitle_items, w, h,
                                          str(tmp_dir / "subs.ass"), log=log)
        wm = None
        if options.watermark is not None and not options.watermark.is_empty():
            wm = video_render.build_watermark_png(options.watermark, w, h,
                                                  str(tmp_dir / "wm.png"), log=log)
        audio = ""
        if options.dubbing_audio:
            if Path(options.dubbing_audio).exists():
                audio = str(options.dubbing_audio)
            elif log:
                log(f"⚠ 未找到合成配音音频，成片保留源视频原声：{options.dubbing_audio}")

        if not subs and not wm:
            # 只换音轨：视频流直接复制，不重新编码
            args = ["-y", "-i", merged_video]
            if audio:
                args += ["-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                         "-shortest", "-movflags", "+faststart", out_path]
            else:
                args = ["-y", "-i", merged_video, "-c", "copy",
                        "-movflags", "+faststart", out_path]
            code, _, err = _run_tool(ffmpeg_path, args, cwd=str(tmp_dir))
            if code != 0:
                raise RuntimeError(f"ffmpeg 成片输出失败\n{_tail(err)}")
            return

        inputs: List[str] = ["-i", merged_video]
        nxt = 1
        wm_idx = None
        audio_idx = None
        if wm:
            inputs += ["-loop", "1", "-i", wm]
            wm_idx = nxt
            nxt += 1
        if audio:
            inputs += ["-i", audio]
            audio_idx = nxt
            nxt += 1

        fc: List[str] = []
        v_label = "[0:v]"
        if subs:
            fc.append(f"[0:v]ass=subs.ass[vsub]")
            v_label = "[vsub]"
        if wm:
            fc.append(f"{v_label}[{wm_idx}:v]overlay=0:0:format=auto:shortest=1[vout]")
            v_label = "[vout]"
        elif not subs:
            fc.append("[0:v]null[vout]")
            v_label = "[vout]"
        if audio:
            fc.append(f"[{audio_idx}:a]apad[aout]")

        args = ["-y", *inputs, "-filter_complex", ";".join(fc), "-map", v_label]
        args += ["-map", "[aout]" if audio else "0:a?"]
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-r", "30"]
        if audio:
            args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        else:
            args += ["-c:a", "copy"]
        args += ["-shortest", "-movflags", "+faststart", out_path]
        if log:
            steps = []
            if subs:
                steps.append("烧录字幕")
            if wm:
                steps.append("叠加水印")
            if audio:
                steps.append("合成配音音轨")
            log(f"[ffmpeg] 成片后期处理：{' + '.join(steps) or '无'}")
        code, _, err = _run_tool(ffmpeg_path, args, cwd=str(tmp_dir))
        if code != 0:
            raise RuntimeError(f"ffmpeg 成片输出失败\n{_tail(err)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------- 按切分计划一次成片

_FILTER_SCRIPT_OPT_CACHE: Dict[str, Optional[str]] = {}
_PLAN_MAX_CMD_CHARS = 24000   # Windows 命令行上限约 32767，留余量
_PLAN_MAX_CUTS = 350


def _filter_script_opt(ffmpeg_path: str) -> Optional[str]:
    """探测当前 ffmpeg 支持的「从文件读 filter_complex」参数写法（新版 -/filter_complex）。"""
    key = str(ffmpeg_path)
    if key in _FILTER_SCRIPT_OPT_CACHE:
        return _FILTER_SCRIPT_OPT_CACHE[key]
    opt: Optional[str] = None
    try:
        _code, out, _err = _run_tool(ffmpeg_path, ["-hide_banner", "-h", "full"])
        text = out or ""
        if "-/filter_complex" in text:
            opt = "-/filter_complex"
        elif "-filter_complex_script" in text:
            opt = "-filter_complex_script"
    except Exception:
        opt = None
    _FILTER_SCRIPT_OPT_CACHE[key] = opt
    return opt


def _cut_input_args(cut: PlanCut) -> List[str]:
    # 多读 0.08s 给 fps/trim 取帧留余量（计划里每个镜头已留了 _CUT_SAFETY 的源尾余量）
    dur = cut.duration
    return ["-ss", f"{float(cut.src_start):.3f}", "-t", f"{dur + 0.08:.3f}", "-i", str(cut.source)]


def _plan_cmd_len(cuts: List[PlanCut]) -> int:
    return sum(sum(len(a) + 1 for a in _cut_input_args(c)) for c in cuts)


def _render_cuts_pass(ffmpeg_path: str, cuts: List[PlanCut], width: int, height: int,
                      out_path: str, work_dir: str, script_name: str,
                      with_original_audio: bool,
                      subs_name: str = "", wm_name: str = "",
                      dubbing_audio: str = "", fps: int = _PLAN_FPS) -> None:
    """用一次 ffmpeg 滤镜图把一批镜头渲染到 out_path（不落任何片段文件）。"""
    if not cuts:
        raise RuntimeError("切分计划为空：没有可渲染的镜头。")
    args: List[str] = ["-y"]
    for cut in cuts:
        if not Path(cut.source).exists():
            raise FileNotFoundError(f"源视频不存在: {cut.source}")
        args += _cut_input_args(cut)
    k = len(cuts)
    nxt = k
    wm_idx = None
    audio_idx = None
    if wm_name:
        args += ["-loop", "1", "-i", wm_name]
        wm_idx = nxt
        nxt += 1
    if dubbing_audio:
        args += ["-i", str(dubbing_audio)]
        audio_idx = nxt
        nxt += 1

    has_audio_cache: Dict[str, bool] = {}
    lines: List[str] = []
    concat_inputs: List[str] = []
    for i, cut in enumerate(cuts):
        d = max(0.001, float(cut.duration))
        nframes = int(cut.frames or round(d * fps)) or 1
        lines.append(
            f"[{i}:v]fps={fps},trim=end_frame={nframes},setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,"
            f"format=yuv420p,settb=AVTB[v{i}]")
        concat_inputs.append(f"[v{i}]")
        if with_original_audio:
            key = str(Path(cut.source).resolve()).lower()
            if key not in has_audio_cache:
                has_audio_cache[key] = probe_has_audio(ffmpeg_path, cut.source)
            if has_audio_cache[key]:
                lines.append(
                    f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS,apad,atrim=duration={d:.6f}[a{i}]")
            else:
                lines.append(
                    f"anullsrc=r=48000:cl=stereo,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"atrim=duration={d:.6f},asetpts=PTS-STARTPTS[a{i}]")
            concat_inputs.append(f"[a{i}]")
    if with_original_audio:
        lines.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=1[vcat][acat]")
    else:
        lines.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=0[vcat]")

    v_label = "[vcat]"
    if subs_name:
        lines.append(f"[vcat]ass={subs_name}[vsub]")
        v_label = "[vsub]"
    if wm_idx is not None:
        lines.append(f"{v_label}[{wm_idx}:v]overlay=0:0:format=auto:shortest=1[vout]")
        v_label = "[vout]"

    if dubbing_audio and audio_idx is not None:
        lines.append(f"[{audio_idx}:a]apad[aout]")
        a_label = "[aout]"
    elif with_original_audio:
        a_label = "[acat]"
    else:
        a_label = ""

    script = ";\n".join(lines)
    (Path(work_dir) / script_name).write_text(script, encoding="utf-8")
    opt = _filter_script_opt(ffmpeg_path)
    if opt:
        args += [opt, script_name]
    else:
        args += ["-filter_complex", script]
    args += ["-map", v_label]
    if a_label:
        args += ["-map", a_label]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-r", str(fps)]
    if a_label:
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    else:
        args += ["-an"]
    if dubbing_audio:
        args += ["-shortest"]
    args += ["-movflags", "+faststart", str(out_path)]
    code, _, err = _run_tool(ffmpeg_path, args, cwd=str(work_dir))
    if code != 0:
        raise RuntimeError(f"ffmpeg 一次成片失败\n{_tail(err)}")


def render_plan(ffmpeg_path: str, plan: EditPlan, out_path: str,
                options: Optional[RenderOptions] = None,
                log: Optional[Callable[[str], None]] = None,
                cancel_event=None) -> str:
    """按切分计划直接从源视频一次成片（含字幕/水印/配音音轨），不产生片段文件。

    常规规模（≤350 个切点且命令行不超长）只跑一遍 ffmpeg：解码各源视频对应区间 →
    滤镜拼接 → 烧字幕/叠水印/换音轨 → 直接写出成片，磁盘只写最终成片。
    切点特别多时自动分批写临时块（系统临时目录、用完即删）再拼接，避免命令行超长。
    """
    app_paths.ensure_dirs()
    segs = list(plan.segments or [])
    if not segs:
        raise RuntimeError("切分计划为空，请重新『生成切分计划』。")
    cuts: List[PlanCut] = []
    for s in segs:
        for c in (s.cuts or []):
            if c.duration > 0.0005:
                cuts.append(c)
    if not cuts:
        raise RuntimeError("切分计划里没有有效的镜头切点，请重新『生成切分计划』。")
    width = int(plan.width or 0) or 1920
    height = int(plan.height or 0) or 1080
    fps = int(plan.fps or 30) or 30
    out_path = str(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.gettempdir()) / f"videoplan_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        subs_name = ""
        wm_name = ""
        if options is not None and options.subtitle_items:
            if video_render.build_ass(options.subtitle_items, width, height,
                                      str(tmp_dir / "subs.ass"), log=log):
                subs_name = "subs.ass"
        if (options is not None and options.watermark is not None
                and not options.watermark.is_empty()):
            if video_render.build_watermark_png(options.watermark, width, height,
                                                 str(tmp_dir / "wm.png"), log=log):
                wm_name = "wm.png"
        audio = ""
        if options is not None and options.dubbing_audio and str(options.dubbing_audio).strip():
            if Path(options.dubbing_audio).exists():
                audio = str(options.dubbing_audio)
            elif log:
                log(f"⚠ 未找到合成配音音频，成片保留源视频原声：{options.dubbing_audio}")

        total_dur = sum(c.duration for c in cuts)
        if log:
            log(f"[计划] 一次成片：{len(segs)} 段 / {len(cuts)} 个镜头切点，"
                f"总时长 {total_dur:.2f}s，输出 {width}x{height}@{fps}fps"
                f"{'（配音音轨 + 字幕 + 水印）' if audio else '（保留源视频原声）'}")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("视频合成已停止")

        need_chunk = (len(cuts) > _PLAN_MAX_CUTS) or (_plan_cmd_len(cuts) > _PLAN_MAX_CMD_CHARS)
        if not need_chunk:
            _render_cuts_pass(ffmpeg_path, cuts, width, height, out_path, str(tmp_dir),
                              "filter.txt", with_original_audio=not audio,
                              subs_name=subs_name, wm_name=wm_name,
                              dubbing_audio=audio, fps=fps)
        else:
            chunks: List[List[PlanCut]] = []
            cur: List[PlanCut] = []
            cur_len = 0
            for c in cuts:
                clen = sum(len(a) + 1 for a in _cut_input_args(c))
                if cur and (len(cur) >= _PLAN_MAX_CUTS
                            or cur_len + clen > _PLAN_MAX_CMD_CHARS):
                    chunks.append(cur)
                    cur, cur_len = [], 0
                cur.append(c)
                cur_len += clen
            if cur:
                chunks.append(cur)
            if log:
                log(f"[计划] 切点较多（{len(cuts)} 个），分 {len(chunks)} 批渲染临时块"
                    "（系统临时目录，用完即删；成片无持久片段文件）")
            chunk_files: List[str] = []
            for idx, ch in enumerate(chunks, 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("视频合成已停止")
                cp = str(tmp_dir / f"chunk_{idx:04d}.mp4")
                _render_cuts_pass(ffmpeg_path, ch, width, height, cp, str(tmp_dir),
                                  f"filter_{idx:04d}.txt",
                                  with_original_audio=not audio, fps=fps)
                chunk_files.append(cp)
            merged_tmp = str(tmp_dir / "merged.mp4")
            merge_videos(ffmpeg_path, chunk_files, merged_tmp, log=None)
            _compose_final(ffmpeg_path, merged_tmp, out_path,
                           options if options is not None else RenderOptions(),
                           (width, height), log=log)

        dur = probe_duration(ffmpeg_path, out_path) or 0.0
        if log:
            log(f"一次成片完成：{len(cuts)} 个剪辑点 / {len(segs)} 段，总时长 {dur:.2f}s -> {out_path}")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def merge_all(srt_path: str, ffmpeg_path: str,
              log: Optional[Callable[[str], None]] = None,
              options: Optional[RenderOptions] = None) -> str:
    """合并全部视频分段为成片。

    优先读取『生成切分计划』产出的 .vplan.json，按计划从源视频一次成片（无片段文件）；
    没有计划时回退旧流程：拼接『分段合成』留下的 mp4 分段。
    options 为空/全部关闭时保留源视频原声；指定 RenderOptions 后可加入配音音轨、
    白字黑边字幕、右上角水印。
    """
    plan = load_plan(srt_path)
    if plan is not None and plan.segments:
        out_path = app_paths.video_output_file_for(srt_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return render_plan(ffmpeg_path, plan, str(out_path), options=options, log=log)

    records = load_records(srt_path)
    if not records:
        raise RuntimeError("没有切分计划或视频分段记录，请先执行『生成切分计划』。")
    files = [r.output_path for r in records if Path(r.output_path).exists()]
    if not files:
        raise RuntimeError("旧记录中的视频片段文件不存在，请点击『生成切分计划』后重新合并。")
    if len(files) != len(records) and log:
        log(f"警告: {len(records) - len(files)} 条记录对应的视频文件缺失，已跳过。")
    out_path = app_paths.video_output_file_for(srt_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_post = bool(options and (
        (options.dubbing_audio and str(options.dubbing_audio).strip())
        or options.subtitle_items
        or (options.watermark is not None and not options.watermark.is_empty())))
    if not use_post:
        merge_videos(ffmpeg_path, files, str(out_path), log=log)
        if log:
            log(f"合并完成 -> {out_path}")
        return str(out_path)

    merged_tmp = Path(tempfile.gettempdir()) / f"videocut_merged_{uuid.uuid4().hex}.mp4"
    try:
        if len(files) == 1:
            shutil.copyfile(files[0], merged_tmp)
        else:
            merge_videos(ffmpeg_path, files, str(merged_tmp), log=None)
        size = probe_video_size(ffmpeg_path, str(merged_tmp)) or (1920, 1080)
        dur = probe_duration(ffmpeg_path, str(merged_tmp)) or 0.0
        if log and dur > 0:
            log(f"成片拼接完成：{len(files)} 段，总时长 {dur:.2f}s，分辨率 {size[0]}x{size[1]}")
        _compose_final(ffmpeg_path, str(merged_tmp), str(out_path),
                       options, size, log=log)
    finally:
        try:
            merged_tmp.unlink(missing_ok=True)
        except Exception:
            pass
    if log:
        log(f"合并完成 -> {out_path}")
    return str(out_path)
