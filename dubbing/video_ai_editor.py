"""AI 剪辑：把一段视频按「谁在说话」切成可直接供视频合成使用的说话片段。

流程：
  1) ffmpeg 抽取 16k 单声道 wav；
  2) 调用语音识别（统一走 asr_engine：OpenAI 兼容接口 / faster-whisper / 本地
     Qwen3-ASR-GGUF / 本地 Parakeet〔默认再用 Nemotron-3 做说话人分离，得到 spk0/spk1…〕，
     可配置，不再写死），得到带说话人标记与时间轴的字幕
     （识别不可用时自动退化为 ffmpeg 静音检测，全部归为 spk0，且无法做文本广告识别）；
  3) 同一说话人连续句子合并为说话轮次 → 按可调片段长度（min/max 秒）拆分 / 补长，
     过短的语气词碎片丢弃；
  4) 广告过滤：内置关键词 / 句式规则打分（赞助、优惠码、下单、折扣…）；
     可选再用本地大模型（llama-server + Qwen3-8B GGUF）复核文案是否广告；
  5) ffmpeg 精确切出片段（每人一个子目录 spk0/、spk1/ ...），再按人物把零散片段
     合并成一个长片 合集/<人物>_合集.mp4，写 clips.json。
     视频合成里把角色关联到对应 spk 子目录（目录即片段池）即可按顺序轮换使用。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import app_paths, asr_engine
from .srt_parser import SubtitleItem, parse as parse_srt

_LOG = Optional[Callable[[str], None]]
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ---------------------------------------------------------------- 数据结构

@dataclass
class AiClip:
    clip_id: int
    speaker: str
    start: float
    end: float
    text: str = ""
    ad: bool = False
    ad_score: float = 0.0
    ad_reason: str = ""
    output_path: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class AiEditOptions:
    min_len: float = 3.0          # 片段最短秒数
    max_len: float = 12.0         # 片段最长秒数
    speakers: int = 0             # 说话人数；0 = 自动
    filter_ads: bool = True       # 关键词/句式规则过滤广告
    use_llm: bool = False         # 本地大模型复核广告
    llm_model: str = ""           # 本地 GGUF 文本模型路径（空 = 自动找）
    asr_dir: str = ""             # （旧）Qwen3-ASR-GGUF 项目目录（空 = 自动探测）
    asr_engine: str = "auto"      # 语音识别引擎：auto | qwen_local | parakeet | http | faster_whisper
    asr_parakeet_dir: str = ""    # 本地 Parakeet 模型目录（空 = 自动探测）
    asr_diarize: bool = True      # Parakeet：用本地 Nemotron-3 做说话人分离（标注 spk0/spk1…）
    asr_diar_model: str = ""      # Nemotron-3 分离模型 .onnx 或其目录（空 = 自动探测）
    asr_api: str = ""             # HTTP 接口地址（…/v1；auto 时本地 Qwen 找不到才用）
    asr_model: str = ""           # HTTP 模型名 / faster-whisper 模型名（空 = 默认）
    asr_language: str = "auto"    # auto | zh | en ...
    srt_path: str = ""            # 已有字幕 SRT（带 [spk0] 角色前缀）：填了就直接用它切，跳过语音识别
    reuse_srt: bool = True        # 语音识别前先找同名字幕（output/asr/<视频名>/…），找到就复用不再重跑 ASR
    gap_merge: float = 0.8        # 同一说话人相邻句间隔 ≤ 该值合并为同一轮次（秒）
    pad: float = 0.15             # 片段首尾留白（不越过相邻说话人，秒）
    target_sec: float = 0.0       # 每个说话人目标时长（秒）；0 = 不限（整片都剪）
    overshoot_sec: float = 60.0   # 达到目标后最多再多保留的补充时长（秒）
    speaker_targets: Tuple[float, ...] = ()   # 各人目标秒数（按说话人 A/B/… 顺序；0/缺失 = 用 target_sec）
    skip_intro_sec: float = 0.0   # 跳过片头（秒）：只从该时间之后取字幕/取中段；0 = 不手动跳过
    skip_outro_sec: float = 0.0   # 跳过片尾（秒）：只取到片尾前该秒数；0 = 到结尾
    auto_skip_intro: bool = True  # 自动跳过开场连续广告/赞助/引导关注段（识别不了就不会跳；不影响手动 skip_intro_sec）


@dataclass
class AiEditResult:
    video: str
    out_dir: str
    asr_used: bool = True
    clips: List[AiClip] = field(default_factory=list)
    speakers: Dict[str, dict] = field(default_factory=dict)
    kept: int = 0
    ads: int = 0


# ---------------------------------------------------------------- 环境探测

def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _ffprobe_for(ffmpeg_path: str) -> str:
    if not ffmpeg_path or ffmpeg_path.strip().lower() == "ffmpeg":
        return "ffprobe"
    sib = Path(ffmpeg_path).resolve().parent / "ffprobe.exe"
    return str(sib) if sib.exists() else "ffprobe"


def probe_duration(ffmpeg_path: str, media: str) -> float:
    try:
        r = subprocess.run(
            [_ffprobe_for(ffmpeg_path), "-v", "error", "-show_entries",
             "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", media],
            capture_output=True, text=True, creationflags=_no_window(), timeout=30)
        if r.returncode == 0:
            return max(0.0, float(r.stdout.strip()))
    except Exception:
        pass
    return 0.0


def has_audio_stream(ffmpeg_path: str, video: str) -> bool:
    """视频是否含音轨（无音轨 → 只能走视觉剪辑）。"""
    try:
        r = subprocess.run(
            [_ffprobe_for(ffmpeg_path), "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", video],
            capture_output=True, text=True, creationflags=_no_window(), timeout=30)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


def find_asr_project(preferred: str = "") -> Optional[Path]:
    """（兼容旧接口）定位本地 Qwen3-ASR-GGUF 项目目录；新代码请用 asr_engine。"""
    return asr_engine.find_qwen_project(preferred)


def _llama_server_exe() -> Optional[Path]:
    base = Path(app_paths.BASE_DIR)
    for rel in (r"qwen3_tts_gguf/inference/bin/llama-server.exe",
                r"qwen3_tts_gguf/inference/bin/llama-cli.exe"):
        p = base / rel
        if p.exists():
            return p
    return None


def find_llm_model(preferred: str = "", asr_dir: Optional[Path] = None) -> Optional[Path]:
    """查找本地 GGUF 文本大模型（优先用户指定；其次 ASR 项目自带的 Qwen3-8B）。"""
    cands: List[Path] = []
    if preferred:
        cands.append(Path(preferred))
    dirs: List[Path] = []
    if asr_dir is not None:
        dirs.append(asr_dir / "model")
    base = Path(app_paths.BASE_DIR)
    dirs += [base / "models", base / "model-base", base.parent / "Qwen3-ASR-GGUF" / "model"]
    for d in dirs:
        try:
            if d.is_dir():
                cands += sorted(d.glob("*8B*.gguf")) + sorted(d.glob("*.gguf"))
        except Exception:
            continue
    seen = set()
    for c in cands:
        try:
            k = str(c.resolve()).lower()
            if k in seen:
                continue
            seen.add(k)
            if c.is_file() and c.stat().st_size > 100 * 1024 * 1024:
                return c
        except Exception:
            continue
    return None


# ---------------------------------------------------------------- 子进程工具

def _stream_run(cmd: List[str], cwd: Optional[str], log: _LOG,
                cancel_event=None, log_filter=None, tag: str = "",
                timeout: float = 3600.0, env: Optional[dict] = None) -> Tuple[int, str]:
    """运行子进程并逐行读取输出（支持取消）；返回 (返回码, 尾部日志文本)。"""
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=_no_window(), env=env)
    lines: deque = deque(maxlen=400)
    t0 = time.time()

    def reader():
        try:
            for ln in proc.stdout:
                lines.append(ln.rstrip("\n"))
                clean = _ANSI_RE.sub("", ln).strip()
                if clean and log and log_filter and log_filter(clean):
                    log(f"{tag}{clean[:200]}")
        except Exception:
            pass

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            try:
                proc.terminate()
            except Exception:
                pass
            break
        if time.time() - t0 > timeout:
            try:
                proc.terminate()
            except Exception:
                pass
            break
        time.sleep(0.1)
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    th.join(timeout=1.0)
    return proc.returncode if proc.returncode is not None else -1, "\n".join(lines)


# ---------------------------------------------------------------- 音频抽取 / 识别

def extract_audio(ffmpeg_path: str, video: str, out_wav: str, log: _LOG = None,
                  cancel_event=None) -> str:
    args = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error", "-i", video,
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_wav]
    if log:
        log(f"[AI剪辑] 抽取音轨：{Path(video).name}")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=_no_window())
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise InterruptedError("AI 剪辑已取消")
        time.sleep(0.1)
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"抽取音轨失败：{err.decode('utf-8', 'replace')[-500:]}")
    return out_wav


def run_asr(asr_dir: Path, audio_path: str, out_dir: str, speakers: int = 0,
            log: _LOG = None, cancel_event=None, timeout: float = 7200.0) -> str:
    """（兼容旧接口）调用本地 Qwen3-ASR-GGUF 识别并返回生成的 SRT 路径；新代码请用 asr_engine。"""
    opts = asr_engine.AsrOptions(engine="qwen_local", qwen_dir=str(asr_dir),
                                 speakers=speakers, timeout=timeout)
    res = asr_engine.transcribe_audio(audio_path, out_dir, opts, log=log,
                                      cancel_event=cancel_event)
    return res.srt_path


def detect_speech_by_silence(ffmpeg_path: str, audio_or_video: str,
                             duration: float, noise_db: int = -35,
                             min_silence: float = 0.45) -> List[SubtitleItem]:
    """无 ASR 时的降级方案：ffmpeg silencedetect 找说话区间，全部归为 spk0。"""
    cmd = [ffmpeg_path, "-hide_banner", "-nostats", "-i", audio_or_video,
           "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", creationflags=_no_window(), timeout=3600)
    starts: List[float] = []
    ends: List[float] = []
    for ln in (r.stderr or "").splitlines():
        m = re.search(r"silence_start:\s*(-?[\d.]+)", ln)
        if m:
            starts.append(max(0.0, float(m.group(1))))
            continue
        m = re.search(r"silence_end:\s*([\d.]+)", ln)
        if m:
            ends.append(float(m.group(1)))
    silences: List[Tuple[float, float]] = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        if e > s:
            silences.append((s, e))
    if not duration:
        duration = ends[-1] if ends else 0.0
    speech: List[Tuple[float, float]] = []
    cur = 0.0
    for s, e in silences:
        if s - cur >= 0.35:
            speech.append((cur, s))
        cur = max(cur, e)
    if duration - cur >= 0.35:
        speech.append((cur, duration))
    items: List[SubtitleItem] = []
    for i, (s, e) in enumerate(speech, 1):
        items.append(SubtitleItem(index=i, start=round(s, 3), end=round(e, 3),
                                  role="spk0", text=""))
    return items


# ---------------------------------------------------------------- 片段规划

def _split_turn_text(turn_items: List[SubtitleItem], a: float, b: float) -> str:
    parts = []
    for it in turn_items:
        mid = (it.start + it.end) / 2.0
        if a <= mid < b or (abs(mid - b) < 1e-6):
            if it.text:
                parts.append(it.text.strip())
    return " ".join(p for p in parts if p)


def build_turns(items: List[SubtitleItem], gap_merge: float = 0.8):
    """同一说话人相邻字幕（间隔 ≤ gap_merge）合并为说话轮次。"""
    ordered = sorted(items, key=lambda it: (it.start, it.index))
    turns = []
    for it in ordered:
        if it.end <= it.start:
            continue
        spk = (it.role or "").strip() or "spk0"
        if turns and turns[-1]["speaker"] == spk and it.start - turns[-1]["end"] <= gap_merge:
            t = turns[-1]
            t["end"] = max(t["end"], it.end)
            t["items"].append(it)
        else:
            turns.append({"speaker": spk, "start": it.start, "end": it.end, "items": [it]})
    return turns


def plan_clips(items: List[SubtitleItem], duration: float,
               min_len: float = 3.0, max_len: float = 12.0,
               gap_merge: float = 0.8, pad: float = 0.15,
               floor: float = 0.0) -> List[AiClip]:
    """把字幕（含说话人）规划为长度在 [min_len, max_len] 的片段列表（尚未切视频）。

    floor: 最早允许的片段起点（秒）。用于跳过片头/片尾时保证首尾留白 pad 不会越过剪切点。
    duration: 允许的最晚终点（秒）；给『跳过片尾』后的上限。
    """
    min_len = max(0.5, float(min_len or 3.0))
    max_len = max(min_len, float(max_len or 12.0))
    floor = max(0.0, float(floor or 0.0))
    turns = build_turns(items, gap_merge=gap_merge)
    if floor > 0:
        turns = [t for t in turns if t["end"] > floor + 0.02]
    if not turns:
        return []
    if duration <= floor:
        duration = max([floor] + [t["end"] for t in turns])

    clips: List[AiClip] = []
    n = len(turns)
    for ti, turn in enumerate(turns):
        prev_end = turns[ti - 1]["end"] if ti > 0 else floor
        next_start = turns[ti + 1]["start"] if ti + 1 < n else duration
        start = max(float(turn["start"]), floor)
        end = float(turn["end"])
        spk = turn["speaker"]
        raw_dur = max(0.0, end - start)
        # 很短的插话/语气词（“嗯/对/啊”）剪出来也没有画面价值，直接丢弃
        if raw_dur < min(2.0, min_len * 0.67):
            continue
        # 先给片段首尾留一点气口（不乱入相邻说话人，也不越过片头/片尾的剪切点）
        lo_lim = max(floor, prev_end + 0.02)
        hi_lim = min(duration, next_start - 0.02) if ti + 1 < n else duration
        if pad > 0:
            start = max(lo_lim, start - pad)
            end = min(hi_lim, end + pad)
        dur = end - start
        if dur > max_len + 1e-6:
            parts = max(2, int(dur // max_len) + (1 if dur % max_len > 1e-6 else 0))
            # 尽量均衡的 n 等分
            piece = dur / parts
            for k in range(parts):
                a = start + k * piece
                b = start + (k + 1) * piece
                txt = _split_turn_text(turn["items"], a, b) or turn["items"][0].text
                clips.append(AiClip(0, spk, round(a, 3), round(b, 3), txt.strip()))
            continue
        if dur < min_len - 1e-6:
            need = min_len - dur
            # 优先向后借相邻空白，再向前借
            avail_after = max(0.0, hi_lim - end)
            add_after = min(need, avail_after)
            end += add_after
            need -= add_after
            if need > 1e-6:
                avail_before = max(0.0, start - lo_lim)
                add_before = min(need, avail_before)
                start -= add_before
                need -= add_before
            dur = end - start
            if dur < max(0.8, min_len * 0.4):
                # 无法补到可接受长度：多是“嗯/对”这类插话，丢弃
                continue
        txt = " ".join(it.text.strip() for it in turn["items"] if it.text.strip())
        clips.append(AiClip(0, spk, round(start, 3), round(end, 3), txt))
    # 按时间排序、消除相邻片段重叠、重新编号
    clips.sort(key=lambda c: (c.start, c.speaker))
    clean: List[AiClip] = []
    for c in clips:
        if clean and c.start < clean[-1].end - 1e-3:
            c.start = round(clean[-1].end, 3)
        if c.end - c.start < 0.5:
            continue
        clean.append(c)
    for i, c in enumerate(clean, 1):
        c.clip_id = i
    return clean


# ---------------------------------------------------------------- 广告识别

_AD_RULES: List[Tuple[re.Pattern, float, str]] = [
    (re.compile(r"(本|这)(期|条|个)?(视频|节目|内容)?.{0,10}(由|感谢).{0,16}(赞助|支持|冠名)"),
     4.0, "赞助口播"),
    (re.compile(r"(赞助|冠名|广告|带个?货|商务合作|品牌方|推广|恰饭|植入)"), 3.0, "广告/推广词"),
    (re.compile(r"(优惠码|折扣码|优惠券|兑换码|专属口令|口令|优惠口令)"), 3.5, "优惠码"),
    (re.compile(r"(领券|满减|立减|限时优惠|限时折扣|包邮|买一送一|半价|特价|打折|折扣|促销)"), 2.5, "促销"),
    (re.compile(r"(下单|抢购|入手|购物车|小黄车|橱窗|商品链接|购买链接|链接在|戳链接|"
                r"点击.{0,6}链接|扫码购买|直播间)"), 2.5, "购买引导"),
    (re.compile(r"(旗舰店|官方店|淘宝|天猫|京东|拼多多|抖音商城|小程序|店铺)"), 1.5, "电商平台"),
    (re.compile(r"(评论区|置顶|粉丝群|公众号|扫码|二维码|链接)"), 1.2, "引流"),
    (re.compile(r"(免费领取|试用装|抽奖|福利|领红包|红包|送福利)"), 1.5, "福利促销"),
    (re.compile(r"(关注|点赞|订阅|收藏|转发|一键三连|三连|打赏|充电)"), 0.8, "引导互动"),
    # 英文口播广告/赞助/引导（英文访谈、播客开场常见）
    (re.compile(r"\b(sponsored by|brought to you by|our sponsor|this (episode|video|show) is sponsored|"
                r"today'?s sponsor|supported by our sponsor)\b", re.IGNORECASE), 4.0, "英文赞助口播"),
    (re.compile(r"\b(promo code|discount code|coupon code|use (the )?code|enter code)\b",
                re.IGNORECASE), 3.5, "英文优惠码"),
    (re.compile(r"\b(link in the (description|show ?notes|comments)|links? (are )?(in|below)|"
                r"check (out )?the (description|show ?notes|links?)|description below)\b",
                re.IGNORECASE), 3.0, "英文链接引导"),
    (re.compile(r"\b(like and subscribe|hit the (bell|subscribe)|subscribe to (the|our|my) channel|"
                r"don'?t forget to subscribe|smash that)\b", re.IGNORECASE), 3.0, "英文订阅引导"),
    (re.compile(r"\b(shop now|buy now|order now|free trial|sign up (today|now)|sale ends|exclusive offer)\b",
                re.IGNORECASE), 3.0, "英文促销"),
    (re.compile(r"\b(limited[- ]time|act now|today only)\b", re.IGNORECASE), 2.0, "英文折扣"),
    (re.compile(r"\d+%\s*off\b", re.IGNORECASE), 2.0, "英文折扣"),
    (re.compile(r"\b(patreon|merchandise|\bmerch\b|affiliate link|use my link)\b", re.IGNORECASE),
     2.0, "英文带货"),
]
_AD_THRESHOLD = 3.0


def score_ad_text(text: str) -> Tuple[float, List[str]]:
    """关键词/句式规则给文案打广告分：返回 (总分, 命中原因列表)。"""
    t = text or ""
    if not t.strip():
        return 0.0, []
    score = 0.0
    reasons: List[str] = []
    for pat, w, name in _AD_RULES:
        m = pat.search(t)
        if m:
            score += w
            reasons.append(f"{name}({m.group(0)[:8]})")
    if re.search(r"\d+\s*元.{0,6}(买|抢|起|包邮)", t):
        score += 1.0
        reasons.append("价格话术")
    return score, reasons


def apply_ad_rules(clips: List[AiClip]) -> None:
    """按规则打分标记广告片段（写回 clip.ad / ad_score / ad_reason）。"""
    for c in clips:
        score, reasons = score_ad_text(c.text)
        c.ad_score = round(score, 2)
        if score >= _AD_THRESHOLD:
            c.ad = True
            c.ad_reason = "规则：" + "、".join(reasons)


_INTRO_SCAN_MAX_SEC = 300.0   # 自动跳过开场广告只扫描前 5 分钟


def detect_intro_ad_cut(items: List[SubtitleItem], duration: float,
                        max_window: float = _INTRO_SCAN_MAX_SEC) -> Tuple[float, str]:
    """自动识别开场连着念的广告/赞助/引导关注段，返回 (应跳过的起点秒, 原因)。

    只基于字幕文本，规则保守（识别不了就返回 0，由用户手动填『跳过片头』）：
      * 只看开头 max_window 秒（默认 300s）；
      * 开头第一句有文本的字幕本身必须命中广告规则，否则视为正文开头、不自动跳；
      * 从这句起连续吞掉广告句（中间极短的“嗯/Yeah”类语气词也跳过），
        切到第一句非广告正文的开始（最多切到扫描窗口）；
      * 连续广告不足 4 秒、或切完没有剩余正文时，不跳。
    """
    if not items or duration <= 0:
        return 0.0, ""
    window = min(float(duration), max(30.0, float(max_window or _INTRO_SCAN_MAX_SEC)))
    ordered = sorted(
        (it for it in items
         if it.end > it.start and it.start < window and (it.text or "").strip()),
        key=lambda it: (it.start, it.end))
    if not ordered:
        return 0.0, ""
    first_score, _ = score_ad_text(ordered[0].text)
    if first_score < _AD_THRESHOLD:
        return 0.0, ""

    ad_count = 0
    ad_secs = 0.0
    ad_reasons: List[str] = []
    last_ad_end = ordered[0].end
    cut: Optional[float] = None
    for it in ordered:
        txt = (it.text or "").strip()
        score, reasons = score_ad_text(txt)
        if score >= _AD_THRESHOLD:
            ad_count += 1
            ad_secs += max(0.0, it.end - it.start)
            last_ad_end = max(last_ad_end, it.end)
            for r in reasons:
                tag = r.split("(")[0]
                if tag not in ad_reasons:
                    ad_reasons.append(tag)
            continue
        # 广告口播中间夹的极短语气词/应和（“嗯”“Yeah”）一并跳过
        dur = max(0.0, it.end - it.start)
        words = len(re.findall(r"[A-Za-z0-9']+|[\u4e00-\u9fff]", txt))
        if dur < 1.5 and words <= 4:
            continue
        cut = float(it.start)
        break
    if cut is None:
        cut = float(last_ad_end)
    if ad_count == 0 or ad_secs < 4.0:
        return 0.0, ""
    if cut > window + 1e-6:
        return 0.0, ""
    # 切完必须还有正文内容
    rest = [it for it in ordered if it.start >= cut - 0.05]
    if not rest:
        return 0.0, ""
    cut = max(0.0, min(cut, float(duration) - 1.0))
    if cut <= 1.0:
        return 0.0, ""
    why = (f"开场连续 {ad_count} 句广告/引导（{'、'.join(ad_reasons[:4]) or '广告'}，"
           f"约 {ad_secs:.0f}s），从 {cut:.1f}s 的正文开始剪")
    return round(cut, 3), why


def _strip_think(text: str) -> str:
    """去掉 Qwen3 思考块（<think>...</think>），只保留最终回答。"""
    s = text or ""
    close = "<" + "/think" + ">"
    if close in s:
        s = s.split(close)[-1]
    s = s.replace("<" + "think" + ">", "")
    s = s.replace("<" + chr(0xFF5C) + "end_of_thinking" + chr(0xFF5C) + ">", "")
    return s.strip()


def _extract_ad_ids(reply: str) -> List[int]:
    s = _strip_think(reply or "")
    s = s.replace("```json", "").replace("```", "")
    ids: List[int] = []
    for m in re.finditer(r"\{[\s\S]*?\}", s):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "ad_ids" in obj:
                for v in obj.get("ad_ids") or []:
                    try:
                        ids.append(int(v))
                    except Exception:
                        pass
                return ids
        except Exception:
            continue
    m = re.search(r"ad_ids[^\[]*\[([^\]]*)\]", s)
    if m:
        for tok in re.findall(r"\d+", m.group(1)):
            ids.append(int(tok))
    return ids


class _LlamaServer:
    """启动/关闭本地 llama-server（OpenAI 兼容接口），用于文案广告复核。"""

    def __init__(self, exe: Path, model: Path, log: _LOG = None):
        self.exe = exe
        self.model = model
        self.log = log
        self.proc: Optional[subprocess.Popen] = None
        self.port = 0

    def start(self, timeout: float = 180.0) -> bool:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        args = [str(self.exe), "-m", str(self.model), "-c", "4096", "-ngl", "99",
                "--host", "127.0.0.1", "--port", str(self.port)]
        if self.log:
            self.log(f"[AI剪辑] 启动本地大模型复核广告：{self.model.name}（端口 {self.port}）…")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,
                                     stdin=subprocess.DEVNULL,
                                     creationflags=_no_window())
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                if self.log:
                    self.log(f"[AI剪辑] 本地大模型启动失败（返回码 {self.proc.returncode}），跳过复核。")
                return False
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        if self.log:
                            self.log(f"[AI剪辑] 本地大模型已就绪（{time.time() - t0:.1f}s）。")
                        return True
            except Exception:
                pass
            time.sleep(0.5)
        if self.log:
            self.log("[AI剪辑] 本地大模型加载超时，跳过复核。")
        return False

    def chat(self, system: str, user: str, max_tokens: int = 384) -> str:
        payload = {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except Exception:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None


_AD_SYSTEM_PROMPT = (
    "你是严谨的视频剪辑助手。给你若干段按编号排列的口播文稿，判断哪些段属于"
    "广告/赞助/带货/推广/引流内容（口播广告、品牌植入、优惠码、购买引导、抽奖关注等）。"
    "只输出一个 JSON 对象，格式：{\"ad_ids\": [编号, ...]}，没有广告就输出 {\"ad_ids\": []}。"
    "不要输出解释、不要输出 Markdown。"
)


def llm_mark_ads(clips: List[AiClip], model: Path, log: _LOG = None,
                 cancel_event=None) -> bool:
    """用本地大模型复核文案是否为广告，命中的片段标记 ad=True。失败返回 False。"""
    exe = _llama_server_exe()
    if exe is None:
        if log:
            log("[AI剪辑] 未找到 llama-server.exe，跳过本地大模型复核。")
        return False
    # 只让大模型看还没被规则判为广告的片段，节省时间
    todo = [c for c in clips if not c.ad and (c.text or "").strip()]
    if not todo:
        return True
    srv = _LlamaServer(exe, Path(model), log=log)
    if not srv.start():
        return False
    ok = False
    try:
        batch: List[AiClip] = []
        size = 0
        batches: List[List[AiClip]] = []
        for c in todo:
            ln = len(c.text) + 8
            if batch and (len(batch) >= 12 or size + ln > 1100):
                batches.append(batch)
                batch, size = [], 0
            batch.append(c)
            size += ln
        if batch:
            batches.append(batch)
        for bi, grp in enumerate(batches, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("AI 剪辑已取消")
            lines = [f"{i}. {(c.text or '').strip()}" for i, c in enumerate(grp, 1)]
            user = ("请判断以下口播文稿中哪些是广告/赞助/带货/推广/引流：\n"
                    + "\n".join(lines) + "\n/no_think")
            try:
                reply = srv.chat(_AD_SYSTEM_PROMPT, user)
            except Exception as e:
                if log:
                    log(f"[AI剪辑] 大模型复核第 {bi}/{len(batches)} 批失败：{e}")
                continue
            ids = _extract_ad_ids(_strip_think(reply))
            for idx in ids:
                if 1 <= idx <= len(grp):
                    c = grp[idx - 1]
                    c.ad = True
                    c.ad_reason = (c.ad_reason + "；" if c.ad_reason else "") + "大模型判定"
            if log:
                log(f"[AI剪辑] 大模型复核 {bi}/{len(batches)} 批："
                    f"判定 {len(ids)}/{len(grp)} 段为广告")
            ok = True
    finally:
        srv.stop()
    return ok


# ---------------------------------------------------------------- 切片段

def cut_clips(ffmpeg_path: str, video: str, clips: List[AiClip], out_dir: str,
              log: _LOG = None, on_progress=None, cancel_event=None) -> None:
    """把保留的片段精确切出到 out_dir/<speaker>/<speaker>_0001.mp4 并回写 output_path。"""
    out = Path(out_dir)
    kept = [c for c in clips if not c.ad]
    seq: Dict[str, int] = {}
    total = len(kept)
    for i, c in enumerate(kept, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("AI 剪辑已取消")
        spk = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]", "_", c.speaker or "spk0") or "spk0"
        folder = out / spk
        folder.mkdir(parents=True, exist_ok=True)
        n = seq.get(spk, 0) + 1
        seq[spk] = n
        target = folder / f"{spk}_{n:04d}.mp4"
        if on_progress:
            on_progress(i - 1, total, f"AI 剪辑切片 {i}/{total}: {spk} "
                                      f"{c.start:.1f}s-{c.end:.1f}s")
        dur = max(0.2, c.end - c.start)
        args = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{max(0.0, c.start):.3f}", "-i", video,
                "-t", f"{dur:.3f}",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-ar", "48000", "-movflags", "+faststart", str(target)]
        flag = _no_window()
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=flag)
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise InterruptedError("AI 剪辑已取消")
            time.sleep(0.08)
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"切片段失败（{spk} {c.start:.1f}-{c.end:.1f}s）："
                f"{err.decode('utf-8', 'replace')[-300:]}")
        c.output_path = str(target)
        if on_progress:
            on_progress(i, total, f"AI 剪辑切片完成 {i}/{total}: {target.name}")


def _concat_line(path: str) -> str:
    p = str(Path(path).resolve()).replace("\\", "/").replace("'", "'\\''")
    return f"file '{p}'"


def _run_ff(args: List[str], cancel_event=None) -> Tuple[int, str]:
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=_no_window())
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise InterruptedError("AI 剪辑已取消")
        time.sleep(0.08)
    _, err = proc.communicate()
    return proc.returncode, err.decode("utf-8", "replace")


def parse_speaker_targets(spec: str) -> Tuple[float, ...]:
    """解析「各人目标时长」文本（单位：分钟）→ 按位置的目标秒数元组（A→人物A、B→人物B…）。

    支持 "1.5,6"（按顺序）、"A=1.5, B=6"、"人物A=1.5;人物B=6"；空串返回 ()（未设置）。
    值 0 表示该人沿用统一的 target_sec（未设则不限）。
    """
    s = str(spec or "").strip()
    if not s:
        return ()
    named: Dict[int, float] = {}
    plain: List[float] = []
    for tok in re.split(r"[,，;；/\s]+", s):
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^(?:人物\s*)?([A-Za-z])\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)$", tok)
        if m:
            try:
                v = float(m.group(2))
            except ValueError:
                continue
            idx = ord(m.group(1).upper()) - 65
            if idx >= 0:
                named[idx] = max(0.0, v) * 60.0
            continue
        try:
            plain.append(max(0.0, float(tok)) * 60.0)
        except ValueError:
            continue
    if named:
        for v in plain:
            i = 0
            while i in named:
                i += 1
            named[i] = v
        n = max(named.keys()) + 1
        return tuple(float(named.get(i, 0.0)) for i in range(n))
    return tuple(plain)


def speaker_target_map(speakers: List[str], speaker_targets: Tuple[float, ...] = (),
                       target_sec: float = 0.0) -> Dict[str, float]:
    """按位置的目标秒数 → {说话人标签: 目标秒数}；0 表示不限。"""
    out: Dict[str, float] = {}
    for i, spk in enumerate(speakers):
        t = 0.0
        if speaker_targets and i < len(speaker_targets):
            t = float(speaker_targets[i] or 0.0)
        if t <= 0:
            t = float(target_sec or 0.0)
        out[spk] = max(0.0, t)
    return out


def trim_clips_to_target(clips: List[AiClip], target_sec: float = 0.0,
                         overshoot_sec: float = 60.0, log: _LOG = None,
                         tag: str = "[AI剪辑]",
                         targets: Optional[Dict[str, float]] = None) -> int:
    """按说话人限制总时长：从早到晚累加，达到目标后只允许多保留 overshoot_sec 的余量。

    原地修改 clips（重编号 clip_id），返回被丢弃的段数。
    targets: {说话人标签: 目标秒数}，可给不同人设不同目标（如主持人 1.5 分钟、嘉宾 6 分钟）；
             某人目标 <= 0 表示该人不限时长。未提供 targets 时所有人统一用 target_sec。
    """
    if target_sec <= 0 and not targets:
        return 0
    by: Dict[str, List[AiClip]] = {}
    for c in clips:
        if not c.ad:
            by.setdefault(c.speaker, []).append(c)
    keep = set()
    dropped = 0
    info: List[str] = []
    for spk, arr in by.items():
        t_sec = float((targets or {}).get(spk, target_sec) or 0.0)
        arr.sort(key=lambda c: c.start)
        if t_sec <= 0:
            keep.update(id(c) for c in arr)
            info.append(f"{spk} {sum(c.duration for c in arr):.0f}s/{len(arr)}段(不限)")
            continue
        acc = 0.0
        kept = 0
        for c in arr:
            if acc >= t_sec - 1e-6 and acc + c.duration > t_sec + overshoot_sec + 1e-6:
                break
            keep.add(id(c))
            acc += c.duration
            kept += 1
        dropped += len(arr) - kept
        info.append(f"{spk} {acc:.0f}s/{kept}段(目标{t_sec:g}s)")
    if dropped:
        clips[:] = [c for c in clips if c.ad or id(c) in keep]
        for i, c in enumerate(clips, 1):
            c.clip_id = i
        if log:
            log(f"{tag} 目标时长：{'、'.join(info)}（补充余量 {overshoot_sec:g}s），"
                f"丢弃多余的 {dropped} 段")
    return dropped


def merge_speaker_clips(ffmpeg_path: str, clips: List[AiClip], out_dir: str,
                        log: _LOG = None, on_progress=None,
                        cancel_event=None) -> Dict[str, str]:
    """把每个说话人零散的片段按时间顺序拼成一个长片：out_dir/合集/<人物>_合集.mp4。

    返回 {speaker: 长片路径}。单段时直接复制一份；拼接优先 -c copy（无损快），失败回退重编码。
    """
    out = Path(out_dir)
    mdir = out / "合集"
    groups: Dict[str, List[AiClip]] = {}
    for c in clips:
        if c.ad or not c.output_path or not Path(c.output_path).exists():
            continue
        groups.setdefault(c.speaker, []).append(c)
    merged: Dict[str, str] = {}
    if not groups:
        return merged
    tmp = Path(tempfile.mkdtemp(prefix="aiedit_merge_"))
    try:
        total = len(groups)
        for gi, (spk, arr) in enumerate(sorted(groups.items()), 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("AI 剪辑已取消")
            arr.sort(key=lambda c: c.start)
            safe = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]", "_", spk or "spk0") or "spk0"
            mdir.mkdir(parents=True, exist_ok=True)
            target = mdir / f"{safe}_合集.mp4"
            if on_progress:
                on_progress(gi - 1, total, f"AI 剪辑：合并 {spk} 的 {len(arr)} 段为长片…")
            base = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error"]
            if len(arr) == 1:
                code, err = _run_ff(base + ["-i", arr[0].output_path, "-c", "copy",
                                            "-movflags", "+faststart", str(target)], cancel_event)
            else:
                lst = tmp / f"{safe}.txt"
                lst.write_text("\n".join(_concat_line(c.output_path) for c in arr), encoding="utf-8")
                code, err = _run_ff(base + ["-f", "concat", "-safe", "0", "-i", str(lst),
                                            "-c", "copy", "-movflags", "+faststart", str(target)],
                                    cancel_event)
                if code != 0:
                    # 个别片段编码参数不完全一致：回退重编码
                    code, err = _run_ff(
                        base + ["-f", "concat", "-safe", "0", "-i", str(lst),
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                                "-pix_fmt", "yuv420p", "-r", "30",
                                "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
                                "-movflags", "+faststart", str(target)], cancel_event)
            if code != 0:
                raise RuntimeError(f"合并 {spk} 片段失败：{err[-300:]}")
            merged[spk] = str(target)
            if log:
                log(f"[AI剪辑] 合并 {spk}：{len(arr)} 段 → 合集/{target.name}"
                    f"（约 {sum(c.duration for c in arr):.1f}s）")
            if on_progress:
                on_progress(gi, total, f"AI 剪辑：{spk} 长片已合并")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return merged


# ---------------------------------------------------------------- 复用已有字幕（跳过 ASR）

def find_subtitle_srt(video: str, out_dir: str = "", explicit: str = "") -> Optional[Path]:
    """找可以直接复用的已有字幕（带 [spk0] 角色前缀的 SRT）。

    查找顺序：
      1. explicit 指定的路径（文件，或目录里第一个 .srt）
      2. ``output/asr/<视频名>/<视频名>.srt``（『语音识别』页的默认输出位置）及其它 .srt
      3. ``<out_dir>/subtitle.srt``（上次 AI 剪辑语音识别留下来的）
      4. 视频同目录 ``<视频名>.srt``
    """
    if explicit:
        p = Path(str(explicit).strip())
        try:
            if p.is_file():
                return p
            if p.is_dir():
                cands = sorted(p.glob("*.srt"))
                if cands:
                    return cands[0]
        except OSError:
            pass
    v = Path(video)
    stem = v.stem
    cands: List[Path] = []
    asr_home = Path(app_paths.OUTPUT_DIR) / "asr" / stem
    cands.append(asr_home / f"{stem}.srt")
    try:
        cands.extend(sorted(asr_home.glob("*.srt")))
    except OSError:
        pass
    if out_dir:
        cands.append(Path(out_dir) / "subtitle.srt")
    cands.append(v.with_suffix(".srt"))
    for c in cands:
        try:
            if c.is_file() and c.stat().st_size > 0:
                return c
        except OSError:
            continue
    return None


def read_srt_items(path, default_role: str = "spk0") -> List[SubtitleItem]:
    """读 SRT → SubtitleItem 列表：``[spk0] ...`` 这类前缀当作角色，没标的归到 default_role。"""
    items: List[SubtitleItem] = []
    for seg in asr_engine.read_srt_segments(str(path)):
        if seg.end <= seg.start or seg.start < 0:
            continue
        role = (seg.speaker or "").strip() or default_role
        items.append(SubtitleItem(index=len(items) + 1, start=float(seg.start),
                                  end=float(seg.end), role=role,
                                  text=(seg.text or "").strip()))
    items.sort(key=lambda x: (x.start, x.end))
    for i, it in enumerate(items, 1):
        it.index = i
    return items


# ---------------------------------------------------------------- 主流程

def ai_edit_video(video: str, out_dir: str, ffmpeg_path: str,
                  options: Optional[AiEditOptions] = None,
                  log: _LOG = None, on_progress=None,
                  cancel_event=None) -> AiEditResult:
    """AI 剪辑主入口：视频 → 各说话人说话片段（视频合成可直接用作角色素材）。"""
    opts = options or AiEditOptions()
    vpath = Path(video)
    if not vpath.exists():
        raise FileNotFoundError(f"视频不存在：{video}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)

    def _p(cur, total, msg):
        if on_progress:
            on_progress(cur, total, msg)

    _p(0, 100, "AI 剪辑：读取视频信息…")
    duration = probe_duration(ffmpeg_path, str(vpath))
    if duration <= 0:
        raise RuntimeError(f"无法读取视频时长：{video}")

    items: List[SubtitleItem] = []
    asr_used = False
    asr_engine_used = ""
    text_source = ""
    engine_name = str(getattr(opts, "asr_engine", "auto") or "auto").strip().lower()
    srt_hint = str(getattr(opts, "srt_path", "") or "").strip()
    srt_file: Optional[Path] = None
    if srt_hint:
        # 明确指定了字幕文件 → 直接复用，不抽音轨、不跑 ASR
        srt_file = Path(srt_hint)
        if not srt_file.is_file():
            raise FileNotFoundError(f"字幕文件不存在：{srt_hint}")
    elif engine_name == "srt":
        # 『已有字幕 SRT』方式：自动找同名/同目录字幕，找不到直接报错（不偷偷重跑 ASR）
        srt_file = find_subtitle_srt(str(vpath), str(out))
        if srt_file is None:
            raise RuntimeError(
                "没找到可复用的字幕（SRT）：请在『字幕文件』里指定路径，或先到『语音识别』页"
                f"识别这个视频（会输出到 output/asr/{vpath.stem}/{vpath.stem}.srt），"
                "也可以把 <视频名>.srt 放到视频同目录。")
    elif bool(getattr(opts, "reuse_srt", True)):
        # 自动/语音识别方式：如果已经有识别好的同名字幕就直接复用，省掉整段 ASR
        srt_file = find_subtitle_srt(str(vpath), str(out))

    if srt_file is not None:
        try:
            items = read_srt_items(srt_file)
        except Exception as e:
            raise RuntimeError(f"读取已有字幕失败：{srt_file}：{e}") from e
        if not items:
            raise RuntimeError(f"字幕文件里没有可用的时间轴条目：{srt_file}")
        asr_engine_used = "srt"
        text_source = "srt"
        if log:
            log(f"[AI剪辑] 复用已有字幕（跳过语音识别）：{srt_file}（{len(items)} 句）")
        _p(5, 100, f"AI 剪辑：复用已有字幕，跳过语音识别（{len(items)} 句）…")
        wav = ""
    else:
        wav = extract_audio(ffmpeg_path, str(vpath), str(work / "audio.wav"),
                            log=log, cancel_event=cancel_event)
        _p(5, 100, "AI 剪辑：抽取音轨完成，开始识别说话人…")

        # 语音识别不再写死本地 Qwen3-ASR：统一走 asr_engine（可配置 qwen_local / http 接口 / faster-whisper）
        asr_opts = asr_engine.AsrOptions(
            engine=engine_name or "auto",
            api_base=str(getattr(opts, "asr_api", "") or asr_engine.DEFAULT_ASR_API),
            model=str(getattr(opts, "asr_model", "") or ""),
            language=str(getattr(opts, "asr_language", "auto") or "auto"),
            speakers=int(opts.speakers or 0),
            qwen_dir=str(opts.asr_dir or ""),
            parakeet_dir=str(getattr(opts, "asr_parakeet_dir", "") or ""),
            diarize=bool(getattr(opts, "asr_diarize", True)),
            diar_model=str(getattr(opts, "asr_diar_model", "") or ""),
        )
        try:
            res = asr_engine.transcribe_audio(wav, str(work), asr_opts, log=log,
                                              cancel_event=cancel_event,
                                              ffmpeg_path=ffmpeg_path, stem="audio")
            items = [SubtitleItem(index=i, start=s.start, end=s.end,
                                  role=(s.speaker or "spk0"), text=s.text)
                     for i, s in enumerate(res.segments, 1)]
            asr_used = bool(items)
            asr_engine_used = res.engine
            if items:
                text_source = "asr"
                # 留一份字幕到输出目录：下次点『已有字幕』或『自动』就能直接复用，不用再跑一遍 ASR
                try:
                    if res.srt_path and Path(res.srt_path).is_file():
                        shutil.copyfile(res.srt_path, out / "subtitle.srt")
                except Exception:
                    pass
            elif log:
                log("[AI剪辑] 语音识别没有返回文本，降级为静音检测。")
        except InterruptedError:
            raise
        except Exception as e:
            if log:
                log(f"[AI剪辑] 语音识别不可用，降级为静音检测：{e}")
    if not items:
        raw = detect_speech_by_silence(ffmpeg_path, wav or str(work / "audio.wav"), duration)
        items = [SubtitleItem(index=i.index, start=i.start, end=i.end,
                              role="spk0", text="") for i in raw]
        text_source = "silence"
        if log:
            log(f"[AI剪辑] 静音检测得到 {len(items)} 段说话区间。")
    if not items:
        raise RuntimeError("视频里没有检测到说话内容。")
    _p(45, 100, f"AI 剪辑：识别到 {len(items)} 句，正在按片段长度规划…")
    has_text = any((it.text or "").strip() for it in items)

    # ---- 剪辑范围：跳过片头/片尾（取中段），避免把开场无关广告剪入 ----
    skip_intro = max(0.0, float(getattr(opts, "skip_intro_sec", 0.0) or 0.0))
    skip_outro = max(0.0, float(getattr(opts, "skip_outro_sec", 0.0) or 0.0))
    clip_lo = min(skip_intro, duration)
    auto_cut, auto_why = 0.0, ""
    if clip_lo <= 0 and bool(getattr(opts, "auto_skip_intro", True)) and has_text:
        auto_cut, auto_why = detect_intro_ad_cut(items, duration)
        if auto_cut > 0:
            clip_lo = auto_cut
            if log:
                log(f"[AI剪辑] 自动跳过开场无关段：{auto_why}")
    clip_hi = duration - skip_outro if skip_outro > 0 else duration
    if clip_lo > 1e-6 or clip_hi < duration - 1e-6:
        if clip_hi - clip_lo < 1.0:
            raise RuntimeError(
                f"剪辑范围无效：跳过片头 {clip_lo:.1f}s + 跳过片尾 {skip_outro:.1f}s "
                f"后没有剩余内容（视频共 {duration:.1f}s）")
        ranged: List[SubtitleItem] = []
        for it in items:
            if it.end <= clip_lo + 0.05 or it.start >= clip_hi - 0.05:
                continue
            st, en = max(it.start, clip_lo), min(it.end, clip_hi)
            if en - st < 0.2:
                continue
            ranged.append(SubtitleItem(index=len(ranged) + 1, start=st, end=en,
                                       role=it.role, text=it.text))
        items = ranged
        if log:
            log(f"[AI剪辑] 剪辑范围：{clip_lo:.1f}s ~ {clip_hi:.1f}s（视频共 {duration:.1f}s，"
                f"跳过片头 {clip_lo:.1f}s、片尾 {max(0.0, duration - clip_hi):.1f}s）")
        if not items:
            raise RuntimeError("跳过片头/片尾后没有剩余的字幕内容，请调小跳过时间。")

    clips = plan_clips(items, clip_hi, min_len=opts.min_len, max_len=opts.max_len,
                       gap_merge=opts.gap_merge, pad=opts.pad, floor=clip_lo)
    if not clips:
        raise RuntimeError("没有规划出可用片段（请调小最短片段时长，或检查跳过片头/片尾是否过多）。")

    if opts.filter_ads:
        apply_ad_rules(clips)
        if opts.use_llm and has_text:
            model = find_llm_model(opts.llm_model, asr_engine.find_qwen_project(opts.asr_dir))
            if model is None:
                if log:
                    log("[AI剪辑] 未找到本地 GGUF 语言模型，跳过本地大模型复核。")
            else:
                try:
                    llm_mark_ads(clips, model, log=log, cancel_event=cancel_event)
                except InterruptedError:
                    raise
                except Exception as e:
                    if log:
                        log(f"[AI剪辑] 本地大模型复核出错，已跳过：{e}")
        elif opts.use_llm and not has_text:
            if log:
                log("[AI剪辑] 没有字幕文本，无法用大模型复核广告。")
    for c in clips:
        if c.ad and log:
            log(f"[AI剪辑] 过滤广告片段 #{c.clip_id}（{c.speaker} {c.start:.1f}-{c.end:.1f}s）："
                f"{c.ad_reason} | {c.text[:40]}")

    spk_order = sorted({c.speaker for c in clips if not c.ad})
    tmap = speaker_target_map(spk_order, tuple(getattr(opts, "speaker_targets", ()) or ()),
                              opts.target_sec)
    trim_clips_to_target(clips, opts.target_sec, opts.overshoot_sec, log=log, targets=tmap)

    _p(50, 100, "AI 剪辑：开始切片段…")
    cut_clips(ffmpeg_path, str(vpath), clips, str(out), log=log,
              on_progress=on_progress, cancel_event=cancel_event)

    _p(96, 100, "AI 剪辑：把各说话人的片段合并成长片…")
    merged = merge_speaker_clips(ffmpeg_path, clips, str(out), log=log,
                                 on_progress=(lambda cur, tot, msg: on_progress(
                                     96 + int(4 * cur / max(1, tot)), 100, msg)) if on_progress else None,
                                 cancel_event=cancel_event)

    speakers: Dict[str, dict] = {}
    for c in clips:
        if c.ad:
            continue
        sp = speakers.setdefault(c.speaker, {"count": 0, "dir": "", "duration": 0.0, "merged": ""})
        sp["count"] += 1
        sp["duration"] += c.duration
        if c.output_path:
            sp["dir"] = str(Path(c.output_path).parent)
    for spk, sp in speakers.items():
        sp["merged"] = merged.get(spk, "")
    result = AiEditResult(video=str(vpath), out_dir=str(out), asr_used=asr_used,
                          clips=clips, speakers=speakers,
                          kept=sum(1 for c in clips if not c.ad),
                          ads=sum(1 for c in clips if c.ad))
    meta = {
        "source_video": str(vpath),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "asr_used": asr_used,
        "asr_engine_used": asr_engine_used,
        "text_source": text_source or "",
        "srt_source": str(srt_file) if srt_file is not None else "",
        "clip_range": {
            "start_sec": round(clip_lo, 3),
            "end_sec": round(clip_hi, 3),
            "manual_skip_intro_sec": round(skip_intro, 3),
            "manual_skip_outro_sec": round(skip_outro, 3),
            "auto_intro_cut_sec": round(auto_cut, 3),
            "auto_intro_reason": auto_why,
        },
        "options": asdict(opts),
        "speakers": speakers,
        "clips": [asdict(c) for c in clips],
    }
    (out / "clips.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    try:
        shutil.rmtree(work, ignore_errors=True)
    except Exception:
        pass
    if log:
        parts = ", ".join(f"{k}: {v['count']} 段" for k, v in sorted(speakers.items()))
        log(f"[AI剪辑] 完成：共 {len(clips)} 段，保留 {result.kept} 段"
            f"（{parts or '无'}），过滤广告 {result.ads} 段；长片已合并到 {out / '合集'} → {out}")
    _p(100, 100, f"AI 剪辑完成：保留 {result.kept} 段，过滤广告 {result.ads} 段")
    return result
