"""语音识别（ASR）统一封装：可插拔后端，供「语音识别」独立页面与 AI 剪辑共用。

不再写死本地 Qwen3-ASR-GGUF 项目；后端可选：

  - ``qwen_local``      本地 Qwen3-ASR-GGUF 项目（transcribe.py，自带说话人分离）
  - ``http``            OpenAI 兼容 ``POST {base}/audio/transcriptions`` 接口
                        （faster-whisper-server / whisper.cpp server / speaches / vLLM / 云端 API）
                        长音频按 10 分钟自动分段再合并时间轴（避开 25MB 上传上限）
  - ``parakeet``        本地 Parakeet TDT 0.6B v3（sherpa-onnx，int8 ≈ 640MB，CPU 约 9× 实时）
                        英语/25 种欧洲语言，准确率明显高于 Whisper large-v3-turbo。
                        默认搭配本地 Nemotron-3 说话人分离（单模型 int8 ≈ 104MB，最多 8 人、
                        支持重叠说话，纯 Python 驱动 onnxruntime）：识别结果自动标注 spk0/spk1…
                        并写入 SRT 的 ``[spk0]`` 前缀；可由 ``diarize`` / ``diar_model`` 控制
  - ``faster_whisper``  本地 faster-whisper（需 ``pip install faster-whisper``）
  - ``auto``            自动：语言=en 且本地有 Parakeet 用 parakeet；否则本地 Qwen3-ASR 项目 →
                        配置了接口地址则走 http → 本地 Parakeet → 已装 faster-whisper → http

统一产出：``AsrSegment`` 列表（start/end/text/speaker）+ SRT（带 ``[角色]`` 前缀）+ TXT + JSON。
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import app_paths
from .srt_parser import SubtitleItem, parse as parse_srt

_LOG = Optional[Callable[[str], None]]
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
DEFAULT_ASR_API = "http://127.0.0.1:8000/v1"

# 引擎显示名（配置值 <-> 中文标签由界面自行维护，这里用于日志）
ENGINE_LABELS: Dict[str, str] = {
    "auto": "自动",
    "qwen_local": "本地 Qwen3-ASR-GGUF 项目",
    "parakeet": "本地 Parakeet（英语/欧洲语）",
    "http": "OpenAI 兼容语音识别接口",
    "faster_whisper": "本地 faster-whisper",
}


# ---------------------------------------------------------------- 数据结构

@dataclass
class AsrOptions:
    engine: str = "auto"                 # auto | qwen_local | parakeet | http | faster_whisper
    api_base: str = DEFAULT_ASR_API      # http 引擎：接口地址（…/v1）
    api_key: str = ""                    # http 引擎：可选 Bearer Token
    model: str = ""                      # http：模型名（可空）；faster_whisper：模型名/大小
    language: str = "auto"               # auto | zh | en | ...
    speakers: int = 0                    # 0 = 自动；>0 时：Qwen 分离直接指定人数，Nemotron 分离作为人数上限（多出的合并到最相近说话人）
    qwen_dir: str = ""                   # qwen_local：项目目录（空 = 自动探测）
    parakeet_dir: str = ""               # parakeet：模型目录（空 = 自动探测 models/asr/…，也接受上一级目录）
    diarize: bool = True                 # parakeet：是否做说话人分离（Nemotron-3；默认开，模型缺失时自动跳过）
    diar_model: str = ""                 # parakeet：Nemotron-3 分离模型 .onnx 或其所在目录（空 = 自动探测）
    num_threads: int = 0                 # parakeet：0 = 自动（min(8, CPU 核数)）
    device: str = "auto"                 # faster_whisper：auto / cuda / cpu
    compute_type: str = ""               # faster_whisper：空 = 自动（cuda→float16，cpu→int8）
    chunk_sec: float = 600.0             # http 长音频分段长度（秒）
    parakeet_chunk_sec: float = 30.0     # parakeet 识别分段长度（秒）；Parakeet 编码器吃不下几百秒的单段
                                         # （>~600s 会报 self_attn/Add 广播维度错误，且长段慢很多），上限 60s
    timeout: float = 7200.0              # 单段/整体超时（秒）


@dataclass
class AsrSegment:
    start: float
    end: float
    text: str
    speaker: str = ""


@dataclass
class AsrResult:
    engine: str = ""
    model: str = ""
    language: str = ""
    duration: float = 0.0
    segments: List[AsrSegment] = field(default_factory=list)
    srt_path: str = ""
    txt_path: str = ""
    json_path: str = ""
    audio_path: str = ""

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments if s.text)


# ---------------------------------------------------------------- 基础工具

def _no_window() -> int:
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _ffprobe_for(ffmpeg_path: str) -> str:
    p = Path(str(ffmpeg_path or "ffmpeg"))
    stem = p.stem.lower()
    if stem.startswith("ffmpeg"):
        cand = p.with_name(p.name.replace("ffmpeg", "ffprobe"))
        try:
            if cand.exists():
                return str(cand)
        except Exception:
            pass
        if p.parent != Path("."):
            cand2 = p.parent / ("ffprobe" + (p.suffix or ".exe"))
            try:
                if cand2.exists():
                    return str(cand2)
            except Exception:
                pass
        return "ffprobe"
    return "ffprobe"


def probe_duration(ffmpeg_path: str, media: str) -> float:
    try:
        r = subprocess.run(
            [_ffprobe_for(ffmpeg_path), "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", media],
            capture_output=True, text=True, creationflags=_no_window(), timeout=30)
        return float((r.stdout or "").strip().splitlines()[0])
    except Exception:
        return 0.0


def has_audio_stream(ffmpeg_path: str, media: str) -> bool:
    """文件是否含音轨。"""
    try:
        r = subprocess.run(
            [_ffprobe_for(ffmpeg_path), "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", media],
            capture_output=True, text=True, creationflags=_no_window(), timeout=30)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


def extract_wav(ffmpeg_path: str, media: str, out_wav: str,
                log: _LOG = None, cancel_event=None) -> str:
    """抽取 16k 单声道 wav（语音识别统一输入）。"""
    if log:
        log(f"[ASR] 抽取音轨：{Path(media).name}")
    args = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error", "-i", media,
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_wav]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=_no_window())
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            try:
                proc.terminate()
            except Exception:
                pass
            raise InterruptedError("语音识别已取消")
        time.sleep(0.1)
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"抽取音轨失败：{err.decode('utf-8', 'replace')[-500:]}")
    return out_wav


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


# ---------------------------------------------------------------- 输出写盘

def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def write_srt(segments: List[AsrSegment], path: str, with_speaker: bool = True) -> str:
    lines: List[str] = []
    for i, seg in enumerate(segments, 1):
        text = (seg.text or "").strip()
        if not text:
            continue
        if with_speaker and seg.speaker:
            text = f"[{seg.speaker}] {text}"
        lines.append(str(i))
        lines.append(f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}")
        lines.append(text)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return path


def write_txt(result: AsrResult, path: str) -> str:
    lines: List[str] = []
    for seg in result.segments:
        t = (seg.text or "").strip()
        if not t:
            continue
        spk = f"[{seg.speaker}] " if seg.speaker else ""
        lines.append(f"[{_fmt_ts(seg.start)}] {spk}{t}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def read_srt_segments(path: str) -> List[AsrSegment]:
    items: List[SubtitleItem] = parse_srt(path)
    out: List[AsrSegment] = []
    for it in items:
        spk = (it.role or "").strip()
        if spk in ("默认", "default"):
            spk = ""
        out.append(AsrSegment(start=float(it.start), end=float(it.end),
                              text=(it.text or "").strip(), speaker=spk))
    return out


# ---------------------------------------------------------------- 引擎选择

def find_qwen_project(preferred: str = "") -> Optional[Path]:
    """定位本地 Qwen3-ASR-GGUF 项目目录（含 transcribe.py 与 model 目录）。"""
    candidates: List[Path] = []
    if preferred:
        candidates.append(Path(preferred))
    env = os.environ.get("QWEN3_ASR_DIR", "").strip()
    if env:
        candidates.append(Path(env))
    base = Path(app_paths.BASE_DIR)
    candidates += [
        base.parent / "Qwen3-ASR-GGUF",
        base / "Qwen3-ASR-GGUF",
        Path(r"D:/code/Qwen3-ASR-GGUF"),
        Path.home() / "Qwen3-ASR-GGUF",
    ]
    for c in candidates:
        try:
            if (c / "transcribe.py").exists() and (c / "model").is_dir():
                return c.resolve()
        except Exception:
            continue
    return None


def _qwen_python(asr_dir: Path) -> str:
    for rel in (r".venv/Scripts/python.exe", r"venv/Scripts/python.exe",
                r".venv/bin/python", r"venv/bin/python"):
        p = asr_dir / rel
        if p.exists():
            return str(p)
    return "python"


def _has_faster_whisper() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("faster_whisper") is not None
    except Exception:
        return False


def _has_sherpa() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("sherpa_onnx") is not None
    except Exception:
        return False


def parakeet_files(model_dir: Path) -> Optional[Dict[str, str]]:
    """识别一个 Parakeet sherpa-onnx 模型目录里的文件；不是则返回 None。"""
    try:
        d = Path(model_dir)
        if not d.is_dir():
            return None
        enc = sorted(d.glob("encoder*.onnx"))
        dec = sorted(d.glob("decoder*.onnx"))
        joi = sorted(d.glob("joiner*.onnx"))
        tok = d / "tokens.txt"
        if not (enc and dec and joi and tok.exists()):
            return None

        def _pick(lst: List[Path]) -> str:
            for p in lst:
                if "int8" in p.name.lower():
                    return str(p)
            return str(lst[0])

        ort = d / "ort.config"
        return {
            "dir": str(d),
            "encoder": _pick(enc),
            "decoder": _pick(dec),
            "joiner": _pick(joi),
            "tokens": str(tok),
            "ort_config": str(ort) if ort.exists() else "",
        }
    except Exception:
        return None


def find_parakeet_dir(preferred: str = "") -> Optional[Path]:
    """定位本地 Parakeet 模型目录（含 encoder/decoder/joiner .onnx 与 tokens.txt）。"""
    raw: List[Path] = []
    if preferred:
        raw.append(Path(preferred))
    env = os.environ.get("PARAKEET_DIR", "").strip()
    if env:
        raw.append(Path(env))
    base = Path(app_paths.BASE_DIR)
    asr_home = base / "models" / "asr"
    raw += [
        asr_home / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        asr_home / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        asr_home,
    ]
    cands: List[Path] = []
    for c in raw:
        try:
            cands.append(c)
            if c.is_dir():
                cands.extend(sorted(p for p in c.iterdir() if p.is_dir()))
        except Exception:
            continue
    for root in (Path(r"D:/code/Qwen3-TTS-GGUF/models/asr"), Path.home() / "models" / "asr"):
        try:
            if root.is_dir():
                cands.extend(sorted(p for p in root.iterdir() if p.is_dir()))
        except Exception:
            continue
    seen = set()
    for c in cands:
        try:
            key = str(c.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            if parakeet_files(c) is not None:
                return c.resolve()
        except Exception:
            continue
    return None


def resolve_engine(opts: AsrOptions) -> str:
    """把 auto / 别名归一成具体引擎名。"""
    e = (opts.engine or "auto").strip().lower()
    if e in ("qwen_local", "http", "faster_whisper", "parakeet"):
        return e
    if e in ("whisper", "faster-whisper", "fw"):
        return "faster_whisper"
    if e in ("qwen", "qwen3", "qwen_asr", "qwen3-asr"):
        return "qwen_local"
    if e in ("openai", "api", "server", "endpoint"):
        return "http"
    if e in ("sherpa", "sherpa_onnx", "sherpa-onnx", "nemo", "parakeet_tdt", "parakeet-tdt"):
        return "parakeet"
    # auto：语言=en 且有本地 Parakeet → 用 Parakeet（英文更准）；否则
    #       本地 Qwen3-ASR 项目 → 接口地址 → 本地 Parakeet → faster-whisper → http
    lang = (opts.language or "").strip().lower()
    pk = _has_sherpa() and find_parakeet_dir(opts.parakeet_dir) is not None
    if lang in ("en", "english") and pk:
        return "parakeet"
    if find_qwen_project(opts.qwen_dir) is not None:
        return "qwen_local"
    if lang in ("", "auto") and pk:
        return "parakeet"
    if (opts.api_base or "").strip():
        return "http"
    if _has_faster_whisper():
        return "faster_whisper"
    if pk:
        return "parakeet"
    return "http"


# ---------------------------------------------------------------- OpenAI 兼容 HTTP 后端

def api_root(api: str) -> str:
    """把用户填的地址规整成 …/v1 形式（兼容只填 host:port / 填完整 transcriptions 地址）。"""
    b = (api or "").strip().rstrip("/")
    if not b:
        b = DEFAULT_ASR_API
    if not re.match(r"^https?://", b, re.I):
        b = "http://" + b
    for suf in ("/audio/transcriptions", "/transcriptions"):
        if b.endswith(suf):
            b = b[: -len(suf)].rstrip("/")
    if not re.search(r"/v\d+$", b):
        b += "/v1"
    return b


def list_models(api: str, api_key: str = "", timeout: float = 6.0) -> List[str]:
    """GET {base}/models，返回模型 id 列表（用于界面「检测」按钮）。"""
    url = api_root(api) + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        raise RuntimeError(
            f"连不上语音识别接口 {url}：{e}\n"
            "请确认服务已启动（如 faster-whisper-server / whisper.cpp server / speaches）。")
    out: List[str] = []
    for m in (data.get("data") or []) if isinstance(data, dict) else []:
        if isinstance(m, dict) and m.get("id"):
            out.append(str(m["id"]))
    return out


def _multipart(fields: List[Tuple[str, str]], file_path: Path) -> Tuple[bytes, str]:
    boundary = "----wb" + secrets.token_hex(12)
    chunks: List[bytes] = []
    for k, v in fields:
        if v is None or str(v) == "":
            continue
        chunks.append(
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
             f"{v}\r\n").encode("utf-8"))
    fn = file_path.name.replace('"', "_")
    chunks.append(
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
         f"filename=\"{fn}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode("utf-8"))
    chunks.append(file_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _post_transcription(url: str, wav: Path, fields: List[Tuple[str, str]],
                        api_key: str, timeout: float) -> Tuple[int, bytes, str]:
    body, ctype = _multipart(fields, wav)
    headers = {"Content-Type": ctype, "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(getattr(r, "status", 200)), r.read(), str(r.headers.get("Content-Type", ""))
    except urllib.error.HTTPError as e:
        try:
            data = e.read()
        except Exception:
            data = b""
        return int(e.code), data, str(e.headers.get("Content-Type", "") if e.headers else "")


_TS_RE = re.compile(
    r"(\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})[^\n]*\n(.*?)(?=\n\s*\n|\Z)",
    re.S)


def _ts_sec(s: str) -> float:
    parts = s.replace(",", ".").split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def _parse_srt_text(text: str) -> List[AsrSegment]:
    out: List[AsrSegment] = []
    for m in _TS_RE.finditer(text or ""):
        try:
            a, b = _ts_sec(m.group(1)), _ts_sec(m.group(2))
        except Exception:
            continue
        body = re.sub(r"\s+", " ", (m.group(3) or "").strip())
        if body:
            out.append(AsrSegment(a, b, body))
    return out


def _parse_transcription_body(body: bytes, duration: float) -> Tuple[List[AsrSegment], str]:
    text = body.decode("utf-8", "replace")
    try:
        data = json.loads(text)
    except Exception:
        return _parse_srt_text(text), ""
    if not isinstance(data, dict):
        return _parse_srt_text(text), ""
    lang = str(data.get("language") or "")
    segs: List[AsrSegment] = []
    raw = data.get("segments")
    if isinstance(raw, list):
        for s in raw:
            if not isinstance(s, dict):
                continue
            t = str(s.get("text") or "").strip()
            if not t:
                continue
            try:
                a = float(s.get("start", 0.0) or 0.0)
                b = float(s.get("end", a) if s.get("end") is not None else a)
            except (TypeError, ValueError):
                a, b = 0.0, 0.0
            if b <= a:
                b = a + 0.5
            segs.append(AsrSegment(a, b, t))
    if not segs and data.get("text"):
        t = str(data.get("text") or "").strip()
        if t:
            segs.append(AsrSegment(0.0, max(0.5, duration), t))
    return segs, lang


def _split_wav(ffmpeg_path: str, wav: Path, chunk_sec: float,
               cancel_event=None) -> List[Tuple[Path, float, float]]:
    """把长 wav 按 chunk_sec 切成多段（-c copy，无重编码）；返回 [(路径, 起点, 时长)]。"""
    dur = probe_duration(ffmpeg_path, str(wav))
    if dur <= 0 or chunk_sec <= 0 or dur <= chunk_sec + 1.0:
        return [(wav, 0.0, dur)]
    tmp = Path(tempfile.mkdtemp(prefix="asr_chunks_"))
    parts: List[Tuple[Path, float, float]] = []
    n = int(math.ceil(dur / chunk_sec))
    for i in range(n):
        a = i * chunk_sec
        length = min(chunk_sec, dur - a)
        if length <= 0.2:
            break
        out = tmp / f"chunk_{i:03d}.wav"
        cmd = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
               "-ss", f"{a:.3f}", "-t", f"{length:.3f}", "-i", str(wav),
               "-c", "copy", str(out)]
        r = subprocess.run(cmd, capture_output=True, creationflags=_no_window(), timeout=600)
        if r.returncode != 0 or not out.exists():
            shutil.rmtree(tmp, ignore_errors=True)
            raise RuntimeError(f"音频分段失败：{r.stderr.decode('utf-8', 'replace')[-300:]}")
        if cancel_event is not None and cancel_event.is_set():
            shutil.rmtree(tmp, ignore_errors=True)
            raise InterruptedError("语音识别已取消")
        parts.append((out, a, length))
    return parts


def _run_http(wav: Path, opts: AsrOptions, log: _LOG = None,
              on_progress=None, cancel_event=None,
              ffmpeg_path: str = "ffmpeg") -> Tuple[List[AsrSegment], str]:
    base = api_root(opts.api_base)
    url = base + "/audio/transcriptions"
    api_key = (opts.api_key or "").strip()
    lang = (opts.language or "auto").strip()
    lang_field = "" if lang.lower() in ("", "auto") else lang
    parts = _split_wav(ffmpeg_path, wav, float(opts.chunk_sec or 600.0), cancel_event)
    tmp_dir = parts[0][0].parent if len(parts) > 1 else None
    segs: List[AsrSegment] = []
    detected = ""
    if log:
        log(f"[ASR] 接口 {url}（模型 {opts.model or '默认'}，"
            + (f"分 {len(parts)} 段发送）" if len(parts) > 1 else "整段发送）"))
    try:
        for i, (path, offset, length) in enumerate(parts, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("语音识别已取消")
            if on_progress:
                on_progress(int(100 * (i - 1) / len(parts)), 100,
                            f"语音识别：发送第 {i}/{len(parts)} 段（{length:.0f}s）…")
            base_fields: List[Tuple[str, str]] = [
                ("temperature", "0"),
            ]
            if opts.model:
                base_fields.append(("model", str(opts.model).strip()))
            if lang_field:
                base_fields.append(("language", lang_field))
            attempts = [
                base_fields + [("response_format", "verbose_json")],
                base_fields + [("response_format", "srt")],
                [f for f in base_fields if f[0] != "model"] + [("response_format", "json")],
            ]
            got = False
            last_err = ""
            for ai, fields in enumerate(attempts):
                code, body, _ctype = _post_transcription(url, path, fields, api_key,
                                                         float(opts.timeout or 7200.0))
                if code == 200:
                    part_segs, part_lang = _parse_transcription_body(body, length)
                    if part_lang and not detected:
                        detected = part_lang
                    if part_segs:
                        for s in part_segs:
                            segs.append(AsrSegment(round(s.start + offset, 3),
                                                   round(s.end + offset, 3), s.text, s.speaker))
                        got = True
                        break
                    last_err = "接口返回 200 但没有可解析的文本"
                else:
                    msg = body.decode("utf-8", "replace")[:300]
                    last_err = f"HTTP {code}：{msg}"
                    if log:
                        log(f"[ASR] 第 {i} 段请求失败（{last_err}）"
                            + ("，尝试降级格式…" if ai < len(attempts) - 1 else ""))
                    # 4xx（请求格式/模型名）才值得换格式重试；401/403 表示鉴权失败，直接报错
                    if code in (401, 403):
                        break
            if not got:
                raise RuntimeError(f"语音识别接口 {url} 调用失败：{last_err}")
        if on_progress:
            on_progress(100, 100, "语音识别：接口返回完成")
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return segs, detected


# ---------------------------------------------------------------- 本地 Qwen3-ASR-GGUF 后端

def _run_qwen_local(wav: Path, out_dir: Path, opts: AsrOptions, log: _LOG = None,
                    cancel_event=None) -> Tuple[List[AsrSegment], str]:
    asr_dir = find_qwen_project(opts.qwen_dir)
    if asr_dir is None:
        raise RuntimeError(
            "未找到本地 Qwen3-ASR-GGUF 项目（含 transcribe.py 与 model 目录）。"
            "请在『语音识别』页填写项目目录，或改选其它识别引擎。")
    out_dir.mkdir(parents=True, exist_ok=True)
    # 本地 Qwen 识别脚本会在输入音频旁边写 .srt：放到临时目录跑，读完就删，
    # 不在输出目录留下任何 .wav 音频文件
    tmp_dir = Path(tempfile.mkdtemp(prefix="asr_qwen_"))
    work_audio = (tmp_dir / wav.name).resolve()
    try:
        try:
            if wav.resolve() != work_audio:
                shutil.copyfile(wav, work_audio)
        except Exception:
            work_audio = wav.resolve()
        py = _qwen_python(asr_dir)
        cmd = [
            py, str(asr_dir / "transcribe.py"), str(work_audio),
            "--model-dir", str(asr_dir / "model"),
            "--provider", "DML",
            "--diar-backend", "onnx",
            "--spk-device", "auto",
            "--speakers", str(max(0, int(opts.speakers or 0))),
            "--yes",
        ]
        if log:
            log(f"[ASR] 调用本地 Qwen3-ASR（说话人数={'自动' if opts.speakers <= 0 else opts.speakers}）…")

        def _want(clean: str) -> bool:
            keys = ("开始处理", "检测到", "已生成", "已保存", "失败", "错误", "Error",
                    "Traceback", "模型", "分片", "说话人", "跳过")
            return any(k in clean for k in keys)

        env = dict(os.environ)
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "1")
        code, tail = _stream_run(cmd, str(asr_dir), log, cancel_event,
                                 log_filter=_want, tag="[ASR] ",
                                 timeout=float(opts.timeout or 7200.0), env=env)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        srt_path = work_audio.with_suffix(".srt")
        if code != 0 or not srt_path.exists():
            raise RuntimeError(f"本地 Qwen3-ASR 识别失败（返回码 {code}）：{tail[-400:]}")
        if log:
            log(f"[ASR] 识别完成：{srt_path.name}")
        return read_srt_segments(str(srt_path)), ""
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------- 本地说话人分离：Nemotron-3（streaming ONNX，纯 Python 驱动）
#
# 模型 sherpa-onnx-nemotron-3-diarization-int8-2026-12-21（NVIDIA Nemotron-3-Diarization 导出，
# 单文件 ≈104MB，内含 log-mel 前端 + encoder + 8 说话人分类头）：16k 单声道，10ms 一帧，
# 每帧输出 8 个说话人槽位的活动概率（>0.5 视为在说话，允许多人同时说话）。
# 这里用 onnxruntime 直接按官方 sherpa-onnx 的 StreamingDiarizer / SpeakerCache 逻辑驱动
# （与官方 nightly CLI 在 60s/300s 样本上逐帧一致率 99.8%），不依赖 nightly 版 sherpa-onnx。

_DIAR_SPEAKERS = 8
_DIAR_SR = 16000
_DIAR_HIDDEN = 512
_DIAR_FACTOR = 8          # 每 8 帧(80ms) 对应 1 个 encoder 嵌入行
_DIAR_HOP = 160           # 10ms
_DIAR_FFT = 512
_DIAR_WIN = 400
_DIAR_CHUNK = 340         # 27.2s（80ms 行）
_DIAR_CACHE = 264         # 说话人缓存 21.12s（80ms 行）
_DIAR_FIFO = 40           # 3.2s（80ms 行）
_DIAR_HISTORY = (_DIAR_FFT // 2 // _DIAR_HOP + 1) * _DIAR_HOP  # 320 采样
# chunk(80ms 行), right(80ms 行), fifo(80ms 行), update(80ms 行)
# 240/480/720 = 流式档（每 0.24/0.48/0.72s 判断一次说话人切换，准确但慢）；
# 27200 = 整段长档（27.2s 一块，最快；但直接从开头用容易把开头的短发言并进前一位说话人）
_DIAR_LONG_PROFILE = (_DIAR_CHUNK, 40, _DIAR_FIFO, 300)
_DIAR_STREAM_PROFILE = (9, 4, 264, 222)      # 720ms 流式档
_DIAR_WARM_SEC = 120.0                       # 长音频开头先用流式档跑这段秒数，再切长档
_DIAR_PROFILES = {
    240: (3, 1, 264, 222),
    480: (6, 2, 264, 222),
    720: _DIAR_STREAM_PROFILE,
    27200: _DIAR_LONG_PROFILE,
}
_DIAR_SESSION_CACHE: Dict[Tuple[str, int], object] = {}


def find_diar_model(preferred: str = "") -> Optional[Path]:
    """定位 Nemotron-3 说话人分离模型（.onnx 文件，或含它的目录/上一级目录）；空 = 自动探测。"""
    raw: List[Path] = []
    if preferred:
        raw.append(Path(preferred))
    env = os.environ.get("NEMOTRON_DIAR_MODEL", "").strip() or os.environ.get("NEMOTRON_DIAR_DIR", "").strip()
    if env:
        raw.append(Path(env))
    base = Path(app_paths.BASE_DIR)
    asr_home = base / "models" / "asr"
    raw += [
        asr_home / "sherpa-onnx-nemotron-3-diarization-int8-2026-12-21",
        asr_home,
        Path(r"D:/code/Qwen3-TTS-GGUF/models/asr"),
        Path.home() / "models" / "asr",
    ]
    dirs: List[Path] = []
    for c in raw:
        try:
            if c.is_file():
                if "nemotron" in c.name.lower() and c.suffix.lower() == ".onnx":
                    return c.resolve()
            elif c.is_dir():
                dirs.append(c)
                dirs.extend(sorted(p for p in c.iterdir() if p.is_dir()))
        except Exception:
            continue
    seen = set()
    for d in dirs:
        try:
            key = str(d.resolve()).lower()
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        try:
            hits = sorted(d.glob("*nemotron*diar*.onnx"))
            if hits:
                hits.sort(key=lambda p: (0 if "int8" in p.name.lower() else 1, p.name))
                return hits[0].resolve()
        except Exception:
            continue
    return None


class _DiarProfile:
    __slots__ = ("chunk", "right", "fifo", "update")

    def __init__(self, p: Tuple[int, int, int, int]):
        self.chunk, self.right, self.fifo, self.update = p

    def window_frames(self) -> int:
        return (self.chunk + self.right) * _DIAR_FACTOR

    def committed_frames(self) -> int:
        return self.chunk * _DIAR_FACTOR

    def window_samples(self, first: bool) -> int:
        if first or self.chunk == _DIAR_CHUNK:
            return (self.window_frames() - 1) * _DIAR_HOP + _DIAR_WIN // 2
        return self.window_frames() * _DIAR_HOP + _DIAR_WIN - _DIAR_FFT // 2


def _diar_plan_chunk(profile: _DiarProfile, samples: int, full: bool) -> Dict[str, int]:
    valid = samples // _DIAR_HOP
    if profile.chunk == _DIAR_CHUNK:
        frames = min(profile.window_frames(), valid + 1)
        commit = min(profile.committed_frames(), valid)
        return {"frames": frames, "valid": valid, "commit": commit, "update": int(valid > commit)}
    return {"frames": valid, "valid": valid,
            "commit": profile.committed_frames() if full else valid, "update": int(full)}


def _diar_prepare_window(samples, count: int, first_frame: int, frames: int):
    import numpy as np
    start = first_frame * _DIAR_HOP - _DIAR_FFT // 2
    size = (frames - 1) * _DIAR_HOP + _DIAR_FFT
    window = np.zeros(size, dtype=np.float32)
    end = min(count, start + size)
    lo = max(0, start)
    if end > lo:
        idx = np.arange(lo, end)
        cur = samples[idx].astype(np.float32, copy=False)
        prev = np.where(idx == 0, np.float32(0.0), samples[np.maximum(idx - 1, 0)]).astype(np.float32)
        window[idx - start] = cur - (np.float32(0.97) * prev)   # 预加重 0.97
    return window


def _diar_select_frames(probs):
    """官方 SpeakerCache 的帧挑选（保护每个说话人的高分帧 + 静音锚点）。"""
    import math as _m
    import numpy as np
    count = int(probs.shape[0])
    stride = count + 1
    scores = np.full((_DIAR_SPEAKERS, stride), -np.inf, dtype=np.float32)
    boost = np.float32(_m.log(2.0))
    budget = _DIAR_CACHE // _DIAR_SPEAKERS - 1      # 32
    comp = np.log(np.maximum(np.float32(0.25), np.float32(1.0) - probs)).astype(np.float32)
    ssum = comp.sum(axis=1).astype(np.float32)
    pos = probs > np.float32(0.5)
    safe = np.where(pos, probs, np.float32(1.0)).astype(np.float32)
    sc = (np.log(safe).astype(np.float32) - comp + ssum[:, None] + boost).astype(np.float32)
    scores[:, :count] = np.where(pos, sc, np.float32(-np.inf)).T
    for spk in range(_DIAR_SPEAKERS):
        base = scores[spk]
        positive = int((base[:count] > 0).sum())
        for frame in range(count):
            v = base[frame]
            if positive >= budget // 2 and v <= 0:
                base[frame] = np.float32(-np.inf)
            elif frame >= _DIAR_CACHE:
                base[frame] = np.float32(v + np.float32(0.05))
        order = np.lexsort((np.arange(count), -base[:count]))
        weak = min(count, budget * 3 // 2)
        for rank in range(weak):
            i = int(order[rank])
            if rank < budget * 3 // 4:
                base[i] = np.float32(base[i] + np.float32(2.0) * boost)
            base[i] = np.float32(base[i] + boost)
        base[count] = np.float32(np.inf)            # 该说话人的静音锚点
    flat = scores.reshape(-1)
    order_all = np.lexsort((np.arange(flat.size), -flat))
    keep = min(int(flat.size), _DIAR_CACHE)
    raw = np.full(_DIAR_CACHE, flat.size, dtype=np.int64)
    raw[:keep] = order_all[:keep]
    for i in range(_DIAR_CACHE):
        if raw[i] < flat.size and flat[int(raw[i])] == -np.inf:
            raw[i] = flat.size
    raw.sort()
    return np.where(raw == flat.size, count, raw % stride).astype(np.int64)


class _DiarSpeakerCache:
    def __init__(self, profile: _DiarProfile):
        import numpy as np
        self.profile = profile
        self.cached = 0
        self.saved = np.zeros((0, _DIAR_SPEAKERS), dtype=np.float32)
        self.context = np.zeros((0, _DIAR_HIDDEN), dtype=np.float32)

    def size(self) -> int:
        return int(self.context.shape[0])

    def update(self, embeds, logits, silence):
        import numpy as np
        size = self.size()
        end = size + self.profile.chunk
        fifo = end - self.cached
        if fifo <= self.profile.fifo:
            self.context = np.concatenate([self.context, embeds[size:end]], axis=0)
            return
        popped = min(fifo, max(self.profile.update, fifo - self.profile.fifo))
        candidates = self.cached + popped
        if candidates <= _DIAR_CACHE:
            self.context = embeds[:end].copy()
            self.cached = candidates
            return
        n_saved = int(self.saved.shape[0])
        probs = np.zeros((candidates, _DIAR_SPEAKERS), dtype=np.float32)
        probs[:n_saved] = self.saved
        if candidates > n_saved:
            lg = logits[n_saved * _DIAR_FACTOR: candidates * _DIAR_FACTOR].reshape(
                candidates - n_saved, _DIAR_FACTOR, _DIAR_SPEAKERS).astype(np.float32)
            e = np.exp(-np.abs(lg)).astype(np.float32)
            p = (np.where(lg >= 0, np.float32(1.0), e) / (np.float32(1.0) + e)
                 / np.float32(_DIAR_FACTOR)).astype(np.float32)
            probs[n_saved:candidates] = p.sum(axis=1).astype(np.float32)
        selected = _diar_select_frames(probs)
        saved = np.zeros((_DIAR_CACHE, _DIAR_SPEAKERS), dtype=np.float32)
        new_ctx = np.zeros((_DIAR_CACHE + (end - candidates), _DIAR_HIDDEN), dtype=np.float32)
        for slot in range(_DIAR_CACHE):
            frame = int(selected[slot])
            if frame == candidates:                 # 空槽/锚点：用静音嵌入占位
                new_ctx[slot] = silence
            else:
                saved[slot] = probs[frame]
                new_ctx[slot] = embeds[frame]
        if end > candidates:
            new_ctx[_DIAR_CACHE:] = embeds[candidates:end]
        self.saved, self.cached, self.context = saved, _DIAR_CACHE, new_ctx


def _diar_masks_to_turns(masks: List[int], min_on: float, min_off: float, samples: int) -> List[Tuple[float, float, int]]:
    """帧掩码 → (start, end, 槽位号) 轮次；合并间隔 < min_off 的同人轮次，丢弃 < min_on 的碎片。"""
    pos = 0
    turns_by: List[List[List[int]]] = [[] for _ in range(_DIAR_SPEAKERS)]
    for m in masks:
        for s in range(_DIAR_SPEAKERS):
            if m & (1 << s):
                t = turns_by[s]
                if not t or t[-1][1] != pos:
                    t.append([pos, pos])
                t[-1][1] = pos + 1
        pos += 1
    out: List[Tuple[float, float, int]] = []
    for s in range(_DIAR_SPEAKERS):
        turns = turns_by[s]
        i = 0
        while i < len(turns):
            b, e = turns[i]
            i += 1
            while i < len(turns) and (turns[i][0] - e) / 100.0 < min_off:
                e = turns[i][1]
                i += 1
            st_sample = b * _DIAR_HOP
            en_sample = min(samples, e * _DIAR_HOP)
            if en_sample > st_sample and (en_sample - st_sample) / float(_DIAR_SR) >= min_on:
                out.append((st_sample / float(_DIAR_SR), en_sample / float(_DIAR_SR), s))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _diar_renumber(turns: List[Tuple[float, float, int]]) -> List[Tuple[float, float, int]]:
    """按首次出现时间把说话人重编号为 0,1,2…（spk0 最先开口）。"""
    mapping: Dict[int, int] = {}
    out: List[Tuple[float, float, int]] = []
    for st, en, spk in sorted(turns, key=lambda x: (x[0], x[1])):
        if spk not in mapping:
            mapping[spk] = len(mapping)
        out.append((st, en, mapping[spk]))
    return out


def limit_diar_speakers(turns: List[Tuple[float, float, int]], max_speakers: int) -> List[Tuple[float, float, int]]:
    """说话人数上限：多余说话人（总时长最短者优先）并入时间上最重叠/最近的说话人。"""
    if max_speakers <= 0 or not turns:
        return list(turns)
    rows = [[float(a), float(b), int(s)] for a, b, s in turns]
    while True:
        total: Dict[int, float] = {}
        for a, b, s in rows:
            total[s] = total.get(s, 0.0) + (b - a)
        if len(total) <= max_speakers:
            break
        drop = min(total, key=lambda k: total[k])
        others = [r for r in rows if r[2] != drop]
        for r in rows:
            if r[2] != drop:
                continue
            best, best_ov = None, 0.0
            for a, b, s in others:
                ov = min(b, r[1]) - max(a, r[0])
                if ov > best_ov:
                    best, best_ov = s, ov
            if best is None and others:
                mid = (r[0] + r[1]) / 2.0
                best = min(others, key=lambda t: abs((t[0] + t[1]) / 2.0 - mid))[2]
            if best is not None:
                r[2] = best
    return _diar_renumber([(a, b, s) for a, b, s in rows])


def diarize_samples(samples, sr: int = _DIAR_SR, model_path: str = "",
                    num_threads: int = 0, min_on: float = 0.3, min_off: float = 0.5,
                    max_speakers: int = 0, log: _LOG = None,
                    on_progress=None, cancel_event=None,
                    warm_sec: float = _DIAR_WARM_SEC) -> List[Tuple[float, float, int]]:
    """对 16k 单声道采样做 Nemotron-3 说话人分离，返回按时间排序的 (start, end, spk)。

    samples 为 numpy float32 一维数组（其它采样率会线性重采样到 16k）；spk 从 0 起、
    按首次开口顺序编号。max_speakers>0 时把超出的人数合并给最相近的说话人。

    解码档位：音频不超过 warm_sec 秒时全程用 720ms 流式档（逐 0.72s 判说话人切换，
    短音频也快）；更长的音频先用流式档跑开头 warm_sec 秒建立说话人缓存，再切到
    27.2s 整段长档跑完（速度约快 5~10 倍）。若全程只用长档，开头像“7 秒提问插在
    长期独白里”这种短发言容易被并进前一个说话人（实测 2 小时访谈会漏掉开场提问）。
    """
    import numpy as np
    mpath = Path(model_path) if model_path else find_diar_model("")
    if mpath is None or not mpath.exists():
        raise RuntimeError(
            "未找到 Nemotron-3 说话人分离模型（nemotron-3-diarization*.onnx）。"
            "下载解压到 models/asr/ 下：\n"
            "  curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-segmentation-models/sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2")
    try:
        import onnxruntime as ort  # type: ignore
    except Exception as e:
        raise RuntimeError("缺少 onnxruntime（说话人分离需要）。请先 pip install onnxruntime。") from e
    x = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    sr = int(sr or _DIAR_SR)
    if sr != _DIAR_SR and len(x):
        n_out = max(1, int(round(len(x) * _DIAR_SR / float(sr))))
        x = np.interp(np.linspace(0, len(x) - 1, n_out),
                      np.arange(len(x)), x).astype(np.float32)
        sr = _DIAR_SR
    if len(x) == 0:
        return []
    nt = int(num_threads or 0) or min(8, int(os.cpu_count() or 4))
    key = (str(mpath.resolve()), nt)
    sess = _DIAR_SESSION_CACHE.get(key)
    if sess is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = nt
        so.inter_op_num_threads = 1
        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else avail
        if log:
            log(f"[ASR] 加载说话人分离模型 Nemotron-3（{nt} 线程，CPU）：{mpath.name}")
        sess = ort.InferenceSession(str(mpath), sess_options=so, providers=providers)
        _DIAR_SESSION_CACHE[key] = sess

    warm_n = int(max(0.0, float(warm_sec or 0.0)) * _DIAR_SR)
    long_map = _DIAR_PROFILES[27200]
    use_warm = warm_n > 0
    profile = _DiarProfile((_DIAR_STREAM_PROFILE if use_warm else long_map))
    cache = _DiarSpeakerCache(profile)
    offset = 0
    total = len(x)
    masks: List[int] = []
    threshold = 0.0   # activity_threshold=0.5 → logit = log(0.5/0.5) = 0
    if log and use_warm and total > warm_n:
        log(f"[ASR] 说话人分离：开头 {warm_n / float(_DIAR_SR):.0f}s 用流式档逐 0.72s 识别切换，"
            "之后切整段长档")

    def window_samples() -> int:
        return profile.window_samples(offset == 0)

    def run_chunk(chunk: Dict[str, int], window) -> List[int]:
        ctx = cache.size()
        context = (cache.context.reshape(1, ctx, _DIAR_HIDDEN) if ctx > 0
                   else np.zeros((1, 0, _DIAR_HIDDEN), dtype=np.float32))
        feeds = {
            "frontend/preemphasized": window.reshape(1, -1),
            "chunk_mel_length": np.array(chunk["valid"], dtype=np.int64),
            "context_embeds": context,
            "context_length": np.array(ctx, dtype=np.int64),
        }
        logits, embeds, silence = sess.run(["logits", "embeds", "silence"], feeds)
        rows = ctx + (chunk["frames"] + _DIAR_FACTOR - 1) // _DIAR_FACTOR
        logits = np.asarray(logits, dtype=np.float32).reshape(rows * _DIAR_FACTOR, _DIAR_SPEAKERS)
        embeds = np.asarray(embeds, dtype=np.float32).reshape(rows, _DIAR_HIDDEN)
        silence = np.asarray(silence, dtype=np.float32).reshape(_DIAR_HIDDEN)
        cur = logits[ctx * _DIAR_FACTOR:]
        out: List[int] = []
        thr = np.float32(threshold)
        for f in range(chunk["commit"]):
            row = cur[f]
            mask = 0
            for s in range(_DIAR_SPEAKERS):
                if row[s] > thr:
                    mask |= 1 << s
            out.append(mask)
        if chunk["update"]:
            cache.update(embeds, logits, silence)
        return out

    def decode_once() -> List[int]:
        nonlocal offset
        pending = total - offset
        ws = window_samples()
        available = min(pending, ws)
        chunk = _diar_plan_chunk(profile, available, available == ws)
        out: List[int] = []
        if chunk["commit"] > 0:
            history = min(offset, _DIAR_HISTORY)
            base = offset - history
            sub = x[base: base + history + available]
            window = _diar_prepare_window(sub, history + available, history // _DIAR_HOP, chunk["frames"])
            out.extend(run_chunk(chunk, window))
            offset += chunk["commit"] * _DIAR_HOP
        pending = total - offset
        if 0 < pending < _DIAR_HOP:      # 末尾不足一帧的残余
            out.append(0)
            offset = total
        return out

    t0 = time.time()
    warmed = not use_warm          # 是否已切到长档（或本来就用长档）
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("说话人分离已取消")
        if not warmed and offset >= warm_n:
            # 预热结束：切整段长档，沿用已建立的说话人缓存（说话人编号连续不跳）
            profile = _DiarProfile(long_map)
            cache.profile = profile
            warmed = True
        pending = total - offset
        if pending <= 0:
            break
        masks.extend(decode_once())
        if on_progress:
            on_progress(min(1.0, offset / float(total)))
    turns = _diar_masks_to_turns(masks, min_on, min_off, total)
    if max_speakers > 0:
        turns = limit_diar_speakers(turns, max_speakers)
    else:
        turns = _diar_renumber(turns)
    if log:
        n_spk = len({t[2] for t in turns})
        log(f"[ASR] 说话人分离完成：{len(turns)} 轮 / {n_spk} 位说话人，耗时 {time.time() - t0:.1f}s")
    return turns


def assign_speakers_to_segments(segments: List[AsrSegment],
                                turns: List[Tuple[float, float, int]]) -> int:
    """把说话人轮次按最大时间重叠分配给每句识别文本（seed 段）；返回标注句数。"""
    if not turns:
        return 0
    labeled = 0
    for seg in segments:
        ov: Dict[int, float] = {}
        for st, en, spk in turns:
            o = min(en, float(seg.end)) - max(st, float(seg.start))
            if o > 0:
                ov[spk] = ov.get(spk, 0.0) + o
        if ov:
            seg.speaker = f"spk{max(ov, key=lambda k: ov[k])}"
            labeled += 1
            continue
        # 没有重叠（如句末拉长到静音处、说话人分离把短停顿当静音）：取 3s 内最近的一轮
        best, best_d = None, 3.0
        mid = (float(seg.start) + float(seg.end)) / 2.0
        for st, en, spk in turns:
            d = 0.0 if st <= mid <= en else min(abs(mid - st), abs(mid - en))
            if d < best_d:
                best, best_d = spk, d
        if best is not None:
            seg.speaker = f"spk{best}"
            labeled += 1
    return labeled


# ---------------------------------------------------------------- 本地 Parakeet（sherpa-onnx）后端

_PARAKET_CACHE: Dict[str, object] = {}


def _parakeet_chunks(samples, sr: int, chunk_sec: float) -> List[Tuple[int, int]]:
    """长音频切段：在目标点前 4 秒内挑能量最低的 0.5s 帧处切开，避免把词切断。"""
    n = int(len(samples))
    if chunk_sec <= 0 or n <= int((chunk_sec + 2.0) * sr):
        return [(0, n)]
    frame = int(0.5 * sr)
    cuts = [0]
    pos = 0
    while n - pos > int((chunk_sec + 2.0) * sr):
        target = pos + int(chunk_sec * sr)
        lo = max(pos + int(5.0 * sr), target - int(4.0 * sr))
        hi = min(target, n)
        best = hi
        if hi - lo >= frame:
            seg = samples[lo:hi]
            m = (len(seg) // frame) * frame
            if m >= frame:
                import numpy as np  # noqa: F401  (samples 本身是 ndarray)
                rms = (seg[:m].reshape(-1, frame) ** 2).mean(axis=1)
                k = int(rms.argmin())
                best = lo + (k + 1) * frame
                if best <= pos + int(5.0 * sr):
                    best = target
        cuts.append(best)
        pos = best
    cuts.append(n)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _tokens_to_segments(tokens, timestamps, offset: float, chunk_dur: float,
                        max_len: float = 6.0, gap: float = 0.7) -> List[AsrSegment]:
    """把 Parakeet 的 token+时间戳合并成 ≤max_len 秒、按句/停顿切开的字幕行。"""
    out: List[AsrSegment] = []
    cur: List[List] = []          # [文本, 起, 止]
    chunk_end = offset + chunk_dur
    prev_ts = None
    lead_punct = ".,!?;:)]}%"

    def flush():
        nonlocal cur
        if not cur:
            return
        text = "".join(x[0] for x in cur).strip()
        if text:
            a = cur[0][1]
            b = min(chunk_end, max(cur[-1][2], a + 0.3))
            out.append(AsrSegment(round(a, 3), round(b, 3), text))
        cur = []

    for tok, ts in zip(tokens or [], timestamps or []):
        t = str(tok)
        if not t.strip():
            # Parakeet 会把 "of 2027" 中间的空白单独切成一个 ' ' token，不能丢
            # （否则会粘成 "of2027"）；仅在句内补空格，句首的空白忽略。
            if cur:
                cur[-1][0] += " "
            try:
                prev_ts = float(ts)
            except (TypeError, ValueError):
                pass
            continue
        try:
            ts_f = float(ts)
        except (TypeError, ValueError):
            continue
        a = offset + ts_f
        b = min(chunk_end, a + max(0.12, 0.055 * len(t.strip()) + 0.10))
        if cur:
            prev_text = "".join(x[0] for x in cur).strip()
            ended = prev_text.endswith((".", "?", "!", "。", "？", "！"))
            gap_ok = (prev_ts is not None and ts_f - prev_ts > gap)
            # 只在新词开头切行（token 带前导空格），避免把 "O|utlook" 这种词切两半
            new_word = t[:1].isspace()
            if new_word and (gap_ok or (a - cur[0][1]) > max_len or (ended and (a - cur[0][1]) > 1.2)):
                flush()
            elif (a - cur[0][1]) > max_len * 2.5:
                flush()
        if not cur and out and t.strip()[:1] in lead_punct:
            # 句首的标点（"."、"?" 等）不单独起一行，接回上一句结尾
            prev = out[-1]
            prev.text = prev.text.rstrip() + t.strip()
            prev.end = round(min(chunk_end, max(prev.end, b)), 3)
            prev_ts = ts_f
            continue
        cur.append([t, a, b])
        prev_ts = ts_f
    flush()
    # 后一句起点早于前一句结尾（估算的 token 时长偏长）时，把前一句结尾收一下
    for i in range(len(out) - 1):
        if out[i].end > out[i + 1].start:
            out[i].end = round(max(out[i].start + 0.05, out[i + 1].start), 3)
    return out


def _run_parakeet(wav: Path, opts: AsrOptions, log: _LOG = None,
                  on_progress=None, cancel_event=None) -> Tuple[List[AsrSegment], str]:
    try:
        import sherpa_onnx  # type: ignore
        import numpy as np
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(
            "未安装 Parakeet 运行库 sherpa-onnx（或 numpy/soundfile）。"
            "请执行 `uv add sherpa-onnx` 或 `pip install sherpa-onnx` 后重试。") from e
    model_dir = find_parakeet_dir(opts.parakeet_dir)
    if model_dir is None:
        raise RuntimeError(
            "未找到本地 Parakeet 模型目录（需含 encoder*.onnx / decoder*.onnx / joiner*.onnx / tokens.txt）。"
            "可执行：\n"
            "  curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2\n"
            "解压到 models/asr/ 下，或在『语音识别』页填写模型目录。")
    files = parakeet_files(model_dir)
    if not files:
        raise RuntimeError(f"Parakeet 模型目录不完整：{model_dir}")
    nt = int(opts.num_threads or 0) or min(8, int(os.cpu_count() or 4))
    key = f"{files['encoder']}|{nt}"
    rec = _PARAKET_CACHE.get(key)
    if rec is None:
        provider = f"cpu:{files['ort_config']}" if files.get("ort_config") else "cpu"
        if log:
            log(f"[ASR] 加载 Parakeet 模型（{nt} 线程，CPU）：{model_dir.name}")
        try:
            rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=files["encoder"], decoder=files["decoder"],
                joiner=files["joiner"], tokens=files["tokens"],
                model_type="nemo_transducer", provider=provider, num_threads=nt)
        except Exception as e:
            raise RuntimeError(f"Parakeet 模型加载失败：{e}") from e
        _PARAKET_CACHE[key] = rec

    try:
        samples, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    except Exception as e:
        raise RuntimeError(f"读取音频失败：{e}") from e
    if getattr(samples, "ndim", 1) > 1:
        samples = samples.mean(axis=1)
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    dur = float(len(samples)) / float(sr or 16000)
    # 注意：不能复用 HTTP 的 chunk_sec（默认 600s）——Parakeet 编码器对单段长度有限制，
    # 几百秒的单段会触发 self_attn/Add 广播维度错误（且计算量按长度平方增长，慢得多）。
    pchunk = float(getattr(opts, "parakeet_chunk_sec", 30.0) or 30.0)
    if pchunk <= 0 or pchunk > 60.0:
        pchunk = 30.0
    chunks = _parakeet_chunks(samples, int(sr), pchunk)
    segs: List[AsrSegment] = []
    t0 = time.time()
    diar_model: Optional[Path] = None
    if bool(getattr(opts, "diarize", True)):
        try:
            diar_model = find_diar_model(str(getattr(opts, "diar_model", "") or ""))
        except Exception:
            diar_model = None
        if diar_model is None and log:
            log("[ASR] 未找到 Nemotron-3 说话人分离模型（models/asr/sherpa-onnx-nemotron-3-diarization-*），"
                "本次不做说话人识别。")
    asr_pct = 85 if diar_model is not None else 100
    if log:
        log(f"[ASR] Parakeet 识别：音频 {dur:.1f}s，分 {len(chunks)} 段")
    for i, (a, b) in enumerate(chunks, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        if on_progress:
            on_progress(int(asr_pct * (i - 1) / len(chunks)), 100,
                        f"Parakeet 识别第 {i}/{len(chunks)} 段…")
        chunk = samples[a:b]
        chunk_dur = float(b - a) / float(sr or 16000)
        stream = rec.create_stream()
        stream.accept_waveform(int(sr), chunk)
        try:
            rec.decode_stream(stream)
        except Exception as e:
            raise RuntimeError(f"Parakeet 第 {i} 段识别失败：{e}") from e
        r = stream.result
        segs.extend(_tokens_to_segments(r.tokens, r.timestamps, float(a) / float(sr or 16000), chunk_dur))
    segs.sort(key=lambda s: (s.start, s.end))
    if log:
        log(f"[ASR] Parakeet 完成：{len(segs)} 句，耗时 {time.time() - t0:.1f}s")
    if diar_model is not None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        cap = int(opts.speakers or 0)
        if log:
            log(f"[ASR] 说话人分离：Nemotron-3（{diar_model.name}，"
                f"{'人数自动' if cap <= 0 else f'最多 {cap} 人'}）…")
        try:
            def _dprog(frac, _base=asr_pct):
                if on_progress:
                    on_progress(int(_base + float(frac) * (100 - _base)), 100,
                                f"说话人分离（Nemotron-3）{int(float(frac) * 100)}%…")
            turns = diarize_samples(samples, int(sr), str(diar_model), num_threads=nt,
                                    max_speakers=cap, log=log, on_progress=_dprog,
                                    cancel_event=cancel_event)
            labeled = assign_speakers_to_segments(segs, turns)
            if log:
                n_spk = len({t[2] for t in turns})
                log(f"[ASR] 说话人识别：{n_spk} 位说话人，{labeled}/{len(segs)} 句已标注角色（spk0/spk1…）")
        except InterruptedError:
            raise
        except Exception as e:
            if log:
                log(f"[ASR] 说话人分离失败（继续输出纯文本）：{e}")
    lang = "" if (opts.language or "").lower() in ("", "auto") else opts.language
    return segs, lang


# ---------------------------------------------------------------- 本地 faster-whisper 后端

def _run_faster_whisper(wav: Path, opts: AsrOptions, log: _LOG = None,
                        cancel_event=None) -> Tuple[List[AsrSegment], str]:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "未安装 faster-whisper。请执行 `pip install faster-whisper`，"
            "或改用『OpenAI 兼容接口』连接 faster-whisper-server / whisper.cpp server。") from e
    model_name = (opts.model or "large-v3-turbo").strip()
    device = (opts.device or "auto").strip().lower()
    if device == "auto":
        try:
            import ctranslate2  # type: ignore
            device = "cuda" if int(ctranslate2.get_cuda_device_count() or 0) > 0 else "cpu"
        except Exception:
            device = "cpu"
    compute = (opts.compute_type or "").strip() or ("float16" if device == "cuda" else "int8")
    if log:
        log(f"[ASR] faster-whisper 模型 {model_name}（设备 {device}/{compute}；"
            "首次使用会自动下载权重）…")
    model = WhisperModel(model_name, device=device, compute_type=compute)
    lang = (opts.language or "auto").strip()
    kwargs = {"beam_size": 5, "vad_filter": True}
    if lang.lower() not in ("", "auto"):
        kwargs["language"] = lang
    seg_iter, info = model.transcribe(str(wav), **kwargs)
    segs: List[AsrSegment] = []
    for s in seg_iter:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        t = (s.text or "").strip()
        if t:
            segs.append(AsrSegment(float(s.start), float(s.end), t))
    detected = str(getattr(info, "language", "") or "")
    return segs, detected


# ---------------------------------------------------------------- 统一入口

def _engine_model_name(engine: str, opts: AsrOptions) -> str:
    if engine == "qwen_local":
        return "Qwen3-ASR-GGUF"
    if engine == "parakeet":
        d = find_parakeet_dir(opts.parakeet_dir)
        name = f"Parakeet TDT（{d.name}）" if d is not None else "Parakeet TDT"
        try:
            if bool(getattr(opts, "diarize", True)) and \
                    find_diar_model(str(getattr(opts, "diar_model", "") or "")) is not None:
                name += " + Nemotron-3 说话人分离"
        except Exception:
            pass
        return name
    if engine == "faster_whisper":
        return (opts.model or "large-v3-turbo").strip()
    return (opts.model or "default").strip()


def transcribe_audio(audio_path: str, out_dir: Optional[str] = None,
                     options: Optional[AsrOptions] = None,
                     log: _LOG = None, on_progress=None, cancel_event=None,
                     ffmpeg_path: str = "ffmpeg", stem: str = "") -> AsrResult:
    """识别一个音频文件（wav/mp3/m4a…），写出 SRT / TXT / JSON 并返回 AsrResult。"""
    opts = options or AsrOptions()
    wav = Path(audio_path)
    if not wav.exists():
        raise FileNotFoundError(f"音频不存在：{audio_path}")
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")
    out = (Path(out_dir) if out_dir else wav.parent).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = stem or wav.stem
    engine = resolve_engine(opts)
    if log:
        log(f"[ASR] 使用引擎：{ENGINE_LABELS.get(engine, engine)}")
    if engine == "qwen_local":
        segs, lang = _run_qwen_local(wav, out, opts, log, cancel_event)
    elif engine == "parakeet":
        segs, lang = _run_parakeet(wav, opts, log, on_progress, cancel_event)
    elif engine == "http":
        segs, lang = _run_http(wav, opts, log, on_progress, cancel_event, ffmpeg_path)
    elif engine == "faster_whisper":
        segs, lang = _run_faster_whisper(wav, opts, log, cancel_event)
    else:
        raise RuntimeError(f"未知的语音识别引擎：{engine}")
    segs = [s for s in segs if (s.text or "").strip()]
    segs.sort(key=lambda s: (s.start, s.end))
    dur = probe_duration(ffmpeg_path, str(wav))
    if len(segs) == 1 and segs[0].end <= segs[0].start and dur > 0:
        segs[0].start, segs[0].end = 0.0, dur
    lang_out = lang or ("" if (opts.language or "").lower() in ("", "auto") else opts.language)
    res = AsrResult(engine=engine, model=_engine_model_name(engine, opts),
                    language=lang_out, duration=dur, segments=segs, audio_path=str(wav))
    srt = out / f"{name}.srt"
    txt = out / f"{name}.txt"
    js = out / f"{name}.json"
    write_srt(segs, str(srt))
    write_txt(res, str(txt))
    res.srt_path, res.txt_path, res.json_path = str(srt), str(txt), str(js)
    try:
        js.write_text(json.dumps({
            "engine": res.engine, "model": res.model, "language": res.language,
            "duration": round(res.duration, 3), "audio": res.audio_path,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "segments": [asdict(s) for s in res.segments],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    if log:
        log(f"[ASR] 完成：{len(segs)} 句 → {srt}")
    if on_progress:
        on_progress(100, 100, f"语音识别完成：{len(segs)} 句")
    return res


def transcribe_media(media_path: str, out_dir: Optional[str] = None,
                     ffmpeg_path: str = "ffmpeg",
                     options: Optional[AsrOptions] = None,
                     log: _LOG = None, on_progress=None,
                     cancel_event=None) -> AsrResult:
    """识别任意媒体（视频/音频）：先抽 16k wav，再识别。"""
    m = Path(media_path)
    if not m.exists():
        raise FileNotFoundError(f"文件不存在：{media_path}")
    out = (Path(out_dir) if out_dir else (Path(app_paths.OUTPUT_DIR) / "asr" / m.stem)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")
    if not has_audio_stream(ffmpeg_path, str(m)):
        raise RuntimeError("该文件没有音轨，无法进行语音识别。")
    if m.suffix.lower() == ".wav":
        wav = m
        tmp_dir: Optional[Path] = None
    else:
        # 抽出来的 16k wav 只是识别用的临时文件：放系统临时目录，识别完就删，不写进输出目录
        tmp_dir = Path(tempfile.mkdtemp(prefix="asr_media_"))
        wav = tmp_dir / f"{m.stem}_16k.wav"
        extract_wav(ffmpeg_path, str(m), str(wav), log=log, cancel_event=cancel_event)
    try:
        res = transcribe_audio(str(wav), str(out), options, log=log, on_progress=on_progress,
                               cancel_event=cancel_event, ffmpeg_path=ffmpeg_path, stem=m.stem)
        # JSON 里的 audio 记录源媒体路径，而不是已经删掉的临时 wav
        res.audio_path = str(m)
        try:
            js = Path(res.json_path or "")
            if js.is_file():
                data = json.loads(js.read_text(encoding="utf-8"))
                data["audio"] = str(m)
                js.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return res
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
