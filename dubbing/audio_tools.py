"""ffmpeg/ffprobe 音频工具：时长读取、样本数探测、格式归一化、时长匹配（提速/补静音）、生成静音
（移植自 AudioTool.cs）"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


@dataclass
class AudioInfo:
    """ffprobe 探测结果（样本数已换算到目标采样率，整数，不依赖浮点秒）"""
    sample_rate: int
    channels: int
    codec: str = ""
    samples_at_target: int = 0
    stream_seconds: float = -1.0
    format_seconds: float = -1.0

    def seconds_at_target(self, target_sample_rate: int) -> float:
        return self.samples_at_target / target_sample_rate if target_sample_rate > 0 else 0.0

    def is_plain_pcm(self, sample_rate: int) -> bool:
        return (self.sample_rate == sample_rate and self.channels == 1
                and self.codec.lower() == "pcm_s16le")

    @property
    def is_header_consistent(self) -> bool:
        return (self.stream_seconds >= 0 and self.format_seconds >= 0
                and abs(self.stream_seconds - self.format_seconds)
                <= 2.0 / max(1, self.sample_rate) + 0.001)

    def is_size_plausible(self, file_bytes: int) -> bool:
        if file_bytes <= 0:
            return True
        bytes_per_sample = 2 * max(1, self.channels)  # pcm_s16le
        return self.samples_at_target * bytes_per_sample <= file_bytes + 4096


def _ffprobe_path(ffmpeg_path: str) -> str:
    if ffmpeg_path.lower() == "ffmpeg":
        return "ffprobe"
    d = Path(ffmpeg_path).parent
    return str(d / "ffprobe.exe") if str(d) else "ffprobe"


def _run_capture(exe: str, args: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [exe, *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
    )
    return (proc.returncode,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"))


def get_duration(ffmpeg_path: str, file: str) -> float:
    """读取时长（秒）。仅用于展示/日志；时间轴计算请用 probe 的样本数"""
    try:
        code, stdout, _ = _run_capture(_ffprobe_path(ffmpeg_path), [
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file,
        ])
        if code == 0:
            try:
                d = float(stdout.strip())
                if d > 0:
                    return d
            except ValueError:
                pass
    except Exception:
        pass

    # 回退到 ffmpeg -i 解析
    try:
        _, _, err = _run_capture(ffmpeg_path, ["-i", file])
        m = _DURATION_RE.search(err)
        if m:
            h = int(m.group(1))
            mi = int(m.group(2))
            sec = float(m.group(3))
            return h * 3600 + mi * 60 + sec
    except Exception:
        pass
    raise RuntimeError("无法读取音频时长，请确认 ffmpeg/ffprobe 已安装或路径配置正确")


def _try_parse_rational(text: str) -> Tuple[Optional[int], Optional[int]]:
    parts = text.split("/")
    if len(parts) != 2:
        return None, None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None, None


def probe(ffmpeg_path: str, file: str, target_sample_rate: int) -> Optional[AudioInfo]:
    """探测音频参数并换算成目标采样率下的样本数。
    ffprobe 的 format=duration 对 wav 有时是"按大小估算"的假时长，
    而 pcm 的 stream duration_ts / time_base 就是真实样本数，所以优先用它。"""
    try:
        code, stdout, _ = _run_capture(_ffprobe_path(ffmpeg_path), [
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels,duration_ts,time_base:format=duration",
            "-of", "default=noprint_wrappers=1",
            file,
        ])
        if code != 0 or not stdout.strip():
            return None

        kv = {}
        for raw in stdout.split("\n"):
            line = raw.strip()
            eq = line.find("=")
            if eq <= 0:
                continue
            kv[line[:eq].strip().lower()] = line[eq + 1:].strip()

        sr = int(kv["sample_rate"]) if kv.get("sample_rate", "").isdigit() else 0
        ch = int(kv["channels"]) if kv.get("channels", "").isdigit() else 0
        codec = kv.get("codec_name", "")

        stream_sec = -1.0
        ts_str = kv.get("duration_ts", "")
        tb_str = kv.get("time_base", "")
        if ts_str and tb_str:
            try:
                ts = int(ts_str)
                num, den = _try_parse_rational(tb_str)
                if ts > 0 and num is not None and den and den > 0:
                    stream_sec = ts * num / den
            except ValueError:
                pass

        format_sec = -1.0
        try:
            format_sec = float(kv.get("duration", ""))
            if format_sec <= 0:
                format_sec = -1.0
        except ValueError:
            pass

        use_sec = stream_sec if stream_sec > 0 else format_sec
        samples = round(use_sec * target_sample_rate) if use_sec > 0 else -1

        if samples <= 0:
            dur = get_duration(ffmpeg_path, file)
            samples = round(dur * target_sample_rate)
            use_sec = dur

        return AudioInfo(
            sample_rate=sr if sr > 0 else target_sample_rate,
            channels=ch if ch > 0 else 1,
            codec=codec,
            samples_at_target=samples,
            stream_seconds=stream_sec if stream_sec > 0 else use_sec,
            format_seconds=format_sec,
        )
    except Exception:
        return None


def normalize(ffmpeg_path: str, in_file: str, out_file: str, sample_rate: int) -> None:
    """把任意音频归一化为 目标采样率/单声道/pcm_s16le"""
    run_ffmpeg(ffmpeg_path, [
        "-y", "-i", in_file, "-vn",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        out_file,
    ])


def adjust_duration(ffmpeg_path: str, in_file: str, out_file: str,
                    target_seconds: float, max_speed: float,
                    log: Optional[Callable[[str], None]] = None) -> None:
    if target_seconds <= 0.05:
        Path(in_file).replace(out_file) if Path(out_file).exists() else None
        import shutil
        shutil.copyfile(in_file, out_file)
        return

    dur = get_duration(ffmpeg_path, in_file)
    filters: List[str] = []
    # 收紧阈值，只要超过0.5%就启用变速
    if dur > target_seconds * 1.005:
        speed = dur / target_seconds
        if speed > max_speed:
            if log:
                log(f"文本偏长需提速 {speed:.2f}x，已按上限 {max_speed:.2f}x 处理")
            speed = max_speed
        else:
            if log:
                log(f"文本偏长，自动提速 {speed:.2f}x 以匹配字幕时长")
        filters.append(_atempo_chain(speed))

    ts_str = f"{target_seconds:.6f}".rstrip("0").rstrip(".")
    # 先atrim截断多余部分，再apad补齐不足；组合实现强制等于targetSeconds
    filters.append(f"atrim=duration={ts_str},apad=whole_dur={ts_str}")

    tmp = out_file + ".tmp.wav"
    run_ffmpeg(ffmpeg_path, [
        "-y", "-i", in_file,
        "-af", ",".join(filters),
        "-ar", "32000", "-ac", "1",
        "-c:a", "pcm_s16le", tmp,
    ])

    real_tmp_dur = get_duration(ffmpeg_path, tmp)
    delta = real_tmp_dur - target_seconds
    if log:
        log(f"时长校正：目标={target_seconds:.2f}s，输出={real_tmp_dur:.2f}s，偏差={delta:.3f}s")

    import shutil
    shutil.copyfile(tmp, out_file)
    try:
        Path(tmp).unlink()
    except OSError:
        pass


def create_silence(ffmpeg_path: str, file: str, seconds: float, sample_rate: int = 32000) -> None:
    """生成静音片段；时长按采样率换算"""
    run_ffmpeg(ffmpeg_path, [
        "-y", "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono",
        "-t", f"{seconds:.8f}".rstrip("0").rstrip("."),
        "-c:a", "pcm_s16le", file,
    ])


def run_ffmpeg(ffmpeg_path: str, args: List[str]) -> None:
    code, _, stderr = _run_capture(ffmpeg_path, args)
    if code != 0:
        raise RuntimeError(f"ffmpeg 执行失败：{stderr}")


def _atempo_chain(speed: float) -> str:
    """atempo 单段只能 0.5~2.0，超过 2.0 时串联多个滤镜"""
    parts: List[str] = []
    rem = speed
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    parts.append(f"atempo={rem:.4f}".rstrip("0").rstrip("."))
    return ",".join(parts)