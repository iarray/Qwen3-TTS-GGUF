"""AI 剪辑 · 视觉模式：不需要音轨，用本地视觉大模型判断「哪个镜头里谁在说话」。

流程：
  1) ffmpeg 场景检测得到镜头切分（间隔 <1s 的碎切点合并）；
  2) 以 2fps 抽 480px 缩略帧；
  3) 视觉模型「人物建档」：均匀抽若干帧 → 列出主要出镜人物（编号 A/B/… + 外观描述）；
  4) 逐镜头判断：谁在说话 / 画面是否有广告元素。多个镜头（默认 9 个）拼成一张拼图
     一次送判（多镜合并送测），单个镜头判读异常时再退回逐镜头；若出现未登记的
     「其他」人物，再用这些画面补登记并重判这些镜头；
  4b) 设定「每人目标时长」后，边判边累计各人物可用时长，够数即停止往后判断；
  5) 相邻且同说话人的镜头合并为连续说话段 → 超过 max_len 的等分拆分、短于 min_len 的丢弃；
     画面广告镜头被剔除（可关）；按目标时长裁剪多余片段（保留补充余量）；
  6) ffmpeg 精确切出片段到 out/<人物>/<人物>_0001.mp4 …，并把每个人物的零散片段
     合并成长片 out/合集/<人物>_合集.mp4，写 clips.json。

对外主入口：vision_edit_video(video, out_dir, ffmpeg_path, options, log, on_progress, cancel_event)
返回 video_ai_editor.AiEditResult（与语音识别模式同构，GUI 可共用后续「关联角色」流程）。
"""
from __future__ import annotations

import base64
import json
import math
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .video_ai_editor import (AiClip, AiEditResult, cut_clips, merge_speaker_clips,
                              probe_duration, speaker_target_map, trim_clips_to_target,
                              _ffprobe_for, _no_window)

DEFAULT_API = "http://127.0.0.1:8085/v1"   # 默认接口，可在设置/剪辑窗口里改成任意地址
_LOG = Optional[Callable[[str], None]]


# ---------------------------------------------------------------- 选项

@dataclass
class VisionEditOptions:
    min_len: float = 3.0            # 片段最短秒数（短于此的说话段丢弃）
    max_len: float = 12.0           # 片段最长秒数（超过则等分拆成多段）
    speakers: int = 0               # 画面人物数（0 = 自动；>0 提示建档）
    filter_ads: bool = True         # 剔除画面里有明显广告/推广元素的镜头
    api_base: str = DEFAULT_API     # OpenAI 兼容视觉模型接口（可配置）
    model: str = ""                 # 模型名（空 = 取 /v1/models 第一个）
    timeout: float = 300.0          # 单次请求超时（秒）
    fps: float = 2.0                # 抽帧频率（帧时间 = (序号-1)/fps）
    width: int = 480                # 图片宽（高按比例）
    scene_threshold: float = 0.28   # 镜头切换检测灵敏度
    min_shot: float = 1.0           # 小于该秒数的碎切点合并
    roster_frames: int = 12         # 人物建档抽样帧数
    batch_shots: int = 9            # 多镜合并送测：每张拼图包含的镜头数（1 = 逐镜头）
    tile_w: int = 320               # 拼图每格宽（高按 16:9 取 tile_h）
    tile_h: int = 180
    target_sec: float = 0.0         # 每个说话人目标可用时长（秒）；达到即停止往后判断；0 = 剪完整片
    overshoot_sec: float = 60.0     # 达到目标后最多再多保留的补充时长（秒）
    speaker_targets: Tuple[float, ...] = ()   # 各人目标秒数（按人物A/B/… 顺序；0/缺失 = 用 target_sec）


# ---------------------------------------------------------------- 接口调用

def api_root(api: str) -> str:
    """把用户填的地址规整成 …/v1 形式（兼容只填 host:port）。"""
    b = (api or "").strip().rstrip("/")
    if not b:
        b = "http://127.0.0.1:8085/v1"
    if not re.match(r"^https?://", b, re.I):
        b = "http://" + b
    if not re.search(r"/v\d+$", b):
        b += "/v1"
    return b


def list_models(api: str, timeout: float = 6.0) -> List[str]:
    url = api_root(api) + "/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        raise RuntimeError(
            f"连不上视觉模型接口 {url}：{e}\n"
            "请确认本地视觉大模型服务（如 llama-server）已启动并监听该端口。")
    out: List[str] = []
    for m in (data.get("data") or []) if isinstance(data, dict) else []:
        if isinstance(m, dict) and m.get("id"):
            out.append(str(m["id"]))
    return out


def resolve_model(api: str, model: str = "", timeout: float = 6.0) -> Tuple[str, str]:
    """返回 (规整后的接口根地址, 使用的模型名)。模型名留空时取第一个已加载模型。"""
    base = api_root(api)
    m = (model or "").strip()
    if m:
        return base, m
    ids = list_models(base, timeout)
    if not ids:
        raise RuntimeError(f"视觉模型接口 {base} 的 /models 为空：没有已加载的视觉模型。")
    return base, ids[0]


def _extract_json(text: str):
    """从模型回复里抠出第一个能解析的 JSON 对象（容忍 ```json 包裹 / 前后废话）。"""
    s = text or ""
    for tag in ("</think>", "<" + "/think" + ">"):
        if tag in s:
            s = s.split(tag)[-1]
    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start:i + 1]
                    try:
                        return json.loads(cand)
                    except Exception:
                        try:
                            return json.loads(cand.replace("：", ":"))
                        except Exception:
                            break
        start = s.find("{", start + 1)
    return None


class _Vlm:
    """本地视觉模型（OpenAI 兼容 /chat/completions）的轻量客户端。"""

    def __init__(self, api: str, model: str, timeout: float = 300.0, cancel_event=None):
        self.base, self.model = resolve_model(api, model)
        self.url = self.base + "/chat/completions"
        self.timeout = float(timeout)
        self.cancel_event = cancel_event
        self._b64: Dict[str, str] = {}

    def image_uri(self, path: Path) -> str:
        p = str(path)
        hit = self._b64.get(p)
        if hit is None:
            hit = "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()
            self._b64[p] = hit
        return hit

    def chat(self, images: List[Path], prompt: str, max_tokens: int = 160,
             retries: int = 2) -> str:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("AI 剪辑已取消")
        content: List[dict] = [
            {"type": "image_url", "image_url": {"url": self.image_uri(p)}} for p in images
        ]
        content.append({"type": "text", "text": prompt + " /no_think"})
        payload = {
            "model": self.model, "temperature": 0.0, "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}],
        }
        last = ""
        attempt = 0
        while attempt <= retries:
            attempt += 1
            try:
                req = urllib.request.Request(
                    self.url, data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8", "replace"))
                msg = (resp.get("choices") or [{}])[0].get("message") or {}
                txt = (msg.get("content") or "").strip()
                if not txt and msg.get("reasoning_content"):
                    txt = str(msg.get("reasoning_content") or "").strip()
                return txt
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")[:200]
                except Exception:
                    pass
                if e.code == 400 and "chat_template_kwargs" in payload:
                    # 部分服务端不认该字段：去掉后立刻重试
                    payload.pop("chat_template_kwargs", None)
                    attempt -= 1
                    continue
                last = f"HTTP {e.code} {body}"
            except InterruptedError:
                raise
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
            if attempt <= retries:
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"视觉模型请求失败（{self.url}）：{last}")


# ---------------------------------------------------------------- 镜头 / 抽帧

def detect_shots(ffmpeg: str, video: str, duration: float,
                 threshold: float = 0.28, min_shot: float = 1.0,
                 log: _LOG = None, cancel_event=None) -> List[dict]:
    """ffmpeg 场景检测切镜头；返回 [{id,start,end,dur}]。"""
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", video, "-an",
           "-vf", f"select='gt(scene,{threshold:g})',showinfo", "-f", "null", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=_no_window())
    cuts: List[float] = []

    def _reader():
        try:
            for line in proc.stderr:  # type: ignore[union-attr]
                m = re.search(r"pts_time:([0-9.]+)", line)
                if m:
                    try:
                        cuts.append(float(m.group(1)))
                    except ValueError:
                        pass
        except Exception:
            pass

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise InterruptedError("AI 剪辑已取消")
        time.sleep(0.1)
    th.join(timeout=5)
    merged: List[float] = []
    for c in cuts:
        if c <= 0.05 or c >= duration - 0.05:
            continue
        if not merged or c - merged[-1] >= min_shot:
            merged.append(c)
    pts = [0.0] + merged + [duration]
    shots: List[dict] = []
    for a, b in zip(pts, pts[1:]):
        if b - a > 0.05:
            shots.append({"id": len(shots) + 1, "start": round(a, 3),
                          "end": round(b, 3), "dur": round(b - a, 3)})
    if log:
        log(f"[视觉剪辑] 检测到 {len(shots)} 个镜头（切点 {len(cuts)} 个，合并<{min_shot:g}s 后 {len(merged)} 个）")
    return shots


def extract_frames(ffmpeg: str, video: str, frames_dir: Path, fps: float = 2.0,
                   width: int = 480, log: _LOG = None, cancel_event=None) -> int:
    """整段视频以 fps 抽缩略帧到 frames_dir/00001.jpg…，帧序号 k ↔ 时间 (k-1)/fps。"""
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", video, "-an",
           "-vf", f"fps={fps:g},scale={width}:-2", "-q:v", "5",
           str((frames_dir / "%05d.jpg").as_posix())]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=_no_window())
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise InterruptedError("AI 剪辑已取消")
        time.sleep(0.08)
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError("视频抽帧失败：" + err.decode("utf-8", "replace")[-300:])
    n = len(list(frames_dir.glob("*.jpg")))
    if log:
        log(f"[视觉剪辑] 抽取缩略帧 {n} 张（{fps:g}fps，宽 {width}px）")
    return n


class _Frames:
    def __init__(self, frames_dir: Path, fps: float, count: int):
        self.dir = frames_dir
        self.fps = fps
        self.count = max(1, count)

    def at(self, t: float) -> Path:
        k = int(round(max(0.0, t) * self.fps)) + 1
        k = max(1, min(self.count, k))
        return self.dir / f"{k:05d}.jpg"


# ---------------------------------------------------------------- 提示词

ROSTER_PROMPT = (
    "这是一个视频里按时间顺序抽取的 {n} 个画面。请找出画面中出镜的主要人物（最多 4 位），"
    "用外观特征区分（性别、发型、衣着颜色等），按首次出现顺序编号 A、B、C…；没有人物出镜的画面请忽略。"
    "只输出一行 JSON，不要解释：\n"
    '{{"people":[{{"id":"A","desc":"女性，黑色长发，深色上衣"}},{{"id":"B","desc":"男性，灰白短发，深色西装"}}]}}'
)
ROSTER_ADD_PROMPT = (
    "已登记人物：{known}。下面 {n} 个画面里出现了尚未登记的人物，请只补充登记新人物，"
    "编号接着用 {ids}，用外观特征区分（性别、发型、衣着颜色等）；没有新人物就输出空数组。"
    "只输出一行 JSON，不要解释：\n"
    '{{"people":[{{"id":"{first}","desc":"男性，短发，蓝色外套"}}]}}'
)
SHOT_PROMPT_ROSTER = (
    "这是一个视频的某个镜头（两张图是同一镜头的前、后画面）。\n"
    "已登记人物：{roster}\n"
    "请判断并只输出一行 JSON：\n"
    '{{"who":"…","speaker":"…","ad":"是|否"}}\n'
    "- who：画面里出镜的人。单人写编号（如 A）；两人同时出镜写 \"A和B\"；没人写 \"无\"；出现未登记的人写 \"其他\"。\n"
    "- speaker：正在说话的人（看嘴部开合、手势、动作）。写编号（如 A）；两人都在说写 \"都在说\"；"
    "没人正在说话写 \"都没说\"（例如只是听或点头）；看不清写 \"不确定\"。\n"
    "- ad：画面里是否有明显广告/赞助/促销/二维码/联系方式/商品推广等元素，写 \"是\" 或 \"否\"。"
)
SHOT_PROMPT_PLAIN = (
    "这是一个视频的某个镜头（两张图是同一镜头的前、后画面），画面里可能有 1~2 位人物。\n"
    "请判断并只输出一行 JSON：\n"
    '{{"who":"男|女|两人|无人","speaker":"男|女|都在说|都没说|不确定","ad":"是|否"}}\n'
    "- who：画面里出镜的人；speaker：正在说话的人（看嘴部开合、手势、动作）。\n"
    "- ad：画面里是否有明显广告/赞助/促销/二维码/联系方式/商品推广等元素，写 \"是\" 或 \"否\"。"
)

SHEET_PROMPT_ROSTER = (
    "这是一张 {cols}x{rows} 拼图，共 {n} 格，按从左到右、从上到下依次是同一视频里连续 {n} 个镜头的画面（每格是该镜头中间一帧）。\n"
    "已登记人物：{roster}\n"
    "请逐格判断每个镜头，只输出一行结果：序号:代码，用空格隔开，例如 1:A 2:B! 3:U\n"
    "代码规则：\n"
    "- 正在说话的人物编号（A/B/…）；不确定或看不清写 U；没人说话写 N；多人在同时说写 M；出现未登记人物写 X；\n"
    "- 画面有明显广告/赞助/二维码/联系方式/促销/商品推广等元素时，在该格代码后加 !（例如 2:B!）。"
)
SHEET_PROMPT_PLAIN = (
    "这是一张 {cols}x{rows} 拼图，共 {n} 格，按从左到右、从上到下依次是同一视频里连续 {n} 个镜头的画面（每格是该镜头中间一帧）。\n"
    "请逐格判断每个镜头里正在说话的人，只输出一行结果：序号:代码，用空格隔开，例如 1:B 2:G! 3:U\n"
    "代码规则：B=男，G=女，U=不确定或看不清，N=没人说话，M=多人同时在说，X=其他；\n"
    "画面有明显广告/赞助/二维码/联系方式/促销/商品推广等元素时，在该格代码后加 !（例如 2:G!）。"
)

_NONE_WORDS = ("都没说", "都没", "没人", "无人说话", "无人", "没有人在说", "none", "nobody")
_BOTH_WORDS = ("都在说", "两人都", "同时说", "both")
_UNCERTAIN_WORDS = ("不确定", "看不清", "无法判断", "无法确定", "unknown", "uncertain", "看不清")


def _is_yes(v) -> bool:
    s = str(v or "").strip().lower()
    if s in ("是", "yes", "y", "true", "1", "有"):
        return True
    if s in ("否", "no", "n", "false", "0", "无", "没有"):
        return False
    return ("广告" in s) and ("没有" not in s) and ("无" not in s[:2])


def _norm_speaker(raw, roster: List[dict]) -> str:
    """归一化 speaker：编号(A/B…)、both、none、uncertain、other；无建档时 male/female。"""
    s = str(raw or "").strip()
    if not s:
        return "uncertain"
    su = s.upper()
    low = s.lower()
    if any(w in low for w in _BOTH_WORDS) or any(w in s for w in _BOTH_WORDS):
        return "both"
    if any(w in s for w in _NONE_WORDS) or any(w in low for w in _NONE_WORDS):
        return "none"
    if any(w in s for w in _UNCERTAIN_WORDS) or any(w in low for w in _UNCERTAIN_WORDS):
        return "uncertain"
    if roster:
        ids = [p["id"] for p in roster]
        if su in ids:
            return su
        m = re.match(r"^(?:人物)?\s*([A-ZÀ-Ý])(?![A-Z])", su)
        if m and m.group(1) in ids:
            return m.group(1)
        hit = [i for i in ids if re.search(rf"(?<![A-Z]){i}(?![A-Z])", su)]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            return "both"
        # 模型有时直接按性别作答：按建档描述里的性别词映射到编号
        has_m = "男" in s
        has_f = "女" in s
        if has_m != has_f:
            word = "男" if has_m else "女"
            cand = [p["id"] for p in roster
                    if (word in p["desc"]) and not (("女" if word == "男" else "男") in p["desc"])]
            if len(cand) == 1:
                return cand[0]
        return "other"
    # 无建档：按性别
    if "两人" in s or ("男" in s and "女" in s):
        return "both"
    if "男" in s:
        return "male"
    if "女" in s:
        return "female"
    if su == "OTHER" or "其他" in s:
        return "other"
    return "uncertain"


def _speaker_label(norm: str, roster: List[dict]) -> Optional[str]:
    """把归一化 speaker 变成片段目录/说话人标签；非明确说话人返回 None。"""
    if norm in ("both", "none", "uncertain", "other"):
        return None
    if norm == "male":
        return "男士"
    if norm == "female":
        return "女士"
    if roster and norm in [p["id"] for p in roster]:
        return "人物" + norm
    return None


# ---------------------------------------------------------------- 人物建档

def _evenly(seq: List, n: int) -> List:
    if n <= 0 or not seq:
        return []
    if len(seq) <= n:
        return list(seq)
    idx = sorted(set(int(round(i * (len(seq) - 1) / (n - 1))) for i in range(n)))
    return [seq[i] for i in idx]


def _parse_people(reply: str) -> List[dict]:
    d = _extract_json(reply)
    arr = []
    if isinstance(d, dict):
        arr = d.get("people") or d.get("persons") or d.get("characters") or []
    elif isinstance(d, list):
        arr = d
    out: List[dict] = []
    if isinstance(arr, list):
        for p in arr:
            if isinstance(p, dict):
                desc = str(p.get("desc") or p.get("description") or p.get("appearance") or "").strip()
                pid = str(p.get("id") or "").strip().upper()
                if desc:
                    out.append({"id": pid, "desc": desc})
            elif isinstance(p, str) and p.strip():
                out.append({"id": "", "desc": p.strip()})
    return out


def _assign_ids(people: List[dict], taken: List[str]) -> List[dict]:
    """给没有合法编号的人物分配未占用的字母编号。"""
    out: List[dict] = []
    used = set(taken)
    letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    seen = set()
    for p in people:
        pid = p.get("id") or ""
        if not re.fullmatch(r"[A-Z]", pid) or pid in used or pid in seen:
            pid = next((l for l in letters if l not in used and l not in seen), None)
            if pid is None:
                break
        used.add(pid)
        seen.add(pid)
        out.append({"id": pid, "desc": p["desc"]})
    return out


def build_roster(vlm: _Vlm, frames: _Frames, shots: List[dict], roster_frames: int = 12,
                 speakers: int = 0, log: _LOG = None, cancel_event=None,
                 existing: Optional[List[dict]] = None,
                 shot_ids: Optional[List[int]] = None) -> List[dict]:
    """抽帧让模型给主要出镜人物建档；existing 非空时只补登记新人物。"""
    pool = [s for s in shots if shot_ids is None or s["id"] in set(shot_ids)]
    n_want = max(4, min(16, roster_frames))
    picked = _evenly(pool, n_want)
    if not picked:
        return []
    imgs = [frames.at((s["start"] + s["end"]) / 2) for s in picked]
    if existing:
        known = "；".join(f'{p["id"]} = {p["desc"]}' for p in existing)
        taken = [p["id"] for p in existing]
        letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        free = [l for l in letters if l not in taken][:4]
        prompt = ROSTER_ADD_PROMPT.format(known=known, n=len(imgs),
                                          ids="、".join(free) or "A",
                                          first=free[0] if free else "A")
    else:
        prompt = ROSTER_PROMPT.format(n=len(imgs))
        if speakers and speakers > 0:
            prompt = f"视频里主要有 {speakers} 位出镜人物。" + prompt
    for attempt in range(2):
        try:
            reply = vlm.chat(imgs, prompt, max_tokens=220)
        except InterruptedError:
            raise
        except Exception as e:
            if log:
                log(f"[视觉剪辑] 人物建档请求失败：{e}")
            return []
        people = _parse_people(reply)
        new = _assign_ids(people, [p["id"] for p in existing] if existing else [])
        if new or attempt == 1 or not people:
            # 同一外观描述去重
            seen_desc = {(p.get("desc") or "").strip() for p in (existing or [])}
            res = [p for p in new if p["desc"].strip() not in seen_desc]
            return res
    return []


# ---------------------------------------------------------------- 镜头判断（多镜拼图合并送测）

def _build_sheet(images: List[Path], cols: int, tw: int, th: int, out_path: Path) -> Path:
    """把多张镜头帧拼成 cols×rows 的拼图（每格 tw×th）。"""
    from PIL import Image
    n = len(images)
    rows = int(math.ceil(n / float(max(1, cols))))
    sheet = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    for i, p in enumerate(images):
        im = Image.open(p).convert("RGB").resize((tw, th))
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=82)
    return out_path


def _sheet_code_to_speaker(code: str, roster: List[dict]) -> str:
    """拼图单格代码 → 归一化 speaker。编号字母 = 建档人物；U/N/M/X 为特殊码；
    无建档时 B=男、G=女。"""
    c = (code or "").strip().upper()
    if c.startswith("人物"):
        c = c[2:]
    if not c:
        return "uncertain"
    if c in ("U", "?", "？", "UNCERTAIN"):
        return "uncertain"
    if c in ("N", "-", "—", "NONE"):
        return "none"
    if c in ("M", "*", "BOTH"):
        return "both"
    if c in ("X", "OTHER", "其他"):
        return "other"
    if roster:
        ids = [p["id"] for p in roster]
        hits = [ch for ch in c if ch in ids]
        if len(set(hits)) >= 2:
            return "both"
        if len(hits) == 1:
            return hits[0]
        return _norm_speaker(code, roster)
    if c in ("B", "MALE", "男"):
        return "male"
    if c in ("G", "F", "FEMALE", "女"):
        return "female"
    return _norm_speaker(code, [])


def _parse_sheet(reply: str, n: int, roster: List[dict]) -> Dict[int, dict]:
    """解析拼图回复（如 `1:A 2:B! 3:U`），返回 {格号: {who,speaker,ad}}；缺格不填，由调用方回退逐镜头。"""
    s = reply or ""
    for tag in ("", "<" + "/think" + ">"):
        if tag and tag in s:
            s = s.split(tag)[-1]
    out: Dict[int, dict] = {}
    for m in re.finditer(r"(?<![\d.])(\d{1,3})\s*[:：\-—]\s*([A-Za-z\u4e00-\u9fff?？*×!！]+)", s):
        try:
            idx = int(m.group(1))
        except ValueError:
            continue
        if idx < 1 or idx > n or idx in out:
            continue
        tok = m.group(2).strip()
        ad = ("!" in tok) or ("！" in tok)
        code = tok.replace("!", "").replace("！", "").strip()
        if not code:
            continue
        speaker = _sheet_code_to_speaker(code, roster)
        if speaker == "other":
            who = "其他"
        elif speaker in ("uncertain", "none", "both"):
            who = ""
        else:
            who = code[:24]
        out[idx] = {"who": who, "speaker": speaker, "ad": ad}
    return out


def _classify_one(vlm: _Vlm, frames: _Frames, sh: dict, prompt: str,
                  roster: List[dict]) -> dict:
    """逐镜头判断：取 25% / 75% 两帧，返回 {who, speaker, ad}。"""
    t1 = sh["start"] + sh["dur"] * 0.25
    t2 = sh["start"] + sh["dur"] * 0.75
    imgs = [frames.at(t1), frames.at(t2)]
    d = None
    for attempt in range(2):
        raw = vlm.chat(imgs, prompt, max_tokens=140)
        d = _extract_json(raw)
        if isinstance(d, dict):
            break
    if not isinstance(d, dict):
        d = {"who": "", "speaker": "不确定", "ad": "否"}
    return {"who": str(d.get("who") or "").strip()[:24],
            "speaker": _norm_speaker(d.get("speaker"), roster),
            "ad": _is_yes(d.get("ad"))}


def _classify_sheet(vlm: _Vlm, frames: _Frames, grp: List[dict], roster: List[dict],
                    cols: int, tile: Tuple[int, int], sheet_dir: Path,
                    log: _LOG = None, cancel_event=None) -> List[Optional[dict]]:
    """一张拼图判断一组连续镜头（每镜取中间一帧）。返回与 grp 等长列表；
    某格没判出来给 None（调用方用逐镜头补判）。"""
    n = len(grp)
    imgs = [frames.at(sh["start"] + sh["dur"] * 0.5) for sh in grp]
    rows = int(math.ceil(n / float(cols)))
    sheet_path = sheet_dir / f"sheet_{int(grp[0].get('id', 0)):05d}.jpg"
    try:
        _build_sheet(imgs, cols, tile[0], tile[1], sheet_path)
    except Exception as e:
        if log:
            log(f"[视觉剪辑] 拼图生成失败，改逐镜头：{e}")
        return [None] * n
    roster_txt = "；".join(f'{p["id"]} = {p["desc"]}' for p in roster)
    tpl = SHEET_PROMPT_ROSTER if roster else SHEET_PROMPT_PLAIN
    prompt = tpl.format(cols=cols, rows=rows, n=n, roster=roster_txt)
    parsed: Dict[int, dict] = {}
    for attempt in range(2):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("AI 剪辑已取消")
        try:
            reply = vlm.chat([sheet_path], prompt, max_tokens=min(420, 24 + 9 * n))
        except InterruptedError:
            raise
        except Exception as e:
            if log:
                log(f"[视觉剪辑] 拼图判断请求失败（第 {attempt + 1} 次）：{e}")
            continue
        parsed = _parse_sheet(reply, n, roster)
        if len(parsed) >= n:
            break
    out: List[Optional[dict]] = []
    for i, sh in enumerate(grp, 1):
        d = parsed.get(i)
        if d is None:
            out.append(None)
        else:
            out.append({"id": sh["id"], "start": sh["start"], "end": sh["end"], "dur": sh["dur"],
                        "who": d["who"], "speaker": d["speaker"], "ad": d["ad"]})
    return out


def classify_shots(vlm: _Vlm, frames: _Frames, shots: List[dict], roster: List[dict],
                   log: _LOG = None, cancel_event=None,
                   on_step: Optional[Callable[[int, int], None]] = None,
                   batch_shots: int = 1, sheet_dir: Optional[Path] = None,
                   tile: Tuple[int, int] = (320, 180),
                   stop_when: Optional[Callable[[List[dict]], bool]] = None) -> List[dict]:
    """对镜头分类，返回 [{id,start,end,dur,who,speaker,ad}]。

    batch_shots > 1 且提供 sheet_dir：每 batch_shots 个连续镜头拼成一张图一次送判
    （多镜合并送测，每镜取中间一帧）；缺格 / 拼图失败时退回逐镜头（25%/75% 两帧）。
    stop_when(已判标签) 返回 True 时提前停止（目标时长已够）。
    """
    labels: List[dict] = []
    roster_txt = "；".join(f'{p["id"]} = {p["desc"]}' for p in roster)
    prompt = SHOT_PROMPT_ROSTER.format(roster=roster_txt) if roster else SHOT_PROMPT_PLAIN
    total = len(shots)
    batch = max(1, int(batch_shots or 1))
    cols = max(2, min(4, int(math.ceil(math.sqrt(batch)))))
    use_sheet = batch > 1 and sheet_dir is not None
    if use_sheet:
        try:
            import PIL  # noqa: F401
        except Exception:
            use_sheet = False
        if log and not use_sheet:
            log("[视觉剪辑] 未安装 Pillow，无法拼图批量送测，保持逐镜头判断。")
    done = 0
    while done < total:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("AI 剪辑已取消")
        grp = shots[done: done + batch] if use_sheet else [shots[done]]
        got: List[Optional[dict]] = [None] * len(grp)
        if use_sheet and len(grp) > 1:
            got = _classify_sheet(vlm, frames, grp, roster, cols, tile, sheet_dir,  # type: ignore[arg-type]
                                  log=log, cancel_event=cancel_event)
        for sh, item in zip(grp, got):
            if item is None:
                d = _classify_one(vlm, frames, sh, prompt, roster)
                item = {"id": sh["id"], "start": sh["start"], "end": sh["end"],
                        "dur": sh["dur"], **d}
            labels.append(item)
        done += len(grp)
        if on_step:
            on_step(len(labels), total)
        if stop_when is not None and done < total:
            try:
                if stop_when(labels):
                    if log:
                        log(f"[视觉剪辑] 已判断 {len(labels)}/{total} 个镜头，各人物目标时长已够，"
                            "提前停止（后面的镜头不再送模型）。")
                    break
            except Exception:
                pass
    return labels


# ---------------------------------------------------------------- 片段规划

def _chunk_runs(runs: List[dict], min_len: float, max_len: float) -> List[dict]:
    out: List[dict] = []
    for r in runs:
        d = r["end"] - r["start"]
        if d <= 0.05:
            continue
        if d > max_len + 1e-6:
            n = int(math.ceil(d / max_len))
            step = d / n
            for i in range(n):
                a = r["start"] + i * step
                b = r["end"] if i == n - 1 else r["start"] + (i + 1) * step
                out.append({"spk": r["spk"], "start": round(a, 3), "end": round(b, 3)})
        else:
            out.append({"spk": r["spk"], "start": round(r["start"], 3), "end": round(r["end"], 3)})
    return [c for c in out if (c["end"] - c["start"]) >= min_len - 1e-6]


def _plan_target_map(clips: List[AiClip], roster: List[dict],
                     speaker_targets: Tuple[float, ...] = (),
                     target_sec: float = 0.0) -> Dict[str, float]:
    """人物顺序（人物A、人物B…）→ {标签: 目标秒数}；0 = 该人物不限。"""
    order: List[str] = []
    if roster:
        for p in roster:
            lbl = _speaker_label(p["id"], roster)
            if lbl and lbl not in order:
                order.append(lbl)
    for c in clips:
        if not c.ad and c.speaker not in order:
            order.append(c.speaker)
    return speaker_target_map(order, speaker_targets, target_sec)


def plan_vision_clips(labels: List[dict], roster: List[dict], min_len: float = 3.0,
                      max_len: float = 12.0, filter_ads: bool = True,
                      target_sec: float = 0.0, overshoot_sec: float = 60.0,
                      speaker_targets: Tuple[float, ...] = (),
                      log: _LOG = None) -> Tuple[List[AiClip], dict]:
    """把镜头标签 → 连续说话段 → 拆分后的片段（含广告镜头）。返回 (clips, 统计)。

    target_sec / speaker_targets 按人物修剪：每人从早到晚累加，达到各自目标后最多再多保留
    overshoot_sec 的补充。speaker_targets 按 人物A、人物B… 顺序给出各人目标（秒），0 用 target_sec。"""
    labels = sorted(labels, key=lambda x: x["start"])
    runs: List[dict] = []
    cur: Optional[dict] = None
    ad_clips: List[AiClip] = []
    for lab in labels:
        if lab["ad"] and filter_ads:
            ad_clips.append(AiClip(clip_id=0, speaker=(lab["who"] or "画面"), start=lab["start"],
                                   end=lab["end"], ad=True, ad_reason="画面广告/推广元素"))
            cur = None
            continue
        spk = _speaker_label(lab["speaker"], roster)
        if spk is None:
            cur = None
            continue
        if cur is not None and cur["spk"] == spk and lab["start"] <= cur["end"] + 0.05:
            cur["end"] = max(cur["end"], lab["end"])
        else:
            cur = {"spk": spk, "start": lab["start"], "end": lab["end"]}
            runs.append(cur)
    chunks = _chunk_runs(runs, min_len, max_len)
    clips: List[AiClip] = [AiClip(clip_id=0, speaker=c["spk"], start=c["start"], end=c["end"])
                           for c in chunks]
    clips.extend(ad_clips)
    clips.sort(key=lambda c: (c.start, c.ad))
    for i, c in enumerate(clips, 1):
        c.clip_id = i
    trimmed = 0
    if target_sec > 0 or speaker_targets:
        tmap = _plan_target_map(clips, roster, speaker_targets, target_sec)
        trimmed = trim_clips_to_target(clips, target_sec, overshoot_sec, log=log,
                                       tag="[视觉剪辑]", targets=tmap)
    non_ad = [c for c in clips if not c.ad]
    stats = {
        "shots": len(labels),
        "runs": len(runs),
        "clips": len(non_ad),
        "clips_before_trim": len(chunks),
        "trimmed": trimmed,
        "ad_shots": len(ad_clips),
        "ad_duration": round(sum(c.duration for c in ad_clips), 1),
        "uncertain": sum(1 for x in labels if x["speaker"] in ("uncertain", "both", "other")),
        "silent": sum(1 for x in labels if x["speaker"] == "none"),
        "speaker_duration": {sp: round(sum(c.duration for c in non_ad if c.speaker == sp), 1)
                             for sp in sorted({c.speaker for c in non_ad})},
    }
    if log:
        log(f"[视觉剪辑] 镜头 {stats['shots']} 个：说话段 {stats['runs']} 个 → 片段 {stats['clips']} 个；"
            f"过滤画面广告 {stats['ad_shots']} 个镜头（{stats['ad_duration']:g}s）；"
            f"不确定/多人同时说 {stats['uncertain']} 个、没人说话 {stats['silent']} 个")
        if stats.get("speaker_duration"):
            log("[视觉剪辑] 各人物可用时长：" +
                "、".join(f"{k} {v:g}s" for k, v in stats["speaker_duration"].items()))
    return clips, stats


# ---------------------------------------------------------------- 主流程

def vision_edit_video(video: str, out_dir: str, ffmpeg_path: str,
                      options: Optional[VisionEditOptions] = None,
                      log: _LOG = None, on_progress=None,
                      cancel_event=None) -> AiEditResult:
    """视觉剪辑主入口：视频（可无音轨）→ 各人物说话片段。"""
    opts = options or VisionEditOptions()
    vpath = Path(video)
    if not vpath.exists():
        raise FileNotFoundError(f"视频不存在：{video}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work_vision"
    work.mkdir(parents=True, exist_ok=True)

    def _p(cur, total, msg):
        if on_progress:
            on_progress(cur, total, msg)

    _p(0, 100, "视觉剪辑：读取视频信息…")
    duration = probe_duration(ffmpeg_path, str(vpath))
    if duration <= 0:
        raise RuntimeError(f"无法读取视频时长：{video}")

    # 先连接口：连不上立刻报错，不白跑抽帧/检测
    _p(2, 100, "视觉剪辑：连接本地视觉模型…")
    vlm = _Vlm(opts.api_base, opts.model, timeout=opts.timeout, cancel_event=cancel_event)
    if log:
        log(f"[视觉剪辑] 使用视觉模型：{vlm.model} @ {vlm.base}")

    _p(4, 100, "视觉剪辑：检测镜头切换…")
    shots = detect_shots(ffmpeg_path, str(vpath), duration, threshold=opts.scene_threshold,
                         min_shot=opts.min_shot, log=log, cancel_event=cancel_event)
    if not shots:
        raise RuntimeError("没有检测到有效镜头。")

    _p(10, 100, f"视觉剪辑：检测到 {len(shots)} 个镜头，抽取缩略帧…")
    n_frames = extract_frames(ffmpeg_path, str(vpath), work / "frames", fps=opts.fps,
                              width=opts.width, log=log, cancel_event=cancel_event)
    frames = _Frames(work / "frames", opts.fps, n_frames)

    _p(16, 100, "视觉剪辑：识别画面人物…")
    roster = build_roster(vlm, frames, shots, roster_frames=opts.roster_frames,
                          speakers=opts.speakers, log=log, cancel_event=cancel_event)
    if roster and log:
        log("[视觉剪辑] 人物建档：" + "；".join(f'{p["id"]}={p["desc"]}' for p in roster))
    elif not roster and log:
        log("[视觉剪辑] 未能完成人物建档，改为按性别（男士/女士）区分说话人。")

    batch_n = max(1, int(opts.batch_shots or 1))
    if batch_n > 1 and log:
        log(f"[视觉剪辑] 多镜合并送测：每张拼图 {batch_n} 个镜头（{opts.tile_w}x{opts.tile_h}/格）")
    stop_when = None
    _speaker_tgts = tuple(opts.speaker_targets or ())
    if opts.target_sec > 0 or _speaker_tgts:
        # 需要凑够的人数：优先用界面上指定的「说话人数」；给了各人目标则按目标个数；
        # 否则视觉模式默认前 2 位主要说话人（建档里可能有观众/路人，不能要求建档里每个人都达标）
        try:
            k_need = int(opts.speakers or 0)
        except Exception:
            k_need = 0
        if k_need <= 0:
            if _speaker_tgts:
                k_need = len(_speaker_tgts)
            else:
                k_need = max(1, min(2, len(roster))) if roster else 2

        def _enough(lbls: List[dict]) -> bool:
            now, _st = plan_vision_clips(lbls, roster, min_len=opts.min_len, max_len=opts.max_len,
                                         filter_ads=opts.filter_ads, target_sec=opts.target_sec,
                                         overshoot_sec=opts.overshoot_sec,
                                         speaker_targets=_speaker_tgts, log=None)
            totals: Dict[str, float] = {}
            for c in now:
                if not c.ad:
                    totals[c.speaker] = totals.get(c.speaker, 0.0) + c.duration
            tmap = _plan_target_map(now, roster, _speaker_tgts, opts.target_sec)
            if roster:
                order = [lbl for lbl in (_speaker_label(p["id"], roster) for p in roster) if lbl]
                need_spks = order[:k_need] if order else []
            else:
                need_spks = [s for s, _v in sorted(totals.items(), key=lambda kv: -kv[1])[:k_need]]
            if len(need_spks) < k_need:
                return False
            return all(totals.get(s, 0.0) >= tmap.get(s, 0.0) - 1e-6 for s in need_spks)

        stop_when = _enough
        if log:
            if _speaker_tgts:
                parts = "、".join(
                    (f"人物{chr(65 + i)} " + (f"{v / 60.0:.2f}".rstrip("0").rstrip(".") + "分"
                                              if v >= 60 else f"{v:g}秒"))
                    if v > 0 else f"人物{chr(65 + i)} 不限"
                    for i, v in enumerate(_speaker_tgts))
                log(f"[视觉剪辑] 各人目标时长：{parts}（凑够前 {k_need} 位的各自目标即停止往后判断；"
                    f"最多再多保留 {opts.overshoot_sec:g}s 作补充）")
            else:
                log(f"[视觉剪辑] 目标时长：凑够 {k_need} 位说话人各 {opts.target_sec:g}s 即停止往后判断"
                    f"（可在『说话人数』里指定人数）；最多再多保留 {opts.overshoot_sec:g}s 作补充")

    _p(20, 100, "视觉剪辑：判断谁在说话" + (f"（每 {batch_n} 镜一张拼图）…" if batch_n > 1 else "…"))

    def _step(i, n):
        _p(20 + int(i * 65 / max(1, n)), 100, f"视觉剪辑：已判断镜头 {i}/{n} …")

    labels = classify_shots(vlm, frames, shots, roster, log=log, cancel_event=cancel_event,
                            on_step=_step, batch_shots=batch_n, sheet_dir=work / "sheets",
                            tile=(opts.tile_w, opts.tile_h), stop_when=stop_when)
    stopped_early = len(labels) < len(shots)

    # 出现未登记人物 → 用这些镜头补登记并重判
    if roster:
        other_ids = [x["id"] for x in labels
                     if x["speaker"] == "other" or "其他" in x["who"]]
        if other_ids:
            more = build_roster(vlm, frames, shots, roster_frames=min(8, max(4, len(other_ids))),
                                log=log, cancel_event=cancel_event, existing=roster,
                                shot_ids=other_ids)
            if more:
                roster = roster + more
                if log:
                    log("[视觉剪辑] 补充识别到人物：" + "；".join(f'{p["id"]}={p["desc"]}' for p in more))
                by_id = {s["id"]: s for s in shots}
                sub = [by_id[i] for i in other_ids if i in by_id]
                _p(85, 100, f"视觉剪辑：重判含新人物 {len(sub)} 个镜头…")
                redone = classify_shots(vlm, frames, sub, roster, log=log,
                                        cancel_event=cancel_event, batch_shots=batch_n,
                                        sheet_dir=work / "sheets",
                                        tile=(opts.tile_w, opts.tile_h))
                new_by_id = {x["id"]: x for x in redone}
                labels = [new_by_id.get(x["id"], x) for x in labels]

    _p(86, 100, "视觉剪辑：规划片段…")
    clips, stats = plan_vision_clips(labels, roster, min_len=opts.min_len, max_len=opts.max_len,
                                     filter_ads=opts.filter_ads, target_sec=opts.target_sec,
                                     overshoot_sec=opts.overshoot_sec,
                                     speaker_targets=_speaker_tgts, log=log)
    if not any(not c.ad for c in clips):
        raise RuntimeError("没有识别出明确的说话片段（可尝试调小『最短片段』或换用画面更清晰的视频）。")

    def _cut_progress(cur, tot, msg):
        _p(88 + int(11 * cur / max(1, tot)), 100, msg)

    cut_clips(ffmpeg_path, str(vpath), clips, str(out), log=log,
              on_progress=_cut_progress, cancel_event=cancel_event)

    _p(99, 100, "视觉剪辑：把每个人物的片段合并成长片…")
    merged_map = merge_speaker_clips(
        ffmpeg_path, clips, str(out), log=log, cancel_event=cancel_event,
        on_progress=lambda cur, tot, msg: _p(99, 100, msg))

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
        sp["merged"] = merged_map.get(spk, "")
    result = AiEditResult(video=str(vpath), out_dir=str(out), asr_used=False,
                          clips=clips, speakers=speakers,
                          kept=sum(1 for c in clips if not c.ad),
                          ads=sum(1 for c in clips if c.ad))
    meta = {
        "source_video": str(vpath),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "vision",
        "asr_used": False,
        "vision_api": vlm.base,
        "vision_model": vlm.model,
        "roster": roster,
        "options": asdict(opts),
        "speaker_targets": list(_speaker_tgts),
        "stats": stats,
        "shots_total": len(shots),
        "stopped_early": stopped_early,
        "speakers": speakers,
        "shot_labels": labels,
        "clips": [asdict(c) for c in clips],
    }
    (out / "clips.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    if log:
        parts = ", ".join(f"{k}: {v['count']} 段/{v['duration']:.0f}s" for k, v in sorted(speakers.items()))
        log(f"[视觉剪辑] 完成：共 {len(clips)} 段，保留 {result.kept} 段"
            f"（{parts or '无'}），过滤广告画面 {result.ads} 处"
            + (f"，看镜头 {len(labels)}/{len(shots)} 个即达目标" if stopped_early else "")
            + f"；人物长片 → {out / '合集'}")
    _p(100, 100, f"视觉剪辑完成：保留 {result.kept} 段，过滤广告画面 {result.ads} 处")
    return result
