"""解析带 [角色] 标记的 SRT 字幕（移植自 SrtParser.cs）"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

_INDEX_RE = re.compile(r"^\d+\s*$")
_TIME_RE = re.compile(r"^(\d{1,2}:\d{2}:\d{2,3}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2,3}[,.]\d{1,3})")
_ROLE_RE = re.compile(r"^\[([^\[\]]+)\]\s*(.*)$")


@dataclass
class SubtitleItem:
    """单条字幕及其配音状态"""
    index: int
    start: float  # 秒
    end: float    # 秒
    role: str = "默认"
    text: str = ""
    audio_path: str = ""
    done: bool = False

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def start_text(self) -> str:
        return _fmt_ts(self.start)

    @property
    def end_text(self) -> str:
        return _fmt_ts(self.end)

    @property
    def status_text(self) -> str:
        return "已完成" if self.done else ""


def _fmt_ts(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _parse_time(s: str) -> float:
    s = s.strip().replace(",", ".")
    parts = s.split(":")
    h = int(parts[0])
    m = int(parts[1])
    sec = float(parts[2])
    return h * 3600 + m * 60 + sec


def _read_all_lines(path: str) -> List[str]:
    p = Path(path)
    try:
        return p.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return p.read_text(encoding="gbk").splitlines()


def split_role(text_lines: List[str]) -> Tuple[str, str]:
    """从字幕文本行中拆分 [角色名] 与台词；无标记归入『默认』角色"""
    if not text_lines:
        return ("默认", "")
    first = text_lines[0]
    m = _ROLE_RE.match(first)
    if m:
        role = m.group(1).strip() or "默认"
        rest: List[str] = []
        tail = m.group(2).strip()
        if tail:
            rest.append(tail)
        rest.extend(text_lines[1:])
        return (role, "\n".join(rest).strip())
    return ("默认", "\n".join(text_lines).strip())


def parse(path: str) -> List[SubtitleItem]:
    lines = _read_all_lines(path)
    items: List[SubtitleItem] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if not _INDEX_RE.match(line):
            i += 1
            continue
        index = int(line)
        i += 1
        if i >= n:
            break
        tm = _TIME_RE.match(lines[i].strip())
        if not tm:
            i += 1
            continue
        start = _parse_time(tm.group(1))
        end = _parse_time(tm.group(2))
        i += 1
        text_lines: List[str] = []
        while i < n and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1
        role, text = split_role(text_lines)
        items.append(SubtitleItem(index=index, start=start, end=end, role=role, text=text))
    return items


def get_roles(items: List[SubtitleItem]) -> List[str]:
    seen = []
    for it in items:
        if it.role not in seen:
            seen.append(it.role)
    return seen