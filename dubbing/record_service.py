"""管理 .rec 记录文件。每行格式：【序号】#【wav路径】（移植自 RecordService.cs）"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from . import app_paths
from .srt_parser import SubtitleItem

_LINE_RE = re.compile(r"^【\s*(\d+)\s*】#【(.+?)】\s*$")


def _parse_file(path: Path) -> Dict[int, str]:
    result: Dict[int, str] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _LINE_RE.match(line.strip())
        if not m:
            continue
        idx = int(m.group(1))
        p = m.group(2).strip()
        if p:
            result[idx] = p
    return dict(sorted(result.items()))


def load(srt_path: str) -> Dict[int, str]:
    return _parse_file(app_paths.record_file_for(srt_path))


def import_file(rec_path: str) -> Dict[int, str]:
    return _parse_file(Path(rec_path))


def save(srt_path: str, items: List[SubtitleItem]) -> None:
    file = app_paths.record_file_for(srt_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for it in sorted(items, key=lambda x: x.index):
        if it.done and it.audio_path and Path(it.audio_path).exists():
            lines.append(f"【{it.index}】#【{it.audio_path}】")
    file.write_text("\n".join(lines), encoding="utf-8")