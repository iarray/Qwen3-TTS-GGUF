"""词替换词典（移植自 WordReplacement.cs）：dict.txt 每行 关键词,替换值"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from . import app_paths


class WordReplacement:
    def __init__(self, dictionary: Dict[str, str] | None = None):
        self._dict: Dict[str, str] = dictionary or {}

    def keys(self):
        """当前手动词典的原词列表（供多音字替换判断优先级）"""
        return list(self._dict.keys())

    def replace(self, text: str) -> str:
        ret = text
        for k, v in self._dict.items():
            ret = ret.replace(k, v)
        return ret

    @staticmethod
    def load() -> "WordReplacement":
        try:
            p = app_paths.DICT_FILE
            if p.exists():
                return WordReplacement(_read_dict(p))
            else:
                p.touch()
        except Exception:
            pass
        return WordReplacement()


def _read_dict(path: Path) -> Dict[str, str]:
    d: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        trim = line.strip()
        if not trim:
            continue
        idx = trim.find(",")
        if idx <= 0:
            continue
        k = trim[:idx].strip()
        v = trim[idx + 1:].strip()
        if k not in d:
            d[k] = v
    return d