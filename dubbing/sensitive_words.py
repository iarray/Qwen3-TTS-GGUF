"""字幕生成敏感词检测（移植自 srt-helper 的 Form1.cs 敏感词检查）

默认词表与原 srt-helper 完全一致；若项目根目录存在 sensitive_words.txt
（一行一个词，UTF-8），则以该文件内容为准，方便在 GUI 里增删词汇。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from dubbing import app_paths

DEFAULT_SENSITIVE_WORDS = (
    "习近平", "习主席", "共产党", "胡锦涛", "江泽民", "中共",
    "毛泽东", "毛主席", "邓小平", "天安门", "文化大革命", "文革",
    "江青", "四人帮", "达赖", "间谍",
)


def load_words(path: Optional[Path] = None) -> List[str]:
    """读取敏感词表：自定义文件存在时以其为准，否则使用内置默认词表"""
    p = Path(path) if path is not None else app_paths.SENSITIVE_FILE
    if p.exists():
        try:
            words = [line.strip() for line in p.read_text(
                encoding="utf-8-sig").splitlines() if line.strip()]
            return list(dict.fromkeys(words))
        except OSError:
            pass
    return list(DEFAULT_SENSITIVE_WORDS)


def save_words(words: Iterable[str], path: Optional[Path] = None) -> Path:
    """保存敏感词表（一行一个词）"""
    p = Path(path) if path is not None else app_paths.SENSITIVE_FILE
    cleaned = list(dict.fromkeys(w.strip() for w in words if w.strip()))
    p.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")
    return p


def find_sensitive_words(text: str, words: Optional[Iterable[str]] = None) -> List[str]:
    """返回文本中命中的敏感词（保序、去重）"""
    ws = words if words is not None else load_words()
    return [w for w in dict.fromkeys(ws) if w and w in text]
