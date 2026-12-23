"""软件目录结构：config.json / dict.txt / record / output（均位于项目根目录）

PyInstaller 打包后：__file__ 指向 _MEIPASS 临时目录（退出即删），
持久化数据必须放到 exe 所在目录（sys.executable 的父目录）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        # 打包后：exe 所在目录（持久化，config/dict/record/output 都写这里）
        return Path(sys.executable).resolve().parent
    # 源码运行：dubbing 包的上一级 = 项目根目录
    return Path(__file__).resolve().parent.parent


BASE_DIR = _base_dir()

CONFIG_FILE = BASE_DIR / "config.json"
DICT_FILE = BASE_DIR / "dict.txt"
RECORD_DIR = BASE_DIR / "record"
OUTPUT_DIR = BASE_DIR / "output"


def ensure_dirs() -> None:
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def record_file_for(srt_path: str) -> Path:
    """.rec 记录文件：字幕文件名 + .rec，例如 demo.srt → record/demo.srt.rec"""
    return RECORD_DIR / (Path(srt_path).name + ".rec")


def segment_dir_for(srt_path: str) -> Path:
    """分段音频缓存目录：record/字幕名/"""
    return RECORD_DIR / Path(srt_path).stem


def segment_file(srt_path: str, index: int) -> Path:
    return segment_dir_for(srt_path) / f"{index:04d}.wav"


def output_file_for(srt_path: str) -> Path:
    return OUTPUT_DIR / (Path(srt_path).stem + ".wav")


def mapping_file_for(srt_path: str) -> Path:
    return OUTPUT_DIR / (Path(srt_path).stem + "_mapping.txt")


def mapping_srt_for(srt_path: str) -> Path:
    return OUTPUT_DIR / (Path(srt_path).stem + "_mapping.srt")


def rule_srt_for(srt_path: str) -> Path:
    return OUTPUT_DIR / (Path(srt_path).stem + "_rule.srt")


# ---------- 视频合成（移植自 srt-video-merger）----------

def video_record_file_for(srt_path: str) -> Path:
    """.vrec 视频分段记录（与音频 .rec 分开，避免互相覆盖）"""
    return RECORD_DIR / (Path(srt_path).name + ".vrec")


def video_segment_dir_for(srt_path: str) -> Path:
    """视频分段缓存目录：record/字幕名_video/"""
    return RECORD_DIR / (Path(srt_path).stem + "_video")


def video_output_file_for(srt_path: str) -> Path:
    """合并后的视频输出：output/字幕名_merged.mp4"""
    return OUTPUT_DIR / (Path(srt_path).stem + "_merged.mp4")