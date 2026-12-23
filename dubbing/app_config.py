"""界面参数配置，保存为 JSON 并启动时自动加载（移植自 AppConfig.cs / ConfigService.cs）"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

from . import app_paths


@dataclass
class RefAudioItem:
    """自定义参考音频：用于克隆音色的参考音频 + 参考文本"""
    name: str = ""
    audio_path: str = ""
    text: str = ""
    language: str = "中文"


@dataclass
class RoleVoiceSetting:
    """角色声音配置：只用参考音频（克隆）"""
    enabled: bool = True
    name: str = ""


@dataclass
class CharacterVideoSetting:
    """视频合成：角色 -> 关联视频（一个或多个视频用 ; 分隔，当前接口存单路径）"""
    enabled: bool = True
    video_path: str = ""


@dataclass
class AppConfig:
    ffmpeg_path: str = "ffmpeg"
    model_dir: str = "model-base"  # 引擎模型目录（相对项目根或绝对路径）
    last_srt_path: str = ""
    start_index: int = 0
    end_index: int = 0
    text_lang: str = "中文"
    default_role_name: str = ""
    strict_duration: bool = True
    max_speed_factor: float = 2.0
    silence_ms: int = 300
    # 行间静音模式：MinGap=每段之间固定插 silence_ms（时间轴压缩）；
    # OriginalGap=按原字幕空档留白，配音与视频同步（不足 silence_ms 时按 silence_ms 兜底）
    gap_mode: str = "MinGap"
    temperature: float = 0.75
    top_k: int = 15
    top_p: float = 0.8
    autoplay: bool = True  # 自动播放开关（持久化）
    ref_audios: List[RefAudioItem] = field(default_factory=list)
    role_settings: Dict[str, RoleVoiceSetting] = field(default_factory=dict)
    character_videos: Dict[str, CharacterVideoSetting] = field(default_factory=dict)


def load() -> AppConfig:
    try:
        p = app_paths.CONFIG_FILE
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            cfg = AppConfig()
            cfg.ffmpeg_path = data.get("ffmpeg_path", cfg.ffmpeg_path)
            cfg.model_dir = data.get("model_dir", cfg.model_dir)
            cfg.last_srt_path = data.get("last_srt_path", "")
            cfg.start_index = int(data.get("start_index", 0))
            cfg.end_index = int(data.get("end_index", 0))
            cfg.text_lang = data.get("text_lang", "中文")
            cfg.default_role_name = data.get("default_role_name", "")
            cfg.strict_duration = bool(data.get("strict_duration", True))
            cfg.max_speed_factor = float(data.get("max_speed_factor", 2.0))
            cfg.silence_ms = int(data.get("silence_ms", 300))
            cfg.gap_mode = data.get("gap_mode", "MinGap")
            cfg.temperature = float(data.get("temperature", 0.75))
            cfg.top_k = int(data.get("top_k", 15))
            cfg.top_p = float(data.get("top_p", 0.8))
            cfg.autoplay = bool(data.get("autoplay", True))
            cfg.ref_audios = [RefAudioItem(**r) for r in data.get("ref_audios", [])]
            cfg.role_settings = {
                k: RoleVoiceSetting(**v) for k, v in data.get("role_settings", {}).items()
            }
            cfg.character_videos = {
                k: CharacterVideoSetting(**v) for k, v in data.get("character_videos", {}).items()
            }
            return cfg
    except Exception:
        pass
    return AppConfig()


def save(config: AppConfig) -> None:
    try:
        p = app_paths.CONFIG_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(config)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass