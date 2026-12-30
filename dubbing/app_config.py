"""界面参数配置，保存为 JSON 并启动时自动加载（移植自 AppConfig.cs / ConfigService.cs）"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

from . import app_paths

# 韵律边界四级默认规则（索引 0~3 对应 #1~#4）
#   action: none=不处理 / punct=插入标点 / segment=分段合成+段间静音
DEFAULT_PROSODY_ACTIONS = ("none", "none", "punct", "punct")
DEFAULT_PROSODY_PUNCTS = ("", "", "，", "。")
DEFAULT_PROSODY_PAUSE_MS = (0, 0, 0, 250)
PROSODY_ACTION_OPTIONS = ("none", "punct", "segment")

# 采样参数默认值（设置窗口「恢复默认」按钮使用；全局作用于所有配音）
DEFAULT_SAMPLING = {
    "temperature": 0.75,
    "top_k": 15,
    "top_p": 0.8,
    "min_p": 0.0,
    "sub_temperature": 0.8,
}

# 音色离群自检默认值（每行配音后与锚点 spk_emb 比对，离群时收紧采样重试）
# 阈值 0.965：实测同一角色正常句多在 0.976~0.983，低于 ~0.965 时人耳可听出音色异常
DEFAULT_VOICE_CHECK = {
    "enabled": True,
    "threshold": 0.965,
    "max_retries": 3,
}
VOICE_CHECK_MIN_CHARS = 8  # 旧版仅对 <=8 字短句自检；现已改为每行检测，保留常量兼容

# 极短句与下一行合并配音（可配置，默认 <=5 字，同角色最多连并 3 行）
DEFAULT_SHORT_MERGE = {
    "enabled": True,
    "chars": 5,
}
SHORT_MERGE_MAX_LINES = 3  # 一组最多合并几行，避免长文本拼接
SHORT_MERGE_MAX_GAP_SEC = 1.0  # 相邻字幕时间空档超过该值不合并


def normalize_prosody_actions(value) -> List[str]:
    """规范化四级动作（长度固定 4，非法值回落默认）"""
    default = list(DEFAULT_PROSODY_ACTIONS)
    if not isinstance(value, (list, tuple)):
        return default
    out = []
    for i in range(4):
        v = str(value[i]) if i < len(value) else default[i]
        out.append(v if v in PROSODY_ACTION_OPTIONS else default[i])
    return out


def normalize_prosody_list(value, default) -> List:
    """把长度不足/超出的列表补齐/截断到默认长度 4"""
    default = list(default)
    if not isinstance(value, (list, tuple)):
        return default
    out = list(value[:4])
    out += default[len(out):]
    return out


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
    polyphone_dir: str = ""        # g2pW 多音字模型目录（空 = 默认 BASE_DIR/models/g2pw）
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
    min_p: float = 0.0               # Talker Min-P 采样阈值（过滤低概率噪声）
    sub_temperature: float = 0.8     # Predictor 阶段温度（越低声学越稳定）
    talker_gguf: str = ""            # Talker 量化文件名（空=默认 q5_k；可在设置里切换 q8_0）
    voice_check_enabled: bool = True       # 每行音色离群自检
    voice_check_threshold: float = 0.965   # 与角色锚点 spk_emb 的余弦相似度阈值
    voice_check_max_retries: int = 3       # 离群时最多重试次数（取 sim 最高的一版）
    autoplay: bool = True  # 自动播放开关（持久化）
    # 字幕生成：短句合并阈值（含标点，<= 该值合并；0 关闭合并）
    merge_threshold: int = 4
    # 配音时极短句与下一行同角色字幕合并为一次合成（两行仍映射同一音频）
    short_merge_enabled: bool = DEFAULT_SHORT_MERGE["enabled"]
    short_merge_chars: int = DEFAULT_SHORT_MERGE["chars"]
    # 韵律断句（只改送 TTS 的文本，不改字幕/右侧列表）
    # prosody_backend: "ernie" | "spanpsp" | "rule" | "off"
    prosody_enabled: bool = True
    prosody_backend: str = "ernie"
    prosody_dir: str = ""     # 韵律模型目录（空 = BASE_DIR/models/prosody）
    prosody_actions: List[str] = field(
        default_factory=lambda: list(DEFAULT_PROSODY_ACTIONS))
    prosody_puncts: List[str] = field(
        default_factory=lambda: list(DEFAULT_PROSODY_PUNCTS))
    prosody_pause_ms: List[int] = field(
        default_factory=lambda: list(DEFAULT_PROSODY_PAUSE_MS))
    # 中英混读分段合成（默认关闭）
    mixed_lang_enabled: bool = False
    mixed_lang_min_letters: int = 3  # 连续英文字母数 > 该值才切为英文片段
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
            cfg.polyphone_dir = data.get("polyphone_dir", cfg.polyphone_dir)
            cfg.last_srt_path = data.get("last_srt_path", "")
            cfg.start_index = int(data.get("start_index", 0))
            cfg.end_index = int(data.get("end_index", 0))
            cfg.text_lang = data.get("text_lang", "中文")
            cfg.default_role_name = data.get("default_role_name", "")
            cfg.strict_duration = bool(data.get("strict_duration", True))
            cfg.max_speed_factor = float(data.get("max_speed_factor", 2.0))
            cfg.silence_ms = int(data.get("silence_ms", 300))
            cfg.gap_mode = data.get("gap_mode", "MinGap")
            cfg.temperature = float(data.get("temperature", DEFAULT_SAMPLING["temperature"]))
            cfg.top_k = int(data.get("top_k", DEFAULT_SAMPLING["top_k"]))
            cfg.top_p = float(data.get("top_p", DEFAULT_SAMPLING["top_p"]))
            cfg.min_p = max(0.0, min(1.0, float(data.get("min_p", DEFAULT_SAMPLING["min_p"]))))
            cfg.sub_temperature = max(0.0, min(1.5, float(
                data.get("sub_temperature", DEFAULT_SAMPLING["sub_temperature"]))))
            cfg.talker_gguf = str(data.get("talker_gguf", "") or "")
            cfg.voice_check_enabled = bool(
                data.get("voice_check_enabled", DEFAULT_VOICE_CHECK["enabled"]))
            cfg.voice_check_threshold = max(0.0, min(1.0, float(
                data.get("voice_check_threshold", DEFAULT_VOICE_CHECK["threshold"]))))
            cfg.voice_check_max_retries = max(0, min(5, int(
                data.get("voice_check_max_retries", DEFAULT_VOICE_CHECK["max_retries"]))))
            cfg.autoplay = bool(data.get("autoplay", True))
            cfg.merge_threshold = max(0, int(data.get("merge_threshold", 4)))
            cfg.short_merge_enabled = bool(
                data.get("short_merge_enabled", DEFAULT_SHORT_MERGE["enabled"]))
            cfg.short_merge_chars = max(0, min(20, int(
                data.get("short_merge_chars", DEFAULT_SHORT_MERGE["chars"]))))
            backend = str(data.get("prosody_backend") or "").strip().lower()
            if backend not in ("ernie", "spanpsp", "rule", "off"):
                backend = "ernie" if bool(data.get("prosody_enabled", True)) else "off"
            cfg.prosody_backend = backend
            cfg.prosody_enabled = (backend != "off")
            cfg.prosody_dir = str(data.get("prosody_dir", "") or "")
            cfg.prosody_actions = normalize_prosody_actions(
                data.get("prosody_actions"))
            vals = normalize_prosody_list(
                [str(x) for x in (data.get("prosody_puncts") or [])]
                if isinstance(data.get("prosody_puncts"), (list, tuple)) else None,
                DEFAULT_PROSODY_PUNCTS)
            cfg.prosody_puncts = vals
            raw_pause = data.get("prosody_pause_ms")
            if isinstance(raw_pause, (list, tuple)):
                try:
                    raw_pause = [max(0, int(x)) for x in raw_pause]
                except Exception:
                    raw_pause = None
            else:
                raw_pause = None
            cfg.prosody_pause_ms = normalize_prosody_list(
                raw_pause, DEFAULT_PROSODY_PAUSE_MS)
            cfg.mixed_lang_enabled = bool(data.get("mixed_lang_enabled", False))
            cfg.mixed_lang_min_letters = max(
                0, int(data.get("mixed_lang_min_letters", 3)))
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