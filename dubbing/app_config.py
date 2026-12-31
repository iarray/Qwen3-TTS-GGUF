"""界面参数配置，保存为 JSON 并启动时自动加载（移植自 AppConfig.cs / ConfigService.cs）"""
from __future__ import annotations

import json
import os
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

# 音频质量选项
AUDIO_SEGMENT_FORMATS = ("wav", "flac")            # 分段缓存格式（wav 无损 / flac 无损压缩）
AUDIO_OUTPUT_FORMATS = ("wav", "flac", "mp3", "m4a")  # 合成音频格式
AUDIO_BITRATES = ("128k", "192k", "256k", "320k")  # 有损格式码率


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
class FileDubConfig:
    """按字幕文件保存的「配音项」（不同 SRT 可各用各的区间/语言/角色映射等）"""
    text_lang: str = "中文"
    start_index: int = 0
    end_index: int = 0
    default_role_name: str = ""
    strict_duration: bool = True
    max_speed_factor: float = 2.0
    silence_ms: int = 300
    gap_mode: str = "MinGap"
    short_merge_enabled: bool = DEFAULT_SHORT_MERGE["enabled"]
    short_merge_chars: int = DEFAULT_SHORT_MERGE["chars"]
    role_settings: Dict[str, RoleVoiceSetting] = field(default_factory=dict)


def file_config_key(path: str) -> str:
    """字幕文件在 file_projects 中的键：绝对路径规范化（Windows 不区分大小写）"""
    return os.path.normcase(os.path.abspath(str(path)))


def template_file_config(cfg: "AppConfig") -> FileDubConfig:
    """新建字幕文件时的默认配音项：沿用 AppConfig 顶层的全局默认字段"""
    return FileDubConfig(
        text_lang=cfg.text_lang,
        start_index=int(cfg.start_index),
        end_index=int(cfg.end_index),
        default_role_name=cfg.default_role_name,
        strict_duration=bool(cfg.strict_duration),
        max_speed_factor=float(cfg.max_speed_factor),
        silence_ms=int(cfg.silence_ms),
        gap_mode=cfg.gap_mode,
        short_merge_enabled=bool(cfg.short_merge_enabled),
        short_merge_chars=int(cfg.short_merge_chars),
        role_settings=dict(cfg.role_settings),
    )


def file_config_to_dict(fc: FileDubConfig) -> dict:
    return {
        "text_lang": fc.text_lang,
        "start_index": int(fc.start_index),
        "end_index": int(fc.end_index),
        "default_role_name": fc.default_role_name,
        "strict_duration": bool(fc.strict_duration),
        "max_speed_factor": float(fc.max_speed_factor),
        "silence_ms": int(fc.silence_ms),
        "gap_mode": fc.gap_mode,
        "short_merge_enabled": bool(fc.short_merge_enabled),
        "short_merge_chars": int(fc.short_merge_chars),
        "role_settings": {
            str(k): (asdict(v) if isinstance(v, RoleVoiceSetting) else dict(v))
            for k, v in (fc.role_settings or {}).items()
        },
    }


def file_config_from_dict(data: dict, fallback: FileDubConfig) -> FileDubConfig:
    """容错解析：缺字段回落到模板；兼容旧配置里只有部分字段的情况"""
    data = data or {}
    roles = {}
    raw_roles = data.get("role_settings") or {}
    if isinstance(raw_roles, dict):
        for k, v in raw_roles.items():
            if isinstance(v, dict) and ("name" in v or "enabled" in v):
                roles[str(k)] = RoleVoiceSetting(
                    enabled=bool(v.get("enabled", True)), name=str(v.get("name", "") or ""))
            elif isinstance(v, str):
                roles[str(k)] = RoleVoiceSetting(enabled=True, name=v)
    return FileDubConfig(
        text_lang=str(data.get("text_lang", fallback.text_lang) or fallback.text_lang),
        start_index=max(0, int(data.get("start_index", fallback.start_index) or 0)),
        end_index=max(0, int(data.get("end_index", fallback.end_index) or 0)),
        default_role_name=str(data.get("default_role_name", fallback.default_role_name) or ""),
        strict_duration=bool(data.get("strict_duration", fallback.strict_duration)),
        max_speed_factor=float(data.get("max_speed_factor", fallback.max_speed_factor)),
        silence_ms=max(0, int(data.get("silence_ms", fallback.silence_ms))),
        gap_mode=str(data.get("gap_mode", fallback.gap_mode) or "MinGap"),
        short_merge_enabled=bool(data.get("short_merge_enabled", fallback.short_merge_enabled)),
        short_merge_chars=max(0, min(20, int(
            data.get("short_merge_chars", fallback.short_merge_chars)))),
        role_settings=roles,
    )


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
    # 引擎池：并发加载的引擎实例数（1 = 单实例；2~4 = 多实例并行处理多个字幕文件/多条字幕）
    engine_pool_size: int = 2
    # 同时进行的字幕配音任务数上限（超过上限的新任务进入排队，完成一个自动开始下一个）
    max_concurrent_tasks: int = 2
    # 配音流程正常结束后自动合成整段音频（多文件各自完成后各自合成；有未完成条目时跳过）
    auto_merge_after_dub: bool = True
    autoplay: bool = True  # 自动播放开关（持久化）
    # 字幕生成：短句合并阈值（含标点，<= 该值合并；0 关闭合并——默认 0，与旧版拆分一致）
    merge_threshold: int = 0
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
    # 全局默认角色映射（旧版字段，保留兼容；实际每个字幕文件用 file_projects 中的独立映射）
    role_settings: Dict[str, RoleVoiceSetting] = field(default_factory=dict)
    character_videos: Dict[str, CharacterVideoSetting] = field(default_factory=dict)
    # 多字幕文件：已打开的字幕文件列表 / 上次激活文件 / 多文件配音时选中的自动播放文件
    open_srt_paths: List[str] = field(default_factory=list)
    playback_srt_path: str = ""
    # 按字幕文件保存的配音项：{规范化绝对路径: FileDubConfig dict}
    file_projects: Dict[str, dict] = field(default_factory=dict)
    # 音频质量：分段缓存格式 / 合成音频格式 / 有损码率
    audio_segment_format: str = "wav"
    audio_output_format: str = "wav"
    audio_output_bitrate: str = "192k"
    # 视频成片后期（合并视频时生效）：合成配音音轨 / 白字黑边字幕 / 右上角水印
    video_use_dubbing_audio: bool = True
    video_burn_subtitles: bool = True
    video_watermark_enabled: bool = True
    video_watermark_text: str = "视频仅供学习参考\n观点仅代表嘉宾\n不代表本人"
    video_watermark_show_date: bool = True
    video_watermark_date: str = ""          # 空 = 使用当天日期（YYYY.MM.DD）
    video_watermark_align: str = "right"    # right / center / left
    # AI 剪辑：从一段视频里剪出每个说话人的片段，供视频合成使用
    ai_edit_asr_dir: str = ""               # 本地 Qwen3-ASR-GGUF 项目目录（空 = 自动探测）
    ai_edit_clip_min: float = 3.0           # 片段最短秒数
    ai_edit_clip_max: float = 12.0          # 片段最长秒数
    ai_edit_filter_ads: bool = True         # 关键词规则过滤广告/赞助片段
    ai_edit_use_llm: bool = False           # 用本地大模型（Qwen3-8B）复核广告
    ai_edit_llm_model: str = ""             # 本地 GGUF 文本模型路径（空 = 自动查找）
    # AI 剪辑 · 视觉模式（纯看画面判断谁在说话，不需要音轨）
    ai_edit_mode: str = "vision"            # 默认 vision（纯看画面，不检测音轨，省时）| auto | asr | srt（复用已有字幕）
    ai_edit_vision_api: str = "http://127.0.0.1:8085/v1"   # 本地视觉大模型接口（OpenAI 兼容）
    ai_edit_vision_model: str = ""          # 视觉模型名（空 = 自动取 /v1/models 里的已加载模型）
    ai_edit_vision_batch: int = 9           # 多镜合并送测：每张拼图包含的镜头数（1 = 逐镜头）
    ai_edit_target_sec: float = 0.0         # 每位说话人目标时长（秒）；0 = 剪完整片；达到即停止往后判断
    ai_edit_target_over_sec: float = 60.0   # 达到目标后最多再多保留的补充时长（秒）
    ai_edit_target_speakers: str = ""       # 各人目标时长（分钟，按人物A/B/…顺序，如 "1.5,6"；空 = 每人同目标）
    ai_edit_srt: str = ""                   # 已有字幕 SRT 路径（AI 剪辑「已有字幕」方式用；空 = 自动找同名字幕）
    ai_edit_skip_intro_sec: float = 0.0     # 跳过片头秒数（取中段，避开开场广告/片头）；0 = 不手动跳
    ai_edit_skip_outro_sec: float = 0.0     # 跳过片尾秒数；0 = 到结尾
    ai_edit_auto_skip_intro: bool = True    # 自动跳过开场连续广告/赞助/引导关注段（字幕文本可识别时）
    # 语音识别（独立页面；AI 剪辑的语音识别模式也复用这里的引擎设置，不再写死 Qwen3-ASR 项目）
    asr_engine: str = "auto"                # auto | qwen_local | parakeet | http | faster_whisper
    asr_api: str = "http://127.0.0.1:8000/v1"   # OpenAI 兼容 /audio/transcriptions 接口地址
    asr_api_key: str = ""                   # 可选 Bearer Token（本地服务一般留空）
    asr_model: str = ""                     # 接口模型名 / faster-whisper 模型名（空 = 默认）
    asr_language: str = "auto"              # auto | zh | en | ...
    asr_speakers: int = 0                   # 0 = 自动；>0 时 Qwen 分离直接指定人数 / Nemotron 分离作为人数上限
    asr_qwen_dir: str = ""                  # 本地 Qwen3-ASR-GGUF 项目目录（空 = 自动探测）
    asr_parakeet_dir: str = ""              # 本地 Parakeet 模型目录（sherpa-onnx；空 = 自动探测 models/asr/…）
    asr_diarize: bool = True                # Parakeet 是否做说话人识别（本地 Nemotron-3 分离；模型缺失自动跳过）
    asr_diar_model: str = ""                # Nemotron-3 分离模型 .onnx 或其所在目录（空 = 自动探测 models/asr/…）

    def file_cfg(self, srt_path: str) -> FileDubConfig:
        key = file_config_key(srt_path)
        raw = self.file_projects.get(key)
        if raw is None:
            # 旧配置迁移：只用顶层默认值，角色映射沿用全局 role_settings（首次加载时会按 SRT 角色裁掉无关项）
            return template_file_config(self)
        return file_config_from_dict(raw, template_file_config(self))

    def set_file_cfg(self, srt_path: str, fc: FileDubConfig) -> None:
        self.file_projects[file_config_key(srt_path)] = file_config_to_dict(fc)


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
            cfg.engine_pool_size = max(1, min(4, int(data.get("engine_pool_size", 2) or 2)))
            cfg.max_concurrent_tasks = max(1, min(8, int(
                data.get("max_concurrent_tasks", 2) or 2)))
            cfg.auto_merge_after_dub = bool(data.get("auto_merge_after_dub", True))
            cfg.autoplay = bool(data.get("autoplay", True))
            cfg.merge_threshold = max(0, int(data.get("merge_threshold", 0)))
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
            raw_open = data.get("open_srt_paths")
            cfg.open_srt_paths = [str(x) for x in raw_open if str(x).strip()] \
                if isinstance(raw_open, (list, tuple)) else []
            cfg.playback_srt_path = str(data.get("playback_srt_path", "") or "")
            raw_fp = data.get("file_projects")
            if isinstance(raw_fp, dict):
                cfg.file_projects = {str(k): v for k, v in raw_fp.items() if isinstance(v, dict)}
            seg_fmt = str(data.get("audio_segment_format", "wav") or "wav").lower()
            cfg.audio_segment_format = seg_fmt if seg_fmt in AUDIO_SEGMENT_FORMATS else "wav"
            out_fmt = str(data.get("audio_output_format", "wav") or "wav").lower()
            cfg.audio_output_format = out_fmt if out_fmt in AUDIO_OUTPUT_FORMATS else "wav"
            bitrate = str(data.get("audio_output_bitrate", "192k") or "192k").lower()
            cfg.audio_output_bitrate = bitrate if bitrate in AUDIO_BITRATES else "192k"
            # 视频成片后期
            cfg.video_use_dubbing_audio = bool(data.get("video_use_dubbing_audio", True))
            cfg.video_burn_subtitles = bool(data.get("video_burn_subtitles", True))
            cfg.video_watermark_enabled = bool(data.get("video_watermark_enabled", True))
            wm_text = data.get("video_watermark_text")
            if isinstance(wm_text, str):
                cfg.video_watermark_text = wm_text
            cfg.video_watermark_show_date = bool(data.get("video_watermark_show_date", True))
            cfg.video_watermark_date = str(data.get("video_watermark_date", "") or "")
            align = str(data.get("video_watermark_align", "right") or "right").lower()
            cfg.video_watermark_align = align if align in ("right", "center", "left") else "right"
            # AI 剪辑
            cfg.ai_edit_asr_dir = str(data.get("ai_edit_asr_dir", "") or "")
            try:
                cmin = float(data.get("ai_edit_clip_min", 3.0) or 3.0)
                cmax = float(data.get("ai_edit_clip_max", 12.0) or 12.0)
            except (TypeError, ValueError):
                cmin, cmax = 3.0, 12.0
            cmin = max(0.5, min(120.0, cmin))
            cmax = max(1.0, min(600.0, cmax))
            if cmax < cmin:
                cmin, cmax = min(cmin, cmax), max(cmin, cmax)
            cfg.ai_edit_clip_min, cfg.ai_edit_clip_max = cmin, cmax
            cfg.ai_edit_filter_ads = bool(data.get("ai_edit_filter_ads", True))
            cfg.ai_edit_use_llm = bool(data.get("ai_edit_use_llm", False))
            cfg.ai_edit_llm_model = str(data.get("ai_edit_llm_model", "") or "")
            mode = str(data.get("ai_edit_mode", "vision") or "vision").lower()
            cfg.ai_edit_mode = mode if mode in ("auto", "vision", "asr", "srt") else "vision"
            vapi = str(data.get("ai_edit_vision_api", "") or "").strip()
            cfg.ai_edit_vision_api = vapi or "http://127.0.0.1:8085/v1"
            cfg.ai_edit_vision_model = str(data.get("ai_edit_vision_model", "") or "").strip()
            try:
                cfg.ai_edit_vision_batch = max(1, min(16, int(data.get("ai_edit_vision_batch", 9) or 9)))
            except (TypeError, ValueError):
                cfg.ai_edit_vision_batch = 9
            try:
                tsec = float(data.get("ai_edit_target_sec", 0.0) or 0.0)
            except (TypeError, ValueError):
                tsec = 0.0
            cfg.ai_edit_target_sec = max(0.0, min(3600.0, tsec))
            try:
                tover = data.get("ai_edit_target_over_sec", 60.0)
                tover = 60.0 if tover is None else float(tover)
            except (TypeError, ValueError):
                tover = 60.0
            cfg.ai_edit_target_over_sec = max(0.0, min(300.0, tover))
            cfg.ai_edit_target_speakers = str(data.get("ai_edit_target_speakers", "") or "").strip()
            cfg.ai_edit_srt = str(data.get("ai_edit_srt", "") or "").strip()
            try:
                _si = float(data.get("ai_edit_skip_intro_sec", 0.0) or 0.0)
            except (TypeError, ValueError):
                _si = 0.0
            try:
                _so = float(data.get("ai_edit_skip_outro_sec", 0.0) or 0.0)
            except (TypeError, ValueError):
                _so = 0.0
            cfg.ai_edit_skip_intro_sec = max(0.0, min(7200.0, _si))
            cfg.ai_edit_skip_outro_sec = max(0.0, min(7200.0, _so))
            _auto_intro = data.get("ai_edit_auto_skip_intro", True)
            cfg.ai_edit_auto_skip_intro = (
                _auto_intro if isinstance(_auto_intro, bool)
                else str(_auto_intro).strip().lower() not in ("0", "false", "no", "off", "否", ""))
            # 语音识别（独立页面 / AI 剪辑共用）
            aeng = str(data.get("asr_engine", "auto") or "auto").strip().lower()
            cfg.asr_engine = aeng if aeng in ("auto", "qwen_local", "parakeet", "http", "faster_whisper") else "auto"
            cfg.asr_api = str(data.get("asr_api", "") or "").strip() or "http://127.0.0.1:8000/v1"
            cfg.asr_api_key = str(data.get("asr_api_key", "") or "").strip()
            cfg.asr_model = str(data.get("asr_model", "") or "").strip()
            cfg.asr_language = str(data.get("asr_language", "auto") or "auto").strip() or "auto"
            try:
                cfg.asr_speakers = max(0, min(16, int(data.get("asr_speakers", 0) or 0)))
            except (TypeError, ValueError):
                cfg.asr_speakers = 0
            cfg.asr_qwen_dir = str(data.get("asr_qwen_dir", "") or "").strip()
            cfg.asr_parakeet_dir = str(data.get("asr_parakeet_dir", "") or "").strip()
            _diar = data.get("asr_diarize", True)
            cfg.asr_diarize = (_diar if isinstance(_diar, bool)
                               else str(_diar).strip().lower() not in ("0", "false", "no", "off", "否", ""))
            cfg.asr_diar_model = str(data.get("asr_diar_model", "") or "").strip()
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