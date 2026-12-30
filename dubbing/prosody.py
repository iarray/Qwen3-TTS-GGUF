"""韵律边界（#1~#4）与中英混读分段：把送 TTS 的文本整理为合成计划

边界等级（与设置里的 #1~#4 对应）：
  #1 韵律词内部     默认：不加标点、原样连写
  #2 韵律词边界     默认：不加标点（自然连读）
  #3 韵律短语边界   默认：加「，」短停顿
  #4 语调短语/句末  默认：加「。」长停顿，或配置为分段合成 + 段间静音

每级可配置动作（AppConfig.prosody_actions，索引 0~3 对应 #1~#4）：
  none    → 不处理
  punct   → 在无标点边界插入该级标点（已有标点优先、不重复加）
  segment → 在该级边界拆段分别合成，段间插入该级静音 ms

韵律边界支持下拉选择后端（推理/分段/拼接逻辑相同）：
  1) ernie   ：PaddleSpeech rhy（ERNIE-1.0 + 逐字符 5 分类，标签 0~4 对应 无/#1~#4），
               文件 rhy.int8.onnx + vocab.txt，推理在 dubbing/rhy_engine.py；
  2) spanpsp ：SpanPSP（ICASSP 2022，BERT + 8 层 PartitionedTransformer + CKY 树解码），
               文件 spanpsp.int8.onnx + spanpsp_vocab.txt，推理在 dubbing/spanpsp_engine.py；
  3) rule    ：「标点 + jieba 分词 + 句长」规则版（无需模型）；
  4) off     ：关闭韵律断句。
  两者均只依赖 onnxruntime CPU；所选模型文件缺失/加载失败时自动回退规则版。

中英混读（默认关闭）：连续英文字母数 > min_letters 的片段用 english 模式合成，
其余用 base_language；英文片段失败时由配音层回退 base_language 重试。
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import app_paths
from .app_config import (DEFAULT_PROSODY_ACTIONS, DEFAULT_PROSODY_PAUSE_MS,
                         DEFAULT_PROSODY_PUNCTS, normalize_prosody_actions,
                         normalize_prosody_list)

logger = logging.getLogger(__name__)

# 韵律模型缓存：(后端, 目录路径) -> 引擎；加载失败的记入 _MODEL_MISS 不再重试
_MODEL_CACHE: Dict[str, object] = {}
_MODEL_MISS: set = set()
_MODEL_LOCK = threading.Lock()

# 标点分类
_STRONG_PUNCT = set("。！？!?…")
_WEAK_PUNCT = set("，；、：,;:")
_ALL_PUNCT = _STRONG_PUNCT | _WEAK_PUNCT | set(
    "“”‘’\"'（）()《》〈〉【】[]—-–~～·「」『』")
_TRAIL_PUNCT = set("，。；？！：、,.;:?!…—–~～-”’\"'」』）)】》〉")

# 规则版韵律：无标点连续文本的边界间隔（字数）；阈值偏保守，避免在常见短句里乱插标点
_PHRASE_GAP_CHARS = 12  # #3 韵律短语：约每 12 字一个短停顿
_IPA_GAP_CHARS = 28     # #4 语调短语：约每 28 字一个长停顿

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
_LETTER_RE = re.compile(r"[A-Za-z]")
_EN_TRAIL = set(".,;:!?")
# 两个英文 token 之间只出现这些字符时归为同一英文片段（空白 + ASCII 标点/连接符）
_EN_JOINER = set(" \t\r\n&+-/'\".,:;!?_()[]")


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()

_LANG_LABEL = {"chinese": "中文", "english": "英文", "japanese": "日文",
               "korean": "韩文"}


@dataclass
class ProsodySegment:
    text: str
    pause_after_ms: int = 0


@dataclass
class TTSPiece:
    """一段送 TTS 的文本：文本 + 语言 + 该段之后的段间静音（仅 >0 时需要）"""
    text: str
    language: str = "chinese"
    pause_after_ms: int = 0


def resolve_model_dir(cfg=None) -> Path:
    """按配置解析韵律模型目录：空=默认 models/prosody，相对路径按程序根解析"""
    raw = (getattr(cfg, "prosody_dir", "") or "").strip() if cfg is not None else ""
    if not raw:
        return app_paths.PROSODY_DIR
    p = Path(raw)
    if not p.is_absolute():
        p = app_paths.BASE_DIR / p
    return p


def reset_cache() -> None:
    """设置变更（目录/启用开关）后调用：清空已加载模型与「加载失败」记录，下次重新探测"""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()
        _MODEL_MISS.clear()


def resolve_backend(cfg=None) -> str:
    """返回有效后端：off / ernie / spanpsp / rule"""
    if cfg is None:
        return "ernie"
    if not bool(getattr(cfg, "prosody_enabled", True)):
        return "off"
    backend = str(getattr(cfg, "prosody_backend", "ernie") or "ernie").strip().lower()
    if backend not in ("ernie", "spanpsp", "rule", "off"):
        backend = "ernie"
    return backend


def backend_status(cfg=None) -> Tuple[str, str]:
    """返回当前韵律后端：("off"|"ernie"|"spanpsp"|"rule", 人类可读说明)"""
    backend = resolve_backend(cfg)
    if backend == "off":
        return "off", "已关闭"
    if backend == "rule":
        return "rule", "规则版（标点+分词+句长）"
    model = _get_prosody_model(cfg)
    if model is not None:
        name = Path(getattr(model, "model_path", "") or "").name
        label = "SpanPSP（Databaker）" if backend == "spanpsp" else "ERNIE 模型"
        return backend, f"{label}（{name}）"
    return "rule", "规则版（未找到所选模型）"


_BACKEND_FILES = {
    "ernie": (("rhy.int8.onnx", "rhy.onnx", "rhy.fp32.onnx"), "vocab.txt",
              "rhy_engine", "RhyEngine", "ERNIE 韵律模型"),
    "spanpsp": (("spanpsp.int8.onnx", "spanpsp.onnx", "spanpsp.fp32.onnx"),
                "spanpsp_vocab.txt", "spanpsp_engine", "SpanPSPEngine", "SpanPSP 韵律模型"),
}


def _get_prosody_model(cfg=None):
    """按配置取（缓存的）韵律模型（ERNIE 或 SpanPSP）；不可用返回 None（走规则版）"""
    backend = resolve_backend(cfg)
    if backend not in _BACKEND_FILES:
        return None
    model_dir = resolve_model_dir(cfg)
    key = (backend, str(model_dir))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if key in _MODEL_MISS:
        return None
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        if key in _MODEL_MISS:
            return None
        files, vocab_name, mod_name, cls_name, title = _BACKEND_FILES[backend]
        has_model = any((model_dir / f).exists() for f in files)
        if not has_model or not (model_dir / vocab_name).exists():
            _MODEL_MISS.add(key)
            logger.info(f"[韵律] 未找到{title}（{model_dir}），使用规则版断句")
            return None
        try:
            import importlib
            eng = getattr(importlib.import_module(f".{mod_name}", __package__), cls_name)(
                str(model_dir), threads=4)
            _MODEL_CACHE[key] = eng
            logger.info(f"[韵律] 已加载 {title}：{eng.model_path}")
            return eng
        except Exception as e:
            _MODEL_MISS.add(key)
            logger.warning(f"[韵律] 加载{title}失败，回退规则版断句：{e}")
            return None


def _protect_word_internal(text: str, bounds: List[int]) -> List[int]:
    """字符级模型偶发把 #3/#4 标在双字以上中文词内部（如「债#3务」「更强#3烈」），
    或把英文词内部按 WordPiece 子词逐字切开（如「H[#3]e[#3]l[#1]l[#1]o,」），
    这里按 jieba 词边界与 ASCII 词边界兜底：中文词内部的短语级/句级边界取消，
    英文/数字词内部的所有边界取消。"""
    try:
        import jieba
    except Exception:
        return bounds
    n = len(text)
    if n != len(bounds):
        return bounds
    inner = [False] * n
    en_inner = [False] * n
    pos = 0
    for w in jieba.cut(text):
        if len(w) >= 2 and any("\u4e00" <= c <= "\u9fa5" for c in w):
            for k in range(pos, min(pos + len(w) - 1, n)):
                inner[k] = True
        pos += len(w)
    for m in _EN_TOKEN_RE.finditer(text):
        for k in range(m.start(), min(m.end() - 1, n)):
            en_inner[k] = True
    if not any(inner) and not any(en_inner):
        return bounds
    return [0 if (inner[i] and lv >= 3) or en_inner[i] else lv
            for i, lv in enumerate(bounds)]


def predict_boundaries(text: str, model=None) -> List[int]:
    """预测每个字符之后的韵律边界等级（与 text 等长；0=无，1~4=#1~#4）

    model 非空时用 ERNIE 韵律模型（rhy_engine.RhyEngine，失败回退规则版）；
    规则版：标点处按强弱标 #3/#4；无标点长句在 jieba 多字词边界按约 12 字插
    #3、约 28 字插 #4；其余词边界标 #2。单字词后、数字中间不插短语级断点。
    """
    if model is not None and text:
        try:
            return _protect_word_internal(text, model.predict_boundaries(text))
        except Exception as e:
            logger.warning(f"[韵律] 模型推理失败，本次回退规则版：{e}")
    n = len(text)
    bounds = [0] * n
    if n == 0:
        return bounds
    # 1) 标点处直接判定
    for i, ch in enumerate(text):
        if ch in _STRONG_PUNCT:
            bounds[i] = 4
        elif ch in _WEAK_PUNCT:
            bounds[i] = 3
    # 2) 词边界与长句断点
    try:
        import jieba
        words = [w for w in jieba.cut(text) if w]
    except Exception:
        words = list(text)
    pos = 0
    since_phrase = 0
    since_ipa = 0
    for wi, w in enumerate(words):
        end = pos + len(w)
        if end > n:
            break
        pos = end
        # 含标点的词：按标点重置计数，不额外标词边界
        if any(c in _ALL_PUNCT for c in w):
            if any(c in _STRONG_PUNCT for c in w):
                since_phrase = 0
                since_ipa = 0
            elif any(c in _WEAK_PUNCT for c in w):
                since_phrase = 0
            continue
        if not w.strip():
            continue
        since_phrase += len(w)
        since_ipa += len(w)
        end_i = end - 1
        if end_i >= n - 1:
            continue  # 文本末尾不产生动作
        # 下一个非空白字符若是标点，交给标点分支处理
        p = end
        while p < n and text[p].isspace():
            p += 1
        nxt = text[p] if p < n else ""
        if nxt in _ALL_PUNCT:
            continue
        # 避免在数字与量词/数字之间断开（如 19 世纪、80 年代）
        if w[-1].isdigit() or w.isdigit():
            continue
        # 不在英文/数字片段内部断句（避免把 iPhone 15、Python 拆开）
        if _is_ascii_alnum(w[-1]) or (nxt and _is_ascii_alnum(nxt)):
            continue
        # 多字词边界才升级到 #3/#4；单字词后保持 #2（计数不重置，等下一个多字词）
        if len(w) >= 2 and since_ipa >= _IPA_GAP_CHARS:
            lv = 4
            since_phrase = 0
            since_ipa = 0
        elif len(w) >= 2 and since_phrase >= _PHRASE_GAP_CHARS:
            lv = 3
            since_phrase = 0
        else:
            lv = 2
        if bounds[end_i] < lv:
            bounds[end_i] = lv
    return bounds


def apply_prosody(text: str, cfg=None) -> List[ProsodySegment]:
    """按配置对文本应用韵律规则，返回分段列表（每段带段间静音 ms）"""
    if not text:
        return []
    enabled = resolve_backend(cfg) != "off"
    if not enabled:
        return [ProsodySegment(text, 0)]
    if cfg is not None:
        actions = normalize_prosody_actions(getattr(cfg, "prosody_actions", None))
        puncts = normalize_prosody_list(
            getattr(cfg, "prosody_puncts", None), DEFAULT_PROSODY_PUNCTS)
        pauses = normalize_prosody_list(
            getattr(cfg, "prosody_pause_ms", None), DEFAULT_PROSODY_PAUSE_MS)
    else:
        actions = list(DEFAULT_PROSODY_ACTIONS)
        puncts = list(DEFAULT_PROSODY_PUNCTS)
        pauses = list(DEFAULT_PROSODY_PAUSE_MS)

    bounds = predict_boundaries(text, _get_prosody_model(cfg))
    n = len(text)
    segs: List[ProsodySegment] = []
    buf: List[str] = []
    i = 0
    while i < n:
        ch = text[i]
        buf.append(ch)
        lv = bounds[i] if i < len(bounds) else 0
        # 标点后紧跟闭合符号（。”、？！、……）：作为一组，在组尾再动作
        j = i
        while (lv > 0 and j + 1 < n and text[j] in _ALL_PUNCT
               and text[j + 1] in _TRAIL_PUNCT):
            j += 1
            buf.append(text[j])
            lv = max(lv, bounds[j] if j < len(bounds) else 0)
        if lv >= 1 and j < n - 1:
            # 模型中不少主谓/状语后的停顿标成 #4（语调短语），直接按 #4 加「。」会变成
            # 「上万亿。量化宽松。」这类句中句号；句中（非句末、且原文字符不是句末标点）
            # 的 #4 降级按 #3 处理（逗号短停顿 / 用户配置的 #3 动作），「。」/长停顿只留给句末。
            if lv == 4 and text[j] not in _STRONG_PUNCT:
                k = j + 1
                while k < n and text[k].isspace():
                    k += 1
                if k < n:
                    lv = 3
            act = actions[lv - 1] if lv <= 4 else "none"
            if act == "punct":
                if text[j] not in _ALL_PUNCT:
                    p = str(puncts[lv - 1] or "")
                    if p:
                        buf.append(p)
            elif act == "segment":
                seg_text = "".join(buf).strip()
                buf = []
                if seg_text:
                    pause = max(0, int(pauses[lv - 1] or 0))
                    segs.append(ProsodySegment(seg_text, pause))
        i = j + 1
    tail = "".join(buf).strip()
    if tail:
        segs.append(ProsodySegment(tail, 0))
    if not segs:
        return [ProsodySegment(text, 0)]
    segs[-1].pause_after_ms = 0
    return segs


def split_mixed_lang(text: str, min_letters: int = 3,
                     base_language: str = "chinese") -> List[Tuple[str, str]]:
    """中英混读切分：返回 [(片段, language)]，字母数严格大于 min_letters 的
    英文串（连同紧邻的数字/连接符，如 iPhone 15、Wi-Fi）用 english，其余用
    base_language。min_letters=3 时 App(3 字母) 不切，4 个字母及以上才切。"""
    if not text:
        return []
    min_letters = max(0, int(min_letters))
    tokens = [(m.start(), m.end()) for m in _EN_TOKEN_RE.finditer(text)]
    if not tokens:
        return [(text, base_language)]
    cores = [len(_LETTER_RE.findall(text[s:e])) > min_letters for s, e in tokens]
    if not any(cores):
        return [(text, base_language)]

    # 合并同一英文片段：核心 token + 其后仅由空白/ASCII 连接符相连的 token
    groups: List[List[int]] = []  # [start, end]
    cur: Optional[List] = None    # [start, end, has_core]
    for (s, e), is_core in zip(tokens, cores):
        if cur is not None:
            gap = text[cur[1]:s]
            if all(c in _EN_JOINER for c in gap):
                cur[1] = e
                cur[2] = cur[2] or is_core
                continue
            if cur[2]:
                groups.append([cur[0], cur[1]])
            cur = None
        if is_core:
            cur = [s, e, True]
    if cur is not None and cur[2]:
        groups.append([cur[0], cur[1]])

    # 英文片段末尾的 ASCII 标点（如 "Hello, world."）并入英文片段
    for g in groups:
        while g[1] < len(text) and text[g[1]] in _EN_TRAIL:
            g[1] += 1

    pieces: List[Tuple[str, str]] = []
    pos = 0
    for gs, ge in groups:
        if gs > pos:
            chunk = text[pos:gs].strip()
            if chunk:
                pieces.append((chunk, base_language))
        chunk = text[gs:ge].strip()
        if chunk:
            pieces.append((chunk, "english"))
        pos = ge
    if pos < len(text):
        chunk = text[pos:].strip()
        if chunk:
            pieces.append((chunk, base_language))
    if not pieces:
        return [(text, base_language)]

    # 纯标点/符号碎片（如「像 Kalshi、Polymarket 这类平台」中的「、」）不单独成段，
    # 否则引擎会对单标点文本返回空音频；并入相邻片段（优先前一段）。
    def _has_content(s: str) -> bool:
        return any(c.isalnum() or ("\u4e00" <= c <= "\u9fa5") for c in s)

    cleaned: List[Tuple[str, str]] = []
    for pt, lang in pieces:
        if cleaned and not _has_content(pt):
            cleaned[-1] = (cleaned[-1][0] + pt, cleaned[-1][1])
        else:
            cleaned.append((pt, lang))
    if len(cleaned) > 1 and not _has_content(cleaned[0][0]):
        cleaned[1] = (cleaned[0][0] + cleaned[1][0], cleaned[1][1])
        cleaned.pop(0)
    return cleaned


def build_tts_pieces(text: str, base_language: str, cfg=None) -> List[TTSPiece]:
    """生成送 TTS 的合成计划：韵律断句（#1~#4）+ 中英混读切分

    - 相邻同语言、且前一片没有段间静音（pause=0）的片段合并回一块，避免无意义多次合成
    - 最后一片 pause_after_ms 恒为 0
    """
    if not text or not text.strip():
        return []
    segments = apply_prosody(text, cfg)
    mixed = bool(getattr(cfg, "mixed_lang_enabled", False)) if cfg is not None else False
    min_letters = int(getattr(cfg, "mixed_lang_min_letters", 3)) if cfg is not None else 3

    pieces: List[TTSPiece] = []
    for seg in segments:
        if mixed:
            parts = split_mixed_lang(seg.text, min_letters, base_language)
        else:
            parts = [(seg.text, base_language)]
        for k, (pt, lang) in enumerate(parts):
            if not pt:
                continue
            pieces.append(TTSPiece(
                text=pt, language=lang,
                pause_after_ms=seg.pause_after_ms if k == len(parts) - 1 else 0))
    if not pieces:
        return [TTSPiece(text, base_language, 0)]

    merged: List[TTSPiece] = []
    for p in pieces:
        if merged and merged[-1].language == p.language and merged[-1].pause_after_ms == 0:
            merged[-1].text += p.text
            merged[-1].pause_after_ms = p.pause_after_ms
        else:
            merged.append(TTSPiece(p.text, p.language, p.pause_after_ms))
    merged[-1].pause_after_ms = 0
    return merged


def describe_plan(pieces: Sequence[TTSPiece]) -> str:
    """合成计划的日志描述（段语言、文本、段间静音）"""
    if not pieces:
        return ""
    out = []
    for p in pieces:
        label = _LANG_LABEL.get(p.language, p.language)
        tail = f" ⟂{p.pause_after_ms}ms" if p.pause_after_ms > 0 else ""
        out.append(f"[{label}] {p.text}{tail}")
    return " ｜ ".join(out)


def display_plan(text: str, cfg=None) -> Tuple[str, bool]:
    """界面展示用：返回 (韵律断句后的展示文本, 是否与原文本不同)

    展示文本：各段用「 ｜ 」分隔（分段合成时），段间静音标注 ⟂NNNms；
    原文本自带的标点或韵律插入的标点都保留在段内。
    changed=True 表示韵律确实改动了这一句（插入标点或拆成多段），界面据此着色。
    """
    if not text or not text.strip():
        return "", False
    enabled = resolve_backend(cfg) != "off"
    if not enabled:
        return "（已关闭）", False
    segs = apply_prosody(text, cfg)
    if not segs:
        return text, False
    joined = "".join(s.text for s in segs)
    changed = (joined != text) or len(segs) > 1
    parts = []
    for s in segs:
        t = s.text
        if s.pause_after_ms > 0:
            t += f" ⟂{s.pause_after_ms}ms"
        parts.append(t)
    return " ｜ ".join(parts), changed


def annotate_boundaries(text: str, cfg=None) -> str:
    """返回带 [#1]~[#4] 边界标记的文本（设置里的「试算断句」调试用）"""
    if not text:
        return ""
    bounds = predict_boundaries(text, _get_prosody_model(cfg))
    out: List[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        out.append(ch)
        lv = bounds[i] if i < len(bounds) else 0
        if lv > 0 and i < n - 1:
            out.append(f"[#{lv}]")
    return "".join(out)
