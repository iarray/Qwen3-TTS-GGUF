"""多音字消歧（g2pW 句级模型）→ 同音同调常用字替换（只改送 TTS 的文本）

旧版「2 字词全局替换」误伤高，已废弃。现流程：
  1. 配音前把整批字幕（已过手动词典）送 g2pW，按「前一条 + 当前条 + 后一条」
     的上下文，逐句预测每个多音字的读音（top1 拼音 + 置信度）
  2. 对句中每个多音字：
       - 白名单（polyphone_whitelist.txt）命中的词/字 → 不换（手动词典已先执行）
       - 轻声（声调 5）→ 不换
       - 语法助词 / 「一、不」变调字 → 不换
       - top1 置信度 < MIN_CONFIDENCE → 不换（记入 low_conf，日志提示）
       - 其余按读音从 homophones.json（一级常用字、同音同调）挑一个常用字替换
  3. 只改送入 TTS 的文本；字幕原文与时间轴不变
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import app_paths
from .g2pw_engine import G2PWEngine

_DATA_DIR = Path(__file__).resolve().parent / "data"
_HOMO_FILE = _DATA_DIR / "homophones.json"
_SHARES_FILE = _DATA_DIR / "reading_shares.json"

_HOMO: Optional[Dict[str, List[str]]] = None
_SHARES: Optional[Dict[str, dict]] = None
_PY_RE = re.compile(r"^[a-z]+[1-5]$")

# top1 置信度低于此值：保留原字不改，只在日志提示
MIN_CONFIDENCE = 0.6

# 只有「g2pW 读音 != 最常用读音（语料 main）」且满足占比闸时才替换：
#   - 占比 < 30%：明确的少数派读音（行 xing2/hang2、重 zhong4/chong2 等）
#   - 占比 >= 60%：语料里的绝对多数派读音，但 pypinyin 单字默认音却是另一个
#     （如 还：默认 hai2，但 huan2 占 66.5%，「还钱」必须换；应/尽/似 同类）
#   - 30%~60% 的两个读音势均力敌（为/长/处/背…），常见词 TTS 一般读得对，不动
MAX_MINOR_SHARE = 0.30
MIN_MAJOR_SHARE = 0.60

# 不参与替换的字：语法助词 / 语气词 / 「一、不」变调字
SKIP_CHARS = set("一不的了吗呢吧啊呀嘛啦哇哦嗯么着得地")

# 人工首选替换字（同音同调、语感更自然；在候选表里则优先使用）
_PREFERRED_CHAR = {
    "chong2": "崇", "jue2": "决", "jiao4": "叫", "zhang3": "掌",
    "hang2": "航", "yue4": "月", "chu3": "楚", "yu4": "玉",
    "qiang3": "抢", "qu3": "取", "huan2": "环", "she4": "社",
    "zhong4": "众",
}


def load_homophones() -> Dict[str, List[str]]:
    global _HOMO
    if _HOMO is None:
        import json
        try:
            _HOMO = json.loads(_HOMO_FILE.read_text(encoding="utf-8"))
        except Exception:
            _HOMO = {}
    return _HOMO


def load_shares() -> Dict[str, dict]:
    global _SHARES
    if _SHARES is None:
        import json
        try:
            _SHARES = json.loads(_SHARES_FILE.read_text(encoding="utf-8"))
        except Exception:
            _SHARES = {}
    return _SHARES


def load_whitelist(path: Optional[Path] = None) -> List[str]:
    """读取多音字白名单：每行一个词或单字（忽略空行与 # 注释，去重保序）

    文件不存在时返回空列表。
    """
    p = Path(path) if path else app_paths.POLYPHONE_WHITELIST_FILE
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        return []
    out: List[str] = []
    seen = set()
    for line in text.splitlines():
        w = line.strip()
        if not w or w.startswith("#"):
            continue
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def save_whitelist(words: Sequence[str], path: Optional[Path] = None) -> None:
    """保存多音字白名单：每行一个词或单字（自动去空、去重、去注释）"""
    p = Path(path) if path else app_paths.POLYPHONE_WHITELIST_FILE
    cleaned: List[str] = []
    seen = set()
    for raw in words:
        w = (raw or "").strip()
        if not w or w.startswith("#") or w in seen:
            continue
        seen.add(w)
        cleaned.append(w)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")


def _norm_reading(py: Optional[str]) -> str:
    """统一读音表示：带数字声调；无声调（轻声）补 '5'"""
    if not py:
        return ""
    py = py.strip().lower()
    if not py:
        return ""
    if not py[-1].isdigit():
        py = py + "5"
    return py


def _share_ok(share: Optional[float]) -> bool:
    """占比闸：少数派(<30%) 或 绝对多数派(>=60%) 才值得替换，中间段不动"""
    return share is not None and (share < MAX_MINOR_SHARE or share >= MIN_MAJOR_SHARE)


def _pypinyin_readings(text: str) -> tuple[List[str], List[bool]]:
    """pypinyin 词级（上下文）读音 + 是否命中短语词典，与 text 逐字符对齐（TONE3）

    先 jieba 分词，再按「jieba 词边界」把相邻词合并去查 pypinyin 短语词典：
      - 「还钱」：jieba 拆成「还 / 钱」，合并后命中短语词典 → huan2（否则会误用单字默认 hai2）
      - 「日本相关法律」：jieba 是「日本 / 相关 / 法律」，不会跨词拼出「本相」这个词典词条
    第二个返回值标记该位置是否被短语词典明确覆盖（用于与 g2pW 分歧时决定信谁）。
    """
    try:
        import jieba
        from pypinyin import Style, lazy_pinyin
        from pypinyin.phrases_dict import phrases_dict
    except Exception:
        return [""] * len(text), [False] * len(text)

    words = [w for w in jieba.cut(text) if w]
    n = len(words)
    out: List[str] = []
    covered: List[bool] = []
    i = 0
    while i < n:
        chosen_k = 1
        chosen_chunk = words[i]
        # 最长 4 个 jieba 词 / 10 字以内做合并匹配
        for k in range(min(n - i, 4), 1, -1):
            cand = "".join(words[i:i + k])
            if len(cand) > 10:
                continue
            if cand in phrases_dict:
                chosen_k, chosen_chunk = k, cand
                break
        is_phrase = len(chosen_chunk) >= 2 and chosen_chunk in phrases_dict
        rs = lazy_pinyin(chosen_chunk, style=Style.TONE3, errors=lambda x: list(x))
        if len(rs) != len(chosen_chunk):
            rs = (rs + [""] * len(chosen_chunk))[:len(chosen_chunk)]
        out.extend(rs)
        covered.extend([is_phrase] * len(chosen_chunk))
        i += chosen_k
    if len(out) != len(text):
        return [""] * len(text), [False] * len(text)
    return out, covered


def should_replace(ch: str, pinyin: str) -> bool:
    """是否属于「真正易读错的非默认读音」：非语料最常用读音，且通过占比闸"""
    info = load_shares().get(ch)
    if not info:
        return False
    if pinyin == info.get("main"):
        return False
    share = (info.get("shares") or {}).get(pinyin)
    return _share_ok(share)


def _interesting_char(ch: str) -> bool:
    """该字是否值得送模型：不在跳过表里，且存在通过占比闸的非默认读音候选"""
    if ch in SKIP_CHARS:
        return False
    info = load_shares().get(ch)
    if not info:
        return False
    main = info.get("main")
    for reading, share in (info.get("shares") or {}).items():
        if reading != main and _share_ok(share):
            return True
    return False


def candidate_for(pinyin: str, exclude: str) -> Optional[str]:
    """按读音（TONE3）找一个常用同音字（不等于原字）；找不到返回 None"""
    homo = load_homophones()
    cands = homo.get(pinyin) or []
    pref = _PREFERRED_CHAR.get(pinyin)
    if pref and pref != exclude and pref in cands:
        return pref
    for ch in cands:
        if ch != exclude:
            return ch
    return None


@dataclass
class PolyphoneChange:
    position: int        # 在字幕文本中的字符下标
    char: str            # 原字
    replacement: str     # 替换字（送 TTS 用）
    pinyin: str          # 上下文读音（TONE3）
    confidence: float


@dataclass
class LowConfidence:
    position: int
    char: str
    pinyin: Optional[str]
    confidence: float


@dataclass
class SentenceCorrection:
    original: str
    corrected: str
    changes: List[PolyphoneChange] = field(default_factory=list)
    low_conf: List[LowConfidence] = field(default_factory=list)


class PolyphoneCorrector:
    """g2pW 多音字纠正器（模型只在首次创建时加载一次）"""

    def __init__(self, model_dir: Optional[str] = None, threads: int = 4,
                 whitelist: Optional[Sequence[str]] = None):
        self.model_dir = str(model_dir) if model_dir else str(app_paths.POLYPHONE_DIR)
        self.threads = threads
        self._engine: Optional[G2PWEngine] = None
        if whitelist is None:
            self.whitelist: List[str] = load_whitelist()
        else:
            seen = set()
            self.whitelist = []
            for raw in whitelist:
                w = (raw or "").strip()
                if w and not w.startswith("#") and w not in seen:
                    seen.add(w)
                    self.whitelist.append(w)

    @property
    def engine(self) -> G2PWEngine:
        if self._engine is None:
            self._engine = G2PWEngine(self.model_dir, threads=self.threads)
        return self._engine

    def _whitelist_mask(self, texts: Sequence[str]) -> List[set]:
        """每条文本里被白名单命中的字符下标集合（子串匹配，词/单字皆可）"""
        masks: List[set] = [set() for _ in texts]
        if not self.whitelist:
            return masks
        for i, t in enumerate(texts):
            if not t:
                continue
            mask = masks[i]
            for w in self.whitelist:
                if len(w) > len(t):
                    continue
                start = 0
                while True:
                    p = t.find(w, start)
                    if p < 0:
                        break
                    mask.update(range(p, p + len(w)))
                    start = p + 1
        return masks

    def correct(self, texts: Sequence[str]) -> List[SentenceCorrection]:
        """对一组字幕文本（按顺序）做多音字纠正；用相邻条作上下文"""
        orig = [t if t is not None else "" for t in texts]
        results = [SentenceCorrection(original=t, corrected=t) for t in orig]
        if not orig:
            return results

        # 白名单：命中的字/片段不送模型、不替换（手动词典已在调用前执行）
        blocked = self._whitelist_mask(orig)

        # 拼接上下文：前一条 + 。 + 当前条 + 。 + 下一条（按传入列表的相邻关系）
        sep = "。"
        parts: List[str] = []
        starts: List[int] = []
        pos = 0
        for i, t in enumerate(orig):
            if i > 0:
                parts.append(sep)
                pos += len(sep)
            starts.append(pos)
            parts.append(t)
            pos += len(t)
        context = "".join(parts)
        trad = self.engine.to_traditional(context)

        # 收集每条文本内的多音字
        queries: List[tuple] = []  # (sent_idx, local_pos, abs_pos, char, trad_char)
        n_ctx = len(context)
        for i, t in enumerate(orig):
            base = starts[i]
            mask = blocked[i]
            for j, ch in enumerate(t):
                if ch.isspace() or j in mask:
                    continue
                abs_p = base + j
                tch = trad[abs_p] if abs_p < n_ctx else ch
                if tch in self.engine.poly_chars and _interesting_char(ch):
                    queries.append((i, j, abs_p, ch, tch))
        if not queries:
            return results

        preds = self.engine.predict(context, [q[2] for q in queries], batch_size=64)
        pp_rows = [_pypinyin_readings(t) for t in orig]
        edits: Dict[int, List[PolyphoneChange]] = {}
        for (i, j, abs_p, ch, tch), (py_g, conf) in zip(queries, preds):
            if ch in SKIP_CHARS:
                continue
            pp_row, pp_cov = pp_rows[i]
            py_pp = pp_row[j] if j < len(pp_row) else ""
            if not _PY_RE.match(_norm_reading(py_pp)):
                py_pp = ""  # 非汉字返回原字符（标点/外文），不参与
            # 轻声不换（pypinyin 或 g2pW 任一方判定为轻声都跳过）
            if py_pp and _norm_reading(py_pp).endswith("5"):
                continue

            # 1) 选定读音：pypinyin 词典（大陆标准）与 g2pW（句级模型）交叉确认
            norm_pp = _norm_reading(py_pp)
            norm_g = _norm_reading(py_g)
            if not norm_g:
                final_py = norm_pp
            elif norm_g == norm_pp:
                final_py = norm_pp
            elif pp_cov[j]:
                # 短语词典明确覆盖该词 → 信 pypinyin（大陆标准，如 暴露/血压）
                final_py = norm_pp
            elif conf >= MIN_CONFIDENCE:
                # 词典未收录（未登录词/搭配）→ 信句级模型
                final_py = norm_g
            else:
                # 模型也低置信 → 保留词典读音不改，记入日志
                results[i].low_conf.append(
                    LowConfidence(position=j, char=ch, pinyin=norm_g or None,
                                  confidence=conf))
                continue

            if not final_py or final_py.endswith("5"):
                continue
            if not should_replace(ch, final_py):
                continue  # 最常用读音、或两个读音都常见的，不换
            rep = candidate_for(final_py, ch)
            if not rep:
                continue
            edits.setdefault(i, []).append(
                PolyphoneChange(position=j, char=ch, replacement=rep,
                                pinyin=final_py, confidence=conf))

        for i, changes in edits.items():
            changes.sort(key=lambda c: c.position)
            chars = list(orig[i])
            for c in changes:
                if 0 <= c.position < len(chars):
                    chars[c.position] = c.replacement
            results[i].corrected = "".join(chars)
            results[i].changes = changes
        return results


def format_change_log(index, result: SentenceCorrection) -> Optional[str]:
    """生成单条字幕的日志行；没有改动且没有低置信度时返回 None"""
    if not result.changes and not result.low_conf:
        return None
    pieces = [f"{c.char}→{c.replacement}" for c in result.changes]
    tail = "、".join(pieces)
    if result.low_conf:
        low = "、".join(
            f"{x.char}{x.pinyin or ''}({x.confidence:.2f})" for x in result.low_conf)
        tail = (tail + "；" if tail else "") + f"低置信度未改：{low}"
    if result.changes:
        return f"[多音字] {index}. {result.corrected}（{tail}）"
    return f"[多音字] {index}. （{tail}）"
