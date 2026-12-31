"""长文本转多角色字幕生成（移植自 srt-helper 的 SubtitleGeneratorV2.cs）

规则：
  - 按「角色名：」识别对话中的角色，未识别的行继承上一个角色
  - 恢复旧版「标点强制拆分 + 超长兜底切分」的拆条方式：
    · 遇到 `，。；？！`（含半角 `, . ; ? !` 与省略号 `…`）就在标点后拆成一条字幕；
      紧跟其后的连续标点 / 闭合引号 / 括号（如 `。”`、`？”`、`。"`、`？！`、`……`）
      整体归前一条，不把标点或引号甩到下一行
    · 半角小数点 / 千分位（3.14、1,000）不拆
    · 没有断句标点的超长片段沿用旧版二级切分：先在软标点（`：`、`:`、`、`）处断开，
      找不到就按 `MAX_CUT_LEN`（50 字）兜底硬切，避免整段并成一条
  - 默认不合并短句（merge_threshold=0，与旧版一致）；把阈值设为 >0 时可把拆出的
    单条（含标点）字数 <= 阈值的短句与下一条合并（同角色才合）；最后一条不足则并入
    上一条（同角色才并）；阈值设为 0 关闭合并
  - 输出带 [角色] 前缀的 SRT，时间轴按 每字耗时 * 字数 顺推
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

_ROLE_LINE_RE = re.compile(r"^(.+?)：")
_LINE_START_NAME_RE = re.compile(r"^([^:：\r\n]+)[:：]")

# 断句标点（全角，遇到即拆；半角 , . ; ? ! 在 _is_break_at 中判断）
_BREAK_PUNCT = set("，。；？！;?!…")
# 可作为“标点串”跟随前一条的字符（含闭合引号/括号/省略号/破折号/半角标点等）
_TRAIL_PUNCT = set("，。；？！：、,.;:?!…—–~～-”’\"'」』）)】》〉]］")

MAX_CUT_LEN = 50             # 超长无标点片段兜底硬切的最大字数（旧版规则）
DEFAULT_MERGE_THRESHOLD = 0  # 0 = 不合并短句（恢复旧版拆分）；>0 时含标点 <= 该值则合并
MIN_ITEM_CHARS = 4           # 兼容旧名


@dataclass
class _DialogBlock:
    role: Optional[str]
    text: str


@dataclass
class _SubtitleItem:
    role: Optional[str]
    text: str
    start_sec: float
    end_sec: float


@dataclass
class GenerateResult:
    """生成结果"""
    srt_text: str
    item_count: int
    total_duration: float
    roles: List[str]


class SubtitleGenerator:
    def __init__(self, char_duration_sec: float = 0.2, max_suggest_sec: float = 6.0,
                 merge_threshold: int = DEFAULT_MERGE_THRESHOLD):
        self.char_duration_sec = char_duration_sec
        # 每行建议最长秒数：没标点的超长片段按它折算软边界，超过 MAX_CUT_LEN 兜底硬切
        self.max_suggest_sec = max_suggest_sec
        # 短句合并阈值（含标点；<= 该值合并，0 关闭合并——默认 0，与旧版拆分一致）
        self.merge_threshold = max(0, int(merge_threshold))

    @property
    def _max_chars(self) -> int:
        try:
            return max(1, int(self.max_suggest_sec / self.char_duration_sec))
        except Exception:
            return 30

    def generate(self, full_text: str, role_list: Sequence[str],
                 default_role: Optional[str] = None,
                 start_offset_sec: float = 0.0,
                 preprocess: bool = True) -> GenerateResult:
        """生成 SRT 字幕文本"""
        if preprocess:
            # 去掉 Markdown 粗体；引号/问号/感叹号原样保留（连续符号整体归前一条）
            full_text = full_text.replace("**", "")

        dialogs = self._parse_dialog_role(full_text, role_list, default_role)
        if not dialogs:
            return GenerateResult(srt_text="", item_count=0, total_duration=0.0, roles=[])

        # 1) 按标点拆条 + 超长兜底切分；2) 可选短句合并（默认关闭）
        seq: List[Tuple[Optional[str], str]] = []
        for dialog in dialogs:
            pure = self._normalize_spaces(dialog.text.strip())
            if not pure:
                continue
            for sentence in self._split_sentences(pure):
                for chunk in self._split_long(sentence):
                    if chunk:
                        seq.append((dialog.role, chunk))
        if self.merge_threshold > 0:
            seq = self._merge_short(seq, self.merge_threshold)

        items: List[_SubtitleItem] = []
        current_time = start_offset_sec
        for role, text in seq:
            duration = len(text) * self.char_duration_sec
            items.append(_SubtitleItem(
                role=role, text=text,
                start_sec=current_time, end_sec=current_time + duration,
            ))
            current_time += duration

        total = current_time - start_offset_sec
        roles = []
        for it in items:
            if it.role and it.role not in roles:
                roles.append(it.role)
        return GenerateResult(
            srt_text=self._build_srt(items),
            item_count=len(items),
            total_duration=total,
            roles=roles,
        )

    # ---------- 切分 ----------

    @staticmethod
    def _normalize_spaces(text: str) -> str:
        """压缩空白：中文/标点附近的空白去掉（旧版行为）；英文单词之间保留一个空格，
        避免英文句子被粘成一团。"""
        t = re.sub(r"\s+", " ", text).strip()
        if " " not in t:
            return t
        out: List[str] = []
        n = len(t)
        for i, ch in enumerate(t):
            if ch == " ":
                prev = t[i - 1] if i > 0 else ""
                nxt = t[i + 1] if i + 1 < n else ""
                if prev.isascii() and prev.isalnum() and nxt.isascii() and nxt.isalnum():
                    out.append(" ")
            else:
                out.append(ch)
        return "".join(out)

    @staticmethod
    def _is_break_at(text: str, i: int) -> bool:
        """下标 i 处是否为断句标点（半角 . , 在小数/千分位数字中不算）。"""
        ch = text[i]
        if ch in _BREAK_PUNCT:
            return True
        if ch in (".", ","):
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if prev.isdigit() and nxt.isdigit():
                return False
            return True
        return False

    @classmethod
    def _split_sentences(cls, text: str) -> List[str]:
        """在 `，。；？！`（含半角 `, . ; ? !` / 省略号）处拆条；
        紧跟其后的连续标点/闭合引号/括号整体归前一条。
        半角双引号按出现顺序配对：闭合引号并入前一条，开引号留给下一条（如 `He said, "Hi."`）。"""
        result: List[str] = []
        buf: List[str] = []
        i, n = 0, len(text)
        in_ascii_quote = False
        while i < n:
            ch = text[i]
            buf.append(ch)
            if ch == '"':
                in_ascii_quote = not in_ascii_quote
            is_break = cls._is_break_at(text, i)
            i += 1
            if is_break:
                while i < n:
                    c = text[i]
                    if c == '"':
                        if not in_ascii_quote:
                            break
                        buf.append(c)
                        i += 1
                        in_ascii_quote = False
                    elif c in _TRAIL_PUNCT:
                        buf.append(c)
                        i += 1
                    else:
                        break
                seg = "".join(buf)
                if seg:
                    result.append(seg)
                buf = []
        tail = "".join(buf)
        if tail:
            result.append(tail)
        return result

    def _split_long(self, block: str) -> List[str]:
        """旧版二级切分：片段超过建议行宽时，优先在软标点（：、:、，等）处断开；
        向前/向后都找不到软标点时按 MAX_CUT_LEN（50 字）兜底硬切，保证不会整段并成一条。"""
        soft = ("，", "：", "？", "、", ",", ":", "?", ";", "；")
        max_chars = self._max_chars
        hard_cut = max(MAX_CUT_LEN, max_chars)
        chunks: List[str] = []
        start = 0
        total = len(block)
        while start < total:
            boundary = start + max_chars
            if boundary >= total:
                chunks.append(block[start:])
                break
            # 从边界往回找最近软标点
            split_idx = -1
            for i in range(min(boundary, total - 1), start, -1):
                if block[i] in soft:
                    split_idx = i
                    break
            if split_idx > start:
                chunks.append(block[start:split_idx + 1])
                start = split_idx + 1
                continue
            # 向后找（最多到 hard_cut）
            limit = min(start + hard_cut, total - 1)
            fwd = -1
            for i in range(boundary + 1, limit + 1):
                if block[i] in soft:
                    fwd = i
                    break
            if fwd > start:
                chunks.append(block[start:fwd + 1])
                start = fwd + 1
            else:
                end = min(start + hard_cut, total)
                chunks.append(block[start:end])
                start = end
        return chunks

    @staticmethod
    def _merge_short(seq: List[Tuple[Optional[str], str]],
                     threshold: int = DEFAULT_MERGE_THRESHOLD
                     ) -> List[Tuple[Optional[str], str]]:
        """含标点字数 <= threshold 的单条与下一条合并（同角色才合，持续合并到超过阈值）；
        最后一条不足则并入上一条（同角色才并）；threshold <= 0 关闭合并。"""
        if threshold <= 0:
            return [(r, t) for r, t in seq]
        merged: List[List[Optional[str]]] = []
        i, n = 0, len(seq)
        while i < n:
            role, text = seq[i]
            while (len(text) <= threshold and i + 1 < n
                   and seq[i + 1][0] == role):
                i += 1
                text += seq[i][1]
            merged.append([role, text])
            i += 1

        if (len(merged) >= 2 and len(merged[-1][1]) <= threshold
                and merged[-2][0] == merged[-1][0]):
            merged[-2][1] += merged[-1][1]
            merged.pop()

        return [(r, t) for r, t in merged]

    # ---------- 角色解析 / SRT 输出 ----------

    def _parse_dialog_role(self, text: str, role_list: Sequence[str],
                           default_role: Optional[str]) -> List[_DialogBlock]:
        """解析多行对话，识别角色，自动继承"""
        result: List[_DialogBlock] = []
        raw_lines = re.split(r"\r\n|\n|\r", text)
        current = default_role
        buffer: List[str] = []

        for raw in raw_lines:
            line = raw.strip()
            if not line:
                continue
            m = _ROLE_LINE_RE.match(line)
            if m:
                candidate = m.group(1)
                if candidate in role_list:
                    if buffer:
                        result.append(_DialogBlock(role=current, text="".join(buffer)))
                        buffer.clear()
                    current = candidate
                    buffer.append(line[m.end():].strip())
                    continue
            buffer.append(line)

        if buffer:
            result.append(_DialogBlock(role=current, text="".join(buffer)))
        return result

    @staticmethod
    def _second_to_srt_time(seconds: float) -> str:
        total_ms = round(seconds * 1000)
        h, rem = divmod(total_ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:03d},{ms:03d}"

    def _build_srt(self, items: List[_SubtitleItem]) -> str:
        lines: List[str] = []
        for i, it in enumerate(items, 1):
            lines.append(str(i))
            lines.append(f"{self._second_to_srt_time(it.start_sec)} --> {self._second_to_srt_time(it.end_sec)}")
            lines.append(f"[{it.role}]{it.text}" if it.role else it.text)
            lines.append("")
        return "\n".join(lines).rstrip()


def extract_line_start_names(text: str) -> List[str]:
    """自动提取每行开头的「人名:」中的人名（兼容中英文冒号），用于填充角色列表"""
    names: List[str] = []
    for m in re.finditer(_LINE_START_NAME_RE.pattern, text, re.MULTILINE):
        name = m.group(1).strip()
        if name and len(name) < 10 and name not in names:
            names.append(name)
    return names


def extract_srt_texts(srt_text: str) -> List[str]:
    """从 SRT 文本中提取每条字幕的文本（去掉 [角色] 前缀），用于多音字检测"""
    texts: List[str] = []
    lines = srt_text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip().isdigit() and i + 1 < n and "-->" in lines[i + 1]:
            j = i + 2
            buf: List[str] = []
            while j < n and lines[j].strip():
                buf.append(lines[j].strip())
                j += 1
            if buf:
                raw = "\n".join(buf)
                m = re.match(r"^\[[^\]]+\]\s*(.*)$", raw, re.S)
                texts.append((m.group(1) if m else raw).strip())
            i = j
        else:
            i += 1
    return texts
