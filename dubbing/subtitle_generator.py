"""长文本转多角色字幕生成（移植自 srt-helper 的 SubtitleGeneratorV2.cs，按配音需求调整切分）

规则：
  - 按「角色名：」识别对话中的角色，未识别的行继承上一个角色
  - 遇到 `，。；？` 就拆成一条字幕；紧跟其后的连续标点（如 `。”`、`？！`、`……`）
    整体归前一条，不把后面的标点拆到下一行
  - 超长句不再按字数强制拆（只在标点处断）
  - 拆出的单条（含标点）字数 <= 合并阈值（默认 4）时与下一条合并（同角色才合，
    持续合并到超过阈值）；最后一条不足则并入上一条（同角色才并）；阈值设为 0 关闭合并
  - 输出带 [角色] 前缀的 SRT，时间轴按 每字耗时 * 字数 顺推
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

_ROLE_LINE_RE = re.compile(r"^(.+?)：")
_LINE_START_NAME_RE = re.compile(r"^([^:：\r\n]+)[:：]")

# 拆条标点：遇到即断句（连续标点串整体归前一条）
_BREAK_PUNCT = set("，。；？")
# 可作为“标点串”跟随前一条的字符（含闭合引号/括号/省略号/破折号等）
_TRAIL_PUNCT = set("，。；？！：、,.;:?!…—–~～-”’\"'」』）)】》〉")

DEFAULT_MERGE_THRESHOLD = 4  # 拆出单条字数（含标点）<= 该阈值则合并；0 关闭合并
MIN_ITEM_CHARS = DEFAULT_MERGE_THRESHOLD  # 兼容旧名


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
        # 兼容旧调用保留；新规则不再按最长秒数拆条
        self.max_suggest_sec = max_suggest_sec
        # 短句合并阈值（含标点；<= 该值合并，0 关闭合并）
        self.merge_threshold = max(0, int(merge_threshold))

    def generate(self, full_text: str, role_list: Sequence[str],
                 default_role: Optional[str] = None,
                 start_offset_sec: float = 0.0,
                 preprocess: bool = True) -> GenerateResult:
        """生成 SRT 字幕文本"""
        if preprocess:
            # 去掉 Markdown 粗体；引号去掉但保留原标点（问号/感叹号不再降级成句号）
            full_text = (full_text.replace("**", "")
                         .replace("。”", "。").replace("？”", "？")
                         .replace("！”", "！").replace("：”", "："))

        dialogs = self._parse_dialog_role(full_text, role_list, default_role)
        if not dialogs:
            return GenerateResult(srt_text="", item_count=0, total_duration=0.0, roles=[])

        # 1) 展开为 (角色, 单句) 流；2) 合并过短句
        seq: List[Tuple[Optional[str], str]] = []
        for dialog in dialogs:
            pure = re.sub(r"\s+", "", dialog.text.strip())
            if not pure:
                continue
            for sentence in self._split_sentences(pure):
                seq.append((dialog.role, sentence))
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
    def _split_sentences(text: str) -> List[str]:
        """在 `，。；？` 处拆句；紧跟其后的连续标点/闭合引号整体归前一句。"""
        result: List[str] = []
        buf: List[str] = []
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            buf.append(ch)
            i += 1
            if ch in _BREAK_PUNCT:
                while i < n and text[i] in _TRAIL_PUNCT:
                    buf.append(text[i])
                    i += 1
                seg = "".join(buf)
                if seg:
                    result.append(seg)
                buf = []
        tail = "".join(buf)
        if tail:
            result.append(tail)
        return result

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
