"""长文本转多角色字幕生成（移植自 srt-helper 的 SubtitleGeneratorV2.cs）

功能：
  - 按「角色名：」识别对话中的角色，未识别的行继承上一个角色
  - 按标点智能切分长句，控制每条字幕时长
  - 输出带 [角色] 前缀的 SRT，可直接喂给本项目的配音流程
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

_ROLE_LINE_RE = re.compile(r"^(.+?)：")
_LINE_START_NAME_RE = re.compile(r"^([^:：\r\n]+)[:：]")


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
    def __init__(self, char_duration_sec: float = 0.2, max_suggest_sec: float = 6.0):
        self.char_duration_sec = char_duration_sec
        self.max_suggest_sec = max_suggest_sec

    @property
    def _max_chars(self) -> int:
        return int(self.max_suggest_sec / self.char_duration_sec)

    MAX_CUT_LEN = 50

    def generate(self, full_text: str, role_list: Sequence[str],
                 default_role: Optional[str] = None,
                 start_offset_sec: float = 0.0,
                 preprocess: bool = True) -> GenerateResult:
        """生成 SRT 字幕文本"""
        if preprocess:
            full_text = (full_text.replace("**", "")
                         .replace("。”", "。").replace("？”", "。")
                         .replace("：”", "："))

        dialogs = self._parse_dialog_role(full_text, role_list, default_role)
        if not dialogs:
            return GenerateResult(srt_text="", item_count=0, total_duration=0.0, roles=[])

        items: List[_SubtitleItem] = []
        current_time = start_offset_sec
        for dialog in dialogs:
            pure = re.sub(r"\s+", "", dialog.text.strip())
            if not pure:
                continue
            for top_block in self._split_by_force_punct(pure):
                if not top_block:
                    continue
                for chunk in self._split_soft_punct_loop(top_block):
                    if not chunk:
                        continue
                    duration = len(chunk) * self.char_duration_sec
                    items.append(_SubtitleItem(
                        role=dialog.role, text=chunk,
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

    def _split_by_force_punct(self, text: str) -> List[str]:
        """一级分割：句号、分号必须断开"""
        result: List[str] = []
        sb: List[str] = []
        for c in text:
            sb.append(c)
            if c in ("。", "；"):
                result.append("".join(sb))
                sb.clear()
        if sb:
            result.append("".join(sb))
        return result

    def _split_soft_punct_loop(self, block: str) -> List[str]:
        """二级智能分割：优先在边界内找软标点；找不到就截最长字数，循环继续"""
        chunks: List[str] = []
        start = 0
        total = len(block)
        soft = ("，", "：", "？")

        while start < total:
            boundary = start + self._max_chars
            if boundary >= total:
                chunks.append(block[start:])
                break

            # 从边界往回找最近软标点
            split_idx = -1
            for i in range(boundary, start, -1):
                if block[i] in soft:
                    split_idx = i
                    break

            if split_idx > start:
                chunks.append(block[start:split_idx + 1])
                start = split_idx + 1
            else:
                # 向后找（最多 MAX_CUT_LEN）
                hard_end = start + self.MAX_CUT_LEN
                search_limit = min(hard_end, total - 1)
                forward_idx = -1
                for i in range(boundary + 1, search_limit + 1):
                    if block[i] in soft:
                        forward_idx = i
                        break
                if forward_idx > start:
                    chunks.append(block[start:forward_idx + 1])
                    start = forward_idx + 1
                else:
                    force_cut = min(hard_end, total)
                    chunks.append(block[start:force_cut])
                    start = force_cut
        return chunks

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