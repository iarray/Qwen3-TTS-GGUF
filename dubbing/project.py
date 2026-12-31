"""单个字幕文件的配音项目状态（多字幕文件并发配音时，每个 SRT 一份）。

GUI 只持有「当前激活项目」的视图；批量配音时每个项目各自拥有独立的
字幕列表、记录、多音字/韵律结果、角色映射、运行状态与取消事件。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .app_config import FileDubConfig, RoleVoiceSetting
from .polyphone import SentenceCorrection
from .srt_parser import SubtitleItem


@dataclass
class SrtProject:
    key: str                      # 规范化绝对路径（file_config_key）
    path: str                     # 字幕文件原始路径
    items: List[SubtitleItem] = field(default_factory=list)
    record: Dict[int, str] = field(default_factory=dict)
    role_rows: Dict[str, RoleVoiceSetting] = field(default_factory=dict)
    file_cfg: FileDubConfig = field(default_factory=FileDubConfig)
    # 多音字替换结果（{序号: SentenceCorrection}；字典/白名单/文本未变时保持有效）
    poly_results: Dict[int, SentenceCorrection] = field(default_factory=dict)
    poly_dict_sig: Optional[tuple] = None     # 生成 poly_results 时的手动词典快照
    # 韵律断句预览
    prosody_rows: Dict[int, tuple] = field(default_factory=dict)
    prosody_sig: object = None
    prosody_token: int = 0
    # 极短句合并共享同一 wav 的映射 {音频路径: [序号...]}
    shared_audio: Dict[str, List[int]] = field(default_factory=dict)
    search_matches: List[int] = field(default_factory=list)
    search_text: str = ""
    # ---- 运行态 ----
    busy: bool = False
    queued: bool = False          # 在配音任务队列中等待并发名额
    poly_busy: bool = False
    poly_then_dub: bool = False
    cancel_event: Optional[threading.Event] = None
    status: str = "就绪"
    rtf: float = 0.0
    progress_current: int = 0
    progress_total: int = 0
    issue_count: int = 0
    checked: bool = True          # 批量配音是否勾选
    start_manual: bool = False    # 用户手动改过开始序号（本次会话内不自动覆盖）
    last_error: str = ""

    @property
    def stem(self) -> str:
        try:
            return Path(self.path).stem or Path(self.path).name
        except Exception:
            return self.path

    @property
    def name(self) -> str:
        try:
            return Path(self.path).name
        except Exception:
            return self.path

    def sync_done(self) -> None:
        """按 record 刷新每条字幕的完成状态（记录指向的文件必须存在）。"""
        for it in self.items:
            p = self.record.get(it.index)
            ok = bool(p) and Path(p).exists()
            it.done = ok
            it.audio_path = p if ok else ""

    def done_count(self) -> int:
        return sum(1 for it in self.items if it.done)

    def range_items(self, start: int, end: int, parse_int=None) -> List[SubtitleItem]:
        """当前文件指定区间内的字幕（start/end<=0 表示全部）"""
        ordered = sorted(self.items, key=lambda x: x.index)
        if not ordered:
            return []
        s = start if start > 0 else ordered[0].index
        e = end if end > 0 else ordered[-1].index
        return [x for x in ordered if s <= x.index <= e]

    def rebuild_shared_audio(self) -> None:
        groups: Dict[str, List[int]] = {}
        for idx, path in sorted(self.record.items()):
            if path:
                groups.setdefault(path, []).append(idx)
        self.shared_audio = {p: idxs for p, idxs in groups.items() if len(idxs) > 1}
