"""
63-GUI-Dubbing.py - Qwen3-TTS 配音工作台（ttkbootstrap 桌面客户端）

功能：
  · 配音工作台：字幕加载、角色→参考音色映射、分段配音（本地引擎直调）、合成音频、RTF 显示
  · 字幕生成：长文本 → 多角色 SRT（移植自 srt-helper，含敏感词检测）
  · 视频合成：角色字幕视频合成（移植自 srt-video-merger）
  · 字典维护：dict.txt 词替换规则编辑
  · 设置子窗口：模型目录 / ffmpeg / 语言 / 区间 / 采样参数等

用法：
    .venv/Scripts/python 63-GUI-Dubbing.py
"""
from __future__ import annotations

import copy
import multiprocessing
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from typing import Dict, List, Optional

import tkinter as tk
import ttkbootstrap as tb
from ttkbootstrap.constants import *

if getattr(sys, "frozen", False):
    # PyInstaller 打包后 __file__ 在 _MEIPASS，取 exe 所在目录作为工作根
    ROOT = Path(sys.executable).resolve().parent
    # Windows spawn 子进程解码器必须调用 freeze_support，否则子进程会重复执行入口
    multiprocessing.freeze_support()
else:
    ROOT = Path(__file__).resolve().parent
    sys.path.insert(0, str(ROOT))

from dubbing import (app_config, app_paths, audio_merger, engine_bridge, prosody,
                     record_service, video_merger)
from dubbing.app_config import (AppConfig, CharacterVideoSetting, RefAudioItem,
                                RoleVoiceSetting)
from dubbing.dubbing_service import DubbingService, DubProgress
from dubbing.player import WavQueuePlayer
from dubbing.polyphone import (PolyphoneCorrector, SentenceCorrection, format_change_log,
                               load_whitelist, save_whitelist)
from dubbing.sensitive_words import (DEFAULT_SENSITIVE_WORDS, find_sensitive_words,
                                     load_words, save_words)
from dubbing.srt_parser import SubtitleItem, get_roles, parse as parse_srt, update_item
from dubbing.subtitle_generator import SubtitleGenerator, extract_line_start_names
from dubbing.word_replacement import WordReplacement

TEXT_LANGS = ["中文", "英文", "日文", "粤语", "韩文", "多语种"]
_PROSODY_BACKEND_LABELS = {
    "ernie": "ERNIE 韵律模型（rhy）",
    "spanpsp": "SpanPSP（Databaker）",
    "rule": "规则版（无模型）",
    "off": "关闭韵律断句",
}
_PROSODY_BACKEND_BY_LABEL = {v: k for k, v in _PROSODY_BACKEND_LABELS.items()}
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".ts", ".m4v")


def _asset_path(name: str) -> Path:
    """资源路径：打包后在 _MEIPASS/assets，源码在项目根/assets"""
    base = Path(getattr(sys, "_MEIPASS", ROOT))
    p = base / "assets" / name
    if not p.exists():
        p = ROOT / "assets" / name
    return p


def _center_over(win, owner, w: int, h: int) -> None:
    """相对 owner 居中，并限制在屏幕可见范围内（避免高窗口超出屏幕底部）"""
    try:
        owner.update_idletasks()
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        x = owner.winfo_rootx() + max(0, (owner.winfo_width() - w) // 2)
        y = owner.winfo_rooty() + max(0, (owner.winfo_height() - h) // 2)
        x = max(0, min(x, sw - w - 16))
        y = max(0, min(y, sh - h - 80))  # 底部预留任务栏/标题栏
        win.geometry(f"{w}x{h}+{x}+{y}")
    except Exception:
        win.geometry(f"{w}x{h}")


# ======================================================================
#  声音选择弹窗（带搜索，解决下拉难以选择的问题）
# ======================================================================

class VoicePicker(tb.Toplevel):
    def __init__(self, owner, values: List[str], current: str, on_pick):
        super().__init__(title="选择参考声音")
        self._values = [v for v in values if v]
        self._on_pick = on_pick
        self._owner = owner
        self.resizable(False, False)
        self.transient(owner)
        _center_over(self, owner, 360, 470)

        tb.Label(self, text="搜索 / 选择参考声音").pack(anchor="w", padx=14, pady=(14, 2))
        self._q = tb.StringVar()
        self._entry = tb.Entry(self, textvariable=self._q, bootstyle="light")
        self._entry.pack(fill=X, padx=14)
        self._entry.focus_set()

        body = tb.Frame(self)
        body.pack(fill=BOTH, expand=True, padx=14, pady=(8, 6))
        self._tree = tb.Treeview(body, columns=("name",), show="headings",
                                 selectmode=BROWSE, height=12)
        self._tree.heading("name", text="参考声音")
        self._tree.column("name", width=290, anchor=W)
        self._tree.pack(side=LEFT, fill=BOTH, expand=True)
        sb = tb.Scrollbar(body, orient=VERTICAL, command=self._tree.yview)
        sb.pack(side=RIGHT, fill=Y)
        self._tree.configure(yscrollcommand=sb.set)
        self._map: Dict[str, str] = {}

        def refresh(*_):
            self._tree.delete(*self._tree.get_children())
            self._map = {"__none__": ""}
            self._tree.insert("", END, iid="__none__", values=("（不指定）",))
            kw = self._q.get().strip().lower()
            for i, v in enumerate(self._values):
                if kw and kw not in v.lower():
                    continue
                iid = f"v{i}"
                self._map[iid] = v
                self._tree.insert("", END, iid=iid, values=(v,))
            for iid, val in self._map.items():
                if val == current:
                    self._tree.selection_set(iid)
                    self._tree.see(iid)
                    break

        self._q.trace_add("write", refresh)
        self._tree.bind("<Double-1>", lambda e: self._confirm())
        self._tree.bind("<Return>", lambda e: self._confirm())
        self.bind("<Escape>", lambda e: self.destroy())
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        refresh()

        btns = tb.Frame(self)
        btns.pack(fill=X, padx=14, pady=(0, 12))
        tb.Button(btns, text="确定", bootstyle="success", width=8,
                  command=self._confirm).pack(side=RIGHT)
        tb.Button(btns, text="取消", bootstyle="secondary-outline", width=8,
                  command=self.destroy).pack(side=RIGHT, padx=(0, 8))
        self.grab_set()

    def _confirm(self):
        sel = self._tree.selection()
        if not sel:
            self._tree.focus_set()
            return
        val = self._map.get(sel[0], "")
        cb = self._on_pick
        self.destroy()
        if cb:
            cb(val)


# ======================================================================
#  字幕条目直接编辑窗口（角色 + 文本，确认后写回源 SRT）
# ======================================================================

class SubtitleEditDialog(tb.Toplevel):
    def __init__(self, owner, index: int, role: str, text: str,
                 role_options: List[str], focus: str, on_save):
        super().__init__(title=f"编辑第 {index} 条字幕")
        self._on_save = on_save
        self._role_var = tb.StringVar(value=role)
        self.resizable(True, True)
        self.transient(owner)
        _center_over(self, owner, 600, 380)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        tb.Label(self, text=f"第 {index} 条字幕 · 修改后自动写回源字幕文件",
                 foreground="#456b5f").pack(anchor="w", padx=14, pady=(12, 6))

        row = tb.Frame(self)
        row.pack(fill=X, padx=14)
        tb.Label(row, text="角色：").pack(side=LEFT)
        opts = list(dict.fromkeys([role] + [r for r in role_options if r] + ["默认"]))
        self._role_cb = tb.Combobox(row, textvariable=self._role_var,
                                    values=opts, width=20, bootstyle="light")
        self._role_cb.pack(side=LEFT, padx=(4, 0))

        tb.Label(self, text="台词文本：").pack(anchor="w", padx=14, pady=(8, 2))
        self._text = tb.ScrolledText(self, height=10, bootstyle="light", wrap=WORD,
                                     font=("Microsoft YaHei UI", 10))
        self._text.pack(fill=BOTH, expand=True, padx=14)
        self._text.insert("1.0", text)

        btns = tb.Frame(self)
        btns.pack(fill=X, padx=14, pady=(8, 12))
        tb.Button(btns, text="保存并写回", bootstyle="success", width=12,
                  command=self._confirm).pack(side=RIGHT)
        tb.Button(btns, text="取消", bootstyle="secondary-outline", width=8,
                  command=self.destroy).pack(side=RIGHT, padx=(0, 8))

        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Control-Return>", lambda e: self._confirm())
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        if focus == "role":
            self._role_cb.focus_set()
            self._role_cb.selection_range(0, END)
        else:
            self._text.focus_set()
        self.grab_set()

    def _confirm(self):
        role = self._role_var.get().strip() or "默认"
        text = self._text.get("1.0", "end").rstrip("\n")
        cb = self._on_save
        self.destroy()
        if cb:
            cb(role, text)


# ======================================================================
#  参考音频管理窗口
# ======================================================================

class RefAudioDialog(tb.Toplevel):
    def __init__(self, app):
        super().__init__(title="参考音频管理")
        self.app = app
        self._items: List[RefAudioItem] = [
            RefAudioItem(name=r.name, audio_path=r.audio_path, text=r.text, language=r.language)
            for r in app.ref_audios
        ]
        self.resizable(True, True)
        self.transient(app.root)
        _center_over(self, app.root, 920, 600)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        top = tb.Frame(self, padding=(14, 12, 14, 0))
        top.grid(row=0, column=0, sticky="nsew")
        top.columnconfigure(0, weight=1)
        top.rowconfigure(1, weight=1)

        tb.Label(top, text="参考音频用于克隆音色；建议同时填写参考文本（可明显降低生成卡死概率）。",
                 foreground="#5b8578").grid(row=0, column=0, sticky="w", pady=(0, 6))

        tree_wrap = tb.Frame(top)
        tree_wrap.grid(row=1, column=0, sticky="nsew")
        tree_wrap.columnconfigure(0, weight=1)
        tree_wrap.rowconfigure(0, weight=1)
        self._tree = tb.Treeview(tree_wrap, columns=("name", "path", "text", "lang"),
                                 show="headings", selectmode=BROWSE, height=11)
        for col, text, width in (("name", "名称", 120), ("path", "音频路径", 330),
                                 ("text", "参考文本", 280), ("lang", "语言", 60)):
            self._tree.heading(col, text=text)
            self._tree.column(col, width=width, anchor=W)
        self._tree.grid(row=0, column=0, sticky="nsew")
        sb = tb.Scrollbar(tree_wrap, orient=VERTICAL, command=self._tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._tree.configure(yscrollcommand=sb.set)
        self._tree.bind("<<TreeviewSelect>>", self._on_select)

        form = tb.Labelframe(self, text="编辑 / 新增", padding=12)
        form.grid(row=1, column=0, sticky="ew", padx=14, pady=(10, 0))
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        self._name_var = tb.StringVar()
        self._path_var = tb.StringVar()
        self._lang_var = tb.StringVar(value="中文")
        self._text_var = tb.StringVar()

        tb.Label(form, text="名称").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(form, textvariable=self._name_var, bootstyle="light").grid(
            row=0, column=1, sticky="ew", padx=(6, 14), pady=4)
        tb.Label(form, text="语言").grid(row=0, column=2, sticky="w", pady=4)
        tb.Combobox(form, textvariable=self._lang_var, values=TEXT_LANGS, width=10,
                    state="readonly", bootstyle="light").grid(
            row=0, column=3, sticky="w", padx=(6, 0), pady=4)

        tb.Label(form, text="音频路径").grid(row=1, column=0, sticky="w", pady=4)
        tb.Entry(form, textvariable=self._path_var, bootstyle="light").grid(
            row=1, column=1, columnspan=2, sticky="ew", padx=(6, 6), pady=4)
        tb.Button(form, text="浏览…", width=8, bootstyle="primary-outline",
                  command=self._browse).grid(row=1, column=3, sticky="e", pady=4)

        tb.Label(form, text="参考文本").grid(row=2, column=0, sticky="w", pady=4)
        tb.Entry(form, textvariable=self._text_var, bootstyle="light").grid(
            row=2, column=1, columnspan=3, sticky="ew", padx=(6, 0), pady=4)

        bar = tb.Frame(self, padding=(14, 10, 14, 12))
        bar.grid(row=2, column=0, sticky="ew")
        tb.Button(bar, text="添加为新条目", bootstyle="success",
                  command=self._add).pack(side=LEFT, padx=(0, 8))
        tb.Button(bar, text="更新选中", bootstyle="primary",
                  command=self._update).pack(side=LEFT, padx=(0, 8))
        tb.Button(bar, text="删除选中", bootstyle="danger-outline",
                  command=self._delete).pack(side=LEFT, padx=(0, 8))
        tb.Button(bar, text="关闭", bootstyle="secondary-outline",
                  command=self._close).pack(side=RIGHT)

        self._refresh()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.grab_set()

    def _refresh(self):
        self._tree.delete(*self._tree.get_children())
        for i, r in enumerate(self._items):
            self._tree.insert("", END, iid=str(i), values=(r.name, r.audio_path, r.text, r.language))

    def _selected_index(self) -> Optional[int]:
        sel = self._tree.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except ValueError:
            return None

    def _on_select(self, _evt=None):
        idx = self._selected_index()
        if idx is None or idx >= len(self._items):
            return
        r = self._items[idx]
        self._name_var.set(r.name)
        self._path_var.set(r.audio_path)
        self._lang_var.set(r.language or "中文")
        self._text_var.set(r.text)

    def _browse(self):
        path = filedialog.askopenfilename(
            title="选择参考音频", parent=self,
            filetypes=[("音频文件", "*.wav *.mp3 *.flac *.m4a"), ("所有文件", "*.*")])
        if not path:
            return
        self._path_var.set(path)
        if not self._name_var.get().strip():
            self._name_var.set(Path(path).stem)

    def _add(self):
        path = self._path_var.get().strip()
        if not path:
            messagebox.showwarning("提示", "请选择音频文件。", parent=self)
            return
        name = self._name_var.get().strip() or Path(path).stem
        self._items.append(RefAudioItem(name=name, audio_path=path,
                                        text=self._text_var.get().strip(),
                                        language=self._lang_var.get() or "中文"))
        self._refresh()

    def _update(self):
        idx = self._selected_index()
        if idx is None or idx >= len(self._items):
            messagebox.showinfo("提示", "请先在列表中选择一条。", parent=self)
            return
        path = self._path_var.get().strip()
        if not path:
            messagebox.showwarning("提示", "音频路径不能为空。", parent=self)
            return
        name = self._name_var.get().strip() or Path(path).stem
        self._items[idx] = RefAudioItem(name=name, audio_path=path,
                                        text=self._text_var.get().strip(),
                                        language=self._lang_var.get() or "中文")
        self._refresh()
        self._tree.selection_set(str(idx))

    def _delete(self):
        idx = self._selected_index()
        if idx is None:
            return
        self._items.pop(idx)
        self._refresh()

    def _close(self):
        self.app.ref_audios = [RefAudioItem(name=r.name, audio_path=r.audio_path,
                                            text=r.text, language=r.language)
                               for r in self._items]
        self.app._refresh_default_combo()
        self.app._refresh_role_tree()
        self.app._save_config_quiet()
        self.app._log(f"参考音频已更新：{len(self.app.ref_audios)} 个")
        self.grab_release()
        self.destroy()


# ======================================================================
#  设置子窗口（冷门设置收进去，主界面保持简洁）
# ======================================================================

class SettingsDialog(tb.Toplevel):
    _VARS = ("model_dir_var", "polyphone_dir_var", "ffmpeg_var", "lang_var",
             "default_name_var", "start_var", "end_var", "silence_var",
             "original_gap_var", "strict_var", "max_speed_var", "autoplay_var",
             "temp_var", "topk_var", "topp_var", "min_p_var", "sub_temp_var",
             "voice_check_var", "voice_threshold_var", "voice_retries_var",
             "talker_var",
             "merge_var", "short_merge_var", "short_merge_chars_var",
             "prosody_enabled_var", "prosody_dir_var",
             "mixed_lang_var", "mixed_min_var")
    _LIST_VARS = ("prosody_act_vars", "prosody_punct_vars", "prosody_pause_vars")

    def __init__(self, app):
        super().__init__(title="设置")
        self.app = app
        self.transient(app.root)
        self.resizable(False, False)
        # 窗口高度限制在屏幕可见范围内；内容放滚动区，任何分辨率都能看到全部选项和底部按钮
        win_h = min(920, max(520, self.winfo_screenheight() - 160))
        _center_over(self, app.root, 900, win_h)
        self._snapshot = {n: getattr(app, n).get() for n in self._VARS}
        self._list_snapshot = {
            n: [v.get() for v in getattr(app, n)] for n in self._LIST_VARS}

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        try:
            bg = self.cget("background")
        except Exception:
            bg = None
        self._canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0,
                                 background=bg)
        vsb = tb.Scrollbar(self, orient=VERTICAL, command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vsb.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        body = tb.Frame(self._canvas, padding=(16, 14, 16, 6))
        self._body_win = self._canvas.create_window((0, 0), window=body, anchor="nw")
        body.columnconfigure(0, weight=1)

        def _on_body_configure(_e=None):
            try:
                self._canvas.configure(scrollregion=self._canvas.bbox("all"))
            except Exception:
                pass

        def _on_canvas_configure(e):
            try:
                self._canvas.itemconfigure(self._body_win, width=e.width)
            except Exception:
                pass

        body.bind("<Configure>", _on_body_configure)
        self._canvas.bind("<Configure>", _on_canvas_configure)
        self.bind("<MouseWheel>", self._on_mousewheel)

        # ---- 基础 ----
        base = tb.Labelframe(body, text="基础", padding=10)
        base.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        base.columnconfigure(1, weight=1)
        tb.Label(base, text="模型目录").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(base, textvariable=app.model_dir_var, bootstyle="light").grid(
            row=0, column=1, sticky="ew", padx=(8, 6), pady=4)
        self._browse_model_btn = tb.Button(
            base, text="浏览…", width=8, bootstyle="primary-outline",
            command=self._on_browse_model_dir)
        self._browse_model_btn.grid(row=0, column=2, pady=4)
        tb.Label(base, text="Talker 量化").grid(row=1, column=0, sticky="w", pady=4)
        self._talker_combo = tb.Combobox(
            base, textvariable=app.talker_var, width=30,
            state="readonly", bootstyle="light")
        self._talker_combo.grid(row=1, column=1, sticky="w", padx=(8, 6), pady=4)
        tb.Button(base, text="刷新", width=8, bootstyle="secondary-outline",
                  command=self._refresh_talker_options).grid(row=1, column=2, pady=4)
        tb.Label(base, text="多音字模型目录").grid(row=2, column=0, sticky="w", pady=4)
        tb.Entry(base, textvariable=app.polyphone_dir_var, bootstyle="light").grid(
            row=2, column=1, sticky="ew", padx=(8, 6), pady=4)
        tb.Button(base, text="浏览…", width=8, bootstyle="primary-outline",
                  command=app._browse_polyphone_dir).grid(row=2, column=2, pady=4)
        tb.Label(base, text="ffmpeg 路径").grid(row=3, column=0, sticky="w", pady=4)
        tb.Entry(base, textvariable=app.ffmpeg_var, bootstyle="light").grid(
            row=3, column=1, sticky="ew", padx=(8, 6), pady=4)
        tb.Button(base, text="浏览…", width=8, bootstyle="primary-outline",
                  command=app._browse_ffmpeg).grid(row=3, column=2, pady=4)
        tb.Label(base, text="文本语言").grid(row=4, column=0, sticky="w", pady=4)
        tb.Combobox(base, textvariable=app.lang_var, values=TEXT_LANGS, width=12,
                    state="readonly", bootstyle="light").grid(
            row=4, column=1, sticky="w", padx=(8, 0), pady=4)
        tb.Label(base, text="默认角色").grid(row=5, column=0, sticky="w", pady=4)
        self._default_combo = tb.Combobox(
            base, textvariable=app.default_name_var,
            values=[r.name for r in app.ref_audios], width=24,
            bootstyle="light")
        self._default_combo.grid(row=5, column=1, sticky="w", padx=(8, 0), pady=4)

        # ---- 配音 ----
        dub = tb.Labelframe(body, text="配音", padding=10)
        dub.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        dub.columnconfigure(1, weight=1)
        tb.Label(dub, text="开始序号 (0=全部)").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(dub, textvariable=app.start_var, width=8, bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(8, 20), pady=4)
        tb.Label(dub, text="结束序号 (0=全部)").grid(row=0, column=2, sticky="w", pady=4)
        tb.Entry(dub, textvariable=app.end_var, width=8, bootstyle="light").grid(
            row=0, column=3, sticky="w", padx=(8, 0), pady=4)

        tb.Label(dub, text="片段间静音 (ms)").grid(row=1, column=0, sticky="w", pady=4)
        tb.Entry(dub, textvariable=app.silence_var, width=8, bootstyle="light").grid(
            row=1, column=1, sticky="w", padx=(8, 20), pady=4)
        tb.Checkbutton(dub, text="按原字幕间隔留白", variable=app.original_gap_var,
                       bootstyle="round-toggle").grid(row=1, column=2, columnspan=2,
                                                      sticky="w", pady=4)

        tb.Label(dub, text="最高提速 (倍)").grid(row=2, column=0, sticky="w", pady=4)
        tb.Entry(dub, textvariable=app.max_speed_var, width=8, bootstyle="light").grid(
            row=2, column=1, sticky="w", padx=(8, 20), pady=4)
        tb.Checkbutton(dub, text="严格匹配字幕时长", variable=app.strict_var,
                       bootstyle="round-toggle").grid(row=2, column=2, columnspan=2,
                                                      sticky="w", pady=4)

        tb.Checkbutton(dub, text="自动播放配音结果", variable=app.autoplay_var,
                       bootstyle="round-toggle").grid(row=3, column=0, columnspan=2,
                                                      sticky="w", pady=4)
        tb.Button(dub, text="导入 .rec 记录…", bootstyle="secondary-outline",
                  command=self._import_rec).grid(row=3, column=2, columnspan=2,
                                                 sticky="e", pady=4)

        tb.Checkbutton(dub, text="极短句与下一行合并配音（≤",
                       variable=app.short_merge_var,
                       bootstyle="round-toggle").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(6, 2))
        tb.Entry(dub, textvariable=app.short_merge_chars_var, width=4,
                 bootstyle="light").grid(row=4, column=2, sticky="w", padx=(4, 4), pady=(6, 2))
        tb.Label(dub, text="字，同角色）").grid(row=4, column=3, sticky="w", pady=(6, 2))
        tb.Label(dub, text="合并后两行字幕映射同一个 wav、只合成一次；"
                           "最终合成音频输出为一行字幕。",
                 foreground="#5b8578", wraplength=780, justify="left").grid(
            row=5, column=0, columnspan=4, sticky="w", pady=(0, 2))

        # ---- 采样参数 ----
        samp = tb.Labelframe(body, text="采样参数", padding=10)
        samp.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        tb.Label(samp, text="Temperature").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(samp, textvariable=app.temp_var, width=8, bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(8, 18), pady=4)
        tb.Label(samp, text="Top_K").grid(row=0, column=2, sticky="w", pady=4)
        tb.Entry(samp, textvariable=app.topk_var, width=8, bootstyle="light").grid(
            row=0, column=3, sticky="w", padx=(8, 18), pady=4)
        tb.Label(samp, text="Top_P").grid(row=0, column=4, sticky="w", pady=4)
        tb.Entry(samp, textvariable=app.topp_var, width=8, bootstyle="light").grid(
            row=0, column=5, sticky="w", padx=(8, 0), pady=4)
        tb.Label(samp, text="Min_P").grid(row=1, column=0, sticky="w", pady=4)
        tb.Entry(samp, textvariable=app.min_p_var, width=8, bootstyle="light").grid(
            row=1, column=1, sticky="w", padx=(8, 18), pady=4)
        tb.Label(samp, text="Sub_Temperature").grid(row=1, column=2, sticky="w", pady=4)
        tb.Entry(samp, textvariable=app.sub_temp_var, width=8, bootstyle="light").grid(
            row=1, column=3, sticky="w", padx=(8, 18), pady=4)
        tb.Button(samp, text="恢复默认", width=10, bootstyle="secondary-outline",
                  command=self._reset_sampling_defaults).grid(
            row=1, column=4, columnspan=2, sticky="w", padx=(8, 0), pady=4)
        tb.Checkbutton(samp, text="音色离群自检", variable=app.voice_check_var,
                       bootstyle="round-toggle").grid(
            row=3, column=0, sticky="w", pady=(6, 4))
        tb.Label(samp, text="相似度阈值").grid(row=3, column=1, sticky="e", padx=(8, 0), pady=(6, 4))
        tb.Entry(samp, textvariable=app.voice_threshold_var, width=6,
                 bootstyle="light").grid(row=3, column=2, sticky="w", padx=(8, 12), pady=(6, 4))
        tb.Label(samp, text="最大重试").grid(row=3, column=3, sticky="w", pady=(6, 4))
        tb.Entry(samp, textvariable=app.voice_retries_var, width=6,
                 bootstyle="light").grid(row=3, column=4, sticky="w", padx=(8, 0), pady=(6, 4))
        tb.Label(samp, text="全局作用于所有配音；Min_P 过滤低概率采样噪声，"
                           "Sub_Temperature 控制 Predictor 声学阶段稳定性。"
                           "Talker 量化切换后，下次加载模型或开始配音时自动重建引擎。\n"
                           "音色离群自检：每行配音后与角色锚点比对说话人相似度，低于阈值时"
                           "逐步收紧采样并换种子重试，取相似度最高的一版；建议阈值 0.965~0.97"
                           "（0.94 只能拦住严重换人，实测正常句均约 0.976，掉到 0.960 听感已明显不同）。",
                 foreground="#5b8578", wraplength=800, justify="left").grid(
            row=4, column=0, columnspan=6, sticky="w", pady=(4, 0))

        # ---- 字幕生成 / 韵律断句 / 中英混读 ----
        sp = tb.Labelframe(body, text="字幕生成 / 韵律断句 / 中英混读", padding=10)
        sp.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        sp.columnconfigure(1, weight=1)
        sp.columnconfigure(3, weight=1)

        tb.Label(sp, text="短句合并阈值(含标点,0=关闭)").grid(row=0, column=0, sticky="w", pady=3)
        tb.Entry(sp, textvariable=app.merge_var, width=6, bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(8, 0), pady=3)
        tb.Checkbutton(sp, text="中英混读分段合成", variable=app.mixed_lang_var,
                       bootstyle="round-toggle").grid(
            row=0, column=2, columnspan=2, sticky="w", pady=3)

        tb.Label(sp, text="韵律断句").grid(row=1, column=0, sticky="w", pady=3)
        tb.Checkbutton(sp, text="启用（#1~#4）", variable=app.prosody_enabled_var,
                       bootstyle="round-toggle",
                       command=self._on_prosody_enabled_toggle).grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=3)
        tb.Label(sp, text="英文字母数 >").grid(row=1, column=2, sticky="w", pady=3)
        tb.Entry(sp, textvariable=app.mixed_min_var, width=5, bootstyle="light").grid(
            row=1, column=3, sticky="w", padx=(8, 0), pady=3)

        tb.Label(sp, text="韵律模型").grid(row=2, column=0, sticky="w", pady=3)
        backend_cb = tb.Combobox(
            sp, textvariable=app.prosody_backend_var,
            values=list(_PROSODY_BACKEND_LABELS.values()), width=22,
            state="readonly", bootstyle="light")
        backend_cb.bind("<<ComboboxSelected>>",
                        lambda _e: self._on_prosody_backend_change())
        backend_cb.grid(row=2, column=1, columnspan=3, sticky="w",
                        padx=(8, 0), pady=3)

        tb.Label(sp, text="韵律模型目录").grid(row=3, column=0, sticky="w", pady=3)
        tb.Entry(sp, textvariable=app.prosody_dir_var, bootstyle="light").grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=(8, 6), pady=3)
        tb.Button(sp, text="浏览…", width=8, bootstyle="primary-outline",
                  command=app._browse_prosody_dir).grid(row=3, column=3, sticky="w", pady=3)

        for ci, text in enumerate(("级别", "动作", "标点", "段间静音 ms")):
            tb.Label(sp, text=text, foreground="#5b8578").grid(
                row=4, column=ci, sticky="w", pady=(6, 0))
        for idx in range(4):
            r = 5 + idx
            tb.Label(sp, text=f"#{idx + 1}").grid(row=r, column=0, sticky="w", pady=2)
            tb.Combobox(sp, textvariable=app.prosody_act_vars[idx],
                        values=("不加标点", "加标点", "分段合成"), width=9,
                        state="readonly", bootstyle="light").grid(
                row=r, column=1, sticky="w", padx=(8, 0), pady=2)
            tb.Entry(sp, textvariable=app.prosody_punct_vars[idx], width=5,
                     bootstyle="light").grid(row=r, column=2, sticky="w", padx=(8, 0), pady=2)
            tb.Entry(sp, textvariable=app.prosody_pause_vars[idx], width=6,
                     bootstyle="light").grid(row=r, column=3, sticky="w", padx=(8, 0), pady=2)
        self._prosody_state_lbl = tb.Label(sp, text="当前韵律后端：检测中…",
                                           foreground="#5b8578")
        self._prosody_state_lbl.grid(row=9, column=0, sticky="w", pady=(6, 0))
        tb.Button(sp, text="试算断句…", width=10, bootstyle="secondary-outline",
                  command=self._test_prosody).grid(row=9, column=2, sticky="w", pady=(6, 0))
        tb.Button(sp, text="双模型对比…", width=12, bootstyle="info-outline",
                  command=self._compare_prosody).grid(
            row=9, column=3, sticky="w", padx=(6, 0), pady=(6, 0))
        tb.Label(sp, text="韵律模型：目录留空用 models/prosody。ERNIE 需 rhy.int8.onnx + vocab.txt；"
                          "SpanPSP 需 spanpsp.int8.onnx + spanpsp_vocab.txt；缺失时自动回退规则版。"
                          "「双模型对比」可并排查看两者在同一句上的断句差异；中英混读英文片段失败自动回退中文。",
                 foreground="#5b8578", wraplength=800, justify="left").grid(
            row=10, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # ---- 按钮 ----
        bar = tb.Frame(self, padding=(16, 4, 16, 14))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        tb.Button(bar, text="保存", bootstyle="success", width=10,
                  command=self._save).pack(side=RIGHT)
        tb.Button(bar, text="取消", bootstyle="secondary-outline", width=10,
                  command=self._cancel).pack(side=RIGHT, padx=(0, 8))

        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self._refresh_talker_options()
        self._refresh_prosody_state_hint()
        self.grab_set()

    def _refresh_talker_options(self):
        """扫描当前模型目录下的 talker GGUF，刷新下拉并保留已选值"""
        app = self.app
        model_dir = app._resolve_model_dir(app.model_dir_var.get().strip() or "model-base")
        names = engine_bridge.discover_talker_files(model_dir)
        cur = app.talker_var.get().strip()
        resolved = engine_bridge.resolve_talker_gguf(model_dir, cur)
        if cur and cur not in names:
            names.append(cur)
        self._talker_combo.configure(values=names)
        app.talker_var.set(resolved)

    def _on_browse_model_dir(self):
        self.app._browse_model_dir()
        self._refresh_talker_options()

    def _reset_sampling_defaults(self):
        """恢复采样参数默认值（仅采样区，不动其他设置）"""
        app = self.app
        d = app_config.DEFAULT_SAMPLING
        app.temp_var.set(str(d["temperature"]))
        app.topk_var.set(str(d["top_k"]))
        app.topp_var.set(str(d["top_p"]))
        app.min_p_var.set(str(d["min_p"]))
        app.sub_temp_var.set(str(d["sub_temperature"]))
        vc = app_config.DEFAULT_VOICE_CHECK
        app.voice_check_var.set(bool(vc["enabled"]))
        app.voice_threshold_var.set(str(vc["threshold"]))
        app.voice_retries_var.set(str(vc["max_retries"]))
        sm = app_config.DEFAULT_SHORT_MERGE
        app.short_merge_var.set(bool(sm["enabled"]))
        app.short_merge_chars_var.set(str(sm["chars"]))

    def _on_mousewheel(self, event):
        try:
            if self._canvas.yview() == (0.0, 1.0):
                return
            self._canvas.yview_scroll(int(-event.delta / 120), "units")
        except Exception:
            pass

    def _prosody_cfg_from_ui(self):
        """按设置窗口当前控件值构造临时韵律配置（不污染 app.config，取消可回滚）"""
        from types import SimpleNamespace
        app = self.app
        act_map = {"不加标点": "none", "加标点": "punct", "分段合成": "segment"}
        return SimpleNamespace(
            prosody_enabled=bool(app.prosody_enabled_var.get()),
            prosody_backend=_PROSODY_BACKEND_BY_LABEL.get(
                app.prosody_backend_var.get(), "ernie"),
            prosody_dir=app.prosody_dir_var.get().strip(),
            prosody_actions=[act_map.get(v.get().strip(), "none")
                             for v in app.prosody_act_vars],
            prosody_puncts=[v.get() for v in app.prosody_punct_vars],
            prosody_pause_ms=[max(0, app._parse_int(v.get()))
                              for v in app.prosody_pause_vars],
            mixed_lang_enabled=bool(app.mixed_lang_var.get()),
            mixed_lang_min_letters=max(0, app._parse_int(app.mixed_min_var.get())),
        )

    def _on_prosody_enabled_toggle(self):
        """启用开关与模型下拉联动：关闭时下拉切到「关闭韵律断句」，重新启用恢复上次模型"""
        app = self.app
        if not bool(app.prosody_enabled_var.get()):
            if app.prosody_backend_var.get() != _PROSODY_BACKEND_LABELS["off"]:
                self._last_prosody_model = app.prosody_backend_var.get()
            app.prosody_backend_var.set(_PROSODY_BACKEND_LABELS["off"])
        else:
            target = self._last_prosody_model or _PROSODY_BACKEND_LABELS["ernie"]
            if target == _PROSODY_BACKEND_LABELS["off"]:
                target = _PROSODY_BACKEND_LABELS["ernie"]
            app.prosody_backend_var.set(target)
        self._refresh_prosody_state_hint()

    def _on_prosody_backend_change(self):
        backend = _PROSODY_BACKEND_BY_LABEL.get(self.app.prosody_backend_var.get(), "ernie")
        self.app.prosody_enabled_var.set(backend != "off")
        if backend != "off":
            self._last_prosody_model = self.app.prosody_backend_var.get()
        self._refresh_prosody_state_hint()

    def _refresh_prosody_state_hint(self):
        try:
            cfg = self._prosody_cfg_from_ui()
            kind, label = prosody.backend_status(cfg)
        except Exception as e:
            self._prosody_state_lbl.configure(
                text=f"当前韵律后端：检测失败（{e}）", foreground="#b91c1c")
            return
        if kind == "off":
            self._prosody_state_lbl.configure(
                text="当前韵律后端：已关闭（配音时不做韵律断句）", foreground="#7a9f92")
        elif kind in ("ernie", "spanpsp"):
            self._prosody_state_lbl.configure(
                text=f"当前韵律后端：✓ {label}，已生效", foreground="#166534")
        else:
            self._prosody_state_lbl.configure(
                text=f"当前韵律后端：{label}，使用标点+分词规则断句", foreground="#b45309")

    def _test_prosody(self):
        """试算断句：显示带 [#1]~[#4] 边界标注的文本与最终分段/标点结果"""
        from types import SimpleNamespace
        cfg = self._prosody_cfg_from_ui()
        self._refresh_prosody_state_hint()
        kind, label = prosody.backend_status(cfg)
        if kind == "off":
            messagebox.showinfo("韵律试算", "韵律断句已关闭：送 TTS 的文本保持原样。", parent=self)
            return
        txt = simpledialog.askstring(
            "试算断句", "输入一段测试文本（建议 60 字以内）：", parent=self,
            initialvalue="在上一轮比赛中我们战胜了对手但是在接下来的比赛中还需要继续努力争取获得更好的成绩")
        if not txt or not txt.strip():
            return
        txt = txt.strip()[:160]
        try:
            marked = prosody.annotate_boundaries(txt, cfg)
            display, changed = prosody.display_plan(txt, cfg)
        except Exception as e:
            messagebox.showerror("韵律试算", f"断句失败：{e}", parent=self)
            return

        def wrap(t: str, n: int = 46) -> str:
            return "\n".join(t[i:i + n] for i in range(0, len(t), n))

        messagebox.showinfo(
            "韵律试算",
            f"当前后端：{label}\n\n"
            f"边界标注（[#3]=韵律短语 加逗号短停顿，[#4]=语调短语/句末 加句号长停顿；\n"
            f"模型在句中预测的 #4 实际按 #3 处理，句号只用于句末）：\n"
            f"{wrap(marked)}\n\n"
            f"实际送 TTS 的分段/标点（与原文本{'不同' if changed else '相同'}）：\n"
            f"{wrap(display)}",
            parent=self)

    def _compare_prosody(self):
        """并排试算 ERNIE 与 SpanPSP 在同一句上的韵律断句，便于对比效果"""
        import copy
        cfg0 = self._prosody_cfg_from_ui()
        txt = simpledialog.askstring(
            "双模型韵律对比",
            "输入一段测试文本（建议 60 字以内）：", parent=self,
            initialvalue="在上一轮比赛中我们战胜了对手但是在接下来的比赛中还需要继续努力争取获得更好的成绩")
        if not txt or not txt.strip():
            return
        txt = txt.strip()[:160]

        def wrap(t: str, n: int = 46) -> str:
            return "\n".join(t[i:i + n] for i in range(0, len(t), n))

        blocks = []
        for backend in ("ernie", "spanpsp"):
            cfg = copy.copy(cfg0)
            cfg.prosody_enabled = True
            cfg.prosody_backend = backend
            try:
                _, label = prosody.backend_status(cfg)
                marked = prosody.annotate_boundaries(txt, cfg)
                display, changed = prosody.display_plan(txt, cfg)
                blocks.append(
                    f"【{label}】\n"
                    f"边界标注：\n{wrap(marked)}\n"
                    f"实际送 TTS（{'与原文本不同' if changed else '与原文本相同'}）：\n{wrap(display)}")
            except Exception as e:
                blocks.append(f"【{backend}】计算失败：{e}")
        messagebox.showinfo("双模型韵律对比", "\n\n".join(blocks), parent=self)

    def _import_rec(self):
        self._cancel()
        self.app._import_rec()

    def _save(self):
        self.app._read_ui_to_config()
        app_config.save(self.app.config)
        self.app._refresh_default_combo()
        self.app._sync_model_state()
        self.app._on_settings_saved()
        self.app._log("设置已保存。")
        self.grab_release()
        self.destroy()

    def _cancel(self):
        for n, v in self._snapshot.items():
            getattr(self.app, n).set(v)
        for n, vals in self._list_snapshot.items():
            for var, v in zip(getattr(self.app, n), vals):
                var.set(v)
        self.grab_release()
        self.destroy()


# ======================================================================
#  主窗口
# ======================================================================

class DubbingGUI:
    def __init__(self):
        # 启动时清理上次崩溃残留的解码子进程（避免继续占用显存）
        try:
            engine_bridge.cleanup_stale_workers()
        except Exception:
            pass
        self.root = tb.Window(title="Qwen3-TTS 配音工作台", themename="minty-light",
                              size=(1280, 880), minsize=(1120, 740))
        self.config: AppConfig = app_config.load()
        self.replacement: WordReplacement = WordReplacement.load()
        self.ref_audios: List[RefAudioItem] = list(self.config.ref_audios)
        self.role_rows: Dict[str, RoleVoiceSetting] = dict(self.config.role_settings)
        self.subtitle_items: List[SubtitleItem] = []
        self.srt_path: str = ""
        self.record: Dict[int, str] = {}
        # 多音字替换结果（由「多音字替换」按钮单独生成，{字幕序号: SentenceCorrection}）
        self.poly_results: Dict[int, SentenceCorrection] = {}
        # 韵律断句展示：{字幕序号: (展示文本, 是否与原文本不同)}，后台线程分批计算
        self._prosody_rows: Dict[int, tuple] = {}
        self._prosody_sig = None
        self._prosody_token = 0
        # 共享同一 wav 的字幕序号（极短句合并配音）；{音频路径: [序号, ...]}
        self._shared_audio: Dict[str, List[int]] = {}
        self._search_matches: List[int] = []
        self.poly_busy = False
        self._poly_then_dub = False
        self.cancel_event: Optional[threading.Event] = None
        self.busy = False
        # 视频合成与配音完全独立：独立的 busy 标志与取消事件，互不锁按钮
        self.video_busy = False
        self.video_cancel_event: Optional[threading.Event] = None
        # 后台线程 -> UI 的消息队列
        self._ui_queue: "queue.Queue[tuple]" = queue.Queue()
        # 播放队列状态只显示在右上角标签，不再刷屏日志
        self.player = WavQueuePlayer(on_log=None)
        self._logo_img = None
        self._model_state_cache = None
        self.video_rows: Dict[str, CharacterVideoSetting] = {
            k: CharacterVideoSetting(v.enabled, v.video_path)
            for k, v in self.config.character_videos.items()
        }
        self.video_items: List[SubtitleItem] = []
        self.video_srt_path: str = ""
        self.video_action_btns: List = []

        self._init_vars()
        self._apply_icon()
        self._build_ui()
        self._refresh_default_combo()
        self._refresh_role_tree()
        self._refresh_dict_tree()
        self._refresh_prosody_state()
        self._root_after_loop()
        self._sync_model_state(force=True)

        # 启动时恢复上次字幕
        if self.config.last_srt_path and Path(self.config.last_srt_path).exists():
            self._load_srt(self.config.last_srt_path)
        else:
            self._log("请点击『打开字幕』选择 SRT 字幕文件。")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    # ================= 变量 / 图标 =================

    def _init_vars(self):
        c = self.config
        self.srt_path_var = tb.StringVar(value=c.last_srt_path)
        self.model_dir_var = tb.StringVar(value=c.model_dir)
        self.polyphone_dir_var = tb.StringVar(value=c.polyphone_dir)
        self.lang_var = tb.StringVar(value=c.text_lang)
        self.start_var = tb.StringVar(value=str(c.start_index))
        # 区分「用户手动设置开始序号」与「程序自动推进」：
        # 用户手动改过之后，点配音/配音结束都不再覆盖他的设置。
        self._start_index_manual = False
        self._setting_start_var = False
        self.start_var.trace_add("write", self._on_start_var_changed)
        self.end_var = tb.StringVar(value=str(c.end_index))
        self.silence_var = tb.StringVar(value=str(c.silence_ms))
        self.original_gap_var = tb.BooleanVar(
            value=c.gap_mode == audio_merger.GAP_MODE_ORIGINAL)
        self.default_name_var = tb.StringVar(value=c.default_role_name)
        self.ffmpeg_var = tb.StringVar(value=c.ffmpeg_path)
        self.strict_var = tb.BooleanVar(value=c.strict_duration)
        self.max_speed_var = tb.StringVar(value=f"{c.max_speed_factor:.1f}")
        self.autoplay_var = tb.BooleanVar(value=getattr(c, "autoplay", True))
        self.play_queue_var = tb.StringVar(value="")
        self.temp_var = tb.StringVar(value=str(c.temperature))
        self.topk_var = tb.StringVar(value=str(c.top_k))
        self.topp_var = tb.StringVar(value=str(c.top_p))
        self.min_p_var = tb.StringVar(value=str(getattr(c, "min_p", 0.0)))
        self.sub_temp_var = tb.StringVar(value=str(getattr(c, "sub_temperature", 0.8)))
        self.voice_check_var = tb.BooleanVar(
            value=bool(getattr(c, "voice_check_enabled", True)))
        self.voice_threshold_var = tb.StringVar(
            value=str(getattr(c, "voice_check_threshold", 0.965)))
        self.voice_retries_var = tb.StringVar(
            value=str(getattr(c, "voice_check_max_retries", 3)))
        self.talker_var = tb.StringVar(value=getattr(c, "talker_gguf", "") or "")
        # 字幕生成 / 韵律断句 / 中英混读
        self.merge_var = tb.StringVar(value=str(c.merge_threshold))
        self.short_merge_var = tb.BooleanVar(
            value=bool(getattr(c, "short_merge_enabled", True)))
        self.short_merge_chars_var = tb.StringVar(
            value=str(getattr(c, "short_merge_chars", 5)))
        self.prosody_enabled_var = tb.BooleanVar(value=bool(c.prosody_enabled))
        self.prosody_backend_var = tb.StringVar(
            value=_PROSODY_BACKEND_LABELS.get(
                getattr(c, "prosody_backend", "ernie") or "ernie",
                _PROSODY_BACKEND_LABELS["ernie"]))
        self._last_prosody_model = self.prosody_backend_var.get()
        self.prosody_dir_var = tb.StringVar(value=c.prosody_dir)
        self.mixed_lang_var = tb.BooleanVar(value=bool(c.mixed_lang_enabled))
        self.mixed_min_var = tb.StringVar(value=str(c.mixed_lang_min_letters))
        self.prosody_state_var = tb.StringVar(value="韵律：检测中…")
        _act_label = {"none": "不加标点", "punct": "加标点", "segment": "分段合成"}
        self.prosody_act_vars = [
            tb.StringVar(value=_act_label.get(a, "不加标点")) for a in c.prosody_actions
        ]
        self.prosody_punct_vars = [tb.StringVar(value=p) for p in c.prosody_puncts]
        self.prosody_pause_vars = [tb.StringVar(value=str(ms)) for ms in c.prosody_pause_ms]

        self.status_var = tb.StringVar(value="就绪")
        self.rtf_var = tb.StringVar(value="RTF --")
        self.model_state_var = tb.StringVar(value="模型 未加载")

        # 字幕生成
        self.gen_char_var = tb.StringVar(value="0.2")
        self.gen_default_var = tb.StringVar(value="默认")

        # 视频合成
        self.video_srt_var = tb.StringVar(value="")
        self.video_start_var = tb.StringVar(value="0")
        self.video_end_var = tb.StringVar(value="0")
        self.video_status_var = tb.StringVar(value="就绪")

    def _apply_icon(self):
        try:
            ico = _asset_path("logo.ico")
            if ico.exists() and sys.platform == "win32":
                self.root.iconbitmap(default=str(ico))
        except Exception:
            pass
        try:
            png = _asset_path("logo_64.png")
            if png.exists():
                self._icon_img = tk.PhotoImage(file=str(png))
                self.root.iconphoto(True, self._icon_img)
        except Exception:
            pass

    # ================= UI 构建 =================

    def _build_ui(self):
        root = self.root
        try:
            style = tb.Style()
            style.configure("Treeview", rowheight=28, font=("Microsoft YaHei UI", 10))
            style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))
            style.configure("TLabel", font=("Microsoft YaHei UI", 10))
            style.configure("TButton", font=("Microsoft YaHei UI", 10))
            style.configure("TLabelframe.Label", font=("Microsoft YaHei UI", 10, "bold"))
        except Exception:
            pass

        # ---------- 顶部标题区 ----------
        header = tb.Frame(root, padding=(16, 12, 16, 4))
        header.pack(fill=X)
        try:
            logo_png = _asset_path("logo_64.png")
            if logo_png.exists():
                self._logo_img = tk.PhotoImage(file=str(logo_png))
                tb.Label(header, image=self._logo_img).pack(side=LEFT, padx=(0, 10))
        except Exception:
            pass
        title_box = tb.Frame(header)
        title_box.pack(side=LEFT)
        tb.Label(title_box, text="Qwen3-TTS 配音工作台",
                 font=("Microsoft YaHei UI", 16, "bold")).pack(anchor=W)
        tb.Label(title_box, text="字幕配音 · 音频合成 · 视频合成",
                 foreground="#5b8578", font=("Microsoft YaHei UI", 9)).pack(anchor=W)

        right_head = tb.Frame(header)
        right_head.pack(side=RIGHT)
        tb.Button(right_head, text="设置", width=7, bootstyle="secondary-outline",
                  command=self._open_settings).pack(side=RIGHT, padx=(6, 0))
        self.unload_btn = tb.Button(right_head, text="卸载模型", width=9,
                                    bootstyle="secondary-outline",
                                    command=self._unload_model, state=DISABLED)
        self.unload_btn.pack(side=RIGHT, padx=(6, 0))
        self.load_btn = tb.Button(right_head, text="加载模型", width=9,
                                  bootstyle="primary-outline", command=self._load_model)
        self.load_btn.pack(side=RIGHT, padx=(6, 0))
        self.model_state_label = tb.Label(right_head, textvariable=self.model_state_var,
                                          foreground="#c2410c",
                                          font=("Microsoft YaHei UI", 9, "bold"))
        self.model_state_label.pack(side=RIGHT, padx=(0, 4))

        # ---------- 字幕与操作区 ----------
        cmd = tb.Frame(root, padding=(16, 4, 16, 2))
        cmd.pack(fill=X)

        row1 = tb.Frame(cmd)
        row1.pack(fill=X, pady=(0, 6))
        tb.Label(row1, text="字幕文件", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(row1, textvariable=self.srt_path_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(8, 8))
        tb.Button(row1, text="打开字幕…", width=10, bootstyle="primary",
                  command=self._open_srt).pack(side=LEFT)

        row2 = tb.Frame(cmd)
        row2.pack(fill=X, pady=(0, 4))
        self.dub_btn = tb.Button(row2, text="▶ 开始配音", width=12, bootstyle="success",
                                 command=self._dub)
        self.dub_btn.pack(side=LEFT, padx=(0, 6))
        self.poly_btn = tb.Button(row2, text="多音字替换", width=11, bootstyle="info-outline",
                                  command=self._run_polyphone_replace)
        self.poly_btn.pack(side=LEFT, padx=(0, 6))
        self.stop_btn = tb.Button(row2, text="■ 停止", width=8, bootstyle="danger-outline",
                                  command=self._stop, state=DISABLED)
        self.stop_btn.pack(side=LEFT, padx=(0, 12))
        self.merge_btn = tb.Button(row2, text="♪ 合成音频", width=11, bootstyle="primary",
                                   command=self._merge)
        self.merge_btn.pack(side=LEFT, padx=(0, 6))
        tb.Button(row2, text="输出目录", width=9, bootstyle="secondary-outline",
                  command=self._open_output).pack(side=LEFT)

        opt_box = tb.Frame(row2)
        opt_box.pack(side=RIGHT)
        tb.Label(opt_box, text="按原字幕间隔留白", foreground="#456b5f").pack(side=LEFT)
        self.orig_gap_chk = tb.Checkbutton(
            opt_box, text="", variable=self.original_gap_var, bootstyle="round-toggle",
            command=lambda: self._on_dub_option_toggle("gap"))
        self.orig_gap_chk.pack(side=LEFT, padx=(4, 12))
        tb.Label(opt_box, text="严格匹配字幕时长", foreground="#456b5f").pack(side=LEFT)
        self.strict_chk = tb.Checkbutton(
            opt_box, text="", variable=self.strict_var, bootstyle="round-toggle",
            command=lambda: self._on_dub_option_toggle("strict"))
        self.strict_chk.pack(side=LEFT, padx=(4, 12))
        tb.Label(opt_box, text="自动播放", foreground="#456b5f").pack(side=LEFT)
        tb.Checkbutton(opt_box, text="", variable=self.autoplay_var,
                       bootstyle="round-toggle",
                       command=self._on_autoplay_toggle).pack(side=LEFT, padx=(4, 0))

        row3 = tb.Frame(cmd)
        row3.pack(fill=X, pady=(0, 2))
        row3.columnconfigure(0, weight=1)
        self.progress = tb.Progressbar(row3, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")
        tb.Label(row3, textvariable=self.status_var, foreground="#2c4a40",
                 width=26).grid(row=0, column=1, padx=(8, 0))
        tb.Label(row3, textvariable=self.rtf_var, foreground="#0f766e",
                 font=("Consolas", 10, "bold"), width=10).grid(row=0, column=2, padx=(6, 0))
        tb.Label(row3, textvariable=self.play_queue_var, foreground="#7c5c16",
                 font=("Microsoft YaHei UI", 9, "bold"), width=18,
                 anchor="e").grid(row=0, column=3, padx=(6, 0))

        # ---------- 功能页签 ----------
        self.nb = tb.Notebook(root, bootstyle="light")
        self.nb.pack(fill=BOTH, expand=True, padx=12, pady=(6, 2))

        dub_tab = tb.Frame(self.nb, padding=10)
        self.nb.add(dub_tab, text="  配音工作台  ")
        self._build_dub_tab(dub_tab)

        gen_tab = tb.Frame(self.nb, padding=10)
        self.nb.add(gen_tab, text="  字幕生成  ")
        self._build_gen_tab(gen_tab)

        video_tab = tb.Frame(self.nb, padding=10)
        self.nb.add(video_tab, text="  视频合成  ")
        self._build_video_tab(video_tab)

        dict_tab = tb.Frame(self.nb, padding=10)
        self.nb.add(dict_tab, text="  字典维护  ")
        self._build_dict_tab(dict_tab)

        # ---------- 日志（底部） ----------
        log_frame = tb.Labelframe(root, text="运行日志", padding=(8, 4))
        log_frame.pack(fill=X, padx=12, pady=(2, 10))
        self.log_text = tb.ScrolledText(log_frame, height=6, bootstyle="light",
                                        wrap=WORD, font=("Consolas", 9))
        self.log_text.pack(fill=X, expand=True)
        self.log_text.configure(state=DISABLED)

    def _build_dub_tab(self, parent):
        parent.columnconfigure(0, minsize=430)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        left = tb.Labelframe(parent, text="角色与参考声音", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        tb.Label(left, text="单击「参考声音」列选择音色；单击「启用」列切换是否配音。",
                 foreground="#5b8578").grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.role_tree = tb.Treeview(left, columns=("role", "enabled", "voice"),
                                     show="headings", selectmode=BROWSE, height=11)
        self.role_tree.heading("role", text="角色")
        self.role_tree.heading("enabled", text="启用")
        self.role_tree.heading("voice", text="参考声音（单击选择）")
        self.role_tree.column("role", width=110, anchor=W)
        self.role_tree.column("enabled", width=52, anchor=CENTER)
        self.role_tree.column("voice", width=230, anchor=W)
        self.role_tree.grid(row=1, column=0, sticky="nsew")
        rvsb = tb.Scrollbar(left, orient=VERTICAL, command=self.role_tree.yview)
        rvsb.grid(row=1, column=1, sticky="ns")
        self.role_tree.configure(yscrollcommand=rvsb.set)
        self.role_tree.bind("<Button-1>", self._on_role_click)
        self.role_tree.bind("<Double-1>", self._on_role_double)

        ref_btns = tb.Frame(left)
        ref_btns.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        tb.Button(ref_btns, text="管理参考音频…", bootstyle="primary-outline",
                  command=self._open_ref_dialog).pack(side=LEFT)
        tb.Label(ref_btns, text="（添加 / 编辑参考文本 / 删除）",
                 foreground="#7a9f92").pack(side=LEFT, padx=(8, 0))

        right = tb.Labelframe(parent, text="字幕预览", padding=8)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        top = tb.Frame(right)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        top.columnconfigure(0, weight=1)
        tb.Label(top, text="双击角色/文本可编辑写回；绿色=多音字改动，橙色=韵律断句改动，紫色=两者都改",
                 foreground="#5b8578").grid(row=0, column=0, sticky="w")
        self.prosody_state_label = tb.Label(
            top, textvariable=self.prosody_state_var, foreground="#5b8578",
            font=("Microsoft YaHei UI", 9, "bold"))
        self.prosody_state_label.grid(row=0, column=1, sticky="e", padx=(8, 0))

        # 字幕搜索：实时筛选 + 上一个/下一个跳转（只影响列表展示，不影响配音数据）
        search_row = tb.Frame(top)
        search_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.search_var = tb.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self._on_sub_search())
        self.search_entry = tb.Entry(search_row, textvariable=self.search_var,
                                     width=24, bootstyle="light")
        self.search_entry.pack(side=LEFT, padx=(0, 6))
        tb.Label(search_row, text="搜索文本/角色/序号", foreground="#7a9f92").pack(
            side=LEFT, padx=(0, 6))
        self.search_count_var = tb.StringVar(value="")
        tb.Label(search_row, textvariable=self.search_count_var,
                 foreground="#5b8578", width=12).pack(side=LEFT)
        tb.Button(search_row, text="◀", width=3, bootstyle="secondary-outline",
                  command=lambda: self._jump_sub_search(-1)).pack(side=LEFT, padx=(2, 0))
        tb.Button(search_row, text="▶", width=3, bootstyle="secondary-outline",
                  command=lambda: self._jump_sub_search(1)).pack(side=LEFT, padx=(2, 0))
        tb.Button(search_row, text="清除", width=6, bootstyle="secondary-outline",
                  command=self._clear_sub_search).pack(side=LEFT, padx=(2, 0))
        self.search_entry.bind("<Return>", lambda _e: self._jump_sub_search(1))
        self.search_entry.bind("<Shift-Return>", lambda _e: self._jump_sub_search(-1))
        self.search_entry.bind("<Escape>", lambda _e: self._clear_sub_search())
        self.root.bind("<Control-f>", lambda _e: self.search_entry.focus_set())

        self.sub_tree = tb.Treeview(
            right,
            columns=("index", "start", "end", "role", "text", "prosody", "poly", "status"),
            show="headings", selectmode=BROWSE, height=12)
        for col, text, width, anchor in (("index", "序号", 38, CENTER),
                                         ("start", "开始", 88, W),
                                         ("end", "结束", 88, W),
                                         ("role", "角色", 44, W),
                                         ("text", "文本", 205, W),
                                         ("prosody", "韵律断句", 155, W),
                                         ("poly", "多音字替换", 100, W),
                                         ("status", "状态", 88, CENTER)):
            self.sub_tree.heading(col, text=text)
            self.sub_tree.column(col, width=width, minwidth=36, stretch=False, anchor=anchor)
        self.sub_tree.tag_configure("poly_changed",
                                    foreground="#166534", background="#e7f8ee")
        self.sub_tree.tag_configure("prosody_changed",
                                    foreground="#9a3412", background="#fff1e6")
        self.sub_tree.tag_configure("poly_prosody_changed",
                                    foreground="#5b21b6", background="#f3e8ff")
        self.sub_tree.grid(row=1, column=0, sticky="nsew")
        svsb = tb.Scrollbar(right, orient=VERTICAL, command=self.sub_tree.yview)
        svsb.grid(row=1, column=1, sticky="ns")
        shsb = tb.Scrollbar(right, orient=HORIZONTAL, command=self.sub_tree.xview)
        shsb.grid(row=2, column=0, sticky="ew")
        self.sub_tree.configure(yscrollcommand=svsb.set, xscrollcommand=shsb.set)
        self.sub_tree.bind("<Double-1>", self._on_sub_double)

    # ---------- 字幕生成 Tab ----------

    def _build_gen_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)

        bar = tb.Frame(parent)
        tb.Label(bar, text="每字耗时(秒)").pack(side=LEFT)
        tb.Entry(bar, textvariable=self.gen_char_var, width=7, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(bar, text="默认角色").pack(side=LEFT)
        tb.Entry(bar, textvariable=self.gen_default_var, width=10, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Button(bar, text="提取角色", width=10, bootstyle="secondary-outline",
                  command=self._gen_extract_roles).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="生成字幕", width=10, bootstyle="success",
                  command=self._gen_subs).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存到SRT", width=11, bootstyle="primary",
                  command=self._gen_save_srt).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存并加载字幕", width=15, bootstyle="info",
                  command=self._gen_save_and_load).pack(side=LEFT)
        bar.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        left = tb.Frame(parent)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        left.rowconfigure(1, weight=1)
        tb.Label(left, text="长文本（每行一句，「角色：」开头可标记角色）").grid(
            row=0, column=0, sticky="w")
        self.gen_input = tb.ScrolledText(left, height=8, bootstyle="light", wrap=WORD)
        self.gen_input.grid(row=1, column=0, sticky="nsew")
        tb.Label(left, text="角色列表（一行一个，未标记的行继承上一角色）").grid(
            row=2, column=0, sticky="w", pady=(6, 2))
        self.gen_roles = tb.ScrolledText(left, height=4, bootstyle="light", wrap=WORD)
        self.gen_roles.grid(row=3, column=0, sticky="ew")

        right = tb.Frame(parent)
        right.grid(row=1, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        tb.Label(right, text="生成的 SRT 预览").grid(row=0, column=0, sticky="w")
        self.gen_output = tb.ScrolledText(right, height=12, bootstyle="light", wrap=WORD)
        self.gen_output.grid(row=1, column=0, sticky="nsew")

        tb.Label(parent, text="提示：点『保存到SRT』或『保存并加载字幕』会自动先生成字幕再保存；"
                              "遇到 ，。；？ 拆条（连续标点不甩到下一行），含标点不足 4 字的短句与下一条合并；"
                              "生成前会检测敏感词。",
                 foreground="#5b8578").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._gen_result = None

    # ---------- 视频合成 Tab ----------

    def _build_video_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        row0 = tb.Frame(parent)
        row0.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        tb.Label(row0, text="视频用字幕", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(row0, textvariable=self.video_srt_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(8, 8))
        tb.Button(row0, text="打开字幕…", width=10, bootstyle="primary-outline",
                  command=self._open_video_srt).pack(side=LEFT)

        row1 = tb.Frame(parent)
        row1.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        tb.Button(row1, text="选择视频…", width=10, bootstyle="primary-outline",
                  command=self._video_choose_file).pack(side=LEFT, padx=(0, 6))
        tb.Button(row1, text="清除视频", width=9, bootstyle="secondary-outline",
                  command=self._video_clear).pack(side=LEFT, padx=(0, 6))
        tb.Button(row1, text="按目录匹配…", width=11, bootstyle="secondary-outline",
                  command=self._video_auto_match).pack(side=LEFT, padx=(0, 6))
        tb.Button(row1, text="添加角色", width=9, bootstyle="secondary-outline",
                  command=self._video_add_role).pack(side=LEFT)

        range_box = tb.Frame(row1)
        range_box.pack(side=RIGHT)
        tb.Label(range_box, text="开始序号(0=全部)").pack(side=LEFT)
        tb.Entry(range_box, textvariable=self.video_start_var, width=5,
                 bootstyle="light").pack(side=LEFT, padx=(4, 8))
        tb.Label(range_box, text="结束序号(0=全部)").pack(side=LEFT)
        tb.Entry(range_box, textvariable=self.video_end_var, width=5,
                 bootstyle="light").pack(side=LEFT, padx=(4, 0))

        tree_wrap = tb.Frame(parent)
        tree_wrap.grid(row=2, column=0, sticky="nsew")
        tree_wrap.columnconfigure(0, weight=1)
        tree_wrap.rowconfigure(0, weight=1)
        self.video_tree = tb.Treeview(tree_wrap, columns=("enabled", "role", "video"),
                                      show="headings", selectmode=BROWSE, height=10)
        self.video_tree.heading("enabled", text="启用")
        self.video_tree.heading("role", text="角色")
        self.video_tree.heading("video", text="关联视频（单击启用列切换；双击行选择视频）")
        self.video_tree.column("enabled", width=52, anchor=CENTER)
        self.video_tree.column("role", width=120, anchor=W)
        self.video_tree.column("video", width=600, anchor=W)
        self.video_tree.grid(row=0, column=0, sticky="nsew")
        vsb = tb.Scrollbar(tree_wrap, orient=VERTICAL, command=self.video_tree.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        self.video_tree.configure(yscrollcommand=vsb.set)
        self.video_tree.bind("<Button-1>", self._on_video_click)
        self.video_tree.bind("<Double-1>", self._on_video_double)

        row3 = tb.Frame(parent)
        row3.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.vseg_btn = tb.Button(row3, text="分段合成", width=10, bootstyle="success",
                                  command=self._video_segment)
        self.vseg_btn.pack(side=LEFT, padx=(0, 6))
        self.vmerge_btn = tb.Button(row3, text="合并视频", width=10, bootstyle="primary",
                                    command=self._video_merge)
        self.vmerge_btn.pack(side=LEFT, padx=(0, 6))
        self.vstop_btn = tb.Button(row3, text="■ 停止视频", width=10,
                                   bootstyle="danger-outline", command=self._video_stop,
                                   state=DISABLED)
        self.vstop_btn.pack(side=LEFT, padx=(0, 6))
        tb.Button(row3, text="打开输出目录", width=12, bootstyle="secondary-outline",
                  command=self._open_output).pack(side=LEFT, padx=(0, 12))
        tb.Label(row3, textvariable=self.video_status_var, foreground="#456b5f").pack(side=LEFT)
        self.video_action_btns = [self.vseg_btn, self.vmerge_btn, self.vstop_btn]

    # ---------- 字典维护 Tab ----------

    def _build_dict_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        tb.Label(parent, text="替换规则（送 TTS 前生效，字幕原文不变）：手动词典写 dict.txt（优先执行）；"
                              "多音字由 g2pW 句级模型通过上方『多音字替换』按钮处理，白名单命中片段不参与自动替换。"
                              "双击单元格可编辑，修改后点『保存字典』。",
                 foreground="#5b8578").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.dict_tree = tb.Treeview(parent, columns=("from", "to", "state"),
                                     show="headings", selectmode="extended", height=8)
        self.dict_tree.grid(row=1, column=0, sticky="nsew")
        self.dict_tree.heading("from", text="原词")
        self.dict_tree.heading("to", text="替换为")
        self.dict_tree.heading("state", text="来源")
        self.dict_tree.column("from", width=220, anchor=W)
        self.dict_tree.column("to", width=220, anchor=W)
        self.dict_tree.column("state", width=110, anchor=CENTER)
        dvsb = tb.Scrollbar(parent, orient=VERTICAL, command=self.dict_tree.yview)
        dvsb.grid(row=1, column=1, sticky="ns")
        self.dict_tree.configure(yscrollcommand=dvsb.set)
        self.dict_tree.bind("<Double-1>", self._on_dict_double)

        bar = tb.Frame(parent)
        bar.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        tb.Button(bar, text="添加", width=6, bootstyle="success",
                  command=self._dict_add).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="删除选中", width=9, bootstyle="danger-outline",
                  command=self._dict_remove).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存字典", width=9, bootstyle="primary",
                  command=self._dict_save).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="重新加载", width=9, bootstyle="secondary-outline",
                  command=self._dict_reload).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="敏感词…", width=9, bootstyle="warning-outline",
                  command=self._open_sensitive_dialog).pack(side=LEFT)

        # ---- 多音字白名单：命中片段完全不参与 g2pW 自动替换 ----
        wl_frame = tb.Labelframe(
            parent, text="多音字白名单（每行一个词或单字，句中出现该片段时该片段不参与自动替换）",
            padding=8)
        wl_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        wl_frame.columnconfigure(0, weight=1)
        self.whitelist_text = tb.ScrolledText(wl_frame, height=5, bootstyle="light", wrap=WORD)
        self.whitelist_text.grid(row=0, column=0, sticky="ew")
        wl_bar = tb.Frame(wl_frame)
        wl_bar.grid(row=1, column=0, sticky="w", pady=(6, 0))
        tb.Button(wl_bar, text="保存白名单", width=10, bootstyle="primary",
                  command=self._whitelist_save).pack(side=LEFT, padx=(0, 6))
        tb.Button(wl_bar, text="重新加载白名单", width=13, bootstyle="secondary-outline",
                  command=self._whitelist_reload).pack(side=LEFT, padx=(0, 8))
        tb.Label(wl_bar, text="保存后已有多音字结果会清空，需重新点『多音字替换』；手动词典优先于白名单",
                 foreground="#5b8578").pack(side=LEFT)
        self._whitelist_fill_from_file()

    def _whitelist_fill_from_file(self):
        self.whitelist_text.delete("1.0", END)
        self.whitelist_text.insert("1.0", "\n".join(load_whitelist()))

    def _whitelist_save(self):
        words = [line.strip() for line in self.whitelist_text.get("1.0", END).splitlines()]
        try:
            save_whitelist(words)
        except Exception as e:
            messagebox.showerror("错误", f"保存多音字白名单失败：{e}", parent=self.root)
            return
        saved = load_whitelist()
        self.whitelist_text.delete("1.0", END)
        self.whitelist_text.insert("1.0", "\n".join(saved))
        self._clear_poly_results(log=True)
        self._log(f"多音字白名单已保存：{len(saved)} 条 → {app_paths.POLYPHONE_WHITELIST_FILE}")

    def _whitelist_reload(self):
        self._whitelist_fill_from_file()
        self._clear_poly_results(log=True)
        self._log(f"多音字白名单已重新加载：{len(load_whitelist())} 条。")

    def _open_sensitive_dialog(self):
        """维护敏感词表（一行一个，保存到 sensitive_words.txt，修改后立即生效）"""
        win = tb.Toplevel(title="敏感词维护")
        win.transient(self.root)
        _center_over(win, self.root, 420, 440)
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)
        tb.Label(win, text="一行一个敏感词；字幕生成前会检测，命中时弹窗提示。",
                 foreground="#5b8578").grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))
        box = tb.ScrolledText(win, height=14, bootstyle="light", wrap=WORD)
        box.grid(row=1, column=0, sticky="nsew", padx=14)
        box.insert("1.0", "\n".join(load_words()))

        def confirm():
            words = [line.strip() for line in box.get("1.0", END).splitlines() if line.strip()]
            try:
                save_words(words)
            except Exception as e:
                messagebox.showerror("错误", f"保存敏感词失败：{e}", parent=win)
                return
            self._log(f"敏感词表已保存：{len(set(words))} 个词 → {app_paths.SENSITIVE_FILE}")
            win.destroy()

        bar = tb.Frame(win)
        bar.grid(row=2, column=0, sticky="e", padx=14, pady=10)
        tb.Button(bar, text="恢复默认", width=10, bootstyle="secondary-outline",
                  command=lambda: (box.delete("1.0", END),
                                   box.insert("1.0", "\n".join(DEFAULT_SENSITIVE_WORDS)))
                  ).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="取消", width=8, bootstyle="secondary",
                  command=win.destroy).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存", width=8, bootstyle="success",
                  command=confirm).pack(side=LEFT)
        win.grab_set()

    # ================= 模型加载/卸载 =================

    def _sync_model_state(self, force: bool = False):
        loaded = engine_bridge.is_loaded()
        if not force and self._model_state_cache == loaded:
            return
        self._model_state_cache = loaded
        self.model_state_var.set("模型 已加载" if loaded else "模型 未加载")
        self.model_state_label.configure(foreground="#0f766e" if loaded else "#c2410c")
        self.load_btn.configure(state=DISABLED if loaded else NORMAL)
        self.unload_btn.configure(state=NORMAL if loaded else DISABLED)

    def _resolve_model_dir(self, model_dir: str) -> str:
        p = Path(model_dir)
        if not p.is_absolute() and getattr(sys, "frozen", False):
            return str(ROOT / p)
        return str(p)

    def _load_model(self):
        if engine_bridge.is_loaded():
            self._log("模型已加载，无需重复加载。")
            self._sync_model_state(force=True)
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        model_dir = self._resolve_model_dir(self.config.model_dir)
        talker_gguf = getattr(self.config, "talker_gguf", "") or ""
        self.model_state_var.set("模型 加载中…")
        self.model_state_label.configure(foreground="#d97706")
        self.load_btn.configure(state=DISABLED)
        self._log(f"正在加载模型：{model_dir} …")

        def worker():
            try:
                engine_bridge.get_engine(model_dir=model_dir, onnx_provider="DML",
                                         talker_gguf=talker_gguf)
                self._ui_queue.put(("model_loaded", None))
            except Exception as e:
                self._ui_queue.put(("model_load_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _unload_model(self):
        if not engine_bridge.is_loaded():
            self._log("模型未加载。")
            self._sync_model_state(force=True)
            return
        engine_bridge.shutdown_engine()
        self._sync_model_state(force=True)
        self._log("模型已卸载，显存已释放。")

    # ================= 配置 <-> UI =================

    def _load_config_to_ui(self):
        pass

    def _read_ui_to_config(self):
        c = self.config
        old_prosody = (str(c.prosody_backend or "ernie"), bool(c.prosody_enabled),
                       str(c.prosody_dir or ""),
                       tuple(c.prosody_actions or ()), tuple(c.prosody_puncts or ()),
                       tuple(c.prosody_pause_ms or ()), bool(c.mixed_lang_enabled),
                       int(c.mixed_lang_min_letters))
        c.ffmpeg_path = self.ffmpeg_var.get().strip() or "ffmpeg"
        c.model_dir = self.model_dir_var.get().strip() or "model-base"
        c.polyphone_dir = self.polyphone_dir_var.get().strip()
        c.last_srt_path = self.srt_path_var.get().strip()
        c.text_lang = self.lang_var.get()
        c.start_index = self._parse_int(self.start_var.get())
        c.end_index = self._parse_int(self.end_var.get())
        c.silence_ms = max(0, self._parse_int(self.silence_var.get()))
        c.gap_mode = audio_merger.GAP_MODE_ORIGINAL if self.original_gap_var.get() else "MinGap"
        c.strict_duration = self.strict_var.get()
        c.max_speed_factor = self._parse_float(self.max_speed_var.get(), 2.0)
        c.default_role_name = self.default_name_var.get()
        d = app_config.DEFAULT_SAMPLING
        c.temperature = self._parse_float(self.temp_var.get(), d["temperature"])
        c.top_k = self._parse_int(self.topk_var.get())
        c.top_p = self._parse_float(self.topp_var.get(), d["top_p"])
        c.min_p = max(0.0, min(1.0, self._parse_float(
            self.min_p_var.get(), d["min_p"])))
        c.sub_temperature = max(0.0, min(1.5, self._parse_float(
            self.sub_temp_var.get(), d["sub_temperature"])))
        vc = app_config.DEFAULT_VOICE_CHECK
        c.voice_check_enabled = bool(self.voice_check_var.get())
        c.voice_check_threshold = max(0.0, min(1.0, self._parse_float(
            self.voice_threshold_var.get(), vc["threshold"])))
        c.voice_check_max_retries = max(0, min(5, self._parse_int(
            self.voice_retries_var.get())))
        c.talker_gguf = self.talker_var.get().strip()
        c.autoplay = bool(self.autoplay_var.get())
        c.merge_threshold = max(0, self._parse_int(self.merge_var.get()))
        c.short_merge_enabled = bool(self.short_merge_var.get())
        c.short_merge_chars = max(0, min(20, self._parse_int(
            self.short_merge_chars_var.get()) or app_config.DEFAULT_SHORT_MERGE["chars"]))
        c.prosody_backend = _PROSODY_BACKEND_BY_LABEL.get(
            self.prosody_backend_var.get(), "ernie")
        c.prosody_enabled = bool(self.prosody_enabled_var.get())
        c.prosody_dir = self.prosody_dir_var.get().strip()
        c.mixed_lang_enabled = bool(self.mixed_lang_var.get())
        c.mixed_lang_min_letters = max(0, self._parse_int(self.mixed_min_var.get()))
        _reverse_act = {"不加标点": "none", "加标点": "punct", "分段合成": "segment"}
        c.prosody_actions = [
            _reverse_act.get(v.get().strip(), "none") for v in self.prosody_act_vars
        ]
        c.prosody_puncts = [v.get() for v in self.prosody_punct_vars]
        c.prosody_pause_ms = [
            max(0, self._parse_int(v.get())) for v in self.prosody_pause_vars
        ]
        new_prosody = (str(c.prosody_backend or "ernie"), bool(c.prosody_enabled),
                       str(c.prosody_dir or ""),
                       tuple(c.prosody_actions or ()), tuple(c.prosody_puncts or ()),
                       tuple(c.prosody_pause_ms or ()), bool(c.mixed_lang_enabled),
                       int(c.mixed_lang_min_letters))
        if new_prosody != old_prosody:
            # 韵律配置变了：清空模型缓存/加载失败记录，下次按新设置重新探测
            try:
                prosody.reset_cache()
            except Exception:
                pass
        c.ref_audios = list(self.ref_audios)
        c.role_settings = dict(self.role_rows)
        c.character_videos = {k: CharacterVideoSetting(v.enabled, v.video_path)
                              for k, v in self.video_rows.items()}

    def _save_config(self):
        self._read_ui_to_config()
        app_config.save(self.config)
        self._log("配置已保存。")

    def _save_config_quiet(self):
        try:
            self._read_ui_to_config()
            app_config.save(self.config)
        except Exception:
            pass

    @staticmethod
    def _parse_int(s: str) -> int:
        try:
            return int(str(s).strip())
        except ValueError:
            return 0

    @staticmethod
    def _parse_float(s: str, default: float) -> float:
        try:
            return float(str(s).strip())
        except ValueError:
            return default

    # ================= 子窗口 =================

    def _open_settings(self):
        SettingsDialog(self)

    def _open_ref_dialog(self):
        RefAudioDialog(self)

    # ================= 字幕加载 =================

    def _open_srt(self):
        path = filedialog.askopenfilename(
            title="选择 SRT 字幕文件",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        if path:
            self._load_srt(path)

    def _load_srt(self, path: str):
        try:
            items = parse_srt(path)
            self.srt_path = path
            self.srt_path_var.set(path)
            self.subtitle_items = items
            self.poly_results = {}
            self._poly_then_dub = False

            roles = get_roles(items)
            new_rows: Dict[str, RoleVoiceSetting] = {}
            for role in roles:
                saved = self.config.role_settings.get(role)
                if saved is not None:
                    new_rows[role] = RoleVoiceSetting(enabled=saved.enabled, name=saved.name)
                else:
                    matched = self._guess_voice_for_role(role)
                    new_rows[role] = RoleVoiceSetting(enabled=True, name=matched)
            self.role_rows = new_rows

            self.record = record_service.load(path)
            for item in self.subtitle_items:
                p = self.record.get(item.index)
                item.done = bool(p) and Path(p).exists()
                if item.done:
                    item.audio_path = p

            # 换字幕时重置手动标记，按规则自动定位到第一个未配音行
            self._start_index_manual = False
            self._refresh_role_tree()
            self._refresh_sub_tree()
            self._auto_set_start_index(force=True)

            self.config.last_srt_path = path
            self._save_config_quiet()
            self._log(f"已加载字幕：{path}（{len(items)} 条，角色 {len(roles)} 个，"
                      f"已有记录 {len(self.record)} 条）")

            # 视频页签默认跟随当前字幕（后续合成音频后会被 rule 字幕覆盖）
            self._load_video_srt(path, auto=True, quiet=True)
        except Exception as e:
            self._log(f"加载字幕失败：{e}")

    def _first_undone_index(self) -> Optional[int]:
        for item in sorted(self.subtitle_items, key=lambda x: x.index):
            p = self.record.get(item.index)
            if not (p and Path(p).exists()):
                return item.index
        return None

    def _on_start_var_changed(self, *_):
        """用户手动改动开始序号时打标记，之后不再自动覆盖。"""
        if not getattr(self, "_setting_start_var", False):
            self._start_index_manual = True

    def _auto_set_start_index(self, force: bool = False) -> bool:
        """字幕未配音完成时，把开始序号自动设为第一个未配音字幕行编号；
        已全部配音完成、或用户手动设置过开始序号时，不修改开始序号。"""
        if not self.subtitle_items:
            return False
        if not force and self._start_index_manual:
            return False
        first = self._first_undone_index()
        if first is None:
            return False
        if self._parse_int(self.start_var.get()) != first:
            self._setting_start_var = True
            try:
                self.start_var.set(str(first))
            finally:
                self._setting_start_var = False
            self._log(f"开始序号自动设为 {first}（第一个未配音的字幕）。")
        return True

    # ================= 韵律断句展示（字幕列表） =================

    def _tts_source_text(self, item) -> str:
        """该条送入韵律/TTS 的文本：手动词典 + 多音字替换结果（与 DubbingService 一致）"""
        res = self.poly_results.get(item.index)
        if res is not None:
            return getattr(res, "corrected", "") or ""
        try:
            return self.replacement.replace(item.text or "")
        except Exception:
            return item.text or ""

    def _prosody_signature(self):
        c = self.config
        return (str(getattr(c, "prosody_backend", "ernie") or "ernie"),
                bool(c.prosody_enabled), str(c.prosody_dir or ""),
                tuple(c.prosody_actions or ()), tuple(c.prosody_puncts or ()),
                tuple(c.prosody_pause_ms or ()),
                bool(c.mixed_lang_enabled), int(c.mixed_lang_min_letters),
                tuple((it.index, self._tts_source_text(it)) for it in self.subtitle_items))

    def _prosody_cell(self, item):
        """返回 (韵律断句展示文本, 是否与原文本不同)"""
        if not self.config.prosody_enabled:
            return "（已关闭）", False
        row = self._prosody_rows.get(item.index)
        if row is None:
            return "…", False
        return row

    def _display_status(self, item):
        """极短句合并配音时，标记两行字幕共享同一个音频文件。"""
        base = item.status_text
        if item.done and item.audio_path:
            group = self._shared_audio.get(item.audio_path)
            if group and len(group) > 1:
                first = group[0]
                return (f"已完成(合#{first})" if item.index == first
                        else f"合#{first}→已完成")
        return base

    def _rebuild_shared_audio(self) -> None:
        groups: Dict[str, List[int]] = {}
        for idx, path in sorted(self.record.items()):
            if path:
                groups.setdefault(path, []).append(idx)
        self._shared_audio = {p: idxs for p, idxs in groups.items() if len(idxs) > 1}

    def _sub_matches(self, item, query: str) -> bool:
        return (query in (item.text or "").lower()
                or query in (item.role or "").lower()
                or query in str(item.index))

    def _on_sub_search(self) -> None:
        self._refresh_sub_tree()
        if self._search_matches:
            iid = str(self._search_matches[0])
            if self.sub_tree.exists(iid):
                self.sub_tree.selection_set(iid)
                self.sub_tree.see(iid)

    def _jump_sub_search(self, delta: int) -> None:
        matches = self._search_matches
        if not matches:
            return
        sel = self.sub_tree.selection()
        cur = int(sel[0]) if sel and sel[0].isdigit() else None
        if cur in matches:
            pos = matches.index(cur)
        else:
            pos = -1 if delta > 0 else 0
        target = matches[(pos + delta) % len(matches)]
        iid = str(target)
        if self.sub_tree.exists(iid):
            self.sub_tree.selection_set(iid)
            self.sub_tree.see(iid)

    def _clear_sub_search(self) -> None:
        self.search_var.set("")

    def _row_values(self, item):
        res = self.poly_results.get(item.index)
        poly_text = ""
        if res is not None and res.changes:
            poly_text = "、".join(f"{c.char}→{c.replacement}" for c in res.changes)
        pros_text, _ = self._prosody_cell(item)
        return (item.index, item.start_text, item.end_text, item.role,
                item.text.replace("\n", " "), pros_text, poly_text,
                self._display_status(item))

    def _row_tags(self, item):
        res = self.poly_results.get(item.index)
        poly = bool(res is not None and res.changes)
        _, pros = self._prosody_cell(item)
        if poly and pros:
            return ("poly_prosody_changed",)
        if poly:
            return ("poly_changed",)
        if pros:
            return ("prosody_changed",)
        return ()

    def _start_prosody_worker(self, token: int) -> None:
        """后台逐条计算韵律断句展示（模型推理放线程，避免卡界面）"""
        rows = [(it.index, self._tts_source_text(it)) for it in self.subtitle_items]
        cfg = copy.copy(self.config)

        def worker():
            batch = {}
            try:
                for n, (idx, txt) in enumerate(rows):
                    if token != self._prosody_token:
                        return
                    try:
                        if txt.strip():
                            disp, changed = prosody.display_plan(txt, cfg)
                        else:
                            disp, changed = "", False
                    except Exception:
                        disp, changed = "（断句失败）", False
                    batch[idx] = (disp, changed)
                    if len(batch) >= 16 or n == len(rows) - 1:
                        self._ui_queue.put(("prosody_rows", (token, batch)))
                        batch = {}
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _apply_prosody_rows(self, token: int, batch: Dict[int, tuple]) -> None:
        if token != self._prosody_token:
            return
        self._prosody_rows.update(batch)
        current = {it.index: it for it in self.subtitle_items}
        for idx in batch:
            it = current.get(idx)
            if it is None:
                continue
            iid = str(idx)
            if self.sub_tree.exists(iid):
                self.sub_tree.item(iid, values=self._row_values(it), tags=self._row_tags(it))

    def _refresh_prosody_state(self) -> None:
        """刷新字幕预览右上角的韵律后端状态标签（模型版 / 规则版 / 已关闭）"""
        try:
            kind, label = prosody.backend_status(self.config)
        except Exception as e:
            self.prosody_state_var.set(f"韵律：检测失败（{e}）")
            self.prosody_state_label.configure(foreground="#b91c1c")
            return
        self.prosody_state_var.set(f"韵律：{label}")
        if kind in ("ernie", "spanpsp"):
            self.prosody_state_label.configure(foreground="#166534")
        elif kind == "off":
            self.prosody_state_label.configure(foreground="#7a9f92")
        else:
            self.prosody_state_label.configure(foreground="#b45309")

    def _on_settings_saved(self) -> None:
        """设置保存后：刷新韵律状态 + 重算字幕列表的断句展示"""
        self._refresh_prosody_state()
        if self.subtitle_items:
            self._refresh_sub_tree()
        model_dir = self._resolve_model_dir(self.config.model_dir)
        want = engine_bridge.resolve_talker_gguf(model_dir, self.config.talker_gguf)
        loaded = engine_bridge.current_talker()
        if loaded and loaded != want:
            self._log(f"Talker 已切换为 {want}：下次加载模型或开始配音时自动重建引擎。")

    def _on_dub_option_toggle(self, which: str) -> None:
        """主界面「按原字幕留白 / 严格匹配时长」开关：立即写回配置并提示"""
        self._read_ui_to_config()
        app_config.save(self.config)
        if which == "gap":
            on = bool(self.original_gap_var.get())
            self._log("按原字幕间隔留白：" + ("已开启（合成音频时按原字幕空档对齐）"
                                          if on else "已关闭（合成时每段之间用固定静音）"))
        elif which == "strict":
            on = bool(self.strict_var.get())
            self._log("严格匹配字幕时长：" + ("已开启（配音时自动变速/截断到字幕时长）"
                                           if on else "已关闭（保留 TTS 原始时长）"))

    def _refresh_sub_tree(self):
        self.sub_tree.delete(*self.sub_tree.get_children())
        self._rebuild_shared_audio()
        sig = self._prosody_signature()
        if sig != self._prosody_sig:
            self._prosody_sig = sig
            self._prosody_rows = {}
            self._prosody_token += 1
            if self.subtitle_items and self.config.prosody_enabled:
                self._start_prosody_worker(self._prosody_token)
        q = (self.search_var.get() if hasattr(self, "search_var") else "").strip().lower()
        matches = []
        for item in self.subtitle_items:
            if q and not self._sub_matches(item, q):
                continue
            matches.append(item.index)
            self.sub_tree.insert("", END, iid=str(item.index),
                                 values=self._row_values(item), tags=self._row_tags(item))
        self._search_matches = matches
        if hasattr(self, "search_count_var"):
            self.search_count_var.set(f"{len(matches)} 条匹配" if q else "")

    def _clear_poly_results(self, log: bool = False) -> None:
        """清空多音字替换结果（字幕/手动词典变更后需重新替换）。"""
        if not self.poly_results:
            if self.subtitle_items:
                self._refresh_sub_tree()
            return
        self.poly_results = {}
        self._poly_then_dub = False
        if self.subtitle_items:
            self._refresh_sub_tree()
        if log:
            self._log("字幕或手动词典已变更，多音字替换结果已清空，请重新点击『多音字替换』。")

    # ================= 字幕条目直接编辑 =================

    def _on_sub_double(self, event):
        col = self.sub_tree.identify_column(event.x)
        iid = self.sub_tree.identify_row(event.y)
        if not iid or col not in ("#4", "#5"):
            return
        item = next((it for it in self.subtitle_items if str(it.index) == iid), None)
        if item is None:
            return
        if not self.srt_path or not Path(self.srt_path).exists():
            messagebox.showwarning("提示", "源字幕文件不存在，无法写回。")
            return
        SubtitleEditDialog(
            self.root, item.index, item.role, item.text,
            get_roles(self.subtitle_items),
            "role" if col == "#4" else "text",
            lambda role, text, idx=item.index: self._save_sub_edit(idx, role, text),
        )

    def _save_sub_edit(self, index: int, role: str, text: str):
        try:
            ok = update_item(self.srt_path, index, role, text)
        except Exception as e:
            messagebox.showerror("错误", f"写回字幕文件失败：{e}")
            return
        if not ok:
            messagebox.showerror("错误", f"未在源文件中找到第 {index} 条字幕。")
            return
        item = next((it for it in self.subtitle_items if it.index == index), None)
        if item is None:
            return
        old_role = item.role
        item.role = role
        item.text = text
        # 内容已改，旧配音分段失效
        old_audio = self.record.pop(index, None)
        if old_audio:
            try:
                Path(old_audio).unlink(missing_ok=True)
            except Exception:
                pass
        item.done = False
        item.audio_path = ""
        if self.poly_results.pop(index, None) is not None:
            self._log(f"第 {index} 条文本已修改，其多音字替换结果已清除，需重新替换。")
        record_service.save(self.srt_path, self.subtitle_items)
        if old_role != role:
            if role not in self.role_rows:
                saved = self.config.role_settings.get(role)
                if saved is not None:
                    self.role_rows[role] = RoleVoiceSetting(saved.enabled, saved.name)
                else:
                    self.role_rows[role] = RoleVoiceSetting(
                        True, self._guess_voice_for_role(role))
            self._refresh_role_tree()
            self._read_ui_to_config()
            self.config.role_settings = dict(self.role_rows)
            app_config.save(self.config)
        self._refresh_sub_tree()
        if self.video_srt_path == self.srt_path:
            self.video_items = list(self.subtitle_items)
            self._refresh_video_tree()
        self._log(f"第 {index} 条已更新并写回 {self.srt_path}（旧配音已清除，需重新配音）。")

    # ================= 角色映射 / 声音选择 =================

    def _refresh_role_tree(self):
        self.role_tree.delete(*self.role_tree.get_children())
        for role, setting in self.role_rows.items():
            enabled_text = "✓" if setting.enabled else "✗"
            self.role_tree.insert("", END, iid=role,
                                  values=(role, enabled_text, setting.name))

    def _refresh_default_combo(self):
        names = [r.name for r in self.ref_audios]
        if self.default_name_var.get() not in names:
            self.default_name_var.set("")

    def _guess_voice_for_role(self, role: str) -> str:
        names = [r.name for r in self.ref_audios]
        if not names:
            return ""
        if role in names:
            return role
        for name in names:
            if role and (role in name or name in role):
                return name
        if role == "默认" and self.config.default_role_name in names:
            return self.config.default_role_name
        return ""

    def _on_role_click(self, event):
        region = self.role_tree.identify("region", event.x, event.y)
        if region != "cell":
            return None
        col = self.role_tree.identify_column(event.x)
        iid = self.role_tree.identify_row(event.y)
        if not iid:
            return None
        if col == "#2":
            self._toggle_role_enabled(iid)
            return "break"
        if col == "#3":
            self._open_voice_picker(iid)
            return "break"
        return None

    def _on_role_double(self, event):
        region = self.role_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.role_tree.identify_column(event.x)
        iid = self.role_tree.identify_row(event.y)
        if iid and col == "#3":
            self._open_voice_picker(iid)

    def _toggle_role_enabled(self, role: str):
        setting = self.role_rows.get(role)
        if setting is None:
            return
        setting.enabled = not setting.enabled
        self._refresh_role_tree()
        self._save_config_quiet()

    def _open_voice_picker(self, role: str):
        setting = self.role_rows.get(role)
        if setting is None:
            return
        names = [r.name for r in self.ref_audios]
        if not names:
            messagebox.showinfo("提示", "还没有参考音频，请先点『管理参考音频…』添加。")
            return
        VoicePicker(self.root, names, setting.name,
                    lambda v: self._on_role_voice_selected(role, v))

    def _on_role_voice_selected(self, role: str, voice_name: str):
        setting = self.role_rows.get(role)
        if setting is None:
            return
        setting.name = voice_name
        self._refresh_role_tree()
        self._save_config_quiet()

    # ================= 参考音频 =================

    def _browse_ffmpeg(self):
        path = filedialog.askopenfilename(
            title="选择 ffmpeg.exe",
            filetypes=[("ffmpeg.exe", "ffmpeg.exe"), ("所有文件", "*.*")])
        if path:
            self.ffmpeg_var.set(path)

    def _browse_model_dir(self):
        path = filedialog.askdirectory(title="选择模型目录（含 talker/predictor GGUF）")
        if path:
            self.model_dir_var.set(path)

    def _browse_polyphone_dir(self):
        path = filedialog.askdirectory(title="选择多音字模型目录（含 g2pw.int8.onnx 等文件）")
        if path:
            self.polyphone_dir_var.set(path)

    def _browse_prosody_dir(self):
        path = filedialog.askdirectory(title="选择韵律模型目录（默认 models/prosody）")
        if path:
            self.prosody_dir_var.set(path)

    def _resolve_polyphone_dir(self) -> str:
        """多音字模型目录：配置为空/相对路径时按程序根（源码=项目根，打包=exe 目录）解析"""
        raw = (self.polyphone_dir_var.get().strip()
               or self.config.polyphone_dir.strip())
        if not raw:
            return str(app_paths.POLYPHONE_DIR)
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        return str(p)

    # ================= 多音字替换（独立按钮，不随配音自动执行） =================

    def _range_items(self) -> List[SubtitleItem]:
        """当前配音区间内的字幕（起始/结束规则与 DubbingService 保持一致）"""
        ordered = sorted(self.subtitle_items, key=lambda x: x.index)
        if not ordered:
            return []
        start = self._parse_int(self.start_var.get())
        end = self._parse_int(self.end_var.get())
        start = start if start > 0 else ordered[0].index
        end = end if end > 0 else ordered[-1].index
        return [x for x in ordered if start <= x.index <= end]

    def _run_polyphone_replace(self, then_dub: bool = False) -> None:
        """「多音字替换」按钮：只生成替换结果并刷新字幕列表，不触发配音"""
        if self.busy or self.poly_busy:
            return
        if not self.srt_path or not Path(self.srt_path).exists():
            messagebox.showwarning("提示", "请先打开字幕文件。", parent=self.root)
            return
        rng = self._range_items()
        if not rng:
            messagebox.showwarning("提示", "当前区间内没有字幕。", parent=self.root)
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        poly_dir = self._resolve_polyphone_dir()
        replacement = self.replacement
        indexes = [it.index for it in rng]
        texts = [replacement.replace(it.text) if it.text else "" for it in rng]

        self._poly_then_dub = then_dub
        self._set_poly_busy(True)
        self._log(f"开始多音字替换：区间 {indexes[0]}-{indexes[-1]}，共 {len(indexes)} 条…")

        def worker():
            try:
                t0 = time.perf_counter()
                corrector = PolyphoneCorrector(poly_dir)
                results = corrector.correct(texts)
                elapsed = time.perf_counter() - t0
                self._ui_queue.put(("poly_done", (indexes, results, elapsed)))
            except Exception as e:
                self._ui_queue.put(("poly_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_poly_results(self, indexes: List[int],
                            results: List[SentenceCorrection], elapsed: float) -> None:
        current = {it.index: it for it in self.subtitle_items}
        n_changes = n_sent = n_low = skipped = 0
        for idx, res in zip(indexes, results):
            it = current.get(idx)
            if it is None or self.replacement.replace(it.text) != res.original:
                skipped += 1   # 替换期间字幕被改动/删除，结果作废
                continue
            self.poly_results[idx] = res
            n_changes += len(res.changes)
            n_low += len(res.low_conf)
            if res.changes:
                n_sent += 1
            line = format_change_log(idx, res)
            if line:
                self._log(line)
        self._set_poly_busy(False)
        self._refresh_sub_tree()
        self._log(f"多音字替换完成：{n_sent} 句共替换 {n_changes} 处，"
                  f"低置信度未改 {n_low} 处（耗时 {elapsed:.1f}s）。")
        if skipped:
            self._log(f"多音字替换：{skipped} 条字幕在替换期间被修改，结果已忽略。")
        if self._poly_then_dub:
            self._poly_then_dub = False
            self._dub()

    # ================= 配音 / 合成 =================

    def _dub(self):
        if self.busy:
            return
        if not self.srt_path or not Path(self.srt_path).exists():
            self._log("请先打开字幕文件。")
            return
        # 未配音完成时自动从第一个未配音字幕开始
        self._auto_set_start_index()
        self._read_ui_to_config()
        app_config.save(self.config)
        if not self.subtitle_items:
            self._log("字幕为空。")
            return

        # 配音前检查：当前区间未做多音字替换时弹窗询问是否先替换；
        # 已替换过（每条都有结果）则不再提示
        rng = self._range_items()
        missing = [it for it in rng if it.index not in self.poly_results]
        if missing:
            ans = messagebox.askyesnocancel(
                "多音字替换",
                f"当前区间还有 {len(missing)} 条字幕未进行多音字替换。\n\n"
                "是：先执行多音字替换，再开始配音\n"
                "否：不替换直接配音\n"
                "取消：返回",
                parent=self.root)
            if ans is None:
                return
            if ans:
                self._run_polyphone_replace(then_dub=True)
                return

        autoplay = bool(self.autoplay_var.get())
        self.player.set_enabled(autoplay)
        self.player.clear_queue()

        self.cancel_event = threading.Event()
        self._set_busy(True)
        self.rtf_var.set("RTF --")
        if not engine_bridge.is_loaded():
            # 配音会在后台自动加载模型；先把界面状态切到加载中，加载完成后轮询会同步为已加载
            self.model_state_var.set("模型 加载中…")
            self.model_state_label.configure(foreground="#d97706")
            self.load_btn.configure(state=DISABLED)

        svc = DubbingService()
        svc.on_log = lambda msg: self._ui_queue.put(("log", msg))
        svc.on_progress = lambda p: self._ui_queue.put(("progress", p))
        svc.on_error = lambda p: self._ui_queue.put(("error", p))

        items_snapshot = list(self.subtitle_items)
        srt = self.srt_path
        cfg = self.config
        replacement = self.replacement
        # 始终传入 player：播放器内部按 enabled 决定是否播放，
        # 这样配音中途切换「自动播放」开关也能立即生效。
        player = self.player
        cancel = self.cancel_event
        model_dir = self._resolve_model_dir(cfg.model_dir)
        # 已由「多音字替换」按钮算好的结果（未替换的条目 service 只套手动词典）
        poly_results_snapshot = dict(self.poly_results)

        def worker():
            try:
                svc.run(srt, items_snapshot, cfg, replacement,
                        player=player, cancel_event=cancel,
                        model_dir=model_dir,
                        polyphone_results=poly_results_snapshot)
                self._ui_queue.put(("dub_done", None))
            except InterruptedError:
                self._ui_queue.put(("log", "配音已停止。"))
                self._ui_queue.put(("dub_done", None))
            except Exception as e:
                self._ui_queue.put(("log", f"配音异常：{e}"))
                self._ui_queue.put(("dub_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _stop(self):
        if self.cancel_event:
            self.cancel_event.set()
        self.player.stop_playback()

    def _merge(self):
        if self.busy:
            return
        if not self.srt_path:
            self._log("请先打开字幕文件。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        record = self.record or record_service.load(self.srt_path)
        if not record:
            self._log("没有可合成的记录，请先配音或导入记录。")
            return

        self.cancel_event = threading.Event()
        self._set_busy(True)
        self.rtf_var.set("RTF --")
        cfg = self.config
        srt = self.srt_path
        items_snapshot = list(self.subtitle_items)
        cancel = self.cancel_event

        def worker():
            try:
                output, mapping, count = audio_merger.merge(
                    srt, items_snapshot, record,
                    ffmpeg_path=cfg.ffmpeg_path,
                    silence_ms=cfg.silence_ms,
                    gap_mode=cfg.gap_mode,
                    log=lambda msg: self._ui_queue.put(("log", msg)),
                )
                self._ui_queue.put(("log", f"合成完成：{output}（{count} 段）"))
                self._ui_queue.put(("log", f"时间轴映射表：{mapping}"))
                self._ui_queue.put(("merge_done", (output, mapping)))
            except InterruptedError:
                self._ui_queue.put(("log", "合成已停止。"))
                self._ui_queue.put(("merge_done", None))
            except Exception as e:
                self._ui_queue.put(("log", f"合成失败：{e}"))
                self._ui_queue.put(("merge_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _import_rec(self):
        path = filedialog.askopenfilename(
            title="选择 .rec 记录文件",
            filetypes=[("记录文件", "*.rec"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            self.record = record_service.import_file(path)
            for item in self.subtitle_items:
                p = self.record.get(item.index)
                item.done = bool(p) and Path(p).exists()
                if item.done:
                    item.audio_path = p
            self._refresh_sub_tree()
            self._auto_set_start_index()
            self._log(f"已导入记录：{path}（{len(self.record)} 条）")
        except Exception as e:
            self._log(f"导入记录失败：{e}")

    def _open_output(self):
        app_paths.ensure_dirs()
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", str(app_paths.OUTPUT_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(app_paths.OUTPUT_DIR)])

    def _on_autoplay_toggle(self):
        enabled = bool(self.autoplay_var.get())
        self.player.set_enabled(enabled)
        if enabled:
            self._log("已开启自动播放：配音完成的音频将逐条入队，播完一条再切下一条。")
        else:
            self._log("已关闭自动播放并停止当前播放。")
        self._save_config_quiet()

    # ================= 字幕生成 =================

    def _gen_extract_roles(self):
        text = self.gen_input.get("1.0", END)
        names = extract_line_start_names(text)
        self.gen_roles.delete("1.0", END)
        self.gen_roles.insert("1.0", "\n".join(names))
        self._log(f"自动提取到 {len(names)} 个角色：{', '.join(names)}")

    def _gen_subs(self) -> bool:
        try:
            char_dur = float(self.gen_char_var.get())
            if char_dur <= 0:
                raise ValueError("每字耗时必须大于 0")
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return False
        text = self.gen_input.get("1.0", END).strip()
        if not text:
            messagebox.showwarning("提示", "请先输入长文本")
            return False

        # 敏感词检测（移植自 srt-helper）：命中时提示，取消则中止生成与保存
        hits = find_sensitive_words(text)
        if hits:
            shown = "、".join(f"【{w}】" for w in hits)
            ok = messagebox.askokcancel(
                "敏感词提示",
                f"检测到敏感词：{shown}\n\n"
                "确定 = 仍然生成并允许保存\n"
                "取消 = 中止本次操作，请先修改文本",
                parent=self.root)
            if not ok:
                self._log(f"已中止字幕生成：文本含敏感词 {shown}")
                return False
            self._log(f"已确认忽略敏感词：{shown}")

        roles = [r.strip() for r in self.gen_roles.get("1.0", END).splitlines() if r.strip()]
        default_role = self.gen_default_var.get().strip() or None

        try:
            merge_threshold = max(0, self._parse_int(self.merge_var.get()))
            gen = SubtitleGenerator(char_duration_sec=char_dur,
                                    merge_threshold=merge_threshold)
            result = gen.generate(text, roles, default_role=default_role)
        except Exception as e:
            messagebox.showerror("错误", f"生成失败：{e}")
            return False

        self.gen_output.delete("1.0", END)
        self.gen_output.insert("1.0", result.srt_text)
        self._gen_result = result
        self._log(f"字幕生成完成：{result.item_count} 条，总时长 {result.total_duration:.1f}s，"
                  f"角色 {', '.join(result.roles) if result.roles else '无'}")
        return True

    def _gen_save_srt(self):
        if not self._gen_subs():
            return
        result = self._gen_result
        path = filedialog.asksaveasfilename(
            title="保存 SRT 字幕",
            defaultextension=".srt",
            initialfile="generated.srt",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(result.srt_text)
            self._log(f"字幕已保存：{path}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败：{e}")

    def _gen_save_and_load(self):
        if not self._gen_subs():
            return
        result = self._gen_result
        path = filedialog.asksaveasfilename(
            title="保存并加载字幕",
            defaultextension=".srt",
            initialfile="generated.srt",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(result.srt_text)
            self._log(f"字幕已保存：{path}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败：{e}")
            return
        self._load_srt(path)
        try:
            self.nb.select(0)
        except Exception:
            pass
        self._log(f"已把生成的字幕加载到配音工作区：{path}")

    # ================= 字典维护 =================

    def _refresh_dict_tree(self):
        self.dict_tree.delete(*self.dict_tree.get_children())
        for k, v in self.replacement._dict.items():
            self.dict_tree.insert("", END, values=(k, v, "手动"))

    def _on_dict_double(self, event):
        region = self.dict_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.dict_tree.identify_column(event.x)
        if col not in ("#1", "#2"):
            return
        iid = self.dict_tree.identify_row(event.y)
        if not iid:
            return
        bbox = self.dict_tree.bbox(iid, col)
        if not bbox:
            return
        x, y, w, h = bbox
        values = self.dict_tree.item(iid, "values")
        old = values[0] if col == "#1" else values[1]
        entry = tb.Entry(self.dict_tree, bootstyle="light")
        entry.place(in_=self.dict_tree, x=x, y=y, width=w, height=h)
        entry.insert(0, old)
        entry.focus_set()

        def commit(_=None):
            new = entry.get().strip()
            entry.destroy()
            if not new:
                return
            key, val = values[0], values[1]
            if col == "#1":
                self.replacement._dict.pop(key, None)
                self.replacement._dict[new] = val
            else:
                self.replacement._dict[key] = new
            self._clear_poly_results(log=True)
            self._refresh_dict_tree()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)

    def _dict_add(self):
        win = tb.Toplevel(title="添加替换规则")
        win.transient(self.root)
        win.resizable(False, False)
        _center_over(win, self.root, 360, 150)
        tb.Label(win, text="原词").grid(row=0, column=0, sticky="w", padx=14, pady=(14, 4))
        frm = tb.Entry(win, bootstyle="light")
        frm.grid(row=0, column=1, sticky="ew", padx=14, pady=(14, 4))
        tb.Label(win, text="替换为").grid(row=1, column=0, sticky="w", padx=14, pady=4)
        to = tb.Entry(win, bootstyle="light")
        to.grid(row=1, column=1, sticky="ew", padx=14, pady=4)
        win.columnconfigure(1, weight=1)

        def confirm():
            k, v = frm.get().strip(), to.get().strip()
            if not k:
                messagebox.showwarning("提示", "原词不能为空", parent=win)
                return
            self.replacement._dict[k] = v
            self._clear_poly_results(log=True)
            self._refresh_dict_tree()
            win.destroy()

        tb.Button(win, text="确定", bootstyle="success", command=confirm).grid(
            row=2, column=1, sticky="e", padx=14, pady=(6, 10))
        frm.focus_set()
        win.grab_set()

    def _dict_remove(self):
        sel = self.dict_tree.selection()
        if not sel:
            return
        for iid in sel:
            values = self.dict_tree.item(iid, "values")
            if values:
                self.replacement._dict.pop(values[0], None)
        self._clear_poly_results(log=True)
        self._refresh_dict_tree()

    def _dict_save(self):
        try:
            lines = [f"{k},{v}" for k, v in self.replacement._dict.items()]
            app_paths.DICT_FILE.write_text("\n".join(lines), encoding="utf-8")
            self._log(f"字典已保存：{len(lines)} 条规则 → {app_paths.DICT_FILE}")
        except Exception as e:
            messagebox.showerror("错误", f"保存字典失败：{e}")

    def _dict_reload(self):
        self.replacement = WordReplacement.load()
        self._clear_poly_results(log=True)
        self._refresh_dict_tree()
        self._log("字典已重新加载。")

    # ================= 视频合成 =================

    def _open_video_srt(self):
        path = filedialog.askopenfilename(
            title="选择视频用 SRT 字幕",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        if path:
            self._load_video_srt(path)

    def _load_video_srt(self, path: str, auto: bool = False, quiet: bool = False):
        try:
            items = parse_srt(path)
        except Exception as e:
            self._log(f"视频字幕解析失败：{e}")
            return
        roles = get_roles(items)
        new_rows: Dict[str, CharacterVideoSetting] = {}
        for role in roles:
            saved = self.config.character_videos.get(role)
            if saved is not None:
                new_rows[role] = CharacterVideoSetting(enabled=saved.enabled,
                                                       video_path=saved.video_path)
            else:
                new_rows[role] = CharacterVideoSetting(
                    enabled=True, video_path=self._guess_video_for_role(role, path))
        self.video_srt_path = path
        self.video_items = items
        self.video_srt_var.set(path)
        self.video_rows = new_rows
        self._refresh_video_tree()
        if not quiet:
            self._log(f"视频字幕已加载：{path}（{len(items)} 条，角色 {len(roles)} 个）")

    def _guess_video_for_role(self, role: str, srt_path: str) -> str:
        try:
            folder = Path(srt_path).parent
            for f in folder.iterdir():
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS and role and role in f.stem:
                    return str(f)
        except Exception:
            pass
        return ""

    def _refresh_video_tree(self):
        self.video_tree.delete(*self.video_tree.get_children())
        for role, setting in self.video_rows.items():
            self.video_tree.insert("", END, iid=role,
                                   values=("✓" if setting.enabled else "✗",
                                           role, setting.video_path))

    def _on_video_click(self, event):
        if self.video_tree.identify("region", event.x, event.y) != "cell":
            return None
        if self.video_tree.identify_column(event.x) != "#1":
            return None
        iid = self.video_tree.identify_row(event.y)
        if not iid:
            return None
        setting = self.video_rows.get(iid)
        if setting is None:
            return None
        setting.enabled = not setting.enabled
        self._refresh_video_tree()
        self._save_config_quiet()
        return "break"

    def _on_video_double(self, event):
        if self.video_tree.identify("region", event.x, event.y) != "cell":
            return
        if self.video_tree.identify_column(event.x) == "#1":
            return
        iid = self.video_tree.identify_row(event.y)
        if iid:
            self.video_tree.selection_set(iid)
            self._video_choose_file()

    def _video_choose_file(self):
        sel = self.video_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选择一个角色。")
            return
        role = sel[0]
        setting = self.video_rows.get(role)
        if setting is None:
            return
        path = filedialog.askopenfilename(
            title=f"为角色「{role}」选择关联视频",
            filetypes=[("视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m4v"),
                       ("所有文件", "*.*")])
        if path:
            setting.video_path = path
            self._refresh_video_tree()
            self._save_config_quiet()
            self.video_tree.selection_set(role)

    def _video_clear(self):
        sel = self.video_tree.selection()
        if not sel:
            return
        for role in sel:
            setting = self.video_rows.get(role)
            if setting is not None:
                setting.video_path = ""
        self._refresh_video_tree()
        self._save_config_quiet()

    def _video_auto_match(self):
        folder = filedialog.askdirectory(title="选择存放角色视频的目录（文件名含角色名即匹配）")
        if not folder:
            return
        try:
            files = [f for f in Path(folder).iterdir()
                     if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
        except Exception as e:
            messagebox.showerror("错误", f"读取目录失败：{e}")
            return
        matched = 0
        for role, setting in self.video_rows.items():
            if not role:
                continue
            hit = None
            for f in files:
                if role.lower() in f.stem.lower():
                    hit = f
                    break
            if hit is not None:
                setting.video_path = str(hit)
                matched += 1
        self._refresh_video_tree()
        self._save_config_quiet()
        self._log(f"目录匹配完成：{matched} 个角色关联了视频。")

    def _video_add_role(self):
        name = simpledialog.askstring("添加角色", "角色名：", parent=self.root)
        if not name:
            return
        name = name.strip()
        if not name:
            return
        if name not in self.video_rows:
            self.video_rows[name] = CharacterVideoSetting(enabled=True, video_path="")
        self._refresh_video_tree()
        self._save_config_quiet()

    def _video_segment(self):
        if self.video_busy:
            return
        if not self.video_srt_path or not Path(self.video_srt_path).exists():
            messagebox.showwarning("提示", "请先为视频合成选择字幕文件。")
            return
        if not self.video_items:
            self._load_video_srt(self.video_srt_path, quiet=True)
        self._read_ui_to_config()
        app_config.save(self.config)

        start = self._parse_int(self.video_start_var.get())
        end = self._parse_int(self.video_end_var.get())
        rows_snapshot = {k: CharacterVideoSetting(v.enabled, v.video_path)
                         for k, v in self.video_rows.items()}
        items_snapshot = list(self.video_items)
        srt = self.video_srt_path
        ffmpeg = self.config.ffmpeg_path
        cancel = threading.Event()
        self.video_cancel_event = cancel
        self._set_video_busy(True)
        self.video_status_var.set("视频分段合成中…")

        def worker():
            try:
                recs = video_merger.synthesize_segments(
                    srt, items_snapshot, rows_snapshot, start, end, ffmpeg,
                    log=lambda m: self._ui_queue.put(("log", m)),
                    cancel_event=cancel,
                    on_progress=lambda cur, total, msg: self._ui_queue.put(
                        ("vprogress", (cur, total, msg))),
                )
                self._ui_queue.put(("video_seg_done", len(recs)))
            except InterruptedError:
                self._ui_queue.put(("log", "视频合成已停止。"))
                self._ui_queue.put(("video_seg_done", 0))
            except Exception as e:
                self._ui_queue.put(("log", f"视频分段合成失败：{e}"))
                self._ui_queue.put(("video_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _video_stop(self):
        """仅停止视频合成，不影响配音。"""
        if self.video_cancel_event:
            self.video_cancel_event.set()
        video_merger.cancel_active()
        self.video_status_var.set("正在停止…")

    def _video_merge(self):
        if self.video_busy:
            return
        if not self.video_srt_path:
            messagebox.showwarning("提示", "请先为视频合成选择字幕文件。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        srt = self.video_srt_path
        ffmpeg = self.config.ffmpeg_path
        self.video_cancel_event = threading.Event()
        self._set_video_busy(True)
        self.video_status_var.set("合并视频中…")

        def worker():
            try:
                out = video_merger.merge_all(
                    srt, ffmpeg,
                    log=lambda m: self._ui_queue.put(("log", m)))
                self._ui_queue.put(("video_merged", out))
            except Exception as e:
                self._ui_queue.put(("log", f"合并视频失败：{e}"))
                self._ui_queue.put(("video_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # ================= 状态 / busy / 日志 / 队列 =================

    def _update_action_buttons(self):
        busy = self.busy or self.poly_busy
        state = DISABLED if busy else NORMAL
        self.dub_btn.configure(state=state)
        self.merge_btn.configure(state=state)
        self.poly_btn.configure(state=state)
        self.stop_btn.configure(state=NORMAL if self.busy else DISABLED)

    def _set_busy(self, busy: bool):
        """仅控制配音/音频合成按钮，不影响视频合成。"""
        self.busy = busy
        self.progress["value"] = 0
        self.status_var.set("运行中…" if busy else "就绪")
        self._update_action_buttons()

    def _set_poly_busy(self, busy: bool):
        self.poly_busy = busy
        if busy:
            self.status_var.set("多音字替换中…")
        elif not self.busy:
            self.status_var.set("就绪")
        self._update_action_buttons()

    def _set_video_busy(self, busy: bool):
        """仅控制视频合成按钮，不影响配音。"""
        self.video_busy = busy
        state = DISABLED if busy else NORMAL
        self.vseg_btn.configure(state=state)
        self.vmerge_btn.configure(state=state)
        self.vstop_btn.configure(state=NORMAL if busy else DISABLED)
        if not busy:
            self.video_status_var.set("就绪")

    def _log(self, msg: str):
        self._ui_queue.put(("log", msg))

    def _root_after_loop(self):
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "poly_done":
                    indexes, results, elapsed = payload
                    self._apply_poly_results(indexes, results, elapsed)
                elif kind == "poly_failed":
                    self._set_poly_busy(False)
                    self._poly_then_dub = False
                    self._log(f"多音字替换失败：{payload}")
                    messagebox.showerror("多音字替换失败", str(payload), parent=self.root)
                elif kind == "prosody_rows":
                    token, batch = payload
                    self._apply_prosody_rows(token, batch)
                elif kind == "progress":
                    p: DubProgress = payload
                    self.progress.configure(maximum=max(1, p.total), value=p.current)
                    self.status_var.set(p.message)
                    if getattr(p, "rtf", 0) > 0:
                        self.rtf_var.set(f"RTF {p.rtf:.3f}")
                    self._sync_model_state()
                elif kind == "error":
                    messagebox.showwarning("配音异常", payload.message)
                elif kind == "model_loaded":
                    self._sync_model_state(force=True)
                    self._log("模型加载完成，引擎就绪。")
                elif kind == "model_load_failed":
                    self._sync_model_state(force=True)
                    self._log(f"模型加载失败：{payload}")
                    messagebox.showerror("加载失败", f"模型加载失败：{payload}")
                elif kind == "dub_done":
                    self._set_busy(False)
                    self._sync_model_state(force=True)
                    self.record = record_service.load(self.srt_path)
                    for item in self.subtitle_items:
                        p = self.record.get(item.index)
                        item.done = bool(p) and Path(p).exists()
                        if item.done:
                            item.audio_path = p
                    self._refresh_sub_tree()
                    self._auto_set_start_index()
                    self._save_config_quiet()
                    self._log(f"配音流程结束，当前记录 {len(self.record)} 条。"
                              f"点击『合成音频』可合并为长音频。")
                elif kind == "merge_done":
                    self._set_busy(False)
                    if payload:
                        output, mapping = payload
                        self._load_rule_srt_after_merge()
                        messagebox.showinfo("完成",
                                            f"合成完成：\n{output}\n\n时间轴映射表：\n{mapping}")
                elif kind == "vprogress":
                    cur, total, msg = payload
                    self.video_status_var.set(f"{msg}（{cur}/{total}）")
                elif kind == "video_seg_done":
                    self._set_video_busy(False)
                    if payload:
                        self.video_status_var.set(f"分段合成完成（{payload} 段）")
                        self._log(f"视频分段合成完成：{payload} 段。点击『合并视频』生成完整视频。")
                    else:
                        self.video_status_var.set("已停止")
                elif kind == "video_merged":
                    self._set_video_busy(False)
                    self.video_status_var.set("合并完成")
                    messagebox.showinfo("完成", f"视频合成完成：\n{payload}")
                elif kind == "video_failed":
                    self._set_video_busy(False)
                    self.video_status_var.set("失败")
                    messagebox.showerror("失败", str(payload))
        except queue.Empty:
            pass
        except Exception:
            pass
        # 轮询引擎状态，确保配音自动加载后按钮/标签及时更新
        try:
            self._sync_model_state()
        except Exception:
            pass
        try:
            cur, pending, played = self.player.queue_status()
            if cur:
                self.play_queue_var.set(f"▶ 播放 {cur}（待播 {pending}）")
            elif pending:
                self.play_queue_var.set(f"播放队列：待播 {pending}")
            elif played:
                self.play_queue_var.set(f"播放完成 {played} 条")
            else:
                self.play_queue_var.set("")
        except Exception:
            pass
        self.root.after(80, self._root_after_loop)

    def _load_rule_srt_after_merge(self):
        """音频合成完成后，把合成结果的 rule 字幕加载到视频合成页签。"""
        try:
            rule = app_paths.rule_srt_for(self.srt_path)
            if rule.exists():
                self._load_video_srt(str(rule))
                self._log(f"已自动加载合成结果字幕到视频合成：{rule}")
            else:
                self._log(f"未找到合成结果字幕：{rule}")
        except Exception as e:
            self._log(f"加载 rule 字幕失败：{e}")

    def _append_log(self, msg: str):
        self.log_text.configure(state=NORMAL)
        self.log_text.insert(END, f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        line_count = int(self.log_text.index('end-1c').split('.')[0])
        if line_count > 800:
            self.log_text.delete("1.0", f"{line_count - 500}.0")
            self.log_text.insert(END, f"[{time.strftime('%H:%M:%S')}] （日志已截断）\n")
        self.log_text.see(END)
        self.log_text.configure(state=DISABLED)

    def _on_close(self):
        if self.cancel_event:
            self.cancel_event.set()
        if self.video_cancel_event:
            self.video_cancel_event.set()
        try:
            video_merger.cancel_active()
        except Exception:
            pass
        try:
            self._read_ui_to_config()
            app_config.save(self.config)
        except Exception:
            pass
        try:
            self.player.dispose()
        except Exception:
            pass
        try:
            engine_bridge.shutdown_engine()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    DubbingGUI()
