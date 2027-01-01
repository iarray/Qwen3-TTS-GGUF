"""
63-GUI-Dubbing.py - Qwen3-TTS 配音工作台（ttkbootstrap 桌面客户端）

功能：
  · 配音工作台：字幕加载、角色→参考音色映射、分段配音（本地引擎直调）、合成音频、RTF 显示
  · 字幕生成：长文本 → 多角色 SRT（移植自 srt-helper，含敏感词检测）
  · 视频合成：角色字幕视频合成（移植自 srt-video-merger）
  · 语音识别：音视频 → SRT / 文本（OpenAI 兼容接口 / faster-whisper / 本地 Qwen3-ASR）
  · 字典维护：dict.txt 词替换规则编辑
  · 设置子窗口：模型目录 / ffmpeg / 语言 / 区间 / 采样参数等

用法：
    .venv/Scripts/python 63-GUI-Dubbing.py
"""
from __future__ import annotations

import copy
import datetime
import multiprocessing
import os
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

from dubbing import (app_config, app_paths, asr_engine, audio_merger, engine_bridge,
                     prosody, record_service, video_ai_editor, video_merger,
                     video_render, video_vision_editor)
from dubbing.app_config import (AppConfig, CharacterVideoSetting, RefAudioItem,
                                RoleVoiceSetting)
from dubbing.dubbing_service import DubbingService, DubProgress
from dubbing.player import WavQueuePlayer
from dubbing.project import SrtProject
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
# 音频质量选项（显示标签 <-> 配置值）
_SEG_FMT_LABELS = {"wav": "WAV（无损）", "flac": "FLAC（无损压缩，约省一半）"}
_SEG_FMT_BY_LABEL = {v: k for k, v in _SEG_FMT_LABELS.items()}
_OUT_FMT_LABELS = {"wav": "WAV（无损）", "flac": "FLAC（无损压缩）",
                   "mp3": "MP3（有损，体积小）", "m4a": "M4A/AAC（有损）"}
_OUT_FMT_BY_LABEL = {v: k for k, v in _OUT_FMT_LABELS.items()}
# 视频水印对齐方式（显示标签 <-> 配置值）
_WM_ALIGN_LABELS = {"right": "右对齐", "center": "居中", "left": "左对齐"}
_WM_ALIGN_BY_LABEL = {v: k for k, v in _WM_ALIGN_LABELS.items()}
# AI 剪辑方式：自动（有音轨→语音识别 ASR，无音轨→视觉模型）/ 视觉模型 / 语音识别
_AI_MODE_LABELS = {"vision": "视觉模型（纯看画面，不检测音轨 · 默认）",
                   "auto": "自动（检测音轨：有音轨用语音识别，没有用视觉模型）",
                   "asr": "语音识别（ASR，需要音轨）",
                   "srt": "已有字幕 SRT（跳过语音识别，直接用角色标注）"}
_AI_MODE_BY_LABEL = {v: k for k, v in _AI_MODE_LABELS.items()}
# 语音识别引擎与语言（显示标签 <-> 配置值）
_ASR_ENGINE_LABELS = {
    "auto": "自动（英语→本地 Parakeet；其它→本地 Qwen3-ASR → HTTP 接口 → faster-whisper）",
    "parakeet": "本地 Parakeet TDT 0.6B v3（英语/欧洲语，准确率高于 Whisper turbo，无说话人分离）",
    "qwen_local": "本地 Qwen3-ASR-GGUF 项目（含说话人分离）",
    "http": "OpenAI 兼容接口（faster-whisper-server / whisper.cpp / 云端）",
    "faster_whisper": "本地 faster-whisper（需 pip install faster-whisper）",
}
_ASR_ENGINE_BY_LABEL = {v: k for k, v in _ASR_ENGINE_LABELS.items()}
_ASR_LANG_LABELS = {"auto": "自动检测", "zh": "中文 (zh)", "en": "英语 (en)",
                    "ja": "日语 (ja)", "ko": "韩语 (ko)", "yue": "粤语 (yue)"}
_ASR_LANG_BY_LABEL = {v: k for k, v in _ASR_LANG_LABELS.items()}



# ======================================================================
#  现代主题与基础控件（配色 / 按钮 / 圆角进度条 / 滚动容器）
# ======================================================================

FONT = "Microsoft YaHei UI"
MONO = "Consolas"
UI = {
    "bg": "#F3F5FA",            # 应用背景（浅灰蓝）
    "sidebar": "#0F172A",       # 侧栏深海军蓝
    "sidebar_hover": "#1E293B",
    "card": "#FFFFFF",          # 卡片底
    "border": "#E5E7EB",
    "border_soft": "#EEF2F7",
    "text": "#0F172A",
    "muted": "#64748B",
    "faint": "#94A3B8",
    "primary": "#4F46E5",       # 主色（靛蓝）
    "primary_hover": "#4338CA",
    "primary_soft": "#EEF2FF",
    "success": "#10B981",
    "success_soft": "#ECFDF5",
    "warning": "#F59E0B",
    "warning_soft": "#FFFBEB",
    "danger": "#EF4444",
    "danger_soft": "#FEF2F2",
    "info": "#0EA5E9",
    "info_soft": "#F0F9FF",
    "log_bg": "#0B1220",
    "log_fg": "#CBD5E1",
}


class AppButton(tk.Button):
    """扁平现代按钮：内置悬停/按下/禁用配色（支持 configure(state=...)）。"""

    PALETTE = {
        "primary": ("#4F46E5", "#FFFFFF", "#4338CA", "#3730A3"),
        "success": ("#10B981", "#FFFFFF", "#059669", "#047857"),
        "danger": ("#EF4444", "#FFFFFF", "#DC2626", "#B91C1C"),
        "soft": ("#EEF2FF", "#4338CA", "#E0E7FF", "#C7D2FE"),
        "ghost": ("#FFFFFF", "#475569", "#F1F5F9", "#E2E8F0"),
        "danger_soft": ("#FEF2F2", "#DC2626", "#FEE2E2", "#FECACA"),
        "success_soft": ("#ECFDF5", "#047857", "#D1FAE5", "#A7F3D0"),
        "warning_soft": ("#FFFBEB", "#B45309", "#FEF3C7", "#FDE68A"),
    }

    def __init__(self, parent, text="", command=None, kind="primary", size="md",
                 bg=None, **kw):
        pbg, fg, hov, act = self.PALETTE.get(kind, self.PALETTE["ghost"])
        if bg is not None:
            pbg = bg
        padx, pady, fs = {"sm": (10, 4, 9), "md": (14, 6, 10), "lg": (18, 9, 11)}.get(
            size, (14, 6, 10))
        bold = kind in ("primary", "success", "danger")
        kw.setdefault("font", (FONT, fs, "bold" if bold else "normal"))
        disabled = (str(kw.get("state", "")).lower() == "disabled")
        super().__init__(parent, text=text, command=command, bg=pbg, fg=fg,
                         activebackground=act, activeforeground=fg, relief="flat",
                         bd=0, highlightthickness=0, cursor="hand2",
                         padx=padx, pady=pady, disabledforeground="#94A3B8", **kw)
        self._bg, self._hov, self._act, self._fg = pbg, hov, act, fg
        self._disabled = False
        if disabled:
            self._disabled = True
            super().configure(bg="#E2E8F0", fg="#94A3B8")
        self.bind("<Enter>", self._on_enter, add="+")
        self.bind("<Leave>", self._on_leave, add="+")

    def configure(self, cnf=None, **kw):
        if isinstance(cnf, dict):
            kw = {**cnf, **kw}
            cnf = None
        if "state" in kw and kw["state"] is not None:
            self._disabled = (str(kw["state"]).lower() == "disabled")
            kw["bg"] = "#E2E8F0" if self._disabled else self._bg
            kw["fg"] = "#94A3B8" if self._disabled else self._fg
        return super().configure(cnf, **kw)

    config = configure

    def _on_enter(self, _e=None):
        if not self._disabled:
            try:
                super().configure(bg=self._hov)
            except Exception:
                pass

    def _on_leave(self, _e=None):
        if not self._disabled:
            try:
                super().configure(bg=self._bg)
            except Exception:
                pass


class ModernProgress(tk.Canvas):
    """细长圆角进度条（Canvas 绘制，支持按状态着色）。"""

    def __init__(self, parent, height=8, bg="#FFFFFF", track="#E2E8F0",
                 fill="#4F46E5", **kw):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0,
                         bd=0, **kw)
        self._h = height
        self._track = track
        self._fill = fill
        self._frac = 0.0
        self.bind("<Configure>", lambda _e: self._draw())

    def set(self, frac, color=None):
        if color:
            self._fill = color
        try:
            self._frac = max(0.0, min(1.0, float(frac)))
        except Exception:
            self._frac = 0.0
        self._draw()

    def _draw(self):
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height() or self._h
        if w <= 4 or h <= 1:
            return
        r = h / 2.0
        self.create_line(r, h / 2.0, w - r, h / 2.0, width=max(1, int(h)),
                         fill=self._track, capstyle="round")
        if self._frac > 0.001:
            x1 = r + (w - 2 * r) * self._frac
            x1 = min(w - r, max(r + 1, x1))
            self.create_line(r, h / 2.0, x1, h / 2.0, width=max(1, int(h)),
                             fill=self._fill, capstyle="round")


class ScrollFrame(tk.Frame):
    """带纵向滚动条的容器（内容放在 .body 中）。"""

    def __init__(self, parent, bg=None):
        bg = bg or UI["bg"]
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vsb = tb.Scrollbar(self, orient=VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side=LEFT, fill=BOTH, expand=True)
        self.vsb.pack(side=RIGHT, fill=Y)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
            self._win, width=e.width))
        self.canvas.bind("<Enter>", lambda _e: self.canvas.bind_all(
            "<MouseWheel>", self._on_wheel))
        self.canvas.bind("<Leave>", lambda _e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_wheel(self, event):
        try:
            if self.canvas.yview() == (0.0, 1.0):
                return
            self.canvas.yview_scroll(int(-event.delta / 120), "units")
        except Exception:
            pass


def ui_state_style(proj):
    """项目状态 -> (标签文字, 前景色, 背景色)，总览卡片与详情页共用。"""
    status = (proj.status or "").strip()
    if proj.busy:
        if "合成" in status:
            return ("合成中", UI["info"], UI["info_soft"])
        return ("配音中", UI["primary"], UI["primary_soft"])
    if proj.queued:
        return ("排队中", "#B45309", UI["warning_soft"])
    if proj.poly_busy:
        return ("多音字替换中", UI["info"], UI["info_soft"])
    if status in ("已停止",):
        return ("已停止", UI["muted"], "#F1F5F9")
    if status in ("失败", "多音字替换失败"):
        return (status, UI["danger"], UI["danger_soft"])
    if proj.items and proj.done_count() == len(proj.items):
        return ("已完成", UI["success"], UI["success_soft"])
    if proj.issue_count > 0:
        return ("待复查", "#B45309", UI["warning_soft"])
    return ("就绪", "#475569", "#F1F5F9")


class _ProjectAudioSink:
    """单个字幕文件的自动播放出口：播放时动态判断它当前是否为「自动播放目标」。

    注意：add_audio 是在配音工作线程里被调用的，绝不能在这里直接读 Tk 变量
    （autoplay_var.get() 等跨线程访问 Tk 会抛 “main thread is not in main loop”）。
    这里只把事件投递到界面队列，由主线程 _enqueue_autoplay 判定后再入播放队列。
    这样多文件同时配音 / 排队追加时，切换播放目标或目标文件正在运行，
    都不会出现「明明开了自动播放却没声音」的情况。
    """

    def __init__(self, app, key: str):
        self.app = app
        self.key = key

    def add_audio(self, path: str, index: Optional[int] = None,
                  duration_hint: float = 0.0) -> None:
        try:
            self.app._ui_queue.put(("auto_play", (
                self.key, str(path), index, float(duration_hint or 0.0))))
        except Exception:
            pass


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
    """全局设置：模型与引擎池 / 音频质量 / 运行 / 采样与音色自检 / 韵律断句 / 中英混读。
    字幕级配音项（语言、区间、默认角色、静音、留白、严格时长、最高提速、极短句合并、角色映射）
    已移到字幕详情页的「字幕设置」标签，按字幕文件独立保存。"""

    _VARS = ("model_dir_var", "polyphone_dir_var", "ffmpeg_var",
             "autoplay_var", "auto_merge_var", "pool_size_var", "max_tasks_var",
             "temp_var", "topk_var", "topp_var", "min_p_var", "sub_temp_var",
             "voice_check_var", "voice_threshold_var", "voice_retries_var",
             "talker_var", "seg_fmt_var", "out_fmt_var", "bitrate_var",
             "merge_var",
             "prosody_enabled_var", "prosody_dir_var",
             "mixed_lang_var", "mixed_min_var")
    _LIST_VARS = ("prosody_act_vars", "prosody_punct_vars", "prosody_pause_vars")

    def __init__(self, app):
        super().__init__(title="全局设置")
        self.app = app
        self.transient(app.root)
        self.resizable(False, False)
        win_h = min(920, max(540, self.winfo_screenheight() - 140))
        _center_over(self, app.root, 960, win_h)
        self.configure(bg=UI["bg"])
        self._snapshot = {n: getattr(app, n).get() for n in self._VARS}
        self._list_snapshot = {
            n: [v.get() for v in getattr(app, n)] for n in self._LIST_VARS}

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0,
                                 background=UI["bg"])
        vsb = tb.Scrollbar(self, orient=VERTICAL, command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vsb.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        body = tk.Frame(self._canvas, bg=UI["bg"])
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

        pad_body = tk.Frame(body, bg=UI["bg"])
        pad_body.pack(fill=X, padx=18, pady=(16, 6))
        pad_body.columnconfigure(0, weight=1)

        def section(row, title, desc=""):
            card = tk.Frame(pad_body, bg=UI["card"], highlightthickness=1,
                            highlightbackground=UI["border"])
            card.grid(row=row, column=0, sticky="ew", pady=(0, 12))
            tk.Label(card, text=title, bg=UI["card"], fg=UI["text"],
                     font=(FONT, 11, "bold")).pack(anchor="w", padx=16, pady=(12, 0))
            if desc:
                tk.Label(card, text=desc, bg=UI["card"], fg=UI["muted"], font=(FONT, 9),
                         justify="left", wraplength=860).pack(anchor="w", padx=16, pady=(2, 0))
            box = tk.Frame(card, bg=UI["card"])
            box.pack(fill=X, padx=16, pady=(8, 12))
            return box

        def hint(parent, text, row=None, col=0, span=6):
            lbl = tk.Label(parent, text=text, bg=UI["card"], fg=UI["muted"],
                           font=(FONT, 9), justify="left", wraplength=860)
            if row is None:
                lbl.pack(anchor="w", pady=(8, 0))
            else:
                lbl.grid(row=row, column=col, columnspan=span, sticky="w", pady=(6, 0))
            return lbl

        def lbl(parent, text):
            return tk.Label(parent, text=text, bg=UI["card"], fg=UI["text"],
                            font=(FONT, 10))

        # ---- 模型与引擎 ----
        base = section(0, "模型与引擎",
                       "并发引擎数 = 引擎池槽位数：每个槽位持有一份独立模型实例，可真正并行处理多个字幕文件。")
        base.columnconfigure(1, weight=1)
        lbl(base, "模型目录").grid(row=0, column=0, sticky="w", pady=5)
        tb.Entry(base, textvariable=app.model_dir_var, bootstyle="light").grid(
            row=0, column=1, sticky="ew", padx=(10, 8), pady=5)
        AppButton(base, "浏览…", kind="soft", size="sm",
                  command=self._on_browse_model_dir).grid(row=0, column=2, pady=5)
        lbl(base, "Talker 量化").grid(row=1, column=0, sticky="w", pady=5)
        self._talker_combo = tb.Combobox(
            base, textvariable=app.talker_var, width=30, state="readonly",
            bootstyle="light")
        self._talker_combo.grid(row=1, column=1, sticky="w", padx=(10, 8), pady=5)
        AppButton(base, "刷新", kind="ghost", size="sm",
                  command=self._refresh_talker_options).grid(row=1, column=2, pady=5)
        lbl(base, "并发引擎数").grid(row=2, column=0, sticky="w", pady=5)
        pool_row = tk.Frame(base, bg=UI["card"])
        pool_row.grid(row=2, column=1, columnspan=2, sticky="w", padx=(10, 0), pady=5)
        tb.Combobox(pool_row, textvariable=app.pool_size_var, width=4,
                    values=("1", "2", "3", "4"), state="readonly",
                    bootstyle="light").pack(side=LEFT)
        tk.Label(pool_row, text="  路（1 = 单实例顺序执行；2~4 = 多实例并行；"
                                "每路约多占一份显存，显存紧张请设 1）",
                 bg=UI["card"], fg=UI["muted"], font=(FONT, 9)).pack(side=LEFT)
        lbl(base, "多音字模型目录").grid(row=3, column=0, sticky="w", pady=5)
        tb.Entry(base, textvariable=app.polyphone_dir_var, bootstyle="light").grid(
            row=3, column=1, sticky="ew", padx=(10, 8), pady=5)
        AppButton(base, "浏览…", kind="soft", size="sm",
                  command=app._browse_polyphone_dir).grid(row=3, column=2, pady=5)
        lbl(base, "ffmpeg 路径").grid(row=4, column=0, sticky="w", pady=5)
        tb.Entry(base, textvariable=app.ffmpeg_var, bootstyle="light").grid(
            row=4, column=1, sticky="ew", padx=(10, 8), pady=5)
        AppButton(base, "浏览…", kind="soft", size="sm",
                  command=app._browse_ffmpeg).grid(row=4, column=2, pady=5)

        # ---- 运行 ----
        run = section(1, "运行")
        tb.Checkbutton(run, text="自动播放配音结果（多文件同时配音时只播放选中的那个文件）",
                       variable=app.autoplay_var, bootstyle="round-toggle").pack(
            anchor="w", pady=(2, 6))
        tb.Checkbutton(run, text="配音完成后自动合成音频（整段音频；有未完成条目时自动跳过）",
                       variable=app.auto_merge_var, bootstyle="round-toggle").pack(
            anchor="w", pady=(2, 6))
        task_row = tk.Frame(run, bg=UI["card"])
        task_row.pack(anchor="w", pady=(2, 2))
        tk.Label(task_row, text="同时最多进行任务数", bg=UI["card"], fg=UI["text"],
                 font=(FONT, 10)).pack(side=LEFT)
        tb.Combobox(task_row, textvariable=app.max_tasks_var, width=4,
                    values=("1", "2", "3", "4", "5", "6", "8"), state="readonly",
                    bootstyle="light").pack(side=LEFT, padx=(10, 8))
        tk.Label(task_row, text="个（字幕配音任务同时进行的上限；超出的任务显示『排队中』，"
                                "完成一个自动开始下一个。可随时追加字幕配音）",
                 bg=UI["card"], fg=UI["muted"], font=(FONT, 9)).pack(side=LEFT)

        # ---- 音频质量 ----
        aq = section(2, "音频质量（减小音频体积）")
        aq.columnconfigure(1, weight=1)
        lbl(aq, "分段缓存格式").grid(row=0, column=0, sticky="w", pady=5)
        tb.Combobox(aq, textvariable=app.seg_fmt_var,
                    values=list(_SEG_FMT_LABELS.values()), width=32,
                    state="readonly", bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(10, 0), pady=5)
        lbl(aq, "合成音频格式").grid(row=1, column=0, sticky="w", pady=5)
        tb.Combobox(aq, textvariable=app.out_fmt_var,
                    values=list(_OUT_FMT_LABELS.values()), width=32,
                    state="readonly", bootstyle="light").grid(
            row=1, column=1, sticky="w", padx=(10, 0), pady=5)
        lbl(aq, "有损码率").grid(row=2, column=0, sticky="w", pady=5)
        tb.Combobox(aq, textvariable=app.bitrate_var,
                    values=list(app_config.AUDIO_BITRATES), width=10,
                    state="readonly", bootstyle="light").grid(
            row=2, column=1, sticky="w", padx=(10, 0), pady=5)
        hint(aq, "分段缓存选 FLAC 为无损压缩（约省一半磁盘）；合成音频选 MP3 / M4A 可显著减小体积，"
                 "码率只对 MP3/M4A 生效；WAV / FLAC 为无损。改格式只影响之后生成的文件。", row=3)

        # ---- 采样参数与音色自检 ----
        samp = section(3, "采样参数与音色自检")
        for ci in range(6):
            samp.columnconfigure(ci, weight=0)
        lbl(samp, "Temperature").grid(row=0, column=0, sticky="w", pady=5)
        tb.Entry(samp, textvariable=app.temp_var, width=8, bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(8, 18), pady=5)
        lbl(samp, "Top_K").grid(row=0, column=2, sticky="w", pady=5)
        tb.Entry(samp, textvariable=app.topk_var, width=8, bootstyle="light").grid(
            row=0, column=3, sticky="w", padx=(8, 18), pady=5)
        lbl(samp, "Top_P").grid(row=0, column=4, sticky="w", pady=5)
        tb.Entry(samp, textvariable=app.topp_var, width=8, bootstyle="light").grid(
            row=0, column=5, sticky="w", padx=(8, 0), pady=5)
        lbl(samp, "Min_P").grid(row=1, column=0, sticky="w", pady=5)
        tb.Entry(samp, textvariable=app.min_p_var, width=8, bootstyle="light").grid(
            row=1, column=1, sticky="w", padx=(8, 18), pady=5)
        lbl(samp, "Sub_Temperature").grid(row=1, column=2, sticky="w", pady=5)
        tb.Entry(samp, textvariable=app.sub_temp_var, width=8, bootstyle="light").grid(
            row=1, column=3, sticky="w", padx=(8, 18), pady=5)
        AppButton(samp, "恢复默认", kind="ghost", size="sm",
                  command=self._reset_sampling_defaults).grid(
            row=1, column=4, columnspan=2, sticky="w", padx=(8, 0), pady=5)
        tb.Checkbutton(samp, text="音色离群自检", variable=app.voice_check_var,
                       bootstyle="round-toggle").grid(row=2, column=0, sticky="w", pady=(8, 4))
        lbl(samp, "相似度阈值").grid(row=2, column=1, sticky="e", padx=(8, 0), pady=(8, 4))
        tb.Entry(samp, textvariable=app.voice_threshold_var, width=6,
                 bootstyle="light").grid(row=2, column=2, sticky="w", padx=(8, 12), pady=(8, 4))
        lbl(samp, "最大重试").grid(row=2, column=3, sticky="w", pady=(8, 4))
        tb.Entry(samp, textvariable=app.voice_retries_var, width=6,
                 bootstyle="light").grid(row=2, column=4, sticky="w", padx=(8, 0), pady=(8, 4))
        hint(samp, "全局作用于所有配音；Min_P 过滤低概率采样噪声，Sub_Temperature 控制 Predictor 声学阶段稳定性；"
                   "Talker 量化或并发引擎数修改后，下次加载模型或开始配音时生效。\n"
                   "音色离群自检：每行配音后与角色锚点比对说话人相似度，低于阈值时逐步收紧采样并换种子重试，"
                   "取相似度最高的一版；建议阈值 0.965~0.97。", row=3, span=6)

        # ---- 字幕生成 / 韵律断句 / 中英混读 ----
        sp = section(4, "字幕生成 / 韵律断句 / 中英混读")
        sp.columnconfigure(1, weight=1)
        sp.columnconfigure(3, weight=1)
        lbl(sp, "短句合并阈值(含标点,0=关闭,默认0)").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(sp, textvariable=app.merge_var, width=6, bootstyle="light").grid(
            row=0, column=1, sticky="w", padx=(8, 0), pady=4)
        tb.Checkbutton(sp, text="中英混读分段合成", variable=app.mixed_lang_var,
                       bootstyle="round-toggle").grid(
            row=0, column=2, columnspan=2, sticky="w", pady=4)
        lbl(sp, "韵律断句").grid(row=1, column=0, sticky="w", pady=4)
        tb.Checkbutton(sp, text="启用（#1~#4）", variable=app.prosody_enabled_var,
                       bootstyle="round-toggle",
                       command=self._on_prosody_enabled_toggle).grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=4)
        lbl(sp, "英文字母数 >").grid(row=1, column=2, sticky="w", pady=4)
        tb.Entry(sp, textvariable=app.mixed_min_var, width=5, bootstyle="light").grid(
            row=1, column=3, sticky="w", padx=(8, 0), pady=4)
        lbl(sp, "韵律模型").grid(row=2, column=0, sticky="w", pady=4)
        backend_cb = tb.Combobox(
            sp, textvariable=app.prosody_backend_var,
            values=list(_PROSODY_BACKEND_LABELS.values()), width=24,
            state="readonly", bootstyle="light")
        backend_cb.bind("<<ComboboxSelected>>",
                        lambda _e: self._on_prosody_backend_change())
        backend_cb.grid(row=2, column=1, columnspan=3, sticky="w", padx=(8, 0), pady=4)
        lbl(sp, "韵律模型目录").grid(row=3, column=0, sticky="w", pady=4)
        tb.Entry(sp, textvariable=app.prosody_dir_var, bootstyle="light").grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=(8, 6), pady=4)
        AppButton(sp, "浏览…", kind="soft", size="sm",
                  command=app._browse_prosody_dir).grid(row=3, column=3, sticky="w", pady=4)
        for ci, text in enumerate(("级别", "动作", "标点", "段间静音 ms")):
            tk.Label(sp, text=text, bg=UI["card"], fg=UI["muted"],
                     font=(FONT, 9)).grid(row=4, column=ci, sticky="w", pady=(8, 0))
        for idx in range(4):
            r = 5 + idx
            lbl(sp, f"#{idx + 1}").grid(row=r, column=0, sticky="w", pady=2)
            tb.Combobox(sp, textvariable=app.prosody_act_vars[idx],
                        values=("不加标点", "加标点", "分段合成"), width=9,
                        state="readonly", bootstyle="light").grid(
                row=r, column=1, sticky="w", padx=(8, 0), pady=2)
            tb.Entry(sp, textvariable=app.prosody_punct_vars[idx], width=5,
                     bootstyle="light").grid(row=r, column=2, sticky="w", padx=(8, 0), pady=2)
            tb.Entry(sp, textvariable=app.prosody_pause_vars[idx], width=6,
                     bootstyle="light").grid(row=r, column=3, sticky="w", padx=(8, 0), pady=2)
        self._prosody_state_lbl = tk.Label(sp, text="当前韵律后端：检测中…", bg=UI["card"],
                                           fg=UI["muted"], font=(FONT, 9))
        self._prosody_state_lbl.grid(row=9, column=0, columnspan=2, sticky="w", pady=(8, 0))
        AppButton(sp, "试算断句…", kind="ghost", size="sm",
                  command=self._test_prosody).grid(row=9, column=2, sticky="w", pady=(8, 0))
        AppButton(sp, "双模型对比…", kind="soft", size="sm",
                  command=self._compare_prosody).grid(row=9, column=3, sticky="w", pady=(8, 0))
        hint(sp, "韵律模型目录留空用 models/prosody。ERNIE 需 rhy.int8.onnx + vocab.txt；"
                 "SpanPSP 需 spanpsp.int8.onnx + spanpsp_vocab.txt；缺失时自动回退规则版。"
                 "「双模型对比」可并排查看两者在同一句上的断句差异；中英混读英文片段失败自动回退中文。",
             row=10, span=4)

        # ---- 按钮 ----
        bar = tk.Frame(self, bg=UI["bg"])
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=18, pady=(4, 14))
        AppButton(bar, "保存设置", kind="primary", command=self._save).pack(side=RIGHT)
        AppButton(bar, "取消", kind="ghost", command=self._cancel).pack(
            side=RIGHT, padx=(0, 8))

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
        """恢复采样参数与音色自检默认值（仅这两块，不动其他设置）"""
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
            target = getattr(self, "_last_prosody_model", None) or _PROSODY_BACKEND_LABELS["ernie"]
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
                text=f"当前韵律后端：检测失败（{e}）", foreground=UI["danger"])
            return
        if kind == "off":
            self._prosody_state_lbl.configure(
                text="当前韵律后端：已关闭（配音时不做韵律断句）", foreground=UI["faint"])
        elif kind in ("ernie", "spanpsp"):
            self._prosody_state_lbl.configure(
                text=f"当前韵律后端：✓ {label}，已生效", foreground="#047857")
        else:
            self._prosody_state_lbl.configure(
                text=f"当前韵律后端：{label}，使用标点+分词规则断句", foreground="#B45309")

    def _test_prosody(self):
        """试算断句：显示带 [#1]~[#4] 边界标注的文本与最终分段/标点结果"""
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
        self.app._sync_model_state(force=True)
        self.app._on_settings_saved()
        self.app._log("全局设置已保存。")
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
    @property
    def p(self) -> Optional[SrtProject]:
        """当前激活的字幕项目（无打开文件时为 None）"""
        return self.projects.get(self.active_key)

    def __init__(self):
        # 启动时清理上次崩溃残留的解码子进程（避免继续占用显存）
        try:
            engine_bridge.cleanup_stale_workers()
        except Exception:
            pass
        self.root = tb.Window(title="Qwen3-TTS 配音工作台", themename="litera",
                              size=(1360, 900), minsize=(1180, 760))
        try:
            self.root.configure(bg=UI["bg"])
        except Exception:
            pass
        self.config: AppConfig = app_config.load()
        self.replacement: WordReplacement = WordReplacement.load()
        # 手动词典 / 多音字白名单快照：只有内容真正变化才清空多音字替换结果
        self._dict_snapshot = tuple(sorted(self.replacement._dict.items()))
        self._whitelist_snapshot = tuple(load_whitelist())
        self.ref_audios: List[RefAudioItem] = list(self.config.ref_audios)
        # ---- 字幕项目：每个 SRT 一份 SrtProject ----
        self.projects: Dict[str, SrtProject] = {}
        self.project_order: List[str] = []
        self.active_key: str = ""
        self._loading_project = False
        self._ui_ready = False
        self._closing = False
        self._after_id = None
        self._config_save_after = None
        self._current_page = "overview"
        # 总览卡片控件索引 {key: {...}} / 卡片顺序
        self._ov_rows: Dict[str, dict] = {}
        self._ov_order: List[str] = []
        self.ov_empty = None
        self._nav_btns: Dict[str, tk.Button] = {}
        self._pages: Dict[str, tk.Frame] = {}
        self._log_tab = "run"
        self._log_collapsed = False
        # 批量多音字替换（完成后再继续批量配音）
        self._batch_poly_pending = 0
        self._batch_poly_dub_keys: List[str] = []
        # 视频合成与配音完全独立：独立的 busy 标志与取消事件，互不锁按钮
        self.video_busy = False
        self.video_cancel_event: Optional[threading.Event] = None
        # 语音识别（独立页面）独立的 busy 状态与取消事件
        self.asr_busy = False
        self.asr_cancel_event: Optional[threading.Event] = None
        self.asr_last_result = None
        # 后台线程 -> UI 的消息队列
        self._ui_queue: "queue.Queue[tuple]" = queue.Queue()
        # 播放器日志也进运行日志（之前 on_log=None 导致播放失败完全静默）
        self.player = WavQueuePlayer(
            on_log=lambda msg: self._ui_queue.put(("log", str(msg))))
        # 配音任务调度：最多 max_concurrent_tasks 个任务同时运行，其余排队
        self._dub_running: List[str] = []
        self._dub_queue: List[str] = []
        # 异常日志每条记录对应的音频信息 {序号: {...}}，点击日志行可播放
        self._issue_entries: Dict[int, dict] = {}
        self._issue_seq = 0
        self._logo_img = None
        self._side_logo = None
        self._model_state_cache = None
        self.video_rows: Dict[str, CharacterVideoSetting] = {}
        self.video_items: List[SubtitleItem] = []
        self.video_srt_path: str = ""
        self.video_action_btns: List = []
        self._issue_total = 0

        self._init_vars()
        self._apply_icon()
        self._build_ui()
        self._refresh_default_combo()
        self._refresh_dict_tree()
        self._refresh_prosody_state()
        self._ui_ready = True
        self._show_page("overview")
        self._root_after_loop()
        self._sync_model_state(force=True)

        # 启动时恢复上次打开的字幕文件（支持多个）
        self._restore_open_projects()
        if not self.projects:
            self._log("请点击『打开字幕』选择 SRT 字幕文件（可一次选择多个）。")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if not os.environ.get("DUBBING_GUI_HEADLESS"):
            self.root.mainloop()

    # ================= 变量 / 图标 =================

    def _init_vars(self):
        c = self.config
        self.srt_path_var = tb.StringVar(value=c.last_srt_path)
        self.model_dir_var = tb.StringVar(value=c.model_dir)
        self.polyphone_dir_var = tb.StringVar(value=c.polyphone_dir)
        self.lang_var = tb.StringVar(value=c.text_lang)
        self.start_var = tb.StringVar(value=str(c.start_index))
        # 区分「用户手动设置开始序号」与「程序自动推进」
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
        self.auto_merge_var = tb.BooleanVar(
            value=bool(getattr(c, "auto_merge_after_dub", True)))
        self.pool_size_var = tb.StringVar(
            value=str(getattr(c, "engine_pool_size", 2) or 2))
        self.max_tasks_var = tb.StringVar(
            value=str(getattr(c, "max_concurrent_tasks", 2) or 2))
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
        # 音频质量（分段缓存格式 / 合成音频格式 / 有损码率）
        self.seg_fmt_var = tb.StringVar(value=_SEG_FMT_LABELS.get(
            getattr(c, "audio_segment_format", "wav"), _SEG_FMT_LABELS["wav"]))
        self.out_fmt_var = tb.StringVar(value=_OUT_FMT_LABELS.get(
            getattr(c, "audio_output_format", "wav"), _OUT_FMT_LABELS["wav"]))
        self.bitrate_var = tb.StringVar(value=getattr(c, "audio_output_bitrate", "192k"))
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
        # 视频成片后期：合成配音 / 烧录字幕（白字黑边）/ 右上角水印（支持多行、日期默认今天）
        self.video_use_audio_var = tb.BooleanVar(
            value=bool(getattr(c, "video_use_dubbing_audio", True)))
        self.video_burn_sub_var = tb.BooleanVar(
            value=bool(getattr(c, "video_burn_subtitles", True)))
        self.video_wm_var = tb.BooleanVar(
            value=bool(getattr(c, "video_watermark_enabled", True)))
        self.video_wm_date_chk_var = tb.BooleanVar(
            value=bool(getattr(c, "video_watermark_show_date", True)))
        self._wm_date_auto = datetime.date.today().strftime("%Y.%m.%d")
        _wm_date = (getattr(c, "video_watermark_date", "") or "").strip()
        # 配置里日期为空 = 跟随当天日期（每天自动更新）；用户改过则固定为自定义日期
        if not _wm_date:
            _wm_date = self._wm_date_auto
        self.video_wm_date_var = tb.StringVar(value=_wm_date)
        _wm_align = getattr(c, "video_watermark_align", "right") or "right"
        self.video_wm_align_var = tb.StringVar(
            value=_WM_ALIGN_LABELS.get(_wm_align, _WM_ALIGN_LABELS["right"]))
        self._wm_text_initial = str(getattr(
            c, "video_watermark_text", "视频仅供学习参考\n观点仅代表嘉宾\n不代表本人") or "")

        # 语音识别（独立页面；AI 剪辑的语音识别模式也复用这些设置）
        self.asr_file_var = tb.StringVar(value="")
        self.asr_out_var = tb.StringVar(value=str(app_paths.OUTPUT_DIR / "asr"))
        _aeng = str(getattr(c, "asr_engine", "auto") or "auto")
        self.asr_engine_var = tb.StringVar(
            value=_ASR_ENGINE_LABELS.get(_aeng, _ASR_ENGINE_LABELS["auto"]))
        self.asr_api_var = tb.StringVar(value=str(getattr(c, "asr_api", "") or
                                                  asr_engine.DEFAULT_ASR_API))
        self.asr_key_var = tb.StringVar(value=str(getattr(c, "asr_api_key", "") or ""))
        self.asr_model_var = tb.StringVar(value=str(getattr(c, "asr_model", "") or ""))
        _alang = str(getattr(c, "asr_language", "auto") or "auto")
        self.asr_lang_var = tb.StringVar(
            value=_ASR_LANG_LABELS.get(_alang, _ASR_LANG_LABELS["auto"]))
        self.asr_speakers_var = tb.StringVar(value=str(getattr(c, "asr_speakers", 0) or 0))
        self.asr_qwen_var = tb.StringVar(value=str(getattr(c, "asr_qwen_dir", "") or ""))
        self.asr_pk_var = tb.StringVar(value=str(getattr(c, "asr_parakeet_dir", "") or ""))
        self.asr_diar_var = tb.BooleanVar(value=bool(getattr(c, "asr_diarize", True)))
        self.asr_diar_dir_var = tb.StringVar(value=str(getattr(c, "asr_diar_model", "") or ""))
        self.asr_status_var = tb.StringVar(value="就绪")

        # 字幕级配音项：任何修改都写回当前字幕文件并防抖保存（_apply_project_to_ui 期间由
        # _loading_project 守卫忽略；此时界面控件尚未创建也没关系）
        for _v in (self.lang_var, self.end_var, self.silence_var, self.max_speed_var,
                   self.default_name_var, self.short_merge_chars_var,
                   self.original_gap_var, self.strict_var, self.short_merge_var):
            _v.trace_add("write", self._on_file_settings_changed)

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
        try:
            style = tb.Style()
            style.configure("Treeview", rowheight=30, font=(FONT, 10),
                            background=UI["card"], fieldbackground=UI["card"],
                            foreground=UI["text"], borderwidth=0)
            style.configure("Treeview.Heading", font=(FONT, 9, "bold"),
                            background="#F8FAFC", foreground="#475569",
                            relief="flat", padding=(8, 6))
            style.map("Treeview", background=[("selected", "#EEF2FF")],
                      foreground=[("selected", "#3730A3")])
            style.configure("TLabel", font=(FONT, 10))
            style.configure("TButton", font=(FONT, 10))
            style.configure("TNotebook", background=UI["bg"], borderwidth=0,
                            tabmargins=(4, 4, 4, 0))
            style.configure("TNotebook.Tab", font=(FONT, 10), padding=(16, 7))
            style.map("TNotebook.Tab", background=[("selected", UI["card"])],
                      foreground=[("selected", UI["primary"])])
        except Exception:
            pass

        self._build_sidebar()

        main = tk.Frame(self.root, bg=UI["bg"])
        main.pack(side=LEFT, fill=BOTH, expand=True)

        # 底部日志坞（运行日志 / 异常日志）
        self._build_log_dock(main)

        self.page_host = tk.Frame(main, bg=UI["bg"])
        self.page_host.pack(fill=BOTH, expand=True)
        self.page_host.rowconfigure(0, weight=1)
        self.page_host.columnconfigure(0, weight=1)

        self.overview_page = tk.Frame(self.page_host, bg=UI["bg"])
        self.detail_page = tk.Frame(self.page_host, bg=UI["bg"])
        self.gen_page = tk.Frame(self.page_host, bg=UI["bg"], padx=24, pady=18)
        self.video_page = tk.Frame(self.page_host, bg=UI["bg"], padx=24, pady=18)
        self.asr_page = tk.Frame(self.page_host, bg=UI["bg"], padx=24, pady=18)
        self.dict_page = tk.Frame(self.page_host, bg=UI["bg"], padx=24, pady=18)
        self._pages = {"overview": self.overview_page, "detail": self.detail_page,
                       "generate": self.gen_page, "video": self.video_page,
                       "asr": self.asr_page, "dict": self.dict_page}
        for frame in self._pages.values():
            frame.grid(row=0, column=0, sticky="nsew")

        self._build_overview_page(self.overview_page)
        self._build_detail_page(self.detail_page)

        gen_body = self._make_tool_page(self.gen_page, "字幕生成",
                                        "长文本 → 多角色 SRT（按标点拆条 · 含敏感词检测）")
        self._build_gen_tab(gen_body)
        video_body = self._make_tool_page(self.video_page, "视频合成",
                                          "角色字幕 → 切分计划 → 一次成片（不生成视频片段，按计划直接渲染）")
        self._build_video_tab(video_body)
        asr_body = self._make_tool_page(
            self.asr_page, "语音识别",
            "音视频 → SRT / TXT / JSON（引擎可选：OpenAI 兼容接口 / faster-whisper / 本地 Qwen3-ASR；AI 剪辑·语音识别模式也复用这里的设置）")
        self._build_asr_tab(asr_body)
        dict_body = self._make_tool_page(self.dict_page, "字典维护",
                                         "手动词典、多音字白名单与敏感词（送 TTS 前生效，字幕原文不变）")
        self._build_dict_tab(dict_body)

    def _make_tool_page(self, page, title, sub):
        head = tk.Frame(page, bg=UI["bg"])
        head.pack(fill=X, pady=(0, 14))
        tk.Label(head, text=title, bg=UI["bg"], fg=UI["text"],
                 font=(FONT, 18, "bold")).pack(anchor="w")
        tk.Label(head, text=sub, bg=UI["bg"], fg=UI["muted"],
                 font=(FONT, 10)).pack(anchor="w", pady=(2, 0))
        card = tk.Frame(page, bg=UI["card"], highlightthickness=1,
                        highlightbackground=UI["border"])
        card.pack(fill=BOTH, expand=True)
        holder = tk.Frame(card, bg=UI["card"])
        holder.pack(fill=BOTH, expand=True, padx=16, pady=14)
        return holder

    # ---------- 左侧导航栏 ----------

    def _build_sidebar(self):
        sb = tk.Frame(self.root, bg=UI["sidebar"], width=204)
        sb.pack(side=LEFT, fill=Y)
        sb.pack_propagate(False)
        brand = tk.Frame(sb, bg=UI["sidebar"])
        brand.pack(fill=X, padx=16, pady=(18, 22))
        try:
            logo = _asset_path("logo_64.png")
            if logo.exists():
                img = tk.PhotoImage(file=str(logo))
                try:
                    img = img.subsample(2, 2)
                except Exception:
                    pass
                self._side_logo = img
                tk.Label(brand, image=img, bg=UI["sidebar"]).pack(side=LEFT, padx=(0, 10))
        except Exception:
            pass
        btxt = tk.Frame(brand, bg=UI["sidebar"])
        btxt.pack(side=LEFT)
        tk.Label(btxt, text="Qwen3-TTS", bg=UI["sidebar"], fg="#FFFFFF",
                 font=(FONT, 12, "bold")).pack(anchor="w")
        tk.Label(btxt, text="配音工作台", bg=UI["sidebar"], fg="#94A3B8",
                 font=(FONT, 9)).pack(anchor="w")

        tk.Label(sb, text="工 作 区", bg=UI["sidebar"], fg="#64748B",
                 font=(FONT, 8, "bold")).pack(anchor="w", padx=20, pady=(0, 6))
        for key, label, icon in (("overview", "配音总览", "▦"), ("generate", "字幕生成", "✎"),
                                 ("video", "视频合成", "▶"), ("asr", "语音识别", "♪"),
                                 ("dict", "字典维护", "文")):
            btn = tk.Button(sb, text=f"  {icon}   {label}", anchor="w", bg=UI["sidebar"],
                            fg="#94A3B8", activebackground=UI["sidebar_hover"],
                            activeforeground="#FFFFFF", relief="flat", bd=0,
                            highlightthickness=0, cursor="hand2", font=(FONT, 10),
                            padx=12, pady=9, command=lambda k=key: self._show_page(k))
            btn.pack(fill=X, padx=10, pady=2)
            btn.bind("<Enter>", lambda _e, b=btn, k=key: self._nav_hover(b, k, True))
            btn.bind("<Leave>", lambda _e, b=btn, k=key: self._nav_hover(b, k, False))
            self._nav_btns[key] = btn

        bottom = tk.Frame(sb, bg=UI["sidebar"])
        bottom.pack(side=BOTTOM, fill=X, padx=12, pady=14)
        card = tk.Frame(bottom, bg="#1E293B")
        card.pack(fill=X, pady=(0, 10))
        tk.Label(card, text="引 擎 池", bg="#1E293B", fg="#94A3B8",
                 font=(FONT, 8, "bold")).pack(anchor="w", padx=12, pady=(10, 0))
        self.pool_state_var = tb.StringVar(value="0 / 2 槽位")
        self.pool_busy_var = tb.StringVar(value="运行 0 个任务")
        self.pool_model_var = tb.StringVar(value="")
        tk.Label(card, textvariable=self.pool_state_var, bg="#1E293B", fg="#FFFFFF",
                 font=(FONT, 11, "bold")).pack(anchor="w", padx=12, pady=(2, 0))
        tk.Label(card, textvariable=self.pool_busy_var, bg="#1E293B", fg="#A5B4FC",
                 font=(FONT, 9)).pack(anchor="w", padx=12)
        tk.Label(card, textvariable=self.pool_model_var, bg="#1E293B", fg="#64748B",
                 font=(FONT, 8), wraplength=158, justify="left").pack(
            anchor="w", padx=12, pady=(2, 8))
        brow = tk.Frame(card, bg="#1E293B")
        brow.pack(fill=X, padx=10, pady=(0, 10))
        self.load_btn = AppButton(brow, "加载模型", kind="soft", size="sm",
                                  command=self._load_model)
        self.load_btn.pack(side=LEFT, padx=(0, 4))
        self.unload_btn = AppButton(brow, "卸载", kind="soft", size="sm",
                                    command=self._unload_model, state=DISABLED)
        self.unload_btn.pack(side=LEFT)
        btn_set = tk.Button(bottom, text="  ⚙   全局设置", anchor="w", bg=UI["sidebar"],
                            fg="#CBD5E1", activebackground=UI["sidebar_hover"],
                            activeforeground="#FFFFFF", relief="flat", bd=0,
                            highlightthickness=0, cursor="hand2", font=(FONT, 10),
                            padx=10, pady=8, command=self._open_settings)
        btn_set.pack(fill=X)
        btn_set.bind("<Enter>", lambda _e: btn_set.configure(bg=UI["sidebar_hover"]))
        btn_set.bind("<Leave>", lambda _e: btn_set.configure(bg=UI["sidebar"]))

    def _active_nav(self):
        return "overview" if self._current_page == "detail" else self._current_page

    def _nav_hover(self, btn, key, enter):
        if key == self._active_nav():
            return
        try:
            btn.configure(bg=UI["sidebar_hover"] if enter else UI["sidebar"])
        except Exception:
            pass

    def _update_nav_active(self):
        for key, btn in self._nav_btns.items():
            active = (key == self._active_nav())
            try:
                btn.configure(bg=UI["primary"] if active else UI["sidebar"],
                              fg="#FFFFFF" if active else "#94A3B8",
                              font=(FONT, 10, "bold") if active else (FONT, 10))
            except Exception:
                pass

    def _show_page(self, name):
        if name not in self._pages:
            return
        self._current_page = name
        try:
            self._pages[name].tkraise()
        except Exception:
            pass
        self._update_nav_active()
        if name == "overview":
            self._refresh_overview()
        elif name == "detail":
            self._refresh_status_bar()

    def _open_detail(self, key):
        if key not in self.projects:
            return
        self._activate_project(key)
        self._show_page("detail")

    # ---------- 总览页：标题 / KPI / 工具条 / 卡片列表 ----------

    def _build_overview_page(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(3, weight=1)

        head = tk.Frame(parent, bg=UI["bg"])
        head.grid(row=0, column=0, sticky="ew", padx=26, pady=(20, 12))
        head.columnconfigure(0, weight=1)
        tbox = tk.Frame(head, bg=UI["bg"])
        tbox.grid(row=0, column=0, sticky="w")
        tk.Label(tbox, text="配音总览", bg=UI["bg"], fg=UI["text"],
                 font=(FONT, 20, "bold")).pack(anchor="w")
        self.global_summary_var = tb.StringVar(value="")
        tk.Label(tbox, textvariable=self.global_summary_var, bg=UI["bg"], fg=UI["muted"],
                 font=(FONT, 9)).pack(anchor="w", pady=(3, 0))
        acts = tk.Frame(head, bg=UI["bg"])
        acts.grid(row=0, column=1, sticky="e")
        AppButton(acts, "＋ 打开字幕", kind="primary", command=self._open_srt).pack(
            side=LEFT, padx=(0, 8))
        self.dub_checked_btn = AppButton(acts, "▶ 开始所选", kind="success",
                                         command=self._dub_checked_projects)
        self.dub_checked_btn.pack(side=LEFT, padx=(0, 8))
        self.stop_checked_btn = AppButton(acts, "■ 停止所选", kind="danger_soft",
                                          command=self._stop_checked_projects)
        self.stop_checked_btn.pack(side=LEFT, padx=(0, 8))
        self.clear_done_btn = AppButton(acts, "✓ 清空完成", kind="soft",
                                        command=self._clear_completed_projects)
        self.clear_done_btn.pack(side=LEFT, padx=(0, 8))
        AppButton(acts, "⚙ 全局设置", kind="ghost", command=self._open_settings).pack(side=LEFT)

        kpi = tk.Frame(parent, bg=UI["bg"])
        kpi.grid(row=1, column=0, sticky="ew", padx=26, pady=(0, 12))
        for i in range(5):
            kpi.columnconfigure(i, weight=1, uniform="kpi")
        self.kpi_files_var = tb.StringVar(value="0")
        self.kpi_done_var = tb.StringVar(value="0 / 0")
        self.kpi_running_var = tb.StringVar(value="0")
        self.kpi_queue_var = tb.StringVar(value="排队 0 个")
        self.kpi_issue_var = tb.StringVar(value="0")
        self.kpi_pool_var = tb.StringVar(value="0 / 2")
        self.kpi_pool_sub_var = tb.StringVar(value="运行 0 个任务")
        specs = [
            ("字幕文件", self.kpi_files_var, None, UI["primary"]),
            ("已配 / 总条数", self.kpi_done_var, None, UI["success"]),
            ("运行中文件", self.kpi_running_var, self.kpi_queue_var, UI["info"]),
            ("待排查异常", self.kpi_issue_var, None, UI["danger"]),
            ("引擎池", self.kpi_pool_var, self.kpi_pool_sub_var, "#7C3AED"),
        ]
        for i, (cap, var, sub, color) in enumerate(specs):
            c = tk.Frame(kpi, bg=UI["card"], highlightthickness=1,
                         highlightbackground=UI["border"])
            c.grid(row=0, column=i, sticky="ew",
                   padx=(0 if i == 0 else 6, 0 if i == 4 else 6))
            tk.Label(c, text=cap, bg=UI["card"], fg=UI["muted"],
                     font=(FONT, 9)).pack(anchor="w", padx=14, pady=(10, 0))
            tk.Label(c, textvariable=var, bg=UI["card"], fg=color,
                     font=(FONT, 16, "bold")).pack(anchor="w", padx=14, pady=(2, 0))
            if sub is not None:
                tk.Label(c, textvariable=sub, bg=UI["card"], fg=UI["muted"],
                         font=(FONT, 8)).pack(anchor="w", padx=14, pady=(0, 10))
            else:
                tk.Frame(c, bg=UI["card"], height=14).pack()

        bar = tk.Frame(parent, bg=UI["bg"])
        bar.grid(row=2, column=0, sticky="ew", padx=26, pady=(0, 10))
        tk.Label(bar, text="字幕项目", bg=UI["bg"], fg=UI["text"],
                 font=(FONT, 12, "bold")).pack(side=LEFT)
        tk.Label(bar, text="  点击卡片进入字幕详情", bg=UI["bg"], fg=UI["faint"],
                 font=(FONT, 9)).pack(side=LEFT)
        for txt, cmd in (("全部勾选", lambda: self._set_all_checked(True)),
                         ("全部取消", lambda: self._set_all_checked(False))):
            b = tk.Label(bar, text=txt, bg=UI["bg"], fg=UI["primary"], font=(FONT, 9),
                         cursor="hand2", padx=6)
            b.pack(side=LEFT, padx=(10 if txt == "全部勾选" else 2, 0))
            b.bind("<Button-1>", lambda _e, c=cmd: c())
        right = tk.Frame(bar, bg=UI["bg"])
        right.pack(side=RIGHT)
        tk.Label(right, text="自动播放", bg=UI["bg"], fg=UI["muted"],
                 font=(FONT, 9)).pack(side=LEFT)
        tb.Checkbutton(right, text="", variable=self.autoplay_var,
                       bootstyle="round-toggle",
                       command=self._on_autoplay_toggle).pack(side=LEFT, padx=(4, 12))
        tk.Label(right, text="配音后自动合成", bg=UI["bg"], fg=UI["muted"],
                 font=(FONT, 9)).pack(side=LEFT)
        tb.Checkbutton(right, text="", variable=self.auto_merge_var,
                       bootstyle="round-toggle",
                       command=lambda: self._on_quick_global_toggle("auto_merge")).pack(
            side=LEFT, padx=(4, 0))

        self.ov_scroll = ScrollFrame(parent, bg=UI["bg"])
        self.ov_scroll.grid(row=3, column=0, sticky="nsew")
        self.ov_list = tk.Frame(self.ov_scroll.body, bg=UI["bg"])
        self.ov_list.pack(fill=BOTH, expand=True, pady=(0, 6))

    def _build_overview_empty(self):
        box = tk.Frame(self.ov_list, bg=UI["card"], highlightthickness=1,
                       highlightbackground=UI["border"])
        box.pack(fill=X, padx=26, pady=(4, 0))
        tk.Label(box, text="还没有字幕项目", bg=UI["card"], fg=UI["text"],
                 font=(FONT, 14, "bold")).pack(pady=(34, 4))
        tk.Label(box, text="打开一个或多个 SRT 字幕文件后，这里会以任务卡片显示每个文件的配音进度、状态与常用操作。",
                 bg=UI["card"], fg=UI["muted"], font=(FONT, 10)).pack()
        AppButton(box, "＋ 打开字幕文件", kind="primary", size="lg",
                  command=self._open_srt).pack(pady=(16, 36))
        self.ov_empty = box

    def _build_overview_card(self, proj):
        key = proj.key
        card = tk.Frame(self.ov_list, bg=UI["card"], highlightthickness=1,
                        highlightbackground=UI["border"], cursor="hand2")
        card.pack(fill=X, padx=26, pady=(0, 12))
        inner = tk.Frame(card, bg=UI["card"])
        inner.pack(fill=X, padx=16, pady=14)
        inner.columnconfigure(2, weight=1)

        chk = tk.Label(inner, text="☑", bg=UI["card"], fg=UI["primary"],
                       font=(FONT, 15), cursor="hand2", width=2)
        chk.grid(row=0, column=0, rowspan=3, sticky="n", padx=(0, 6))
        chk.bind("<Button-1>", lambda _e, k=key: self._toggle_project_checked(k))

        tile = tk.Label(inner, text="SRT", bg=UI["primary_soft"], fg=UI["primary"],
                        font=(FONT, 9, "bold"), width=4, height=2, cursor="hand2")
        tile.grid(row=0, column=1, rowspan=2, sticky="n", padx=(0, 14), pady=(2, 0))
        tile.bind("<Button-1>", lambda _e, k=key: self._open_detail(k))

        title_row = tk.Frame(inner, bg=UI["card"])
        title_row.grid(row=0, column=2, sticky="ew")
        name_lbl = tk.Label(title_row, text=proj.name, bg=UI["card"], fg=UI["text"],
                            font=(FONT, 11, "bold"), cursor="hand2", anchor="w")
        name_lbl.pack(side=LEFT)
        name_lbl.bind("<Button-1>", lambda _e, k=key: self._open_detail(k))
        state_pill = tk.Label(title_row, text="就绪", font=(FONT, 8, "bold"),
                              padx=9, pady=2, bg="#F1F5F9", fg="#475569")
        state_pill.pack(side=LEFT, padx=(10, 0))
        issue_pill = tk.Label(title_row, text="", font=(FONT, 8, "bold"), padx=9, pady=2,
                              bg=UI["danger_soft"], fg=UI["danger"])
        rtf_lbl = tk.Label(title_row, text="RTF --", bg=UI["card"], fg=UI["faint"],
                           font=(MONO, 9), anchor="e")
        rtf_lbl.pack(side=RIGHT)

        meta_lbl = tk.Label(inner, text="", bg=UI["card"], fg=UI["muted"],
                            font=(FONT, 9), anchor="w", cursor="hand2", justify="left")
        meta_lbl.grid(row=1, column=2, sticky="ew", pady=(3, 9))
        meta_lbl.bind("<Button-1>", lambda _e, k=key: self._open_detail(k))

        prog_row = tk.Frame(inner, bg=UI["card"])
        prog_row.grid(row=2, column=2, sticky="ew")
        prog_bar = ModernProgress(prog_row, height=8, bg=UI["card"], width=80)
        prog_bar.pack(side=LEFT, fill=X, expand=True)
        prog_txt = tk.Label(prog_row, text="", bg=UI["card"], fg=UI["muted"],
                            font=(FONT, 9), anchor="e")
        prog_txt.pack(side=RIGHT, padx=(10, 0))

        act = tk.Frame(inner, bg=UI["card"])
        act.grid(row=0, column=3, rowspan=3, sticky="e", padx=(18, 0))
        row_a = tk.Frame(act, bg=UI["card"])
        row_a.pack(anchor="e")
        btn_start = AppButton(row_a, "▶ 开始", kind="primary", size="sm",
                              command=lambda k=key: self._dub_project(k))
        btn_start.pack(side=LEFT, padx=(0, 6))
        btn_stop = AppButton(row_a, "■ 停止", kind="danger_soft", size="sm",
                             command=lambda k=key: self._stop_project(k), state=DISABLED)
        btn_stop.pack(side=LEFT, padx=(0, 6))
        btn_merge = AppButton(row_a, "♪ 合成", kind="soft", size="sm",
                              command=lambda k=key: self._merge_project(k))
        btn_merge.pack(side=LEFT)
        row_b = tk.Frame(act, bg=UI["card"])
        row_b.pack(anchor="e", pady=(6, 0))
        btn_play = AppButton(row_b, "▶ 播放", kind="soft", size="sm",
                             command=lambda k=key: self._play_project_audio(k))
        btn_play.pack(side=LEFT, padx=(0, 6))
        play_lbl = tk.Label(row_b, text="○ 自动播放", bg=UI["card"], fg=UI["faint"],
                            font=(FONT, 8), cursor="hand2")
        play_lbl.pack(side=LEFT, padx=(0, 8))
        play_lbl.bind("<Button-1>", lambda _e, k=key: self._set_playback_key(k))
        btn_poly = AppButton(row_b, "多音字", kind="ghost", size="sm",
                             command=lambda k=key: self._poly_project(k))
        btn_poly.pack(side=LEFT, padx=(0, 4))
        btn_close = AppButton(row_b, "✕", kind="ghost", size="sm",
                              command=lambda k=key: self._close_project(k))
        btn_close.pack(side=LEFT)

        self._ov_rows[key] = {
            "card": card, "chk": chk, "name": name_lbl, "state": state_pill,
            "issue": issue_pill, "rtf": rtf_lbl, "meta": meta_lbl, "bar": prog_bar,
            "prog_txt": prog_txt, "btn_start": btn_start, "btn_stop": btn_stop,
            "btn_merge": btn_merge, "btn_poly": btn_poly, "btn_play": btn_play,
            "play": play_lbl,
        }
        # 悬停高亮卡片边框（含全部子控件，避免子控件触发 Leave 闪烁）
        def _enter(_e=None):
            try:
                card.configure(highlightbackground=UI["primary"])
            except Exception:
                pass

        def _leave(_e=None):
            try:
                card.configure(highlightbackground=UI["border"])
            except Exception:
                pass

        stack = [card]
        while stack:
            w = stack.pop()
            w.bind("<Enter>", _enter, add="+")
            w.bind("<Leave>", _leave, add="+")
            stack.extend(w.winfo_children())

    def _rebuild_overview_cards(self, keys):
        for w in self.ov_list.winfo_children():
            w.destroy()
        self._ov_rows = {}
        self._ov_order = list(keys)
        self.ov_empty = None
        if not keys:
            self._build_overview_empty()
            return
        for k in keys:
            proj = self.projects.get(k)
            if proj is not None:
                self._build_overview_card(proj)

    def _refresh_overview(self):
        """刷新总览卡片列表（按需重建卡片，平时只做原地更新，避免闪烁）。"""
        if not hasattr(self, "ov_list"):
            return
        keys = [k for k in self.project_order if k in self.projects]
        if (keys != self._ov_order or (not keys and self.ov_empty is None)
                or not all(k in self._ov_rows for k in keys)):
            self._rebuild_overview_cards(keys)
        for k in keys:
            self._update_overview_row(k)
        self._update_kpis()
        self._update_action_buttons()

    def _update_overview_row(self, key: str):
        row = self._ov_rows.get(key)
        proj = self.projects.get(key)
        if row is None or proj is None:
            return
        st_text, fg, bg = ui_state_style(proj)
        try:
            row["chk"].configure(text="☑" if proj.checked else "☐",
                                 fg=UI["primary"] if proj.checked else UI["faint"])
            row["name"].configure(text=proj.name)
            row["state"].configure(text=st_text, fg=fg, bg=bg)
            if proj.issue_count > 0:
                row["issue"].configure(text=f"⚠ 异常 {proj.issue_count}")
                row["issue"].pack(side=LEFT, padx=(6, 0))
            else:
                row["issue"].pack_forget()
            total = len(proj.items)
            done = proj.done_count()
            role_n = len(proj.role_rows)
            row["meta"].configure(
                text=f"{proj.path}    ·    已配 {done}/{total} 条  ·  角色 {role_n} 个")
            running = bool(proj.busy or proj.poly_busy)
            queued = bool(proj.queued) and not running
            if running and proj.progress_total > 0:
                cur, tot = proj.progress_current, proj.progress_total
                frac = cur / max(1, tot)
                ptext = f"本轮 {cur}/{tot}  ·  总计 {done}/{total}"
            elif queued:
                frac = (done / total) if total else 0.0
                pos = (self._dub_queue.index(key) + 1
                       if key in getattr(self, "_dub_queue", []) else None)
                pos_txt = f"（第 {pos} 位）" if pos else ""
                ptext = f"排队中{pos_txt}  ·  已配 {done}/{total}"
            else:
                frac = (done / total) if total else 0.0
                ptext = f"{done}/{total} 条  ·  {int(round(frac * 100))}%"
            if running:
                st = (proj.status or "").strip()
                if st and len(st) <= 18 and "中" in st:
                    ptext += f"  ·  {st}"
            if queued:
                bar_color = UI["warning"]
            elif proj.busy and "合成" in (proj.status or ""):
                bar_color = UI["info"]
            elif running:
                bar_color = UI["primary"]
            elif total and done == total:
                bar_color = UI["success"]
            else:
                bar_color = UI["primary"]
            row["bar"].set(frac, color=bar_color)
            row["prog_txt"].configure(text=ptext)
            row["rtf"].configure(text=f"RTF {proj.rtf:.2f}" if proj.rtf > 0 else "RTF --")
            blocked = running or queued
            row["btn_start"].configure(state=DISABLED if (blocked or not proj.items) else NORMAL)
            row["btn_stop"].configure(state=NORMAL if blocked else DISABLED)
            row["btn_merge"].configure(
                state=DISABLED if (blocked or not (proj.record or done)) else NORMAL)
            row["btn_poly"].configure(state=DISABLED if (blocked or not proj.items) else NORMAL)
            is_play = (key == self._playback_key())
            row["play"].configure(text="● 自动播放" if is_play else "○ 自动播放",
                                  fg=UI["primary"] if is_play else UI["faint"])
        except Exception:
            pass

    def _update_kpis(self):
        if not hasattr(self, "kpi_files_var"):
            return
        projs = [self.projects[k] for k in self.project_order if k in self.projects]
        total = sum(len(pr.items) for pr in projs)
        done = sum(pr.done_count() for pr in projs)
        running = sum(1 for pr in projs if pr.busy or pr.poly_busy)
        queued = sum(1 for pr in projs if pr.queued and not pr.busy)
        issues = sum(pr.issue_count for pr in projs)
        self.kpi_files_var.set(str(len(projs)))
        self.kpi_done_var.set(f"{done} / {total}")
        self.kpi_running_var.set(str(running))
        if hasattr(self, "kpi_queue_var"):
            self.kpi_queue_var.set(f"排队 {queued} 个 · 上限 {self._max_dub_tasks()} 个")
        self.kpi_issue_var.set(str(issues))
        self._update_global_summary()

    def _update_global_summary(self):
        if not hasattr(self, "global_summary_var"):
            return
        try:
            c = self.config
            talker = engine_bridge.resolve_talker_gguf(
                self._resolve_model_dir(c.model_dir), getattr(c, "talker_gguf", ""))
            out_fmt = str(getattr(c, "audio_output_format", "wav")).upper()
            self.global_summary_var.set(
                f"模型 {Path(talker).name}  ·  引擎池 {getattr(c, 'engine_pool_size', 2)} 路并发"
                f"  ·  同时任务上限 {self._max_dub_tasks()} 个"
                f"  ·  合成 {out_fmt}  ·  自动播放 {'开' if self.autoplay_var.get() else '关'}"
                f"  ·  自动合成 {'开' if self.auto_merge_var.get() else '关'}")
        except Exception:
            pass

    def _toggle_project_checked(self, key: str):
        proj = self.projects.get(key)
        if proj is None:
            return
        proj.checked = not proj.checked
        self._update_overview_row(key)
        self._update_action_buttons()

    def _set_all_checked(self, checked: bool):
        for proj in self.projects.values():
            proj.checked = checked
        self._refresh_overview()

    def _dub_project(self, key: str):
        """总览卡片上的「开始」：为该字幕文件启动配音"""
        if key not in self.projects:
            return
        if key != self.active_key:
            self._activate_project(key)
        self._dub()

    def _stop_project(self, key: str):
        proj = self.projects.get(key)
        if proj is None:
            return
        if proj.queued and not proj.busy:
            if key in self._dub_queue:
                self._dub_queue.remove(key)
            proj.queued = False
            proj.status = "就绪"
            self._log_for(proj, "已取消排队。")
            self._refresh_overview()
            self._update_action_buttons()
            return
        if proj.cancel_event:
            proj.cancel_event.set()
        if key == self._playback_key():
            try:
                self.player.stop_playback()
            except Exception:
                pass
        proj.status = "正在停止…"
        self._refresh_overview()

    def _poly_project(self, key: str):
        if key not in self.projects:
            return
        if key != self.active_key:
            self._activate_project(key)
        self._run_polyphone_replace()

    def _merge_project(self, key: str):
        self._start_merge_for(key, auto=False)

    def _on_quick_global_toggle(self, which: str):
        """总览页上的全局快捷开关（自动合成等）"""
        self._read_ui_to_config()
        app_config.save(self.config)
        if which == "auto_merge":
            on = bool(self.config.auto_merge_after_dub)
            self._log("配音完成后自动合成音频：" + (
                "已开启（配音正常结束后自动合成整段音频）" if on
                else "已关闭（需手动点击『合成音频』）"))
        self._update_global_summary()
        self._refresh_overview()

    # ---------- 详情页 ----------

    def _build_detail_page(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        top = tk.Frame(parent, bg=UI["card"], highlightthickness=1,
                       highlightbackground=UI["border"])
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 0))
        tin = tk.Frame(top, bg=UI["card"])
        tin.pack(fill=X, padx=16, pady=12)
        AppButton(tin, "← 返回总览", kind="ghost", size="sm",
                  command=lambda: self._show_page("overview")).pack(side=LEFT, padx=(0, 12))
        tbox = tk.Frame(tin, bg=UI["card"])
        tbox.pack(side=LEFT, fill=X, expand=True)
        self.d_title_var = tb.StringVar(value="（未选择字幕）")
        self.d_path_var = tb.StringVar(value="")
        tk.Label(tbox, textvariable=self.d_title_var, bg=UI["card"], fg=UI["text"],
                 font=(FONT, 13, "bold"), anchor="w").pack(anchor="w")
        tk.Label(tbox, textvariable=self.d_path_var, bg=UI["card"], fg=UI["muted"],
                 font=(FONT, 8), anchor="w").pack(anchor="w")
        self.d_state_lbl = tk.Label(tin, text="就绪", bg="#F1F5F9", fg="#475569",
                                    font=(FONT, 9, "bold"), padx=10, pady=3)
        self.d_state_lbl.pack(side=LEFT, padx=(10, 14))
        self.output_btn = AppButton(tin, "输出目录", kind="ghost", size="sm",
                                    command=self._open_output)
        self.output_btn.pack(side=RIGHT)
        self.d_play_btn = AppButton(tin, "▶ 播放配音", kind="soft", size="sm",
                                    command=self._play_current_project_audio)
        self.d_play_btn.pack(side=RIGHT, padx=(0, 6))
        self.merge_btn = AppButton(tin, "♪ 合成音频", kind="soft", size="sm",
                                   command=self._merge)
        self.merge_btn.pack(side=RIGHT, padx=(0, 6))
        self.stop_btn = AppButton(tin, "■ 停止", kind="danger_soft", size="sm",
                                  command=self._stop, state=DISABLED)
        self.stop_btn.pack(side=RIGHT, padx=(0, 6))
        self.dub_btn = AppButton(tin, "▶ 开始配音", kind="primary", size="sm",
                                 command=self._dub)
        self.dub_btn.pack(side=RIGHT, padx=(0, 6))
        self.poly_btn = AppButton(tin, "多音字替换", kind="soft", size="sm",
                                  command=self._run_polyphone_replace)
        self.poly_btn.pack(side=RIGHT, padx=(0, 6))

        strip = tk.Frame(parent, bg=UI["bg"])
        strip.grid(row=1, column=0, sticky="ew", padx=24, pady=(10, 2))
        strip.columnconfigure(0, weight=1)
        self.progress = ModernProgress(strip, height=10, bg=UI["bg"])
        self.progress.grid(row=0, column=0, sticky="ew")
        tk.Label(strip, textvariable=self.status_var, bg=UI["bg"], fg=UI["text"],
                 font=(FONT, 9, "bold"), width=30, anchor="w").grid(
            row=0, column=1, padx=(12, 0))
        tk.Label(strip, textvariable=self.rtf_var, bg=UI["bg"], fg=UI["primary"],
                 font=(MONO, 9, "bold"), width=11).grid(row=0, column=2, padx=(6, 0))
        tk.Label(strip, textvariable=self.play_queue_var, bg=UI["bg"], fg="#B45309",
                 font=(FONT, 9, "bold"), width=28, anchor="e").grid(
            row=0, column=3, padx=(6, 0))

        self.detail_nb = tb.Notebook(parent, bootstyle="light")
        self.detail_nb.grid(row=2, column=0, sticky="nsew", padx=24, pady=(4, 12))
        tab1 = tk.Frame(self.detail_nb, bg=UI["bg"])
        self.detail_nb.add(tab1, text="   配音详情   ")
        self._build_dub_workspace(tab1)
        tab2 = tk.Frame(self.detail_nb, bg=UI["bg"])
        self.detail_nb.add(tab2, text="   字幕设置   ")
        self._build_file_settings_tab(tab2)

    def _make_card(self, parent, title, hint=""):
        card = tk.Frame(parent, bg=UI["card"], highlightthickness=1,
                        highlightbackground=UI["border"])
        head = tk.Frame(card, bg=UI["card"])
        head.pack(fill=X, padx=14, pady=(11, 0))
        tk.Label(head, text=title, bg=UI["card"], fg=UI["text"],
                 font=(FONT, 11, "bold")).pack(side=LEFT)
        if hint:
            tk.Label(head, text=hint, bg=UI["card"], fg=UI["muted"],
                     font=(FONT, 8)).pack(side=LEFT, padx=(10, 0))
        body = tk.Frame(card, bg=UI["card"])
        body.pack(fill=BOTH, expand=True, padx=14, pady=(8, 12))
        return card, body

    def _build_dub_workspace(self, parent):
        parent.configure(bg=UI["bg"])
        parent.columnconfigure(0, minsize=410)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        left_card, left = self._make_card(
            parent, "角色与参考声音", "单击「参考声音」列选择音色；单击「启用」列切换是否配音")
        left_card.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=(12, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.role_tree = tb.Treeview(left, columns=("role", "enabled", "voice"),
                                     show="headings", selectmode=BROWSE, height=10)
        self.role_tree.heading("role", text="角色")
        self.role_tree.heading("enabled", text="启用")
        self.role_tree.heading("voice", text="参考声音（单击选择）")
        self.role_tree.column("role", width=110, anchor=W)
        self.role_tree.column("enabled", width=52, anchor=CENTER)
        self.role_tree.column("voice", width=220, anchor=W)
        self.role_tree.grid(row=0, column=0, sticky="nsew")
        rvsb = tb.Scrollbar(left, orient=VERTICAL, command=self.role_tree.yview)
        rvsb.grid(row=0, column=1, sticky="ns")
        self.role_tree.configure(yscrollcommand=rvsb.set)
        self.role_tree.bind("<Button-1>", self._on_role_click)
        self.role_tree.bind("<Double-1>", self._on_role_double)

        ref_btns = tk.Frame(left, bg=UI["card"])
        ref_btns.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        AppButton(ref_btns, "管理参考音频…", kind="soft", size="sm",
                  command=self._open_ref_dialog).pack(side=LEFT)
        tk.Label(ref_btns, text="添加 / 编辑参考文本 / 删除", bg=UI["card"],
                 fg=UI["faint"], font=(FONT, 9)).pack(side=LEFT, padx=(8, 0))

        right_card, right = self._make_card(
            parent, "字幕预览",
            "双击角色/文本可编辑写回；绿色=多音字改动，橙色=韵律断句改动，紫色=两者都改")
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=(12, 10))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        top = tk.Frame(right, bg=UI["card"])
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        top.columnconfigure(0, weight=1)
        self.prosody_state_label = tk.Label(
            top, textvariable=self.prosody_state_var, bg=UI["card"], fg=UI["muted"],
            font=(FONT, 9, "bold"))
        self.prosody_state_label.grid(row=0, column=0, sticky="e")

        search_row = tk.Frame(right, bg=UI["card"])
        search_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 6))
        self.search_var = tb.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self._on_sub_search())
        self.search_entry = tb.Entry(search_row, textvariable=self.search_var,
                                     width=26, bootstyle="light")
        self.search_entry.pack(side=LEFT, padx=(0, 6))
        tk.Label(search_row, text="搜索文本 / 角色 / 序号", bg=UI["card"],
                 fg=UI["faint"], font=(FONT, 9)).pack(side=LEFT, padx=(0, 8))
        self.search_count_var = tb.StringVar(value="")
        tk.Label(search_row, textvariable=self.search_count_var, bg=UI["card"],
                 fg=UI["muted"], font=(FONT, 9), width=10).pack(side=LEFT)
        for txt, cmd in (("◀", lambda: self._jump_sub_search(-1)),
                         ("▶", lambda: self._jump_sub_search(1)),
                         ("清除", self._clear_sub_search)):
            AppButton(search_row, txt, kind="ghost", size="sm", command=cmd).pack(
                side=LEFT, padx=(2, 0))
        self.search_entry.bind("<Return>", lambda _e: self._jump_sub_search(1))
        self.search_entry.bind("<Shift-Return>", lambda _e: self._jump_sub_search(-1))
        self.search_entry.bind("<Escape>", lambda _e: self._clear_sub_search())
        self.root.bind("<Control-f>", lambda _e: self._focus_sub_search())

        self.sub_tree = tb.Treeview(
            right,
            columns=("index", "start", "end", "role", "text", "prosody", "poly",
                     "status", "play"),
            show="headings", selectmode=BROWSE, height=11)
        for col, text, width, anchor in (("index", "序号", 40, CENTER),
                                         ("start", "开始", 86, W),
                                         ("end", "结束", 86, W),
                                         ("role", "角色", 48, W),
                                         ("text", "文本", 200, W),
                                         ("prosody", "韵律断句", 150, W),
                                         ("poly", "多音字替换", 96, W),
                                         ("status", "状态", 96, CENTER),
                                         ("play", "试听", 44, CENTER)):
            self.sub_tree.heading(col, text=text)
            self.sub_tree.column(col, width=width, minwidth=36, stretch=False, anchor=anchor)
        self.sub_tree.tag_configure("poly_changed",
                                    foreground="#166534", background="#e7f8ee")
        self.sub_tree.tag_configure("prosody_changed",
                                    foreground="#9a3412", background="#fff1e6")
        self.sub_tree.tag_configure("poly_prosody_changed",
                                    foreground="#5b21b6", background="#f3e8ff")
        self.sub_tree.grid(row=2, column=0, sticky="nsew")
        svsb = tb.Scrollbar(right, orient=VERTICAL, command=self.sub_tree.yview)
        svsb.grid(row=2, column=1, sticky="ns")
        shsb = tb.Scrollbar(right, orient=HORIZONTAL, command=self.sub_tree.xview)
        shsb.grid(row=3, column=0, sticky="ew")
        self.sub_tree.configure(yscrollcommand=svsb.set, xscrollcommand=shsb.set)
        self.sub_tree.bind("<Double-1>", self._on_sub_double)
        self.sub_tree.bind("<Button-1>", self._on_sub_click)

    def _focus_sub_search(self):
        if self._current_page == "detail" and hasattr(self, "search_entry"):
            try:
                self.search_entry.focus_set()
            except Exception:
                pass

    def _build_file_settings_tab(self, parent):
        parent.configure(bg=UI["bg"])
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        def field(box, row, text, var, width=10, values=None):
            tk.Label(box, text=text, bg=UI["card"], fg=UI["text"],
                     font=(FONT, 10)).grid(row=row, column=0, sticky="w", pady=6)
            if values is not None:
                w = tb.Combobox(box, textvariable=var, values=values, width=width,
                                state="readonly", bootstyle="light")
            else:
                w = tb.Entry(box, textvariable=var, width=width, bootstyle="light")
            w.grid(row=row, column=1, sticky="w", padx=(10, 0), pady=6)
            return w

        c1, b1 = self._make_card(parent, "基础", "按字幕文件独立保存，切换文件互不影响")
        c1.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=(12, 10))
        b1.columnconfigure(1, weight=1)
        field(b1, 0, "文本语言", self.lang_var, width=14, values=TEXT_LANGS)
        field(b1, 1, "开始序号（0=全部）", self.start_var, width=10)
        field(b1, 2, "结束序号（0=全部）", self.end_var, width=10)
        tk.Label(b1, text="默认角色", bg=UI["card"], fg=UI["text"],
                 font=(FONT, 10)).grid(row=3, column=0, sticky="w", pady=6)
        self._default_combo = tb.Combobox(
            b1, textvariable=self.default_name_var,
            values=[r.name for r in self.ref_audios], width=24, bootstyle="light")
        self._default_combo.grid(row=3, column=1, sticky="w", padx=(10, 0), pady=6)
        tk.Label(b1, text="角色未单独指定参考声音时使用；开始/结束序号留 0 表示全部字幕。",
                 bg=UI["card"], fg=UI["muted"], font=(FONT, 9), wraplength=420,
                 justify="left").grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 6))
        AppButton(b1, "导入 .rec 记录…", kind="ghost", size="sm",
                  command=self._import_rec).grid(row=5, column=0, columnspan=2,
                                                 sticky="w", pady=(6, 0))

        c2, b2 = self._make_card(parent, "时长与节奏", "静音 / 留白 / 加速 / 极短句合并")
        c2.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=(12, 10))
        b2.columnconfigure(1, weight=1)
        field(b2, 0, "片段间静音 (ms)", self.silence_var, width=10)
        tb.Checkbutton(b2, text="按原字幕间隔留白", variable=self.original_gap_var,
                       bootstyle="round-toggle",
                       command=lambda: self._on_dub_option_toggle("gap")).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=6)
        tb.Checkbutton(b2, text="严格匹配字幕时长", variable=self.strict_var,
                       bootstyle="round-toggle",
                       command=lambda: self._on_dub_option_toggle("strict")).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=6)
        field(b2, 3, "最高提速（倍）", self.max_speed_var, width=10)
        tb.Checkbutton(b2, text="极短句与下一行合并配音（≤", variable=self.short_merge_var,
                       bootstyle="round-toggle").grid(row=4, column=0, sticky="w",
                                                      pady=(6, 2))
        sf = tk.Frame(b2, bg=UI["card"])
        sf.grid(row=4, column=1, sticky="w", padx=(10, 0), pady=(6, 2))
        tb.Entry(sf, textvariable=self.short_merge_chars_var, width=4,
                 bootstyle="light").pack(side=LEFT)
        tk.Label(sf, text=" 字，同角色）", bg=UI["card"], fg=UI["text"],
                 font=(FONT, 9)).pack(side=LEFT)
        tk.Label(b2, text="合并后两行字幕映射同一个音频、只合成一次；严格时长开启时"
                          "按字幕时长自动变速/截断。",
                 bg=UI["card"], fg=UI["muted"], font=(FONT, 9), wraplength=430,
                 justify="left").grid(row=5, column=0, columnspan=2, sticky="w",
                                      pady=(6, 0))

        tip = tk.Frame(parent, bg=UI["primary_soft"])
        tip.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        tk.Label(tip, text="以上为字幕级设置，仅作用于当前字幕文件并按文件保存。模型、并发引擎池、"
                           "采样参数、音色自检、韵律断句、音频质量、自动播放 / 自动合成等全局设置，"
                           "请在总览页右上角「全局设置」中修改。",
                 bg=UI["primary_soft"], fg="#3730A3", font=(FONT, 9), justify="left",
                 wraplength=980).pack(anchor="w", padx=12, pady=8)

    # ---------- 底部日志坞：运行日志 / 异常日志 ----------

    def _build_log_dock(self, main):
        dock = tk.Frame(main, bg=UI["card"], highlightthickness=1,
                        highlightbackground=UI["border"])
        dock.pack(side=BOTTOM, fill=X, padx=24, pady=(0, 14))
        self._log_dock = dock
        head = tk.Frame(dock, bg=UI["card"])
        head.pack(fill=X, padx=12, pady=(7, 6))
        self._log_tab_btns = {}
        for name in ("run", "issue"):
            b = tk.Label(head, text="运行日志", bg=UI["card"], fg=UI["muted"],
                         font=(FONT, 9, "bold"), cursor="hand2", padx=10, pady=3)
            b.pack(side=LEFT, padx=(0, 4))
            b.bind("<Button-1>", lambda _e, n=name: self._show_log_tab(n))
            self._log_tab_btns[name] = b
        self._log_toggle_btn = tk.Label(head, text="收起 ▾", bg=UI["card"],
                                        fg=UI["muted"], font=(FONT, 9),
                                        cursor="hand2", padx=8)
        self._log_toggle_btn.pack(side=RIGHT)
        self._log_toggle_btn.bind("<Button-1>", lambda _e: self._toggle_log())
        self._log_body = tk.Frame(dock, bg=UI["log_bg"])
        self._log_body.pack(fill=X, padx=1, pady=(0, 1))
        wrap = tk.Frame(self._log_body, bg=UI["log_bg"])
        wrap.pack(fill=X, padx=10, pady=8)
        self.log_text = tk.Text(wrap, height=6, bg=UI["log_bg"], fg=UI["log_fg"],
                                insertbackground=UI["log_fg"], relief="flat", bd=0,
                                highlightthickness=0, wrap=WORD, font=(MONO, 9),
                                state=DISABLED)
        self.log_text.pack(fill=X)
        self.log_text.tag_configure("warn", foreground="#FBBF24")
        self.log_text.tag_configure("issue", foreground="#F87171")
        self.issue_text = tk.Text(wrap, height=6, bg=UI["log_bg"], fg="#FCA5A5",
                                  insertbackground="#FCA5A5", relief="flat", bd=0,
                                  highlightthickness=0, wrap=WORD, font=(MONO, 9),
                                  state=DISABLED)
        self._show_log_tab("run")

    def _show_log_tab(self, name):
        self._log_tab = name
        try:
            if name == "issue":
                self.log_text.pack_forget()
                self.issue_text.pack(fill=X)
            else:
                self.issue_text.pack_forget()
                self.log_text.pack(fill=X)
        except Exception:
            pass
        for n, b in getattr(self, "_log_tab_btns", {}).items():
            active = (n == name)
            try:
                b.configure(bg=UI["primary_soft"] if active else UI["card"],
                            fg=UI["primary"] if active else (
                                UI["danger"] if (n == "issue" and self._issue_total > 0)
                                else UI["muted"]))
            except Exception:
                pass

    def _toggle_log(self):
        self._log_collapsed = not self._log_collapsed
        if self._log_collapsed:
            self._log_body.pack_forget()
            self._log_toggle_btn.configure(text="展开 ▴")
        else:
            self._log_body.pack(fill=X, padx=1, pady=(0, 1))
            self._log_toggle_btn.configure(text="收起 ▾")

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
                              "遇到 ，。；？！（含半角 , . ; ? ! 与省略号）拆条，紧跟的连续标点/闭合引号"
                              "（如 。” 或 。\"）整体归前一条，不甩到下一行；无标点的超长片段按 50 字兜底切分；"
                              "短句合并阈值默认 0（关闭，与旧版拆分一致），可在全局设置中开启；生成前会检测敏感词。",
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
                  command=self._video_add_role).pack(side=LEFT, padx=(0, 6))
        tb.Button(row1, text="片段目录…", width=10, bootstyle="secondary-outline",
                  command=self._video_choose_dir).pack(side=LEFT, padx=(0, 6))
        tb.Button(row1, text="AI 剪辑…", width=10, bootstyle="warning-outline",
                  command=self._open_ai_edit_dialog).pack(side=LEFT)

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
        self.vseg_btn = tb.Button(row3, text="生成切分计划", width=12, bootstyle="success",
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

        # ---- 成片输出（合并视频时生效）：配音音轨 / 白字黑边字幕 / 右上角水印 ----
        opt = tb.Labelframe(parent, text="成片输出（合并视频时生效）", padding=(10, 6))
        opt.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        opt.columnconfigure(0, weight=1)
        opt_line0 = tb.Frame(opt)
        opt_line0.grid(row=0, column=0, sticky="w")
        tb.Checkbutton(opt_line0, text="合成配音音轨", variable=self.video_use_audio_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 16))
        tb.Checkbutton(opt_line0, text="烧录字幕（白字黑边）", variable=self.video_burn_sub_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 16))
        tb.Checkbutton(opt_line0, text="右上角水印", variable=self.video_wm_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 16))

        opt_line1 = tb.Frame(opt)
        opt_line1.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        opt_line1.columnconfigure(1, weight=1)
        tb.Label(opt_line1, text="水印内容（支持换行）", foreground="#456b5f").grid(
            row=0, column=0, sticky="nw", padx=(0, 8))
        self.video_wm_text = tk.Text(
            opt_line1, height=3, wrap=WORD, font=(FONT, 9), bg="#FFFFFF", fg=UI["text"],
            relief="solid", bd=1, highlightthickness=1, highlightbackground=UI["border"],
            highlightcolor=UI["primary"], padx=6, pady=4)
        self.video_wm_text.grid(row=0, column=1, sticky="ew")
        self.video_wm_text.insert("1.0", self._wm_text_initial)

        opt_line2 = tb.Frame(opt)
        opt_line2.grid(row=2, column=0, sticky="w", pady=(6, 0))
        tb.Checkbutton(opt_line2, text="含日期水印（默认今天）",
                       variable=self.video_wm_date_chk_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 8))
        tb.Entry(opt_line2, textvariable=self.video_wm_date_var, width=14,
                 bootstyle="light").pack(side=LEFT, padx=(0, 16))
        tb.Label(opt_line2, text="对齐", foreground="#456b5f").pack(side=LEFT, padx=(0, 4))
        tb.Combobox(opt_line2, textvariable=self.video_wm_align_var, state="readonly",
                    values=[_WM_ALIGN_LABELS["right"], _WM_ALIGN_LABELS["center"],
                            _WM_ALIGN_LABELS["left"]], width=8).pack(side=LEFT, padx=(0, 14))
        tb.Label(opt_line2, text="水印固定在右上角；日期留空则自动用当天日期（YYYY.MM.DD）",
                 foreground="#5b8578").pack(side=LEFT)

    # ---------- 语音识别 Tab ----------

    def _build_asr_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(9, weight=1)

        row0 = tb.Frame(parent)
        row0.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        tb.Label(row0, text="媒体文件（视频/音频）", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(row0, textvariable=self.asr_file_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(8, 8))
        tb.Button(row0, text="选择…", width=8, bootstyle="primary-outline",
                  command=self._asr_choose_file).pack(side=LEFT)

        row1 = tb.Frame(parent)
        row1.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        tb.Label(row1, text="输出目录", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(row1, textvariable=self.asr_out_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(8, 8))
        tb.Button(row1, text="选择…", width=8, bootstyle="secondary-outline",
                  command=self._asr_choose_dir).pack(side=LEFT)

        row2 = tb.Frame(parent)
        row2.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        tb.Label(row2, text="识别引擎", foreground="#456b5f").pack(side=LEFT)
        tb.Combobox(row2, textvariable=self.asr_engine_var, state="readonly",
                    values=list(_ASR_ENGINE_LABELS.values()), width=52).pack(
            side=LEFT, padx=(8, 8))
        tb.Button(row2, text="检测接口", width=9, bootstyle="secondary-outline",
                  command=self._asr_probe).pack(side=LEFT)
        tb.Label(row2, text="（本地 faster-whisper 需先 pip install faster-whisper）",
                 foreground="#5b8578").pack(side=LEFT, padx=(10, 0))

        p1 = tb.Frame(parent)
        p1.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        p1.columnconfigure(1, weight=3)
        p1.columnconfigure(3, weight=2)
        p1.columnconfigure(5, weight=2)
        tb.Label(p1, text="接口地址", foreground="#456b5f").grid(
            row=0, column=0, sticky="w", padx=(0, 6))
        tb.Entry(p1, textvariable=self.asr_api_var, bootstyle="light").grid(
            row=0, column=1, sticky="ew", padx=(0, 12))
        tb.Label(p1, text="密钥(可选)", foreground="#456b5f").grid(
            row=0, column=2, sticky="w", padx=(0, 6))
        tb.Entry(p1, textvariable=self.asr_key_var, bootstyle="light", show="*").grid(
            row=0, column=3, sticky="ew", padx=(0, 12))
        tb.Label(p1, text="模型", foreground="#456b5f").grid(
            row=0, column=4, sticky="w", padx=(0, 6))
        tb.Entry(p1, textvariable=self.asr_model_var, bootstyle="light").grid(
            row=0, column=5, sticky="ew")

        p2 = tb.Frame(parent)
        p2.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        tb.Label(p2, text="语言", foreground="#456b5f").pack(side=LEFT)
        tb.Combobox(p2, textvariable=self.asr_lang_var, state="readonly",
                    values=list(_ASR_LANG_LABELS.values()), width=11).pack(
            side=LEFT, padx=(6, 14))
        tb.Label(p2, text="说话人数(0=自动，仅本地 Qwen 分离用)", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(p2, textvariable=self.asr_speakers_var, width=5, bootstyle="light").pack(
            side=LEFT, padx=(6, 14))
        tb.Label(p2, text="本地 Qwen 项目目录", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(p2, textvariable=self.asr_qwen_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(6, 0))

        p3 = tb.Frame(parent)
        p3.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        tb.Label(p3, text="Parakeet 模型目录", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(p3, textvariable=self.asr_pk_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(6, 8))
        tb.Label(p3, text="（空 = 自动探测 models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8）",
                 foreground="#5b8578").pack(side=LEFT)

        p4 = tb.Frame(parent)
        p4.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        tb.Checkbutton(p4, text="说话人识别（Parakeet 自动分离角色）", variable=self.asr_diar_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 12))
        tb.Label(p4, text="分离模型目录", foreground="#456b5f").pack(side=LEFT)
        tb.Entry(p4, textvariable=self.asr_diar_dir_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(6, 8))
        tb.Label(p4, text="（空 = 自动探测 Nemotron-3）", foreground="#5b8578").pack(side=LEFT)

        tb.Label(parent, text=("接口地址填 OpenAI 兼容服务即可（如 faster-whisper-server / speaches：http://127.0.0.1:8000/v1，"
                               "whisper.cpp server：http://127.0.0.1:8080/v1；只填 host:port 会自动补 http:// 与 /v1）。"
                               "长音频自动分段；接口返回的说话人标签（若有）会写进 SRT 的 [角色] 前缀。"
                               "英语/欧洲语建议选『本地 Parakeet』（比 Whisper large-v3-turbo 准得多，约 9× 实时），"
                               "默认再用 Nemotron-3 做说话人分离（8 人、支持抢话重叠，约 0.1s 模型时间/秒音频→约 60× 实时），"
                               "结果按 spk0/spk1… 写入 SRT 的 [spk0] 前缀；『说话人数』>0 时作为人数上限。"
                               "中文及自带说话人分离的本地识别用本地 Qwen3-ASR（项目目录留空自动探测 D:/code/Qwen3-ASR-GGUF）。"
                               "识别出的 SRT 可直接给『AI 剪辑』用：剪辑方式选『已有字幕 SRT』（留空自动找本页默认输出目录），不用重跑识别。"),
                 foreground="#5b8578", wraplength=980, justify=LEFT).grid(
            row=7, column=0, sticky="w", pady=(6, 4))

        row6 = tb.Frame(parent)
        row6.grid(row=8, column=0, sticky="ew", pady=(6, 4))
        self.asr_start_btn = tb.Button(row6, text="开始识别", width=10, bootstyle="success",
                                       command=self._asr_start)
        self.asr_start_btn.pack(side=LEFT, padx=(0, 6))
        self.asr_stop_btn = tb.Button(row6, text="■ 停止", width=8, bootstyle="danger-outline",
                                      command=self._asr_stop, state=DISABLED)
        self.asr_stop_btn.pack(side=LEFT, padx=(0, 6))
        tb.Button(row6, text="打开输出目录", width=12, bootstyle="secondary-outline",
                  command=self._asr_open_out).pack(side=LEFT, padx=(0, 12))
        tb.Label(row6, textvariable=self.asr_status_var, foreground="#456b5f").pack(side=LEFT)

        wrap = tb.Frame(parent)
        wrap.grid(row=9, column=0, sticky="nsew")
        wrap.columnconfigure(0, weight=1)
        wrap.rowconfigure(0, weight=1)
        self.asr_text = tk.Text(wrap, height=12, wrap=WORD, font=(FONT, 10), bg="#FFFFFF",
                                fg=UI["text"], relief="solid", bd=1, highlightthickness=1,
                                highlightbackground=UI["border"], highlightcolor=UI["primary"],
                                padx=8, pady=6)
        self.asr_text.grid(row=0, column=0, sticky="nsew")
        sb = tb.Scrollbar(wrap, orient=VERTICAL, command=self.asr_text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.asr_text.configure(yscrollcommand=sb.set)
        self.asr_text.insert("1.0", "识别完成后这里显示 SRT 预览；输出目录只生成 <文件名>.srt / .txt / .json（不保留 wav 音频）。\n")

    def _asr_choose_file(self):
        fp = filedialog.askopenfilename(
            title="选择要识别的视频/音频", parent=self.root,
            filetypes=[("音视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m4v "
                                      "*.wav *.mp3 *.flac *.m4a *.aac *.ogg"),
                       ("所有文件", "*.*")])
        if fp:
            self.asr_file_var.set(fp)
            try:
                cur = self.asr_out_var.get().strip()
                base = (app_paths.OUTPUT_DIR / "asr").resolve()
                if not cur or Path(cur).resolve() == base:
                    self.asr_out_var.set(str(app_paths.OUTPUT_DIR / "asr" / Path(fp).stem))
            except Exception:
                pass

    def _asr_choose_dir(self):
        d = filedialog.askdirectory(title="选择语音识别输出目录", parent=self.root,
                                    initialdir=self.asr_out_var.get().strip() or str(app_paths.OUTPUT_DIR))
        if d:
            self.asr_out_var.set(d)

    def _asr_probe(self):
        api = self.asr_api_var.get().strip()
        try:
            ids = asr_engine.list_models(api, api_key=self.asr_key_var.get().strip(), timeout=5.0)
        except Exception as e:
            messagebox.showwarning("语音识别接口", str(e), parent=self.root)
            return
        if ids and not self.asr_model_var.get().strip():
            self.asr_model_var.set(ids[0])
        messagebox.showinfo(
            "语音识别接口",
            "已连接，模型列表：\n" + "\n".join(ids or ["（接口未返回模型列表，可直接在『模型』里填）"]),
            parent=self.root)

    def _asr_open_out(self):
        d = self.asr_out_var.get().strip() or str(app_paths.OUTPUT_DIR / "asr")
        try:
            Path(d).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            if sys.platform == "win32":
                os.startfile(d)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as e:
            self._log(f"打开目录失败：{e}")

    def _asr_set_busy(self, busy: bool):
        self.asr_busy = busy
        st = DISABLED if busy else NORMAL
        try:
            self.asr_start_btn.configure(state=st)
            self.asr_stop_btn.configure(state=NORMAL if busy else DISABLED)
        except Exception:
            pass

    def _asr_stop(self):
        if self.asr_cancel_event is not None:
            self.asr_cancel_event.set()
            self.asr_status_var.set("停止中…")

    def _asr_start(self):
        if self.asr_busy:
            return
        media = self.asr_file_var.get().strip()
        if not media or not Path(media).exists():
            messagebox.showwarning("提示", "请选择有效的视频/音频文件。", parent=self.root)
            return
        out_dir = self.asr_out_var.get().strip() or str(app_paths.OUTPUT_DIR / "asr" / Path(media).stem)
        self.asr_out_var.set(out_dir)
        try:
            self._read_ui_to_config()
            app_config.save(self.config)
        except Exception:
            pass
        c = self.config
        try:
            spk = max(0, min(16, int(str(self.asr_speakers_var.get() or "0").strip())))
        except ValueError:
            spk = 0
        opts = asr_engine.AsrOptions(
            engine=str(c.asr_engine or "auto"),
            api_base=str(c.asr_api or asr_engine.DEFAULT_ASR_API),
            api_key=str(c.asr_api_key or ""),
            model=str(c.asr_model or ""),
            language=str(c.asr_language or "auto"),
            speakers=spk,
            qwen_dir=str(getattr(c, "asr_qwen_dir", "") or
                         getattr(c, "ai_edit_asr_dir", "") or ""),
            parakeet_dir=str(getattr(c, "asr_parakeet_dir", "") or ""),
            diarize=bool(self.asr_diar_var.get()),
            diar_model=str(self.asr_diar_dir_var.get() or "").strip(),
        )
        cancel = threading.Event()
        self.asr_cancel_event = cancel
        self._asr_set_busy(True)
        self.asr_status_var.set("语音识别中…")
        try:
            self.asr_text.delete("1.0", END)
            self.asr_text.insert(
                "1.0", f"识别中：{media}\n引擎：{_ASR_ENGINE_LABELS.get(c.asr_engine, c.asr_engine)}\n")
        except Exception:
            pass
        ffmpeg = self.config.ffmpeg_path

        def worker():
            try:
                res = asr_engine.transcribe_media(
                    media, out_dir, ffmpeg, opts,
                    log=lambda m: self._ui_queue.put(("log", m)),
                    on_progress=lambda cur, tot, msg: self._ui_queue.put(
                        ("asr_progress", (cur, tot, msg))),
                    cancel_event=cancel)
                self._ui_queue.put(("asr_done", res))
            except InterruptedError:
                self._ui_queue.put(("log", "语音识别已停止。"))
                self._ui_queue.put(("asr_failed", "已停止"))
            except Exception as e:
                self._ui_queue.put(("log", f"语音识别失败：{e}"))
                self._ui_queue.put(("asr_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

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
        st = engine_bridge.pool_status()
        key = (st["loaded"], st["size"], st["busy"])
        if not force and self._model_state_cache == key:
            return
        self._model_state_cache = key
        loaded = st["loaded"]
        self.model_state_var.set(f"引擎 {loaded}/{st['size']} · 运行 {st['busy']}")
        self.load_btn.configure(state=DISABLED if loaded >= st["size"] else NORMAL)
        self.unload_btn.configure(state=NORMAL if loaded > 0 else DISABLED)
        if hasattr(self, "pool_state_var"):
            self.pool_state_var.set(f"{loaded} / {st['size']} 槽位已加载")
            self.pool_busy_var.set(f"运行中 {st['busy']} 个任务")
            try:
                c = self.config
                talker = engine_bridge.resolve_talker_gguf(
                    self._resolve_model_dir(c.model_dir), getattr(c, "talker_gguf", ""))
                self.pool_model_var.set(f"{Path(talker).name}\n{Path(c.model_dir).name}")
            except Exception:
                pass
        if hasattr(self, "kpi_pool_var"):
            self.kpi_pool_var.set(f"{loaded} / {st['size']}")
            self.kpi_pool_sub_var.set(f"运行 {st['busy']} 个任务")

    def _resolve_model_dir(self, model_dir: str) -> str:
        p = Path(model_dir)
        if not p.is_absolute() and getattr(sys, "frozen", False):
            return str(ROOT / p)
        return str(p)

    def _load_model(self):
        st = engine_bridge.pool_status()
        if st["loaded"] >= st["size"]:
            self._log(f"模型已加载（{st['loaded']}/{st['size']} 槽位），无需重复加载。")
            self._sync_model_state(force=True)
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        model_dir = self._resolve_model_dir(self.config.model_dir)
        talker_gguf = getattr(self.config, "talker_gguf", "") or ""
        pool_size = max(1, min(4, int(getattr(self.config, "engine_pool_size", 2) or 2)))
        self.model_state_var.set("模型 加载中…")
        self.load_btn.configure(state=DISABLED)
        self._log(f"正在加载模型（引擎池 {pool_size} 路）：{model_dir} …")

        def worker():
            try:
                engine_bridge.configure_pool(size=pool_size, model_dir=model_dir,
                                             onnx_provider="DML", talker_gguf=talker_gguf)
                engine_bridge.preload_engines()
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
        # ---- 全局设置 ----
        c.ffmpeg_path = self.ffmpeg_var.get().strip() or "ffmpeg"
        c.model_dir = self.model_dir_var.get().strip() or "model-base"
        c.polyphone_dir = self.polyphone_dir_var.get().strip()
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
        c.auto_merge_after_dub = bool(self.auto_merge_var.get())
        c.engine_pool_size = max(1, min(4, self._parse_int(
            self.pool_size_var.get()) or 2))
        c.max_concurrent_tasks = max(1, min(8, self._parse_int(
            self.max_tasks_var.get()) or 2))
        c.merge_threshold = max(0, self._parse_int(self.merge_var.get()))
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
            try:
                prosody.reset_cache()
            except Exception:
                pass
        # ---- 音频质量 ----
        c.audio_segment_format = _SEG_FMT_BY_LABEL.get(self.seg_fmt_var.get(), "wav")
        c.audio_output_format = _OUT_FMT_BY_LABEL.get(self.out_fmt_var.get(), "wav")
        _br = self.bitrate_var.get().strip()
        c.audio_output_bitrate = _br if _br in app_config.AUDIO_BITRATES else "192k"
        c.ref_audios = list(self.ref_audios)
        # ---- 字幕级配音项：按字幕文件保存（不写全局 role_settings；顶层字段仅作新文件默认值） ----
        if self.p is not None:
            c.last_srt_path = self.p.path
            self._sync_projects_to_config()
            fc = self.p.file_cfg
            c.text_lang = fc.text_lang
            c.start_index = fc.start_index
            c.end_index = fc.end_index
            c.default_role_name = fc.default_role_name
            c.strict_duration = bool(fc.strict_duration)
            c.max_speed_factor = float(fc.max_speed_factor)
            c.silence_ms = int(fc.silence_ms)
            c.gap_mode = fc.gap_mode
            c.short_merge_enabled = bool(fc.short_merge_enabled)
            c.short_merge_chars = int(fc.short_merge_chars)
            c.role_settings = {k: RoleVoiceSetting(enabled=v.enabled, name=v.name)
                               for k, v in self.p.role_rows.items()}
        else:
            c.open_srt_paths = []
            c.last_srt_path = ""
        c.character_videos = {k: CharacterVideoSetting(v.enabled, v.video_path)
                              for k, v in self.video_rows.items()}
        # ---- 视频成片后期 ----
        c.video_use_dubbing_audio = bool(self.video_use_audio_var.get())
        c.video_burn_subtitles = bool(self.video_burn_sub_var.get())
        c.video_watermark_enabled = bool(self.video_wm_var.get())
        if hasattr(self, "video_wm_text"):
            txt = self.video_wm_text.get("1.0", "end-1c")
            c.video_watermark_text = txt.rstrip("\n")
        c.video_watermark_show_date = bool(self.video_wm_date_chk_var.get())
        _d = self.video_wm_date_var.get().strip()
        c.video_watermark_date = "" if _d == getattr(self, "_wm_date_auto", "") else _d
        c.video_watermark_align = _WM_ALIGN_BY_LABEL.get(
            self.video_wm_align_var.get(), "right")
        # ---- 语音识别（独立页面；AI 剪辑的语音识别模式复用）----
        c.asr_engine = _ASR_ENGINE_BY_LABEL.get(self.asr_engine_var.get(), "auto")
        c.asr_api = self.asr_api_var.get().strip() or asr_engine.DEFAULT_ASR_API
        c.asr_api_key = self.asr_key_var.get().strip()
        c.asr_model = self.asr_model_var.get().strip()
        c.asr_language = _ASR_LANG_BY_LABEL.get(self.asr_lang_var.get(), "auto")
        try:
            c.asr_speakers = max(0, min(16, int(str(self.asr_speakers_var.get() or "0").strip())))
        except ValueError:
            c.asr_speakers = 0
        c.asr_qwen_dir = self.asr_qwen_var.get().strip()
        c.asr_parakeet_dir = self.asr_pk_var.get().strip()
        c.asr_diarize = bool(self.asr_diar_var.get())
        c.asr_diar_model = self.asr_diar_dir_var.get().strip()
        # 手动词典 / 多音字白名单：只有内容真正变化才清空多音字替换结果
        try:
            cur_dict = tuple(sorted(self.replacement._dict.items()))
            cur_wl = tuple(load_whitelist())
            if cur_dict != self._dict_snapshot or cur_wl != self._whitelist_snapshot:
                self._dict_snapshot = cur_dict
                self._whitelist_snapshot = cur_wl
                self._clear_poly_results(log=True)
        except Exception:
            pass

    def _sync_projects_to_config(self):
        """把各项目的配音项写回 config.file_projects，并同步打开列表 / 播放目标"""
        for key in self.project_order:
            proj = self.projects.get(key)
            if proj is None:
                continue
            if proj is self.p and not self._loading_project:
                self._collect_file_vars_into(proj)
            self.config.set_file_cfg(proj.path, proj.file_cfg)
        self.config.open_srt_paths = [self.projects[k].path for k in self.project_order
                                      if k in self.projects]
        if self.projects:
            pk = self._playback_key()
            if pk in self.projects:
                self.config.playback_srt_path = self.projects[pk].path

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

    def _on_file_settings_changed(self, *_):
        """字幕级设置控件变更（trace 回调）：回写当前项目 → 防抖保存 → 刷新界面。"""
        if (not getattr(self, "_ui_ready", False) or self._loading_project
                or getattr(self, "_setting_start_var", False)):
            return
        proj = self.p
        if proj is None:
            return
        self._collect_file_vars_into(proj)
        self.config.set_file_cfg(proj.path, proj.file_cfg)
        self._schedule_config_save()
        if hasattr(self, "progress"):
            self._refresh_status_bar()
            self._update_overview_row(proj.key)

    def _schedule_config_save(self):
        if not getattr(self, "_ui_ready", False) or self._closing:
            return
        try:
            if self._config_save_after is not None:
                self.root.after_cancel(self._config_save_after)
        except Exception:
            pass
        try:
            self._config_save_after = self.root.after(500, self._flush_config_save)
        except Exception:
            self._config_save_after = None

    def _flush_config_save(self):
        self._config_save_after = None
        if self._closing:
            return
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

    # ================= 多字幕文件项目管理 =================

    def _key_of(self, path_or_key: str) -> str:
        return app_config.file_config_key(path_or_key)

    def _log_for(self, proj_or_key, msg: str) -> None:
        key = proj_or_key.key if isinstance(proj_or_key, SrtProject) else str(proj_or_key or "")
        self._ui_queue.put(("log", (key, msg)))

    def _restore_open_projects(self):
        """启动时恢复上次打开的字幕文件（支持多个）"""
        paths = []
        for pth in getattr(self.config, "open_srt_paths", []) or []:
            if pth and Path(pth).exists():
                paths.append(pth)
        if not paths and self.config.last_srt_path and Path(self.config.last_srt_path).exists():
            paths.append(self.config.last_srt_path)
        seen = set()
        for path in paths:
            k = self._key_of(path)
            if k in seen:
                continue
            seen.add(k)
            self._load_srt(path, activate=False, persist=False)
        if not self.projects:
            return
        want = self._key_of(self.config.last_srt_path) if self.config.last_srt_path else ""
        if want in self.projects:
            self._activate_project(want)
        else:
            self._activate_project(self.project_order[-1])
        if self.p is not None:
            try:
                self._load_video_srt(self.p.path, auto=True, quiet=True)
            except Exception:
                pass

    def _open_srt(self):
        paths = filedialog.askopenfilenames(
            title="选择 SRT 字幕文件（可多选）",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        if not paths:
            return
        last_key = ""
        for path in paths:
            k = self._load_srt(path, activate=False)
            if k:
                last_key = k
        if last_key:
            self._activate_project(last_key)

    def _load_srt(self, path: str, activate: bool = True, persist: bool = True) -> str:
        """加载字幕文件为独立项目（已打开则直接切换）。返回项目 key（失败返回空串）。"""
        try:
            key = self._key_of(path)
            if key in self.projects:
                if activate:
                    self._activate_project(key)
                return key
            items = parse_srt(path)
            fc = self.config.file_cfg(path)
            roles = get_roles(items)
            new_rows: Dict[str, RoleVoiceSetting] = {}
            for role in roles:
                saved = fc.role_settings.get(role)
                if saved is not None:
                    new_rows[role] = RoleVoiceSetting(enabled=saved.enabled, name=saved.name)
                else:
                    matched = self._guess_voice_for_role(
                        role, default_name=fc.default_role_name)
                    new_rows[role] = RoleVoiceSetting(enabled=True, name=matched)
            fc.role_settings = {k: RoleVoiceSetting(enabled=v.enabled, name=v.name)
                                for k, v in new_rows.items()}
            proj = SrtProject(key=key, path=str(path), items=items, file_cfg=fc,
                              role_rows=new_rows)
            proj.record = record_service.load(path)
            proj.sync_done()
            proj.start_manual = False
            self.projects[key] = proj
            self.project_order.append(key)
            self._auto_set_start_index(proj, force=True)
            self.config.set_file_cfg(path, proj.file_cfg)
            self._log_for(proj, f"已加载字幕：{path}（{len(items)} 条，角色 {len(roles)} 个，"
                                f"已有记录 {len(proj.record)} 条）")
            if activate:
                self._activate_project(key)
            else:
                self._refresh_file_tabs()
                self._refresh_projects_table()
                if persist:
                    self._save_config_quiet()
            return key
        except Exception as e:
            self._log(f"加载字幕失败：{e}")
            return ""

    def _apply_empty_project_ui(self):
        """关闭全部字幕后的空白状态"""
        self._loading_project = True
        try:
            self.srt_path_var.set("")
        finally:
            self._loading_project = False
        if hasattr(self, "search_var"):
            self.search_var.set("")
        for tree_name in ("role_tree", "sub_tree"):
            tree = getattr(self, tree_name, None)
            if tree is not None:
                tree.delete(*tree.get_children())
        self._refresh_status_bar()
        self._update_action_buttons()
        self._refresh_overview()
        if self._current_page == "detail":
            self._show_page("overview")

    def _activate_project(self, key: str):
        key = self._key_of(key) if key not in self.projects else key
        if key not in self.projects:
            return
        if key == self.active_key and self.p is not None:
            self._refresh_overview()
            self._refresh_status_bar()
            return
        if self.p is not None:
            self._collect_file_vars_into(self.p)
            if hasattr(self, "search_var"):
                self.p.search_text = self.search_var.get()
            self.config.set_file_cfg(self.p.path, self.p.file_cfg)
        self.active_key = key
        proj = self.projects[key]
        self._apply_project_to_ui(proj)
        self.config.last_srt_path = proj.path
        self._save_config_quiet()

    def _apply_project_to_ui(self, proj: SrtProject):
        self._loading_project = True
        try:
            fc = proj.file_cfg
            self.srt_path_var.set(proj.path)
            self.lang_var.set(fc.text_lang)
            self.start_var.set(str(fc.start_index))
            self.end_var.set(str(fc.end_index))
            self.silence_var.set(str(fc.silence_ms))
            self.original_gap_var.set(fc.gap_mode == audio_merger.GAP_MODE_ORIGINAL)
            self.default_name_var.set(fc.default_role_name)
            self.strict_var.set(bool(fc.strict_duration))
            self.max_speed_var.set(f"{fc.max_speed_factor:.1f}")
            self.short_merge_var.set(bool(fc.short_merge_enabled))
            self.short_merge_chars_var.set(str(fc.short_merge_chars))
            if hasattr(self, "search_var"):
                self.search_var.set(proj.search_text or "")
        finally:
            self._loading_project = False
        self._refresh_role_tree()
        self._refresh_sub_tree()
        self._refresh_default_combo()
        self._refresh_status_bar()
        self._update_action_buttons()
        self._refresh_overview()

    def _collect_file_vars_into(self, proj: SrtProject):
        """把界面上的「配音项」变量写回指定项目（即：配音项跟随字幕文件）"""
        fc = proj.file_cfg
        fc.text_lang = self.lang_var.get()
        fc.start_index = max(0, self._parse_int(self.start_var.get()))
        fc.end_index = max(0, self._parse_int(self.end_var.get()))
        fc.silence_ms = max(0, self._parse_int(self.silence_var.get()))
        fc.gap_mode = (audio_merger.GAP_MODE_ORIGINAL if self.original_gap_var.get()
                       else "MinGap")
        fc.default_role_name = self.default_name_var.get()
        fc.strict_duration = bool(self.strict_var.get())
        fc.max_speed_factor = self._parse_float(self.max_speed_var.get(), 2.0)
        fc.short_merge_enabled = bool(self.short_merge_var.get())
        fc.short_merge_chars = max(0, min(20, self._parse_int(
            self.short_merge_chars_var.get()) or app_config.DEFAULT_SHORT_MERGE["chars"]))
        fc.role_settings = {k: RoleVoiceSetting(enabled=v.enabled, name=v.name)
                            for k, v in proj.role_rows.items()}

    def _close_current_project(self):
        self._close_project(self.active_key)

    def _close_project(self, key: str):
        proj = self.projects.get(key)
        if proj is None:
            return
        if proj.queued and not proj.busy:
            if key in self._dub_queue:
                self._dub_queue.remove(key)
            proj.queued = False
        if proj.busy or proj.poly_busy:
            if not messagebox.askokcancel(
                    "关闭字幕", f"「{proj.name}」正在运行任务，停止并关闭？", parent=self.root):
                return
            if proj.cancel_event:
                proj.cancel_event.set()
            if key == self._playback_key():
                try:
                    self.player.stop_playback()
                except Exception:
                    pass
        was_active = (key == self.active_key)
        self.projects.pop(key, None)
        if key in self.project_order:
            self.project_order.remove(key)
        self._log_for(proj, f"已关闭字幕：{proj.name}（磁盘上的记录与输出保留）")
        if was_active:
            self.active_key = ""
            if self.project_order:
                self._activate_project(self.project_order[-1])
            else:
                self._apply_empty_project_ui()
        else:
            self._refresh_overview()
        self._save_config_quiet()

    # ================= 总览卡片别名（兼容旧调用） =================

    def _refresh_file_tabs(self):
        self._refresh_overview()

    def _playback_key(self) -> str:
        """多文件配音时选中的自动播放文件 key（未选/已关闭时回落当前或首个文件）"""
        want = getattr(self.config, "playback_srt_path", "") or ""
        if want:
            k = self._key_of(want)
            if k in self.projects:
                return k
        if self.active_key in self.projects:
            return self.active_key
        return self.project_order[0] if self.project_order else ""

    def _set_playback_key(self, key: str):
        proj = self.projects.get(key)
        if proj is None:
            return
        self.config.playback_srt_path = proj.path
        if self.p is not None:
            self._collect_file_vars_into(self.p)
        self._sync_projects_to_config()
        app_config.save(self.config)
        self._log(f"自动播放目标已切换为：{proj.name}（多项目同时配音时只播放该文件）")
        self._refresh_overview()

    def _enqueue_autoplay(self, key: str, path: str, index,
                          duration_hint: float) -> None:
        """主线程执行：动态判断自动播放开关与当前播放目标，再把配音加入播放队列。"""
        if not bool(self.autoplay_var.get()):
            return
        if self._playback_key() != key:
            return
        try:
            self.player.add_audio(path, index=index, duration_hint=duration_hint)
        except Exception as e:
            self._append_log(f"自动播放入队失败：{e}")

    # ---------- 播放（手动点播：取消之前的播放，再播当前音频） ----------

    def _merged_output_of(self, proj: SrtProject) -> str:
        """返回该字幕已有的合成音频路径（按格式优先级查 output 目录），没有返回空串。"""
        pref = str(getattr(self.config, "audio_output_format", "wav") or "wav").lower()
        exts = [pref] + [e for e in ("wav", "flac", "mp3", "m4a") if e != pref]
        for ext in exts:
            p = app_paths.output_file_for(proj.path, ext)
            try:
                if p.exists() and p.stat().st_size > 44:
                    return str(p)
            except Exception:
                pass
        return ""

    def _audio_for_index(self, proj: Optional[SrtProject], index: int) -> str:
        """取某条字幕当前的配音音频：优先记录路径，其次按分段缓存目录回退查找。"""
        if proj is None:
            return ""
        try:
            rec = record_service.load(proj.path) or {}
        except Exception:
            rec = {}
        p = rec.get(index) or (proj.record or {}).get(index) or ""
        if p and Path(p).exists():
            return str(p)
        for ext in ("flac", "wav"):
            cand = app_paths.segment_file(proj.path, index, ext)
            try:
                if cand.exists():
                    return str(cand)
            except Exception:
                pass
        return ""

    def _play_single(self, path: str, label: str = "") -> bool:
        p = Path(str(path or ""))
        if not str(path or "").strip() or not p.exists():
            self._log(f"音频文件不存在：{path}")
            return False
        self.player.play_files([(str(p), label or p.name)])
        if label:
            self._log(f"▶ 播放 {label}")
        return True

    def _project_playlist(self, proj: SrtProject):
        """该字幕当前的配音播放列表：优先合成整段音频；无合成或分段更新时按序号播分段。"""
        merged = self._merged_output_of(proj)
        try:
            rec = record_service.load(proj.path) or dict(proj.record or {})
        except Exception:
            rec = dict(proj.record or {})
        segs = []
        seen = set()
        for idx in sorted(rec):
            p = rec[idx]
            if not p or p in seen or not Path(p).exists():
                continue
            seen.add(p)
            segs.append((idx, str(p)))
        if merged:
            try:
                out_m = Path(merged).stat().st_mtime
                newest = max((Path(p).stat().st_mtime for _, p in segs), default=0.0)
            except Exception:
                out_m, newest = 0.0, 0.0
            if not segs or out_m + 1.0 >= newest:
                return [(merged, f"{proj.stem} 合成音频")]
        return [(p, f"{proj.stem} #{idx}") for idx, p in segs]

    def _play_project_audio(self, key: str):
        proj = self.projects.get(key)
        if proj is None:
            return
        files = self._project_playlist(proj)
        if not files:
            self._log_for(proj, "还没有可播放的配音：请先配音或合成音频。")
            return
        self.player.play_files(files)
        if len(files) == 1:
            self._log_for(proj, f"▶ 播放：{files[0][1]}")
        else:
            self._log_for(proj, f"▶ 播放当前配音：{len(files)} 段（按字幕顺序）")

    def _play_current_project_audio(self):
        if self.p is None:
            self._log("请先打开字幕文件。")
            return
        self._play_project_audio(self.p.key)

    def _play_line_audio(self, index: int):
        proj = self.p
        if proj is None:
            return
        path = self._audio_for_index(proj, int(index))
        if not path:
            self._log_for(proj, f"第 {index} 条还没有配音音频。")
            return
        self._play_single(path, f"第 {index} 条")

    # ---------- 清空已完成（配音 + 合成） ----------

    def _is_project_completed(self, proj: Optional[SrtProject]) -> bool:
        """配音 + 合成均已完成：全部条目有音频、合成音频存在且不早于最后一条配音。"""
        if proj is None or proj.busy or proj.queued or proj.poly_busy:
            return False
        if not proj.items or proj.done_count() != len(proj.items):
            return False
        out = self._merged_output_of(proj)
        if not out:
            return False
        try:
            out_m = Path(out).stat().st_mtime
            rec = record_service.load(proj.path) or proj.record or {}
            seg_m = max((Path(p).stat().st_mtime for p in rec.values()
                         if p and Path(p).exists()), default=0.0)
            if seg_m and out_m + 1.0 < seg_m:
                return False
        except Exception:
            pass
        return True

    def _clear_completed_projects(self):
        """把已完成（配音 + 合成）的字幕从总览列表移除（磁盘上的记录与输出保留）。"""
        keys = [k for k in self.project_order
                if k in self.projects and self._is_project_completed(self.projects[k])]
        if not keys:
            self._log("没有已完成（配音 + 合成）的字幕可清空。")
            return
        names = []
        for k in keys:
            proj = self.projects.get(k)
            if proj is None:
                continue
            names.append(proj.name)
            self._log_for(proj, f"已从总览移除（已完成）：{proj.name}（磁盘上的记录与输出保留）")
            self.projects.pop(k, None)
            if k in self.project_order:
                self.project_order.remove(k)
        was_active = self.active_key in keys
        if was_active:
            self.active_key = ""
            if self.project_order:
                self._activate_project(self.project_order[-1])
            else:
                self._apply_empty_project_ui()
        else:
            self._refresh_overview()
        self._log(f"已清空 {len(keys)} 个已完成（配音 + 合成）的字幕："
                  f"{'、'.join(names[:8])}{' 等' if len(names) > 8 else ''}。")
        self._save_config_quiet()

    def _playback_label(self) -> str:
        k = self._playback_key()
        p = self.projects.get(k)
        if p is None:
            return "—"
        cur, pending, played = 0, 0, 0
        try:
            cur, pending, played = self.player.queue_status()
        except Exception:
            pass
        return f"▶ 播放 {p.stem}" + (f"（待播 {pending}）" if pending else "")

    def _refresh_projects_table(self):
        self._refresh_overview()

    def _refresh_status_bar(self):
        proj = self.p
        if proj is None:
            if hasattr(self, "progress"):
                self.progress.set(0.0)
            self.status_var.set("就绪")
            self.rtf_var.set("RTF --")
            if hasattr(self, "d_title_var"):
                self.d_title_var.set("（未选择字幕）")
                self.d_path_var.set("")
                self.d_state_lbl.configure(text="—", fg=UI["muted"], bg="#F1F5F9")
            return
        if hasattr(self, "d_title_var"):
            self.d_title_var.set(proj.name)
            self.d_path_var.set(proj.path)
        st_text, fg, bg = ui_state_style(proj)
        if hasattr(self, "d_state_lbl"):
            self.d_state_lbl.configure(text=st_text, fg=fg, bg=bg)
        total = len(proj.items)
        done = proj.done_count()
        if (proj.busy or proj.poly_busy) and proj.progress_total > 0:
            frac = proj.progress_current / max(1, proj.progress_total)
        else:
            frac = done / total if total else 0.0
        bar_color = (UI["info"] if (proj.busy and "合成" in (proj.status or ""))
                     else UI["success"] if total and done == total else UI["primary"])
        if hasattr(self, "progress"):
            self.progress.set(frac, color=bar_color)
        self.status_var.set(proj.status or "就绪")
        self.rtf_var.set(f"RTF {proj.rtf:.3f}" if proj.rtf > 0 else "RTF --")
        self._update_action_buttons()
        if hasattr(self, "ov_list"):
            self._update_overview_row(proj.key)

    def _first_undone_index(self, project: Optional[SrtProject] = None) -> Optional[int]:
        proj = project or self.p
        if proj is None:
            return None
        for item in sorted(proj.items, key=lambda x: x.index):
            btn_path = proj.record.get(item.index)
            if not (btn_path and Path(btn_path).exists()):
                return item.index
        return None

    def _on_start_var_changed(self, *_):
        """用户手动改动开始序号时打标记，之后不再自动覆盖。"""
        if getattr(self, "_setting_start_var", False) or self._loading_project:
            return
        proj = self.p
        if proj is not None:
            proj.start_manual = True
            proj.file_cfg.start_index = max(0, self._parse_int(self.start_var.get()))
            if getattr(self, "_ui_ready", False):
                self.config.set_file_cfg(proj.path, proj.file_cfg)
                self._schedule_config_save()
                if hasattr(self, "ov_list"):
                    self._update_overview_row(proj.key)

    def _auto_set_start_index(self, project: Optional[SrtProject] = None,
                              force: bool = False) -> bool:
        """字幕未配音完成时，把开始序号自动设为第一个未配音字幕行编号；
        已全部配音完成、或用户手动设置过开始序号时，不修改开始序号。"""
        proj = project or self.p
        if proj is None or not proj.items:
            return False
        if not force and proj.start_manual:
            return False
        first = self._first_undone_index(proj)
        if first is None:
            return False
        if proj.file_cfg.start_index != first:
            proj.file_cfg.start_index = first
            if proj is self.p:
                self._setting_start_var = True
                try:
                    self.start_var.set(str(first))
                finally:
                    self._setting_start_var = False
            self._log_for(proj, f"开始序号自动设为 {first}（第一个未配音的字幕）。")
        return True

    # ================= 韵律断句展示（字幕列表） =================

    def _tts_source_text(self, item) -> str:
        """该条送入韵律/TTS 的文本：手动词典 + 多音字替换结果（与 DubbingService 一致）"""
        res = self.p.poly_results.get(item.index)
        if res is not None:
            return getattr(res, "corrected", "") or ""
        try:
            return self.replacement.replace(item.text or "")
        except Exception:
            return item.text or ""

    def _prosody_signature(self, project: Optional[SrtProject] = None):
        proj = project or self.p
        c = self.config
        items = proj.items if proj is not None else []
        return (str(getattr(c, "prosody_backend", "ernie") or "ernie"),
                bool(c.prosody_enabled), str(c.prosody_dir or ""),
                tuple(c.prosody_actions or ()), tuple(c.prosody_puncts or ()),
                tuple(c.prosody_pause_ms or ()),
                bool(c.mixed_lang_enabled), int(c.mixed_lang_min_letters),
                tuple((it.index, self._tts_source_text(it)) for it in items))

    def _prosody_cell(self, item):
        """返回 (韵律断句展示文本, 是否与原文本不同)"""
        if not self.config.prosody_enabled:
            return "（已关闭）", False
        row = self.p.prosody_rows.get(item.index)
        if row is None:
            return "…", False
        return row

    def _display_status(self, item):
        """极短句合并配音时，标记两行字幕共享同一个音频文件。"""
        base = item.status_text
        if item.done and item.audio_path:
            group = self.p.shared_audio.get(item.audio_path)
            if group and len(group) > 1:
                first = group[0]
                return (f"已完成(合#{first})" if item.index == first
                        else f"合#{first}→已完成")
        return base

    def _rebuild_shared_audio(self) -> None:
        groups: Dict[str, List[int]] = {}
        for idx, path in sorted(self.p.record.items()):
            if path:
                groups.setdefault(path, []).append(idx)
        self.p.shared_audio = {p: idxs for p, idxs in groups.items() if len(idxs) > 1}

    def _sub_matches(self, item, query: str) -> bool:
        return (query in (item.text or "").lower()
                or query in (item.role or "").lower()
                or query in str(item.index))

    def _on_sub_search(self) -> None:
        self._refresh_sub_tree()
        if self.p is not None and self.p.search_matches:
            iid = str(self.p.search_matches[0])
            if self.sub_tree.exists(iid):
                self.sub_tree.selection_set(iid)
                self.sub_tree.see(iid)

    def _jump_sub_search(self, delta: int) -> None:
        if self.p is None:
            return
        matches = self.p.search_matches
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
        res = self.p.poly_results.get(item.index)
        poly_text = ""
        if res is not None and res.changes:
            poly_text = "、".join(f"{c.char}→{c.replacement}" for c in res.changes)
        pros_text, _ = self._prosody_cell(item)
        return (item.index, item.start_text, item.end_text, item.role,
                item.text.replace("\n", " "), pros_text, poly_text,
                self._display_status(item),
                "▶" if (item.done and item.audio_path) else "")

    def _row_tags(self, item):
        res = self.p.poly_results.get(item.index)
        poly = bool(res is not None and res.changes)
        _, pros = self._prosody_cell(item)
        if poly and pros:
            return ("poly_prosody_changed",)
        if poly:
            return ("poly_changed",)
        if pros:
            return ("prosody_changed",)
        return ()

    def _start_prosody_worker(self, token: int,
                              project: Optional[SrtProject] = None) -> None:
        """后台逐条计算韵律断句展示（模型推理放线程，避免卡界面）"""
        proj = project or self.p
        if proj is None:
            return
        rows = [(it.index, self._tts_source_text_for(proj, it)) for it in proj.items]
        cfg = copy.copy(self.config)

        def worker():
            batch = {}
            try:
                for n, (idx, txt) in enumerate(rows):
                    if token != proj.prosody_token:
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
                        self._ui_queue.put(("prosody_rows", (proj.key, token, batch)))
                        batch = {}
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _tts_source_text_for(self, proj: SrtProject, item) -> str:
        res = proj.poly_results.get(item.index)
        if res is not None:
            return getattr(res, "corrected", "") or ""
        try:
            return self.replacement.replace(item.text or "")
        except Exception:
            return item.text or ""

    def _apply_prosody_rows(self, key: str, token: int, batch: Dict[int, tuple]) -> None:
        proj = self.projects.get(key)
        if proj is None or token != proj.prosody_token:
            return
        proj.prosody_rows.update(batch)
        if proj is not self.p:
            return
        current = {it.index: it for it in proj.items}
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
        """全局设置保存后：刷新韵律状态 / 应用自动播放与引擎池配置；
        只有韵律/中英混读等配置真正变化时才重算断句展示，其它设置不会清空多音字/韵律结果。"""
        self._refresh_prosody_state()
        if self.p is not None and self.p.items:
            self._refresh_sub_tree()
        try:
            self.player.set_enabled(bool(self.autoplay_var.get()))
        except Exception:
            pass
        try:
            size = max(1, min(4, int(getattr(self.config, "engine_pool_size", 2) or 2)))
            before = engine_bridge.pool_status()
            after = engine_bridge.configure_pool(
                size=size, model_dir=self._resolve_model_dir(self.config.model_dir),
                talker_gguf=getattr(self.config, "talker_gguf", ""))
            if after["size"] != before["size"]:
                self._log(f"引擎池并发数已设为 {after['size']} 路：下次加载模型或开始配音时生效。")
            limit = self._max_dub_tasks()
            if limit != getattr(self, "_task_limit_cache", None):
                self._task_limit_cache = limit
                self._log(f"同时最多进行任务数已设为 {limit} 个：超出自动排队，完成一个自动开始下一个。")
            self._pump_dub_queue()
            self._sync_model_state(force=True)
        except Exception:
            pass
        self._refresh_overview()
        self._refresh_status_bar()
        model_dir = self._resolve_model_dir(self.config.model_dir)
        want = engine_bridge.resolve_talker_gguf(model_dir, self.config.talker_gguf)
        loaded = engine_bridge.current_talker()
        if loaded and loaded != want:
            self._log(f"Talker 已切换为 {want}：下次加载模型或开始配音时自动重建引擎。")

    def _on_dub_option_toggle(self, which: str) -> None:
        """「按原字幕留白 / 严格匹配时长」开关：写回当前字幕文件的配音项"""
        if self.p is None:
            return
        self._collect_file_vars_into(self.p)
        self.config.set_file_cfg(self.p.path, self.p.file_cfg)
        self._schedule_config_save()
        if which == "gap":
            on = bool(self.original_gap_var.get())
            self._log_for(self.p, "按原字幕间隔留白：" + ("已开启（合成音频时按原字幕空档对齐）"
                                                      if on else "已关闭（合成时每段之间用固定静音）"))
        elif which == "strict":
            on = bool(self.strict_var.get())
            self._log_for(self.p, "严格匹配字幕时长：" + ("已开启（配音时自动变速/截断到字幕时长）"
                                                   if on else "已关闭（保留 TTS 原始时长）"))
        self._refresh_status_bar()

    def _refresh_sub_tree(self):
        self.sub_tree.delete(*self.sub_tree.get_children())
        proj = self.p
        if proj is None:
            if hasattr(self, "search_count_var"):
                self.search_count_var.set("")
            self._update_action_buttons()
            return
        proj.rebuild_shared_audio()
        sig = self._prosody_signature(proj)
        if sig != proj.prosody_sig:
            proj.prosody_sig = sig
            proj.prosody_rows = {}
            proj.prosody_token += 1
            if proj.items and self.config.prosody_enabled:
                self._start_prosody_worker(proj.prosody_token, proj)
        q = (self.search_var.get() if hasattr(self, "search_var") else "").strip().lower()
        proj.search_text = q
        matches = []
        for item in proj.items:
            if q and not self._sub_matches(item, q):
                continue
            matches.append(item.index)
            self.sub_tree.insert("", END, iid=str(item.index),
                                 values=self._row_values(item), tags=self._row_tags(item))
        proj.search_matches = matches
        if hasattr(self, "search_count_var"):
            self.search_count_var.set(f"{len(matches)} 条匹配" if q else "")
        self._update_action_buttons()

    def _clear_poly_results(self, log: bool = False) -> None:
        """清空所有项目的多音字替换结果（字幕/手动词典/白名单真正变更后才调用）。"""
        had_any = False
        for proj in self.projects.values():
            if proj.poly_results:
                had_any = True
            proj.poly_results = {}
            proj.poly_dict_sig = None
            proj.poly_then_dub = False
        try:
            self._dict_snapshot = tuple(sorted(self.replacement._dict.items()))
            self._whitelist_snapshot = tuple(load_whitelist())
        except Exception:
            pass
        if self.p is not None and hasattr(self, "sub_tree"):
            self._refresh_sub_tree()
        if log and had_any:
            self._log("字幕或手动词典已变更，多音字替换结果已清空，请重新点击『多音字替换』。")

    # ================= 字幕条目直接编辑 =================

    def _on_sub_double(self, event):
        col = self.sub_tree.identify_column(event.x)
        iid = self.sub_tree.identify_row(event.y)
        if not iid or col not in ("#4", "#5"):
            return
        item = next((it for it in self.p.items if str(it.index) == iid), None)
        if item is None:
            return
        if not self.p.path or not Path(self.p.path).exists():
            messagebox.showwarning("提示", "源字幕文件不存在，无法写回。")
            return
        SubtitleEditDialog(
            self.root, item.index, item.role, item.text,
            get_roles(self.p.items),
            "role" if col == "#4" else "text",
            lambda role, text, idx=item.index: self._save_sub_edit(idx, role, text),
        )

    def _on_sub_click(self, event):
        """字幕列表「试听」列（#9）：点击即取消之前的播放并播放该条当前配音。"""
        try:
            if self.sub_tree.identify("region", event.x, event.y) != "cell":
                return None
            if self.sub_tree.identify_column(event.x) != "#9":
                return None
            iid = self.sub_tree.identify_row(event.y)
            if not iid:
                return None
            self._play_line_audio(int(iid))
            return "break"
        except Exception:
            return None

    def _save_sub_edit(self, index: int, role: str, text: str):
        try:
            ok = update_item(self.p.path, index, role, text)
        except Exception as e:
            messagebox.showerror("错误", f"写回字幕文件失败：{e}")
            return
        if not ok:
            messagebox.showerror("错误", f"未在源文件中找到第 {index} 条字幕。")
            return
        item = next((it for it in self.p.items if it.index == index), None)
        if item is None:
            return
        old_role = item.role
        item.role = role
        item.text = text
        # 内容已改，旧配音分段失效
        old_audio = self.p.record.pop(index, None)
        if old_audio:
            try:
                Path(old_audio).unlink(missing_ok=True)
            except Exception:
                pass
        item.done = False
        item.audio_path = ""
        if self.p.poly_results.pop(index, None) is not None:
            self._log(f"第 {index} 条文本已修改，其多音字替换结果已清除，需重新替换。")
        record_service.save(self.p.path, self.p.items)
        if old_role != role:
            if role not in self.p.role_rows:
                saved = self.p.file_cfg.role_settings.get(role)
                if saved is not None:
                    self.p.role_rows[role] = RoleVoiceSetting(saved.enabled, saved.name)
                else:
                    self.p.role_rows[role] = RoleVoiceSetting(
                        True, self._guess_voice_for_role(
                            role, default_name=self.p.file_cfg.default_role_name))
            self._refresh_role_tree()
            self._collect_file_vars_into(self.p)
            self.config.set_file_cfg(self.p.path, self.p.file_cfg)
            app_config.save(self.config)
        self._refresh_sub_tree()
        if self.video_srt_path == self.p.path:
            self.video_items = list(self.p.items)
            self._refresh_video_tree()
        self._log(f"第 {index} 条已更新并写回 {self.p.path}（旧配音已清除，需重新配音）。")

    # ================= 角色映射 / 声音选择 =================

    def _refresh_role_tree(self):
        self.role_tree.delete(*self.role_tree.get_children())
        if self.p is None:
            return
        for role, setting in self.p.role_rows.items():
            enabled_text = "✓" if setting.enabled else "✗"
            self.role_tree.insert("", END, iid=role,
                                  values=(role, enabled_text, setting.name))

    def _refresh_default_combo(self):
        names = [r.name for r in self.ref_audios]
        combo = getattr(self, "_default_combo", None)
        if combo is not None:
            try:
                combo.configure(values=names)
            except Exception:
                pass
        if self.default_name_var.get() not in names:
            was = self._loading_project
            self._loading_project = True
            try:
                self.default_name_var.set("")
            finally:
                self._loading_project = was

    def _guess_voice_for_role(self, role: str, default_name: Optional[str] = None) -> str:
        names = [r.name for r in self.ref_audios]
        if not names:
            return ""
        if role in names:
            return role
        for name in names:
            if role and (role in name or name in role):
                return name
        dn = self.config.default_role_name if default_name is None else default_name
        if role == "默认" and dn in names:
            return dn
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
        if self.p is None:
            return
        setting = self.p.role_rows.get(role)
        if setting is None:
            return
        setting.enabled = not setting.enabled
        self._refresh_role_tree()
        self._save_config_quiet()

    def _open_voice_picker(self, role: str):
        proj = self.p
        if proj is None:
            return
        setting = proj.role_rows.get(role)
        if setting is None:
            return
        names = [r.name for r in self.ref_audios]
        if not names:
            messagebox.showinfo("提示", "还没有参考音频，请先点『管理参考音频…』添加。")
            return
        key = proj.key
        VoicePicker(self.root, names, setting.name,
                    lambda v, k=key: self._on_role_voice_selected(role, v, k))

    def _on_role_voice_selected(self, role: str, voice_name: str,
                                key: Optional[str] = None):
        proj = self.projects.get(key) if key else self.p
        if proj is None:
            return
        setting = proj.role_rows.get(role)
        if setting is None:
            return
        setting.name = voice_name
        if proj is self.p:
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

    def _range_items(self, project: Optional[SrtProject] = None) -> List[SubtitleItem]:
        """指定项目当前配音区间内的字幕（起始/结束规则与 DubbingService 保持一致）"""
        proj = project or self.p
        if proj is None:
            return []
        if proj is self.p:
            self._collect_file_vars_into(proj)
        fc = proj.file_cfg
        return proj.range_items(fc.start_index, fc.end_index)

    def _run_polyphone_replace(self, then_dub: bool = False) -> None:
        """「多音字替换」按钮（当前字幕文件）：只生成替换结果并刷新字幕列表，不触发配音"""
        proj = self.p
        if proj is None:
            return
        if proj.busy or proj.poly_busy:
            return
        if not proj.path or not Path(proj.path).exists():
            messagebox.showwarning("提示", "请先打开字幕文件。", parent=self.root)
            return
        rng = self._range_items(proj)
        if not rng:
            messagebox.showwarning("提示", "当前区间内没有字幕。", parent=self.root)
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        poly_dir = self._resolve_polyphone_dir()
        replacement = self.replacement
        indexes = [it.index for it in rng]
        texts = [replacement.replace(it.text) if it.text else "" for it in rng]
        key = proj.key
        proj.poly_then_dub = then_dub
        proj.poly_busy = True
        proj.status = "多音字替换中…"
        self._update_action_buttons()
        self._refresh_file_tabs()
        self._refresh_projects_table()
        self._log_for(proj, f"开始多音字替换：区间 {indexes[0]}-{indexes[-1]}，共 {len(indexes)} 条…")

        def worker():
            try:
                t0 = time.perf_counter()
                corrector = PolyphoneCorrector(poly_dir)
                results = corrector.correct(texts)
                elapsed = time.perf_counter() - t0
                self._ui_queue.put(("poly_done", (key, indexes, results, elapsed)))
            except Exception as e:
                self._ui_queue.put(("poly_failed", (key, str(e))))

        threading.Thread(target=worker, daemon=True).start()

    def _batch_poly_replace(self, keys: List[str], then_dub_keys: List[str]) -> None:
        """批量多音字替换（多个未替换的文件），全部完成后自动继续批量配音"""
        jobs = []
        for key in keys:
            proj = self.projects.get(key)
            if proj is None or proj.busy or proj.poly_busy:
                continue
            rng = self._range_items(proj)
            if not rng:
                continue
            indexes = [it.index for it in rng]
            texts = [self.replacement.replace(it.text) if it.text else "" for it in rng]
            proj.poly_busy = True
            proj.poly_then_dub = False
            proj.status = "多音字替换中…"
            jobs.append((key, indexes, texts))
        if not jobs:
            self._start_projects_dub(then_dub_keys, single=False)
            return
        poly_dir = self._resolve_polyphone_dir()
        self._batch_poly_pending = len(jobs)
        self._batch_poly_dub_keys = list(then_dub_keys or [])
        self._log(f"开始批量多音字替换：{len(jobs)} 个字幕文件…")
        self._refresh_file_tabs()
        self._refresh_projects_table()

        def worker():
            try:
                corrector = PolyphoneCorrector(poly_dir)
                for key, indexes, texts in jobs:
                    t0 = time.perf_counter()
                    try:
                        results = corrector.correct(texts)
                    except Exception as e:
                        self._ui_queue.put(("poly_failed", (key, str(e))))
                        continue
                    elapsed = time.perf_counter() - t0
                    self._ui_queue.put(("poly_done", (key, indexes, results, elapsed)))
            except Exception as e:
                self._ui_queue.put(("poly_batch_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_poly_results(self, key: str, indexes: List[int],
                            results: List[SentenceCorrection], elapsed: float) -> None:
        proj = self.projects.get(key)
        if proj is None:
            return
        current = {it.index: it for it in proj.items}
        n_changes = n_sent = n_low = skipped = 0
        for idx, res in zip(indexes, results):
            it = current.get(idx)
            if it is None or self.replacement.replace(it.text) != res.original:
                skipped += 1   # 替换期间字幕被改动/删除，结果作废
                continue
            proj.poly_results[idx] = res
            n_changes += len(res.changes)
            n_low += len(res.low_conf)
            if res.changes:
                n_sent += 1
            line = format_change_log(idx, res)
            if line:
                self._log_for(proj, line)
        proj.poly_dict_sig = self._dict_snapshot
        proj.poly_busy = False
        proj.status = "配音中…" if proj.busy else "就绪"
        if proj is self.p:
            self._refresh_sub_tree()
        self._log_for(proj, f"多音字替换完成：{n_sent} 句共替换 {n_changes} 处，"
                            f"低置信度未改 {n_low} 处（耗时 {elapsed:.1f}s）。")
        if skipped:
            self._log_for(proj, f"多音字替换：{skipped} 条字幕在替换期间被修改，结果已忽略。")
        self._refresh_file_tabs()
        self._refresh_projects_table()
        if proj is self.p:
            self._update_action_buttons()
        if proj.poly_then_dub:
            proj.poly_then_dub = False
            self._start_projects_dub([key], single=True)

    # ================= 配音 / 合成 =================

    def _proj_cfg_for_run(self, proj: SrtProject):
        """构造送给 DubbingService 的配置：全局设置取当前配置，配音项取该项目自己的"""
        cfg = copy.deepcopy(self.config)
        fc = proj.file_cfg
        cfg.text_lang = fc.text_lang
        cfg.start_index = fc.start_index
        cfg.end_index = fc.end_index
        cfg.default_role_name = fc.default_role_name
        cfg.strict_duration = bool(fc.strict_duration)
        cfg.max_speed_factor = float(fc.max_speed_factor)
        cfg.silence_ms = int(fc.silence_ms)
        cfg.gap_mode = fc.gap_mode
        cfg.short_merge_enabled = bool(fc.short_merge_enabled)
        cfg.short_merge_chars = int(fc.short_merge_chars)
        cfg.role_settings = {k: RoleVoiceSetting(enabled=v.enabled, name=v.name)
                             for k, v in proj.role_rows.items()}
        return cfg

    # ---------- 配音任务调度（并发上限 + 排队） ----------

    def _max_dub_tasks(self) -> int:
        try:
            return max(1, min(8, int(getattr(self.config, "max_concurrent_tasks", 2) or 2)))
        except Exception:
            return 2

    def _start_projects_dub(self, keys: List[str], single: bool = False) -> None:
        """把一个或多个字幕文件加入配音任务队列，并按「同时最多进行任务数」启动。

        已在运行/排队/多音字替换中的文件跳过；并发名额满时显示『排队中』，
        任一任务结束后自动启动队列里的下一个。随时可追加新的字幕配音。
        """
        self._read_ui_to_config()
        app_config.save(self.config)
        live_keys = []
        for key in keys:
            proj = self.projects.get(key)
            if (proj is None or proj.busy or proj.queued or proj.poly_busy
                    or not proj.items):
                continue
            live_keys.append(key)
        if not live_keys:
            return
        autoplay = bool(self.autoplay_var.get())
        self.player.set_enabled(autoplay)
        # 自动播放目标：单个启动时切到该文件（即使原目标正在运行），
        # 批量启动时保留原目标（若它在本次任务中或仍在运行/排队），否则取首个。
        play_key = self._playback_key()
        play_proj = self.projects.get(play_key)
        target_busy = bool(play_proj and (play_proj.busy or play_proj.queued))
        if single and len(live_keys) == 1:
            if play_key != live_keys[0]:
                self.config.playback_srt_path = self.projects[live_keys[0]].path
                app_config.save(self.config)
                self._log(f"自动播放目标已切换为：{self.projects[live_keys[0]].name}")
        elif play_key not in live_keys and not target_busy:
            self.config.playback_srt_path = self.projects[live_keys[0]].path
            app_config.save(self.config)
        if not engine_bridge.is_loaded():
            self.model_state_var.set("模型 加载中…")
            self.load_btn.configure(state=DISABLED)
        limit = self._max_dub_tasks()
        pool_size = max(1, min(4, int(getattr(self.config, "engine_pool_size", 2) or 2)))
        free = max(0, limit - len(self._dub_running))
        will_run = min(free, len(live_keys))
        n_wait = len(live_keys) - will_run
        msg = (f"加入配音任务 {len(live_keys)} 个：同时最多 {limit} 个任务、"
               f"引擎池 {pool_size} 路并发")
        if n_wait > 0:
            msg += f"；{will_run} 个开始运行，{n_wait} 个排队等待"
        self._log(msg + "。")
        for key in live_keys:
            if key not in self._dub_queue:
                self._dub_queue.append(key)
            proj = self.projects[key]
            proj.queued = True
            proj.status = "排队中…"
        self._pump_dub_queue()
        self._refresh_file_tabs()
        self._refresh_projects_table()
        if self.p is not None:
            self._refresh_status_bar()
            self._update_action_buttons()

    def _pump_dub_queue(self) -> None:
        """按并发上限从队列取出任务启动（由启动 / 任务结束 / 设置变更触发）。"""
        started = 0
        while self._dub_queue and len(self._dub_running) < self._max_dub_tasks():
            key = self._dub_queue.pop(0)
            proj = self.projects.get(key)
            if proj is None:
                continue
            proj.queued = False
            if not proj.items or proj.busy or proj.poly_busy:
                if not proj.busy and not proj.poly_busy:
                    proj.status = "就绪"
                continue
            self._launch_dub_task(key)
            started += 1
        if started:
            self._refresh_overview()

    def _launch_dub_task(self, key: str) -> None:
        """为一个字幕文件真正启动配音线程（占用一个并发任务名额）。"""
        proj = self.projects[key]
        autoplay = bool(self.autoplay_var.get())
        play_key = self._playback_key()
        if not autoplay:
            play_txt = "关闭（自动播放已关闭）"
        elif key == play_key:
            play_txt = "开启"
        else:
            play_txt = "关闭（非自动播放目标，可在卡片上点『自动播放』切换）"
        proj.busy = True
        proj.queued = False
        proj.cancel_event = threading.Event()
        proj.progress_current = 0
        proj.progress_total = len(self._range_items(proj))
        proj.rtf = 0.0
        proj.issue_count = 0
        proj.status = "配音中…"
        cfg = self._proj_cfg_for_run(proj)
        items_snapshot = list(proj.items)
        srt = proj.path
        replacement = self.replacement
        # 自动播放出口：动态判断该文件当前是否为「自动播放目标」
        player = _ProjectAudioSink(self, key) if autoplay else None
        cancel = proj.cancel_event
        model_dir = self._resolve_model_dir(cfg.model_dir)
        poly_snapshot = dict(proj.poly_results)
        svc = DubbingService()
        svc.on_log = lambda msg, k=key: self._ui_queue.put(("log", (k, msg)))
        svc.on_issue = (lambda msg, audio=None, index=None, k=key:
                        self._ui_queue.put(("issue", (k, msg, audio, index))))
        svc.on_progress = lambda prog, k=key: self._ui_queue.put(("progress", (k, prog)))
        svc.on_error = lambda prog, k=key: self._ui_queue.put(("svc_error", (k, prog.message)))
        self._log_for(proj, f"开始配音任务（{proj.stem}）：音频播放={play_txt}")

        def worker(svc=svc, srt=srt, items=items_snapshot, cfg=cfg,
                   replacement=replacement, player=player, cancel=cancel,
                   model_dir=model_dir, poly=poly_snapshot, k=key):
            try:
                svc.run(srt, items, cfg, replacement,
                        player=player, cancel_event=cancel,
                        model_dir=model_dir, polyphone_results=poly)
                self._ui_queue.put(("dub_done", k))
            except InterruptedError:
                self._ui_queue.put(("log", (k, "配音已停止。")))
                self._ui_queue.put(("dub_done", k))
            except Exception as e:
                self._ui_queue.put(("issue", (k, f"配音异常：{e}", None, None)))
                self._ui_queue.put(("dub_done", k))

        self._dub_running.append(key)
        threading.Thread(target=worker, daemon=True).start()

    def _dub(self):
        """「开始配音」按钮：当前激活的字幕文件"""
        proj = self.p
        if proj is None:
            self._log("请先打开字幕文件。")
            return
        if proj.busy or proj.poly_busy:
            return
        if proj.queued:
            self._log_for(proj, "该字幕已在排队中，等待前面的任务完成后自动开始。")
            return
        if not proj.path or not Path(proj.path).exists():
            self._log("请先打开字幕文件。")
            return
        # 未配音完成时自动从第一个未配音字幕开始
        self._read_ui_to_config()
        app_config.save(self.config)
        if not proj.items:
            self._log_for(proj, "字幕为空。")
            return
        self._auto_set_start_index(proj)
        rng = self._range_items(proj)
        missing = [it for it in rng if it.index not in proj.poly_results]
        if missing:
            ans = messagebox.askyesnocancel(
                "多音字替换",
                f"「{proj.name}」当前区间还有 {len(missing)} 条字幕未进行多音字替换。\n\n"
                "是：先执行多音字替换，再开始配音\n"
                "否：不替换直接配音\n"
                "取消：返回",
                parent=self.root)
            if ans is None:
                return
            if ans:
                self._run_polyphone_replace(then_dub=True)
                return
        self._start_projects_dub([proj.key], single=True)

    def _dub_checked_projects(self):
        """「开始所选」：总览中勾选的所有字幕文件（引擎池并发执行）"""
        if not self.projects:
            self._log("请先打开字幕文件。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        keys = [k for k in self.project_order
                if self.projects[k].checked and not self.projects[k].busy
                and not self.projects[k].queued
                and not self.projects[k].poly_busy and self.projects[k].items]
        if not keys:
            messagebox.showinfo("提示", "没有可开始的字幕文件：请先勾选（或等待运行中的任务结束）。",
                                parent=self.root)
            return
        missing_keys = []
        n_missing = 0
        for k in keys:
            proj = self.projects[k]
            rng = self._range_items(proj)
            miss = [it for it in rng if it.index not in proj.poly_results]
            if miss:
                missing_keys.append(k)
                n_missing += len(miss)
        if missing_keys:
            ans = messagebox.askyesnocancel(
                "多音字替换",
                f"所选 {len(keys)} 个文件中，有 {len(missing_keys)} 个文件（共 {n_missing} 条字幕）"
                "未进行多音字替换。\n\n"
                "是：先执行多音字替换，完成后再开始配音\n"
                "否：不替换直接配音\n"
                "取消：返回",
                parent=self.root)
            if ans is None:
                return
            if ans:
                self._batch_poly_replace(missing_keys, keys)
                return
        self._start_projects_dub(keys, single=False)

    def _stop(self):
        proj = self.p
        if proj is not None:
            if proj.queued and not proj.busy and proj.key in self._dub_queue:
                self._dub_queue.remove(proj.key)
                proj.queued = False
                proj.status = "就绪"
                self._log_for(proj, "已取消排队。")
            if proj.cancel_event:
                proj.cancel_event.set()
            proj.status = "正在停止…"
        try:
            self.player.stop_playback()
        except Exception:
            pass
        if hasattr(self, "ov_list"):
            self._refresh_overview()
            self._refresh_status_bar()
            self._update_action_buttons()

    def _stop_checked_projects(self):
        stopped = 0
        dequeued = 0
        for key in list(self._dub_queue):
            proj = self.projects.get(key)
            if proj is not None and proj.checked and proj.queued and not proj.busy:
                self._dub_queue.remove(key)
                proj.queued = False
                proj.status = "就绪"
                self._log_for(proj, "已取消排队。")
                dequeued += 1
        for key in self.project_order:
            proj = self.projects[key]
            if proj.checked and (proj.busy or proj.poly_busy):
                if proj.cancel_event:
                    proj.cancel_event.set()
                proj.status = "正在停止…"
                stopped += 1
        try:
            self.player.stop_playback()
        except Exception:
            pass
        if stopped:
            self._log(f"已请求停止 {stopped} 个字幕文件的任务。")
        if dequeued:
            self._log(f"已取消 {dequeued} 个排队中的任务。")
        self._refresh_overview()
        self._update_action_buttons()

    def _start_merge_for(self, key: str, auto: bool = False) -> bool:
        """为指定字幕文件启动音频合成。auto=True 为配音完成后自动触发（不弹完成对话框）。"""
        proj = self.projects.get(key)
        if proj is None:
            return False
        if proj.busy or proj.poly_busy:
            if auto:
                self._log_for(proj, "自动合成跳过：该文件仍有任务在运行。")
            return False
        if not auto:
            self._read_ui_to_config()
            app_config.save(self.config)
        record = proj.record or record_service.load(proj.path)
        if not record:
            self._log_for(proj, "自动合成跳过：没有可合成的记录。" if auto
                          else "没有可合成的记录，请先配音或导入记录。")
            return False
        proj.busy = True
        proj.cancel_event = threading.Event()
        proj.status = "自动合成中…" if auto else "合成音频中…"
        self._refresh_status_bar()
        self._update_action_buttons()
        self._refresh_overview()
        cfg = self._proj_cfg_for_run(proj)
        srt = proj.path
        items_snapshot = list(proj.items)
        cancel = proj.cancel_event
        tag = "自动" if auto else ""

        def worker():
            try:
                output, mapping, count = audio_merger.merge(
                    srt, items_snapshot, record,
                    ffmpeg_path=cfg.ffmpeg_path,
                    silence_ms=cfg.silence_ms,
                    gap_mode=cfg.gap_mode,
                    log=lambda msg: self._ui_queue.put(("log", (key, msg))),
                    on_issue=lambda msg, audio=None, index=None: self._ui_queue.put(
                        ("issue", (key, msg, audio, index))),
                    output_format=getattr(cfg, "audio_output_format", "wav"),
                    output_bitrate=getattr(cfg, "audio_output_bitrate", "192k"),
                )
                self._ui_queue.put(("log", (key, f"{tag}合成完成：{output}（{count} 段）")))
                self._ui_queue.put(("log", (key, f"时间轴映射表：{mapping}")))
                self._ui_queue.put(("merge_done", (key, (output, mapping), auto)))
            except InterruptedError:
                self._ui_queue.put(("log", (key, f"{tag}合成已停止。")))
                self._ui_queue.put(("merge_done", (key, None, auto)))
            except Exception as e:
                self._ui_queue.put(("issue", (key, f"{tag}合成失败：{e}")))
                self._ui_queue.put(("merge_done", (key, None, auto)))

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _merge(self):
        proj = self.p
        if proj is None:
            self._log("请先打开字幕文件。")
            return
        self._start_merge_for(proj.key, auto=False)

    def _import_rec(self):
        path = filedialog.askopenfilename(
            title="选择 .rec 记录文件",
            filetypes=[("记录文件", "*.rec"), ("所有文件", "*.*")])
        if not path:
            return
        if self.p is None:
            self._log("请先打开字幕文件。")
            return
        try:
            self.p.record = record_service.import_file(path)
            for item in self.p.items:
                p = self.p.record.get(item.index)
                item.done = bool(p) and Path(p).exists()
                if item.done:
                    item.audio_path = p
            self._refresh_sub_tree()
            self._auto_set_start_index()
            self._log(f"已导入记录：{path}（{len(self.p.record)} 条）")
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
            target = self.projects.get(self._playback_key()) if self.projects else None
            tip = (f"多项目同时配音时只播放「{target.name}」，可在总览卡片上点『自动播放』切换。"
                   if target is not None else "")
            self._log("已开启自动播放：配音完成的音频将逐条入队，播完一条再切下一条。" + tip)
        else:
            self._log("已关闭自动播放并停止当前播放。")
        self._refresh_overview()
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
        key = self._load_srt(path, activate=True)
        if key:
            self._open_detail(key)
        self._log(f"已把生成的字幕加载并打开详情：{path}")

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

    def _video_choose_dir(self):
        """把选中角色关联到一个片段目录（AI 剪辑产出的 spkX 目录等，目录内视频按文件名顺序轮换使用）"""
        sel = self.video_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选择一个角色。")
            return
        role = sel[0]
        setting = self.video_rows.get(role)
        if setting is None:
            return
        folder = filedialog.askdirectory(
            title=f"为角色「{role}」选择片段目录（目录内视频按文件名顺序轮换使用）")
        if folder:
            setting.video_path = folder
            self._refresh_video_tree()
            self._save_config_quiet()
            self.video_tree.selection_set(role)
            self._log(f"角色「{role}」已关联片段目录：{folder}")

    # ---------- AI 剪辑：从一段视频剪出每个说话人的片段 ----------

    def _open_ai_edit_dialog(self):
        try:
            self._read_ui_to_config()
        except Exception:
            pass
        c = self.config
        win = tb.Toplevel(title="AI 剪辑")
        win.transient(self.root)
        _center_over(win, self.root, 760, 900)
        win.columnconfigure(1, weight=1)

        ai_video_var = tb.StringVar(value="")
        _mode = str(getattr(c, "ai_edit_mode", "vision") or "vision")
        if _mode not in _AI_MODE_LABELS:
            _mode = "vision"
        ai_mode_var = tb.StringVar(value=_AI_MODE_LABELS[_mode])
        ai_min_var = tb.StringVar(value=f"{float(getattr(c, 'ai_edit_clip_min', 3.0) or 3.0):g}")
        ai_max_var = tb.StringVar(value=f"{float(getattr(c, 'ai_edit_clip_max', 12.0) or 12.0):g}")
        ai_spk_var = tb.StringVar(value="0")
        ai_ads_var = tb.BooleanVar(value=bool(getattr(c, "ai_edit_filter_ads", True)))
        ai_llm_var = tb.BooleanVar(value=bool(getattr(c, "ai_edit_use_llm", False)))
        ai_api_var = tb.StringVar(value=str(getattr(c, "ai_edit_vision_api", "") or
                                             video_vision_editor.DEFAULT_API))
        ai_model_var = tb.StringVar(value=str(getattr(c, "ai_edit_vision_model", "") or ""))
        _tsec = float(getattr(c, "ai_edit_target_sec", 0.0) or 0.0)
        ai_target_var = tb.StringVar(value=(f"{_tsec / 60.0:g}" if _tsec > 0 else "0"))
        ai_targets_var = tb.StringVar(value=str(getattr(c, "ai_edit_target_speakers", "") or ""))
        ai_srt_var = tb.StringVar(value=str(getattr(c, "ai_edit_srt", "") or ""))
        ai_skip_in_var = tb.StringVar(value=f"{float(getattr(c, 'ai_edit_skip_intro_sec', 0.0) or 0.0):g}")
        ai_skip_out_var = tb.StringVar(value=f"{float(getattr(c, 'ai_edit_skip_outro_sec', 0.0) or 0.0):g}")
        ai_auto_intro_var = tb.BooleanVar(value=bool(getattr(c, "ai_edit_auto_skip_intro", True)))
        ai_over_var = tb.StringVar(value=f"{float(getattr(c, 'ai_edit_target_over_sec', 60.0) or 0.0):g}")
        ai_batch_var = tb.StringVar(value=str(max(1, int(getattr(c, "ai_edit_vision_batch", 9) or 9))))

        tb.Label(win, text=("给一个视频，AI 剪出每个说话人的片段（每人一个子目录，并在 合集/ 下合并成一个长片），可直接作为视频合成的角色素材。"
                            "有音轨可走本地语音识别（ASR）；没有音轨走本地视觉大模型——看画面判断谁在说话，"
                            "并剔除有广告/推广元素（二维码、促销字幕、赞助画面等）的镜头。"),
                 foreground="#456b5f", justify=LEFT, wraplength=700).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(14, 10))

        tb.Label(win, text="视频文件").grid(row=1, column=0, sticky="w", padx=(16, 8), pady=4)
        tb.Entry(win, textvariable=ai_video_var, bootstyle="light").grid(
            row=1, column=1, sticky="ew", pady=4)

        def browse():
            fp = filedialog.askopenfilename(
                title="选择要剪辑的视频", parent=win,
                filetypes=[("视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m4v"),
                           ("所有文件", "*.*")])
            if fp:
                ai_video_var.set(fp)

        tb.Button(win, text="选择…", width=8, bootstyle="primary-outline",
                  command=browse).grid(row=1, column=2, padx=(8, 16), pady=4)

        tb.Label(win, text="剪辑方式").grid(row=2, column=0, sticky="w", padx=(16, 8), pady=4)
        mode_box = tb.Frame(win)
        mode_box.grid(row=2, column=1, columnspan=2, sticky="w", pady=4)
        tb.Combobox(mode_box, textvariable=ai_mode_var, state="readonly",
                    values=[_AI_MODE_LABELS["vision"], _AI_MODE_LABELS["auto"],
                            _AI_MODE_LABELS["asr"], _AI_MODE_LABELS["srt"]],
                    width=38).pack(side=LEFT)
        tb.Label(mode_box, text="（默认视觉：不检测音轨、直接用视觉模型）",
                 foreground="#5b8578").pack(side=LEFT, padx=(10, 0))

        tb.Label(win, text="片段长度（秒）").grid(row=3, column=0, sticky="w", padx=(16, 8), pady=4)
        len_box = tb.Frame(win)
        len_box.grid(row=3, column=1, columnspan=2, sticky="w", pady=4)
        tb.Label(len_box, text="最短").pack(side=LEFT)
        tb.Entry(len_box, textvariable=ai_min_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 14))
        tb.Label(len_box, text="最长").pack(side=LEFT)
        tb.Entry(len_box, textvariable=ai_max_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 14))
        tb.Label(len_box, text="（说话段超过最长会等分拆开，短于最短的丢弃）",
                 foreground="#5b8578").pack(side=LEFT)

        tb.Label(win, text="说话人数").grid(row=4, column=0, sticky="w", padx=(16, 8), pady=4)
        spk_box = tb.Frame(win)
        spk_box.grid(row=4, column=1, columnspan=2, sticky="w", pady=4)
        tb.Entry(spk_box, textvariable=ai_spk_var, width=6, bootstyle="light").pack(side=LEFT)
        tb.Label(spk_box, text="0 = 自动（视觉默认按前 2 位主要说话人凑目标时长；只有 1 人说话时请填 1）",
                 foreground="#5b8578").pack(side=LEFT, padx=(8, 0))

        ads_box = tb.Frame(win)
        ads_box.grid(row=5, column=0, columnspan=3, sticky="w", padx=16, pady=(6, 2))
        tb.Checkbutton(ads_box, text="过滤广告/赞助片段（语音：口播关键词；视觉：画面广告元素）",
                       variable=ai_ads_var, bootstyle="round-toggle").pack(side=LEFT)
        tb.Checkbutton(ads_box, text="再用本地大模型复核广告（仅语音识别，Qwen3-8B，较慢）",
                       variable=ai_llm_var, bootstyle="round-toggle").pack(side=LEFT, padx=(16, 0))

        tb.Label(win, text="目标时长").grid(row=6, column=0, sticky="w", padx=(16, 8), pady=4)
        tbox = tb.Frame(win)
        tbox.grid(row=6, column=1, columnspan=2, sticky="w", pady=4)
        tb.Label(tbox, text="每人").pack(side=LEFT)
        tb.Entry(tbox, textvariable=ai_target_var, width=5, bootstyle="light").pack(side=LEFT, padx=(4, 2))
        tb.Label(tbox, text="分钟（0=剪完整片）").pack(side=LEFT)
        tb.Label(tbox, text="  补充").pack(side=LEFT)
        tb.Entry(tbox, textvariable=ai_over_var, width=5, bootstyle="light").pack(side=LEFT, padx=(4, 2))
        tb.Label(tbox, text="秒  拼图每批").pack(side=LEFT)
        tb.Entry(tbox, textvariable=ai_batch_var, width=4, bootstyle="light").pack(side=LEFT, padx=(4, 2))
        tb.Label(tbox, text="镜").pack(side=LEFT)

        tb.Label(win, text="各人目标").grid(row=7, column=0, sticky="w", padx=(16, 8), pady=4)
        tbox2 = tb.Frame(win)
        tbox2.grid(row=7, column=1, columnspan=2, sticky="w", pady=4)
        tb.Entry(tbox2, textvariable=ai_targets_var, width=16, bootstyle="light").pack(side=LEFT)
        tb.Label(tbox2, text="分钟（按 人物A、人物B… 顺序，如 1.5,6；也可写 A=1.5,B=6；留空 = 都用上面『每人』）",
                 foreground="#5b8578").pack(side=LEFT, padx=(8, 0))

        tb.Label(win, text="剪辑范围").grid(row=8, column=0, sticky="w", padx=(16, 8), pady=4)
        rbox = tb.Frame(win)
        rbox.grid(row=8, column=1, columnspan=2, sticky="w", pady=4)
        tb.Label(rbox, text="跳过片头").pack(side=LEFT)
        tb.Entry(rbox, textvariable=ai_skip_in_var, width=6, bootstyle="light").pack(side=LEFT, padx=(4, 2))
        tb.Label(rbox, text="秒  跳过片尾").pack(side=LEFT)
        tb.Entry(rbox, textvariable=ai_skip_out_var, width=6, bootstyle="light").pack(side=LEFT, padx=(4, 2))
        tb.Label(rbox, text="秒").pack(side=LEFT)
        tb.Checkbutton(rbox, text="自动跳过开场广告/引导段",
                       variable=ai_auto_intro_var, bootstyle="round-toggle").pack(side=LEFT, padx=(14, 0))

        tb.Label(win, text="字幕文件（可选）").grid(row=9, column=0, sticky="w", padx=(16, 8), pady=4)
        sbox = tb.Frame(win)
        sbox.grid(row=9, column=1, columnspan=2, sticky="ew", pady=4, padx=(0, 16))
        sbox.columnconfigure(0, weight=1)
        tb.Entry(sbox, textvariable=ai_srt_var, bootstyle="light").grid(row=0, column=0, sticky="ew")

        def browse_srt():
            fp = filedialog.askopenfilename(
                title="选择已有字幕（SRT）", parent=win,
                filetypes=[("SRT 字幕", "*.srt"), ("所有文件", "*.*")])
            if fp:
                ai_srt_var.set(fp)

        tb.Button(sbox, text="选择…", width=8, bootstyle="primary-outline",
                  command=browse_srt).grid(row=0, column=1, padx=(8, 0))
        tb.Label(sbox, text=("仅『已有字幕 SRT』方式用到：填已识别好的 SRT（带 [spk0]/[spk1] 角色前缀，"
                             "如『语音识别』页的输出）。留空会自动找 output/asr/<视频名>/<视频名>.srt、"
                             "output/ai_edit/<视频名>/subtitle.srt、视频同目录 <视频名>.srt；"
                             "选『自动』时找到同名字幕也会直接复用，不再重跑 ASR。"),
                 foreground="#5b8578", wraplength=580, justify=LEFT).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        tb.Label(win, text=("剪辑范围：只从『跳过片头』秒之后、『跳过片尾』秒之前取字幕切片（0 = 不跳），"
                            "适合避开开场广告/片头、只看中段对话；『自动跳过开场广告/引导段』会识别开场连续的口播广告、"
                            "赞助、优惠码、关注/订阅引导句并切到正文（仅字幕/语音识别方式有效；纯音乐片头、"
                            "无广告词的片头识别不了，请手动填跳过片头秒数）。"),
                 foreground="#5b8578", wraplength=720, justify=LEFT).grid(
            row=10, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 4))

        tb.Label(win, text=("目标时长：剪够即停，不再判断后面的镜头（最多再多留『补充』秒数，默认 60）。"
                            "主持人 1~2 分钟、嘉宾 5~6 分钟这种不同长度请填『各人目标』（如 1.5,6）——各人按自己的目标累计，"
                            "先剪够的不会再拖累等待；拼图每批：视觉模式把连续多少镜拼成一张图一次判断（默认 9，1 = 逐镜头，越大越快）。"),
                 foreground="#5b8578", wraplength=720, justify=LEFT).grid(
            row=11, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 4))

        vbox = tb.Frame(win)
        vbox.grid(row=12, column=0, columnspan=3, sticky="ew", padx=16, pady=4)
        vbox.columnconfigure(1, weight=3)
        vbox.columnconfigure(3, weight=2)
        tb.Label(vbox, text="视觉模型接口").grid(row=0, column=0, sticky="w", padx=(0, 8))
        tb.Entry(vbox, textvariable=ai_api_var, bootstyle="light").grid(row=0, column=1, sticky="ew")
        tb.Label(vbox, text="模型名").grid(row=0, column=2, sticky="w", padx=(10, 8))
        tb.Entry(vbox, textvariable=ai_model_var, bootstyle="light").grid(row=0, column=3, sticky="ew")

        def probe_api():
            try:
                ids = video_vision_editor.list_models(ai_api_var.get().strip(), timeout=5.0)
            except Exception as e:
                messagebox.showwarning("视觉模型接口", str(e), parent=win)
                return
            if ids and not ai_model_var.get().strip():
                ai_model_var.set(ids[0])
            messagebox.showinfo("视觉模型接口", "已连接，已加载模型：\n" + "\n".join(ids or ["（无）"]),
                                parent=win)

        tb.Button(vbox, text="检测", width=6, bootstyle="secondary-outline",
                  command=probe_api).grid(row=0, column=4, padx=(8, 0))
        tb.Label(win, text=("接口填 OpenAI 兼容地址即可（本机默认 http://127.0.0.1:8085/v1，也可填局域网其它机器，"
                            "如 http://192.168.1.10:8080/v1）；模型名留空自动取 /v1/models 里的已加载模型。"),
                 foreground="#5b8578", wraplength=700, justify=LEFT).grid(
            row=13, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 4))

        _aeng = str(getattr(c, "asr_engine", "auto") or "auto")
        _aapi = str(getattr(c, "asr_api", "") or asr_engine.DEFAULT_ASR_API)
        _amodel = str(getattr(c, "asr_model", "") or "")
        _diar_on = bool(getattr(c, "asr_diarize", True))
        asr_tip = ("语音识别（『语音识别』『自动』方式用到；『已有字幕 SRT』方式直接跳过）沿用『语音识别』页的引擎设置："
                   + _ASR_ENGINE_LABELS.get(_aeng, _aeng)
                   + (f" · 接口 {_aapi}" if _aeng in ("auto", "http") else "")
                   + f" · 模型 {_amodel or '默认'}"
                   + (" · 说话人识别 " + ("开" if _diar_on else "关") + "（Parakeet 走 Nemotron-3）" if _aeng in ("auto", "parakeet") else "")
                   + "；不再写死 Qwen3-ASR 项目。")
        tb.Label(win, text=asr_tip, foreground="#5b8578", wraplength=700, justify=LEFT).grid(
            row=14, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 4))
        tb.Label(win, text=("输出位置：output/ai_edit/<视频名>/<人物>/<人物>_0001.mp4…（分段，供视频合成轮换），"
                            "另有 <视频名>/合集/<人物>_合集.mp4（整段长片）；附 clips.json 记录来源与镜头标注"),
                 foreground="#5b8578", wraplength=700, justify=LEFT).grid(
            row=15, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 8))

        def start():
            video = ai_video_var.get().strip()
            if not video or not Path(video).exists():
                messagebox.showwarning("提示", "请选择有效的视频文件。", parent=win)
                return
            try:
                mn = float(ai_min_var.get().strip())
                mx = float(ai_max_var.get().strip())
            except ValueError:
                messagebox.showwarning("提示", "片段长度请填数字（秒）。", parent=win)
                return
            if mn <= 0 or mx < mn:
                messagebox.showwarning("提示", "片段长度需满足：最短 > 0 且 最长 ≥ 最短。", parent=win)
                return
            try:
                spk = max(0, int(ai_spk_var.get().strip() or "0"))
            except ValueError:
                spk = 0
            self.config.ai_edit_mode = _AI_MODE_BY_LABEL.get(ai_mode_var.get(), "vision")
            self.config.ai_edit_vision_api = ai_api_var.get().strip() or video_vision_editor.DEFAULT_API
            self.config.ai_edit_vision_model = ai_model_var.get().strip()
            self.config.ai_edit_clip_min = max(0.5, min(120.0, mn))
            self.config.ai_edit_clip_max = max(self.config.ai_edit_clip_min, min(600.0, mx))
            self.config.ai_edit_filter_ads = bool(ai_ads_var.get())
            self.config.ai_edit_use_llm = bool(ai_llm_var.get())
            try:
                tmin = float(ai_target_var.get().strip() or "0")
            except ValueError:
                messagebox.showwarning("提示", "目标时长请填数字（分钟，0 = 剪完整片）。", parent=win)
                return
            try:
                tover = float(ai_over_var.get().strip() or "0")
            except ValueError:
                messagebox.showwarning("提示", "补充时长请填数字（秒）。", parent=win)
                return
            try:
                tbatch = max(1, int(float(ai_batch_var.get().strip() or "9")))
            except ValueError:
                tbatch = 9
            try:
                s_in = float(ai_skip_in_var.get().strip() or "0")
                s_out = float(ai_skip_out_var.get().strip() or "0")
            except ValueError:
                messagebox.showwarning("提示", "跳过片头/片尾请填数字（秒，0 = 不跳过）。", parent=win)
                return
            if s_in < 0 or s_out < 0:
                messagebox.showwarning("提示", "跳过片头/片尾不能是负数。", parent=win)
                return
            self.config.ai_edit_target_sec = max(0.0, min(3600.0, tmin * 60.0))
            self.config.ai_edit_target_speakers = ai_targets_var.get().strip()
            self.config.ai_edit_srt = ai_srt_var.get().strip()
            self.config.ai_edit_skip_intro_sec = max(0.0, min(7200.0, s_in))
            self.config.ai_edit_skip_outro_sec = max(0.0, min(7200.0, s_out))
            self.config.ai_edit_auto_skip_intro = bool(ai_auto_intro_var.get())
            self.config.ai_edit_target_over_sec = max(0.0, min(300.0, tover))
            self.config.ai_edit_vision_batch = max(1, min(16, tbatch))
            app_config.save(self.config)
            win.destroy()
            self._start_ai_edit(video, spk, self.config.ai_edit_mode)

        bar = tb.Frame(win)
        bar.grid(row=16, column=0, columnspan=3, sticky="e", padx=16, pady=(8, 14))
        tb.Button(bar, text="取消", width=8, bootstyle="secondary",
                  command=win.destroy).pack(side=LEFT, padx=(0, 8))
        tb.Button(bar, text="开始 AI 剪辑", width=14, bootstyle="success",
                  command=start).pack(side=LEFT)

    def _start_ai_edit(self, video: str, speakers: int = 0, mode: Optional[str] = None):
        if self.video_busy:
            return
        vpath = Path(video)
        out_dir = app_paths.OUTPUT_DIR / "ai_edit" / vpath.stem
        ffmpeg = self.config.ffmpeg_path
        mode = str(mode or getattr(self.config, "ai_edit_mode", "vision") or "vision").lower()
        if mode not in ("auto", "vision", "asr", "srt"):
            mode = "vision"
        # 默认视觉模式：不检测音轨（省时间）；只有「自动」才会探测音轨，「语音识别」才走 ASR
        use_vision = False
        _spk_targets = video_ai_editor.parse_speaker_targets(
            getattr(self.config, "ai_edit_target_speakers", ""))
        _qwen_dir = str(getattr(self.config, "asr_qwen_dir", "") or
                        getattr(self.config, "ai_edit_asr_dir", "") or "")
        _asr_engine = str(getattr(self.config, "asr_engine", "auto") or "auto")
        _asr_api = str(getattr(self.config, "asr_api", "") or asr_engine.DEFAULT_ASR_API)
        _asr_model = str(getattr(self.config, "asr_model", "") or "")
        _asr_lang = str(getattr(self.config, "asr_language", "auto") or "auto")
        _pk_dir = str(getattr(self.config, "asr_parakeet_dir", "") or "")
        _diar = bool(getattr(self.config, "asr_diarize", True))
        _diar_model = str(getattr(self.config, "asr_diar_model", "") or "")
        if mode == "vision":
            use_vision = True
            if _spk_targets:
                _tinfo = "；各人目标 " + "、".join(
                    (f"人物{chr(65 + i)} " + (f"{v / 60.0:.2f}".rstrip("0").rstrip(".") + "分"
                                              if v >= 60 else f"{v:g}秒"))
                    if v > 0 else f"人物{chr(65 + i)} 不限"
                    for i, v in enumerate(_spk_targets)) + "，剪够即停。"
            elif float(getattr(self.config, "ai_edit_target_sec", 0.0) or 0.0) > 0:
                _tinfo = "；达到每人目标时长即停。"
            else:
                _tinfo = "。"
            self._log("AI 剪辑：视觉模式（不检测音轨，用本地视觉模型多镜拼图批量判断谁在说话）" + _tinfo)
        elif mode == "auto":
            has_audio = video_ai_editor.has_audio_stream(ffmpeg, str(vpath))
            use_vision = not has_audio
            self._log("AI 剪辑：检测到" + ("音轨，使用语音识别（ASR）。" if has_audio
                                          else "无音轨，使用本地视觉模型逐镜头判断谁在说话。"))
        elif mode == "srt":
            _srt_hint = str(getattr(self.config, "ai_edit_srt", "") or "").strip()
            if _srt_hint:
                self._log(f"AI 剪辑：复用已有字幕（跳过语音识别）：{_srt_hint}")
            else:
                _found = video_ai_editor.find_subtitle_srt(str(vpath), str(out_dir))
                self._log("AI 剪辑：复用已有字幕（跳过语音识别）：" + (str(_found) if _found else "未找到，将报错提示"))
        if not use_vision:
            _rinfo = []
            _si = float(getattr(self.config, "ai_edit_skip_intro_sec", 0.0) or 0.0)
            _so = float(getattr(self.config, "ai_edit_skip_outro_sec", 0.0) or 0.0)
            if _si > 0:
                _rinfo.append(f"跳过片头 {_si:g}s")
            elif bool(getattr(self.config, "ai_edit_auto_skip_intro", True)):
                _rinfo.append("自动跳过开场广告/引导段")
            if _so > 0:
                _rinfo.append(f"跳过片尾 {_so:g}s")
            if _rinfo:
                self._log("AI 剪辑：剪辑范围：" + "、".join(_rinfo))
        if use_vision:
            vopts = video_vision_editor.VisionEditOptions(
                min_len=float(getattr(self.config, "ai_edit_clip_min", 3.0) or 3.0),
                max_len=float(getattr(self.config, "ai_edit_clip_max", 12.0) or 12.0),
                speakers=int(speakers or 0),
                filter_ads=bool(getattr(self.config, "ai_edit_filter_ads", True)),
                api_base=str(getattr(self.config, "ai_edit_vision_api", "") or
                             video_vision_editor.DEFAULT_API),
                model=str(getattr(self.config, "ai_edit_vision_model", "") or ""),
                batch_shots=max(1, int(getattr(self.config, "ai_edit_vision_batch", 9) or 9)),
                target_sec=float(getattr(self.config, "ai_edit_target_sec", 0.0) or 0.0),
                overshoot_sec=float(getattr(self.config, "ai_edit_target_over_sec", 60.0) or 0.0),
                speaker_targets=_spk_targets)
        else:
            opts = video_ai_editor.AiEditOptions(
                min_len=float(getattr(self.config, "ai_edit_clip_min", 3.0) or 3.0),
                max_len=float(getattr(self.config, "ai_edit_clip_max", 12.0) or 12.0),
                speakers=int(speakers or 0),
                filter_ads=bool(getattr(self.config, "ai_edit_filter_ads", True)),
                use_llm=bool(getattr(self.config, "ai_edit_use_llm", False)),
                llm_model=str(getattr(self.config, "ai_edit_llm_model", "") or ""),
                asr_dir=_qwen_dir,
                asr_engine=("srt" if mode == "srt" else _asr_engine),
                srt_path=(str(getattr(self.config, "ai_edit_srt", "") or "").strip()
                          if mode == "srt" else ""),
                reuse_srt=(mode == "auto"),
                asr_parakeet_dir=_pk_dir,
                asr_diarize=_diar,
                asr_diar_model=_diar_model,
                asr_api=_asr_api,
                asr_model=_asr_model,
                asr_language=_asr_lang,
                target_sec=float(getattr(self.config, "ai_edit_target_sec", 0.0) or 0.0),
                overshoot_sec=float(getattr(self.config, "ai_edit_target_over_sec", 60.0) or 0.0),
                speaker_targets=_spk_targets,
                skip_intro_sec=float(getattr(self.config, "ai_edit_skip_intro_sec", 0.0) or 0.0),
                skip_outro_sec=float(getattr(self.config, "ai_edit_skip_outro_sec", 0.0) or 0.0),
                auto_skip_intro=bool(getattr(self.config, "ai_edit_auto_skip_intro", True)))
        cancel = threading.Event()
        self.video_cancel_event = cancel
        self._set_video_busy(True)
        self.video_status_var.set("AI 剪辑中（视觉模型）…" if use_vision else "AI 剪辑中…")

        def worker():
            try:
                if use_vision:
                    res = video_vision_editor.vision_edit_video(
                        str(vpath), str(out_dir), ffmpeg, vopts,
                        log=lambda m: self._ui_queue.put(("log", m)),
                        on_progress=lambda cur, tot, msg: self._ui_queue.put(
                            ("vprogress", (cur, max(1, tot), msg))),
                        cancel_event=cancel)
                else:
                    res = video_ai_editor.ai_edit_video(
                        str(vpath), str(out_dir), ffmpeg, opts,
                        log=lambda m: self._ui_queue.put(("log", m)),
                        on_progress=lambda cur, tot, msg: self._ui_queue.put(
                            ("vprogress", (cur, max(1, tot), msg))),
                        cancel_event=cancel)
                self._ui_queue.put(("ai_edit_done", res))
            except InterruptedError:
                self._ui_queue.put(("log", "AI 剪辑已停止。"))
                self._ui_queue.put(("ai_edit_done", None))
            except Exception as e:
                self._ui_queue.put(("log", f"AI 剪辑失败：{e}"))
                self._ui_queue.put(("ai_edit_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_edit_done(self, res):
        """AI 剪辑完成：弹出映射窗口，把每个说话人的片段目录关联到视频合成角色。"""
        if res is None:
            return
        if not res.speakers:
            messagebox.showinfo(
                "AI 剪辑", "没有切出可用片段（可尝试调小『最短片段』，或检查视频里是否有清晰人声）。",
                parent=self.root)
            return
        roles = list(self.video_rows.keys())
        speakers = sorted(res.speakers.items())
        if not roles:
            lines = "\n".join(f"  {spk}：{info['count']} 段 → {info['dir']}"
                              for spk, info in speakers)
            messagebox.showinfo(
                "AI 剪辑完成",
                f"片段已生成到：\n{res.out_dir}\n\n{lines}\n\n"
                "当前还没有视频用字幕角色：请先加载视频用字幕，再在角色行用『片段目录…』关联对应目录。",
                parent=self.root)
            return
        win = tb.Toplevel(title="AI 剪辑完成 — 关联到视频合成角色")
        win.transient(self.root)
        _center_over(win, self.root, 720, 200 + 40 * len(speakers))
        win.columnconfigure(0, weight=1)
        tb.Label(win, text=(f"共 {len(res.clips)} 段，保留 {res.kept} 段，过滤广告 {res.ads} 段；"
                            "每位说话人的零散片段已在 合集/ 下按时间顺序合并成一个长片（<人物>_合集.mp4）。\n"
                            "请把每个说话人的片段目录关联到视频合成角色（目录内片段会按顺序轮换使用）："),
                 foreground="#456b5f", wraplength=680, justify=LEFT).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(14, 8))
        map_vars: Dict[str, tb.StringVar] = {}
        same_count = len(speakers) == len(roles)
        row_i = 1
        for i, (spk, info) in enumerate(speakers):
            tb.Label(win, text=f"{spk}：{info['count']} 段 · {info['duration']:.1f}s").grid(
                row=row_i, column=0, sticky="w", padx=(16, 8), pady=4)
            default = roles[i] if same_count else (roles[0] if len(speakers) == 1 else "（不关联）")
            var = tb.StringVar(value=default)
            tb.Combobox(win, textvariable=var, state="readonly",
                        values=["（不关联）"] + roles, width=18).grid(
                row=row_i, column=1, sticky="w", pady=4)
            tb.Label(win, text=str(info["dir"]), foreground="#5b8578").grid(
                row=row_i, column=2, sticky="w", padx=(8, 16), pady=4)
            map_vars[spk] = var
            row_i += 1

        def confirm():
            assigned = []
            for spk, var in map_vars.items():
                role = var.get()
                if role in self.video_rows:
                    self.video_rows[role].video_path = str(res.speakers[spk]["dir"])
                    assigned.append(f"{spk}→{role}")
            self._refresh_video_tree()
            self._save_config_quiet()
            if assigned:
                self._log("AI 剪辑片段已关联到角色视频：" + "、".join(assigned) +
                          f"（输出目录 {res.out_dir}）")
            else:
                self._log(f"AI 剪辑片段已生成（未关联角色）：{res.out_dir}")
            win.destroy()

        bar = tb.Frame(win)
        bar.grid(row=row_i, column=0, columnspan=3, sticky="e", padx=16, pady=(10, 14))
        tb.Button(bar, text="跳过", width=8, bootstyle="secondary",
                  command=win.destroy).pack(side=LEFT, padx=(0, 8))
        tb.Button(bar, text="确定关联", width=12, bootstyle="success",
                  command=confirm).pack(side=LEFT)

    def _merged_audio_for_video(self, srt: str) -> str:
        """找出与视频用字幕对应的合成配音音频（rule 字幕名带 _rule 后缀，需回退原字幕名找）。"""
        exts: List[str] = []
        fmt = str(getattr(self.config, "audio_output_format", "wav") or "wav").lower()
        exts.append(fmt)
        for e in ("wav", "flac", "mp3", "m4a"):
            if e not in exts:
                exts.append(e)
        bases = [srt]
        sp = Path(srt)
        if sp.stem.endswith("_rule"):
            bases.append(str(sp.with_name(sp.stem[:-5] + sp.suffix)))
        for base in bases:
            for ext in exts:
                try:
                    cand = app_paths.output_file_for(base, ext)
                    if cand.exists():
                        return str(cand)
                except Exception:
                    pass
        return ""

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
        self.video_status_var.set("生成切分计划中…")

        def worker():
            try:
                plan = video_merger.plan_segments(
                    srt, items_snapshot, rows_snapshot, start, end, ffmpeg,
                    log=lambda m: self._ui_queue.put(("log", m)),
                    cancel_event=cancel,
                    on_progress=lambda cur, total, msg: self._ui_queue.put(
                        ("vprogress", (cur, total, msg))),
                )
                self._ui_queue.put(("video_seg_done", len(plan.segments)))
            except InterruptedError:
                self._ui_queue.put(("log", "视频合成已停止。"))
                self._ui_queue.put(("video_seg_done", 0))
            except Exception as e:
                self._ui_queue.put(("log", f"生成切分计划失败：{e}"))
                self._ui_queue.put(("video_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _video_stop(self):
        """仅停止视频合成，不影响配音。"""
        if self.video_cancel_event:
            self.video_cancel_event.set()
        if getattr(self, "asr_cancel_event", None):
            self.asr_cancel_event.set()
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
        items = list(self.video_items)
        if not items:
            try:
                if Path(srt).exists():
                    items = parse_srt(srt)
            except Exception:
                items = []
        use_audio = bool(getattr(self.config, "video_use_dubbing_audio", True))
        audio = self._merged_audio_for_video(srt) if use_audio else ""
        if use_audio and not audio:
            self._log("未找到与当前视频字幕对应的合成配音音频（请先完成『合成音频』或关闭『合成配音音轨』）；"
                      "成片将保留源视频原声。")
        wm = None
        if bool(getattr(self.config, "video_watermark_enabled", True)):
            wm = video_render.WatermarkSpec(
                text=str(getattr(self.config, "video_watermark_text", "") or ""),
                show_date=bool(getattr(self.config, "video_watermark_show_date", True)),
                date_text=str(getattr(self.config, "video_watermark_date", "") or "").strip(),
                align=str(getattr(self.config, "video_watermark_align", "right") or "right"))
        options = video_merger.RenderOptions(
            dubbing_audio=audio if use_audio else "",
            subtitle_items=list(items) if bool(
                getattr(self.config, "video_burn_subtitles", True)) else None,
            watermark=wm)
        self.video_cancel_event = threading.Event()
        self._set_video_busy(True)
        self.video_status_var.set("合并视频中…")

        def worker():
            try:
                out = video_merger.merge_all(
                    srt, ffmpeg,
                    log=lambda m: self._ui_queue.put(("log", m)),
                    options=options)
                self._ui_queue.put(("video_merged", out))
            except Exception as e:
                self._ui_queue.put(("log", f"合并视频失败：{e}"))
                self._ui_queue.put(("video_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # ================= 状态 / busy / 日志 / 队列 =================

    def _update_action_buttons(self):
        proj = self.p
        if proj is None:
            state = DISABLED
            stop_state = DISABLED
        else:
            blocked = proj.busy or proj.poly_busy or proj.queued
            state = DISABLED if (blocked or not proj.items) else NORMAL
            stop_state = NORMAL if blocked else DISABLED
        for name in ("dub_btn", "merge_btn", "poly_btn"):
            btn = getattr(self, name, None)
            if btn is None:
                continue
            if name == "merge_btn" and proj is not None and not (proj.record or proj.done_count()):
                btn.configure(state=DISABLED)
            else:
                btn.configure(state=state)
        btn = getattr(self, "stop_btn", None)
        if btn is not None:
            btn.configure(state=stop_state)
        if hasattr(self, "dub_checked_btn"):
            can_start = any(
                pr.checked and not pr.busy and not pr.queued and not pr.poly_busy
                and bool(pr.items)
                for pr in self.projects.values())
            can_stop = any(pr.busy or pr.poly_busy or pr.queued
                           for pr in self.projects.values())
            self.dub_checked_btn.configure(state=NORMAL if can_start else DISABLED)
            self.stop_checked_btn.configure(state=NORMAL if can_stop else DISABLED)

    def _set_busy(self, busy: bool):
        """仅控制配音/音频合成按钮，不影响视频合成。"""
        proj = self.p
        if proj is None:
            return
        proj.busy = busy
        if busy:
            proj.progress_current = 0
            proj.status = "运行中…"
        elif not proj.poly_busy:
            proj.status = "就绪"
        if hasattr(self, "progress"):
            self.progress.set(proj.progress_current /
                              max(1, proj.progress_total or len(proj.items)))
        self.status_var.set(proj.status)
        self._update_action_buttons()
        self._refresh_overview()

    def _set_poly_busy(self, busy: bool):
        proj = self.p
        if proj is None:
            return
        proj.poly_busy = busy
        proj.status = "多音字替换中…" if busy else ("配音中…" if proj.busy else "就绪")
        self.status_var.set(proj.status)
        self._update_action_buttons()
        self._refresh_overview()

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

    def _project_prefix(self, key) -> str:
        if not key:
            return ""
        proj = self.projects.get(key)
        return f"〔{proj.stem}〕" if proj is not None else ""

    def _refresh_issue_tab_title(self) -> None:
        btn = getattr(self, "_log_tab_btns", {}).get("issue")
        if btn is not None:
            try:
                btn.configure(text=f"异常日志 ({self._issue_total})")
            except Exception:
                pass

    def _append_log(self, msg: str, key: str = "", tag: str = "") -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {self._project_prefix(key)}{msg}\n"
        self.log_text.configure(state=NORMAL)
        if tag:
            self.log_text.insert(END, line, tag)
        else:
            self.log_text.insert(END, line)
        line_count = int(self.log_text.index('end-1c').split('.')[0])
        if line_count > 800:
            self.log_text.delete("1.0", f"{line_count - 500}.0")
            self.log_text.insert(END, f"[{time.strftime('%H:%M:%S')}] （日志已截断）\n")
        self.log_text.see(END)
        self.log_text.configure(state=DISABLED)

    def _append_issue(self, key: str, msg: str, audio: str = "",
                      index: Optional[int] = None) -> None:
        """异常日志：写入异常日志栏（红色）+ 运行日志，并累计到对应文件的异常计数。

        audio / index：该异常对应的音频（或字幕序号）；有音频的异常行前会出现
        「▶ 播放」，点击该行即可取消之前的播放并试听该音频（也可点击行内其它文字）。
        """
        self._issue_seq += 1
        sid = self._issue_seq
        proj = self.projects.get(key)
        if not audio and index is not None and proj is not None:
            try:
                audio = self._audio_for_index(proj, int(index))
            except Exception:
                audio = ""
        audio = str(audio or "")
        self._issue_entries[sid] = {"key": key, "msg": msg, "index": index,
                                    "audio": audio}
        ts = time.strftime('%H:%M:%S')
        prefix = self._project_prefix(key)
        playable = bool(audio and Path(audio).exists())
        self.issue_text.configure(state=NORMAL)
        if playable:
            self.issue_text.insert(END, f"[{ts}] ")
            self.issue_text.insert(END, "▶ 播放", f"iplay{sid}")
            self.issue_text.insert(END, f"  {prefix}{msg}\n", f"irow{sid}")
            self.issue_text.tag_configure(f"iplay{sid}", foreground="#93C5FD",
                                          underline=True)
            self.issue_text.tag_configure(f"irow{sid}", foreground="#FCA5A5")
            self.issue_text.tag_bind(f"iplay{sid}", "<Button-1>",
                                     lambda _e, n=sid: self._play_issue_entry(n))
            self.issue_text.tag_bind(f"irow{sid}", "<Button-1>",
                                     lambda _e, n=sid: self._play_issue_entry(n))
            for t in (f"iplay{sid}", f"irow{sid}"):
                self.issue_text.tag_bind(
                    t, "<Enter>", lambda _e: self.issue_text.configure(cursor="hand2"))
                self.issue_text.tag_bind(
                    t, "<Leave>", lambda _e: self.issue_text.configure(cursor="xterm"))
        else:
            self.issue_text.insert(END, f"[{ts}] {prefix}{msg}\n")
        n = int(self.issue_text.index('end-1c').split('.')[0])
        if n > 800:
            self.issue_text.delete("1.0", f"{n - 500}.0")
        self.issue_text.see(END)
        self.issue_text.configure(state=DISABLED)
        self._append_log(msg, key, tag="issue")
        self._issue_total += 1
        if proj is not None:
            proj.issue_count += 1
        self._refresh_issue_tab_title()
        if self._log_tab != "issue":
            btn = getattr(self, "_log_tab_btns", {}).get("issue")
            if btn is not None:
                try:
                    btn.configure(fg=UI["danger"])
                except Exception:
                    pass
        self._refresh_overview()

    def _play_issue_entry(self, sid: int) -> None:
        """点击异常日志行：播放该异常对应的音频（优先按字幕序号取最新配音）。"""
        ent = self._issue_entries.get(sid)
        if not ent:
            return
        proj = self.projects.get(ent.get("key", ""))
        idx = ent.get("index")
        path = ""
        if proj is not None and idx is not None:
            try:
                path = self._audio_for_index(proj, int(idx))
            except Exception:
                path = ""
        if not path:
            path = ent.get("audio") or ""
        if not path or not Path(path).exists():
            self._log("该异常行暂无可用音频文件（可能已重新配音或被修改）。")
            return
        label = f"第 {idx} 条（异常行）" if idx is not None else "异常音频"
        self._play_single(path, label)

    def _batch_poly_step_done(self) -> None:
        if self._batch_poly_pending <= 0:
            return
        self._batch_poly_pending -= 1
        if self._batch_poly_pending == 0:
            keys = list(self._batch_poly_dub_keys)
            self._batch_poly_dub_keys = []
            if keys:
                self._start_projects_dub(keys, single=False)

    def _handle_queue_item(self, kind: str, payload) -> None:
        if kind == "log":
            if isinstance(payload, tuple):
                key, msg = payload
                self._append_log(msg, key)
            else:
                self._append_log(str(payload))
        elif kind == "issue":
            audio = ""
            index = None
            if isinstance(payload, tuple):
                if len(payload) >= 3:
                    key, msg = payload[0], payload[1]
                    audio = payload[2] or ""
                    index = payload[3] if len(payload) >= 4 else None
                else:
                    key, msg = payload
            else:
                key, msg = "", str(payload)
            self._append_issue(key, msg, audio=audio, index=index)
        elif kind == "auto_play":
            key, path, index, duration_hint = payload
            self._enqueue_autoplay(key, path, index, duration_hint)
        elif kind == "poly_done":
            key, indexes, results, elapsed = payload
            self._apply_poly_results(key, indexes, results, elapsed)
            self._batch_poly_step_done()
        elif kind == "poly_failed":
            key, err = payload
            proj = self.projects.get(key)
            if proj is not None:
                proj.poly_busy = False
                proj.poly_then_dub = False
                proj.status = "多音字替换失败"
            self._append_issue(key, f"多音字替换失败：{err}")
            if self._batch_poly_pending <= 0:
                messagebox.showerror("多音字替换失败", str(err), parent=self.root)
            self._refresh_file_tabs()
            self._refresh_projects_table()
            self._update_action_buttons()
            self._batch_poly_step_done()
        elif kind == "poly_batch_failed":
            self._append_log(f"批量多音字替换失败：{payload}")
            for pr in self.projects.values():
                if pr.poly_busy:
                    pr.poly_busy = False
                    pr.status = "多音字替换失败"
            self._batch_poly_pending = 0
            self._batch_poly_dub_keys = []
            self._refresh_file_tabs()
            self._refresh_projects_table()
            self._update_action_buttons()
        elif kind == "prosody_rows":
            key, token, batch = payload
            self._apply_prosody_rows(key, token, batch)
        elif kind == "progress":
            key, prog = payload
            proj = self.projects.get(key)
            if proj is None:
                return
            proj.progress_current = prog.current
            proj.progress_total = max(1, prog.total)
            proj.status = prog.message
            if getattr(prog, "rtf", 0) > 0:
                proj.rtf = prog.rtf
            if proj is self.p:
                self.progress.set(prog.current / max(1, prog.total))
                self.status_var.set(prog.message)
                if getattr(prog, "rtf", 0) > 0:
                    self.rtf_var.set(f"RTF {prog.rtf:.3f}")
                if hasattr(self, "d_state_lbl"):
                    _t, _fg, _bg = ui_state_style(proj)
                    self.d_state_lbl.configure(text=_t, fg=_fg, bg=_bg)
            self._refresh_overview()
            self._sync_model_state()
        elif kind == "svc_error":
            key, msg = payload
            self._append_issue(key, f"配音异常：{msg}")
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
            key = payload
            if key in self._dub_running:
                self._dub_running.remove(key)
            proj = self.projects.get(key)
            if proj is None:
                self._pump_dub_queue()
                return
            cancelled = bool(proj.cancel_event and proj.cancel_event.is_set())
            proj.busy = False
            proj.cancel_event = None
            proj.status = "已停止" if cancelled else "就绪"
            proj.record = record_service.load(proj.path)
            proj.sync_done()
            if proj is self.p:
                self._refresh_sub_tree()
                self._auto_set_start_index(proj)
                self._refresh_status_bar()
                self._update_action_buttons()
            self._sync_model_state(force=True)
            self._refresh_overview()
            self._save_config_quiet()
            # 配音流程正常结束 → 按「配音完成后自动合成音频」设置自动合成整段音频
            auto_merge = (bool(getattr(self.config, "auto_merge_after_dub", True))
                          and bool(self.auto_merge_var.get()))
            started = False
            if (not cancelled) and auto_merge and proj.record:
                rng = self._range_items(proj)
                missing = [it.index for it in rng
                           if not (proj.record.get(it.index)
                                   and Path(proj.record[it.index]).exists())]
                if rng and not missing:
                    self._log_for(
                        proj, f"配音流程结束，当前记录 {len(proj.record)} 条，开始自动合成音频…")
                    started = self._start_merge_for(key, auto=True)
                else:
                    self._log_for(
                        proj, f"配音流程结束，当前记录 {len(proj.record)} 条；区间内还有 "
                              f"{len(missing)} 条未完成，跳过自动合成（补配后可手动合成）。")
            if not started:
                self._log_for(proj, f"配音流程结束，当前记录 {len(proj.record)} 条。"
                                    f"点击『合成音频』可合并为长音频。")
            # 释放一个并发名额 → 拉起队列中等待的下一个字幕配音任务
            self._pump_dub_queue()
            self._refresh_overview()
        elif kind == "merge_done":
            if isinstance(payload, tuple) and len(payload) == 3:
                key, result_payload, auto = payload
            else:
                key, result_payload = payload
                auto = False
            proj = self.projects.get(key)
            cancelled = bool(proj is not None and proj.cancel_event
                             and proj.cancel_event.is_set())
            if proj is not None:
                proj.busy = False
                proj.cancel_event = None
                if cancelled:
                    proj.status = "已停止"
                elif auto and result_payload and proj.items and \
                        proj.done_count() == len(proj.items):
                    proj.status = "已完成"
                else:
                    proj.status = "就绪"
                proj.record = record_service.load(proj.path)
                proj.sync_done()
            if proj is not None and proj is self.p:
                self._refresh_sub_tree()
                self._refresh_status_bar()
                self._update_action_buttons()
            self._refresh_overview()
            if result_payload and proj is not None:
                output, mapping = result_payload
                self._load_rule_srt_after_merge(proj.path)
                if auto:
                    self._log_for(proj, f"自动合成完成：{output}")
                elif proj is self.p:
                    messagebox.showinfo("完成",
                                        f"合成完成：\n{output}\n\n时间轴映射表：\n{mapping}")
        elif kind == "vprogress":
            cur, total, msg = payload
            self.video_status_var.set(f"{msg}（{cur}/{total}）")
        elif kind == "asr_progress":
            cur, total, msg = payload
            self.asr_status_var.set(f"{msg}（{cur}/{max(1, total)}）")
        elif kind == "asr_done":
            self._asr_set_busy(False)
            res = payload
            self.asr_last_result = res
            try:
                self.asr_status_var.set(f"完成：{len(res.segments)} 句 · 引擎 {res.engine}")
            except Exception:
                self.asr_status_var.set("完成")
            try:
                txt = (Path(res.srt_path).read_text(encoding="utf-8", errors="replace")
                       if res.srt_path else "")
                if len(txt) > 6000:
                    txt = txt[:6000] + "\n…（已截断，完整内容见 SRT 文件）"
                self.asr_text.delete("1.0", END)
                self.asr_text.insert(
                    "1.0",
                    f"引擎：{res.engine} · 模型：{res.model} · 语言：{res.language or '自动'}"
                    f" · 时长：{res.duration:.1f}s · {len(res.segments)} 句\n"
                    f"输出：{res.srt_path}\n" + "-" * 60 + "\n" + (txt or "（无文本）"))
            except Exception as e:
                self._log(f"显示识别结果失败：{e}")
            self._log(f"语音识别完成：{len(res.segments)} 句 → {res.srt_path}")
        elif kind == "asr_failed":
            self._asr_set_busy(False)
            msg = str(payload)
            self.asr_status_var.set("已停止" if msg == "已停止" else "失败")
            if msg and msg != "已停止":
                messagebox.showerror("语音识别失败", msg, parent=self.root)
        elif kind == "video_seg_done":
            self._set_video_busy(False)
            if payload:
                self.video_status_var.set(f"切分计划已生成（{payload} 段，无片段文件）")
                self._log(f"切分计划已生成：{payload} 段（未写出任何视频片段）。"
                          "点击『合并视频』按计划一次成片。")
            else:
                self.video_status_var.set("已停止")
        elif kind == "ai_edit_done":
            self._set_video_busy(False)
            if payload is not None:
                self._on_ai_edit_done(payload)
        elif kind == "ai_edit_failed":
            self._set_video_busy(False)
            messagebox.showerror("AI 剪辑失败", str(payload), parent=self.root)
        elif kind == "video_merged":
            self._set_video_busy(False)
            self.video_status_var.set("合并完成")
            messagebox.showinfo("完成", f"视频合成完成：\n{payload}")
        elif kind == "video_failed":
            self._set_video_busy(False)
            self.video_status_var.set("失败")
            messagebox.showerror("失败", str(payload))

    def _root_after_loop(self):
        if getattr(self, "_closing", False):
            return
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                try:
                    self._handle_queue_item(kind, payload)
                except Exception as e:
                    try:
                        self._append_log(f"界面处理异常（{kind}）：{e}")
                    except Exception:
                        pass
        except queue.Empty:
            pass
        # 轮询引擎状态，确保配音自动加载后按钮/标签及时更新
        try:
            self._sync_model_state()
        except Exception:
            pass
        try:
            self.play_queue_var.set(self._playback_label_short() if self.projects else "")
        except Exception:
            pass
        if not getattr(self, "_closing", False):
            try:
                self._after_id = self.root.after(80, self._root_after_loop)
            except Exception:
                pass

    def _playback_label_short(self) -> str:
        cur, pending, played = self.player.queue_status()
        proj = self.projects.get(self._playback_key())
        name = proj.stem if proj is not None else ""
        if cur:
            return f"▶ 播放 {cur}（待播 {pending}）"
        if pending:
            return f"播放队列：待播 {pending}（{name}）" if name else f"播放队列：待播 {pending}"
        if played:
            return f"播放完成 {played} 条"
        return ""

    def _load_rule_srt_after_merge(self, srt_path: str = ""):
        """音频合成完成后，把合成结果的 rule 字幕加载到视频合成页签。"""
        try:
            srt = srt_path or (self.p.path if self.p is not None else "")
            if not srt:
                return
            rule = app_paths.rule_srt_for(srt)
            if rule.exists():
                self._load_video_srt(str(rule))
                self._log(f"已自动加载合成结果字幕到视频合成：{rule}")
            else:
                self._log(f"未找到合成结果字幕：{rule}")
        except Exception as e:
            self._log(f"加载 rule 字幕失败：{e}")

    def _on_close(self):
        self._closing = True
        try:
            if self._after_id is not None:
                self.root.after_cancel(self._after_id)
                self._after_id = None
        except Exception:
            pass
        try:
            if self._config_save_after is not None:
                self.root.after_cancel(self._config_save_after)
                self._config_save_after = None
        except Exception:
            pass
        self._dub_queue.clear()
        for proj in self.projects.values():
            proj.queued = False
            if proj.cancel_event:
                proj.cancel_event.set()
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
