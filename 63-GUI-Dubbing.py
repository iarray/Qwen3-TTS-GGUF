"""
63-GUI-Dubbing.py - Qwen3-TTS 配音工作台（ttkbootstrap 桌面客户端）

功能：
  · 配音工作台：字幕加载、角色→参考音色映射、分段配音（本地引擎直调）、合成音频、RTF 显示
  · 字幕生成：长文本 → 多角色 SRT（移植自 srt-helper）
  · 视频合成：角色字幕视频合成（移植自 srt-video-merger）
  · 字典维护：dict.txt 词替换规则编辑
  · 设置子窗口：模型目录 / ffmpeg / 语言 / 区间 / 采样参数等

用法：
    .venv/Scripts/python 63-GUI-Dubbing.py
"""
from __future__ import annotations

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

from dubbing import (app_config, app_paths, audio_merger, engine_bridge,
                     record_service, video_merger)
from dubbing.app_config import (AppConfig, CharacterVideoSetting, RefAudioItem,
                                RoleVoiceSetting)
from dubbing.dubbing_service import DubbingService, DubProgress
from dubbing.player import WavQueuePlayer
from dubbing.srt_parser import SubtitleItem, get_roles, parse as parse_srt
from dubbing.subtitle_generator import SubtitleGenerator, extract_line_start_names
from dubbing.word_replacement import WordReplacement

TEXT_LANGS = ["中文", "英文", "日文", "粤语", "韩文", "多语种"]
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".ts", ".m4v")


def _asset_path(name: str) -> Path:
    """资源路径：打包后在 _MEIPASS/assets，源码在项目根/assets"""
    base = Path(getattr(sys, "_MEIPASS", ROOT))
    p = base / "assets" / name
    if not p.exists():
        p = ROOT / "assets" / name
    return p


def _center_over(win, owner, w: int, h: int) -> None:
    try:
        owner.update_idletasks()
        x = owner.winfo_rootx() + max(0, (owner.winfo_width() - w) // 2)
        y = owner.winfo_rooty() + max(0, (owner.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")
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
                 foreground="#666666").grid(row=0, column=0, sticky="w", pady=(0, 6))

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
    _VARS = ("model_dir_var", "ffmpeg_var", "lang_var", "default_name_var",
             "start_var", "end_var", "silence_var", "original_gap_var",
             "strict_var", "max_speed_var", "autoplay_var",
             "temp_var", "topk_var", "topp_var")

    def __init__(self, app):
        super().__init__(title="设置")
        self.app = app
        self.transient(app.root)
        self.resizable(False, False)
        _center_over(self, app.root, 720, 690)
        self._snapshot = {n: getattr(app, n).get() for n in self._VARS}

        self.columnconfigure(0, weight=1)
        body = tb.Frame(self, padding=(16, 14, 16, 6))
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)

        # ---- 基础 ----
        base = tb.Labelframe(body, text="基础", padding=10)
        base.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        base.columnconfigure(1, weight=1)
        tb.Label(base, text="模型目录").grid(row=0, column=0, sticky="w", pady=4)
        tb.Entry(base, textvariable=app.model_dir_var, bootstyle="light").grid(
            row=0, column=1, sticky="ew", padx=(8, 6), pady=4)
        tb.Button(base, text="浏览…", width=8, bootstyle="primary-outline",
                  command=app._browse_model_dir).grid(row=0, column=2, pady=4)
        tb.Label(base, text="ffmpeg 路径").grid(row=1, column=0, sticky="w", pady=4)
        tb.Entry(base, textvariable=app.ffmpeg_var, bootstyle="light").grid(
            row=1, column=1, sticky="ew", padx=(8, 6), pady=4)
        tb.Button(base, text="浏览…", width=8, bootstyle="primary-outline",
                  command=app._browse_ffmpeg).grid(row=1, column=2, pady=4)
        tb.Label(base, text="文本语言").grid(row=2, column=0, sticky="w", pady=4)
        tb.Combobox(base, textvariable=app.lang_var, values=TEXT_LANGS, width=12,
                    state="readonly", bootstyle="light").grid(
            row=2, column=1, sticky="w", padx=(8, 0), pady=4)
        tb.Label(base, text="默认角色").grid(row=3, column=0, sticky="w", pady=4)
        self._default_combo = tb.Combobox(
            base, textvariable=app.default_name_var,
            values=[r.name for r in app.ref_audios], width=24,
            bootstyle="light")
        self._default_combo.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=4)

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

        # ---- 按钮 ----
        bar = tb.Frame(self, padding=(16, 4, 16, 14))
        bar.grid(row=1, column=0, sticky="ew")
        tb.Button(bar, text="保存", bootstyle="success", width=10,
                  command=self._save).pack(side=RIGHT)
        tb.Button(bar, text="取消", bootstyle="secondary-outline", width=10,
                  command=self._cancel).pack(side=RIGHT, padx=(0, 8))

        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.grab_set()

    def _import_rec(self):
        self._cancel()
        self.app._import_rec()

    def _save(self):
        self.app._read_ui_to_config()
        app_config.save(self.app.config)
        self.app._refresh_default_combo()
        self.app._sync_model_state()
        self.app._log("设置已保存。")
        self.grab_release()
        self.destroy()

    def _cancel(self):
        for n, v in self._snapshot.items():
            getattr(self.app, n).set(v)
        self.grab_release()
        self.destroy()


# ======================================================================
#  主窗口
# ======================================================================

class DubbingGUI:
    def __init__(self):
        self.root = tb.Window(title="Qwen3-TTS 配音工作台", themename="cosmo",
                              size=(1280, 880), minsize=(1120, 740))
        self.config: AppConfig = app_config.load()
        self.replacement: WordReplacement = WordReplacement.load()
        self.ref_audios: List[RefAudioItem] = list(self.config.ref_audios)
        self.role_rows: Dict[str, RoleVoiceSetting] = dict(self.config.role_settings)
        self.subtitle_items: List[SubtitleItem] = []
        self.srt_path: str = ""
        self.record: Dict[int, str] = {}
        self.cancel_event: Optional[threading.Event] = None
        self.busy = False
        self.player = WavQueuePlayer()
        self._logo_img = None
        self._model_state_cache = None
        self.video_rows: Dict[str, CharacterVideoSetting] = {
            k: CharacterVideoSetting(v.enabled, v.video_path)
            for k, v in self.config.character_videos.items()
        }
        self.video_items: List[SubtitleItem] = []
        self.video_srt_path: str = ""
        self.video_action_btns: List = []

        # 后台线程 -> UI 的消息队列
        self._ui_queue: "queue.Queue[tuple]" = queue.Queue()

        self._init_vars()
        self._apply_icon()
        self._build_ui()
        self._refresh_default_combo()
        self._refresh_role_tree()
        self._refresh_dict_tree()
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
        self.lang_var = tb.StringVar(value=c.text_lang)
        self.start_var = tb.StringVar(value=str(c.start_index))
        self.end_var = tb.StringVar(value=str(c.end_index))
        self.silence_var = tb.StringVar(value=str(c.silence_ms))
        self.original_gap_var = tb.BooleanVar(
            value=c.gap_mode == audio_merger.GAP_MODE_ORIGINAL)
        self.default_name_var = tb.StringVar(value=c.default_role_name)
        self.ffmpeg_var = tb.StringVar(value=c.ffmpeg_path)
        self.strict_var = tb.BooleanVar(value=c.strict_duration)
        self.max_speed_var = tb.StringVar(value=f"{c.max_speed_factor:.1f}")
        self.autoplay_var = tb.BooleanVar(value=getattr(c, "autoplay", True))
        self.temp_var = tb.StringVar(value=str(c.temperature))
        self.topk_var = tb.StringVar(value=str(c.top_k))
        self.topp_var = tb.StringVar(value=str(c.top_p))

        self.status_var = tb.StringVar(value="就绪")
        self.rtf_var = tb.StringVar(value="RTF --")
        self.model_state_var = tb.StringVar(value="模型 未加载")

        # 字幕生成
        self.gen_char_var = tb.StringVar(value="0.2")
        self.gen_max_var = tb.StringVar(value="6.0")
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
                 foreground="#7a7a7a", font=("Microsoft YaHei UI", 9)).pack(anchor=W)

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
                                          foreground="#b91c1c",
                                          font=("Microsoft YaHei UI", 9, "bold"))
        self.model_state_label.pack(side=RIGHT, padx=(0, 4))

        # ---------- 字幕与操作区 ----------
        cmd = tb.Frame(root, padding=(16, 4, 16, 2))
        cmd.pack(fill=X)

        row1 = tb.Frame(cmd)
        row1.pack(fill=X, pady=(0, 6))
        tb.Label(row1, text="字幕文件", foreground="#555555").pack(side=LEFT)
        tb.Entry(row1, textvariable=self.srt_path_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(8, 8))
        tb.Button(row1, text="打开字幕…", width=10, bootstyle="primary",
                  command=self._open_srt).pack(side=LEFT)

        row2 = tb.Frame(cmd)
        row2.pack(fill=X, pady=(0, 4))
        self.dub_btn = tb.Button(row2, text="▶ 开始配音", width=12, bootstyle="success",
                                 command=self._dub)
        self.dub_btn.pack(side=LEFT, padx=(0, 6))
        self.stop_btn = tb.Button(row2, text="■ 停止", width=8, bootstyle="danger-outline",
                                  command=self._stop, state=DISABLED)
        self.stop_btn.pack(side=LEFT, padx=(0, 12))
        self.merge_btn = tb.Button(row2, text="♪ 合成音频", width=11, bootstyle="primary",
                                   command=self._merge)
        self.merge_btn.pack(side=LEFT, padx=(0, 6))
        tb.Button(row2, text="输出目录", width=9, bootstyle="secondary-outline",
                  command=self._open_output).pack(side=LEFT)

        autoplay_box = tb.Frame(row2)
        autoplay_box.pack(side=RIGHT)
        tb.Label(autoplay_box, text="自动播放", foreground="#555555").pack(side=LEFT)
        tb.Checkbutton(autoplay_box, text="", variable=self.autoplay_var,
                       bootstyle="round-toggle",
                       command=self._on_autoplay_toggle).pack(side=LEFT, padx=(4, 0))

        row3 = tb.Frame(cmd)
        row3.pack(fill=X, pady=(0, 2))
        row3.columnconfigure(0, weight=1)
        self.progress = tb.Progressbar(row3, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")
        tb.Label(row3, textvariable=self.status_var, foreground="#333333",
                 width=26).grid(row=0, column=1, padx=(8, 0))
        tb.Label(row3, textvariable=self.rtf_var, foreground="#0a7a3d",
                 font=("Consolas", 10, "bold"), width=10).grid(row=0, column=2, padx=(6, 0))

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
                 foreground="#666666").grid(row=0, column=0, sticky="w", pady=(0, 4))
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
                 foreground="#999999").pack(side=LEFT, padx=(8, 0))

        right = tb.Labelframe(parent, text="字幕预览", padding=8)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self.sub_tree = tb.Treeview(
            right, columns=("index", "start", "end", "role", "text", "status"),
            show="headings", selectmode=BROWSE, height=12)
        for col, text, width, anchor in (("index", "序号", 50, CENTER),
                                         ("start", "开始", 92, W),
                                         ("end", "结束", 92, W),
                                         ("role", "角色", 70, W),
                                         ("text", "文本", 340, W),
                                         ("status", "状态", 56, CENTER)):
            self.sub_tree.heading(col, text=text)
            self.sub_tree.column(col, width=width, anchor=anchor)
        self.sub_tree.grid(row=0, column=0, sticky="nsew")
        svsb = tb.Scrollbar(right, orient=VERTICAL, command=self.sub_tree.yview)
        svsb.grid(row=0, column=1, sticky="ns")
        self.sub_tree.configure(yscrollcommand=svsb.set)

    # ---------- 字幕生成 Tab ----------

    def _build_gen_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)

        bar = tb.Frame(parent)
        tb.Label(bar, text="每字耗时(秒)").pack(side=LEFT)
        tb.Entry(bar, textvariable=self.gen_char_var, width=7, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(bar, text="每行最长(秒)").pack(side=LEFT)
        tb.Entry(bar, textvariable=self.gen_max_var, width=7, bootstyle="light").pack(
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

        tb.Label(parent, text="提示：点『保存到SRT』或『保存并加载字幕』会自动先生成字幕再保存。",
                 foreground="#666666").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._gen_result = None

    # ---------- 视频合成 Tab ----------

    def _build_video_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        row0 = tb.Frame(parent)
        row0.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        tb.Label(row0, text="视频用字幕", foreground="#555555").pack(side=LEFT)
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
        tb.Button(row3, text="打开输出目录", width=12, bootstyle="secondary-outline",
                  command=self._open_output).pack(side=LEFT, padx=(0, 12))
        tb.Label(row3, textvariable=self.video_status_var, foreground="#555555").pack(side=LEFT)
        self.video_action_btns = [self.vseg_btn, self.vmerge_btn]

    # ---------- 字典维护 Tab ----------

    def _build_dict_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        tb.Label(parent, text="替换规则：配音前按「原词 → 替换词」逐条替换（如：还房贷 → 环房贷）。"
                              "修改后点『保存字典』写入 dict.txt。",
                 foreground="#666666").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.dict_tree = tb.Treeview(parent, columns=("from", "to"),
                                     show="headings", selectmode=BROWSE, height=8)
        self.dict_tree.grid(row=1, column=0, sticky="nsew")
        self.dict_tree.heading("from", text="原词")
        self.dict_tree.heading("to", text="替换为")
        self.dict_tree.column("from", width=260, anchor=W)
        self.dict_tree.column("to", width=260, anchor=W)
        dvsb = tb.Scrollbar(parent, orient=VERTICAL, command=self.dict_tree.yview)
        dvsb.grid(row=1, column=1, sticky="ns")
        self.dict_tree.configure(yscrollcommand=dvsb.set)
        self.dict_tree.bind("<Double-1>", self._on_dict_double)

        bar = tb.Frame(parent)
        bar.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        tb.Button(bar, text="添加", width=8, bootstyle="success",
                  command=self._dict_add).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="删除选中", width=10, bootstyle="danger-outline",
                  command=self._dict_remove).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存字典", width=10, bootstyle="primary",
                  command=self._dict_save).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="重新加载", width=10, bootstyle="secondary-outline",
                  command=self._dict_reload).pack(side=LEFT)

    # ================= 模型加载/卸载 =================

    def _sync_model_state(self, force: bool = False):
        loaded = engine_bridge.is_loaded()
        if not force and self._model_state_cache == loaded:
            return
        self._model_state_cache = loaded
        self.model_state_var.set("模型 已加载" if loaded else "模型 未加载")
        self.model_state_label.configure(foreground="#15803d" if loaded else "#b91c1c")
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
        self.model_state_var.set("模型 加载中…")
        self.model_state_label.configure(foreground="#c60")
        self.load_btn.configure(state=DISABLED)
        self._log(f"正在加载模型：{model_dir} …")

        def worker():
            try:
                engine_bridge.get_engine(model_dir=model_dir, onnx_provider="DML")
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
        c.ffmpeg_path = self.ffmpeg_var.get().strip() or "ffmpeg"
        c.model_dir = self.model_dir_var.get().strip() or "model-base"
        c.last_srt_path = self.srt_path_var.get().strip()
        c.text_lang = self.lang_var.get()
        c.start_index = self._parse_int(self.start_var.get())
        c.end_index = self._parse_int(self.end_var.get())
        c.silence_ms = max(0, self._parse_int(self.silence_var.get()))
        c.gap_mode = audio_merger.GAP_MODE_ORIGINAL if self.original_gap_var.get() else "MinGap"
        c.strict_duration = self.strict_var.get()
        c.max_speed_factor = self._parse_float(self.max_speed_var.get(), 2.0)
        c.default_role_name = self.default_name_var.get()
        c.temperature = self._parse_float(self.temp_var.get(), 0.75)
        c.top_k = self._parse_int(self.topk_var.get())
        c.top_p = self._parse_float(self.topp_var.get(), 0.8)
        c.autoplay = bool(self.autoplay_var.get())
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

            self._refresh_role_tree()
            self._refresh_sub_tree()
            self._auto_set_start_index()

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

    def _auto_set_start_index(self) -> bool:
        """字幕未配音完成时，把开始序号自动设为第一个未配音字幕行编号；
        已全部配音完成则不修改开始序号。"""
        if not self.subtitle_items:
            return False
        first = self._first_undone_index()
        if first is None:
            return False
        if self._parse_int(self.start_var.get()) != first:
            self.start_var.set(str(first))
            self._log(f"开始序号自动设为 {first}（第一个未配音的字幕）。")
        return True

    def _refresh_sub_tree(self):
        self.sub_tree.delete(*self.sub_tree.get_children())
        for item in self.subtitle_items:
            self.sub_tree.insert("", END, iid=str(item.index),
                                 values=(item.index, item.start_text, item.end_text,
                                         item.role, item.text.replace("\n", " "),
                                         item.status_text))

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

        autoplay = bool(self.autoplay_var.get())
        self.player.set_enabled(autoplay)
        self.player.clear_queue()

        self.cancel_event = threading.Event()
        self._set_busy(True)
        self.rtf_var.set("RTF --")
        if not engine_bridge.is_loaded():
            # 配音会在后台自动加载模型；先把界面状态切到加载中，加载完成后轮询会同步为已加载
            self.model_state_var.set("模型 加载中…")
            self.model_state_label.configure(foreground="#c60")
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

        def worker():
            try:
                svc.run(srt, items_snapshot, cfg, replacement,
                        player=player, cancel_event=cancel,
                        model_dir=model_dir)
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
        if not enabled:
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
            max_sec = float(self.gen_max_var.get())
            if char_dur <= 0 or max_sec <= 0:
                raise ValueError("耗时必须大于 0")
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return False
        text = self.gen_input.get("1.0", END).strip()
        if not text:
            messagebox.showwarning("提示", "请先输入长文本")
            return False
        roles = [r.strip() for r in self.gen_roles.get("1.0", END).splitlines() if r.strip()]
        default_role = self.gen_default_var.get().strip() or None

        try:
            gen = SubtitleGenerator(char_duration_sec=char_dur, max_suggest_sec=max_sec)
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
            self.dict_tree.insert("", END, values=(k, v))

    def _on_dict_double(self, event):
        region = self.dict_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.dict_tree.identify_column(event.x)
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
            new = entry.get()
            entry.destroy()
            key, val = values[0], values[1]
            if col == "#1":
                self.replacement._dict.pop(key, None)
                self.replacement._dict[new] = val
            else:
                self.replacement._dict[key] = new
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
        values = self.dict_tree.item(sel[0], "values")
        self.replacement._dict.pop(values[0], None)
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
        if self.busy:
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
        self.cancel_event = cancel
        self._set_busy(True)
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

    def _video_merge(self):
        if self.busy:
            return
        if not self.video_srt_path:
            messagebox.showwarning("提示", "请先为视频合成选择字幕文件。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        srt = self.video_srt_path
        ffmpeg = self.config.ffmpeg_path
        self.cancel_event = threading.Event()
        self._set_busy(True)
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

    def _set_busy(self, busy: bool):
        self.busy = busy
        state = DISABLED if busy else NORMAL
        self.dub_btn.configure(state=state)
        self.merge_btn.configure(state=state)
        for b in self.video_action_btns:
            b.configure(state=state)
        self.stop_btn.configure(state=NORMAL if busy else DISABLED)
        self.progress["value"] = 0
        self.status_var.set("运行中…" if busy else "就绪")

    def _log(self, msg: str):
        self._ui_queue.put(("log", msg))

    def _root_after_loop(self):
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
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
                    self.progress.configure(maximum=max(1, total), value=cur)
                    self.status_var.set(msg)
                    self.video_status_var.set(msg)
                elif kind == "video_seg_done":
                    self._set_busy(False)
                    if payload:
                        self.video_status_var.set(f"分段合成完成（{payload} 段）")
                        self._log(f"视频分段合成完成：{payload} 段。点击『合并视频』生成完整视频。")
                    else:
                        self.video_status_var.set("已停止")
                elif kind == "video_merged":
                    self._set_busy(False)
                    self.video_status_var.set("合并完成")
                    messagebox.showinfo("完成", f"视频合成完成：\n{payload}")
                elif kind == "video_failed":
                    self._set_busy(False)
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
