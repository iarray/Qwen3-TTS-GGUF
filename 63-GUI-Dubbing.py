"""
63-GUI-Dubbing.py - Qwen3-TTS 字幕配音工具（ttkbootstrap 桌面客户端）

复刻自 GPT-SoVITS-SubtitleDubbing（C#/WPF），配音环节改为直接本地调用
qwen3_tts_gguf 引擎（dubbing.engine_bridge），不再经过 HTTP API。

与原版差异：
  - 去掉「模型列表」Tab 与 API 地址/版本配置（本地直调，无模型概念）
  - 角色映射只保留「参考音频」一种声音类型
  - 配音/合成在后台线程执行，UI 通过队列轮询更新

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
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional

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

from dubbing import app_config, app_paths, audio_merger, engine_bridge, record_service
from dubbing.app_config import AppConfig, RefAudioItem, RoleVoiceSetting
from dubbing.dubbing_service import DubbingService, DubProgress
from dubbing.player import WavQueuePlayer
from dubbing.srt_parser import SubtitleItem, get_roles, parse as parse_srt
from dubbing.subtitle_generator import SubtitleGenerator, extract_line_start_names
from dubbing.word_replacement import WordReplacement

TEXT_LANGS = ["中文", "英文", "日文", "粤语", "韩文", "多语种"]


class CellCombo(tb.Combobox):
    """覆盖在 Treeview 单元格上的下拉框（替代 WPF DataGridTemplateColumn 的编辑态 ComboBox）"""

    def __init__(self, master, values: List[str], on_select):
        super().__init__(master, values=values, bootstyle="light")
        self._on_select = on_select
        self.bind("<<ComboboxSelected>>", self._selected)
        self.bind("<FocusOut>", lambda e: self.destroy())
        self.bind("<Escape>", lambda e: self.destroy())

    def _selected(self, _event=None):
        val = self.get()
        self.destroy()
        if self._on_select:
            self._on_select(val)


class DubbingGUI:
    def __init__(self):
        self.root = tb.Window(title="Qwen3-TTS 字幕配音工具", themename="cosmo",
                              size=(1280, 900), minsize=(1100, 760))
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

        # 后台线程 -> UI 的消息队列
        self._ui_queue: "queue.Queue[tuple]" = queue.Queue()

        self._build_ui()
        self._load_config_to_ui()
        self._root_after_loop()
        self._sync_model_state()  # 初始化模型加载/卸载按钮状态

        # 启动时恢复上次字幕
        if self.config.last_srt_path and Path(self.config.last_srt_path).exists():
            self._load_srt(self.config.last_srt_path)
        else:
            self._log("请点击『打开字幕』选择 SRT 字幕文件。")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    # ================= UI 构建 =================

    def _build_ui(self):
        root = self.root

        # ---------- 顶部参数区 ----------
        top = tb.Frame(root, padding=(10, 8, 10, 4))
        top.pack(fill=X)

        # 第 1 行：字幕文件
        row1 = tb.Frame(top)
        row1.pack(fill=X, pady=(0, 4))
        tb.Label(row1, text="字幕文件").pack(side=LEFT)
        self.srt_path_var = tb.StringVar(value=self.config.last_srt_path)
        tb.Entry(row1, textvariable=self.srt_path_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(4, 6))
        tb.Button(row1, text="打开字幕…", width=10, bootstyle="primary",
                  command=self._open_srt).pack(side=RIGHT)

        # 第 1.5 行：模型目录（引擎加载路径）
        row_model = tb.Frame(top)
        row_model.pack(fill=X, pady=(0, 4))
        tb.Label(row_model, text="模型目录").pack(side=LEFT)
        self.model_dir_var = tb.StringVar(value=self.config.model_dir)
        tb.Entry(row_model, textvariable=self.model_dir_var, bootstyle="light").pack(
            side=LEFT, fill=X, expand=True, padx=(4, 6))
        self.model_state_var = tb.StringVar(value="未加载")
        self.model_state_label = tb.Label(row_model, textvariable=self.model_state_var,
                                          foreground="#a00", font=("Consolas", 9, "bold"), width=8)
        self.model_state_label.pack(side=RIGHT, padx=(0, 6))
        self.unload_btn = tb.Button(row_model, text="卸载模型", width=10,
                                    command=self._unload_model, state=DISABLED)
        self.unload_btn.pack(side=RIGHT, padx=(0, 6))
        self.load_btn = tb.Button(row_model, text="加载模型", width=10,
                                  bootstyle="primary", command=self._load_model)
        self.load_btn.pack(side=RIGHT, padx=(0, 6))
        tb.Button(row_model, text="浏览…", width=8,
                  command=self._browse_model_dir).pack(side=RIGHT)

        # 第 2 行：语言/区间/静音
        row2 = tb.Frame(top)
        row2.pack(fill=X, pady=(0, 4))
        tb.Label(row2, text="文本语言").pack(side=LEFT)
        self.lang_var = tb.StringVar(value=self.config.text_lang)
        tb.Combobox(row2, textvariable=self.lang_var, values=TEXT_LANGS, width=8,
                    state="readonly", bootstyle="light").pack(side=LEFT, padx=(4, 12))
        tb.Label(row2, text="开始序号(0=全部)").pack(side=LEFT)
        self.start_var = tb.StringVar(value=str(self.config.start_index))
        tb.Entry(row2, textvariable=self.start_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(row2, text="结束序号(0=全部)").pack(side=LEFT)
        self.end_var = tb.StringVar(value=str(self.config.end_index))
        tb.Entry(row2, textvariable=self.end_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(row2, text="片段间静音(ms)").pack(side=LEFT)
        self.silence_var = tb.StringVar(value=str(self.config.silence_ms))
        tb.Entry(row2, textvariable=self.silence_var, width=7, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        self.original_gap_var = tb.BooleanVar(
            value=self.config.gap_mode == audio_merger.GAP_MODE_ORIGINAL)
        tb.Checkbutton(row2, text="按原字幕间隔留白", variable=self.original_gap_var,
                       bootstyle="round-toggle").pack(side=LEFT)

        # 第 3 行：默认角色/ffmpeg/严格时长/提速/自动播放
        row3 = tb.Frame(top)
        row3.pack(fill=X, pady=(0, 4))
        tb.Label(row3, text="默认角色").pack(side=LEFT)
        self.default_name_var = tb.StringVar(value=self.config.default_role_name)
        self.default_name_combo = tb.Combobox(row3, textvariable=self.default_name_var,
                                              width=18, bootstyle="light")
        self.default_name_combo.pack(side=LEFT, padx=(4, 12))
        tb.Label(row3, text="ffmpeg路径").pack(side=LEFT)
        self.ffmpeg_var = tb.StringVar(value=self.config.ffmpeg_path)
        tb.Entry(row3, textvariable=self.ffmpeg_var, width=22, bootstyle="light").pack(
            side=LEFT, padx=(4, 4))
        tb.Button(row3, text="浏览", width=6, command=self._browse_ffmpeg).pack(side=LEFT, padx=(0, 12))
        self.strict_var = tb.BooleanVar(value=self.config.strict_duration)
        tb.Checkbutton(row3, text="严格匹配字幕时长", variable=self.strict_var,
                       bootstyle="round-toggle").pack(side=LEFT, padx=(0, 12))
        tb.Label(row3, text="最高提速(倍)").pack(side=LEFT)
        self.max_speed_var = tb.StringVar(value=f"{self.config.max_speed_factor:.1f}")
        tb.Entry(row3, textvariable=self.max_speed_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(row3, text="自动播放").pack(side=LEFT)
        self.autoplay_var = tb.BooleanVar(value=True)
        tb.Checkbutton(row3, text="", variable=self.autoplay_var,
                       bootstyle="round-toggle").pack(side=LEFT)

        # 第 4 行：操作按钮 + 采样参数
        row4 = tb.Frame(top)
        row4.pack(fill=X, pady=(0, 2))
        self.dub_btn = tb.Button(row4, text="配 音", width=10, bootstyle="success",
                                 command=self._dub)
        self.dub_btn.pack(side=LEFT, padx=(0, 6))
        self.stop_btn = tb.Button(row4, text="停 止", width=8, bootstyle="danger",
                                  command=self._stop, state=DISABLED)
        self.stop_btn.pack(side=LEFT, padx=(0, 12))
        self.merge_btn = tb.Button(row4, text="合 成", width=10, bootstyle="primary",
                                   command=self._merge)
        self.merge_btn.pack(side=LEFT, padx=(0, 6))
        tb.Button(row4, text="导入记录", width=10, command=self._import_rec).pack(
            side=LEFT, padx=(0, 6))
        tb.Button(row4, text="保存配置", width=10, command=self._save_config).pack(
            side=LEFT, padx=(0, 6))
        tb.Button(row4, text="打开输出目录", width=12, command=self._open_output).pack(
            side=LEFT, padx=(0, 12))
        tb.Label(row4, text="Temperature").pack(side=LEFT)
        self.temp_var = tb.StringVar(value=str(self.config.temperature))
        tb.Entry(row4, textvariable=self.temp_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 8))
        tb.Label(row4, text="Top_K").pack(side=LEFT)
        self.topk_var = tb.StringVar(value=str(self.config.top_k))
        tb.Entry(row4, textvariable=self.topk_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 8))
        tb.Label(row4, text="Top_P").pack(side=LEFT)
        self.topp_var = tb.StringVar(value=str(self.config.top_p))
        tb.Entry(row4, textvariable=self.topp_var, width=6, bootstyle="light").pack(
            side=LEFT, padx=(4, 0))

        # ---------- 主体 ----------
        body = tb.Frame(root, padding=(10, 4, 10, 4))
        body.pack(fill=BOTH, expand=True)
        body.columnconfigure(0, minsize=430)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # 左：参考音频表格
        left = tb.Labelframe(body, text="参考音频（克隆音色）", padding=4)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.ref_tree = tb.Treeview(
            left, columns=("name", "path", "text", "lang"),
            show="headings", selectmode=EXTENDED, height=12)
        self.ref_tree.grid(row=0, column=0, sticky="nsew")
        for col, text, width in (("name", "名称", 90), ("path", "音频路径", 160),
                                 ("text", "参考文本", 130), ("lang", "语言", 56)):
            self.ref_tree.heading(col, text=text)
            self.ref_tree.column(col, width=width, anchor=W)
        vsb = tb.Scrollbar(left, orient=VERTICAL, command=self.ref_tree.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        self.ref_tree.configure(yscrollcommand=vsb.set)

        ref_btns = tb.Frame(left)
        ref_btns.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        tb.Button(ref_btns, text="添加参考音频", width=13, command=self._add_ref).pack(
            side=LEFT, padx=(0, 6))
        tb.Button(ref_btns, text="删除选中", width=9, command=self._remove_ref).pack(side=LEFT)

        # 右：角色映射 + 字幕预览 + 进度
        right = tb.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.rowconfigure(3, weight=1)
        right.columnconfigure(0, weight=1)

        tb.Label(right, text="角色映射：角色名来自字幕中的 [角色名] 标记，未标记的台词归入『默认』角色",
                 foreground="#666666").grid(row=0, column=0, sticky="w", pady=(0, 2))

        # 角色映射表格（启用列用 checkbox 文本模拟；声音列点击弹覆盖 ComboBox）
        self.role_tree = tb.Treeview(
            right, columns=("role", "enabled", "voice"),
            show="headings", selectmode=BROWSE, height=9)
        self.role_tree.grid(row=1, column=0, sticky="nsew")
        self.role_tree.heading("role", text="角色")
        self.role_tree.heading("enabled", text="启用")
        self.role_tree.heading("voice", text="声音（参考音频）")
        self.role_tree.column("role", width=100, anchor=W)
        self.role_tree.column("enabled", width=50, anchor=CENTER)
        self.role_tree.column("voice", width=200, anchor=W)
        rvsb = tb.Scrollbar(right, orient=VERTICAL, command=self.role_tree.yview)
        rvsb.grid(row=1, column=1, sticky="ns")
        self.role_tree.configure(yscrollcommand=rvsb.set)
        self.role_tree.bind("<Double-1>", self._on_role_cell_double)

        tb.Label(right, text="字幕预览", font=("Segoe UI", 9, "bold")).grid(
            row=2, column=0, sticky="w", pady=(6, 2))

        self.sub_tree = tb.Treeview(
            right, columns=("index", "start", "end", "role", "text", "status"),
            show="headings", selectmode=BROWSE, height=10)
        self.sub_tree.grid(row=3, column=0, sticky="nsew")
        for col, text, width, anchor in (("index", "序号", 46, CENTER), ("start", "开始", 84, W),
                                         ("end", "结束", 84, W), ("role", "角色", 66, W),
                                         ("text", "文本", 300, W), ("status", "状态", 52, CENTER)):
            self.sub_tree.heading(col, text=text)
            self.sub_tree.column(col, width=width, anchor=anchor)
        svsb = tb.Scrollbar(right, orient=VERTICAL, command=self.sub_tree.yview)
        svsb.grid(row=3, column=1, sticky="ns")
        self.sub_tree.configure(yscrollcommand=svsb.set)

        # 进度条 + 状态
        prog_row = tb.Frame(right)
        prog_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        prog_row.columnconfigure(0, weight=1)
        self.progress = tb.Progressbar(prog_row, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.status_var = tb.StringVar(value="就绪")
        tb.Label(prog_row, textvariable=self.status_var, foreground="#333333",
                 width=28).grid(row=0, column=1, padx=(8, 0))
        self.rtf_var = tb.StringVar(value="RTF --")
        tb.Label(prog_row, textvariable=self.rtf_var, foreground="#0a6",
                 font=("Consolas", 10, "bold"), width=11).grid(row=0, column=2, padx=(8, 0))

        # ---------- 底部 Notebook：运行日志 / 字典维护 / 字幕生成 ----------
        self.bottom_nb = tb.Notebook(root, bootstyle="light")
        self.bottom_nb.pack(fill=BOTH, padx=10, pady=(0, 8))

        # Tab1: 运行日志
        log_frame = tb.Frame(self.bottom_nb, padding=4)
        self.bottom_nb.add(log_frame, text="运行日志")
        self.log_text = tb.ScrolledText(log_frame, height=8, bootstyle="light",
                                        wrap=WORD, font=("Consolas", 9))
        self.log_text.pack(fill=BOTH, expand=True)
        self.log_text.configure(state=DISABLED)

        # Tab2: 字典维护
        dict_frame = tb.Frame(self.bottom_nb, padding=6)
        self.bottom_nb.add(dict_frame, text="字典维护")
        self._build_dict_tab(dict_frame)

        # Tab3: 字幕生成
        gen_frame = tb.Frame(self.bottom_nb, padding=6)
        self.bottom_nb.add(gen_frame, text="字幕生成")
        self._build_gen_tab(gen_frame)

        self._refresh_ref_tree()
        self._refresh_default_combo()
        self._refresh_role_tree()
        self._refresh_dict_tree()

    # ================= 字典维护 Tab =================

    def _build_dict_tab(self, parent):
        """字典维护：Treeview 增删改，替代记事本编辑 dict.txt"""
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        tip = tb.Label(parent, text="替换规则：配音前按「原词 → 替换词」逐条替换（如：还房贷 → 环房贷）。"
                                    "修改后点『保存字典』写入 dict.txt。",
                       foreground="#666666")
        tip.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        self.dict_tree = tb.Treeview(parent, columns=("from", "to"),
                                     show="headings", selectmode=BROWSE, height=6)
        self.dict_tree.grid(row=1, column=0, sticky="nsew")
        self.dict_tree.heading("from", text="原词")
        self.dict_tree.heading("to", text="替换为")
        self.dict_tree.column("from", width=200, anchor=W)
        self.dict_tree.column("to", width=200, anchor=W)
        dvsb = tb.Scrollbar(parent, orient=VERTICAL, command=self.dict_tree.yview)
        dvsb.grid(row=1, column=1, sticky="ns")
        self.dict_tree.configure(yscrollcommand=dvsb.set)
        self.dict_tree.bind("<Double-1>", self._on_dict_double)

        bar = tb.Frame(parent)
        bar.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        tb.Button(bar, text="添加", width=8, command=self._dict_add).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="删除选中", width=10, command=self._dict_remove).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存字典", width=10, bootstyle="success",
                  command=self._dict_save).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="重新加载", width=10, command=self._dict_reload).pack(side=LEFT)

    def _refresh_dict_tree(self):
        self.dict_tree.delete(*self.dict_tree.get_children())
        for k, v in self.replacement._dict.items():
            self.dict_tree.insert("", END, values=(k, v))

    def _on_dict_double(self, event):
        """双击单元格弹出 Entry 覆盖层编辑"""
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
                # 改原词：删旧键加新键
                self.replacement._dict.pop(key, None)
                self.replacement._dict[new] = val
            else:
                self.replacement._dict[key] = new
            self._refresh_dict_tree()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)

    def _dict_add(self):
        win = tb.Toplevel(title="添加替换规则", resizable=(False, False))
        win.geometry("360x130")
        win.transient(self.root)
        tb.Label(win, text="原词：").grid(row=0, column=0, sticky="w", padx=12, pady=(12, 4))
        frm = tb.Entry(win, bootstyle="light")
        frm.grid(row=0, column=1, sticky="ew", padx=12, pady=(12, 4))
        tb.Label(win, text="替换为：").grid(row=1, column=0, sticky="w", padx=12, pady=4)
        to = tb.Entry(win, bootstyle="light")
        to.grid(row=1, column=1, sticky="ew", padx=12, pady=4)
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
            row=2, column=1, sticky="e", padx=12, pady=8)
        frm.focus_set()

    def _dict_remove(self):
        sel = self.dict_tree.selection()
        if not sel:
            return
        values = self.dict_tree.item(sel[0], "values")
        self.replacement._dict.pop(values[0], None)
        self._refresh_dict_tree()

    def _dict_save(self):
        try:
            from dubbing import app_paths
            lines = [f"{k},{v}" for k, v in self.replacement._dict.items()]
            app_paths.DICT_FILE.write_text("\n".join(lines), encoding="utf-8")
            self._log(f"字典已保存：{len(lines)} 条规则 → {app_paths.DICT_FILE}")
        except Exception as e:
            messagebox.showerror("错误", f"保存字典失败：{e}")

    def _dict_reload(self):
        self.replacement = WordReplacement.load()
        self._refresh_dict_tree()
        self._log("字典已重新加载。")

    # ================= 字幕生成 Tab =================

    def _build_gen_tab(self, parent):
        """长文本转多角色字幕（移植自 srt-helper）"""
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)

        # 顶部参数行
        bar = tb.Frame(parent)
        tb.Label(bar, text="每字耗时(秒)").pack(side=LEFT)
        self.gen_char_var = tb.StringVar(value="0.2")
        tb.Entry(bar, textvariable=self.gen_char_var, width=7, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(bar, text="每行最长(秒)").pack(side=LEFT)
        self.gen_max_var = tb.StringVar(value="6.0")
        tb.Entry(bar, textvariable=self.gen_max_var, width=7, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Label(bar, text="默认角色").pack(side=LEFT)
        self.gen_default_var = tb.StringVar(value="默认")
        tb.Entry(bar, textvariable=self.gen_default_var, width=10, bootstyle="light").pack(
            side=LEFT, padx=(4, 12))
        tb.Button(bar, text="提取角色", width=10, command=self._gen_extract_roles).pack(
            side=LEFT, padx=(0, 6))
        tb.Button(bar, text="生成字幕", width=10, bootstyle="success",
                  command=self._gen_subs).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存到SRT", width=11, bootstyle="primary",
                  command=self._gen_save_srt).pack(side=LEFT, padx=(0, 6))
        tb.Button(bar, text="保存并加载字幕", width=15, bootstyle="info",
                  command=self._gen_save_and_load).pack(side=LEFT)
        bar.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        # 左侧：长文本输入 + 角色列表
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

        # 右侧：生成的 SRT 预览
        right = tb.Frame(parent)
        right.grid(row=1, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        tb.Label(right, text="生成的 SRT 预览").grid(row=0, column=0, sticky="w")
        self.gen_output = tb.ScrolledText(right, height=12, bootstyle="light", wrap=WORD)
        self.gen_output.grid(row=1, column=0, sticky="nsew")

        gen_tip = tb.Label(parent, text="提示：生成后点『保存并加载字幕』可直接把结果载入配音工作区并配置角色映射。",
                           foreground="#666666")
        gen_tip.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _gen_extract_roles(self):
        text = self.gen_input.get("1.0", END)
        names = extract_line_start_names(text)
        self.gen_roles.delete("1.0", END)
        self.gen_roles.insert("1.0", "\n".join(names))
        self._log(f"自动提取到 {len(names)} 个角色：{', '.join(names)}")

    def _gen_subs(self):
        try:
            char_dur = float(self.gen_char_var.get())
            max_sec = float(self.gen_max_var.get())
            if char_dur <= 0 or max_sec <= 0:
                raise ValueError("耗时必须大于 0")
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        text = self.gen_input.get("1.0", END).strip()
        if not text:
            messagebox.showwarning("提示", "请先输入长文本")
            return
        roles = [r.strip() for r in self.gen_roles.get("1.0", END).splitlines() if r.strip()]
        default_role = self.gen_default_var.get().strip() or None

        try:
            gen = SubtitleGenerator(char_duration_sec=char_dur, max_suggest_sec=max_sec)
            result = gen.generate(text, roles, default_role=default_role)
        except Exception as e:
            messagebox.showerror("错误", f"生成失败：{e}")
            return

        self.gen_output.delete("1.0", END)
        self.gen_output.insert("1.0", result.srt_text)
        self._gen_result = result
        self._log(f"字幕生成完成：{result.item_count} 条，总时长 {result.total_duration:.1f}s，"
                  f"角色 {', '.join(result.roles) if result.roles else '无'}")

    def _gen_save_srt(self):
        result = getattr(self, "_gen_result", None)
        if result is None or not result.srt_text:
            messagebox.showwarning("提示", "请先点击『生成字幕』")
            return
        path = filedialog.asksaveasfilename(
            title="保存 SRT 字幕",
            defaultextension=".srt",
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
        """生成结果保存为 SRT 并立即加载到配音工作区（字幕/角色映射/进度）。"""
        result = getattr(self, "_gen_result", None)
        if result is None or not result.srt_text:
            messagebox.showwarning("提示", "请先点击『生成字幕』")
            return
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
        # 加载到配音工作区：字幕表格 + 角色映射 + 记录
        self._load_srt(path)
        # 切回主工作区（顶部字幕路径已由 _load_srt 填好）
        try:
            self.bottom_nb.select(0)
        except Exception:
            pass
        self._log(f"已把生成的字幕加载到配音工作区：{path}")

    # ================= 配置 <-> UI =================

    def _load_config_to_ui(self):
        pass  # 变量初始化时已从 config 读取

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
        c.ref_audios = list(self.ref_audios)
        c.role_settings = dict(self.role_rows)

    def _save_config(self):
        self._read_ui_to_config()
        app_config.save(self.config)
        self._log("配置已保存。")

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

    # ================= 字幕 =================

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
            # 与原 C# 版一致：每次打开字幕时用「当前字幕出现的角色」重建映射表，
            # 从已保存的 config.role_settings 继承历史配置（名字/启用状态），
            # 而不是把配置里全部历史角色都显示出来。
            new_rows: Dict[str, RoleVoiceSetting] = {}
            for role in roles:
                saved = self.config.role_settings.get(role)
                if saved is not None:
                    new_rows[role] = RoleVoiceSetting(enabled=saved.enabled, name=saved.name)
                else:
                    # 新角色：尝试按角色名智能匹配已有音色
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

            self.config.last_srt_path = path
            self._read_ui_to_config()
            app_config.save(self.config)
            self._log(f"已加载字幕：{path}（{len(items)} 条，角色 {len(roles)} 个，"
                      f"已有记录 {len(self.record)} 条）")
        except Exception as e:
            self._log(f"加载字幕失败：{e}")

    # ================= 参考音频 =================

    def _refresh_ref_tree(self):
        self.ref_tree.delete(*self.ref_tree.get_children())
        for r in self.ref_audios:
            self.ref_tree.insert("", END, values=(r.name, r.audio_path, r.text, r.language))

    def _refresh_default_combo(self):
        names = [r.name for r in self.ref_audios]
        self.default_name_combo.configure(values=names)
        if self.default_name_var.get() not in names:
            self.default_name_var.set("")

    def _add_ref(self):
        path = filedialog.askopenfilename(
            title="选择参考音频",
            filetypes=[("音频文件", "*.wav *.mp3 *.flac"), ("所有文件", "*.*")])
        if not path:
            return
        item = RefAudioItem(
            name=Path(path).stem,
            audio_path=path,
            language=self.lang_var.get() or "中文",
        )
        self.ref_audios.append(item)
        self._refresh_ref_tree()
        self._refresh_default_combo()
        self._refresh_role_tree()
        self._save_config_quiet()
        self._log(f"已添加参考音频：{Path(path).name}")

    def _remove_ref(self):
        sel = self.ref_tree.selection()
        if not sel:
            return
        # 按显示顺序映射回 ref_audios
        all_items = list(self.ref_tree.get_children())
        removed = 0
        for iid in reversed(sel):
            pos = all_items.index(iid)
            if pos < len(self.ref_audios):
                self.ref_audios.pop(pos)
                removed += 1
        self._refresh_ref_tree()
        self._refresh_default_combo()
        self._refresh_role_tree()
        self._save_config_quiet()
        self._log(f"已删除 {removed} 个参考音频")

    def _on_ref_cell_edit(self, _event=None):
        """双击参考音频行 -> 弹层编辑（简化：直接打开文件对话框重新选择）"""
        pass

    # ================= 角色映射 =================

    def _refresh_role_tree(self):
        self.role_tree.delete(*self.role_tree.get_children())
        voice_names = [r.name for r in self.ref_audios]
        for role, setting in self.role_rows.items():
            enabled_text = "✓" if setting.enabled else "✗"
            self.role_tree.insert("", END, iid=role,
                                  values=(role, enabled_text, setting.name))
        # 缓存可选声音名，供覆盖层用
        self._role_voice_names = voice_names

    def _guess_voice_for_role(self, role: str) -> str:
        """新角色的智能音色匹配：按角色名关键字匹配已有参考音频名，找不到则留空"""
        names = [r.name for r in self.ref_audios]
        if not names:
            return ""
        # 精确匹配
        if role in names:
            return role
        # 关键字包含匹配（如角色"Michael"匹配"男_中年"无果，但"女_X"类角色可匹配）
        for name in names:
            if role and (role in name or name in role):
                return name
        # 默认角色用 config 的默认音色兜底
        if role == "默认" and self.config.default_role_name in names:
            return self.config.default_role_name
        return ""

    def _on_role_cell_double(self, event):
        """双击角色行：在声音列弹出覆盖 ComboBox"""
        region = self.role_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.role_tree.identify_column(event.x)
        row_iid = self.role_tree.identify_row(event.y)
        if not row_iid:
            return
        setting = self.role_rows.get(row_iid)
        if setting is None:
            return

        if col == "#2":  # 启用列：直接切换
            setting.enabled = not setting.enabled
            self._refresh_role_tree()
            self._save_config_quiet()
            return

        if col == "#3":  # 声音列：弹覆盖 ComboBox
            bbox = self.role_tree.bbox(row_iid, col)
            if not bbox:
                return
            x, y, w, h = bbox
            # 覆盖层定位到 Treeview 内部坐标
            combo = CellCombo(self.role_tree, values=self._role_voice_names,
                              on_select=lambda v: self._on_role_voice_selected(row_iid, v))
            combo.place(in_=self.role_tree, x=x, y=y, width=w, height=h)
            combo.set(setting.name)
            combo.focus_set()

    def _on_role_voice_selected(self, role: str, voice_name: str):
        setting = self.role_rows.get(role)
        if setting is None:
            return
        setting.name = voice_name
        self._refresh_role_tree()
        self._save_config_quiet()

    # ================= 字幕预览 =================

    def _refresh_sub_tree(self):
        self.sub_tree.delete(*self.sub_tree.get_children())
        for item in self.subtitle_items:
            self.sub_tree.insert("", END, iid=str(item.index),
                                 values=(item.index, item.start_text, item.end_text,
                                         item.role, item.text.replace("\n", " "),
                                         item.status_text))

    # ================= 配音 / 合成 =================

    def _dub(self):
        if self.busy:
            return
        if not self.srt_path or not Path(self.srt_path).exists():
            self._log("请先打开字幕文件。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        if not self.subtitle_items:
            self._log("字幕为空。")
            return

        autoplay = self.autoplay_var.get()
        if autoplay:
            self.player.resume()
        self.player.clear_queue()

        self.cancel_event = threading.Event()
        self._set_busy(True)
        self.rtf_var.set("RTF --")

        svc = DubbingService()
        svc.on_log = lambda msg: self._ui_queue.put(("log", msg))
        svc.on_progress = lambda p: self._ui_queue.put(("progress", p))
        svc.on_error = lambda p: self._ui_queue.put(("error", p))

        items_snapshot = list(self.subtitle_items)
        srt = self.srt_path
        cfg = self.config
        replacement = self.replacement
        player = self.player if autoplay else None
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
            self._log(f"已导入记录：{path}（{len(self.record)} 条）")
        except Exception as e:
            self._log(f"导入记录失败：{e}")

    def _open_output(self):
        app_paths.ensure_dirs()
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", str(app_paths.OUTPUT_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(app_paths.OUTPUT_DIR)])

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

    # ================= 模型加载/卸载 =================

    def _sync_model_state(self):
        """根据引擎实际状态刷新加载/卸载按钮与状态标签。"""
        loaded = engine_bridge.is_loaded()
        self.model_state_var.set("已加载" if loaded else "未加载")
        self.model_state_label.configure(foreground="#0a6" if loaded else "#a00")
        self.load_btn.configure(state=DISABLED if loaded else NORMAL)
        self.unload_btn.configure(state=NORMAL if loaded else DISABLED)

    def _resolve_model_dir(self, model_dir: str) -> str:
        """打包后相对模型目录按 exe 所在目录解析（exe 双击时 cwd 不确定）。"""
        p = Path(model_dir)
        if not p.is_absolute() and getattr(sys, "frozen", False):
            return str(ROOT / p)
        return str(p)

    def _load_model(self):
        """手动加载模型（后台线程，避免阻塞 UI）。已加载则不重复加载。"""
        if engine_bridge.is_loaded():
            self._log("模型已加载，无需重复加载。")
            return
        self._read_ui_to_config()
        app_config.save(self.config)
        model_dir = self._resolve_model_dir(self.config.model_dir)
        self.model_state_var.set("加载中…")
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
        """手动卸载模型，释放显存。"""
        if not engine_bridge.is_loaded():
            self._log("模型未加载。")
            return
        engine_bridge.shutdown_engine()
        self._sync_model_state()
        self._log("模型已卸载，显存已释放。")

    # ================= busy / 日志 / 队列 =================

    def _set_busy(self, busy: bool):
        self.busy = busy
        state = DISABLED if busy else NORMAL
        self.dub_btn.configure(state=state)
        self.merge_btn.configure(state=state)
        self.stop_btn.configure(state=NORMAL if busy else DISABLED)
        self.progress["value"] = 0
        self.status_var.set("运行中…" if busy else "就绪")

    def _log(self, msg: str):
        self._ui_queue.put(("log", msg))

    def _save_config_quiet(self):
        self._read_ui_to_config()
        app_config.save(self.config)

    def _root_after_loop(self):
        """轮询 UI 消息队列（tkinter 非线程安全，所有更新经此回到主线程）"""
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
                elif kind == "error":
                    messagebox.showwarning("配音异常", payload.message)
                elif kind == "model_loaded":
                    self._sync_model_state()
                    self._log("模型加载完成，引擎就绪。")
                elif kind == "model_load_failed":
                    self._sync_model_state()
                    self._log(f"模型加载失败：{payload}")
                    messagebox.showerror("加载失败", f"模型加载失败：{payload}")
                elif kind == "dub_done":
                    self._set_busy(False)
                    self._sync_model_state()  # 配音可能自动加载了引擎
                    self.record = record_service.load(self.srt_path)
                    for item in self.subtitle_items:
                        p = self.record.get(item.index)
                        item.done = bool(p) and Path(p).exists()
                        if item.done:
                            item.audio_path = p
                    self._refresh_sub_tree()
                    self._log(f"配音流程结束，当前记录 {len(self.record)} 条。"
                              f"点击『合成』可合并为长音频。")
                elif kind == "merge_done":
                    self._set_busy(False)
                    if payload:
                        output, mapping = payload
                        messagebox.showinfo("完成",
                                            f"合成完成：\n{output}\n\n时间轴映射表：\n{mapping}")
        except queue.Empty:
            pass
        self.root.after(80, self._root_after_loop)

    def _append_log(self, msg: str):
        self.log_text.configure(state=NORMAL)
        self.log_text.insert(END, f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        # 超长截断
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
        self.root.destroy()


if __name__ == "__main__":
    DubbingGUI()