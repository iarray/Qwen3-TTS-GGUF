"""
build_exe.py - 把 63-GUI-Dubbing.py 打包成 Windows exe（onedir 模式）

用法：
    .venv\\Scripts\\python build_exe.py

产物：
    dist\\Qwen3-TTS-Dubbing\\Qwen3-TTS-Dubbing.exe   ← 双击即可运行
    dist\\Qwen3-TTS-Dubbing\\_internal\\...          ← 运行时依赖（DLL/Python）

设计要点（这些坑都踩过，别改）：
  1. onedir 而非 onefile：bin/ 有 97MB DLL，且子进程解码器用 multiprocessing
     spawn，onefile 每次启动要解压 + spawn 会重复解压，慢且易失败。
  2. bin/ 必须作为数据文件打到 _MEIPASS/qwen3_tts_gguf/inference/bin/，
     因为 llama.py 用 __file__ 定位该目录加载 ggml/llama DLL。
  3. 模型目录 model-base/（2.3GB）不打包，外置。exe 里通过 GUI 的
     「模型目录」输入框/浏览按钮指定；默认相对路径按 exe 所在目录解析。
  4. config.json / dict.txt / record / output 由 app_paths 在 frozen 模式下
     定位到 exe 所在目录（持久化），不进 _MEIPASS。
  5. multiprocessing.freeze_support() 已在入口调用，spawn 子进程解码器可用。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_NAME = "Qwen3-TTS-Dubbing"
ENTRY = "63-GUI-Dubbing.py"
SPEC_FILE = ROOT / f"{APP_NAME}.spec"
DIST_DIR = ROOT / "dist" / APP_NAME
BUILD_DIR = ROOT / "build"

# ── 需要打进 exe 的数据文件（相对 ROOT）────────────────────────────────────
# bin/ 下的 ggml-vulkan.dll(54MB) + llama.dll + ggml-*.dll 缺一不可
BIN_SRC = ROOT / "qwen3_tts_gguf" / "inference" / "bin"
BIN_DST = "qwen3_tts_gguf/inference/bin"

# 入口如果首次运行需要默认模板配置，可按需放开（目前 config/dict 由 app_paths
# 在 exe 目录创建/读取，不强制预置）
EXTRA_DATA = []
config_src = ROOT / "config.json"
dict_src = ROOT / "dict.txt"
# 若希望 exe 首次启动自带一份默认配置，取消下面两行注释：
# if config_src.exists(): EXTRA_DATA.append((str(config_src), "."))
# if dict_src.exists(): EXTRA_DATA.append((str(dict_src), "."))
# 应用 Logo / 图标
ASSETS_SRC = ROOT / "assets"
if ASSETS_SRC.exists():
    EXTRA_DATA.append((str(ASSETS_SRC), "assets"))

# ── 动态导入 / spawn 子进程需要的 hidden imports ───────────────────────────
HIDDEN_IMPORTS = [
    # dubbing 包（配音业务层）
    "dubbing",
    "dubbing.app_config", "dubbing.app_paths", "dubbing.audio_merger",
    "dubbing.audio_tools", "dubbing.chinese_number", "dubbing.dubbing_service",
    "dubbing.engine_bridge", "dubbing.player", "dubbing.record_service",
    "dubbing.srt_parser", "dubbing.subtitle_generator", "dubbing.word_replacement",
    "dubbing.video_merger",
    # 引擎推理链
    "qwen3_tts_gguf", "qwen3_tts_gguf.inference",
    "qwen3_tts_gguf.inference.engine", "qwen3_tts_gguf.inference.llama",
    "qwen3_tts_gguf.inference.assets", "qwen3_tts_gguf.inference.encoder",
    "qwen3_tts_gguf.inference.decoder", "qwen3_tts_gguf.inference.proxy",
    "qwen3_tts_gguf.inference.talker", "qwen3_tts_gguf.inference.predictor",
    "qwen3_tts_gguf.inference.stream", "qwen3_tts_gguf.inference.voice",
    "qwen3_tts_gguf.inference.config", "qwen3_tts_gguf.inference.prompt_builder",
    "qwen3_tts_gguf.inference.batch", "qwen3_tts_gguf.inference.capturer",
    # multiprocessing spawn 子进程 worker（关键！否则子进程找不到模块）
    "qwen3_tts_gguf.inference.workers",
    "qwen3_tts_gguf.inference.workers.decoder",
    "qwen3_tts_gguf.inference.workers.speaker",
    "qwen3_tts_gguf.inference.workers.recorder",
    # schema / utils
    "qwen3_tts_gguf.inference.schema",
    "qwen3_tts_gguf.inference.schema.result",
    "qwen3_tts_gguf.inference.schema.protocol",
    "qwen3_tts_gguf.inference.schema.constants",
    "qwen3_tts_gguf.inference.schema.config",
    "qwen3_tts_gguf.inference.utils",
    # 第三方动态导入
    "ttkbootstrap", "sounddevice", "soundfile", "numpy", "onnxruntime",
    "multiprocessing", "multiprocessing.spawn",
]

SPEC_TEMPLATE = '''# -*- mode: python ; coding: utf-8 -*-
# 此文件由 build_exe.py 自动生成，请勿手改
from PyInstaller.utils.hooks import collect_all, collect_submodules
import os

datas = []
binaries = []
hiddenimports = {hidden}

# 收集 ttkbootstrap 主题资源（bootstyle 必须）
datas += collect_all("ttkbootstrap")[0]
hiddenimports += collect_submodules("ttkbootstrap")

# 收集 onnxruntime 的 DLL/providers（DML/CUDA provider 必需）
datas += collect_all("onnxruntime")[0]
binaries += collect_all("onnxruntime")[1]
hiddenimports += collect_submodules("onnxruntime")

# 收集 sounddevice / soundfile（含 libsndfile）
datas += collect_all("sounddevice")[0]
binaries += collect_all("sounddevice")[1]
datas += collect_all("soundfile")[0]
binaries += collect_all("soundfile")[1]

# llama.cpp 后端 DLL（关键：llama.py 用 __file__/bin 定位）
datas.append((r"{bin_src}", r"{bin_dst}"))

# 额外数据文件
{extra_data_lines}

a = Analysis(
    [r"{entry}"],
    pathex=[r"{root}"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=["matplotlib", "torch", "transformers", "fastapi", "uvicorn", "gradio"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="{app_name}",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,               # UPX 压缩会破坏某些 DLL 加载，禁用
    console=False,           # GUI 程序，不弹控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="{app_name}",
)
'''.format(
    hidden="[\n" + ",\n".join(f"        {h!r}" for h in HIDDEN_IMPORTS) + "\n    ]",
    bin_src=str(BIN_SRC),
    bin_dst=BIN_DST,
    extra_data_lines="\n".join(f"datas.append(({s!r}, {d!r}))" for s, d in EXTRA_DATA) or "# (无额外数据文件)",
    entry=str(ROOT / ENTRY),
    root=str(ROOT),
    app_name=APP_NAME,
)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="打包 Qwen3-TTS 配音工作台 exe")
    ap.add_argument("--distpath", default=str(ROOT / "dist"),
                    help="输出目录（默认 dist；若旧 exe 正在运行可指定 dist_new）")
    ap.add_argument("--workpath", default=str(BUILD_DIR))
    args = ap.parse_args(argv)
    distpath = Path(args.distpath).resolve()
    workpath = Path(args.workpath).resolve()
    dist_dir = distpath / APP_NAME

    if not BIN_SRC.exists():
        print(f"错误：找不到 bin 目录：{BIN_SRC}")
        return 1
    print(f"生成 spec：{SPEC_FILE}")
    SPEC_FILE.write_text(SPEC_TEMPLATE, encoding="utf-8")

    # 清理旧产物（如果旧 exe 正在运行会删不掉，可换 --distpath）
    if dist_dir.exists():
        print(f"清理旧产物：{dist_dir}")
        shutil.rmtree(dist_dir, ignore_errors=True)

    cmd = [sys.executable, "-m", "PyInstaller", str(SPEC_FILE),
           "--noconfirm", "--clean", "--distpath", str(distpath),
           "--workpath", str(workpath)]
    print("执行打包：" + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        print(f"打包失败，退出码 {rc}")
        return rc

    exe = dist_dir / f"{APP_NAME}.exe"
    print("\n" + "=" * 60)
    if exe.exists():
        size_mb = exe.stat().st_size / 1024 / 1024
        print(f"打包完成：{exe}")
        print(f"exe 大小：{size_mb:.1f} MB（依赖在 _internal/ 目录）")
        print("\n使用方法：")
        print(f"  1. 把 model-base 模型目录放到 {dist_dir} 下（或任意位置）")
        print(f"  2. 双击 {exe.name}")
        print(f"  3. 在 GUI 右上角『设置』里确认模型目录（默认相对 exe 目录的 model-base）")
        print("\n注意：config.json / dict.txt / record / output 会生成在 exe 同目录。")
    else:
        print("打包结束但未找到 exe，请检查上面的日志。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
