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
  6. 重打包不整个删 dist 目录（record/output 几个 G，备份恢复纯属浪费硬盘写入）：
     清理只删 _internal 和旧 exe，用户数据原地不动；模型权重也不拷，
     直接在设置里把模型目录指向项目的 models\（要拷就加 --sync-models）。
     COLLECT 会 rmtree 整个 APP_NAME 目录，所以推荐 --no-clean 构建到
     dist_new，再把 _internal + exe 拷进已有目录（用户数据全程不挪）。
"""
from __future__ import annotations

import os
import shutil
import stat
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
# 多音字数据（同音候选表 + 最常见读音表）
POLYPHONE_DATA_SRC = ROOT / "dubbing" / "data"
if POLYPHONE_DATA_SRC.exists():
    EXTRA_DATA.append((str(POLYPHONE_DATA_SRC), "dubbing/data"))

# 多音字 g2pW 模型（int8 量化版 159MB，不拷 635MB 的 fp32 版）。
# 默认**不随打包拷贝**——在设置里把「多音字模型目录」直接指向项目的
# models\g2pw 即可，省掉每次 159MB 的硬盘写入；要随 exe 分发就加
# --sync-models，拷到 exe 同目录 models\g2pw（与 app_paths.POLYPHONE_DIR 对应）。
POLYPHONE_MODEL_SRC = ROOT / "models" / "g2pw"
POLYPHONE_MODEL_FILES = (
    "g2pw.int8.onnx",
    "vocab.txt",
    "POLYPHONIC_CHARS.txt",
    "bopomofo_to_pinyin_wo_tune_dict.json",
    "bert-base-chinese_s2t_dict.txt",
)

# ── 动态导入 / spawn 子进程需要的 hidden imports ───────────────────────────
HIDDEN_IMPORTS = [
    # dubbing 包（配音业务层）
    "dubbing",
    "dubbing.app_config", "dubbing.app_paths", "dubbing.audio_merger",
    "dubbing.audio_tools", "dubbing.chinese_number", "dubbing.dubbing_service",
    "dubbing.engine_bridge", "dubbing.player", "dubbing.polyphone",
    "dubbing.g2pw_engine",
    "dubbing.record_service", "dubbing.sensitive_words", "dubbing.srt_parser",
    "dubbing.subtitle_generator", "dubbing.word_replacement",
    "dubbing.prosody", "dubbing.rhy_engine", "dubbing.spanpsp_engine",
    "dubbing.video_merger",
    # 多音字消歧依赖（g2pW ONNX 推理 + 读音交叉校验）
    "jieba", "pypinyin", "pypinyin.phrases_dict",
    "onnxruntime", "numpy",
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

# 多音字检测：jieba 词典 / pypinyin 数据
datas += collect_all("jieba")[0]
binaries += collect_all("jieba")[1]
hiddenimports += collect_submodules("jieba")
datas += collect_all("pypinyin")[0]
binaries += collect_all("pypinyin")[1]
hiddenimports += collect_submodules("pypinyin")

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


# exe 同目录下的持久化用户数据（app_paths 在 frozen 模式定位到 exe 目录）
PERSIST_NAMES = ("config.json", "dict.txt", "sensitive_words.txt",
                 "polyphone_whitelist.txt", "record", "output")


def _rm_tree(path: Path) -> str:
    """删除一个目录或文件，返回 '目录' / '文件' / ''（不存在）

    不用 shutil.rmtree(ignore_errors=True) 是因为它失败时静默：
    exe 正在运行、文件被占用时会留残骸却毫无提示。这里逐层下钻，
    报出到底哪个路径删不掉，方便判断是不是要关掉 exe。
    只读文件先 chmod 掉只读位再删（否则 WinError 5）。
    """
    if not path.exists() and not path.is_symlink():
        return ""
    if path.is_file() or path.is_symlink():
        _unlink(path)
        return "文件"
    for child in path.iterdir():
        _rm_tree(child)
    for _ in range(5):  # 有删不掉的子项时逐个再试一轮，最后 rmdir
        try:
            path.rmdir()
            return "目录"
        except OSError:
            try:
                victim = next(child for child in path.iterdir())
            except StopIteration:
                break
            if victim.is_file() or victim.is_symlink():
                _unlink(victim)
            else:
                _rm_tree(victim)
    return "目录(残留)"


def _unlink(path: Path) -> None:
    """删文件，只读属性先清掉"""
    try:
        path.unlink()
    except OSError:
        try:
            path.chmod(stat.S_IWRITE)
            path.unlink()
        except OSError:
            raise


def _clean_files(dist_dir: Path) -> list[str]:
    """只删 dist_dir 下的 _internal\\ 与 Qwen3-TTS-Dubbing.exe，其余原地不动

    刻意不整个删 dist_dir：exe 同目录还有用户数据（config.json / dict.txt /
    sensitive_words.txt / polyphone_whitelist.txt / models\\ / record\\ / output\\），
    record+output 动辄几个 G，删了就得备份恢复，纯浪费硬盘写入。
    """
    removed = []
    for name in ("_internal", f"{APP_NAME}.exe"):
        path = dist_dir / name
        kind = _rm_tree(path)
        if kind == "":
            continue
        if kind.endswith("(残留)"):
            print(f"⚠ 删除失败（可能正被占用）：{path}")
        else:
            removed.append(f"{name}\\（{kind}）")
    return removed


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="打包 Qwen3-TTS 配音工作台 exe")
    ap.add_argument("--distpath", default=str(ROOT / "dist"),
                    help="输出目录（默认 dist；若旧 exe 正在运行可指定 dist_new）")
    ap.add_argument("--workpath", default=str(BUILD_DIR))
    ap.add_argument("--no-clean", action="store_true",
                    help="跳过清理旧产物（不删 _internal 和旧 exe）")
    ap.add_argument("--sync-models", action="store_true",
                    help=f"把 models\\g2pw（int8 权重）+ models\\prosody 同步到 exe 同目录；"
                         f"默认不拷贝，直接在设置里把模型目录指向 {ROOT / 'models'}")
    args = ap.parse_args(argv)
    distpath = Path(args.distpath).resolve()
    workpath = Path(args.workpath).resolve()
    dist_dir = distpath / APP_NAME

    if not BIN_SRC.exists():
        print(f"错误：找不到 bin 目录：{BIN_SRC}")
        return 1
    print(f"生成 spec：{SPEC_FILE}")
    SPEC_FILE.write_text(SPEC_TEMPLATE, encoding="utf-8")

    # 清理旧产物：只删 _internal 和旧 exe，其余（config/record/output/models…）原地不动。
    # 注意 COLLECT 仍会 rmtree 整个 APP_NAME 目录，所以用 --no-clean 构建到 dist_new，
    # 再把 _internal + exe 拷过去（用户数据从头到尾不挪、不备份）。
    if dist_dir.exists() and not args.no_clean:
        removed = _clean_files(dist_dir)
        for item in removed:
            print(f"已清理旧产物：{item}")

    cmd = [sys.executable, "-m", "PyInstaller", str(SPEC_FILE),
           "--noconfirm", "--clean", "--distpath", str(distpath),
           "--workpath", str(workpath)]
    print("执行打包：" + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        print(f"打包失败，退出码 {rc}")
        return rc

    # 可选：同步模型到 exe 同目录（默认关掉——159MB 的 g2pw 权重每次拷一遍
    # 纯属浪费硬盘写入；不开就在设置里把模型目录指向项目的 models\）
    if args.sync_models:
        model_dst = dist_dir / "models" / "g2pw"
        missing = [n for n in POLYPHONE_MODEL_FILES
                   if not (POLYPHONE_MODEL_SRC / n).exists()]
        if missing:
            print(f"⚠ 多音字模型文件缺失，未拷贝：{', '.join(missing)}（位于 {POLYPHONE_MODEL_SRC}）")
        else:
            model_dst.mkdir(parents=True, exist_ok=True)
            for name in POLYPHONE_MODEL_FILES:
                src, dst = POLYPHONE_MODEL_SRC / name, model_dst / name
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    continue
                shutil.copy2(src, dst)
            print(f"已同步多音字模型（g2pW int8）→ {model_dst}")

        prosody_src = ROOT / "models" / "prosody"
        if prosody_src.exists() and any(prosody_src.iterdir()):
            prosody_dst = dist_dir / "models" / "prosody"
            if prosody_dst.exists():
                _rm_tree(prosody_dst)
            shutil.copytree(prosody_src, prosody_dst)
            print(f"已同步韵律模型 → {prosody_dst}")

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
        print(f"  4. 多音字模型目录默认 {dist_dir / 'models' / 'g2pw'}；没同步的话在设置里"
              f"改成 {POLYPHONE_MODEL_SRC}（--sync-models 才会拷）")
        print("\n注意：config.json / dict.txt / record / output 会生成在 exe 同目录。")
    else:
        print("打包结束但未找到 exe，请检查上面的日志。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
