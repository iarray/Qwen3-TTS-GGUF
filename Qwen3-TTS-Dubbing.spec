# -*- mode: python ; coding: utf-8 -*-
# 此文件由 build_exe.py 自动生成，请勿手改
from PyInstaller.utils.hooks import collect_all, collect_submodules
import os

datas = []
binaries = []
hiddenimports = [
        'dubbing',
        'dubbing.app_config',
        'dubbing.app_paths',
        'dubbing.audio_merger',
        'dubbing.audio_tools',
        'dubbing.chinese_number',
        'dubbing.dubbing_service',
        'dubbing.engine_bridge',
        'dubbing.player',
        'dubbing.polyphone',
        'dubbing.g2pw_engine',
        'dubbing.record_service',
        'dubbing.sensitive_words',
        'dubbing.srt_parser',
        'dubbing.subtitle_generator',
        'dubbing.word_replacement',
        'dubbing.prosody',
        'dubbing.rhy_engine',
        'dubbing.spanpsp_engine',
        'dubbing.video_merger',
        'jieba',
        'pypinyin',
        'pypinyin.phrases_dict',
        'onnxruntime',
        'numpy',
        'qwen3_tts_gguf',
        'qwen3_tts_gguf.inference',
        'qwen3_tts_gguf.inference.engine',
        'qwen3_tts_gguf.inference.llama',
        'qwen3_tts_gguf.inference.assets',
        'qwen3_tts_gguf.inference.encoder',
        'qwen3_tts_gguf.inference.decoder',
        'qwen3_tts_gguf.inference.proxy',
        'qwen3_tts_gguf.inference.talker',
        'qwen3_tts_gguf.inference.predictor',
        'qwen3_tts_gguf.inference.stream',
        'qwen3_tts_gguf.inference.voice',
        'qwen3_tts_gguf.inference.config',
        'qwen3_tts_gguf.inference.prompt_builder',
        'qwen3_tts_gguf.inference.batch',
        'qwen3_tts_gguf.inference.capturer',
        'qwen3_tts_gguf.inference.workers',
        'qwen3_tts_gguf.inference.workers.decoder',
        'qwen3_tts_gguf.inference.workers.speaker',
        'qwen3_tts_gguf.inference.workers.recorder',
        'qwen3_tts_gguf.inference.schema',
        'qwen3_tts_gguf.inference.schema.result',
        'qwen3_tts_gguf.inference.schema.protocol',
        'qwen3_tts_gguf.inference.schema.constants',
        'qwen3_tts_gguf.inference.schema.config',
        'qwen3_tts_gguf.inference.utils',
        'ttkbootstrap',
        'sounddevice',
        'soundfile',
        'numpy',
        'onnxruntime',
        'multiprocessing',
        'multiprocessing.spawn'
    ]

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
datas.append((r"D:\code\Qwen3-TTS-GGUF\qwen3_tts_gguf\inference\bin", r"qwen3_tts_gguf/inference/bin"))

# 额外数据文件
datas.append(('D:\\code\\Qwen3-TTS-GGUF\\assets', 'assets'))
datas.append(('D:\\code\\Qwen3-TTS-GGUF\\dubbing\\data', 'dubbing/data'))

a = Analysis(
    [r"D:\code\Qwen3-TTS-GGUF\63-GUI-Dubbing.py"],
    pathex=[r"D:\code\Qwen3-TTS-GGUF"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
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
    name="Qwen3-TTS-Dubbing",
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
    name="Qwen3-TTS-Dubbing",
)
