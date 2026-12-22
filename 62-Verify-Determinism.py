"""
62-Verify-Determinism.py - 严格判定 host_visible_off 是否破坏确定性

61 号发现: 固定 seed=42 时 baseline 内容一致, hv_off 两次内容不同。
本脚本排除一切随机源, 严格对比:
  A. baseline vs baseline (同进程同种子跑 2 次) -> 应一致
  B. hv_off vs hv_off (同进程同种子跑 2 次)     -> 应一致(若不一致=变量破坏确定性)
  C. baseline vs hv_off (同种子)                -> 内容可不同(数值路径差异), 但时长应接近

同时记录 audio 长度、首尾波形、RMS, 便于人工判断是否有可闻劣化。

用法:
    .venv/Scripts/python 62-Verify-Determinism.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TEXT = "今天天气不错，适合出去走走。" * 2
SPEAKER = "Vivian"
SEED = 42


def synth(hv_off: bool, seed: int) -> dict:
    if hv_off:
        os.environ["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1"
    sys.path.insert(0, str(ROOT))
    from qwen3_tts_gguf.inference.engine import TTSEngine
    from qwen3_tts_gguf.inference.config import TTSConfig

    eng = TTSEngine(model_dir="model-base", onnx_provider="DmlExecutionProvider",
                    llm_use_gpu=True, verbose=False, subprocess_decoder=True)
    stream = eng.create_stream(n_ctx=512)
    cfg = TTSConfig(seed=seed, sub_seed=seed)  # 同时固定 talker 和 predictor 种子
    t0 = time.perf_counter()
    r = stream.custom(text=TEXT, speaker=SPEAKER, language="chinese", config=cfg)
    dt = time.perf_counter() - t0
    eng.shutdown()
    if r is None:
        return {"ok": False}
    audio = np.asarray(r.audio, dtype=np.float32).ravel()
    sr = getattr(r, "sample_rate", 24000)
    return {
        "ok": True, "wall": dt, "dur": len(audio) / sr,
        "hash": hashlib.sha256(audio.tobytes()).hexdigest()[:16],
        "rms": float(np.sqrt(np.mean(audio ** 2))),
        "peak": float(np.max(np.abs(audio))),
        "n": len(audio),
        "head": audio[:8].tolist(),
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 78)
    print(f"确定性严格验证  (seed={SEED}, 同时固定 seed + sub_seed)")
    print("=" * 78)

    # A: baseline 自身确定性
    print("\n▶ A. baseline vs baseline")
    a1, a2 = synth(False, SEED), synth(False, SEED)
    # B: hv_off 自身确定性
    print("▶ B. hv_off vs hv_off")
    b1, b2 = synth(True, SEED), synth(True, SEED)
    # C: 跨配置
    print("▶ C. baseline vs hv_off")
    c1, c2 = synth(False, SEED), synth(True, SEED)

    for label, x, y in (("A(baseline自比)", a1, a2), ("B(hv_off自比)", b1, b2), ("C(跨配置)", c1, c2)):
        if not (x.get("ok") and y.get("ok")):
            print(f"  {label}: 有失败运行")
            continue
        same_hash = x["hash"] == y["hash"]
        same_dur = abs(x["dur"] - y["dur"]) < 0.05
        print(f"  {label}: hash {'一致 ✅' if same_hash else '不一致 ❌'} | "
              f"时长 {x['dur']:.2f}s vs {y['dur']:.2f}s {'(接近)' if same_dur else '(差异大 ❌)'} | "
              f"RMS {x['rms']:.4f} vs {y['rms']:.4f}")

    print("\n  判定:")
    a_ok = a1.get("ok") and a2.get("ok") and a1["hash"] == a2["hash"]
    b_ok = b1.get("ok") and b2.get("ok") and b1["hash"] == b2["hash"]
    if a_ok and b_ok:
        print("  ✅ 两种配置各自都确定 -> 61 号的不一致是 sub_seed 未固定导致, 变量本身安全")
    elif b_ok and not a_ok:
        print("  ⚠️ 异常: hv_off 确定但 baseline 不确定? 需排查")
    elif a_ok and not b_ok:
        print("  ❌ hv_off 破坏确定性 -> 不建议采纳, 回退")
    else:
        print("  ❌ 两者都不确定 -> 引擎本身非确定, 61/62 的哈希对比无效, 改用听感+时长+RMS 判断")
    return 0


if __name__ == "__main__":
    sys.exit(main())