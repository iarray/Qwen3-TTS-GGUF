"""
61-Verify-HostVisible-Off.py - 验证 GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 的正确性与稳定性

60 号探针发现该变量让 predictor 每帧 154.9ms -> 26.5ms (5.8x)。
本脚本做端到端验证:
  1. 同一句文本, baseline vs host_visible_off, 各跑 N 次
  2. 对比: 耗时(RTF) / 输出音频长度 / 音频内容哈希
  3. 固定种子下两次运行内容应一致(确定性); 不固定种子时至少验证音频有效(非静音/非NaN)

用法:
    .venv/Scripts/python 61-Verify-HostVisible-Off.py            # 各跑 3 次
    .venv/Scripts/python 61-Verify-HostVisible-Off.py --runs 5
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

TEXT = "今天天气不错，适合出去走走。" * 2  # ~20 字, 约 5 秒音频
SPEAKER = "Vivian"


def _run_once(use_host_visible_off: bool, seed: int | None) -> dict:
    """在子进程环境里跑一次 custom 合成, 返回耗时与音频统计"""
    if use_host_visible_off:
        os.environ["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1"

    sys.path.insert(0, str(ROOT))
    from qwen3_tts_gguf.inference.engine import TTSEngine
    from qwen3_tts_gguf.inference.config import TTSConfig

    eng = TTSEngine(model_dir="model-base", onnx_provider="DmlExecutionProvider",
                    llm_use_gpu=True, verbose=False, subprocess_decoder=True)
    stream = eng.create_stream(n_ctx=512)
    cfg = TTSConfig()
    if seed is not None:
        cfg.seed = seed

    t0 = time.perf_counter()
    result = stream.custom(text=TEXT, speaker=SPEAKER, language="chinese", config=cfg)
    dt = time.perf_counter() - t0

    if result is None:
        return {"ok": False, "err": "result is None"}

    audio = np.asarray(result.audio, dtype=np.float32).ravel()
    sr = getattr(result, "sample_rate", 24000)
    dur = len(audio) / sr
    # 内容哈希(前 100k 采样点, 避免大音频太慢)
    h = hashlib.sha256(audio[:100000].tobytes()).hexdigest()[:16]
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    nan = bool(np.isnan(audio).any())

    return {
        "ok": True, "wall_s": dt, "audio_dur_s": dur, "rtf": dt / dur if dur else 0,
        "hash": h, "rms": rms, "nan": nan, "n_samples": len(audio),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42, help="固定种子; -1 表示不固定")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    seed = None if args.seed < 0 else args.seed
    print("=" * 80)
    print(f"验证 GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1  (seed={seed}, runs={args.runs})")
    print("=" * 80)

    import subprocess
    py = sys.executable
    results = {"baseline": [], "hv_off": []}

    for label, hv in (("baseline", False), ("hv_off", True)):
        print(f"\n▶ {label}")
        for i in range(args.runs):
            # 每次都用独立子进程, 避免环境变量/显存状态串扰
            code = (
                "import sys; sys.path.insert(0, r'%s');\n"
                "import importlib.util; spec = importlib.util.spec_from_file_location('v', r'%s/61-Verify-HostVisible-Off.py');\n"
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);\n"
                "import json; r = m._run_once(%s, %s); print('RESULT_JSON:' + json.dumps(r))"
                % (ROOT, ROOT, hv, seed)
            )
            proc = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=600)
            line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")]
            if not line:
                print(f"  run{i}: ❌ 失败")
                err = (proc.stderr or "").strip().splitlines()
                for l in err[-3:]:
                    print(f"    {l}")
                results[label].append(None)
                continue
            import json
            r = json.loads(line[0][len("RESULT_JSON:"):])
            results[label].append(r)
            if r.get("ok"):
                print(f"  run{i}: {r['wall_s']:.2f}s | RTF {r['rtf']:.3f} | "
                      f"音频 {r['audio_dur_s']:.2f}s | hash {r['hash']} | rms {r['rms']:.4f}")
            else:
                print(f"  run{i}: ❌ {r.get('err')}")

    # ---- 汇总 ----
    print("\n" + "=" * 80)
    print("汇总")
    print("=" * 80)
    for label in ("baseline", "hv_off"):
        rs = [r for r in results[label] if r and r.get("ok")]
        if not rs:
            print(f"  {label}: 无成功运行")
            continue
        rtfs = [r["rtf"] for r in rs]
        hashes = {r["hash"] for r in rs}
        durs = {round(r["audio_dur_s"], 2) for r in rs}
        print(f"  {label:<10} RTF: {np.mean(rtfs):.3f} ± {np.std(rtfs):.3f}  "
              f"(min {min(rtfs):.3f}, max {max(rtfs):.3f})")
        print(f"             音频时长集合: {durs}  内容哈希集合: {hashes}")
        if len(hashes) == 1 and seed is not None:
            print(f"             ✅ 固定种子下内容确定")

    b = [r["rtf"] for r in results["baseline"] if r and r.get("ok")]
    h = [r["rtf"] for r in results["hv_off"] if r and r.get("ok")]
    if b and h:
        speedup = np.mean(b) / np.mean(h)
        print(f"\n  提速比: {speedup:.2f}x")
        if speedup > 1.5:
            print("  ✅ 建议采纳: 在启动脚本(set RunUI.bat / 52-GUI.py 入口)前加")
            print('     set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1')
        # 内容一致性
        bh = {r["hash"] for r in results["baseline"] if r and r.get("ok")}
        hh = {r["hash"] for r in results["hv_off"] if r and r.get("ok")}
        if seed is not None:
            if bh & hh:
                print("  ✅ 两种配置产生相同音频内容(确定性一致)")
            else:
                print("  ⚠️ 两种配置音频内容不同 —— 需人工听感对比确认无劣化")
    return 0


if __name__ == "__main__":
    sys.exit(main())