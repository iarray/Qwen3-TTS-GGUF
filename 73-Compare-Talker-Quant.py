"""
73-Compare-Talker-Quant.py - Talker 量化 / 采样参数 变音对照实验

同文本、同参考音色、同 seed/sub_seed 下对比不同 Talker GGUF 与采样参数，
输出音频（可试听）、时长、RMS、说话人余弦相似度，以及 ICL 文本对齐诊断。

用法：
    .venv/Scripts/python 73-Compare-Talker-Quant.py
    .venv/Scripts/python 73-Compare-Talker-Quant.py --talker qwen3_tts_talker.q8_0.gguf \
        --tag q8_0_t09 --temp 0.9 --min-p 0.0 --sub-temp 0.8

默认情况下父进程会依次跑 4 组（互不污染显存）：
    q5_k @ 当前配置温度 / q8_0 @ 当前配置温度
    q5_k @ 收紧采样     / q8_0 @ 收紧采样
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "model-base"
ANCHOR = Path("D:/ref_audio/男_中年.json")
OUT_DIR = ROOT / "output" / "ab_talker"

# 用户提供的例子 + 3~4 字短句（含逗号）+ 中英混合 + 长句对照
SAMPLES = [
    ("user_example", "像Kalshi、Polymarket这类平台"),
    ("short_3_comma", "你好，"),
    ("short_3_comma2", "是的，"),
    ("short_4_comma", "好，走吧"),
    ("short_4_comma2", "嗯，可以"),
    ("short_4_plain", "今天天气"),
    ("mixed_1", "这个Polymarket平台很有意思"),
    ("mixed_2", "Kalshi和Polymarket都是预测市场"),
    ("mixed_3", "收入增长20%，利润翻番"),
    ("long_ref", "在上一轮比赛中我们战胜了对手，但是在接下来的比赛中还需要继续努力争取获得更好的成绩。"),
]

SEED = 42
SUB_SEED = 45

# 短句压力样本：3~5 字，半数带逗号，用于探测「变音/换人」触发条件
STRESS_SAMPLES = [
    ("s01", "你好，"),
    ("s02", "是的，"),
    ("s03", "对，"),
    ("s04", "好，走吧"),
    ("s05", "嗯，可以"),
    ("s06", "走吧，"),
    ("s07", "别，等等"),
    ("s08", "看，这里"),
    ("s09", "今天天气"),
    ("s10", "没问题"),
    ("s11", "啊，真的"),
    ("s12", "等等，我"),
    ("s13", "是的没错"),
    ("s14", "不，不是"),
    ("s15", "来，坐吧"),
    ("s16", "这个很好"),
]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _prompt_diag(tokenizer, assets, anchor_text: str, anchor_codes: np.ndarray,
                 text: str, lang_id: int) -> dict:
    """复刻 PromptBuilder 的 ICL 长度计算，诊断短句文本对齐情况"""
    from qwen3_tts_gguf.inference.prompt_builder import PromptBuilder
    pb = PromptBuilder(tokenizer, assets)
    ids = pb._get_ids(anchor_text + text) + [pb.p["TTS_EOS"]]
    target_ids = pb._get_ids(text)
    a_len = 1 + int(anchor_codes.shape[0])
    return {
        "text_pool_len": len(ids),
        "audio_pool_len": a_len,
        "target_text_tokens": len(target_ids),
        "trailing_used": bool(len(ids) > a_len),
        "trailing_tokens": max(0, len(ids) - a_len),
    }


def run_child(args):
    import soundfile as sf
    from qwen3_tts_gguf.inference.engine import TTSEngine
    from qwen3_tts_gguf.inference.config import TTSConfig
    from qwen3_tts_gguf.inference.schema.result import TTSResult
    from qwen3_tts_gguf.inference.schema.constants import map_language
    from qwen3_tts_gguf.inference.voice import prepare_voice

    out = OUT_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    anchor = TTSResult.from_json(str(ANCHOR))
    anchor_spk = np.asarray(anchor.spk_emb, dtype=np.float32)

    t0 = time.time()
    engine = TTSEngine(
        model_dir=MODEL_DIR, onnx_provider="DML", llm_use_gpu=True,
        verbose=False, subprocess_decoder=False,
        predictor_use_gpu=False, talker_gguf=args.talker,
    )
    if not engine.ready:
        raise RuntimeError(f"引擎加载失败: {args.talker}")
    load_s = time.time() - t0
    print(f"[{args.tag}] 引擎加载 {load_s:.2f}s, talker={args.talker}", flush=True)

    stream = engine.create_stream(n_ctx=512)
    voice = prepare_voice(engine, engine.tokenizer, anchor)
    if voice is None:
        raise RuntimeError("音色锚点准备失败")
    stream.voice = voice
    lang_id = map_language("chinese")
    cfg = TTSConfig(
        temperature=args.temp, top_k=50, top_p=1.0, min_p=args.min_p,
        seed=SEED, sub_seed=SUB_SEED, sub_temperature=args.sub_temp,
        streaming=False,
    )

    samples = STRESS_SAMPLES if args.stress else SAMPLES
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [SEED]
    rows = []
    for seed in seeds:
        cfg = TTSConfig(
            temperature=args.temp, top_k=50, top_p=1.0, min_p=args.min_p,
            seed=seed, sub_seed=SUB_SEED + seed - SEED,
            sub_temperature=args.sub_temp, streaming=False,
        )
        for name, text in samples:
            ts = time.time()
            stream.talker.clear_memory()
            diag = _prompt_diag(engine.tokenizer, engine.assets, voice.text,
                                voice.codes, text, lang_id)
            result = stream.clone(text=text, language="chinese", config=cfg)
            dt = time.time() - ts
            tag_name = f"{name}_s{seed}" if len(seeds) > 1 else name
            if result is None or result.audio is None or len(result.audio) == 0:
                rows.append({"name": tag_name, "text": text, "ok": False, **diag})
                print(f"[{args.tag}] {tag_name}: 失败", flush=True)
                continue
            audio = np.asarray(result.audio, dtype=np.float32).ravel()
            wav_path = out / f"{tag_name}.wav"
            sf.write(str(wav_path), audio, int(result.sample_rate))
            gen_spk = engine.speaker_encoder.encode_audio(audio)
            sim = _cos(gen_spk, anchor_spk)
            row = {
                "name": tag_name, "text": text, "ok": True, "seed": seed,
                "dur": round(len(audio) / float(result.sample_rate), 3),
                "rms": round(float(np.sqrt(np.mean(audio ** 2))), 5),
                "peak": round(float(np.max(np.abs(audio))), 5),
                "spk_sim": round(sim, 4),
                "steps": int(np.asarray(result.codes).shape[0]),
                "wall": round(dt, 2),
                **diag,
            }
            rows.append(row)
            print(f"[{args.tag}] {tag_name:18s} dur={row['dur']:.2f}s "
                  f"sim={sim:.4f} steps={row['steps']} trailing={diag['trailing_used']}",
                  flush=True)

    report = {
        "tag": args.tag, "talker": args.talker, "anchor": str(ANCHOR),
        "temp": args.temp, "min_p": args.min_p, "sub_temp": args.sub_temp,
        "seed": SEED, "sub_seed": SUB_SEED, "load_s": round(load_s, 2),
        "rows": rows,
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    engine.shutdown()
    return report


def run_parent():
    import soundfile as sf
    from dubbing import app_config, engine_bridge

    cfg = app_config.load()
    t_base = float(cfg.temperature)
    print(f"当前配置温度: {t_base}, min_p={cfg.min_p}, sub_temperature={cfg.sub_temperature}",
          flush=True)
    combos = [
        # tag, talker, temp, min_p, sub_temp
        ("q5k_t09", "qwen3_tts_talker.q5_k.gguf", t_base, float(cfg.min_p), float(cfg.sub_temperature)),
        ("q8k_t09", "qwen3_tts_talker.q8_0.gguf", t_base, float(cfg.min_p), float(cfg.sub_temperature)),
        ("q5k_t07", "qwen3_tts_talker.q5_k.gguf", 0.7, 0.05, 0.6),
        ("q8k_t07", "qwen3_tts_talker.q8_0.gguf", 0.7, 0.05, 0.6),
    ]
    reports = {}
    for tag, talker, temp, min_p, sub_temp in combos:
        cmd = [sys.executable, str(Path(__file__).name),
               "--talker", talker, "--tag", tag,
               "--temp", str(temp), "--min-p", str(min_p), "--sub-temp", str(sub_temp)]
        print(f"\n=== 运行 {tag}: talker={talker} temp={temp} min_p={min_p} sub_temp={sub_temp} ===",
              flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT))
        if r.returncode != 0:
            print(f"!! {tag} 失败（退出码 {r.returncode}）", flush=True)
            continue
        reports[tag] = json.loads((OUT_DIR / tag / "report.json").read_text(encoding="utf-8"))

    if "q5k_t09" not in reports or "q8k_t09" not in reports:
        print("缺少基线报告，无法对比。")
        return

    print("\n" + "=" * 96)
    print(f"{'样本':16s} {'Q5_K(t0.9) sim/时长':22s} {'Q8_0(t0.9) sim/时长':22s} "
          f"{'Q5_K(t0.7) sim':14s} {'Q8_0(t0.7) sim':14s} {'波形相关(Q5vsQ8)':16s}")
    print("=" * 96)
    base = {r["name"]: r for r in reports["q5k_t09"]["rows"]}
    q8 = {r["name"]: r for r in reports["q8k_t09"]["rows"]}
    q5t7 = {r["name"]: r for r in reports.get("q5k_t07", {}).get("rows", [])}
    q8t7 = {r["name"]: r for r in reports.get("q8k_t07", {}).get("rows", [])}
    for name, _ in SAMPLES:
        b, q = base.get(name), q8.get(name)
        if not b or not q or not b.get("ok") or not q.get("ok"):
            print(f"{name:16s} 缺失/失败")
            continue
        a1, _ = sf.read(str(OUT_DIR / "q5k_t09" / f"{name}.wav"), dtype="float32")
        a2, _ = sf.read(str(OUT_DIR / "q8k_t09" / f"{name}.wav"), dtype="float32")
        n = min(len(a1), len(a2))
        corr = _cos(a1[:n], a2[:n]) if n > 0 else 0.0
        f = lambda x: f"{x['spk_sim']:.4f} / {x['dur']:.2f}s" if x and x.get("ok") else "--"
        g = lambda x: f"{x['spk_sim']:.4f}" if x and x.get("ok") else "--"
        print(f"{name:16s} {f(b):22s} {f(q):22s} {g(q5t7.get(name)):14s} "
              f"{g(q8t7.get(name)):14s} {corr:16.4f}")
    print("=" * 96)
    print(f"试听目录：{OUT_DIR}（每个 tag 一组 wav）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--talker", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--sub-temp", type=float, default=0.8)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--stress", action="store_true")
    args = ap.parse_args()
    if args.talker and args.tag:
        run_child(args)
    elif args.stress:
        run_stress()
    else:
        run_parent()


def run_stress():
    """短句压力对照：Q5_K/Q8_0 × 原采样/收紧采样 × 多种子，统计低相似度离群率"""
    combos = [
        ("stress_q5k_t09", "qwen3_tts_talker.q5_k.gguf", 0.9, 0.0, 0.8),
        ("stress_q5k_t07", "qwen3_tts_talker.q5_k.gguf", 0.7, 0.05, 0.6),
        ("stress_q8k_t09", "qwen3_tts_talker.q8_0.gguf", 0.9, 0.0, 0.8),
        ("stress_q8k_t07", "qwen3_tts_talker.q8_0.gguf", 0.7, 0.05, 0.6),
    ]
    seeds = "42,1234"
    for tag, talker, temp, min_p, sub_temp in combos:
        cmd = [sys.executable, str(Path(__file__).name),
               "--talker", talker, "--tag", tag, "--stress", "--seeds", seeds,
               "--temp", str(temp), "--min-p", str(min_p), "--sub-temp", str(sub_temp)]
        print(f"\n=== 压力测试 {tag} ===", flush=True)
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    print("\n" + "=" * 78)
    print("低相似度离群统计（sim < 0.92 / < 0.90，按逗号与无逗号分组）")
    print("=" * 78)
    for tag, *_ in combos:
        rows = json.loads((OUT_DIR / tag / "report.json").read_text(encoding="utf-8"))["rows"]
        ok = [r for r in rows if r.get("ok")]
        for label, pred in (("带逗号", lambda r: "，" in r["text"]),
                            ("无逗号", lambda r: "，" not in r["text"])):
            sub = [r for r in ok if pred(r)]
            if not sub:
                continue
            sims = [r["spk_sim"] for r in sub]
            low92 = [r for r in sub if r["spk_sim"] < 0.92]
            low90 = [r for r in sub if r["spk_sim"] < 0.90]
            print(f"{tag:18s} {label}: n={len(sub):2d} 均值={np.mean(sims):.4f} "
                  f"最低={min(sims):.4f} <0.92:{len(low92)} <0.90:{len(low90)} "
                  + (f"最差:{[r['name'] for r in sorted(low92, key=lambda x: x['spk_sim'])[:3]]}"
                     if low92 else ""))
    print("=" * 78)


if __name__ == "__main__":
    main()
