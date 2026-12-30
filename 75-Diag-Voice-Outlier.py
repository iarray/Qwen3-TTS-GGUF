"""
75-Diag-Voice-Outlier.py - 单句音色离群诊断（参考 J男_何必 + q8_0）

复现用户场景：字幕「战前油价大概70美元一桶，」用参考声音「J男_何必」与 q8_0，
测量与角色锚点 spk_emb 的余弦相似度，并对比：
  - 带逗号 / 去逗号 / 加长尾部（让 trailing 生效）
  - q8_0 / q5_k
  - 原采样 (temp=0.9,min_p=0,sub=0.8) / 收紧采样
  - 多种子 (seed=42, ...) 看离群是固定轨迹还是偶发
输出：output/diag_voice/<tag>/report.json + wav
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "output" / "diag_voice"
ANCHOR = Path("D:/ref_audio/男_何必.json")
TEXTS = {
    "comma": "战前油价大概七十美元一桶，",
    "plain": "战前油价大概七十美元一桶",
    "long_ok": "战前油价大概七十美元一桶，这是市场现在的普遍预期。",
}


def _cos(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb + 1e-9))


def run_child(args):
    import soundfile as sf
    from qwen3_tts_gguf.inference.engine import TTSEngine
    from qwen3_tts_gguf.inference.schema.result import TTSResult
    from qwen3_tts_gguf.inference.voice import prepare_voice
    from qwen3_tts_gguf.inference.prompt_builder import PromptBuilder

    out = OUT_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    anchor = TTSResult.from_json(str(ANCHOR))
    anchor_spk = np.asarray(anchor.spk_emb, dtype=np.float32)

    t0 = time.time()
    engine = TTSEngine(model_dir="model-base", onnx_provider="DML",
                       llm_use_gpu=True, verbose=False, subprocess_decoder=False,
                       predictor_use_gpu=False, talker_gguf=args.talker)
    if not engine.ready:
        raise RuntimeError("引擎加载失败")
    print(f"[{args.tag}] 引擎加载 {time.time() - t0:.2f}s talker={args.talker}", flush=True)

    voice = prepare_voice(engine, engine.tokenizer, anchor)
    if voice is None:
        raise RuntimeError("音色锚点准备失败")
    print(f"[{args.tag}] 参考文本={voice.text!r} ref_codes={int(voice.codes.shape[0])}帧 "
          f"({voice.codes.shape[0] / 12.5:.2f}s)", flush=True)

    pb = PromptBuilder(engine.tokenizer, engine.assets)
    runs = []
    for tkey, text in TEXTS.items():
        ids = pb._get_ids(voice.text + text) + [pb.p["TTS_EOS"]]
        a_len = 1 + int(voice.codes.shape[0])
        target_tokens = len(pb._get_ids(text))
        trailing_used = len(ids) > a_len
        print(f"\n[{args.tag}] {tkey}: {text!r} text_tokens={len(ids)} audio_frames={a_len} "
              f"target_tokens={target_tokens} trailing={trailing_used}", flush=True)
        stream = engine.create_stream(n_ctx=512)
        stream.voice = voice
        for seed in args.seed_list:
            for temp, min_p, sub in args.sampling:
                t1 = time.time()
                from qwen3_tts_gguf.inference.config import TTSConfig
                cfg = TTSConfig(temperature=temp, top_k=50, top_p=1.0, min_p=min_p,
                                seed=seed, sub_seed=45 + (seed - 42),
                                sub_temperature=sub, streaming=False)
                stream.talker.clear_memory()
                r = stream.clone(text=text, language="chinese", config=cfg)
                dt = time.time() - t1
                if r is None or r.audio is None or len(r.audio) == 0:
                    print(f"  seed={seed:5d} t={temp:.2f} mp={min_p:.2f} sub={sub:.2f}  FAILED", flush=True)
                    continue
                audio = np.asarray(r.audio, dtype=np.float32).ravel()
                spk = engine.speaker_encoder.encode_audio(audio)
                sim = _cos(spk, anchor_spk)
                dur = len(audio) / float(r.sample_rate)
                name = f"{tkey}_s{seed}_t{temp:.2f}_mp{min_p:.2f}_sub{sub:.2f}"
                wav = out / f"{name}.wav"
                sf.write(str(wav), audio, int(r.sample_rate))
                row = {"name": name, "text": text, "seed": seed, "temp": temp,
                       "min_p": min_p, "sub_temp": sub, "dur": round(dur, 3),
                       "steps": int(np.asarray(r.codes).shape[0]),
                       "sim": round(sim, 4), "trailing": trailing_used,
                       "text_tokens": len(ids), "audio_frames": a_len, "wall": round(dt, 2)}
                runs.append(row)
                flag = " <== 离群" if sim < 0.94 else ""
                print(f"  seed={seed:5d} t={temp:.2f} mp={min_p:.2f} sub={sub:.2f} "
                      f"dur={dur:.2f}s sim={sim:.4f}{flag}", flush=True)
        stream.shutdown()

    report = {"tag": args.tag, "talker": args.talker, "rows": runs}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    engine.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--talker", default="qwen3_tts_talker.q8_0.gguf")
    ap.add_argument("--tag", default="diag")
    ap.add_argument("--seeds", default="42,1234,2024,777,8888")
    ap.add_argument("--sampling", default="0.9:0.0:0.8,0.75:0.05:0.6")
    args = ap.parse_args()
    args.seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    args.sampling = [tuple(float(v) for v in s.split(":")) for s in args.sampling.split(",")]
    run_child(args)


if __name__ == "__main__":
    main()
