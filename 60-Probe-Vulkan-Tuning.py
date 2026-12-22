"""
60-Probe-Vulkan-Tuning.py - 方案 A：Vulkan 后端环境变量调优对比（零代码修改）

背景:
    57/58 已证明 predictor 每次 llama_decode 在 Vulkan 上 ~9.6 ms 固定开销,
    与 token 数 / n_ctx / n_batch 无关。本脚本不再改参数, 而是扫描
    ggml-vulkan.dll 实际支持的 GGML_VK_* 环境变量(从 DLL 二进制提取, 共 33 个),
    逐组 A/B 对比, 看能否把固定开销压下来。

    每个组合在**独立子进程**中运行(环境变量必须在进程启动前设置, 且
    Vulkan pipeline 编译有进程级缓存, 同进程内串跑会互相污染), 主进程
    汇总各子进程的 JSON 结果输出对比表。

测试组合(按可疑度排序):
    baseline        默认(现状)
    f16_off         GGML_VK_DISABLE_F16=1        排除 fp16 路径异常
    b16_off         GGML_VK_DISABLE_BFLOAT16=1   同上(bf16)
    coopmat_off     GGML_VK_DISABLE_COOPMAT=1    关 AMD 矩阵协处理器指令(RDNA2 无 WMMA, 可疑)
    coopmat2_off    GGML_VK_DISABLE_COOPMAT2=1   同上(COOPMAT2)
    dot2_off        GGML_VK_DISABLE_DOT2=1       关 V_DOT2 指令
    intdot_off      GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
    mmvq_forced     GGML_VK_FORCE_MMVQ=1         强制 MMVQ 路径(小模型 mat-vec 可疑)
    async_off       GGML_VK_DISABLE_ASYNC=1      关异步(1 token 负载下异步可能纯开销)
    fusion_off      GGML_VK_DISABLE_FUSION=1     关卡算子融合
    graph_opt_off   GGML_VK_DISABLE_GRAPH_OPTIMIZE=1  关图优化
    max_nodes_8     GGML_VK_MAX_NODES_PER_SUBMIT=8     限制单次提交节点数
    max_nodes_64    GGML_VK_MAX_NODES_PER_SUBMIT=64
    sync_submits    GGML_VK_SERIALIZE_SUBMISSIONS=1    串行化提交
    transfer_queue  GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1 异步用传输队列
    host_visible    GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 关 host-visible 显存
    mem_priority    GGML_VK_ENABLE_MEMORY_PRIORITY=1  显存优先
    prefer_host     GGML_VK_PREFER_HOST_MEMORY=1      偏好主机内存(151MB 小模型可能更快)
    alloc_512m      GGML_VK_FORCE_MAX_ALLOCATION_SIZE=536870912

用法:
    .venv/Scripts/python 60-Probe-Vulkan-Tuning.py            # 全量(约 18 组 x 加载时间)
    .venv/Scripts/python 60-Probe-Vulkan-Tuning.py --quick    # 只跑最可疑的 6 组
    .venv/Scripts/python 60-Probe-Vulkan-Tuning.py --groups baseline,f16_off,coopmat_off
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 所有组合: name -> {env: value} (空 dict = baseline)
COMBOS: dict[str, dict[str, str]] = {
    "baseline":        {},
    "f16_off":         {"GGML_VK_DISABLE_F16": "1"},
    "b16_off":         {"GGML_VK_DISABLE_BFLOAT16": "1"},
    "coopmat_off":     {"GGML_VK_DISABLE_COOPMAT": "1"},
    "coopmat2_off":    {"GGML_VK_DISABLE_COOPMAT2": "1"},
    "dot2_off":        {"GGML_VK_DISABLE_DOT2": "1"},
    "intdot_off":      {"GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": "1"},
    "mmvq_forced":     {"GGML_VK_FORCE_MMVQ": "1"},
    "async_off":       {"GGML_VK_DISABLE_ASYNC": "1"},
    "fusion_off":      {"GGML_VK_DISABLE_FUSION": "1"},
    "graph_opt_off":   {"GGML_VK_DISABLE_GRAPH_OPTIMIZE": "1"},
    "max_nodes_8":     {"GGML_VK_MAX_NODES_PER_SUBMIT": "8"},
    "max_nodes_64":    {"GGML_VK_MAX_NODES_PER_SUBMIT": "64"},
    "sync_submits":    {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"},
    "transfer_queue":  {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"},
    "host_visible_off":{"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"},
    "mem_priority":    {"GGML_VK_ENABLE_MEMORY_PRIORITY": "1"},
    "prefer_host":     {"GGML_VK_PREFER_HOST_MEMORY": "1"},
    "alloc_512m":      {"GGML_VK_FORCE_MAX_ALLOCATION_SIZE": "536870912"},
}

QUICK = ["baseline", "f16_off", "coopmat_off", "coopmat2_off", "async_off", "prefer_host"]


def _worker(model_path: str, frames: int, warm: int, result_path: str) -> int:
    """子进程: 在已设置好环境变量的进程里跑 58 号探针同款负载, 结果写 JSON"""
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from qwen3_tts_gguf.inference import llama

    llama.bind_llama_lib()
    model = llama.LlamaModel(model_path, n_gpu_layers=-1, use_gpu=True)
    n_embd = model.n_embd
    n_vocab = llama.llama_vocab_n_tokens(model.vocab)

    n_ctx = 64
    ctx = llama.LlamaContext(model, n_ctx=n_ctx, n_batch=n_ctx, n_seq_max=1, embeddings=False)
    batch = llama.LlamaBatch(2, embd_dim=n_embd)

    rng = np.random.default_rng(5)
    emb = (rng.standard_normal((16, n_embd)).astype(np.float32) * 0.02)

    t_all = 0.0
    n_call = 0

    def frame(rec: bool) -> float:
        nonlocal t_all, n_call
        t0 = time.perf_counter()
        ctx.clear_kv_cache()
        # 与 predictor.py 一致: prefill 2 token 占 pos 0/1, 后续每步起始 pos = cs + 1
        for cs in range(16):
            if cs == 0:
                data, p = np.stack([emb[0], emb[0]], axis=0), 0
            else:
                data, p = emb[cs].reshape(1, -1), cs + 1
            batch.set_embd(data, pos=p, seq_id=0)
            rc = ctx.decode(batch)
            assert rc == 0, f"decode rc={rc}"
            ptr = ctx.get_logits_ith(-1)
            _ = float(np.ctypeslib.as_array(ptr, shape=(n_vocab,))[0])
            if rec:
                n_call += 1
        dt = time.perf_counter() - t0
        if rec:
            t_all += dt
        return dt

    for _ in range(warm):
        frame(False)
    for _ in range(frames):
        frame(True)

    out = {
        "frame_ms": t_all / frames * 1e3,
        "per_call_us": t_all / max(n_call, 1) * 1e6,
        "rtf": (t_all / frames) * 12.5,
    }
    Path(result_path).write_text(json.dumps(out), encoding="utf-8")
    return 0


def _run_combo(name: str, env: dict[str, str], model_path: str, frames: int, warm: int) -> dict | None:
    """独立子进程跑一个组合"""
    result_path = ROOT / f".vk_tuning_{name}.json"
    if result_path.exists():
        result_path.unlink()

    child_env = os.environ.copy()
    child_env.update(env)
    # 子进程模式标记: 直接执行本文件的 _worker 入口
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--_worker",
        "--model", str(model_path),
        "--frames", str(frames),
        "--warm", str(warm),
        "--result", str(result_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=child_env, capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0

    if not result_path.exists():
        print(f"  ❌ {name}: 子进程失败 (wall {wall:.1f}s)")
        err = (proc.stderr or "").strip().splitlines()
        for line in err[-5:]:
            print(f"     {line}")
        return None

    r = json.loads(result_path.read_text(encoding="utf-8"))
    r["wall_s"] = wall
    r.pop("result", None)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    # 父进程参数
    ap.add_argument("--model-dir", default="model-base")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="只跑最可疑的 6 组")
    ap.add_argument("--groups", default="", help="逗号分隔的组合名, 覆盖 --quick")
    # 子进程参数(隐藏)
    ap.add_argument("--_worker", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--result", default="")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # ---- 子进程模式 ----
    if args._worker:
        return _worker(args.model, args.frames, args.warm, args.result)

    # ---- 父进程模式 ----
    model_path = ROOT / args.model_dir / "qwen3_tts_predictor.q8_0.gguf"
    if not model_path.exists():
        print(f"❌ 找不到模型: {model_path}")
        return 1

    if args.groups:
        names = [g.strip() for g in args.groups.split(",") if g.strip()]
        unknown = [n for n in names if n not in COMBOS]
        if unknown:
            print(f"❌ 未知组合: {unknown}; 可选: {list(COMBOS)}")
            return 1
    elif args.quick:
        names = QUICK
    else:
        names = list(COMBOS)

    print("=" * 88)
    print("方案 A: Vulkan 环境变量调优 —— predictor 每帧 16 次调用 (1x2token + 15x1token)")
    print("=" * 88)
    print(f"  模型: {model_path.name}   帧数: {args.frames}   预热: {args.warm}")
    print(f"  组合数: {len(names)} (每组独立子进程, 避免 pipeline 缓存互相污染)")
    print()
    print(f"  {'组合':<22} | {'每帧':>10} | {'每次调用':>11} | {'折合 RTF':>9} | {'vs baseline':>11}")
    print("  " + "-" * 76)

    results: dict[str, dict] = {}
    for name in names:
        env = COMBOS[name]
        env_str = ", ".join(f"{k}={v}" for k, v in env.items()) if env else "(默认)"
        print(f"  ▶ {name:<20} {env_str}")
        r = _run_combo(name, env, str(model_path), args.frames, args.warm)
        if r is None:
            continue
        results[name] = r
        print(f"    {r['frame_ms']:>8.2f} ms | {r['per_call_us']:>9.1f} µs | {r['rtf']:>9.3f} |")

    # ---- 汇总 ----
    if "baseline" in results:
        base = results["baseline"]["frame_ms"]
        print()
        print("  ---- 相对 baseline 的提速榜 (每帧耗时, 越低越好) ----")
        ranked = sorted(
            ((n, r["frame_ms"]) for n, r in results.items() if n != "baseline"),
            key=lambda x: x[1],
        )
        for n, ms in ranked:
            delta = (base - ms) / base * 100
            mark = "✅" if delta > 5 else ("➖" if delta > -5 else "❌")
            print(f"    {mark} {n:<22} {ms:>8.2f} ms  ({delta:+.1f}%)")
        print()
        best_name, best_ms = ranked[0] if ranked else ("baseline", base)
        best_rtf = results[best_name]["rtf"]
        print(f"  最优: {best_name} -> 每帧 {best_ms:.2f} ms, RTF {best_rtf:.3f}")
        if best_rtf < results["baseline"]["rtf"] * 0.9:
            print("  ✅ 有实质收益! 把该环境变量固化到启动脚本即可(无需改代码)")
        else:
            print("  ➖ 收益有限 —— Vulkan 固定开销不是这些开关能解决的, 建议转向方案 C(predictor-cpu 线程调优)")
    else:
        print("\n  ⚠️ baseline 未跑成功, 无法对比")

    # 清理临时文件
    for name in names:
        p = ROOT / f".vk_tuning_{name}.json"
        if p.exists():
            p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())