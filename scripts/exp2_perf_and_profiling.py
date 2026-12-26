#!/usr/bin/env python3
"""
Experiment 2: vLLM-Ascend Throughput / Latency Scaling (Eager vs ACLGraph)
+ torch_npu.profiler Operator Breakdown on Huawei Ascend 910B3
Each stage runs in an isolated subprocess to avoid NPU fork-reinit and ensure clean HBM release.
"""
import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
import torch

MODEL_DIR = "/data/models/Qwen2.5-7B-Instruct"
OUT_DIR = "/data/ascend_exp"
OUT_JSON = os.path.join(OUT_DIR, "exp2_perf_and_profiling.json")


def get_npu_hbm_mb():
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "/" in line and "65536" in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "/" and i > 0 and i + 1 < len(parts) and parts[i + 1] == "65536":
                        return int(parts[i - 1])
    except Exception:
        pass
    return -1


def make_prompt_of_len(tokenizer, target_len):
    base = "Huawei Ascend 910B NPU enables high-throughput large language model inference with CANN and vLLM-Ascend. "
    toks = tokenizer.encode(base * 120, add_special_tokens=False)[:target_len]
    return tokenizer.decode(toks)


def bench_vllm_stage(stage_name, enforce_eager):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    mode_name = "vLLM-Ascend-Eager" if enforce_eager else "vLLM-Ascend-ACLGraph"
    print(f"\n=== Benchmarking vLLM-Ascend: {mode_name} (enforce_eager={enforce_eager}) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    t_init = time.perf_counter()
    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        trust_remote_code=True,
    )
    init_s = time.perf_counter() - t_init
    hbm_after_init = get_npu_hbm_mb()
    print(f"[{mode_name}] Init: {init_s:.2f}s, HBM: {hbm_after_init} MB")

    # Warmup (both bs=1 and small batch)
    p512 = make_prompt_of_len(tokenizer, 512)
    p2048 = make_prompt_of_len(tokenizer, 2048)
    _ = llm.generate([p512], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))

    configs = [
        # (input_len, output_len, batch_size)
        (512, 128, 1),
        (512, 128, 4),
        (512, 128, 8),
        (512, 128, 16),
        (512, 128, 32),
        (2048, 256, 1),
        (2048, 256, 4),
        (2048, 256, 8),
    ]

    rows = []
    for cfg_idx, (in_len, out_len, bs) in enumerate(configs):
        base_p = p512 if in_len == 512 else p2048
        # Unique prefix per request & per phase (with prefix caching disabled)
        prompts_ttft = [f"[TTFT-{cfg_idx}-{i}] " + base_p for i in range(bs)]
        prompts_full = [f"[FULL-{cfg_idx}-{i}] " + base_p for i in range(bs)]

        # Measure batch TTFT (1-token generation = full prefill + 1st token)
        sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        t0 = time.perf_counter()
        _ = llm.generate(prompts_ttft, sp_ttft)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Measure full generation
        sp_full = SamplingParams(temperature=0.0, max_tokens=out_len, ignore_eos=True)
        t1 = time.perf_counter()
        outs = llm.generate(prompts_full, sp_full)
        total_s = time.perf_counter() - t1
        total_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        total_in_toks = sum(len(o.prompt_token_ids) for o in outs)

        decode_ms = max(total_s * 1000.0 - ttft_ms, 1.0)
        tpot_ms = decode_ms / max(out_len - 1, 1)
        out_tps = total_out_toks / total_s
        tot_tps = (total_in_toks + total_out_toks) / total_s
        hbm_mb = get_npu_hbm_mb()

        row = {
            "mode": mode_name,
            "in_len": in_len,
            "out_len": out_len,
            "batch_size": bs,
            "e2e_latency_s": round(total_s, 3),
            "batch_ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "output_tok_per_s": round(out_tps, 1),
            "total_tok_per_s": round(tot_tps, 1),
            "npu_hbm_mb": hbm_mb,
        }
        rows.append(row)
        print(
            f"  in={in_len:4d} out={out_len:3d} bs={bs:2d} | "
            f"E2E={total_s:6.3f}s | TTFT={ttft_ms:7.1f}ms | TPOT={tpot_ms:5.2f}ms | "
            f"OutTPS={out_tps:7.1f} tok/s | HBM={hbm_mb}MB"
        )

    res = {
        "mode": mode_name,
        "init_s": round(init_s, 2),
        "hbm_after_init_mb": hbm_after_init,
        "benchmarks": rows,
    }
    stage_json = os.path.join(OUT_DIR, f"exp2_stage_{stage_name}.json")
    with open(stage_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[{mode_name}] Saved {stage_json}")


def run_npu_profiling_stage():
    import shutil
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n=== Running torch_npu.profiler Operator Breakdown (Prefill vs Decode) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("npu")
    model.eval()

    prompt = make_prompt_of_len(tokenizer, 512)
    inputs = tokenizer(prompt, return_tensors="pt").to("npu")

    # Warmup
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        _ = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
    torch.npu.synchronize()

    def profile_phase(phase_name, fn, iters=3):
        prof_dir = os.path.join(OUT_DIR, f"prof_{phase_name}")
        if os.path.exists(prof_dir):
            shutil.rmtree(prof_dir, ignore_errors=True)
        os.makedirs(prof_dir, exist_ok=True)

        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        t0 = time.perf_counter()
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=False,
            with_stack=False,
            experimental_config=exp_cfg,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
        ) as prof:
            with torch.no_grad():
                for _ in range(iters):
                    fn()
                    torch.npu.synchronize()
                    prof.step()
        wall_ms = (time.perf_counter() - t0) * 1000.0 / iters

        top_ops = []
        csv_path = None
        for root, _, files in os.walk(prof_dir):
            for fn_name in files:
                if fn_name == "kernel_details.csv":
                    csv_path = os.path.join(root, fn_name)
                    break
            if csv_path:
                break

        if csv_path:
            by_type = defaultdict(float)
            counts = defaultdict(int)
            total_us = 0.0
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                print(f"[{phase_name}] Found {csv_path} with columns: {fieldnames[:10]}")
                dur_col = None
                for cand in ("Duration(us)", "Task Duration(us)", "Duration (us)"):
                    if cand in fieldnames:
                        dur_col = cand
                        break
                type_col = None
                for cand in ("Type", "Op Type", "Name"):
                    if cand in fieldnames:
                        type_col = cand
                        break
                for row in reader:
                    op_type = (row.get(type_col) if type_col else None) or row.get("Name", "unknown")
                    raw_dur = row.get(dur_col, "0") if dur_col else "0"
                    try:
                        dur = float(raw_dur or 0.0)
                    except ValueError:
                        dur = 0.0
                    if dur <= 0:
                        continue
                    by_type[op_type] += dur
                    counts[op_type] += 1
                    total_us += dur
            for op_type, dur in sorted(by_type.items(), key=lambda x: x[1], reverse=True)[:12]:
                top_ops.append({
                    "op_type": op_type,
                    "count": counts[op_type],
                    "total_ms": round(dur / 1000.0, 3),
                    "avg_us": round(dur / max(counts[op_type], 1), 2),
                    "share_pct": round(100.0 * dur / max(total_us, 1e-6), 2),
                })
            return {
                "phase": phase_name,
                "iters": iters,
                "wall_ms_per_iter": round(wall_ms, 2),
                "total_npu_kernel_ms_all_iters": round(total_us / 1000.0, 3),
                "npu_kernel_ms_per_iter": round(total_us / 1000.0 / iters, 3),
                "top_npu_ops": top_ops,
            }
        return {"phase": phase_name, "iters": iters, "wall_ms_per_iter": round(wall_ms, 2), "top_npu_ops": []}

    prefill_res = profile_phase("prefill_512", lambda: model(**inputs, use_cache=True), iters=3)
    with torch.no_grad():
        base_out = model(**inputs, use_cache=True)
        base_tok = base_out.logits[:, -1:, :].argmax(dim=-1)

    pkv_dec = base_out.past_key_values
    cur_tok = [base_tok]

    def decode_one():
        o = model(input_ids=cur_tok[0], past_key_values=pkv_dec, use_cache=True)
        cur_tok[0] = o.logits[:, -1:, :].argmax(dim=-1)

    decode_res = profile_phase("decode_10steps", decode_one, iters=10)
    print("\n[PROFILING PREFILL]", json.dumps(prefill_res, indent=2))
    print("\n[PROFILING DECODE]", json.dumps(decode_res, indent=2))

    dev_name = torch.npu.get_device_name(0)
    stage_json = os.path.join(OUT_DIR, "exp2_stage_profiling.json")
    with open(stage_json, "w", encoding="utf-8") as f:
        json.dump({"device": dev_name, "prefill_512": prefill_res, "decode_10steps": decode_res}, f, ensure_ascii=False, indent=2)
    print(f"[PROFILING] Saved {stage_json}")


def run_all_stages():
    os.makedirs(OUT_DIR, exist_ok=True)
    stages = ["vllm_eager", "vllm_aclgraph", "profiling"]
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    for st in stages:
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--stage", st]
        print(f"\n>>> Launching isolated stage: {st}")
        subprocess.run(cmd, env=env, check=True)
        time.sleep(2)

    with open(os.path.join(OUT_DIR, "exp2_stage_vllm_eager.json"), encoding="utf-8") as f:
        res_eager = json.load(f)
    with open(os.path.join(OUT_DIR, "exp2_stage_vllm_aclgraph.json"), encoding="utf-8") as f:
        res_graph = json.load(f)
    with open(os.path.join(OUT_DIR, "exp2_stage_profiling.json"), encoding="utf-8") as f:
        prof_raw = json.load(f)

    device = prof_raw.pop("device", "Ascend910B3")
    report = {
        "device": device,
        "model": "Qwen2.5-7B-Instruct",
        "vllm_eager": res_eager,
        "vllm_aclgraph": res_graph,
        "npu_profiling": prof_raw,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full perf & profiling report to {OUT_JSON}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "vllm_eager", "vllm_aclgraph", "profiling"], default="all")
    args = parser.parse_args()

    if args.stage == "all":
        run_all_stages()
    elif args.stage == "vllm_eager":
        bench_vllm_stage("vllm_eager", enforce_eager=True)
    elif args.stage == "vllm_aclgraph":
        bench_vllm_stage("vllm_aclgraph", enforce_eager=False)
    elif args.stage == "profiling":
        run_npu_profiling_stage()


if __name__ == "__main__":
    main()
