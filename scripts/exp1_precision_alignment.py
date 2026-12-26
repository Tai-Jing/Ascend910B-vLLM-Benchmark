#!/usr/bin/env python3
"""
Experiment 1: Model Adaptation & Precision Alignment on Huawei Ascend 910B3
Compares (each stage isolated in a clean subprocess to avoid NPU fork-reinit & guarantee clean HBM):
  (A) PyTorch + torch_npu (BF16, Eager) [Golden NPU Reference]
  (B) PyTorch + torch_npu (FP16, Eager) [Precision Sensitivity Check]
  (C) vLLM-Ascend (BF16, enforce_eager=True)
  (D) vLLM-Ascend (BF16, ACLGraph / enforce_eager=False)
Measures:
  - First-token logprobs / logits alignment (Cosine Sim, Max Abs Diff, Mean Abs Diff, Top-1/Top-5 Match)
  - Greedy 64-token end-to-end exact match rate & token-level match rate
  - Divergence analysis & peak HBM usage
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
import torch

MODEL_DIR = "/data/models/Qwen2.5-7B-Instruct"
OUT_DIR = "/data/ascend_exp"
OUT_JSON = os.path.join(OUT_DIR, "exp1_precision_alignment.json")

PROMPTS = [
    "Explain the difference between prefill and decode stages in LLM inference in two concise sentences.",
    "What is 17 * 23 + 45? Show the final number clearly.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "Summarize why KV cache grows linearly with sequence length and batch size.",
    "Compare INT4 weight-only quantization with W8A8 quantization in terms of memory bandwidth and compute.",
    "Translate into English: 华为昇腾910B支持BF16高精度计算与大模型高效推理。",
    "What are the main causes of numerical divergence between Eager mode and Graph mode in neural network inference?",
    "Define perplexity in language modeling and explain why lower perplexity indicates better prediction.",
    "List three advantages of PagedAttention for serving concurrent LLM requests.",
    "Solve for x: 3x - 7 = 2x + 11. Give the exact answer.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative position information.",
    "Why does 2:4 structured sparsity achieve real hardware speedup on modern accelerators?",
]


def format_prompts(tokenizer, prompts):
    formatted = []
    for p in prompts:
        msgs = [
            {"role": "system", "content": "You are a concise, precise technical assistant."},
            {"role": "user", "content": p},
        ]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(txt)
    return formatted


def run_hf_stage(stage_name, dtype_str):
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    tag = f"HF-NPU-{dtype_str.upper()}"
    print(f"\n=== Running HF torch_npu ({tag}, dtype={dtype}) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    formatted_prompts = format_prompts(tokenizer, PROMPTS)

    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=dtype, device_map=None
    ).to("npu")
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"[{tag}] Model loaded in {load_s:.2f}s")

    results = []
    logits_list = []
    with torch.no_grad():
        for idx, text in enumerate(formatted_prompts):
            inputs = tokenizer(text, return_tensors="pt").to("npu")
            in_len = inputs["input_ids"].shape[1]

            torch.npu.synchronize()
            ts = time.perf_counter()
            out = model(**inputs)
            torch.npu.synchronize()
            prefill_ms = (time.perf_counter() - ts) * 1000.0
            first_logits = out.logits[0, -1, :].float().cpu()
            logits_list.append(first_logits)
            first_logprobs = torch.log_softmax(first_logits, dim=-1)
            top10_vals, top10_ids = torch.topk(first_logprobs, k=10)

            torch.npu.synchronize()
            tg = time.perf_counter()
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            torch.npu.synchronize()
            gen_ms = (time.perf_counter() - tg) * 1000.0
            new_ids = gen_ids[0, in_len:].cpu().tolist()
            gen_text = tokenizer.decode(new_ids, skip_special_tokens=True)

            results.append({
                "idx": idx,
                "in_len": in_len,
                "prefill_ms": round(prefill_ms, 2),
                "gen_ms": round(gen_ms, 2),
                "num_new_tokens": len(new_ids),
                "new_ids": new_ids,
                "text": gen_text,
                "top10_ids": top10_ids.tolist(),
                "top10_logprobs": [round(float(v), 6) for v in top10_vals.tolist()],
            })

    peak_gb = torch.npu.max_memory_allocated() / (1024 ** 3)
    dev_name = torch.npu.get_device_name(0)
    print(f"[{tag}] Done. Peak HBM: {peak_gb:.2f} GB")

    stage_json = os.path.join(OUT_DIR, f"exp1_stage_{stage_name}.json")
    logits_pt = os.path.join(OUT_DIR, f"exp1_logits_{stage_name}.pt")
    torch.save(torch.stack(logits_list, dim=0), logits_pt)
    with open(stage_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": dev_name,
                "meta": {"load_s": round(load_s, 2), "peak_hbm_gb": round(peak_gb, 2)},
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def run_vllm_stage(stage_name, enforce_eager):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tag = "vLLM-Ascend-Eager" if enforce_eager else "vLLM-Ascend-ACLGraph"
    print(f"\n=== Running vLLM-Ascend ({tag}, enforce_eager={enforce_eager}) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    formatted_prompts = format_prompts(tokenizer, PROMPTS)

    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        gpu_memory_utilization=0.80,
        max_model_len=4096,
        trust_remote_code=True,
    )
    load_s = time.perf_counter() - t0
    print(f"[{tag}] Engine initialized in {load_s:.2f}s")

    sp = SamplingParams(temperature=0.0, max_tokens=64, logprobs=10)
    # Warmup 1 prompt
    _ = llm.generate([formatted_prompts[0]], SamplingParams(temperature=0.0, max_tokens=8))

    t1 = time.perf_counter()
    outputs = llm.generate(formatted_prompts, sp)
    total_s = time.perf_counter() - t1

    results = []
    for idx, out in enumerate(outputs):
        comp = out.outputs[0]
        token_ids = list(comp.token_ids)
        lp0 = comp.logprobs[0] if comp.logprobs else {}
        sorted_lp = sorted(lp0.items(), key=lambda kv: kv[1].logprob, reverse=True)
        top10_ids = [int(k) for k, _ in sorted_lp[:10]]
        top10_vals = [round(float(v.logprob), 6) for _, v in sorted_lp[:10]]
        results.append({
            "idx": idx,
            "num_new_tokens": len(token_ids),
            "new_ids": token_ids,
            "text": comp.text,
            "top10_ids": top10_ids,
            "top10_logprobs": top10_vals,
        })

    stage_json = os.path.join(OUT_DIR, f"exp1_stage_{stage_name}.json")
    with open(stage_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {"load_s": round(load_s, 2), "batch_gen_s": round(total_s, 2)},
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[{tag}] Done in {total_s:.2f}s. Saved {stage_json}")


def compare_against_ref(ref_list, cand_list, name, ref_logits=None, cand_logits=None):
    top1_hits = 0
    top5_overlaps = []
    lp_diffs = []
    exact_matches = 0
    token_match_ratios = []
    first_div_positions = []
    cosine_sims = []
    max_logit_diffs = []

    for idx, (r, c) in enumerate(zip(ref_list, cand_list)):
        if r["top10_ids"][0] == c["top10_ids"][0]:
            top1_hits += 1
        s_r = set(r["top10_ids"][:5])
        s_c = set(c["top10_ids"][:5])
        top5_overlaps.append(len(s_r & s_c) / 5.0)

        r_map = dict(zip(r["top10_ids"], r["top10_logprobs"]))
        c_map = dict(zip(c["top10_ids"], c["top10_logprobs"]))
        for tid in s_r:
            if tid in c_map:
                lp_diffs.append(abs(r_map[tid] - c_map[tid]))

        if ref_logits is not None and cand_logits is not None:
            vr = ref_logits[idx]
            vc = cand_logits[idx]
            cos = torch.nn.functional.cosine_similarity(vr.unsqueeze(0), vc.unsqueeze(0)).item()
            cosine_sims.append(cos)
            max_logit_diffs.append(float((vr - vc).abs().max().item()))

        r_ids = r["new_ids"]
        c_ids = c["new_ids"]
        if r_ids == c_ids:
            exact_matches += 1
            token_match_ratios.append(1.0)
        else:
            mlen = min(len(r_ids), len(c_ids))
            first_div = mlen
            matched = 0
            for j in range(mlen):
                if r_ids[j] == c_ids[j]:
                    matched += 1
                elif first_div == mlen:
                    first_div = j
            token_match_ratios.append(matched / max(len(r_ids), len(c_ids), 1))
            first_div_positions.append(first_div)

    n = len(ref_list)
    summary = {
        "comparison": name,
        "num_prompts": n,
        "first_token_top1_match_rate": round(top1_hits / n, 4),
        "first_token_top5_overlap": round(sum(top5_overlaps) / n, 4),
        "shared_top5_logprob_mean_abs_diff": round(sum(lp_diffs) / max(len(lp_diffs), 1), 6),
        "shared_top5_logprob_max_abs_diff": round(max(lp_diffs) if lp_diffs else 0.0, 6),
        "greedy_64tok_exact_match_rate": round(exact_matches / n, 4),
        "greedy_token_match_ratio_avg": round(sum(token_match_ratios) / n, 4),
        "mean_first_divergence_pos": round(sum(first_div_positions) / len(first_div_positions), 2) if first_div_positions else None,
    }
    if cosine_sims:
        summary["full_logits_cosine_sim_avg"] = round(sum(cosine_sims) / len(cosine_sims), 6)
        summary["full_logits_max_abs_diff_avg"] = round(sum(max_logit_diffs) / len(max_logit_diffs), 5)
    return summary


def run_all_stages():
    os.makedirs(OUT_DIR, exist_ok=True)
    stages = ["hf_bf16", "hf_fp16", "vllm_eager", "vllm_aclgraph"]
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    for st in stages:
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--stage", st]
        print(f"\n>>> Launching isolated stage: {st}")
        subprocess.run(cmd, env=env, check=True)
        time.sleep(2)

    data = {}
    for st in stages:
        with open(os.path.join(OUT_DIR, f"exp1_stage_{st}.json"), encoding="utf-8") as f:
            data[st] = json.load(f)

    logits_bf16 = torch.load(os.path.join(OUT_DIR, "exp1_logits_hf_bf16.pt"), weights_only=True)
    logits_fp16 = torch.load(os.path.join(OUT_DIR, "exp1_logits_hf_fp16.pt"), weights_only=True)

    ref_bf16 = data["hf_bf16"]["results"]
    ref_fp16 = data["hf_fp16"]["results"]
    vllm_eager = data["vllm_eager"]["results"]
    vllm_graph = data["vllm_aclgraph"]["results"]

    cmp_bf16_fp16 = compare_against_ref(ref_bf16, ref_fp16, "HF-BF16 vs HF-FP16", logits_bf16, logits_fp16)
    cmp_hf_ve = compare_against_ref(ref_bf16, vllm_eager, "HF-BF16 vs vLLM-Ascend-Eager")
    cmp_hf_vg = compare_against_ref(ref_bf16, vllm_graph, "HF-BF16 vs vLLM-Ascend-ACLGraph")
    cmp_ve_vg = compare_against_ref(vllm_eager, vllm_graph, "vLLM-Eager vs vLLM-ACLGraph")

    for c in (cmp_bf16_fp16, cmp_hf_ve, cmp_hf_vg, cmp_ve_vg):
        print(f"\n[SUMMARY] {c['comparison']}:", json.dumps(c, indent=2))

    report = {
        "device": data["hf_bf16"].get("device", "Ascend910B3"),
        "model": "Qwen2.5-7B-Instruct",
        "meta": {
            "hf_bf16": data["hf_bf16"]["meta"],
            "hf_fp16": data["hf_fp16"]["meta"],
            "vllm_eager": data["vllm_eager"]["meta"],
            "vllm_aclgraph": data["vllm_aclgraph"]["meta"],
        },
        "comparisons": [cmp_bf16_fp16, cmp_hf_ve, cmp_hf_vg, cmp_ve_vg],
        "sample_outputs": [
            {
                "prompt": PROMPTS[i],
                "hf_bf16": ref_bf16[i]["text"][:160],
                "vllm_eager": vllm_eager[i]["text"][:160],
                "vllm_graph": vllm_graph[i]["text"][:160],
            }
            for i in range(3)
        ],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full precision alignment report to {OUT_JSON}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "hf_bf16", "hf_fp16", "vllm_eager", "vllm_aclgraph"], default="all")
    args = parser.parse_args()

    if args.stage == "all":
        run_all_stages()
    elif args.stage == "hf_bf16":
        run_hf_stage("hf_bf16", "bf16")
    elif args.stage == "hf_fp16":
        run_hf_stage("hf_fp16", "fp16")
    elif args.stage == "vllm_eager":
        run_vllm_stage("vllm_eager", enforce_eager=True)
    elif args.stage == "vllm_aclgraph":
        run_vllm_stage("vllm_aclgraph", enforce_eager=False)


if __name__ == "__main__":
    main()
