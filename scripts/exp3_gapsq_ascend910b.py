#!/usr/bin/env python3
"""
Experiment 3: GapSQ Sparse-Quantized Core Adaptation & Accuracy/Latency Validation
on Huawei Ascend 910B3 (using real Qwen2.5-7B-Instruct weight matrices)
Tests:
  - 2:4 structured pruning (50% sparsity) on real Qwen2.5-7B MLP/Attention projection weights
  - Standard RTN 3-bit & 4-bit symmetric group quantization vs GapSQ inward-shift group quantization
    with branch-separability guarantee & reversible group-level dequantization
  - Precision alignment: CPU FP32 golden reference vs Ascend 910B3 NPU (same 2:4 mask, plus topk tie analysis)
  - Reconstruction error (Weight MSE & Activation-weighted Output MSE) & NPU kernel latency
"""
import json
import os
import time
import torch
import torch_npu
from safetensors.torch import safe_open

MODEL_DIR = "/data/models/Qwen2.5-7B-Instruct"
OUT_JSON = "/data/ascend_exp/exp3_gapsq_ascend910b.json"


def apply_2_4_pruning(W):
    """Row-wise 2:4 magnitude pruning (50% structured sparsity)."""
    rows, cols = W.shape
    assert cols % 4 == 0
    W4 = W.view(rows, cols // 4, 4)
    idx = W4.abs().topk(2, dim=-1, largest=False).indices
    mask = torch.ones_like(W4, dtype=torch.bool)
    mask.scatter_(-1, idx, False)
    return (W4 * mask).view(rows, cols), mask.view(rows, cols)


def quant_dequant_standard(W, mask, bits=3, group_size=128):
    """Standard symmetric RTN quantization: q in [-qmax, qmax], qmax = 2^(bits-1) - 1."""
    rows, cols = W.shape
    Wg = W.view(rows, cols // group_size, group_size)
    mg = mask.view(rows, cols // group_size, group_size)
    qmax = (1 << (bits - 1)) - 1  # 3-bit -> [-3,3] (7 levels), 4-bit -> [-7,7] (15 levels)
    max_abs = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(Wg / scale), -qmax, qmax)
    W_hat = (q * scale) * mg
    return W_hat.view(rows, cols)


def quant_dequant_gapsq(W, mask, bits=3, group_size=128, alphas=(0.05, 0.25, 0.5, 0.75, 0.9, 0.98, 1.0)):
    """
    GapSQ group-wise inward shifting before symmetric branch quantization + reversible inverse shifting.
    Under 2:4 structured sparsity, zero positions are encoded by the 2:4 sparsity metadata,
    so all 2^bits codes represent non-zero weights: L = 2^(bits-1) positive levels and L negative levels.
    Shifting retained magnitudes [min_nz, max_nz] inward by delta = alpha * min_nz maps
    [delta, max_nz] onto q_mag in {0, ..., L-1} -> rec_mag = q_mag * scale + delta,
    guaranteeing strict positive/negative branch separability (rec_mag >= delta > 0).
    """
    rows, cols = W.shape
    Wg = W.view(rows, cols // group_size, group_size)
    mg = mask.view(rows, cols // group_size, group_size)

    abs_w = Wg.abs()
    big = torch.full_like(abs_w, 1e6)
    min_nz = torch.where(mg, abs_w, big).amin(dim=-1, keepdim=True)
    min_nz = torch.where(min_nz > 1e5, torch.zeros_like(min_nz), min_nz)
    max_nz = abs_w.amax(dim=-1, keepdim=True).clamp(min=1e-8)

    # Number of magnitude levels per sign branch: 3-bit -> 4 levels/side, 4-bit -> 8 levels/side
    num_levels = 1 << (bits - 1)
    q_top = float(num_levels - 1)
    sign = torch.sign(Wg)

    best_err = torch.full((rows, cols // group_size, 1), 1e30, device=W.device, dtype=W.dtype)
    best_W_hat = torch.zeros_like(Wg)
    best_delta = torch.zeros_like(min_nz)

    for alpha in alphas:
        delta = (min_nz * alpha).clamp(min=1e-7) if alpha > 0 else torch.zeros_like(min_nz)
        shifted_mag = (abs_w - delta).clamp(min=0.0)
        eff_range = (max_nz - delta).clamp(min=1e-8)
        scale = eff_range / q_top
        q_mag = torch.clamp(torch.round(shifted_mag / scale), 0.0, q_top)
        rec_mag = q_mag * scale + delta
        W_cand = torch.where(mg, sign * rec_mag, torch.zeros_like(Wg))
        err = ((W_cand - Wg) ** 2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_W_hat = torch.where(better, W_cand, best_W_hat)
        best_delta = torch.where(better, delta, best_delta)

    # Verify strict separability: every non-zero weight retains its original sign
    sign_preserved = bool(((torch.sign(best_W_hat) == torch.sign(Wg)) | (~mg)).all().item())
    return best_W_hat.view(rows, cols), best_delta, sign_preserved


def load_sample_layers(model_dir):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        weight_map = json.load(f)["weight_map"]

    targets = [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.14.self_attn.q_proj.weight",
        "model.layers.14.mlp.up_proj.weight",
        "model.layers.27.mlp.down_proj.weight",
    ]
    loaded = {}
    for name in targets:
        shard = os.path.join(model_dir, weight_map[name])
        with safe_open(shard, framework="pt", device="cpu") as f:
            loaded[name] = f.get_tensor(name)
    return loaded


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    layers = load_sample_layers(MODEL_DIR)
    print(f"Loaded {len(layers)} real Qwen2.5-7B-Instruct weight matrices for Ascend 910B3 GapSQ validation.")

    rows_out = []
    for name, W_cpu_bf16 in layers.items():
        W_cpu = W_cpu_bf16.float()
        W_npu = W_cpu.to("npu")

        # 2:4 pruning on CPU & NPU (measure topk tie-breaking divergence on BF16-originated weights)
        Wp_cpu, mask_cpu = apply_2_4_pruning(W_cpu)
        _, mask_npu_own = apply_2_4_pruning(W_npu)
        topk_mask_mismatch_pct = float((mask_cpu != mask_npu_own.cpu()).float().mean().item() * 100.0)

        # Align the 2:4 mask across CPU & NPU for strict operator precision alignment
        Wp_npu = Wp_cpu.to("npu")
        mask_npu = mask_cpu.to("npu")

        # Synthetic Gaussian calibration activation X (batch=128, in_features)
        torch.manual_seed(42)
        X_cpu = torch.randn(128, W_cpu.shape[1], dtype=torch.float32) * 0.5
        X_npu = X_cpu.to("npu")
        Y_dense_npu = X_npu @ Wp_npu.T

        for bits in (3, 4):
            # 1) Standard symmetric PTQ baseline on NPU
            W_std_npu = quant_dequant_standard(Wp_npu, mask_npu, bits=bits, group_size=128)
            std_w_mse = float(((W_std_npu - Wp_npu) ** 2).mean().item())
            std_out_mse = float(((X_npu @ W_std_npu.T - Y_dense_npu) ** 2).mean().item())

            # 2) Ablation: same 2^(b-1)-level code budget without inward shift (alpha=0)
            W_noshift_npu, _, _ = quant_dequant_gapsq(Wp_npu, mask_npu, bits=bits, group_size=128, alphas=(0.0,))
            noshift_out_mse = float(((X_npu @ W_noshift_npu.T - Y_dense_npu) ** 2).mean().item())

            # 3) GapSQ on CPU golden reference
            W_gap_cpu, _, sp_cpu = quant_dequant_gapsq(Wp_cpu, mask_cpu, bits=bits, group_size=128)
            # 4) GapSQ on Ascend 910B3 NPU (warmup once for fair kernel timing on first layer)
            if name == "model.layers.0.mlp.gate_proj.weight" and bits == 3:
                _ = quant_dequant_gapsq(Wp_npu, mask_npu, bits=bits, group_size=128)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            W_gap_npu, delta_npu, sp_npu = quant_dequant_gapsq(Wp_npu, mask_npu, bits=bits, group_size=128)
            torch.npu.synchronize()
            quant_ms = (time.perf_counter() - t0) * 1000.0

            gap_w_mse = float(((W_gap_npu - Wp_npu) ** 2).mean().item())
            gap_out_mse = float(((X_npu @ W_gap_npu.T - Y_dense_npu) ** 2).mean().item())

            # CPU vs Ascend 910B3 numerical alignment (same 2:4 mask)
            diff = (W_gap_npu.cpu() - W_gap_cpu).abs()
            max_abs_diff = float(diff.max().item())
            mean_abs_diff = float(diff.mean().item())

            # Benchmark BF16 MatMul latency on 910B3 (bs=32, seq=1)
            A_bf16 = X_npu[:32].to(torch.bfloat16)
            W_bf16 = W_gap_npu.to(torch.bfloat16).T.contiguous()
            for _ in range(5):
                _ = A_bf16 @ W_bf16
            torch.npu.synchronize()
            tm = time.perf_counter()
            for _ in range(50):
                _ = A_bf16 @ W_bf16
            torch.npu.synchronize()
            matmul_us = (time.perf_counter() - tm) * 1e6 / 50.0

            mse_reduction_vs_std_pct = (1.0 - gap_out_mse / max(std_out_mse, 1e-12)) * 100.0
            mse_reduction_pure_shift_pct = (1.0 - gap_out_mse / max(noshift_out_mse, 1e-12)) * 100.0
            w_mse_reduction_vs_std_pct = (1.0 - gap_w_mse / max(std_w_mse, 1e-12)) * 100.0

            rec = {
                "layer": name,
                "shape": list(W_cpu.shape),
                "bits": bits,
                "sparsity": "2:4 (50%)",
                "topk_tie_mask_diff_pct": round(topk_mask_mismatch_pct, 4),
                "std_weight_mse": round(std_w_mse, 8),
                "gapsq_weight_mse": round(gap_w_mse, 8),
                "weight_mse_reduction_pct": round(w_mse_reduction_vs_std_pct, 2),
                "std_output_mse": round(std_out_mse, 6),
                "noshift_output_mse": round(noshift_out_mse, 6),
                "gapsq_output_mse": round(gap_out_mse, 6),
                "output_mse_reduction_pct": round(mse_reduction_vs_std_pct, 2),
                "pure_shift_output_mse_reduction_pct": round(mse_reduction_pure_shift_pct, 2),
                "cpu_vs_npu_max_abs_diff": float(f"{max_abs_diff:.3e}"),
                "cpu_vs_npu_mean_abs_diff": float(f"{mean_abs_diff:.3e}"),
                "sign_separable": sp_npu,
                "npu_gapsq_quant_ms": round(quant_ms, 2),
                "npu_bf16_matmul_us": round(matmul_us, 1),
            }
            rows_out.append(rec)
            print(
                f"  {name} ({bits}-bit) | OutMSE: {std_out_mse:.5f} -> {gap_out_mse:.5f} "
                f"(-{mse_reduction_vs_std_pct:.1f}%, shift-only -{mse_reduction_pure_shift_pct:.1f}%) | "
                f"CPU-vs-910B max_diff={max_abs_diff:.2e} | mask_tie={topk_mask_mismatch_pct:.2f}% | "
                f"quant={quant_ms:.1f}ms | matmul={matmul_us:.1f}us"
            )

    summary = {
        "device": torch.npu.get_device_name(0),
        "model": "Qwen2.5-7B-Instruct",
        "avg_3bit_out_mse_reduction_pct": round(
            sum(r["output_mse_reduction_pct"] for r in rows_out if r["bits"] == 3) / len(layers), 2
        ),
        "avg_4bit_out_mse_reduction_pct": round(
            sum(r["output_mse_reduction_pct"] for r in rows_out if r["bits"] == 4) / len(layers), 2
        ),
        "avg_3bit_pure_shift_reduction_pct": round(
            sum(r["pure_shift_output_mse_reduction_pct"] for r in rows_out if r["bits"] == 3) / len(layers), 2
        ),
        "avg_4bit_pure_shift_reduction_pct": round(
            sum(r["pure_shift_output_mse_reduction_pct"] for r in rows_out if r["bits"] == 4) / len(layers), 2
        ),
        "max_cpu_vs_npu_diff_all": max(r["cpu_vs_npu_max_abs_diff"] for r in rows_out),
        "all_sign_separable": all(r["sign_separable"] for r in rows_out),
        "layers": rows_out,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n[SUMMARY]", json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))
    print(f"Saved GapSQ 910B3 validation report to {OUT_JSON}")


if __name__ == "__main__":
    main()
