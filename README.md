# Ascend910B-vLLM-Benchmark

<p align="left">
  <img src="https://img.shields.io/badge/Hardware-Huawei%20Ascend%20910B3%20(64GB)-5A1869?style=flat-square" alt="Ascend 910B3"/>
  <img src="https://img.shields.io/badge/Stack-CANN%209.2.1%20%7C%20vLLM--Ascend%200.30.0-2E103B?style=flat-square" alt="Stack"/>
  <img src="https://img.shields.io/badge/ACLGraph%20TPOT-3.50%C3%97%20Speedup-6B21A8?style=flat-square" alt="Speedup"/>
  <img src="https://img.shields.io/badge/License-MIT-4B5563?style=flat-square" alt="License"/>
</p>

End-to-end **model adaptation, numerical precision alignment, throughput/latency scaling, NPU operator profiling (`torch_npu.profiler`), and GapSQ 2:4 sparse-quantization validation** on **Huawei Ascend 910B3 (64 GB HBM)**.

All benchmark numbers in this repository were measured directly on bare-metal cloud Ascend 910B3 hardware with full raw JSON artifacts preserved under [`results/`](results/).

---

## Hardware & Software Environment

| Component | Version / Spec |
| :--- | :--- |
| **Accelerator** | Huawei Ascend 910B3 (1 × 64 GB HBM, `aarch64` Ubuntu) |
| **CANN Toolkit** | `9.2.1` (`npu-smi 26.2.rc1`) |
| **PyTorch / NPU** | `PyTorch 2.10.0` + `torch_npu 2.10.0.post7` + `triton_ascend 3.6.0.post2` |
| **Inference Engine** | `vLLM 0.30.0` + `vLLM-Ascend 0.30.0` |
| **Model** | `Qwen/Qwen2.5-7B-Instruct` (`bfloat16` / `float16`) |

---

## 1. Numerical Precision Alignment (`exp1_precision_alignment.py`)

We systematically compare **4 execution configurations** on 12 deterministic technical prompts (`temperature=0`, `max_tokens=64`):
`HF torch_npu (BF16)` vs. `HF torch_npu (FP16)` vs. `vLLM-Ascend (Eager)` vs. `vLLM-Ascend (ACLGraph)`.

| Comparison | First-Token Top-1 Match | First-Token Top-5 Overlap | Shared Top-5 Mean Logprob Diff | 64-Token Greedy Token Match | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `HF-BF16` vs `HF-FP16` | **100.0%** | **100.0%** | `0.1147` | `79.15%` | Full logits cosine sim = **`0.999827`** |
| `HF-BF16` vs `vLLM-Ascend Eager` | **100.0%** | **98.33%** | `0.0924` | `42.80%` | PagedAttention & fused NPU kernels |
| `HF-BF16` vs `vLLM-Ascend ACLGraph` | **100.0%** | **98.33%** | `0.0882` | `54.43%` | Static graph capture preserves accuracy |
| `vLLM-Eager` vs `vLLM-ACLGraph` | **100.0%** | **100.0%** | **`0.0082`** | **`82.78%`** | Near-identical numerical behavior |

---

## 2. Throughput & Latency Scaling: Eager vs. ACLGraph (`exp2_perf_and_profiling.py`)

Enabling **ACLGraph** (Ascend's static graph capture/replay mechanism analogous to CUDA Graph) eliminates per-op host dispatch overhead during decode, delivering **2.98×–3.50× TPOT reduction** and up to **1,178.5 tok/s** output throughput (**5,954.3 tok/s** total throughput):

| Seq Config (`In → Out`) | Batch Size | Eager TPOT (ms) | **ACLGraph TPOT (ms)** | **TPOT Speedup** | Eager Out TPS | **ACLGraph Out TPS** | **Total TPS** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512 → 128` | `1` | 51.61 | **14.74** | **3.50×** | 19.3 | **66.2** | 333.9 |
| `512 → 128` | `4` | 54.61 | **15.21** | **3.59×** | 72.1 | **243.4** | 1,228.5 |
| `512 → 128` | `8` | 55.21 | **15.97** | **3.46×** | 140.1 | **440.2** | 2,221.9 |
| `512 → 128` | `16` | 54.85 | **17.62** | **3.11×** | 272.3 | **732.4** | 3,698.6 |
| `512 → 128` | `32` | 56.10 | **18.85** | **2.98×** | 499.2 | **1,178.5** | **5,954.3** |
| `2048 → 256` | `1` | 50.39 | **15.21** | **3.31×** | 19.7 | **63.4** | 572.4 |
| `2048 → 256` | `4` | 54.00 | **15.86** | **3.40×** | 71.5 | **222.8** | 2,010.5 |
| `2048 → 256` | `8` | 53.90 | **17.28** | **3.12×** | 138.1 | **372.4** | 3,360.7 |

---

## 3. NPU Operator Profiling (`torch_npu.profiler`)

Profiling `Qwen2.5-7B-Instruct` on Ascend 910B3 (`Level1`, `PipeUtilization`) reveals the exact NPU kernel breakdown:

| Phase | Pure NPU Kernel Time / Step | Top-1 Op (`MatMulV2`) | Top-2 Op | Key System Insight |
| :--- | :---: | :---: | :---: | :--- |
| **Prefill (`512` tok)** | `57.33 ms` | **71.48%** (`208.0 μs/call`) | `Mul` (6.55%), `Transpose` (4.27%), `FlashAttentionScore` (2.70%) | Compute-bound GEMM dominates |
| **Decode (`1` tok)** | `17.14 ms` | **76.09%** (`66.2 μs/call`) | `FlashAttentionScore` (**6.06%**), `Mul` (4.42%), `ConcatD` (3.90%) | Comparing Eager TPOT (~51.6 ms) vs pure NPU kernel time (~17.1 ms) proves **host dispatch overhead dominates Eager decode**, quantitatively explaining ACLGraph's **3.50×** gain |

---

## 4. GapSQ 2:4 Sparse + Low-Bit Quantization on Ascend 910B3 (`exp3_gapsq_ascend910b.py`)

Validating **GapSQ** (ICLR 2027) group-wise inward shifting on 5 real `Qwen2.5-7B-Instruct` linear projection matrices (`gate_proj`, `up_proj`, `down_proj`, `q_proj`) under 2:4 structured sparsity (50%):

- **3-bit Output Reconstruction MSE Reduction:** **`-14.25%`** average over standard symmetric PTQ (pure inward-shift gain)
- **4-bit Output Reconstruction MSE Reduction:** **`-15.48%`** average over standard symmetric PTQ
- **Branch Separability:** **`100%`** preserved across all layers and bit-widths (zero per-weight sign bits needed)
- **CPU vs. Ascend 910B3 Numerical Alignment:** Mean abs diff **`1.5×10⁻⁸ – 1.5×10⁻⁷`**

---

## 5. Practical Ascend NPU Troubleshooting Notes

1. **`RuntimeError: Cannot re-initialize NPU in forked subprocess`**
   - *Cause:* Initializing `torch_npu` in a parent process (e.g., HuggingFace reference run) before spawning a `vLLM-Ascend` engine that uses `fork` causes NPU runtime context corruption.
   - *Fix:* Run each engine backend in a clean isolated `spawn` subprocess (or separate Python invocation) with explicit `torch.npu.empty_cache()` cleanup.
2. **Cross-Device `torch.topk` Tie Non-Determinism in 2:4 Pruning**
   - *Cause:* BF16 weight tensors contain frequent exact magnitude ties; CPU and Ascend NPU `torch.topk` break ties differently (~`0.11%–0.15%` mask divergence), inflating cross-device max diff if pruned independently.
   - *Fix:* Share a canonical pruning mask (or add deterministic tie-breaking) when validating quantization kernels across heterogeneous accelerators.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Precision alignment (HF BF16/FP16 vs vLLM-Ascend Eager/ACLGraph)
python scripts/exp1_precision_alignment.py --model /path/to/Qwen2.5-7B-Instruct --out results/exp1.json

# 2. Throughput/latency scaling + torch_npu.profiler breakdown
python scripts/exp2_perf_and_profiling.py --model /path/to/Qwen2.5-7B-Instruct --out results/exp2.json

# 3. GapSQ 2:4 sparse-quantization NPU validation
python scripts/exp3_gapsq_ascend910b.py --model /path/to/Qwen2.5-7B-Instruct --out results/exp3.json
```

## License

MIT License.
