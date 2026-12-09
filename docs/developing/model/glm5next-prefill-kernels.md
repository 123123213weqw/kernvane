# Opt-in GLM-5 Next Prefill kernels

## Configuration

All switches below default to `0` (off). In a disaggregated Prefill + Decode
deployment, enable them on the Prefill worker only so Decode CUDA graphs and
paged decode behavior remain unchanged:

| Environment variable | Kernel / Path | Eligibility guard |
| --- | --- | --- |
| `KERNVANE_SAGE21_MASKED_MHA=1` | Native CTK64 / CTA\_Q128 block-skipping Masked MHA (`D=256`) | MACA, BF16 KV cache, `(64, 512, 256, 0, 256)`, TP4; pure prefill `<= 48K`, chunked `<= 34K` (`q >= 1024`) or `<= 64K` (`q >= 4096`) |
| `KERNVANE_SAGE21_FAST_KDA_KKT=1` | Balanced 10-pair Tensor-Core KDA intra-chunk KKT | `BT=64`, `K=128`, `T >= 64` |
| `KERNVANE_SAGE21_FAST_SOLVE_TRIL=1` | Parallel 4-block `16x16` triangular inverse + merge | `BT=64` |
| `KERNVANE_SAGE21_FAST_MHC=1` | Fused Triton mHC post + sqrsum + cached BF16 prenorm GEMM | `hc_mult=4`, BF16 activations, FP32 `fn`, `T >= 256` (`>= 1024` delayed) |
| `KERNVANE_SAGE21_FAST_RMSNORM_GATED=1` | Fused Triton `FusedRMSNormGated.forward_oot` | BF16, `D=128`, no residual/prenorm |
| `KERNVANE_SAGE21_FAST_MOE_SUM=1` | Vectorized Triton top-8 MoE sum | BF16 contiguous `[T, 8, 4096]`, `T >= 256` |
| `KERNVANE_SAGE21_W4A8_A2=1` | Multi-row CTA SwiGLU + symmetric INT8 GEMM2 activation quant | MACA W4A8 MoE, `(288, 8, 4096, 1024)`, `clamp_limit=10.0` |
| `KERNVANE_SAGE21_DENSE_MLA_2K=1` | Dense causal FlashAttention for first `topk_tokens` of sparse MQA | Single non-chunked prefill, `actual_num_heads=16`, `D=512`, `T >= 64` |

`KERNVANE_SAGE21_MASKED_MHA=1` loads a prebuilt `_sage21_masked_mha_ctk64`
extension if present next to `sage21_prefill_kernels.py`, and otherwise
JIT-compiles `vllm_metax/models/glm5next/metax/csrc/sage21_masked_mha_ctk64.cu`
with `-std=c++17` via `torch.utils.cpp_extension.load`. The per-row request ids
and query-tile maps depend only on the batch's query lengths, so they are
rebuilt when the batch changes and reused by the sparse-attention layers of the
same Prefill step; the extension only reads them.

For the 512K scheduler trade-off, see the
[opt-in Chunked Prefill profiles](glm5next-chunked-prefill-profiles.md).

## Validation

The [recorded metrics](glm5next-prefill-kernels.json) summarize operator-level
parity/speedups and cold Prefill serving measurements in a disaggregated TP4
Prefill + TP4 Decode deployment with `max_num_batched_tokens=16384` on the
Prefill worker (leaving `8.8 GiB` available KV cache, `10.39x` 64K concurrency)
and all Prefill flags off on the Decode worker.

### Operator-level measurements (single-GPU)

| Operator | Baseline (ms) | Optimized (ms) | Speedup | Parity |
| --- | ---: | ---: | ---: | --- |
| Masked MHA (`7680x7680` causal, 11 layers) | 218.1 | 57.5 | 3.80x | `max_out_err=0.0036`, `max_lse_err=0.0011` (varlen + chunked + empty rows) |
| KDA intra-chunk KKT | 121.7 | 27.3 | 4.46x | `mean_diff=1.2e-5` |
| mHC post + prenorm GEMM | 124.7 | 76.0 | 1.64x | `dr=0.0` |
| Fused RMSNormGated | 36.2 | 4.2 | 8.6x | `mean_diff=0.0` |
| Parallel 4-block `solve_tril` (`BT=64`) | 13.8 | 10.6 | 1.30x | `mean_diff=1.18e-5` |
| Multi-row SwiGLU INT8 + MoE top-8 sum | - | - | ~7 ms saved | `qdiff=0`, `diff=0.0` |

### Cold Prefill serving measurements (TP4 Prefill + TP4 Decode)

| Cold input length | Baseline (tok/s) | Prefill worker (s / tok/s) | End-to-end proxy (s / tok/s) |
| --- | ---: | --- | --- |
| 7,680 | - | 0.862 s / 8,908 tok/s | - |
| 8,192 | 4,873 | 1.001 s / 8,185 tok/s (1.68x) | 1.057 s / 7,751 tok/s |
| 15,360 | - | 1.627 s / 9,444 tok/s | 1.704 s / 9,013 tok/s |
| 32,768 | 5,208 | 3.841 s / 8,532 tok/s (1.64x) | 4.039 s / 8,114 tok/s |
| 61,440 | - | 7.573 s / 8,113 tok/s | - |

Quality checks on the live TP4+TP4 serving stack:

- 3/3 fixed greedy smoke prompts (`warm-512-0`, `warm-2816-0`, `warm-8192-0`)
  produced exact matching output hashes.
- Concurrent `2x4K` varlen prefill completed cleanly.
- Synthetic needle retrieval succeeded at 35.7K and 54.5K (multi-chunk) context
  lengths.

Run the dispatch-guard and GPU parity tests with:

```bash
python -m pytest -q tests/attention/test_sage21_prefill_kernels.py
```
