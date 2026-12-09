// SPDX-License-Identifier: Apache-2.0
// Native MetaX (mxcc/cu-bridge) fused Decode kernels for GLM-5 Next.
// Built on top of reusable c550_primitives.cuh with tunable BLOCK_THREADS.

#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include "c550_primitives.cuh"

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

using namespace kernvane::c550;

namespace {

// ---------------------------------------------------------------------------
// Fused SiluAndMulWithClamp (alpha=1, beta=0) + Dynamic Symmetric INT8 Quant
// Input:  gate_up [M, 2*D] bf16 (contiguous)
// Output: q_out [M, D] int8, scale_out [M, 1] fp32
// Single-pass in registers for D <= 4096.
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void fused_silu_mul_clamp_int8_quant_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int D, float limit) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_REG = 4096 / BLOCK_THREADS;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const __maca_bfloat16* gate_row = gate_up + (size_t)m * (2 * D);
  const __maca_bfloat16* up_row = gate_row + D;
  int8_t* q_row = q_out + (size_t)m * D;

  float y_reg[MAX_REG];
  float local_max = 0.0f;
  int n_elem = 0;

  for (int d = tid; d < D; d += BLOCK_THREADS) {
    float g = __bfloat162float(gate_row[d]);
    float u = __bfloat162float(up_row[d]);
    g = fminf(g, limit);
    u = fmaxf(fminf(u, limit), -limit);
    float y = (g / (1.0f + expf(-g))) * u;
    y_reg[n_elem++] = y;
    local_max = fmaxf(local_max, fabsf(y));
  }

  __shared__ float smem_max[N_WARPS];
  float row_max =
      block_reduce_max<N_WARPS>(local_max, smem_max, warp_id, lane_id);
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;
  if (tid == 0) {
    scale_out[m] = scale;
  }

  int idx = 0;
  for (int d = tid; d < D; d += BLOCK_THREADS) {
    float qf = fmaxf(-127.0f, fminf(127.0f, y_reg[idx++] * inv_scale));
    q_row[d] = static_cast<int8_t>(__float2int_rn(qf));
  }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + Dynamic Symmetric INT8 Quant
// Input:  x [M, H] bf16, weight [H] bf16, eps fp32
// Output: q_out [M, H] int8, scale_out [M, 1] fp32
// Vectorized 128-bit loads; single-pass in registers for H <= 4096.
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void fused_rmsnorm_int8_quant_kernel(
    const __maca_bfloat16* __restrict__ x,
    const __maca_bfloat16* __restrict__ weight, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int H, float eps) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_VECS = (4096 / 8) / BLOCK_THREADS;
  constexpr int MAX_ELEMS = MAX_VECS * 8;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int H8 = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * H);
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
  int8_t* q_row = q_out + (size_t)m * H;

  float x_reg[MAX_ELEMS];
  float w_reg[MAX_ELEMS];
  float sum_sq = 0.0f;
  int n_vec = 0;

  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float xf[8];
    float wf[8];
    load_bf16x8(x_row + h8, xf);
    load_bf16x8(w_ptr + h8, wf);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_reg[n_vec * 8 + j] = xf[j];
      w_reg[n_vec * 8 + j] = wf[j];
      sum_sq = fmaf(xf[j], xf[j], sum_sq);
    }
    n_vec++;
  }

  __shared__ float smem[N_WARPS];
  float total_sq = block_reduce_sum<N_WARPS>(sum_sq, smem, warp_id, lane_id);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  float local_max = 0.0f;
  const int total_elems = n_vec * 8;
#pragma unroll
  for (int i = 0; i < MAX_ELEMS; ++i) {
    if (i < total_elems) {
      float y = x_reg[i] * inv_rms * w_reg[i];
      x_reg[i] = y;
      local_max = fmaxf(local_max, fabsf(y));
    }
  }

  float row_max = block_reduce_max<N_WARPS>(local_max, smem, warp_id, lane_id);
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;
  if (tid == 0) {
    scale_out[m] = scale;
  }

  int v_idx = 0;
  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    store_int8x8(q_row + (h8 << 3), x_reg + v_idx * 8, inv_scale);
    v_idx++;
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 RMSNorm (BF16 -> BF16) for all models (H <= 8192)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void rmsnorm_bf16_kernel(const __maca_bfloat16* __restrict__ x,
                                    const __maca_bfloat16* __restrict__ weight,
                                    __maca_bfloat16* __restrict__ out, int H,
                                    float eps) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_VECS = (8192 / 8) / BLOCK_THREADS;
  constexpr int MAX_ELEMS = MAX_VECS * 8;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int H8 = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * H);
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
  uint4* o_row = reinterpret_cast<uint4*>(out + (size_t)m * H);

  float x_reg[MAX_ELEMS];
  float w_reg[MAX_ELEMS];
  float sum_sq = 0.0f;
  int n_vec = 0;

  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float xf[8];
    float wf[8];
    load_bf16x8(x_row + h8, xf);
    load_bf16x8(w_ptr + h8, wf);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_reg[n_vec * 8 + j] = xf[j];
      w_reg[n_vec * 8 + j] = wf[j];
      sum_sq = fmaf(xf[j], xf[j], sum_sq);
    }
    n_vec++;
  }

  __shared__ float smem[N_WARPS];
  float total_sq = block_reduce_sum<N_WARPS>(sum_sq, smem, warp_id, lane_id);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  int v_idx = 0;
  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = x_reg[v_idx * 8 + j] * inv_rms * w_reg[v_idx * 8 + j];
    }
    store_bf16x8(o_row + h8, y);
    v_idx++;
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 Fused Add + RMSNorm (in-place residual & x, H <= 8192)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void fused_add_rmsnorm_bf16_kernel(
    __maca_bfloat16* __restrict__ x, __maca_bfloat16* __restrict__ residual,
    const __maca_bfloat16* __restrict__ weight, int H, float eps) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_VECS = (8192 / 8) / BLOCK_THREADS;
  constexpr int MAX_ELEMS = MAX_VECS * 8;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int H8 = H >> 3;
  uint4* x_row = reinterpret_cast<uint4*>(x + (size_t)m * H);
  uint4* r_row = reinterpret_cast<uint4*>(residual + (size_t)m * H);
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);

  float h_reg[MAX_ELEMS];
  float w_reg[MAX_ELEMS];
  float sum_sq = 0.0f;
  int n_vec = 0;

  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float xf[8];
    float rf[8];
    float wf[8];
    load_bf16x8(x_row + h8, xf);
    load_bf16x8(r_row + h8, rf);
    load_bf16x8(w_ptr + h8, wf);
    float hf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float h = xf[j] + rf[j];
      hf[j] = h;
      h_reg[n_vec * 8 + j] = h;
      w_reg[n_vec * 8 + j] = wf[j];
      sum_sq = fmaf(h, h, sum_sq);
    }
    store_bf16x8(r_row + h8, hf);
    n_vec++;
  }

  __shared__ float smem[N_WARPS];
  float total_sq = block_reduce_sum<N_WARPS>(sum_sq, smem, warp_id, lane_id);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  int v_idx = 0;
  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = h_reg[v_idx * 8 + j] * inv_rms * w_reg[v_idx * 8 + j];
    }
    store_bf16x8(x_row + h8, y);
    v_idx++;
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 SiluAndMul (BF16 -> BF16) for all SwiGLU models
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void silu_and_mul_bf16_kernel(
    const __maca_bfloat16* __restrict__ gate_up,
    __maca_bfloat16* __restrict__ out, int D) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int D8 = D >> 3;

  const uint4* gate_row =
      reinterpret_cast<const uint4*>(gate_up + (size_t)m * (2 * D));
  const uint4* up_row = gate_row + D8;
  uint4* o_row = reinterpret_cast<uint4*>(out + (size_t)m * D);

  for (int d8 = tid; d8 < D8; d8 += BLOCK_THREADS) {
    float g[8];
    float u[8];
    float y[8];
    load_bf16x8(gate_row + d8, g);
    load_bf16x8(up_row + d8, u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = (g[j] / (1.0f + expf(-g[j]))) * u[j];
    }
    store_bf16x8(o_row + d8, y);
  }
}

template <int BLOCK_THREADS>
void launch_gate_linear(const __maca_bfloat16* xp, const __maca_bfloat16* wp,
                        float* op, int M, int N, int K, cudaStream_t stream) {
  if (M <= 1) {
    small_m_bf16_gemv_fp32_kernel<1, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 3) {
    small_m_bf16_gemv_fp32_kernel<3, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 4) {
    small_m_bf16_gemv_fp32_kernel<4, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else {
    int m_blocks = (M + 7) / 8;
    small_m_bf16_gemv_fp32_kernel<8, BLOCK_THREADS>
        <<<dim3(N, m_blocks), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  }
}

}  // namespace

torch::Tensor fused_gate_linear_fp32(torch::Tensor x, torch::Tensor weight,
                                     int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(
      x.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16,
      "bf16 required");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
              "contiguous required");
  int M = x.size(0);
  int K = x.size(1);
  int N = weight.size(0);
  TORCH_CHECK(weight.size(1) == K && (K % 8 == 0), "shape mismatch");

  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* op = out.data_ptr<float>();

  if (block_threads == 128) {
    launch_gate_linear<128>(xp, wp, op, M, N, K, stream);
  } else if (block_threads == 512) {
    launch_gate_linear<512>(xp, wp, op, M, N, K, stream);
  } else {
    launch_gate_linear<256>(xp, wp, op, M, N, K, stream);
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_silu_mul_clamp_int8_quant(
    torch::Tensor gate_up, double limit, int block_threads) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kBFloat16 &&
              gate_up.is_contiguous());
  int M = gate_up.size(0);
  int D = gate_up.size(1) / 2;
  TORCH_CHECK(D <= 4096, "D <= 4096 required");

  auto q_out = torch::empty({M, D}, gate_up.options().dtype(torch::kInt8));
  auto scale_out =
      torch::empty({M, 1}, gate_up.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* gup =
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr());
  auto* qp = q_out.data_ptr<int8_t>();
  auto* sp = scale_out.data_ptr<float>();
  float lim = static_cast<float>(limit);

  if (block_threads == 128) {
    fused_silu_mul_clamp_int8_quant_kernel<128>
        <<<M, 128, 0, stream>>>(gup, qp, sp, D, lim);
  } else if (block_threads == 512) {
    fused_silu_mul_clamp_int8_quant_kernel<512>
        <<<M, 512, 0, stream>>>(gup, qp, sp, D, lim);
  } else {
    fused_silu_mul_clamp_int8_quant_kernel<256>
        <<<M, 256, 0, stream>>>(gup, qp, sp, D, lim);
  }
  return {q_out, scale_out};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_int8_quant(
    torch::Tensor x, torch::Tensor weight, double eps, int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 4096 && (H % 8 == 0), "H <= 4096 and H % 8 == 0 required");

  auto q_out = torch::empty({M, H}, x.options().dtype(torch::kInt8));
  auto scale_out = torch::empty({M, 1}, x.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* qp = q_out.data_ptr<int8_t>();
  auto* sp = scale_out.data_ptr<float>();
  float eps_f = static_cast<float>(eps);

  if (block_threads == 128) {
    fused_rmsnorm_int8_quant_kernel<128>
        <<<M, 128, 0, stream>>>(xp, wp, qp, sp, H, eps_f);
  } else if (block_threads == 512) {
    fused_rmsnorm_int8_quant_kernel<512>
        <<<M, 512, 0, stream>>>(xp, wp, qp, sp, H, eps_f);
  } else {
    fused_rmsnorm_int8_quant_kernel<256>
        <<<M, 256, 0, stream>>>(xp, wp, qp, sp, H, eps_f);
  }
  return {q_out, scale_out};
}

torch::Tensor rmsnorm_bf16(torch::Tensor x, torch::Tensor weight, double eps,
                           int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto out = torch::empty_like(x);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  float eps_f = static_cast<float>(eps);

  if (block_threads == 128) {
    rmsnorm_bf16_kernel<128><<<M, 128, 0, stream>>>(xp, wp, op, H, eps_f);
  } else if (block_threads == 512) {
    rmsnorm_bf16_kernel<512><<<M, 512, 0, stream>>>(xp, wp, op, H, eps_f);
  } else {
    rmsnorm_bf16_kernel<256><<<M, 256, 0, stream>>>(xp, wp, op, H, eps_f);
  }
  return out;
}

void fused_add_rmsnorm_bf16(torch::Tensor x, torch::Tensor residual,
                            torch::Tensor weight, double eps,
                            int block_threads) {
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              residual.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() &&
              weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<__maca_bfloat16*>(x.data_ptr());
  auto* rp = reinterpret_cast<__maca_bfloat16*>(residual.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  float eps_f = static_cast<float>(eps);

  if (block_threads == 128) {
    fused_add_rmsnorm_bf16_kernel<128>
        <<<M, 128, 0, stream>>>(xp, rp, wp, H, eps_f);
  } else if (block_threads == 512) {
    fused_add_rmsnorm_bf16_kernel<512>
        <<<M, 512, 0, stream>>>(xp, rp, wp, H, eps_f);
  } else {
    fused_add_rmsnorm_bf16_kernel<256>
        <<<M, 256, 0, stream>>>(xp, rp, wp, H, eps_f);
  }
}

torch::Tensor silu_and_mul_bf16(torch::Tensor gate_up, int block_threads) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kBFloat16 &&
              gate_up.is_contiguous());
  int M = gate_up.size(0);
  int D = gate_up.size(1) / 2;
  TORCH_CHECK(D % 8 == 0, "D % 8 == 0 required");

  auto out = torch::empty({M, D}, gate_up.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* gup =
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr());
  auto* op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());

  if (block_threads == 128) {
    silu_and_mul_bf16_kernel<128><<<M, 128, 0, stream>>>(gup, op, D);
  } else if (block_threads == 512) {
    silu_and_mul_bf16_kernel<512><<<M, 512, 0, stream>>>(gup, op, D);
  } else {
    silu_and_mul_bf16_kernel<256><<<M, 256, 0, stream>>>(gup, op, D);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_gate_linear_fp32", &fused_gate_linear_fp32,
        "Fused BF16->FP32 GateLinear GEMV", py::arg("x"), py::arg("weight"),
        py::arg("block_threads") = 256);
  m.def("fused_silu_mul_clamp_int8_quant", &fused_silu_mul_clamp_int8_quant,
        "Fused SiluAndMulWithClamp + Dynamic Symmetric INT8 Quant",
        py::arg("gate_up"), py::arg("limit"), py::arg("block_threads") = 256);
  m.def("fused_rmsnorm_int8_quant", &fused_rmsnorm_int8_quant,
        "Fused RMSNorm + Dynamic Symmetric INT8 Quant", py::arg("x"),
        py::arg("weight"), py::arg("eps"), py::arg("block_threads") = 256);
  m.def("rmsnorm_bf16", &rmsnorm_bf16, "C550 Wave64 RMSNorm (BF16)",
        py::arg("x"), py::arg("weight"), py::arg("eps"),
        py::arg("block_threads") = 256);
  m.def("fused_add_rmsnorm_bf16", &fused_add_rmsnorm_bf16,
        "C550 Wave64 Fused Add + RMSNorm (BF16, in-place)", py::arg("x"),
        py::arg("residual"), py::arg("weight"), py::arg("eps"),
        py::arg("block_threads") = 256);
  m.def("silu_and_mul_bf16", &silu_and_mul_bf16,
        "C550 Wave64 SiluAndMul (BF16)", py::arg("gate_up"),
        py::arg("block_threads") = 256);
}
