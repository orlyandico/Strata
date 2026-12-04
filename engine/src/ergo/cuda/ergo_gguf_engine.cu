// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_gguf_engine.cu - see ergo_gguf_engine.hpp. The forward pass follows llama.cpp's
// src/models/ergo.cpp (PR ggml-org/llama.cpp#33485) on the same tensors, so a GGUF gives the same tokens in both up to
// float rounding: RMSNorm -> QKV -> per-head Q/K RMSNorm -> RoPE (GPT-J pairs, SWA layers only; global layers NoPE)
// -> attention (window 512 on SWA layers) -> wo -> folded post-norm + residual scale -> RMSNorm -> dense ReLU^2 FFN
// (layer 0) or sigmoid top-8 MoE (per-expert output RMSNorm, weights renormalised x scale) + RMS-normed shared expert
// -> folded post-norm + residual scale; final RMSNorm -> output.

#include "ergo_gguf_engine.hpp"

// llama.cpp's quantized dots (vendored for Strata's split engine); gguf.hpp there only lends the type enum
#ifndef FNX_27B
#define FNX_27B 0
#endif
#include "../../split/src/qdot.cuh"

#include "ergo_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace strata::ergo {

namespace {

using fnx::GgmlType;

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e);
    return false;
}

// ---- kernels

// x (rows of n floats) -> q8_1 blocks: a warp per 32 values (ggml quantize_q8_1)
__global__ void k_quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ q, int n) {
    const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const float xi = x[b * 32 + lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.0f;
    q[b].qs[lane] = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
    if (lane == 0) q[b].ds = make_half2(__float2half(d), __float2half(sum));
}

template <GgmlType type> __device__ __forceinline__ float vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == fnx::T_Q4_K) return fnx::vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q5_K) return fnx::vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q6_K) return fnx::vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q8_0) return fnx::vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else return fnx::vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
}
template <GgmlType type> constexpr int vdr_of() {
    if constexpr (type == fnx::T_Q4_K) return fnx::VDR_Q4_K;
    else if constexpr (type == fnx::T_Q5_K) return fnx::VDR_Q5_K;
    else if constexpr (type == fnx::T_Q6_K) return fnx::VDR_Q6_K;
    else if constexpr (type == fnx::T_Q8_0) return fnx::VDR_Q8_0;
    else return fnx::VDR_IQ2_S;
}

// out[t][row] = W[row] . x_t for T columns, a warp per row, 4 rows per block (ggml mul_mat_vec_q); the row is read
// once from VRAM and the later columns hit the cache
template <GgmlType type>
__global__ void __launch_bounds__(128) k_mmvq(const uint8_t* __restrict__ w, size_t row_bytes, int nrows, int ncols,
                                              const block_q8_1* __restrict__ y, float* __restrict__ out, int T) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(32 % per_block == 0, "a warp must cover whole weight blocks");
    constexpr int bpi = 32 / per_block;
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int bpr = ncols / qk;
    for (int t = 0; t < T; ++t) {
        const block_q8_1* yt = y + static_cast<size_t>(t) * (ncols / QK8_1);
        float s = 0.0f;
        for (int kbx = lane / per_block; kbx < bpr; kbx += bpi) {
            s += vdot<type>(wr, yt + kbx * (qk / QK8_1), kbx, vdr * (lane % per_block));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) out[static_cast<size_t>(t) * nrows + row] = s;
    }
}

// y[row] = W_f32[row] . x (the router), a warp per row
__global__ void k_gemv_f32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const float* wr = w + static_cast<size_t>(row) * cols;
    float s = 0.0f;
    for (int c = lane; c < cols; c += 32) s += wr[c] * x[c];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[row] = s;
}

__global__ void k_add_f32(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// ---- drafter (DSpark) kernels

// a[i] = silu(a[i]) * b[i]
__global__ void k_silu_mul_f32(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float g = a[i]; a[i] = g / (1.0f + expf(-g)) * b[i]; }
}

// per-head RMSNorm then NeoX RoPE (pairs i, i + d/2: llama.cpp's DFlash backbone); grid (heads, T), row t at pos0 + t
__global__ void k_head_norm_rope_neox(float* __restrict__ vec, int row_stride, const float* __restrict__ norm_w, int head_dim,
                                      int pos0, float theta, float eps) {
    float* vh = vec + static_cast<size_t>(blockIdx.y) * row_stride + static_cast<size_t>(blockIdx.x) * head_dim;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) ss += vh[d] * vh[d];
    ss = cuda::block_reduce_sum(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(ss / head_dim + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) vh[d] *= s_inv * norm_w[d];
    __syncthreads();
    const int half = head_dim / 2;
    const float pos = static_cast<float>(pos0 + static_cast<int>(blockIdx.y));
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        sincosf(pos * powf(theta, -2.0f * i / head_dim), &sn, &cs);
        const float x0 = vh[i], x1 = vh[i + half];
        vh[i] = x0 * cs - x1 * sn;
        vh[i + half] = x0 * sn + x1 * cs;
    }
}

// rows of n floats: y[t] = rmsnorm(x[t]) * w; grid T
__global__ void k_rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float* yr = y + static_cast<size_t>(blockIdx.x) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = cuda::block_reduce_sum(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(ss / n + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * s_inv * w[i];
}

// non-causal attention of T queries over F32 cache rows [0, n_ctx): grid (heads, T), block = head_dim (128)
__global__ void k_attn_f32(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                           float* __restrict__ out, int n_heads, int kv_groups, int head_dim, int kv_dim, int n_ctx) {
    const int h = blockIdx.x, d = threadIdx.x;
    const size_t qo = (static_cast<size_t>(blockIdx.y) * n_heads + h) * head_dim;
    const float qd = q[qo + d], scale = rsqrtf(static_cast<float>(head_dim));
    const size_t ko = static_cast<size_t>(h / kv_groups) * head_dim + d;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float s_dot;
    for (int t = 0; t < n_ctx; ++t) {
        const float dot = cuda::block_reduce_sum(qd * kc[static_cast<size_t>(t) * kv_dim + ko]);
        if (threadIdx.x == 0) s_dot = dot * scale;
        __syncthreads();
        const float sc = s_dot;
        __syncthreads();
        const float mn = fmaxf(m, sc), a = expf(m - mn), b = expf(sc - mn);
        acc = acc * a + b * vc[static_cast<size_t>(t) * kv_dim + ko];
        l = l * a + b;
        m = mn;
    }
    out[qo + d] = acc / l;
}


struct QW {   // a quantized weight matrix on one card: rows x cols
    const uint8_t* d = nullptr;
    uint32_t type = 0;
    int rows = 0, cols = 0;
    size_t row_bytes = 0;
};

// One GPU: its stream, scratch for up to kMaxBatch tokens, and its own expert cache for the layers it holds
struct Dev {
    int id = 0;
    cudaStream_t cs = nullptr;
    float *x = nullptr, *cur = nullptr, *qkv = nullptr, *attn = nullptr, *ffn_inp = nullptr, *ffn_out = nullptr;
    float *hid = nullptr, *e_out = nullptr, *sh_out = nullptr, *rlog = nullptr;
    block_q8_1 *q8x = nullptr, *q8h = nullptr;
    uint8_t* slots = nullptr;                         // expert cache: slot = [up | down] of one expert
    int n_slots = 0, n_used = 0;
    std::vector<int64_t> slot_key;                    // (layer * E + expert) per slot
    std::unordered_map<int64_t, int> key_slot;
    uint8_t* stage = nullptr;                         // K uncached experts
    int first_layer = 0, last_layer = -1;
    double trunk_gib = 0.0;
};

struct Layer {
    int dev = 0;
    bool dense = false, swa = true;
    float *attn_norm = nullptr, *post_attn = nullptr, *attn_resid = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *ffn_norm = nullptr, *post_ffn = nullptr, *ffn_resid = nullptr;
    QW qkv, wo, up, down, up_sh, down_sh;
    float *gate_inp = nullptr, *exp_norm = nullptr, *sh_norm = nullptr;
    std::vector<float> probs_b;                       // router selection bias (host)
    const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // in the mapping
    size_t up_stride = 0, down_stride = 0, up_row = 0, down_row = 0;
    uint32_t exp_type = 0;
    __half *k = nullptr, *v = nullptr;
    int cap = 0;
};

// DSpark drafter (Amazon-FMR/Ergo-dspark as converted by llama.cpp, arch "dflash"): llama.cpp's src/models/dflash.cpp
// base backbone + the Markov and confidence heads of src/models/dspark.cpp, driven like common/speculative.cpp's
// draft-dspark (sample_from_anchor: the block is [last token, mask...], every slot predicts the next token).
// Target features (the outputs of target_layers - 1) are fused by fc and injected as K/V; the block attends non-causally
// over them and itself. Token embedding and LM head are the target's. K/V stay F32: Ergo-dspark's V overflows FP16.
struct Drafter {
    ErgoGguf g;
    int dev = 0;                                      // index into devs
    int L = 0, H = 0, NH = 0, NKV = 0, HD = 0, FF = 0, R = 0, mask_id = 4, ctx = 0;
    float eps = 1e-6f, theta = 1e6f;
    std::vector<int> taps;                            // target layers whose output feeds the drafter
    QW fc, w2;
    float *enc_norm = nullptr, *out_norm = nullptr;
    struct DL {
        float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *ffn_norm = nullptr;
        QW wq, wk, wv, wo, gate, up, down;
        float *k = nullptr, *v = nullptr;
    };
    std::vector<DL> ly;
    const GgufTensor* w1 = nullptr;                   // Markov embedding, read on the host
    std::vector<float> conf_w;
    float conf_b = 0.0f;
    float *x = nullptr, *cur = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr, *o = nullptr;
    float *gt = nullptr, *up = nullptr, *feat = nullptr, *logits = nullptr, *bias = nullptr, *mk = nullptr;
    block_q8_1 *q8a = nullptr, *q8b = nullptr;
    std::vector<float> logits_h, embd_h, bias_h, m_h, mask_emb;
};

}  // namespace

struct ErgoGgufCudaEngine::Impl {
    ErgoConfig cfg;
    ErgoGgufOpts opts;
    const ErgoGguf* g = nullptr;
    std::vector<Dev> devs;
    std::vector<Layer> layers;
    std::vector<std::pair<int, void*>> allocs;
    const GgufTensor* tok_embd = nullptr;
    float* out_norm = nullptr;
    QW output;
    float* logits = nullptr;                          // on the last card, kMaxBatch rows
    std::vector<float> emb_h, rlog_h;
    size_t exp_bytes = 0;
    uint8_t* stage_host = nullptr;                    // pinned, K experts
    float* hand_off = nullptr;                        // pinned, kMaxBatch x H: the hidden states between cards
    std::vector<uint32_t> uses;                       // per (layer, expert): times selected
    std::unique_ptr<Drafter> dr;
    std::vector<float> feats_h;                       // drafter features of the last forward: [T][taps][H]
    int last_T = 0, last_pos = 0;
    ErgoGgufStats st;
    bool dump = std::getenv("STRATA_ERGO_DUMP") != nullptr;
    static constexpr int kMaxT = ErgoGgufCudaEngine::kMaxBatch;

    template <class T> bool dmalloc(int dev, T*& p, size_t bytes, const char* what, std::string& err) {
        void* q = nullptr;
        if (!ck(cudaSetDevice(dev), "cudaSetDevice", err) || !ck(cudaMalloc(&q, bytes), what, err)) return false;
        allocs.emplace_back(dev, q);
        p = static_cast<T*>(q);
        return true;
    }
    bool upload_f32(int dev, const GgufTensor& t, float*& dst, std::string& err) {
        if (t.type != GT_F32) { err = t.name + ": expected F32"; return false; }
        if (!dmalloc(dev, dst, t.nbytes, t.name.c_str(), err)) return false;
        return ck(cudaMemcpy(dst, t.data, t.nbytes, cudaMemcpyHostToDevice), t.name.c_str(), err);
    }
    bool upload_qw(int dev, const GgufTensor& t, QW& w, std::string& err) {
        if (t.type != GT_Q4_K && t.type != GT_Q5_K && t.type != GT_Q6_K && t.type != GT_Q8_0 && t.type != GT_IQ2_S) {
            err = t.name + ": type " + std::to_string(t.type) + " has no CUDA dot here (Q4_K, Q5_K, Q6_K, Q8_0, IQ2_S)";
            return false;
        }
        uint8_t* p = nullptr;
        if (!dmalloc(dev, p, t.nbytes, t.name.c_str(), err)) return false;
        if (!ck(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice), t.name.c_str(), err)) return false;
        w = QW{p, t.type, static_cast<int>(t.ne[1]), static_cast<int>(t.ne[0]), t.row_bytes()};
        return true;
    }

    void quantize(cudaStream_t cs, const float* x_, block_q8_1* q, int n) {
        k_quantize_q8_1<<<(n / 32 + 7) / 8, 256, 0, cs>>>(x_, q, n);
    }
    void mmvq_raw(cudaStream_t cs, const uint8_t* w, uint32_t type, size_t row_bytes, int rows, int cols, const block_q8_1* y,
                  float* out, int T) {
        const dim3 grid((rows + 3) / 4);
        switch (type) {
            case GT_Q4_K:  k_mmvq<fnx::T_Q4_K><<<grid, 128, 0, cs>>>(w, row_bytes, rows, cols, y, out, T); break;
            case GT_Q5_K:  k_mmvq<fnx::T_Q5_K><<<grid, 128, 0, cs>>>(w, row_bytes, rows, cols, y, out, T); break;
            case GT_Q6_K:  k_mmvq<fnx::T_Q6_K><<<grid, 128, 0, cs>>>(w, row_bytes, rows, cols, y, out, T); break;
            case GT_Q8_0:  k_mmvq<fnx::T_Q8_0><<<grid, 128, 0, cs>>>(w, row_bytes, rows, cols, y, out, T); break;
            default:       k_mmvq<fnx::T_IQ2_S><<<grid, 128, 0, cs>>>(w, row_bytes, rows, cols, y, out, T); break;
        }
    }
    void mmvq(cudaStream_t cs, const QW& w, const block_q8_1* y, float* out, int T) {
        mmvq_raw(cs, w.d, w.type, w.row_bytes, w.rows, w.cols, y, out, T);
    }

    // bytes a layer keeps on its card (weights and KV), for the split
    size_t layer_bytes(int il) const {
        const std::string p = "blk." + std::to_string(il) + ".";
        size_t b = 0;
        for (const auto& [name, t] : g->tensors()) {
            if (name.compare(0, p.size(), p) != 0) continue;
            if (name.find("_exps.") != std::string::npos) continue;   // routed experts stay in the mapping
            b += t.nbytes;
        }
        const size_t cap = cfg.is_swa_layer(il) ? static_cast<size_t>(cfg.local_attention_window + kMaxT) : static_cast<size_t>(opts.max_seq_len);
        return b + 2 * cap * static_cast<size_t>(cfg.kv_dim()) * sizeof(__half);
    }

    // the drafter's header and the bytes it will take on its card
    bool open_drafter(size_t& bytes, std::string& err) {
        dr = std::make_unique<Drafter>();
        Drafter& D = *dr;
        D.g.open(opts.draft_path);
        if (D.g.str("general.architecture") != "dflash" || !D.g.find("markov_w1.weight")) {
            err = opts.draft_path + ": not a DSpark draft (dflash with markov_w1)"; return false;
        }
        D.L = static_cast<int>(D.g.num("dflash.block_count"));
        D.H = static_cast<int>(D.g.num("dflash.embedding_length"));
        D.NH = static_cast<int>(D.g.num("dflash.attention.head_count"));
        D.NKV = static_cast<int>(D.g.num("dflash.attention.head_count_kv"));
        D.HD = static_cast<int>(D.g.num("dflash.attention.key_length"));
        D.FF = static_cast<int>(D.g.num("dflash.feed_forward_length"));
        D.eps = static_cast<float>(D.g.num("dflash.attention.layer_norm_rms_epsilon"));
        D.theta = static_cast<float>(D.g.num("dflash.rope.freq_base", 1e6));
        D.mask_id = static_cast<int>(D.g.num("tokenizer.ggml.mask_token_id", 4));
        D.R = static_cast<int>(D.g.t("markov_w1.weight").ne[0]);
        D.ctx = opts.max_seq_len;
        if (D.g.num("dflash.sample_from_anchor", 1) == 0) { err = "DSpark drafts with a bonus anchor slot are not handled"; return false; }
        if (D.H != cfg.hidden_size || D.HD != 128) { err = "drafter hidden size / head_dim do not match"; return false; }
        if (D.g.find("blk.0.ctx_mix.weight") || D.g.find("joint_proj.weight") || D.g.find("mask_embd.weight")) {
            err = "this DSpark variant (ctx_mix / rnn head / mask_embd) is not handled"; return false;
        }
        for (double id : D.g.arr("dflash.target_layers")) {
            const int tap = static_cast<int>(id) - 1;   // llama.cpp taps the input of layer id = the output of id - 1
            if (tap < 0 || tap >= cfg.num_hidden_layers) { err = "drafter target layer out of range"; return false; }
            D.taps.push_back(tap);
        }
        if (D.taps.empty()) { err = "drafter has no dflash.target_layers"; return false; }
        bytes = 0;
        for (const auto& [name, t] : D.g.tensors()) if (name != "markov_w1.weight" && name.rfind("conf_proj", 0) != 0) bytes += t.nbytes;
        bytes += 2 * static_cast<size_t>(D.L) * D.ctx * D.NKV * D.HD * 4;
        bytes += static_cast<size_t>(kMaxT) * (D.H * (D.taps.size() + 6) + 2 * D.FF + cfg.vocab_size) * 4 + (size_t(cfg.vocab_size) << 2);
        return true;
    }

    bool load_drafter(std::string& err) {
        Drafter& D = *dr;
        const int dv = devs[static_cast<size_t>(D.dev)].id;
        const int KV = D.NKV * D.HD, Q = D.NH * D.HD, NT = static_cast<int>(D.taps.size());
        if (!upload_qw(dv, D.g.t("fc.weight"), D.fc, err) || !upload_qw(dv, D.g.t("markov_w2.weight"), D.w2, err) ||
            !upload_f32(dv, D.g.t("enc.output_norm.weight"), D.enc_norm, err) ||
            !upload_f32(dv, D.g.t("output_norm.weight"), D.out_norm, err)) return false;
        D.ly.resize(static_cast<size_t>(D.L));
        for (int l = 0; l < D.L; ++l) {
            Drafter::DL& y = D.ly[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!upload_f32(dv, D.g.t(p + "attn_norm.weight"), y.attn_norm, err) || !upload_f32(dv, D.g.t(p + "attn_q_norm.weight"), y.q_norm, err) ||
                !upload_f32(dv, D.g.t(p + "attn_k_norm.weight"), y.k_norm, err) || !upload_f32(dv, D.g.t(p + "ffn_norm.weight"), y.ffn_norm, err) ||
                !upload_qw(dv, D.g.t(p + "attn_q.weight"), y.wq, err) || !upload_qw(dv, D.g.t(p + "attn_k.weight"), y.wk, err) ||
                !upload_qw(dv, D.g.t(p + "attn_v.weight"), y.wv, err) || !upload_qw(dv, D.g.t(p + "attn_output.weight"), y.wo, err) ||
                !upload_qw(dv, D.g.t(p + "ffn_gate.weight"), y.gate, err) || !upload_qw(dv, D.g.t(p + "ffn_up.weight"), y.up, err) ||
                !upload_qw(dv, D.g.t(p + "ffn_down.weight"), y.down, err)) return false;
            if (!dmalloc(dv, y.k, static_cast<size_t>(D.ctx) * KV * 4, "draft k", err) ||
                !dmalloc(dv, y.v, static_cast<size_t>(D.ctx) * KV * 4, "draft v", err)) return false;
        }
        D.w1 = &D.g.t("markov_w1.weight");
        const GgufTensor& cw = D.g.t("conf_proj.weight");
        D.conf_w.resize(static_cast<size_t>(cw.ne[0]));
        dequant_row(cw, 0, D.conf_w.data());
        D.conf_b = reinterpret_cast<const float*>(D.g.t("conf_proj.bias").data)[0];
        if (D.conf_w.size() != static_cast<size_t>(D.H + D.R)) { err = "conf_proj is not H + rank wide"; return false; }
        const size_t T = kMaxT, V = static_cast<size_t>(cfg.vocab_size);
        if (!dmalloc(dv, D.x, T * D.H * 4, "dx", err) || !dmalloc(dv, D.cur, T * D.H * 4, "dcur", err) ||
            !dmalloc(dv, D.o, T * D.H * 4, "do", err) || !dmalloc(dv, D.q, T * Q * 4, "dq", err) ||
            !dmalloc(dv, D.attn, T * Q * 4, "dattn", err) || !dmalloc(dv, D.k, T * KV * 4, "dk", err) ||
            !dmalloc(dv, D.v, T * KV * 4, "dv", err) || !dmalloc(dv, D.gt, T * D.FF * 4, "dgate", err) ||
            !dmalloc(dv, D.up, T * D.FF * 4, "dup", err) || !dmalloc(dv, D.feat, T * NT * D.H * 4, "dfeat", err) ||
            !dmalloc(dv, D.logits, T * V * 4, "dlogits", err) || !dmalloc(dv, D.bias, V * 4, "dbias", err) ||
            !dmalloc(dv, D.mk, static_cast<size_t>(D.R) * 4, "dmk", err) ||
            !dmalloc(dv, D.q8a, T * std::max({NT * D.H, Q, D.H}) / 32 * sizeof(block_q8_1), "dq8a", err) ||
            !dmalloc(dv, D.q8b, T * std::max(D.FF, D.R) / 32 * sizeof(block_q8_1), "dq8b", err)) return false;
        D.logits_h.resize(T * V);
        D.embd_h.resize(T * D.H);
        D.bias_h.resize(V);
        D.m_h.resize(static_cast<size_t>(D.R));
        D.mask_emb.resize(static_cast<size_t>(D.H));
        dequant_row(*tok_embd, D.mask_id, D.mask_emb.data());
        return true;
    }

    bool init(const ErgoGguf& gg, const ErgoConfig& c, const ErgoGgufOpts& o, std::string& err) {
        g = &gg; cfg = c; opts = o;
        const int H = cfg.hidden_size, L = cfg.num_hidden_layers, E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const int QKV = cfg.qkv_dim();
        if (cfg.head_dim != 128) { err = "head_dim must be 128 (the attention kernel's block)"; return false; }

        // the cards
        std::vector<int> ids = opts.devices;
        if (ids.empty()) {
            int n = 0;
            if (!ck(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err)) return false;
            for (int i = 0; i < n; ++i) ids.push_back(i);
        }
        if (ids.empty()) { err = "no CUDA device"; return false; }
        devs.resize(ids.size());
        std::vector<double> free_b(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            Dev& d = devs[i];
            d.id = ids[i];
            cudaDeviceProp prop{};
            if (!ck(cudaSetDevice(d.id), "cudaSetDevice", err) || !ck(cudaGetDeviceProperties(&prop, d.id), "props", err)) return false;
            if (prop.major < 6) { err = std::string(prop.name) + ": needs compute capability 6.0 or newer"; return false; }
            if (!ck(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking), "stream", err)) return false;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            free_b[i] = static_cast<double>(fb);
            st.device_name += (i ? ", " : "") + std::string(prop.name);
            st.sm = st.sm ? std::min(st.sm, prop.major * 10 + prop.minor) : prop.major * 10 + prop.minor;
        }
        tok_embd = &g->t("token_embd.weight");

        // the drafter goes on the last card, beside the LM head it shares
        if (!opts.draft_path.empty()) {
            size_t db = 0;
            if (!open_drafter(db, err)) return false;
            dr->dev = static_cast<int>(devs.size()) - 1;
            free_b.back() -= static_cast<double>(db);
        }

        // split the layers so that every card is left with the same share of its memory for the expert cache;
        // the output head goes to the last card
        const GgufTensor& outw = g->t("output.weight");
        std::vector<size_t> lb(static_cast<size_t>(L));
        double total = static_cast<double>(outw.nbytes);
        for (int il = 0; il < L; ++il) { lb[static_cast<size_t>(il)] = layer_bytes(il); total += static_cast<double>(lb[static_cast<size_t>(il)]); }
        const double all_free = std::accumulate(free_b.begin(), free_b.end(), 0.0);
        const double frac = total / all_free;   // the trunk's share of every card
        {
            size_t di = 0;
            double used = 0.0;
            for (int il = 0; il < L; ++il) {
                double need = static_cast<double>(lb[static_cast<size_t>(il)]);
                // move on when this card has its share and later cards have room for the rest
                if (di + 1 < devs.size() && used + need / 2 > frac * free_b[di]) { ++di; used = 0.0; }
                layers.emplace_back();
                layers.back().dev = static_cast<int>(di);
                used += need;
            }
        }
        for (int il = 0; il < L; ++il) {
            Dev& d = devs[static_cast<size_t>(layers[static_cast<size_t>(il)].dev)];
            if (d.last_layer < 0) d.first_layer = il;
            d.last_layer = il;
        }
        const int last = layers.back().dev;
        if (dr && dr->dev != last) { err = "the drafter needs the LM head's card"; return false; }

        // weights
        if (!upload_f32(devs[static_cast<size_t>(last)].id, g->t("output_norm.weight"), out_norm, err)) return false;
        if (!upload_qw(devs[static_cast<size_t>(last)].id, outw, output, err)) return false;
        devs[static_cast<size_t>(last)].trunk_gib += static_cast<double>(outw.nbytes) / (1u << 30);
        for (int il = 0; il < L; ++il) {
            Layer& ly = layers[static_cast<size_t>(il)];
            Dev& d = devs[static_cast<size_t>(ly.dev)];
            const int dv = d.id;
            const std::string p = "blk." + std::to_string(il) + ".";
            ly.dense = cfg.is_dense_layer(il);
            ly.swa = cfg.is_swa_layer(il);
            if (!upload_f32(dv, g->t(p + "attn_norm.weight"), ly.attn_norm, err)) return false;
            if (!upload_f32(dv, g->t(p + "post_attention_norm.weight"), ly.post_attn, err)) return false;
            if (!upload_f32(dv, g->t(p + "attn_resid_scale.weight"), ly.attn_resid, err)) return false;
            if (!upload_f32(dv, g->t(p + "attn_q_norm.weight"), ly.q_norm, err)) return false;
            if (!upload_f32(dv, g->t(p + "attn_k_norm.weight"), ly.k_norm, err)) return false;
            if (!upload_f32(dv, g->t(p + "ffn_norm.weight"), ly.ffn_norm, err)) return false;
            if (!upload_f32(dv, g->t(p + "post_ffw_norm.weight"), ly.post_ffn, err)) return false;
            if (!upload_f32(dv, g->t(p + "ffn_resid_scale.weight"), ly.ffn_resid, err)) return false;
            if (!upload_qw(dv, g->t(p + "attn_qkv.weight"), ly.qkv, err)) return false;
            if (!upload_qw(dv, g->t(p + "attn_output.weight"), ly.wo, err)) return false;
            if (ly.qkv.rows != QKV) { err = p + "attn_qkv: rows != q + 2 kv"; return false; }
            if (ly.dense) {
                if (!upload_qw(dv, g->t(p + "ffn_up.weight"), ly.up, err)) return false;
                if (!upload_qw(dv, g->t(p + "ffn_down.weight"), ly.down, err)) return false;
            } else {
                if (!upload_f32(dv, g->t(p + "ffn_gate_inp.weight"), ly.gate_inp, err)) return false;
                if (!upload_f32(dv, g->t(p + "ffn_post_exp_norm.weight"), ly.exp_norm, err)) return false;
                if (!upload_f32(dv, g->t(p + "ffn_post_shexp_norm.weight"), ly.sh_norm, err)) return false;
                if (!upload_qw(dv, g->t(p + "ffn_up_shexp.weight"), ly.up_sh, err)) return false;
                if (!upload_qw(dv, g->t(p + "ffn_down_shexp.weight"), ly.down_sh, err)) return false;
                const GgufTensor& pb = g->t(p + "exp_probs_b.bias");
                ly.probs_b.assign(reinterpret_cast<const float*>(pb.data), reinterpret_cast<const float*>(pb.data) + E);
                const GgufTensor& ue = g->t(p + "ffn_up_exps.weight");
                const GgufTensor& de = g->t(p + "ffn_down_exps.weight");
                if (ue.type != de.type) { err = p + "up/down experts differ in type"; return false; }
                if (ue.ne[0] != H || de.ne[1] != H || ue.ne[1] != de.ne[0] || ue.ne[2] != E || de.ne[2] != E) {
                    err = p + "expert tensor shapes are not [H, I, E] / [I, H, E]"; return false;
                }
                ly.exp_type = ue.type;
                ly.up_exps = ue.data; ly.down_exps = de.data;
                ly.up_row = ue.row_bytes(); ly.down_row = de.row_bytes();
                ly.up_stride = ly.up_row * static_cast<size_t>(ue.ne[1]);
                ly.down_stride = ly.down_row * static_cast<size_t>(de.ne[1]);
                exp_bytes = ly.up_stride + ly.down_stride;
            }
            // SWA ring: window + kMaxT slots, so a rejected draft's K/V never overwrite a position still in a window
            ly.cap = ly.swa ? cfg.local_attention_window + kMaxT : opts.max_seq_len;
            if (!dmalloc(dv, ly.k, static_cast<size_t>(ly.cap) * cfg.kv_dim() * sizeof(__half), "kv k", err)) return false;
            if (!dmalloc(dv, ly.v, static_cast<size_t>(ly.cap) * cfg.kv_dim() * sizeof(__half), "kv v", err)) return false;
            d.trunk_gib += static_cast<double>(lb[static_cast<size_t>(il)]) / (1u << 30);
        }
        if (dr && !load_drafter(err)) return false;

        // scratch and expert caches, per card
        const size_t T = kMaxT;
        const int I_max = std::max({cfg.first_dense_intermediate_size, cfg.moe_intermediate_size, cfg.shared_intermediate_size, H});
        for (Dev& d : devs) {
            const int dv = d.id;
            if (!dmalloc(dv, d.x, T * H * 4, "x", err) || !dmalloc(dv, d.cur, T * H * 4, "cur", err) ||
                !dmalloc(dv, d.qkv, T * QKV * 4, "qkv", err) || !dmalloc(dv, d.attn, T * cfg.q_dim() * 4, "attn", err) ||
                !dmalloc(dv, d.ffn_inp, T * H * 4, "ffn_inp", err) || !dmalloc(dv, d.ffn_out, T * H * 4, "ffn_out", err) ||
                !dmalloc(dv, d.hid, T * I_max * 4, "hid", err) || !dmalloc(dv, d.e_out, H * 4, "e_out", err) ||
                !dmalloc(dv, d.sh_out, T * H * 4, "sh_out", err) || !dmalloc(dv, d.rlog, T * E * 4, "rlog", err) ||
                !dmalloc(dv, d.q8x, T * std::max(H, cfg.q_dim()) / 32 * sizeof(block_q8_1), "q8x", err) ||
                !dmalloc(dv, d.q8h, T * I_max / 32 * sizeof(block_q8_1), "q8h", err) ||
                !dmalloc(dv, d.stage, static_cast<size_t>(K) * exp_bytes, "expert staging", err)) return false;
            if (d.id == devs[static_cast<size_t>(last)].id && !dmalloc(dv, logits, T * cfg.vocab_size * 4, "logits", err)) return false;
            size_t free_now = 0, tot = 0;
            cudaSetDevice(dv);
            cudaMemGetInfo(&free_now, &tot);
            const size_t reserve = static_cast<size_t>(opts.reserve_mib) << 20;
            size_t cache_b = free_now > reserve ? free_now - reserve : 0;
            if (opts.expert_vram_mib) cache_b = std::min(cache_b, static_cast<size_t>(opts.expert_vram_mib) << 20);
            const int moe_layers = d.last_layer - std::max(d.first_layer, cfg.num_dense_blocks) + 1;
            d.n_slots = static_cast<int>(std::min<size_t>(cache_b / std::max<size_t>(exp_bytes, 1), static_cast<size_t>(std::max(0, moe_layers)) * E));
            if (d.n_slots > 0 && !dmalloc(dv, d.slots, static_cast<size_t>(d.n_slots) * exp_bytes, "expert cache", err)) return false;
            d.slot_key.assign(static_cast<size_t>(d.n_slots), -1);
            st.cache_slots += d.n_slots;
            st.trunk_gib += d.trunk_gib;
            char buf[200];
            std::snprintf(buf, sizeof(buf), "%sGPU %d: layers %d-%d, %.2f GiB trunk + KV%s, %d expert slots", st.split.empty() ? "" : "; ",
                          d.id, d.first_layer, d.last_layer, d.trunk_gib, dr && &d == &devs[static_cast<size_t>(dr->dev)] ? " + drafter" : "", d.n_slots);
            st.split += buf;
        }
        // portable: pinned for every card, not only the one current at allocation
        if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&stage_host), static_cast<size_t>(K) * exp_bytes, cudaHostAllocPortable), "pinned staging", err) ||
            !ck(cudaHostAlloc(reinterpret_cast<void**>(&hand_off), T * H * 4, cudaHostAllocPortable), "pinned hand-off", err)) return false;
        emb_h.resize(T * H);
        rlog_h.resize(T * E);
        uses.assign(static_cast<size_t>(L) * E, 0);
        return true;
    }

    // Where experts ids[0..n) (n <= K) of layer il live on the layer's card. Hits come from the card's cache; misses are
    // read from the mapping into pinned memory (in parallel) and copied into a cache slot or, when every cached expert is
    // used more often than this one, into a staging slot. Least-used eviction, not LRU: one token touches 504 experts, so
    // an LRU smaller than that never hits.
    bool place_experts(Dev& d, int il, const int* ids, int n, const uint8_t** dev, std::string& err) {
        const Layer& ly = layers[static_cast<size_t>(il)];
        const int E = cfg.num_experts;
        struct Miss { int k; const uint8_t* up; const uint8_t* dn; uint8_t* dst; };
        std::vector<Miss> misses;
        for (int k = 0; k < n; ++k) {
            const int64_t key = static_cast<int64_t>(il) * E + ids[k];
            ++uses[static_cast<size_t>(key)];
            auto it = d.key_slot.find(key);
            if (it != d.key_slot.end()) {
                dev[k] = d.slots + static_cast<size_t>(it->second) * exp_bytes;
                ++st.hits; ++st.last_hits;
                continue;
            }
            ++st.misses; ++st.last_misses;
            int slot = -1;
            if (d.n_used < d.n_slots) {
                slot = d.n_used++;
            } else if (d.n_slots > 0) {
                // the least-used cached expert, never one of this layer (it may be in use for this step)
                uint32_t best = UINT32_MAX;
                for (int s = 0; s < d.n_slots; ++s) {
                    const int64_t sk = d.slot_key[static_cast<size_t>(s)];
                    if (sk / E == il) continue;
                    if (uses[static_cast<size_t>(sk)] < best) { best = uses[static_cast<size_t>(sk)]; slot = s; }
                }
                if (slot >= 0 && best >= uses[static_cast<size_t>(key)]) slot = -1;
                if (slot >= 0) d.key_slot.erase(d.slot_key[static_cast<size_t>(slot)]);
            }
            uint8_t* dst;
            if (slot >= 0) {
                d.slot_key[static_cast<size_t>(slot)] = key;
                d.key_slot[key] = slot;
                dst = d.slots + static_cast<size_t>(slot) * exp_bytes;
            } else {
                dst = d.stage + static_cast<size_t>(k) * exp_bytes;
                ++st.bypass;
            }
            dev[k] = dst;
            misses.push_back({k, ly.up_exps + static_cast<size_t>(ids[k]) * ly.up_stride,
                              ly.down_exps + static_cast<size_t>(ids[k]) * ly.down_stride, dst});
        }
        if (misses.empty()) return true;
        // the pinned staging may still feed copies queued for the previous chunk
        if (!ck(cudaStreamSynchronize(d.cs), "sync staging", err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        auto read = [&](const Miss& m) {
            uint8_t* h = stage_host + static_cast<size_t>(m.k) * exp_bytes;
            std::memcpy(h, m.up, ly.up_stride);
            std::memcpy(h + ly.up_stride, m.dn, ly.down_stride);
        };
        std::vector<std::thread> th;
        const size_t nt = std::min<size_t>(misses.size(), static_cast<size_t>(std::max(1, opts.io_threads)));
        for (size_t t = 0; t < nt; ++t) {
            th.emplace_back([&, t] { for (size_t i = t; i < misses.size(); i += nt) read(misses[i]); });
        }
        for (auto& t : th) t.join();
        st.last_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (const Miss& m : misses) {
            if (!ck(cudaMemcpyAsync(m.dst, stage_host + static_cast<size_t>(m.k) * exp_bytes, exp_bytes, cudaMemcpyHostToDevice, d.cs),
                    "h2d expert", err)) return false;
        }
        return true;
    }

    void dump_vec(Dev& d, const char* name, int il, const float* p, int n) {
        std::vector<float> h(static_cast<size_t>(n));
        cudaMemcpyAsync(h.data(), p, static_cast<size_t>(n) * 4, cudaMemcpyDeviceToHost, d.cs);
        cudaStreamSynchronize(d.cs);
        double sum = 0.0, sq = 0.0;
        for (float v : h) { sum += v; sq += static_cast<double>(v) * v; }
        std::printf("dump %s-%d: sum %.6f rms %.6f [%.5f %.5f %.5f %.5f]\n", name, il, sum, std::sqrt(sq / n), h[0], h[1], h[2], h[3]);
    }

    // T tokens at positions pos..pos+T-1 in one pass: each layer reads every expert the T tokens chose once
    bool forward(const int* tokens, int T, int pos, std::vector<float>& out, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        st.last_io_ms = 0.0; st.last_hits = 0; st.last_misses = 0;
        const int H = cfg.hidden_size, Q = cfg.q_dim(), KV = cfg.kv_dim(), QKV = cfg.qkv_dim(), HD = cfg.head_dim;
        const int NH = cfg.num_attention_heads, NKV = cfg.num_key_value_heads, E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const int V = cfg.vocab_size;
        const float eps = cfg.rms_norm_eps;
        if (T < 1 || T > kMaxT) { err = "batch must be 1.." + std::to_string(kMaxT) + " tokens"; return false; }
        if (pos + T > opts.max_seq_len) { err = "position past --ctx"; return false; }
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= V) { err = "token id out of range"; return false; }
            dequant_row(*tok_embd, tokens[t], emb_h.data() + static_cast<size_t>(t) * H);
        }
        const size_t NT = dr ? dr->taps.size() : 0;
        if (dr) feats_h.resize(static_cast<size_t>(T) * NT * H);
        last_T = T; last_pos = pos;

        Dev* d = &devs[static_cast<size_t>(layers.front().dev)];
        cudaSetDevice(d->id);
        if (!ck(cudaMemcpyAsync(d->x, emb_h.data(), static_cast<size_t>(T) * H * 4, cudaMemcpyHostToDevice, d->cs), "h2d emb", err)) return false;

        std::vector<int> sel(static_cast<size_t>(T) * K), uni, order(static_cast<size_t>(E));
        std::vector<float> w(static_cast<size_t>(T) * K);
        std::vector<const uint8_t*> devp(static_cast<size_t>(K));
        std::vector<char> seen(static_cast<size_t>(E));

        for (int il = 0; il < cfg.num_hidden_layers; ++il) {
            Layer& ly = layers[static_cast<size_t>(il)];
            Dev& nd = devs[static_cast<size_t>(ly.dev)];
            if (&nd != d) {
                // hand the hidden states (T x H floats) to the next card through pinned host memory. Not a peer copy: on
                // the X9SRL (Ivy Bridge-EP) two P40s report peer access, yet cudaMemcpyPeer delivered zeros.
                if (!ck(cudaMemcpyAsync(hand_off, d->x, static_cast<size_t>(T) * H * 4, cudaMemcpyDeviceToHost, d->cs), "d2h hand-off", err) ||
                    !ck(cudaStreamSynchronize(d->cs), "sync card", err)) return false;
                cudaSetDevice(nd.id);
                if (!ck(cudaMemcpyAsync(nd.x, hand_off, static_cast<size_t>(T) * H * 4, cudaMemcpyHostToDevice, nd.cs), "h2d hand-off", err)) return false;
                d = &nd;
            }
            Dev& c = *d;
            cudaStream_t cs = c.cs;
            // attention: one QKV pass for the T tokens, then each token writes its K/V and attends causally
            k_rmsnorm_rows<<<T, 256, 0, cs>>>(c.x, ly.attn_norm, c.cur, H, eps);
            quantize(cs, c.cur, c.q8x, T * H);
            mmvq(cs, ly.qkv, c.q8x, c.qkv, T);
            for (int t = 0; t < T; ++t) {
                const int p = pos + t;
                float *qp = c.qkv + static_cast<size_t>(t) * QKV, *kp = qp + Q, *vp = qp + Q + KV;
                cuda::k_head_rmsnorm_rope_f32<<<NH, 128, 0, cs>>>(qp, ly.q_norm, HD, p, cfg.rope_theta, eps, ly.swa ? 1 : 0);
                cuda::k_head_rmsnorm_rope_f32<<<NKV, 128, 0, cs>>>(kp, ly.k_norm, HD, p, cfg.rope_theta, eps, ly.swa ? 1 : 0);
                const int slot = ly.swa ? p % ly.cap : p;
                cuda::k_kv_write_fp16<<<(KV + 255) / 256, 256, 0, cs>>>(kp, vp, ly.k + static_cast<size_t>(slot) * KV,
                                                                         ly.v + static_cast<size_t>(slot) * KV, KV);
                const int start = ly.swa ? std::max(0, p - cfg.local_attention_window + 1) : 0;
                cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, cs>>>(qp, ly.k, ly.v, nullptr, nullptr, c.attn + static_cast<size_t>(t) * Q, NKV,
                                                                cfg.num_kv_groups(), HD, start, p - start + 1, ly.cap, ly.swa ? 1 : 0, 0);
            }
            quantize(cs, c.attn, c.q8x, T * Q);
            mmvq(cs, ly.wo, c.q8x, c.cur, T);
            for (int t = 0; t < T; ++t) {
                const size_t o = static_cast<size_t>(t) * H;
                cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(c.cur + o, ly.post_attn, c.x + o, ly.attn_resid, c.ffn_inp + o, H, eps);
            }

            // feed-forward
            k_rmsnorm_rows<<<T, 256, 0, cs>>>(c.ffn_inp, ly.ffn_norm, c.cur, H, eps);
            quantize(cs, c.cur, c.q8x, T * H);
            if (ly.dense) {
                const int I = ly.up.rows;
                mmvq(cs, ly.up, c.q8x, c.hid, T);
                cuda::k_relu2_inplace_f32<<<(T * I + 255) / 256, 256, 0, cs>>>(c.hid, T * I);
                quantize(cs, c.hid, c.q8h, T * I);
                mmvq(cs, ly.down, c.q8h, c.ffn_out, T);
            } else {
                // router per token: sigmoid scores, bias for the choice only, the chosen scores renormalised x scale
                for (int t = 0; t < T; ++t) {
                    k_gemv_f32<<<(E + 3) / 4, 128, 0, cs>>>(ly.gate_inp, c.cur + static_cast<size_t>(t) * H, c.rlog + static_cast<size_t>(t) * E, E, H);
                }
                if (!ck(cudaMemcpyAsync(rlog_h.data(), c.rlog, static_cast<size_t>(T) * E * 4, cudaMemcpyDeviceToHost, cs), "d2h router", err)) return false;
                if (!ck(cudaStreamSynchronize(cs), "sync router", err)) return false;
                uni.clear();
                std::fill(seen.begin(), seen.end(), 0);
                for (int t = 0; t < T; ++t) {
                    float* r = rlog_h.data() + static_cast<size_t>(t) * E;
                    for (int e = 0; e < E; ++e) r[e] = 1.0f / (1.0f + std::exp(-r[e]));
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                        return r[a] + ly.probs_b[static_cast<size_t>(a)] > r[b] + ly.probs_b[static_cast<size_t>(b)];
                    });
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const int e = order[static_cast<size_t>(k)];
                        sel[static_cast<size_t>(t) * K + k] = e;
                        w[static_cast<size_t>(t) * K + k] = r[e];
                        sum += r[e];
                        if (!seen[static_cast<size_t>(e)]) { seen[static_cast<size_t>(e)] = 1; uni.push_back(e); }
                    }
                    for (int k = 0; k < K; ++k) w[static_cast<size_t>(t) * K + k] *= cfg.moe_routed_scaling_factor / sum;
                }
                if (dump) {
                    std::printf("dump route-%d:", il);
                    for (int k = 0; k < K; ++k) std::printf(" %d(%.4f)", sel[static_cast<size_t>(k)], w[static_cast<size_t>(k)]);
                    std::printf("\n");
                }

                // shared expert (RMS-normed) for the T tokens, then the routed experts on top
                const int Ish = ly.up_sh.rows, I = cfg.moe_intermediate_size;
                mmvq(cs, ly.up_sh, c.q8x, c.hid, T);
                cuda::k_relu2_inplace_f32<<<(T * Ish + 255) / 256, 256, 0, cs>>>(c.hid, T * Ish);
                quantize(cs, c.hid, c.q8h, T * Ish);
                mmvq(cs, ly.down_sh, c.q8h, c.sh_out, T);
                if (!ck(cudaMemsetAsync(c.ffn_out, 0, static_cast<size_t>(T) * H * 4, cs), "zero ffn_out", err)) return false;
                for (int t = 0; t < T; ++t) {
                    const size_t o = static_cast<size_t>(t) * H;
                    cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.sh_out + o, ly.sh_norm, c.ffn_out + o, H, eps, 1.0f, 1);
                }
                // the union of the chosen experts, K at a time (the staging holds K)
                for (size_t b = 0; b < uni.size(); b += static_cast<size_t>(K)) {
                    const int n = static_cast<int>(std::min(uni.size() - b, static_cast<size_t>(K)));
                    if (!place_experts(c, il, uni.data() + b, n, devp.data(), err)) return false;
                    for (int j = 0; j < n; ++j) {
                        const int e = uni[b + static_cast<size_t>(j)];
                        const uint8_t* ep = devp[static_cast<size_t>(j)];
                        for (int t = 0; t < T; ++t) {
                            for (int k = 0; k < K; ++k) {
                                if (sel[static_cast<size_t>(t) * K + k] != e) continue;
                                mmvq_raw(cs, ep, ly.exp_type, ly.up_row, I, H, c.q8x + static_cast<size_t>(t) * (H / 32), c.hid, 1);
                                cuda::k_relu2_inplace_f32<<<(I + 255) / 256, 256, 0, cs>>>(c.hid, I);
                                quantize(cs, c.hid, c.q8h, I);
                                mmvq_raw(cs, ep + ly.up_stride, ly.exp_type, ly.down_row, H, I, c.q8h, c.e_out, 1);
                                cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.e_out, ly.exp_norm + static_cast<size_t>(e) * H,
                                                                                 c.ffn_out + static_cast<size_t>(t) * H, H, eps,
                                                                                 w[static_cast<size_t>(t) * K + k], 1);
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                const size_t o = static_cast<size_t>(t) * H;
                cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(c.ffn_out + o, ly.post_ffn, c.ffn_inp + o, ly.ffn_resid, c.x + o, H, eps);
            }
            if (dr) {   // the drafter's features: this layer's output, for the taps
                for (size_t k = 0; k < NT; ++k) {
                    if (dr->taps[k] != il) continue;
                    if (!ck(cudaMemcpy2DAsync(feats_h.data() + k * H, NT * H * 4, c.x, static_cast<size_t>(H) * 4, static_cast<size_t>(H) * 4,
                                              static_cast<size_t>(T), cudaMemcpyDeviceToHost, cs), "d2h features", err)) return false;
                }
            }
            if (dump) {   // STRATA_ERGO_DUMP=1: compare with llama-eval-callback's "l_out-N" (the first token)
                dump_vec(c, "ffn_inp", il, c.ffn_inp, H);
                dump_vec(c, "ffn_out", il, c.ffn_out, H);
                dump_vec(c, "l_out", il, c.x, H);
            }
        }

        Dev& c = *d;
        k_rmsnorm_rows<<<T, 256, 0, c.cs>>>(c.x, out_norm, c.cur, H, eps);
        quantize(c.cs, c.cur, c.q8x, T * H);
        mmvq(c.cs, output, c.q8x, logits, T);
        out.resize(static_cast<size_t>(T) * V);
        if (!ck(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, c.cs), "d2h logits", err)) return false;
        if (!ck(cudaStreamSynchronize(c.cs), "sync forward", err)) return false;
        if (!ck(cudaGetLastError(), "kernels", err)) return false;
        st.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // the first n tokens of the last forward are committed: inject their features as the drafter's context K/V
    bool inject(int n, std::string& err) {
        if (!dr) return true;
        Drafter& D = *dr;
        if (n < 1 || n > last_T) { err = "inject: bad count"; return false; }
        Dev& c = devs[static_cast<size_t>(D.dev)];
        cudaSetDevice(c.id);
        cudaStream_t cs = c.cs;
        const int NT = static_cast<int>(D.taps.size()), KV = D.NKV * D.HD;
        if (!ck(cudaMemcpyAsync(D.feat, feats_h.data(), static_cast<size_t>(n) * NT * D.H * 4, cudaMemcpyHostToDevice, cs), "h2d feat", err)) return false;
        quantize(cs, D.feat, D.q8a, n * NT * D.H);
        mmvq(cs, D.fc, D.q8a, D.o, n);
        k_rmsnorm_rows<<<n, 256, 0, cs>>>(D.o, D.enc_norm, D.cur, D.H, D.eps);
        quantize(cs, D.cur, D.q8a, n * D.H);
        for (Drafter::DL& y : D.ly) {
            mmvq(cs, y.wk, D.q8a, D.k, n);
            mmvq(cs, y.wv, D.q8a, D.v, n);
            k_head_norm_rope_neox<<<dim3(D.NKV, n), 128, 0, cs>>>(D.k, KV, y.k_norm, D.HD, last_pos, D.theta, D.eps);
            cudaMemcpyAsync(y.k + static_cast<size_t>(last_pos) * KV, D.k, static_cast<size_t>(n) * KV * 4, cudaMemcpyDeviceToDevice, cs);
            cudaMemcpyAsync(y.v + static_cast<size_t>(last_pos) * KV, D.v, static_cast<size_t>(n) * KV * 4, cudaMemcpyDeviceToDevice, cs);
        }
        return ck(cudaGetLastError(), "inject kernels", err);
    }

    // up to n_max draft tokens after id_last (at pos, not yet in the target), stopping where the confidence head falls
    // below p_min
    bool draft(int id_last, int pos, int n_max, float p_min, std::vector<int>& out, std::string& err) {
        out.clear();
        if (!dr) return true;
        Drafter& D = *dr;
        const int T = std::min({n_max, kMaxT, D.ctx - pos});
        if (T < 1) return true;
        Dev& c = devs[static_cast<size_t>(D.dev)];
        cudaSetDevice(c.id);
        cudaStream_t cs = c.cs;
        const int KV = D.NKV * D.HD, Q = D.NH * D.HD, V = cfg.vocab_size;
        // block [id_last, mask, ...]
        dequant_row(*tok_embd, id_last, emb_h.data());
        for (int t = 1; t < T; ++t) std::copy(D.mask_emb.begin(), D.mask_emb.end(), emb_h.begin() + static_cast<std::ptrdiff_t>(t) * D.H);
        if (!ck(cudaMemcpyAsync(D.x, emb_h.data(), static_cast<size_t>(T) * D.H * 4, cudaMemcpyHostToDevice, cs), "h2d block", err)) return false;
        for (Drafter::DL& y : D.ly) {
            k_rmsnorm_rows<<<T, 256, 0, cs>>>(D.x, y.attn_norm, D.cur, D.H, D.eps);
            quantize(cs, D.cur, D.q8a, T * D.H);
            mmvq(cs, y.wq, D.q8a, D.q, T);
            mmvq(cs, y.wk, D.q8a, D.k, T);
            mmvq(cs, y.wv, D.q8a, D.v, T);
            k_head_norm_rope_neox<<<dim3(D.NH, T), 128, 0, cs>>>(D.q, Q, y.q_norm, D.HD, pos, D.theta, D.eps);
            k_head_norm_rope_neox<<<dim3(D.NKV, T), 128, 0, cs>>>(D.k, KV, y.k_norm, D.HD, pos, D.theta, D.eps);
            // the block's K/V sit at its positions until the target's features replace them
            cudaMemcpyAsync(y.k + static_cast<size_t>(pos) * KV, D.k, static_cast<size_t>(T) * KV * 4, cudaMemcpyDeviceToDevice, cs);
            cudaMemcpyAsync(y.v + static_cast<size_t>(pos) * KV, D.v, static_cast<size_t>(T) * KV * 4, cudaMemcpyDeviceToDevice, cs);
            k_attn_f32<<<dim3(D.NH, T), 128, 0, cs>>>(D.q, y.k, y.v, D.attn, D.NH, D.NH / D.NKV, D.HD, KV, pos + T);
            quantize(cs, D.attn, D.q8a, T * Q);
            mmvq(cs, y.wo, D.q8a, D.o, T);
            k_add_f32<<<(T * D.H + 255) / 256, 256, 0, cs>>>(D.x, D.o, T * D.H);
            k_rmsnorm_rows<<<T, 256, 0, cs>>>(D.x, y.ffn_norm, D.cur, D.H, D.eps);
            quantize(cs, D.cur, D.q8a, T * D.H);
            mmvq(cs, y.gate, D.q8a, D.gt, T);
            mmvq(cs, y.up, D.q8a, D.up, T);
            k_silu_mul_f32<<<(T * D.FF + 255) / 256, 256, 0, cs>>>(D.gt, D.up, T * D.FF);
            quantize(cs, D.gt, D.q8b, T * D.FF);
            mmvq(cs, y.down, D.q8b, D.o, T);
            k_add_f32<<<(T * D.H + 255) / 256, 256, 0, cs>>>(D.x, D.o, T * D.H);
        }
        k_rmsnorm_rows<<<T, 256, 0, cs>>>(D.x, D.out_norm, D.cur, D.H, D.eps);
        if (!ck(cudaMemcpyAsync(D.embd_h.data(), D.cur, static_cast<size_t>(T) * D.H * 4, cudaMemcpyDeviceToHost, cs), "d2h draft embd", err)) return false;
        quantize(cs, D.cur, D.q8a, T * D.H);
        mmvq(cs, output, D.q8a, D.logits, T);
        if (!ck(cudaMemcpyAsync(D.logits_h.data(), D.logits, static_cast<size_t>(T) * V * 4, cudaMemcpyDeviceToHost, cs), "d2h draft logits", err) ||
            !ck(cudaStreamSynchronize(cs), "sync draft", err)) return false;
        // Markov head, greedy: slot i's logits + w2 . w1[previous token]; the confidence head reads [hidden_i, w1[prev]]
        int prev = id_last;
        for (int i = 0; i < T; ++i) {
            dequant_row(*D.w1, prev, D.m_h.data());
            if (p_min > 0.0f) {
                double z = D.conf_b;
                const float* h = D.embd_h.data() + static_cast<size_t>(i) * D.H;
                for (int j = 0; j < D.H; ++j) z += static_cast<double>(D.conf_w[static_cast<size_t>(j)]) * h[j];
                for (int j = 0; j < D.R; ++j) z += static_cast<double>(D.conf_w[static_cast<size_t>(D.H + j)]) * D.m_h[static_cast<size_t>(j)];
                if (1.0 / (1.0 + std::exp(-z)) < p_min) break;
            }
            if (!ck(cudaMemcpyAsync(D.mk, D.m_h.data(), static_cast<size_t>(D.R) * 4, cudaMemcpyHostToDevice, cs), "h2d markov", err)) return false;
            quantize(cs, D.mk, D.q8b, D.R);
            mmvq(cs, D.w2, D.q8b, D.bias, 1);
            if (!ck(cudaMemcpyAsync(D.bias_h.data(), D.bias, static_cast<size_t>(V) * 4, cudaMemcpyDeviceToHost, cs), "d2h markov", err) ||
                !ck(cudaStreamSynchronize(cs), "sync markov", err)) return false;
            const float* base = D.logits_h.data() + static_cast<size_t>(i) * V;
            int best = 0;
            float bv = -INFINITY;
            for (int v = 0; v < V; ++v) {
                const float s = base[v] + D.bias_h[static_cast<size_t>(v)];
                if (s > bv) { bv = s; best = v; }
            }
            out.push_back(best);
            prev = best;
        }
        return ck(cudaGetLastError(), "draft kernels", err);
    }

    ~Impl() {
        for (Dev& d : devs) if (d.cs) { cudaSetDevice(d.id); cudaStreamSynchronize(d.cs); }
        for (auto& [dv, p] : allocs) { cudaSetDevice(dv); cudaFree(p); }
        if (stage_host) cudaFreeHost(stage_host);
        if (hand_off) cudaFreeHost(hand_off);
        for (Dev& d : devs) if (d.cs) { cudaSetDevice(d.id); cudaStreamDestroy(d.cs); }
    }
};

ErgoGgufCudaEngine::ErgoGgufCudaEngine() : impl_(std::make_unique<Impl>()) {}
ErgoGgufCudaEngine::~ErgoGgufCudaEngine() = default;
bool ErgoGgufCudaEngine::init(const ErgoGguf& g, const ErgoConfig& cfg, const ErgoGgufOpts& opts, std::string& err) {
    try { return impl_->init(g, cfg, opts, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
bool ErgoGgufCudaEngine::forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err) {
    try { return impl_->forward(&token_id, 1, pos, logits, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
bool ErgoGgufCudaEngine::forward_batch(const int* tokens, int n, int pos, std::vector<float>& logits, std::string& err) {
    try { return impl_->forward(tokens, n, pos, logits, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
bool ErgoGgufCudaEngine::has_drafter() const { return impl_->dr != nullptr; }
bool ErgoGgufCudaEngine::draft_commit(int n, std::string& err) {
    try { return impl_->inject(n, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
bool ErgoGgufCudaEngine::draft(int id_last, int pos, int n_max, float p_min, std::vector<int>& out, std::string& err) {
    try { return impl_->draft(id_last, pos, n_max, p_min, out, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
ErgoGgufStats ErgoGgufCudaEngine::stats() const { return impl_->st; }

}  // namespace strata::ergo
