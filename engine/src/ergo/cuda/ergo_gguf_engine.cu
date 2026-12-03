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

// y[row] = W[row] . x, a warp per row, 4 rows per block (ggml mul_mat_vec_q with one column)
template <GgmlType type>
__global__ void __launch_bounds__(128) k_mmvq(const uint8_t* __restrict__ w, size_t row_bytes, int nrows, int ncols,
                                              const block_q8_1* __restrict__ y, float* __restrict__ out) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(32 % per_block == 0, "a warp must cover whole weight blocks");
    constexpr int bpi = 32 / per_block;
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int bpr = ncols / qk;
    float s = 0.0f;
    for (int kbx = lane / per_block; kbx < bpr; kbx += bpi) {
        s += vdot<type>(wr, y + kbx * (qk / QK8_1), kbx, vdr * (lane % per_block));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) out[row] = s;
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


struct QW {   // a quantized weight matrix on one card: rows x cols
    const uint8_t* d = nullptr;
    uint32_t type = 0;
    int rows = 0, cols = 0;
    size_t row_bytes = 0;
};

// One GPU: its stream, scratch, and its own expert cache for the layers it holds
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
    float* logits = nullptr;                          // on the last card
    std::vector<float> emb_h, rlog_h;
    size_t exp_bytes = 0;
    uint8_t* stage_host = nullptr;                    // pinned, K experts
    float* hand_off = nullptr;                        // pinned, H floats: the hidden state between cards
    std::vector<uint32_t> uses;                       // per (layer, expert): times selected
    ErgoGgufStats st;
    bool dump = std::getenv("STRATA_ERGO_DUMP") != nullptr;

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

    void quantize(Dev& d, const float* x_, block_q8_1* q, int n) {
        k_quantize_q8_1<<<(n / 32 + 7) / 8, 256, 0, d.cs>>>(x_, q, n);
    }
    void mmvq_raw(Dev& d, const uint8_t* w, uint32_t type, size_t row_bytes, int rows, int cols, const block_q8_1* y, float* out) {
        const dim3 grid((rows + 3) / 4);
        switch (type) {
            case GT_Q4_K:  k_mmvq<fnx::T_Q4_K><<<grid, 128, 0, d.cs>>>(w, row_bytes, rows, cols, y, out); break;
            case GT_Q5_K:  k_mmvq<fnx::T_Q5_K><<<grid, 128, 0, d.cs>>>(w, row_bytes, rows, cols, y, out); break;
            case GT_Q6_K:  k_mmvq<fnx::T_Q6_K><<<grid, 128, 0, d.cs>>>(w, row_bytes, rows, cols, y, out); break;
            case GT_Q8_0:  k_mmvq<fnx::T_Q8_0><<<grid, 128, 0, d.cs>>>(w, row_bytes, rows, cols, y, out); break;
            default:       k_mmvq<fnx::T_IQ2_S><<<grid, 128, 0, d.cs>>>(w, row_bytes, rows, cols, y, out); break;
        }
    }
    void mmvq(Dev& d, const QW& w, const block_q8_1* y, float* out) { mmvq_raw(d, w.d, w.type, w.row_bytes, w.rows, w.cols, y, out); }

    // bytes a layer keeps on its card (weights and KV), for the split
    size_t layer_bytes(int il) const {
        const std::string p = "blk." + std::to_string(il) + ".";
        size_t b = 0;
        for (const auto& [name, t] : g->tensors()) {
            if (name.compare(0, p.size(), p) != 0) continue;
            if (name.find("_exps.") != std::string::npos) continue;   // routed experts stay in the mapping
            b += t.nbytes;
        }
        const size_t cap = cfg.is_swa_layer(il) ? static_cast<size_t>(cfg.local_attention_window) : static_cast<size_t>(opts.max_seq_len);
        return b + 2 * cap * static_cast<size_t>(cfg.kv_dim()) * sizeof(__half);
    }

    bool init(const ErgoGguf& gg, const ErgoConfig& c, const ErgoGgufOpts& o, std::string& err) {
        g = &gg; cfg = c; opts = o;
        const int H = cfg.hidden_size, L = cfg.num_hidden_layers, E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const int KV = cfg.kv_dim(), QKV = cfg.qkv_dim();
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

        // split the layers so that every card is left with the same share of its memory for the expert cache;
        // the output head goes to the last card
        tok_embd = &g->t("token_embd.weight");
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

        // weights
        const int last = layers.back().dev;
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
            ly.cap = ly.swa ? cfg.local_attention_window : opts.max_seq_len;
            if (!dmalloc(dv, ly.k, static_cast<size_t>(ly.cap) * KV * sizeof(__half), "kv k", err)) return false;
            if (!dmalloc(dv, ly.v, static_cast<size_t>(ly.cap) * KV * sizeof(__half), "kv v", err)) return false;
            d.trunk_gib += static_cast<double>(lb[static_cast<size_t>(il)]) / (1u << 30);
        }

        // scratch and expert caches, per card
        const int I_max = std::max({cfg.first_dense_intermediate_size, cfg.moe_intermediate_size, cfg.shared_intermediate_size, H});
        for (Dev& d : devs) {
            const int dv = d.id;
            if (!dmalloc(dv, d.x, H * 4, "x", err) || !dmalloc(dv, d.cur, H * 4, "cur", err) || !dmalloc(dv, d.qkv, QKV * 4, "qkv", err) ||
                !dmalloc(dv, d.attn, cfg.q_dim() * 4, "attn", err) || !dmalloc(dv, d.ffn_inp, H * 4, "ffn_inp", err) ||
                !dmalloc(dv, d.ffn_out, H * 4, "ffn_out", err) || !dmalloc(dv, d.hid, static_cast<size_t>(I_max) * 4, "hid", err) ||
                !dmalloc(dv, d.e_out, H * 4, "e_out", err) || !dmalloc(dv, d.sh_out, H * 4, "sh_out", err) ||
                !dmalloc(dv, d.rlog, E * 4, "rlog", err) ||
                !dmalloc(dv, d.q8x, static_cast<size_t>(std::max(H, cfg.q_dim())) / 32 * sizeof(block_q8_1), "q8x", err) ||
                !dmalloc(dv, d.q8h, static_cast<size_t>(I_max) / 32 * sizeof(block_q8_1), "q8h", err) ||
                !dmalloc(dv, d.stage, static_cast<size_t>(K) * exp_bytes, "expert staging", err)) return false;
            if (d.id == devs[static_cast<size_t>(last)].id && !dmalloc(dv, logits, static_cast<size_t>(cfg.vocab_size) * 4, "logits", err)) return false;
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
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%sGPU %d: layers %d-%d, %.2f GiB trunk + KV, %d expert slots", st.split.empty() ? "" : "; ",
                          d.id, d.first_layer, d.last_layer, d.trunk_gib, d.n_slots);
            st.split += buf;
        }
        // portable: pinned for every card, not only the one current at allocation
        if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&stage_host), static_cast<size_t>(K) * exp_bytes, cudaHostAllocPortable), "pinned staging", err) ||
            !ck(cudaHostAlloc(reinterpret_cast<void**>(&hand_off), static_cast<size_t>(H) * 4, cudaHostAllocPortable), "pinned hand-off", err)) return false;
        emb_h.resize(static_cast<size_t>(H));
        rlog_h.resize(static_cast<size_t>(E));
        uses.assign(static_cast<size_t>(L) * E, 0);
        return true;
    }

    // Where expert (il, e) lives on the layer's card for this token. Hits come from the card's cache; misses are read from
    // the mapping into pinned memory (in parallel) and copied into a cache slot or, when every cached expert is used more
    // often than this one, into a staging slot. Least-used eviction, not LRU: one token touches 504 experts, so an LRU
    // smaller than that never hits.
    bool place_experts(Dev& d, int il, const int* ids, int K, const uint8_t** dev, std::string& err) {
        const Layer& ly = layers[static_cast<size_t>(il)];
        const int E = cfg.num_experts;
        struct Miss { int k; const uint8_t* up; const uint8_t* dn; uint8_t* dst; };
        std::vector<Miss> misses;
        for (int k = 0; k < K; ++k) {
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
                // the least-used cached expert, never one of this layer (it may be in use for this token)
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

    bool forward(int token, int pos, std::vector<float>& out, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        st.last_io_ms = 0.0; st.last_hits = 0; st.last_misses = 0;
        const int H = cfg.hidden_size, Q = cfg.q_dim(), KV = cfg.kv_dim(), HD = cfg.head_dim;
        const int NH = cfg.num_attention_heads, NKV = cfg.num_key_value_heads, E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const float eps = cfg.rms_norm_eps;
        if (token < 0 || token >= cfg.vocab_size) { err = "token id out of range"; return false; }
        if (pos >= opts.max_seq_len) { err = "position past --ctx"; return false; }

        dequant_row(*tok_embd, token, emb_h.data());
        Dev* d = &devs[static_cast<size_t>(layers.front().dev)];
        cudaSetDevice(d->id);
        if (!ck(cudaMemcpyAsync(d->x, emb_h.data(), H * 4, cudaMemcpyHostToDevice, d->cs), "h2d emb", err)) return false;

        std::vector<int> ids(static_cast<size_t>(K));
        std::vector<float> w(static_cast<size_t>(K));
        std::vector<const uint8_t*> dev(static_cast<size_t>(K));
        std::vector<int> order(static_cast<size_t>(E));

        for (int il = 0; il < cfg.num_hidden_layers; ++il) {
            Layer& ly = layers[static_cast<size_t>(il)];
            Dev& nd = devs[static_cast<size_t>(ly.dev)];
            if (&nd != d) {
                // hand the hidden state (H floats) to the next card through pinned host memory. Not a peer copy: on the
                // X9SRL (Ivy Bridge-EP) two P40s report peer access, yet cudaMemcpyPeer delivered zeros.
                if (!ck(cudaMemcpyAsync(hand_off, d->x, H * 4, cudaMemcpyDeviceToHost, d->cs), "d2h hand-off", err) ||
                    !ck(cudaStreamSynchronize(d->cs), "sync card", err)) return false;
                cudaSetDevice(nd.id);
                if (!ck(cudaMemcpyAsync(nd.x, hand_off, H * 4, cudaMemcpyHostToDevice, nd.cs), "h2d hand-off", err)) return false;
                d = &nd;
            }
            Dev& c = *d;
            cudaStream_t cs = c.cs;
            // attention
            cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.x, ly.attn_norm, c.cur, H, eps);
            quantize(c, c.cur, c.q8x, H);
            mmvq(c, ly.qkv, c.q8x, c.qkv);
            float *qp = c.qkv, *kp = c.qkv + Q, *vp = c.qkv + Q + KV;
            cuda::k_head_rmsnorm_rope_f32<<<NH, 128, 0, cs>>>(qp, ly.q_norm, HD, pos, cfg.rope_theta, eps, ly.swa ? 1 : 0);
            cuda::k_head_rmsnorm_rope_f32<<<NKV, 128, 0, cs>>>(kp, ly.k_norm, HD, pos, cfg.rope_theta, eps, ly.swa ? 1 : 0);
            const int slot = ly.swa ? pos % ly.cap : pos;
            cuda::k_kv_write_fp16<<<(KV + 255) / 256, 256, 0, cs>>>(kp, vp, ly.k + static_cast<size_t>(slot) * KV,
                                                                     ly.v + static_cast<size_t>(slot) * KV, KV);
            const int start = ly.swa ? std::max(0, pos - cfg.local_attention_window + 1) : 0;
            cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, cs>>>(qp, ly.k, ly.v, nullptr, nullptr, c.attn, NKV, cfg.num_kv_groups(), HD,
                                                            start, pos - start + 1, ly.cap, ly.swa ? 1 : 0, 0);
            quantize(c, c.attn, c.q8x, Q);
            mmvq(c, ly.wo, c.q8x, c.cur);
            cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(c.cur, ly.post_attn, c.x, ly.attn_resid, c.ffn_inp, H, eps);

            // feed-forward
            cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.ffn_inp, ly.ffn_norm, c.cur, H, eps);
            quantize(c, c.cur, c.q8x, H);
            if (ly.dense) {
                mmvq(c, ly.up, c.q8x, c.hid);
                cuda::k_relu2_inplace_f32<<<(ly.up.rows + 255) / 256, 256, 0, cs>>>(c.hid, ly.up.rows);
                quantize(c, c.hid, c.q8h, ly.up.rows);
                mmvq(c, ly.down, c.q8h, c.ffn_out);
            } else {
                // router: sigmoid scores, bias for the choice only, the chosen scores renormalised x scale
                k_gemv_f32<<<(E + 3) / 4, 128, 0, cs>>>(ly.gate_inp, c.cur, c.rlog, E, H);
                if (!ck(cudaMemcpyAsync(rlog_h.data(), c.rlog, E * 4, cudaMemcpyDeviceToHost, cs), "d2h router", err)) return false;
                if (!ck(cudaStreamSynchronize(cs), "sync router", err)) return false;
                for (int e = 0; e < E; ++e) rlog_h[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-rlog_h[static_cast<size_t>(e)]));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                    return rlog_h[static_cast<size_t>(a)] + ly.probs_b[static_cast<size_t>(a)] >
                           rlog_h[static_cast<size_t>(b)] + ly.probs_b[static_cast<size_t>(b)];
                });
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    ids[static_cast<size_t>(k)] = order[static_cast<size_t>(k)];
                    w[static_cast<size_t>(k)] = rlog_h[static_cast<size_t>(ids[static_cast<size_t>(k)])];
                    sum += w[static_cast<size_t>(k)];
                }
                for (int k = 0; k < K; ++k) w[static_cast<size_t>(k)] *= cfg.moe_routed_scaling_factor / sum;
                if (dump) {
                    std::printf("dump route-%d:", il);
                    for (int k = 0; k < K; ++k) std::printf(" %d(%.4f)", ids[static_cast<size_t>(k)], w[static_cast<size_t>(k)]);
                    std::printf("\n");
                }

                if (!place_experts(c, il, ids.data(), K, dev.data(), err)) return false;

                // shared expert (RMS-normed), then the routed experts on top
                mmvq(c, ly.up_sh, c.q8x, c.hid);
                cuda::k_relu2_inplace_f32<<<(ly.up_sh.rows + 255) / 256, 256, 0, cs>>>(c.hid, ly.up_sh.rows);
                quantize(c, c.hid, c.q8h, ly.up_sh.rows);
                mmvq(c, ly.down_sh, c.q8h, c.sh_out);
                if (!ck(cudaMemsetAsync(c.ffn_out, 0, H * 4, cs), "zero ffn_out", err)) return false;
                cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.sh_out, ly.sh_norm, c.ffn_out, H, eps, 1.0f, 1);
                const int I = cfg.moe_intermediate_size;
                for (int k = 0; k < K; ++k) {
                    const uint8_t* ep = dev[static_cast<size_t>(k)];
                    mmvq_raw(c, ep, ly.exp_type, ly.up_row, I, H, c.q8x, c.hid);
                    cuda::k_relu2_inplace_f32<<<(I + 255) / 256, 256, 0, cs>>>(c.hid, I);
                    quantize(c, c.hid, c.q8h, I);
                    mmvq_raw(c, ep + ly.up_stride, ly.exp_type, ly.down_row, H, I, c.q8h, c.e_out);
                    cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.e_out, ly.exp_norm + static_cast<size_t>(ids[static_cast<size_t>(k)]) * H,
                                                                     c.ffn_out, H, eps, w[static_cast<size_t>(k)], 1);
                }
            }
            cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(c.ffn_out, ly.post_ffn, c.ffn_inp, ly.ffn_resid, c.x, H, eps);
            if (dump) {   // STRATA_ERGO_DUMP=1: compare with llama-eval-callback's "l_out-N"
                dump_vec(c, "ffn_inp", il, c.ffn_inp, H);
                dump_vec(c, "ffn_out", il, c.ffn_out, H);
                dump_vec(c, "l_out", il, c.x, H);
            }
        }

        Dev& c = *d;
        cuda::k_rmsnorm_f32<<<1, 256, 0, c.cs>>>(c.x, out_norm, c.cur, H, eps);
        quantize(c, c.cur, c.q8x, H);
        mmvq(c, output, c.q8x, logits);
        out.resize(static_cast<size_t>(cfg.vocab_size));
        if (!ck(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, c.cs), "d2h logits", err)) return false;
        if (!ck(cudaStreamSynchronize(c.cs), "sync forward", err)) return false;
        if (!ck(cudaGetLastError(), "kernels", err)) return false;
        st.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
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
    try { return impl_->forward(token_id, pos, logits, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
ErgoGgufStats ErgoGgufCudaEngine::stats() const { return impl_->st; }

}  // namespace strata::ergo
