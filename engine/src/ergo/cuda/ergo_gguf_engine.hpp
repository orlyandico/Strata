// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_gguf_engine.hpp - CUDA engine for Ergo GGUFs (llama.cpp's `ergo` tensors, e.g. Firworks IQ2_S).
//
// The trunk (attention, shared experts, router, norms, dense layer 0, output head: ~13 GB at Q4_K / Q6_K) stays on the card;
// the routed experts are read from the mapped GGUF (the page cache is the RAM tier) into a VRAM expert cache. Quantized
// matrix x vector products use llama.cpp's vec_dot_*_q8_1 (engine/src/split/src/qdot.cuh), which run on sm_60 and newer:
// Pascal included (dp4a on sm_61, emulated on sm_60). With several cards the layers are split so that each card keeps the
// same share of its memory free for its own expert cache; only the hidden state (H floats) crosses between cards per token.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../ergo_config.hpp"
#include "../ergo_gguf.hpp"

namespace strata::ergo {

struct ErgoGgufOpts {
    std::vector<int> devices;            // CUDA devices to split the layers over (empty: every visible card)
    int      max_seq_len     = 4096;     // global-layer KV capacity
    uint64_t expert_vram_mib = 0;        // per card; 0: all VRAM left after the trunk, KV and scratch (minus reserve_mib)
    uint64_t reserve_mib     = 768;      // per card
    int      io_threads      = 8;        // parallel expert reads from the mapping
    std::string draft_path;              // DSpark drafter GGUF (Ergo-dspark, llama.cpp arch "dflash"); empty: none
};

struct ErgoGgufStats {
    std::string device_name;
    std::string split;                   // which layers each card holds
    int      sm = 0;
    double   trunk_gib = 0.0;
    int      cache_slots = 0;
    uint64_t hits = 0, misses = 0, bypass = 0;   // bypass: a miss computed from the staging slot, not cached
    double   last_ms = 0.0, last_io_ms = 0.0;
    uint64_t last_hits = 0, last_misses = 0;
};

class ErgoGgufCudaEngine {
public:
    ErgoGgufCudaEngine();
    ~ErgoGgufCudaEngine();
    ErgoGgufCudaEngine(const ErgoGgufCudaEngine&) = delete;
    ErgoGgufCudaEngine& operator=(const ErgoGgufCudaEngine&) = delete;

    bool init(const ErgoGguf& g, const ErgoConfig& cfg, const ErgoGgufOpts& opts, std::string& err);
    static constexpr int kMaxBatch = 16;

    bool forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err);
    // n (<= kMaxBatch) tokens at pos..pos+n-1 in one pass, each layer reading the experts they chose once; logits n x vocab
    bool forward_batch(const int* tokens, int n, int pos, std::vector<float>& logits, std::string& err);

    // speculative decoding with the DSpark drafter (opts.draft_path)
    bool has_drafter() const;
    // the first n tokens of the last forward_batch are kept: they become the drafter's context
    bool draft_commit(int n, std::string& err);
    // up to n_max tokens to follow id_last (at pos, not yet run through the target); stops where the confidence head
    // falls below p_min (0: no cut)
    bool draft(int id_last, int pos, int n_max, float p_min, std::vector<int>& out, std::string& err);
    ErgoGgufStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::ergo
