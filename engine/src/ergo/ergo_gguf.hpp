// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_gguf.hpp - read-only, memory-mapped reader for split Ergo GGUFs (llama.cpp's `ergo` architecture,
// PR ggml-org/llama.cpp#33485), e.g. Firworks/Ergo-IQ2_S-GGUF. The tensors stay in the mapping: the page cache is the
// host-RAM expert tier, and the CUDA engine copies what it needs to the card.
//
// The llama.cpp converter (conversion/ergo.py) already folds Ergo's residual gate: post_*_norm carries sigmoid(w) and
// *_resid_scale carries sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)), so no gate math happens here.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ergo_config.hpp"

namespace strata::ergo {

// ggml type ids used by Ergo GGUFs
enum GgufType : uint32_t {
    GT_F32 = 0, GT_F16 = 1, GT_Q8_0 = 8, GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14, GT_IQ2_S = 22, GT_BF16 = 30,
};

inline bool gguf_type_block(uint32_t t, int& block, int& bytes) {
    switch (t) {
        case GT_F32:  block = 1;   bytes = 4;   return true;
        case GT_F16:  block = 1;   bytes = 2;   return true;
        case GT_BF16: block = 1;   bytes = 2;   return true;
        case GT_Q8_0: block = 32;  bytes = 34;  return true;
        case GT_Q4_K: block = 256; bytes = 144; return true;
        case GT_Q5_K: block = 256; bytes = 176; return true;
        case GT_Q6_K: block = 256; bytes = 210; return true;
        case GT_IQ2_S: block = 256; bytes = 82; return true;
        default: return false;
    }
}

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t row_bytes() const {
        int b = 1, by = 0;
        gguf_type_block(type, b, by);
        return static_cast<size_t>(ne[0] / b) * static_cast<size_t>(by);
    }
};

class ErgoGguf {
public:
    ErgoGguf() = default;
    ~ErgoGguf() { for (auto& m : maps_) if (m.base) munmap(m.base, m.size); }
    ErgoGguf(const ErgoGguf&) = delete;
    ErgoGguf& operator=(const ErgoGguf&) = delete;

    // first_shard: ".../Name-00001-of-00009.gguf" (the others are found beside it) or a single .gguf
    void open(const std::string& first_shard) {
        std::vector<std::string> paths{first_shard};
        std::smatch m;
        const std::regex re("^(.*)-00001-of-([0-9]{5})\\.gguf$");
        if (std::regex_match(first_shard, m, re)) {
            const int n = std::stoi(m[2].str());
            for (int i = 2; i <= n; ++i) {
                char suf[32];
                std::snprintf(suf, sizeof(suf), "-%05d-of-%05d.gguf", i, n);
                paths.push_back(m[1].str() + suf);
            }
        }
        for (size_t i = 0; i < paths.size(); ++i) parse(paths[i], i == 0);
    }

    const GgufTensor* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const GgufTensor& t(const std::string& name) const {
        const GgufTensor* p = find(name);
        if (!p) throw std::runtime_error("GGUF tensor missing: " + name);
        return *p;
    }
    bool has(const std::string& k) const { return nums_.count(k) != 0; }
    double num(const std::string& k) const {
        auto it = nums_.find(k);
        if (it == nums_.end()) throw std::runtime_error("GGUF key missing: " + k);
        return it->second;
    }
    double num(const std::string& k, double def) const { return has(k) ? num(k) : def; }
    const std::string& str(const std::string& k) const { static const std::string e; auto it = strs_.find(k); return it == strs_.end() ? e : it->second; }
    const std::vector<double>& arr(const std::string& k) const { static const std::vector<double> e; auto it = arrs_.find(k); return it == arrs_.end() ? e : it->second; }
    size_t shards() const { return maps_.size(); }
    const std::map<std::string, GgufTensor>& tensors() const { return tensors_; }

    // Ergo hyperparameters from the "ergo.*" keys; rope_theta keeps cfg's value (Ergo's config.json: 1e6) when the file
    // has no ergo.rope.freq_base: Firworks' IQ2_S has none, and llama.cpp then falls back to 10000.
    void fill_config(ErgoConfig& c) const {
        if (str("general.architecture") != "ergo") throw std::runtime_error("not an Ergo GGUF: general.architecture = " + str("general.architecture"));
        c.hidden_size                   = static_cast<int>(num("ergo.embedding_length"));
        c.num_hidden_layers             = static_cast<int>(num("ergo.block_count"));
        c.num_dense_blocks              = static_cast<int>(num("ergo.leading_dense_block_count"));
        c.first_dense_intermediate_size = static_cast<int>(num("ergo.feed_forward_length"));
        c.moe_intermediate_size         = static_cast<int>(num("ergo.expert_feed_forward_length"));
        c.shared_intermediate_size      = static_cast<int>(num("ergo.expert_shared_feed_forward_length"));
        c.num_experts                   = static_cast<int>(num("ergo.expert_count"));
        c.num_experts_per_tok           = static_cast<int>(num("ergo.expert_used_count"));
        c.num_attention_heads           = static_cast<int>(num("ergo.attention.head_count"));
        c.num_key_value_heads           = static_cast<int>(num("ergo.attention.head_count_kv"));
        c.head_dim                      = static_cast<int>(num("ergo.attention.key_length"));
        c.local_attention_window        = static_cast<int>(num("ergo.attention.sliding_window"));
        c.max_position_embeddings       = static_cast<int>(num("ergo.context_length"));
        c.rms_norm_eps                  = static_cast<float>(num("ergo.attention.layer_norm_rms_epsilon"));
        c.moe_routed_scaling_factor     = static_cast<float>(num("ergo.expert_weights_scale"));
        c.rope_theta                    = static_cast<float>(num("ergo.rope.freq_base", c.rope_theta));
        c.bos_token_id                  = static_cast<int>(num("tokenizer.ggml.bos_token_id", c.bos_token_id));
        c.eos_token_id                  = static_cast<int>(num("tokenizer.ggml.eos_token_id", c.eos_token_id));
        c.vocab_size                    = static_cast<int>(t("token_embd.weight").ne[1]);
        c.moe_expert_output_rms_norm    = true;
        c.is_mxfp4                      = false;
        // the converter writes the SWA pattern per layer; the engine's rule is "global every n-th": check they agree
        const auto& pat = arr("ergo.attention.sliding_window_pattern");
        c.global_attention_every_n = 4;
        for (size_t il = 0; il < pat.size(); ++il) {
            if ((pat[il] != 0.0) != c.is_swa_layer(static_cast<int>(il))) {
                throw std::runtime_error("ergo.attention.sliding_window_pattern is not 'global every 4th' at layer " + std::to_string(il));
            }
        }
    }

private:
    struct Map { void* base = nullptr; size_t size = 0; };
    std::vector<Map> maps_;
    std::map<std::string, GgufTensor> tensors_;
    std::map<std::string, double> nums_;
    std::map<std::string, std::string> strs_;
    std::map<std::string, std::vector<double>> arrs_;

    struct Cur {
        const uint8_t* p; const uint8_t* end;
        void need(size_t n) const { if (static_cast<size_t>(end - p) < n) throw std::runtime_error("GGUF header truncated"); }
        template <class T> T get() { need(sizeof(T)); T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
        std::string s() { const uint64_t n = get<uint64_t>(); need(n); std::string r(reinterpret_cast<const char*>(p), n); p += n; return r; }
    };

    static double scalar(Cur& c, uint32_t ty) {
        switch (ty) {
            case 0: return c.get<uint8_t>();  case 1: return c.get<int8_t>();
            case 2: return c.get<uint16_t>(); case 3: return c.get<int16_t>();
            case 4: return c.get<uint32_t>(); case 5: return c.get<int32_t>();
            case 6: return c.get<float>();    case 7: return c.get<uint8_t>() != 0;
            case 10: return static_cast<double>(c.get<uint64_t>()); case 11: return static_cast<double>(c.get<int64_t>());
            case 12: return c.get<double>();
            default: throw std::runtime_error("GGUF: bad scalar type " + std::to_string(ty));
        }
    }

    void parse(const std::string& path, bool first) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        fstat(fd, &st);
        void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        maps_.push_back({base, static_cast<size_t>(st.st_size)});

        Cur c{static_cast<const uint8_t*>(base), static_cast<const uint8_t*>(base) + st.st_size};
        if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("not a GGUF file: " + path);
        if (c.get<uint32_t>() != 3) throw std::runtime_error("GGUF version is not 3: " + path);
        const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = c.s();
            const uint32_t ty = c.get<uint32_t>();
            if (ty == 8) {
                std::string v = c.s();
                if (first) strs_[key] = std::move(v);
            } else if (ty == 9) {
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                std::vector<double> v;
                for (uint64_t j = 0; j < n; ++j) {
                    if (et == 8) c.s();               // string arrays (the vocabulary) are skipped
                    else v.push_back(scalar(c, et));
                }
                if (first && et != 8) arrs_[key] = std::move(v);
            } else {
                const double v = scalar(c, ty);
                if (key == "general.alignment") align = static_cast<uint64_t>(v);
                if (first) nums_[key] = v;
            }
        }
        std::vector<std::pair<GgufTensor, uint64_t>> infos;
        for (uint64_t i = 0; i < n_t; ++i) {
            GgufTensor t;
            t.name = c.s();
            const uint32_t nd = c.get<uint32_t>();
            if (nd > 4) throw std::runtime_error("GGUF: tensor with > 4 dims: " + t.name);
            for (uint32_t d = 0; d < nd; ++d) t.ne[d] = static_cast<int64_t>(c.get<uint64_t>());
            t.type = c.get<uint32_t>();
            infos.emplace_back(std::move(t), c.get<uint64_t>());
        }
        const size_t hdr = static_cast<size_t>(c.p - static_cast<const uint8_t*>(base));
        const size_t data0 = (hdr + align - 1) / align * align;
        for (auto& [t, off] : infos) {
            int b = 1, by = 0;
            if (!gguf_type_block(t.type, b, by)) throw std::runtime_error("GGUF: unsupported type " + std::to_string(t.type) + " for " + t.name);
            t.nbytes = t.row_bytes() * static_cast<size_t>(t.ne[1] * t.ne[2] * t.ne[3]);
            if (data0 + off + t.nbytes > static_cast<size_t>(st.st_size)) throw std::runtime_error("GGUF: tensor past end of file: " + t.name);
            t.data = static_cast<const uint8_t*>(base) + data0 + off;
            tensors_[t.name] = t;
        }
    }
};

// ---- host-side row dequantisation (only the token embedding row is read on the CPU)

inline float gguf_f16_to_f32(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while (!(mm & 0x400)); f = s | ((112 - ee) << 23) | ((mm & 0x3ff) << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}

// ggml dequantize_row_q4_K (ggml-quants.c), one row of n values
inline void dequant_row_q4_K(const uint8_t* src, float* y, int n) {
    for (int b = 0; b < n / 256; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 144;
        uint16_t dh, mh; std::memcpy(&dh, blk, 2); std::memcpy(&mh, blk + 2, 2);
        const float d = gguf_f16_to_f32(dh), dmin = gguf_f16_to_f32(mh);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        auto scale_min = [&](int j, uint8_t& s, uint8_t& m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        };
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            scale_min(is, s, m);     const float d1 = d * s, m1 = dmin * m;
            scale_min(is + 1, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

inline void dequant_row(const GgufTensor& t, int64_t row, float* y) {
    const uint8_t* src = t.data + static_cast<size_t>(row) * t.row_bytes();
    const int n = static_cast<int>(t.ne[0]);
    switch (t.type) {
        case GT_F32: std::memcpy(y, src, static_cast<size_t>(n) * 4); return;
        case GT_F16: for (int i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); y[i] = gguf_f16_to_f32(h); } return;
        case GT_Q4_K: dequant_row_q4_K(src, y, n); return;
        case GT_BF16: for (int i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); const uint32_t f = static_cast<uint32_t>(h) << 16; std::memcpy(&y[i], &f, 4); } return;
        case GT_Q8_0:
            for (int b = 0; b < n / 32; ++b) {
                uint16_t dh; std::memcpy(&dh, src + 34 * b, 2);
                const float d = gguf_f16_to_f32(dh);
                const int8_t* q = reinterpret_cast<const int8_t*>(src + 34 * b + 2);
                for (int l = 0; l < 32; ++l) y[32 * b + l] = d * q[l];
            }
            return;
        default: throw std::runtime_error("dequant_row: type " + std::to_string(t.type) + " not handled for " + t.name);
    }
}

}  // namespace strata::ergo
