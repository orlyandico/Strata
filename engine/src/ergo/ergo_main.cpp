// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_main.cpp - CLI entrypoint for `strata-ergo` (Amazon-FMR/Ergo 12 GB VRAM engine).

#include <algorithm>
#include <chrono>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ergo_config.hpp"
#include "ergo_cpu_backend.hpp"
#include "ergo_mxfp4.hpp"
#include "ergo_weight_store.hpp"

#ifdef STRATA_ERGO_ENABLE_CUDA
#include "cuda/ergo_cuda_backend.hpp"
#if !defined(_WIN32)
#define STRATA_ERGO_GGUF 1
#include "ergo_gguf.hpp"
#include "cuda/ergo_gguf_engine.hpp"
#endif
#endif

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --plan                  Print 12 GB VRAM budget ledger (full 1.1T Ergo or --model config.json)\n"
        "  --self-test             Run built-in MXFP4, residual-gate, and 12 GB VRAM planner self-tests\n"
        "  --bench-full-scale      Allocate full 1.1T Ergo VRAM layout on GPU and verify <= budget\n"
        "  --model <dir>           Directory containing config.json + safetensors shards\n"
        "  --tokens <id,id,...>    Comma-separated input token IDs (default: 2)\n"
        "  --max-tokens <N>        Number of tokens to generate (default: 1)\n"
        "  --dump-logits <path>    Write final FP32 logits to binary file\n"
        "  --vram-budget-mib <N>   Hard VRAM cap in MiB (default: 11264 = 11.0 GiB for 12 GB GPUs)\n"
        "  --ram-budget-mib <N>    Host RAM expert LRU cache budget in MiB (default: 16384)\n"
        "  --ctx <N>               Max context length for Global NoPE KV cache (default: 32768)\n"
        "  --kv-dtype <fp8|fp16>   KV cache dtype (default: fp8)\n"
        "  --lm-head-chunk <N>     Vocab rows per LM-head stream chunk (default: 32768)\n"
        "  --dense-ffn-chunk <N>   Intermediate rows per Layer-0 dense FFN chunk (default: 8192)\n"
        "  --device <N>            CUDA device index (default: 0)\n"
        "  --cpu                   Force CPU reference engine\n"
        "GGUF mode (llama.cpp `ergo` GGUFs such as Firworks/Ergo-IQ2_S-GGUF; CUDA, sm_60 and newer):\n"
        "  --gguf <first shard>    e.g. .../Ergo-IQ2_S-00001-of-00009.gguf (the other shards are found beside it)\n"
        "  --rope-theta <f>        RoPE base (default: the file's ergo.rope.freq_base, else 1e6 as in Ergo's config.json)\n"
        "  --expert-vram-mib <N>   cap on the VRAM expert cache (default: all VRAM left)\n"
        "  --io-threads <N>        parallel expert reads (default: 8)\n"
        "  --draft <gguf>          DSpark drafter (Firworks/Ergo-dspark-GGUF) for speculative decoding, greedy\n"
        "  --draft-max <N>         most draft tokens per step (default: 7, at most 15)\n"
        "  --draft-p-min <p>       stop a draft where its confidence head falls below p (default: 0, no cut)\n"
        "  --top <N>               print the N best tokens with log-probs at every generated position (default: 0)\n"
        "  --devices <a,b,...>     cards to split the layers over (default: all visible; --device N picks one)\n"
        "  (also --tokens, --max-tokens, --dump-logits, --ctx (default 4096 here))\n",
        prog);
}

std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

int run_self_test() {
    using namespace strata::ergo;

    // 1. MXFP4 round-trip dot product test
    std::vector<float> row(128), x(128);
    for (int i = 0; i < 128; ++i) {
        row[i] = std::sin(static_cast<float>(i) * 0.17f) * 3.5f;
        x[i]   = std::cos(static_cast<float>(i) * 0.23f) * 1.2f;
    }
    std::vector<uint8_t> packed(64), scales(4);
    mxfp4_quantize_row_f32(row.data(), 128, packed.data(), scales.data());
    const float dot_q = mxfp4_dot_row_f32(packed.data(), scales.data(), x.data(), 128);
    float dot_ref = 0.0f;
    for (int i = 0; i < 128; ++i) dot_ref += row[i] * x[i];
    const float rel_err = std::fabs(dot_q - dot_ref) / std::max(1e-5f, std::fabs(dot_ref));
    if (rel_err > 0.15f) {
        std::fprintf(stderr, "[FAIL] MXFP4 dot rel_err=%.4f (ref=%.4f, q=%.4f)\n", rel_err, dot_ref, dot_q);
        return 1;
    }
    std::printf("[PASS] MXFP4 quantize+dot self-test (ref=%.4f, mxfp4=%.4f, rel_err=%.4f)\n", dot_ref, dot_q, rel_err);

    // 2. Ergo residual gate math verification at w=0:
    //    sigmoid(0) = 0.5, softplus(0) = ln(2), resid_scale = sqrt(1.5) * exp(-0.5*ln(2)) = sqrt(1.5/2) = sqrt(0.75)
    float bs = 0.0f, rs = 0.0f;
    ergo_residual_gate_scales(0.0f, bs, rs);
    const float exp_rs = std::sqrt(0.75f);
    if (std::fabs(bs - 0.5f) > 1e-6f || std::fabs(rs - exp_rs) > 1e-6f) {
        std::fprintf(stderr, "[FAIL] Residual gate at w=0: bs=%.6f rs=%.6f (expected 0.5, %.6f)\n", bs, rs, exp_rs);
        return 1;
    }
    std::printf("[PASS] Ergo residual gate self-test (w=0 -> branch=%.6f, resid=%.6f)\n", bs, rs);

    // 3. Full 1.1T Ergo 12 GB & 10 GB VRAM planner verification
    ErgoConfig full_cfg{};
    if (full_cfg.num_swa_layers() != 48 || full_cfg.num_global_layers() != 16 || full_cfg.num_moe_layers() != 63) {
        std::fprintf(stderr, "[FAIL] Layer counts wrong: swa=%d global=%d moe=%d\n",
                     full_cfg.num_swa_layers(), full_cfg.num_global_layers(), full_cfg.num_moe_layers());
        return 1;
    }

    for (uint64_t budget_mib : {11264ULL, 9216ULL}) {
        ErgoRuntimeOpts o{};
        o.vram_budget_mib = budget_mib;
        o.max_seq_len = 32768;
        o.kv_dtype = KvDtype::FP8_E4M3;
        const ErgoVramPlan p = plan_ergo_vram(full_cfg, o);
        if (!p.fits || p.total_planned_bytes > p.vram_budget_bytes || p.vram_expert_cache_slots <= 0) {
            std::fprintf(stderr, "[FAIL] 1.1T Ergo plan failed for %llu MiB budget: %s\n",
                         static_cast<unsigned long long>(budget_mib), p.reason.c_str());
            return 1;
        }
        std::printf("[PASS] 1.1T Ergo VRAM plan @ %llu MiB: fixed=%.1f MiB, total=%.1f MiB, %d VRAM experts\n",
                    static_cast<unsigned long long>(budget_mib),
                    static_cast<double>(p.fixed_working_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(p.total_planned_bytes) / (1024.0 * 1024.0),
                    p.vram_expert_cache_slots);
    }
    return 0;
}

#ifdef STRATA_ERGO_GGUF
int run_gguf(const std::string& path, const std::string& tokens_str, int max_tokens, const std::string& dump_path,
             float rope_theta, int ctx, const std::string& devices, uint64_t expert_vram_mib, int io_threads, int top_n,
             const std::string& draft_path, int draft_max, float draft_p_min) {
    using namespace strata::ergo;
    ErgoGguf g;
    ErgoConfig cfg{};
    try {
        g.open(path);
        g.fill_config(cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GGUF: %s\n", e.what());
        return 1;
    }
    if (rope_theta > 0.0f) cfg.rope_theta = rope_theta;
    std::printf("Ergo GGUF: %zu shards, %d layers (%d dense), H=%d, %d experts top-%d, vocab %d, rope_theta %.0f%s, window %d\n",
                g.shards(), cfg.num_hidden_layers, cfg.num_dense_blocks, cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok,
                cfg.vocab_size, static_cast<double>(cfg.rope_theta), g.has("ergo.rope.freq_base") ? "" : " (not in the file)",
                cfg.local_attention_window);

    ErgoGgufOpts o{};
    o.devices = parse_tokens(devices);
    o.max_seq_len = ctx;
    o.expert_vram_mib = expert_vram_mib;
    o.io_threads = io_threads;
    o.draft_path = draft_path;
    ErgoGgufCudaEngine eng;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.init(g, cfg, o, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    auto s = eng.stats();
    std::printf("cards %s (sm_%d+): trunk + KV %.2f GiB, %d expert slots; load %.1f s\n  %s\n", s.device_name.c_str(), s.sm,
                s.trunk_gib, s.cache_slots, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), s.split.c_str());

    std::vector<int> prompt = parse_tokens(tokens_str);
    if (prompt.empty()) prompt.push_back(cfg.bos_token_id);
    const int V = cfg.vocab_size, B = ErgoGgufCudaEngine::kMaxBatch;
    std::vector<float> logits;
    int pos = 0;
    auto report = [&](const char* what, int n) {
        const auto st = eng.stats();
        std::printf("%s pos %d, %d token%s: %.1f ms (expert reads %.1f ms), experts hit %llu / miss %llu\n", what, pos, n, n == 1 ? "" : "s",
                    st.last_ms, st.last_io_ms, static_cast<unsigned long long>(st.last_hits), static_cast<unsigned long long>(st.last_misses));
        std::fflush(stdout);
    };
    // the prompt, B tokens per pass
    for (size_t b = 0; b < prompt.size(); b += static_cast<size_t>(B)) {
        const int n = static_cast<int>(std::min(prompt.size() - b, static_cast<size_t>(B)));
        if (!eng.forward_batch(prompt.data() + b, n, pos, logits, err) || !eng.draft_commit(n, err)) {
            std::fprintf(stderr, "prompt failed at position %d: %s\n", pos, err.c_str());
            return 1;
        }
        report("prompt", n);
        pos += n;
    }
    auto argmax = [&](const float* lg) { return static_cast<int>(std::max_element(lg, lg + V) - lg); };
    auto print_top = [&](const float* lg, size_t gi) {
        if (top_n <= 0) return;
        const float mx = *std::max_element(lg, lg + V);
        double z = 0.0;
        for (int v = 0; v < V; ++v) z += std::exp(static_cast<double>(lg[v] - mx));
        std::vector<int> idx(static_cast<size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_n, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::printf("top[%zu]:", gi);
        for (int k = 0; k < top_n; ++k) std::printf(" %d(%.3f)", idx[static_cast<size_t>(k)], static_cast<double>(lg[idx[static_cast<size_t>(k)]] - mx) - std::log(z));
        std::printf("\n");
    };

    // decode: [last token, drafts...] through the target, keep the drafts it agrees with plus its own next token
    const float* last = logits.data() + logits.size() - static_cast<size_t>(V);
    std::vector<int> out{argmax(last)}, drafts, batch;
    print_top(last, 0);
    std::printf("gen[0]: token_id=%d\n", out[0]);
    int steps = 0, n_drafted = 0, n_accepted = 0;
    const auto tg0 = std::chrono::steady_clock::now();
    while (static_cast<int>(out.size()) < max_tokens && out.back() != cfg.eos_token_id) {
        const auto td = std::chrono::steady_clock::now();
        if (eng.has_drafter() && !eng.draft(out.back(), pos, std::min({draft_max, B - 1, max_tokens - static_cast<int>(out.size())}), draft_p_min, drafts, err)) {
            std::fprintf(stderr, "draft failed at position %d: %s\n", pos, err.c_str());
            return 1;
        }
        const double draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
        batch.assign(1, out.back());
        batch.insert(batch.end(), drafts.begin(), drafts.end());
        if (!eng.forward_batch(batch.data(), static_cast<int>(batch.size()), pos, logits, err)) {
            std::fprintf(stderr, "forward failed at position %d: %s\n", pos, err.c_str());
            return 1;
        }
        int a = 0;
        for (size_t i = 0; i <= drafts.size(); ++i) {
            const float* lg = logits.data() + i * static_cast<size_t>(V);
            const int tok = argmax(lg);
            print_top(lg, out.size());
            out.push_back(tok);
            std::printf("gen[%zu]: token_id=%d%s\n", out.size() - 1, tok, i < drafts.size() && drafts[i] == tok ? " (drafted)" : "");
            if (i == drafts.size() || drafts[i] != tok || tok == cfg.eos_token_id || static_cast<int>(out.size()) >= max_tokens) break;
            ++a;
        }
        if (!eng.draft_commit(a + 1, err)) {
            std::fprintf(stderr, "draft commit failed: %s\n", err.c_str());
            return 1;
        }
        char what[96];
        std::snprintf(what, sizeof(what), "step (draft %.0f ms, %d drafted, %d kept)", draft_ms, static_cast<int>(drafts.size()), a);
        report(what, static_cast<int>(batch.size()));
        ++steps; n_drafted += static_cast<int>(drafts.size()); n_accepted += a;
        pos += a + 1;
    }
    const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    s = eng.stats();
    std::printf("\n%zu tokens after the first in %.1f s (%.3f tok/s), %d steps", out.size() - 1, gen_s, (out.size() - 1) / std::max(gen_s, 1e-9), steps);
    if (eng.has_drafter()) std::printf(", drafts %d tokens, %d kept (%.0f%%)", n_drafted, n_accepted, n_drafted ? 100.0 * n_accepted / n_drafted : 0.0);
    std::printf("\nexpert cache: %llu hits, %llu misses (%llu not cached)\n", static_cast<unsigned long long>(s.hits),
                static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.bypass));
    if (!dump_path.empty()) {
        std::ofstream f(dump_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::ergo;

    bool do_plan = false;
    bool do_self_test = false;
    bool do_bench = false;
    std::string model_dir;
    std::string tokens_str = "2";
    std::string dump_logits_path;
    int max_tokens = 1;
    ErgoRuntimeOpts opts{};
    std::string gguf_path;
    float rope_theta_override = 0.0f;
    uint64_t expert_vram_mib = 0;
    int io_threads = 8, top_n = 0, draft_max = 7;
    float draft_p_min = 0.0f;
    std::string draft_path;
    bool ctx_given = false, device_given = false;
    std::string devices_str;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--plan") do_plan = true;
        else if (a == "--self-test") do_self_test = true;
        else if (a == "--bench-full-scale") do_bench = true;
        else if (a == "--model") model_dir = need("--model");
        else if (a == "--tokens") tokens_str = need("--tokens");
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--dump-logits") dump_logits_path = need("--dump-logits");
        else if (a == "--vram-budget-mib") opts.vram_budget_mib = static_cast<uint64_t>(std::strtoull(need("--vram-budget-mib"), nullptr, 10));
        else if (a == "--ram-budget-mib") opts.ram_budget_mib = static_cast<uint64_t>(std::strtoull(need("--ram-budget-mib"), nullptr, 10));
        else if (a == "--ctx") { opts.max_seq_len = std::atoi(need("--ctx")); ctx_given = true; }
        else if (a == "--gguf") gguf_path = need("--gguf");
        else if (a == "--rope-theta") rope_theta_override = static_cast<float>(std::atof(need("--rope-theta")));
        else if (a == "--expert-vram-mib") expert_vram_mib = std::strtoull(need("--expert-vram-mib"), nullptr, 10);
        else if (a == "--io-threads") io_threads = std::atoi(need("--io-threads"));
        else if (a == "--top") top_n = std::atoi(need("--top"));
        else if (a == "--draft") draft_path = need("--draft");
        else if (a == "--draft-max") draft_max = std::atoi(need("--draft-max"));
        else if (a == "--draft-p-min") draft_p_min = static_cast<float>(std::atof(need("--draft-p-min")));
        else if (a == "--lm-head-chunk") opts.lm_head_chunk = std::atoi(need("--lm-head-chunk"));
        else if (a == "--dense-ffn-chunk") opts.dense_ffn_chunk = std::atoi(need("--dense-ffn-chunk"));
        else if (a == "--device") { opts.device_id = std::atoi(need("--device")); device_given = true; }
        else if (a == "--devices") devices_str = need("--devices");
        else if (a == "--cpu") opts.use_cpu = true;
        else if (a == "--kv-dtype") {
            const std::string v = need("--kv-dtype");
            if (v == "fp8") opts.kv_dtype = KvDtype::FP8_E4M3;
            else if (v == "fp16") opts.kv_dtype = KvDtype::FP16;
            else { std::fprintf(stderr, "Unknown --kv-dtype: %s\n", v.c_str()); return 2; }
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (do_self_test) {
        return run_self_test();
    }

    if (!gguf_path.empty()) {
#ifdef STRATA_ERGO_GGUF
        return run_gguf(gguf_path, tokens_str, max_tokens, dump_logits_path, rope_theta_override,
                        ctx_given ? opts.max_seq_len : 4096,
                        device_given ? std::to_string(opts.device_id) : devices_str, expert_vram_mib, io_threads, top_n,
                        draft_path, draft_max, draft_p_min);
#else
        std::fprintf(stderr, "GGUF mode needs a CUDA build on Linux or macOS\n");
        return 1;
#endif
    }

    ErgoConfig cfg{};
    if (!model_dir.empty()) {
        std::string err;
        if (!load_ergo_config(model_dir + "/config.json", cfg, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 1;
        }
    }

    if (do_plan) {
        const ErgoVramPlan p = plan_ergo_vram(cfg, opts);
        std::printf("%s", format_vram_plan(cfg, opts, p).c_str());
        return p.fits ? 0 : 1;
    }

    if (do_bench) {
#ifdef STRATA_ERGO_ENABLE_CUDA
        ErgoCudaTelemetry tel{};
        std::string report, err;
        const bool ok = ErgoCudaEngine::run_full_scale_vram_benchmark(cfg, opts, tel, report, err);
        if (!ok) {
            std::fprintf(stderr, "Benchmark failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", report.c_str());
        return 0;
#else
        std::fprintf(stderr, "Built without CUDA support; rebuild with -DSTRATA_ENABLE_CUDA=ON\n");
        return 1;
#endif
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    const ErgoVramPlan p = plan_ergo_vram(cfg, opts);
    std::printf("%s", format_vram_plan(cfg, opts, p).c_str());

    ErgoWeightStore store;
    std::string err;
    if (!store.open(model_dir, p.ram_expert_cache_slots, err)) {
        std::fprintf(stderr, "Failed to open model: %s\n", err.c_str());
        return 1;
    }

    std::vector<int> prompt = parse_tokens(tokens_str);
    if (prompt.empty()) prompt.push_back(cfg.bos_token_id);

    std::vector<float> logits;
    int pos = 0;

    auto run_greedy = [&](auto& engine) -> bool {
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (!engine.forward_token(prompt[i], pos++, logits, err)) return false;
        }
        for (int g = 0; g < max_tokens; ++g) {
            int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::printf("gen[%d]: token_id=%d logit=%.6f\n", g, best, logits[best]);
            if (g + 1 < max_tokens) {
                if (!engine.forward_token(best, pos++, logits, err)) return false;
            }
        }
        return true;
    };

#ifdef STRATA_ERGO_ENABLE_CUDA
    if (!opts.use_cpu) {
        ErgoCudaEngine cuda_eng;
        if (!cuda_eng.init(&store, opts, err)) {
            std::fprintf(stderr, "CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!run_greedy(cuda_eng)) {
            std::fprintf(stderr, "CUDA forward failed: %s\n", err.c_str());
            return 1;
        }
        const auto tel = cuda_eng.telemetry();
        std::printf("CUDA telemetry: device=%s allocated=%.1f MiB measured=%.1f MiB cache_hits=%llu cache_misses=%llu step=%.2f ms\n",
                    tel.device_name.c_str(),
                    static_cast<double>(tel.vram_allocated_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(tel.vram_measured_used) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(tel.vram_cache_hits),
                    static_cast<unsigned long long>(tel.vram_cache_misses),
                    tel.last_step_ms);
    } else
#endif
    {
        ErgoCpuEngine cpu_eng;
        if (!cpu_eng.init(&store, opts, err)) {
            std::fprintf(stderr, "CPU init failed: %s\n", err.c_str());
            return 1;
        }
        if (!run_greedy(cpu_eng)) {
            std::fprintf(stderr, "CPU forward failed: %s\n", err.c_str());
            return 1;
        }
    }

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "Cannot write logits dump: %s\n", dump_logits_path.c_str());
            return 1;
        }
        out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::printf("Wrote %zu FP32 logits to %s\n", logits.size(), dump_logits_path.c_str());
    }
    return 0;
}
