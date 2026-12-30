// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

struct PplKlResult {
    double ppl = 0.0;
    double mean_nll = 0.0;
    double mean_kl_vs_ref = 0.0;
    double top1_agreement = 0.0;
    double top5_agreement = 0.0;
    int    eval_tokens = 0;
};

struct LongCtxResult {
    int context_len = 0;
    KVCodec kv_codec = KVCodec::ROQ_KV3;
    double kv_vram_gb = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    bool needle_passed = false;
    std::string needle_reply;
};

PplKlResult evaluate_ppl_and_kl(IModelEngine& engine,
                                const std::vector<int32_t>& tokens,
                                int window_len, int max_eval_tokens,
                                KVCodec kvc,
                                std::vector<std::vector<float>>* save_or_ref_logits,
                                bool is_reference_run);

LongCtxResult evaluate_long_context(IModelEngine& engine, const ITokenizer& tok,
                                    int target_ctx, KVCodec kvc, bool run_needle);

void run_ultra_long_ctx_stress(IModelEngine& engine, KVCodec kvc);
void run_batched_decode_bench(IModelEngine& engine, const ITokenizer& tok, KVCodec kvc);

} // namespace roq

using namespace roq;

static std::vector<int32_t> load_eval_tokens(const ITokenizer& tok, const std::string& text_file) {
    std::ifstream ifs(text_file);
    std::stringstream ss;
    ss << ifs.rdbuf();
    return tok.encode(ss.str(), false);
}

static const char* kv_name(KVCodec k) {
    switch (k) {
        case KVCodec::BF16:    return "BF16";
        case KVCodec::FP8:     return "FP8";
        case KVCodec::ROQ_KV4: return "ROQ-KV4";
        case KVCodec::ROQ_KV3: return "ROQ-KV3";
        case KVCodec::ROQ_KV2: return "ROQ-KV2";
        default:               return "?";
    }
}

int main(int argc, char** argv) {
    std::string bf16_ref_dir;
    std::string models_csv = "/mnt/models/roq/qwen4-35b-a3b-ultra.roq,/mnt/models/roq/qwen4-35b-a3b-pro.roq,/mnt/models/roq/qwen4-35b-a3b-max.roq";
    std::string tok_path = "/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json";
    std::string eval_text_file;
    std::string eval_domains_csv; // Optional comma-separated name=path pairs for multi-domain KL/Top1/Top5 vs BF16
    int tp = 2;
    int eval_tokens = 1024;
    int window_len = 512;
    int gen_tokens = 128;
    int mtp_steps = 3;
    int needle_ctx = 8192;
    bool run_kv_sweep = true;
    bool run_ctx_stress = false;
    bool run_batch_bench = false;
    ModelArch force_arch = ModelArch::UNKNOWN;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list-archs") {
            printf("Registered ROQ architectures (AMD gfx1201 native):\n");
            for (const auto& d : ModelRegistry::instance().list()) {
                printf("  %-14s [%-12s]  %s — %s\n",
                       d.name.c_str(), d.engine_ready ? "READY" : "PLUG-IN SLOT",
                       d.display_name.c_str(), d.summary.c_str());
            }
            return 0;
        }
        else if (a == "--arch" && i + 1 < argc) {
            force_arch = parse_model_arch(argv[++i]);
            if (force_arch == ModelArch::UNKNOWN) {
                fprintf(stderr, "Unknown --arch '%s'. Run --list-archs to see supported families.\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--bf16-ref" && i + 1 < argc) bf16_ref_dir = argv[++i];
        else if (a == "--models" && i + 1 < argc) models_csv = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if ((a == "--eval-text" || a == "--eval-file") && i + 1 < argc) eval_text_file = argv[++i];
        else if (a == "--eval-domains" && i + 1 < argc) eval_domains_csv = argv[++i];
        else if (a == "--tp" && i + 1 < argc) tp = std::stoi(argv[++i]);
        else if (a == "--eval-tokens" && i + 1 < argc) eval_tokens = std::stoi(argv[++i]);
        else if (a == "--window" && i + 1 < argc) window_len = std::stoi(argv[++i]);
        else if ((a == "--gen-tokens" || a == "--gen") && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
        else if (a == "--mtp-steps" && i + 1 < argc) mtp_steps = std::stoi(argv[++i]);
        else if (a == "--needle-ctx" && i + 1 < argc) needle_ctx = std::stoi(argv[++i]);
        else if (a == "--no-kv-sweep") run_kv_sweep = false;
        else if (a == "--ctx-stress") run_ctx_stress = true;
        else if (a == "--batch-bench") run_batch_bench = true;
    }

    auto tok = TokenizerRegistry::open(tok_path);

    // Multi-domain held-out evaluation mode (exact full-vocab KL, Top-1, Top-5, ΔPPL vs BF16!)
    if (!eval_domains_csv.empty()) {
        struct DomainItem {
            std::string name;
            std::string path;
            std::vector<int32_t> tokens;
            PplKlResult ref_res;
            std::vector<std::vector<float>> ref_logits;
        };
        std::vector<DomainItem> domains;
        {
            std::stringstream ss(eval_domains_csv);
            std::string item;
            while (std::getline(ss, item, ',')) {
                auto eq = item.find('=');
                if (eq == std::string::npos) continue;
                DomainItem d;
                d.name = item.substr(0, eq);
                d.path = item.substr(eq + 1);
                d.tokens = load_eval_tokens(*tok, d.path);
                domains.push_back(std::move(d));
            }
        }
        bool has_ref_d = !bf16_ref_dir.empty();
        if (has_ref_d) {
            auto ref_eng = ModelRegistry::instance().open_bf16_reference(bf16_ref_dir, tp, window_len + 64, 256, force_arch);
            printf("=== [Reference] Official BF16 %s (%s) across %zu domains ===\n",
                   ref_eng->metadata().arch_name.c_str(), bf16_ref_dir.c_str(), domains.size());
            for (auto& d : domains) {
                d.ref_res = evaluate_ppl_and_kl(*ref_eng, d.tokens, window_len, eval_tokens, KVCodec::BF16, &d.ref_logits, true);
                printf("  [BF16] %-18s | toks=%4d | PPL=%8.4f\n", d.name.c_str(), d.ref_res.eval_tokens, d.ref_res.ppl);
                fflush(stdout);
            }
            printf("\n");
        }
        std::vector<std::string> model_paths;
        {
            std::stringstream ss(models_csv);
            std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) model_paths.push_back(item);
        }
        for (const auto& mp : model_paths) {
            if (!fs::exists(mp)) continue;
            double disk_gb = static_cast<double>(fs::file_size(mp)) / 1e9;
            std::string fname = fs::path(mp).filename().string();
            auto eng = ModelRegistry::instance().open_roq(mp, tp, KVCodec::BF16, std::max(window_len + 256, 4096), 2048, force_arch);
            printf("=== Multi-Domain Held-Out Quality: %s (%.2f GB) ===\n", fname.c_str(), disk_gb);
            printf("%-18s | %5s | %8s | %8s | %8s | %8s | %7s | %7s\n",
                   "Domain", "Toks", "RefPPL", "QntPPL", "dPPL%", "KL-vsRef", "Top-1%", "Top-5%");
            printf("---------------------------------------------------------------------------------------\n");
            double sum_kl = 0.0, sum_t1 = 0.0, sum_t5 = 0.0, sum_ref_nll = 0.0, sum_q_nll = 0.0;
            int tot_toks = 0;
            for (auto& d : domains) {
                auto rq = evaluate_ppl_and_kl(*eng, d.tokens, window_len, eval_tokens, KVCodec::BF16,
                                              has_ref_d ? &d.ref_logits : nullptr, false);
                double dppl = (has_ref_d && d.ref_res.ppl > 0.0) ? (100.0 * (rq.ppl - d.ref_res.ppl) / d.ref_res.ppl) : 0.0;
                printf("%-18s | %5d | %8.4f | %8.4f | %+7.2f%% | %8.5f | %6.2f%% | %6.2f%%\n",
                       d.name.c_str(), rq.eval_tokens, d.ref_res.ppl, rq.ppl, dppl,
                       rq.mean_kl_vs_ref, rq.top1_agreement * 100.0, rq.top5_agreement * 100.0);
                sum_kl += rq.mean_kl_vs_ref * rq.eval_tokens;
                sum_t1 += rq.top1_agreement * rq.eval_tokens;
                sum_t5 += rq.top5_agreement * rq.eval_tokens;
                sum_ref_nll += d.ref_res.mean_nll * rq.eval_tokens;
                sum_q_nll   += rq.mean_nll * rq.eval_tokens;
                tot_toks += rq.eval_tokens;
                fflush(stdout);
            }
            if (tot_toks > 0) {
                double m_ref_ppl = std::exp(sum_ref_nll / tot_toks);
                double m_q_ppl   = std::exp(sum_q_nll / tot_toks);
                double m_dppl    = has_ref_d ? (100.0 * (m_q_ppl - m_ref_ppl) / m_ref_ppl) : 0.0;
                printf("---------------------------------------------------------------------------------------\n");
                printf("%-18s | %5d | %8.4f | %8.4f | %+7.2f%% | %8.5f | %6.2f%% | %6.2f%%\n\n",
                       "MEAN (ALL)", tot_toks, m_ref_ppl, m_q_ppl, m_dppl,
                       sum_kl / tot_toks, 100.0 * sum_t1 / tot_toks, 100.0 * sum_t5 / tot_toks);
            }
            fflush(stdout);
        }
        return 0;
    }

    std::vector<int32_t> ppl_tokens;
    if (!eval_text_file.empty()) {
        ppl_tokens = load_eval_tokens(*tok, eval_text_file);
    } else {
        // High-entropy fallback evaluation corpus if no WikiText-2 text file passed
        std::string corpus =
            "The AMD RDNA 4 architecture introduces Wave32 native FP8 and double-rate INT4 matrix multiply-accumulate "
            "instructions alongside 64 MB of Infinity Cache per GPU. In mixture-of-experts transformer architectures such "
            "as Qwen4-35B-A3B, only eight out of two hundred fifty-six routed experts activate per token, making single-stream "
            "decoding overwhelmingly memory-bandwidth bound while per-layer n-gram embeddings consume over forty gigabytes "
            "in bfloat16 despite performing zero floating-point matrix multiplications. By combining fast Walsh-Hadamard "
            "incoherence transformations with four-dimensional spherical vector quantization and per-expert Hessian-weighted "
            "bit allocation, effective storage shrinks by more than six-fold with negligible perplexity degradation.\n";
        while (ppl_tokens.size() < static_cast<size_t>(eval_tokens + 64)) {
            auto t = tok->encode(corpus, false);
            ppl_tokens.insert(ppl_tokens.end(), t.begin(), t.end());
        }
    }
    printf("Loaded %zu evaluation tokens for PPL / KL-divergence.\n\n", ppl_tokens.size());

    std::vector<std::vector<float>> ref_logits;
    bool has_ref = false;

    if (!bf16_ref_dir.empty()) {
        auto ref_eng = ModelRegistry::instance().open_bf16_reference(bf16_ref_dir, tp, window_len + 64, 256, force_arch);
        printf("=== [Reference] Official BF16 %s (%s) ===\n", ref_eng->metadata().arch_name.c_str(), bf16_ref_dir.c_str());
        auto r = evaluate_ppl_and_kl(*ref_eng, ppl_tokens, window_len, eval_tokens, KVCodec::BF16, &ref_logits, true);
        has_ref = true;
        printf("[BF16 REF] EvalToks=%d | PPL=%.4f | NLL=%.4f | VRAM=%.2f GB\n\n",
               r.eval_tokens, r.ppl, r.mean_nll, ref_eng->vram_used_gb());
    }

    std::vector<std::string> model_paths;
    {
        std::stringstream ss(models_csv);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) model_paths.push_back(item);
    }

    auto bench_prompt = tok->apply_chat_template(
        {{"user", "Write a concise technical overview of why Walsh-Hadamard incoherence improves 3-bit vector quantization of LLM weights and KV caches."}},
        true, false);

    printf("%-28s | %7s | %6s | %8s | %8s | %7s | %7s | %10s | %10s | %10s\n",
           "Model", "DiskGB", "VRAMGB", "PPL", "KL-vsRef", "Top1%", "Top5%", "Prefill/s", "RawDec/s", "MTPDec/s");
    printf("-----------------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& mp : model_paths) {
        if (!fs::exists(mp)) {
            printf("Skipping missing model: %s\n", mp.c_str());
            continue;
        }
        double disk_gb = static_cast<double>(fs::file_size(mp)) / 1e9;
        int req_ctx = run_ctx_stress ? 1048576 : std::max(needle_ctx + 256, 32768);
        auto eng = ModelRegistry::instance().open_roq(mp, tp, KVCodec::FP8, req_ctx, 2048, force_arch);

        // 1. PPL & KL-divergence vs BF16 (using BF16 KV to isolate pure weight quantization quality!)
        auto r_wt = evaluate_ppl_and_kl(*eng, ppl_tokens, window_len, eval_tokens, KVCodec::BF16,
                                        has_ref ? &ref_logits : nullptr, false);

        // 2. Warmup 8 tokens (loads kernel code objects & boosts GPU clocks) + measure Raw & MTP decode
        {
            GenMetrics m_warm{};
            eng->generate(bench_prompt, 8, 0.0f, 1.0f, false, 1, nullptr, &m_warm);
        }
        GenMetrics m_raw{}, m_mtp{};
        eng->generate(bench_prompt, gen_tokens, 0.0f, 1.0f, false, 1, nullptr, &m_raw);
        if (eng->has_mtp()) {
            eng->generate(bench_prompt, gen_tokens, 0.0f, 1.0f, true, mtp_steps, nullptr, &m_mtp);
        }

        std::string fname = fs::path(mp).filename().string();
        printf("%-28s | %7.2f | %6.2f | %8.4f | %8.5f | %6.2f%% | %6.2f%% | %10.1f | %10.1f | %10.1f (acc=%.0f%%)\n",
               fname.c_str(), disk_gb, m_raw.vram_used_gb, r_wt.ppl, r_wt.mean_kl_vs_ref,
               r_wt.top1_agreement * 100.0, r_wt.top5_agreement * 100.0, m_raw.prefill_tok_s, m_raw.decode_tok_s,
               m_mtp.decode_tok_s, m_mtp.mtp_accept_rate * 100.0);
        fflush(stdout);

        // 3. KV Cache Codec Sweep + Long-Context Needle Test (run once on Pro/Max or first model)
        if (run_kv_sweep && mp == model_paths.back()) {
            printf("\n=== ROQ-KV Codec Sweep (PPL + 1M-Context Footprint + %d-tok Needle) on %s ===\n",
                   needle_ctx, fname.c_str());
            printf("%-10s | %10s | %8s | %9s | %10s | %10s | %s\n",
                   "KV Codec", "1M-Ctx GB", "PPL", "dPPL%", "Prefill/s", "Decode/s", "Needle");
            double base_kv_ppl = 0.0;
            for (KVCodec kc : {KVCodec::BF16, KVCodec::FP8, KVCodec::ROQ_KV4, KVCodec::ROQ_KV3, KVCodec::ROQ_KV2}) {
                auto rkv = evaluate_ppl_and_kl(*eng, ppl_tokens, window_len, std::min(eval_tokens, 1024), kc, nullptr, false);
                if (kc == KVCodec::BF16) base_kv_ppl = rkv.ppl;
                double dppl_pct = base_kv_ppl > 0 ? 100.0 * (rkv.ppl - base_kv_ppl) / base_kv_ppl : 0.0;
                auto l1m = evaluate_long_context(*eng, *tok, 1048576, kc, false);
                auto lnd = evaluate_long_context(*eng, *tok, needle_ctx, kc, true);
                printf("%-10s | %10.2f | %8.4f | %+8.2f%% | %10.1f | %10.1f | %s\n",
                       kv_name(kc), l1m.kv_vram_gb, rkv.ppl, dppl_pct,
                       lnd.prefill_tok_s, lnd.decode_tok_s,
                       lnd.needle_passed ? "PASS" : "FAIL");
                fflush(stdout);
            }
            printf("\n");
        }
        if (run_ctx_stress && mp == model_paths.back()) {
            run_ultra_long_ctx_stress(*eng, KVCodec::ROQ_KV4);
        }
        if (run_batch_bench && mp == model_paths.back()) {
            run_batched_decode_bench(*eng, *tok, KVCodec::FP8);
        }
    }

    return 0;
}
