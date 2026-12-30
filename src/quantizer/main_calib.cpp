// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/mistral5_runtime.h"
#include "roq/muse_glimmer_runtime.h"
#include "roq/quantizer.h"
#include "roq/runtime.h"
#include "roq/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace roq;

static std::string read_file_str(const std::string& p) {
    std::ifstream ifs(p);
    if (!ifs) throw std::runtime_error("Cannot open calibration corpus: " + p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

int main(int argc, char** argv) {
    std::string arch = "qwen4";
    std::string bf16_dir = "/mnt/models/Qwen4-35B-A3B-BF16";
    std::string corpus_path = "calib_corpus.txt";
    std::string out_path = "/mnt/models/roq/calib_hessians.bin";
    std::string rollout_path;
    std::string sens_out_path;
    std::string roq_path;
    bool mode_self_rollout = false;
    bool mode_sensitivity = false;
    bool mode_distill = false;
    int num_windows = 128;
    int window_len = 256;
    int max_new_tokens = 256;
    int max_probe_tokens = 512;
    int distill_epochs = 3;
    float distill_lr = 2.5e-3f;
    int tp = 2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--arch" && i + 1 < argc) arch = argv[++i];
        else if (a == "--bf16" && i + 1 < argc) bf16_dir = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--rollout" && i + 1 < argc) rollout_path = argv[++i];
        else if (a == "--sens-out" && i + 1 < argc) sens_out_path = argv[++i];
        else if (a == "--roq" && i + 1 < argc) roq_path = argv[++i];
        else if (a == "--self-rollout") mode_self_rollout = true;
        else if (a == "--sensitivity") mode_sensitivity = true;
        else if (a == "--distill") mode_distill = true;
        else if (a == "--epochs" && i + 1 < argc) distill_epochs = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) distill_lr = std::stof(argv[++i]);
        else if (a == "--max-new" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (a == "--probe-tokens" && i + 1 < argc) max_probe_tokens = std::stoi(argv[++i]);
        else if (a == "--windows" && i + 1 < argc) num_windows = std::stoi(argv[++i]);
        else if (a == "--window-len" && i + 1 < argc) window_len = std::stoi(argv[++i]);
        else if (a == "--tp" && i + 1 < argc) tp = std::stoi(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();

    // ========================================================================
    // ROQ v3 Mode B: Stage-2 Whole-Model Top-64 Dynamic-KL Row-Scale Distillation
    //   Teacher NOT loaded in VRAM — uses cached RolloutBundle Top-64 logprobs!
    // ========================================================================
    if (mode_distill) {
        if (roq_path.empty() || rollout_path.empty()) {
            throw std::runtime_error("--distill requires --roq <path> and --rollout <path>");
        }
        RolloutBundle bundle;
        if (!bundle.load(rollout_path)) {
            throw std::runtime_error("Failed to load --rollout bundle: " + rollout_path);
        }
        ModelArch a = ModelRegistry::detect_arch_from_roq(roq_path);
        if (a == ModelArch::UNKNOWN) a = parse_model_arch(arch);
        if (a == ModelArch::UNKNOWN) {
            throw std::runtime_error("Cannot detect model architecture from " + roq_path + " (pass --arch)");
        }
        std::printf("=== ROQ v3 Stage-2 Whole-Model Dynamic-KL Row-Scale Distillation (Right On Q, arch=%s) ===\n",
                    model_arch_name(a));
        std::printf("  Student : %s\n  Rollout : %s (%zu seqs, %zu resp tokens)\n",
                    roq_path.c_str(), rollout_path.c_str(), bundle.seqs.size(), bundle.total_response_tokens());
        auto engine = ModelRegistry::instance().create_engine(a);
        engine->distill_row_scales(roq_path, bundle, distill_epochs, distill_lr);
        return 0;
    }

    // ========================================================================
    // ROQ v3 Mode A: Self-Rollout Calibration + Exact Top-64 Teacher Logit Cache
    //   Works with any registered architecture (muse_glimmer, mistral5, qwen4, inkling2)
    // ========================================================================
    if (mode_self_rollout || mode_sensitivity) {
        std::printf("=== ROQ v3 Self-Rollout & KL Sensitivity Calibrator (arch=%s, TP=%d) ===\n",
                    arch.c_str(), tp);
        std::printf("  Model   : %s\n", bf16_dir.c_str());

        auto tok = TokenizerRegistry::open(bf16_dir);
        const int max_ctx = 4096;
        const int prefill_chunk = 512;
        auto engine = ModelRegistry::instance().open_bf16_reference(
            bf16_dir, tp, max_ctx, prefill_chunk, parse_model_arch(arch));
        if (!engine) throw std::runtime_error("Failed to open BF16 reference for arch: " + arch);
        const int V = engine->metadata().vocab_size;

        RolloutBundle bundle;
        bundle.vocab_size = V;

        if (mode_self_rollout) {
            // Diverse multi-domain prompt bank (coding, math/AIME, PhD science, tool-calling, reasoning, chat)
            static const std::vector<std::string> kPrompts = {
                "Write a complete, concurrent chat server in Go using net/http and goroutines with rooms, broadcast channels, and graceful shutdown.",
                "Implement a lock-free ring buffer in C++20 with acquire/release atomics and explain why memory_order_relaxed is unsafe for the head pointer.",
                "Write a Python function to solve the 0/1 knapsack problem with path reconstruction, and analyze its time and space complexity.",
                "Find all positive integers n such that n^2 + 3n + 11 is divisible by 7. Show every step of your modular arithmetic proof.",
                "A train leaves Station A at 8:00 AM at 72 km/h. Another leaves Station B 420 km away at 9:15 AM at 96 km/h toward A. When and where do they meet?",
                "Prove that the sum of the first n odd integers equals n^2 both by induction and geometrically, then generalize to arithmetic progressions.",
                "Compute the integral of x^2 * exp(-x) from 0 to infinity and connect your result to the Gamma function.",
                "Explain why liquid helium-4 becomes a superfluid below 2.17 K, contrasting Bose-Einstein condensation with the Landau critical velocity criterion.",
                "Compare CRISPR-Cas9, prime editing, and base editing in terms of double-strand break formation, indel rates, and targetable mutation classes.",
                "Derive the thermodynamic efficiency of an ideal Brayton cycle in terms of the pressure ratio r_p and heat capacity ratio gamma.",
                "You have tools: get_weather(city: str), convert_currency(amount: float, from: str, to: str), search_flights(origin: str, dest: str, date: str). Respond with a valid JSON tool call array to plan a trip from London to Tokyo on 2026-05-10 with a £2000 budget.",
                "Given a PostgreSQL table orders(id, user_id, total_cents, created_at), write an SQL query using window functions to compute each user's 30-day rolling revenue and rank top 5 users per month.",
                "Debug this Rust borrow-checker issue: why does holding a mutable reference into a HashMap prevent immutable lookups elsewhere, and how does the Entry API resolve it?",
                "Design a distributed rate limiter using Redis Lua scripts implementing a token bucket with burst capacity and sub-second precision.",
                "Explain how AMD RDNA 4 Wave32 WMMA instructions execute 16x16x16 FP8 matrix multiplications and why LDS bank conflict padding improves occupancy.",
                "Summarize the key differences between TCP BBR and CUBIC congestion control, especially over high bandwidth-delay product links with random packet loss.",
                "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2, a_1 = 5, and verify your closed form for n = 0, 1, 2, 3, 4.",
                "Write a clean bash script that monitors disk usage across mounted filesystems, alerts when any exceeds 85%, and rotates logs safely without race conditions.",
                "Explain the difference between forward KL divergence KL(P||Q) and reverse KL divergence KL(Q||P) in knowledge distillation: mode-covering vs mode-seeking behavior.",
                "A bag has 5 red, 4 blue, and 3 green marbles. Three are drawn without replacement. What is the exact probability that all three have different colors?",
                "Implement Dijkstra's shortest-path algorithm in TypeScript with a binary min-heap and strict typing.",
                "Describe how FlashAttention achieves O(N) memory complexity using online softmax rescaling, writing out the exact m_new and l_new update equations.",
                "Write a JSON Schema (Draft 2020-12) validating an API configuration with required endpoints, retry policies, and mutually exclusive auth methods.",
                "Give a concise architectural review comparing Mixture-of-Experts (MoE) routing load balancing losses versus auxiliary-loss-free bias balancing."
            };

            const std::string out_rollout = !rollout_path.empty() ? rollout_path : out_path;
            auto state = engine->create_sequence_state(max_ctx, KVCodec::BF16);
            std::vector<float> logits;

            for (size_t pi = 0; pi < kPrompts.size(); ++pi) {
                std::vector<ChatMessage> msgs = {
                    {"system", "You are a helpful, accurate assistant."},
                    {"user", kPrompts[pi]}
                };
                auto prompt_ids = tok->apply_chat_template(msgs, true);
                if (prompt_ids.empty()) continue;

                // Mix greedy (even prompts) and temp=0.6/top_p=0.9 (odd prompts) for rich self-rollout coverage!
                float temp = (pi % 2 == 0) ? 0.0f : 0.6f;
                state->reset_state();
                GenMetrics gm{};
                auto gen_ids = engine->generate_with_state(
                    prompt_ids, *state, 0, max_new_tokens, temp, 0.90f, false, 0, nullptr, &gm);

                if (gen_ids.size() < 4) continue;

                // Build full sequence [prompt + response] and extract EXACT Top-64 teacher logprobs at every response position!
                RolloutSeq rseq;
                rseq.prompt_len = static_cast<uint32_t>(prompt_ids.size());
                rseq.tokens = prompt_ids;
                rseq.tokens.insert(rseq.tokens.end(), gen_ids.begin(), gen_ids.end());
                const int feed_len = static_cast<int>(rseq.tokens.size()) - 1;
                const int p0 = static_cast<int>(rseq.prompt_len) - 1;
                rseq.targets.reserve(gen_ids.size());

                state->reset_state();
                for (int off = 0; off < feed_len; off += prefill_chunk) {
                    int len = std::min(prefill_chunk, feed_len - off);
                    std::vector<int32_t> chunk(rseq.tokens.begin() + off, rseq.tokens.begin() + off + len);
                    bool need = (off + len > p0);
                    engine->forward(chunk, *state, logits, need);
                    if (need) {
                        int s_in = std::max(0, p0 - off);
                        for (int j = s_in; j < len; ++j) {
                            rseq.targets.push_back(extract_top64_target(&logits[static_cast<size_t>(j) * V], V));
                        }
                    }
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  Rollout %2zu/%zu | prompt=%3zu + gen=%3zu tok (%.1f tok/s) | total_resp=%zu | %.1fs\n",
                            pi + 1, kPrompts.size(), prompt_ids.size(), gen_ids.size(),
                            gm.decode_tok_s, bundle.total_response_tokens() + rseq.targets.size(), sec);
                std::fflush(stdout);
                bundle.seqs.push_back(std::move(rseq));
            }
            bundle.save(out_rollout);
            std::printf("[roq-calib] Saved self-rollout bundle (%zu seqs, %zu response tokens) to %s!\n",
                        bundle.seqs.size(), bundle.total_response_tokens(), out_rollout.c_str());
        } else {
            if (rollout_path.empty() || !bundle.load(rollout_path)) {
                throw std::runtime_error("Failed to load --rollout bundle for --sensitivity: " + rollout_path);
            }
            std::printf("[roq-calib] Loaded rollout bundle %s (%zu seqs, %zu response tokens)\n",
                        rollout_path.c_str(), bundle.seqs.size(), bundle.total_response_tokens());
        }

        if (mode_sensitivity) {
            auto sens = engine->probe_component_kl_sensitivity(bundle, Codec::ROQ_QT20, max_probe_tokens);
            std::string sout = !sens_out_path.empty() ? sens_out_path : (out_path + ".sens.json");
            std::ofstream ofs(sout);
            if (!ofs) throw std::runtime_error("Cannot open sensitivity output: " + sout);
            ofs << "{\n  \"arch\": \"" << arch << "\",\n  \"probe_codec\": \"ROQ-QT20\",\n  \"components\": [\n";
            for (size_t i = 0; i < sens.size(); ++i) {
                ofs << "    {\"layer\": " << sens[i].layer
                    << ", \"comp\": \"" << sens[i].comp << "\""
                    << ", \"rows\": " << sens[i].rows
                    << ", \"cols\": " << sens[i].cols
                    << ", \"delta_kl\": " << sens[i].delta_kl << "}"
                    << (i + 1 < sens.size() ? ",\n" : "\n");
            }
            ofs << "  ]\n}\n";
            ofs.close();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[roq-calib] Saved %zu per-component KL sensitivities to %s in %.1fs!\n",
                        sens.size(), sout.c_str(), sec);
        }
        return 0;
    }

    std::printf("=== ROQ Phase 2 Activation-Hessian Collector (arch=%s, 2x R9700 gfx1201) ===\n", arch.c_str());
    std::printf("  Model  : %s\n", bf16_dir.c_str());
    std::printf("  Corpus : %s\n", corpus_path.c_str());
    std::printf("  Target : %d windows x %d tokens = %d tokens\n",
                num_windows, window_len, num_windows * window_len);
    std::printf("  Output : %s\n\n", out_path.c_str());

    if (arch == "mistral5") {
        auto tok = TokenizerRegistry::open(bf16_dir);
        std::string text = read_file_str(corpus_path);
        auto all_ids = tok->encode(text, false);
        std::printf("[roq-calib] Tokenized calibration corpus: %zu tokens.\n", all_ids.size());
        int max_possible = static_cast<int>(all_ids.size()) / window_len;
        if (num_windows > max_possible) num_windows = max_possible;
        int stride = std::max(window_len, static_cast<int>(all_ids.size()) / std::max(1, num_windows));

        Mistral5Engine engine;
        engine.load_bf16_reference(bf16_dir, tp, window_len + 64, window_len);
        auto state = engine.create_sequence_state(window_len + 64, KVCodec::BF16);
        engine.start_calib_collection();
        std::vector<float> logits;
        auto tf0 = std::chrono::steady_clock::now();
        for (int w = 0; w < num_windows; ++w) {
            size_t off = static_cast<size_t>(w) * stride;
            if (off + window_len > all_ids.size()) off = all_ids.size() - window_len;
            std::vector<int32_t> chunk(all_ids.begin() + off, all_ids.begin() + off + window_len);
            state->reset_state();
            engine.forward(chunk, *state, logits, false);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            double tps = static_cast<double>((w + 1) * window_len) / std::max(sec, 1e-6);
            std::printf("  Window %3d / %3d (%6d tokens) | %.1f tok/s | elapsed %.1fs\n",
                        w + 1, num_windows, (w + 1) * window_len, tps, sec);
            std::fflush(stdout);
        }
        Mistral5Engine::M5CalibBundle bundle;
        engine.finish_calib_collection(bundle);
        bundle.save(out_path);
        double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[roq-calib] Saved Mistral-5 calibration bundle (%d MoE layers, %llu tokens) to %s in %.1fs!\n",
                    bundle.num_moe_layers, static_cast<unsigned long long>(bundle.total_tokens),
                    out_path.c_str(), tot_sec);
        return 0;
    }

    Qwen4Tokenizer tok;
    if (!tok.load(bf16_dir + "/tokenizer-compat/tokenizer.json") &&
        !tok.load(bf16_dir + "/tokenizer.json")) {
        throw std::runtime_error("Failed to load tokenizer.json from " + bf16_dir);
    }
    std::string text = read_file_str(corpus_path);
    auto all_ids = tok.encode(text, false);
    if (all_ids.size() < static_cast<size_t>(window_len)) {
        throw std::runtime_error("Calibration corpus tokenized to too few tokens!");
    }
    std::printf("[roq-calib] Tokenized calibration corpus: %zu tokens.\n", all_ids.size());

    int max_possible = static_cast<int>(all_ids.size()) / window_len;
    if (num_windows > max_possible) num_windows = max_possible;
    int stride = std::max(window_len, static_cast<int>(all_ids.size()) / std::max(1, num_windows));

    RoqEngine engine;
    engine.load_bf16_reference(bf16_dir, tp, window_len + 16, window_len);
    auto state = engine.create_state(window_len + 16, KVCodec::BF16);

    engine.start_calib_collection();
    std::vector<float> logits;

    auto tf0 = std::chrono::steady_clock::now();
    for (int w = 0; w < num_windows; ++w) {
        size_t off = static_cast<size_t>(w) * stride;
        if (off + window_len > all_ids.size()) off = all_ids.size() - window_len;
        std::vector<int32_t> chunk(all_ids.begin() + off, all_ids.begin() + off + window_len);
        state->reset(engine.config());
        engine.forward(chunk, *state, logits, false);

        if ((w + 1) % 16 == 0 || w + 1 == num_windows) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            double tps = static_cast<double>((w + 1) * window_len) / std::max(sec, 1e-6);
            std::printf("  Window %3d / %3d (%6d tokens) | %.1f tok/s | elapsed %.1fs\n",
                        w + 1, num_windows, (w + 1) * window_len, tps, sec);
            std::fflush(stdout);
        }
    }

    CalibHessians hess;
    engine.finish_calib_collection(hess);

    // Quick sanity diagnostics
    double tr_attn0 = 0.0, tr_moe0 = 0.0, tr_lm = 0.0;
    for (int i = 0; i < 2048; ++i) {
        tr_attn0 += hess.layers[0].H_attn_in[static_cast<size_t>(i) * 2048 + i];
        tr_moe0  += hess.layers[0].H_moe_in[static_cast<size_t>(i) * 2048 + i];
        tr_lm    += hess.H_lm_head[static_cast<size_t>(i) * 2048 + i];
    }
    double min_r = 1e18, max_r = 0.0, sum_r = 0.0;
    for (float c : hess.layers[0].route_counts) {
        min_r = std::min(min_r, static_cast<double>(c));
        max_r = std::max(max_r, static_cast<double>(c));
        sum_r += c;
    }
    std::printf("\n[roq-calib] Collected %llu tokens. Sanity check (Layer 0):\n",
                static_cast<unsigned long long>(hess.total_tokens));
    std::printf("  tr(H_attn_in[0]) = %.3e | tr(H_moe_in[0]) = %.3e | tr(H_lm_head) = %.3e\n",
                tr_attn0, tr_moe0, tr_lm);
    std::printf("  L0 expert routing counts: min=%.0f, mean=%.1f, max=%.0f (skew=%.1fx)\n",
                min_r, sum_r / 256.0, max_r, max_r / std::max(min_r, 1.0));

    hess.save(out_path);
    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[roq-calib] Saved %s cleanly in %.1fs!\n", out_path.c_str(), tot_sec);
    return 0;
}
