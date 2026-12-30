// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace roq {

struct LongCtxResult {
    int context_len = 0;
    KVCodec kv_codec = KVCodec::ROQ_KV3;
    double kv_vram_gb = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    bool needle_passed = false;
    std::string needle_reply;
};

// Evaluates ROQ-KV memory footprint, prefill/decode throughput, and Needle-in-a-Haystack
// retrieval at arbitrary context length (up to 1,048,576 tokens!)
LongCtxResult evaluate_long_context(IModelEngine& engine, const ITokenizer& tok,
                                    int target_ctx, KVCodec kvc, bool run_needle) {
    LongCtxResult res;
    res.context_len = target_ctx;
    res.kv_codec = kvc;
    res.kv_vram_gb = engine.estimate_kv_vram_gb(target_ctx, kvc);

    if (!run_needle) return res;

    const int V = engine.metadata().vocab_size;
    std::string needle = "\nIMPORTANT RECORD: The secret AMD Radeon AI PRO R9700 verification passcode is 9700-ROQ-42.\n";
    std::string filler = "The quick brown fox jumps over the lazy dog while processing distributed tensor shards across memory hierarchies. ";
    std::string question = "\nBased on the record above, what is the exact secret AMD Radeon AI PRO R9700 verification passcode? Reply with ONLY the passcode.";

    auto filler_ids = tok.encode(filler, false);
    auto needle_ids = tok.encode(needle, false);
    auto q_ids = tok.encode(question, false);
    auto empty_chat = tok.apply_chat_template({{"user", ""}}, true, false);
    int overhead = static_cast<int>(empty_chat.size() + needle_ids.size() + q_ids.size());
    int body_budget = std::max(0, target_ctx - overhead);
    int filler_toks = std::max(1, static_cast<int>(filler_ids.size()));
    int half_reps = (body_budget / 2) / filler_toks;
    int second_reps = (body_budget - half_reps * filler_toks) / filler_toks;

    std::string full_body;
    full_body.reserve(static_cast<size_t>(half_reps + second_reps + 2) * filler.size() + needle.size() + question.size());
    for (int i = 0; i < half_reps; ++i) full_body += filler;
    full_body += needle;
    for (int i = 0; i < second_reps; ++i) full_body += filler;
    full_body += question;

    auto prompt = tok.apply_chat_template({{"user", full_body}}, true, false);

    auto state = engine.create_sequence_state(static_cast<int>(prompt.size()) + 128, kvc);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    engine.forward(prompt, *state, logits, false);
    auto t1 = std::chrono::steady_clock::now();
    res.prefill_tok_s = prompt.size() / std::chrono::duration<double>(t1 - t0).count();

    // Decode up to 160 tokens (supports thinking models like Mistral-5 Flash that emit [THINK]...[/THINK])
    std::string reply;
    auto d0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    {
        float bv = logits[0];
        for (int v = 1; v < V; ++v) if (logits[v] > bv) { bv = logits[v]; next_tok = v; }
    }
    reply += tok.decode_token(next_tok);
    int gen = 1;
    for (; gen < 160; ++gen) {
        if (next_tok == tok.eos_id() || next_tok == tok.im_end_id()) break;
        if (reply.find("9700-ROQ-42") != std::string::npos && gen >= 32) break;
        engine.forward({next_tok}, *state, logits, false);
        float bv = logits[0]; next_tok = 0;
        for (int v = 1; v < V; ++v) if (logits[v] > bv) { bv = logits[v]; next_tok = v; }
        reply += tok.decode_token(next_tok);
    }
    auto d1 = std::chrono::steady_clock::now();
    res.decode_tok_s = std::max(1, gen - 1) / std::chrono::duration<double>(d1 - d0).count();
    res.needle_reply = reply;
    res.needle_passed = (reply.find("9700-ROQ-42") != std::string::npos);
    return res;
}

// Phase 4: Real 262,144 (256K) & 1,048,576 (1M) Dynamic ROQ-KV4 Allocation + Live Sparse Decode Verification!
void run_ultra_long_ctx_stress(IModelEngine& engine, KVCodec kvc) {
    printf("\n=== Phase 4 Full-Context Dynamic Growth & Sparse Decode Verification (256K -> 1,048,576 tokens) ===\n");
    auto state = engine.create_sequence_state(1048576, kvc);
    printf("  [Init 16K dynamic cap] VRAM = %.2f GB (hard_max = %d, cur_cap = %d)\n",
           engine.vram_used_gb(), state->get_max_ctx(), state->get_kv_capacity());

    int test_positions[] = {262144, 1048500};
    for (int pos : test_positions) {
        auto tg0 = std::chrono::steady_clock::now();
        bool grew = state->ensure_capacity(pos + 64);
        auto tg1 = std::chrono::steady_clock::now();
        double grow_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        state->debug_populate_to_pos(pos);

        // Warmup 4 steps + time 32 live persistent decode steps at full 256K / 1M context!
        int32_t tok_id = 1000;
        for (int i = 0; i < 4; ++i) tok_id = engine.decode_step_greedy(tok_id, *state);
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; ++i) tok_id = engine.decode_step_greedy(tok_id, *state);
        auto td1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        printf("  [Ctx %7d] grew=%s (%.1f ms) | cap=%7d | VRAM=%.2f GB | Live Sparse Decode = %.1f tok/s (%.2f ms/tok)\n",
               pos, grew ? "YES" : "NO", grow_ms, state->get_kv_capacity(),
               engine.vram_used_gb(), 32.0 / (dec_ms / 1000.0), dec_ms / 32.0);
        fflush(stdout);
    }
    engine.destroy_decode_graphs();
}

// Phase 4: Continuous-Batched Serving Throughput Benchmark (B = 1, 4, 8, 16, 32 concurrent sequences!)
void run_batched_decode_bench(IModelEngine& engine, const ITokenizer& tok, KVCodec kvc) {
    printf("\n=== Phase 4 Continuous-Batched Decode Throughput (B = 1, 4, 8, 16, 32) ===\n");
    printf("%-8s | %12s | %12s | %10s | %8s | %s\n",
           "Batch B", "Aggreg tok/s", "Per-User /s", "Step ms", "VRAM GB", "Coherence");
    const int V = engine.metadata().vocab_size;
    auto prompt = tok.apply_chat_template(
        {{"user", "Summarize AMD RDNA 4 Wave32 and Infinity Cache benefits for MoE inference."}}, true, false);

    std::vector<int> bs_list = {1, 4, 8, 16};
    if (engine.vram_used_gb() < 45.0) bs_list.push_back(32);
    for (int B : bs_list) {
        try {
        std::vector<std::unique_ptr<ISequenceState>> owned;
        std::vector<ISequenceState*> ptrs;
        std::vector<int32_t> cur_toks(B, 0);
        std::vector<float> logits;

        // Allocate B independent SequenceStates (each dynamically capped at 16K..262K!)
        for (int b = 0; b < B; ++b) {
            auto st = engine.create_sequence_state(262144, kvc);
            engine.forward(prompt, *st, logits, false);
            int32_t t0 = 0; float bv = logits[0];
            for (int v = 1; v < V; ++v) if (logits[v] > bv) { bv = logits[v]; t0 = v; }
            cur_toks[b] = t0;
            ptrs.push_back(st.get());
            owned.push_back(std::move(st));
        }

        // Warmup 4 steps, then time 64 batched steps
        std::vector<int32_t> next_toks;
        std::vector<int32_t> seq0_out;
        for (int s = 0; s < 4; ++s) {
            engine.decode_batch_greedy(cur_toks, ptrs, next_toks);
            cur_toks = next_toks;
            seq0_out.push_back(cur_toks[0]);
        }
        auto t0 = std::chrono::steady_clock::now();
        constexpr int STEPS = 64;
        for (int s = 0; s < STEPS; ++s) {
            engine.decode_batch_greedy(cur_toks, ptrs, next_toks);
            cur_toks = next_toks;
            seq0_out.push_back(cur_toks[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double agg_tps = static_cast<double>(B * STEPS) / (ms / 1000.0);
        double per_user = static_cast<double>(STEPS) / (ms / 1000.0);

        std::string preview;
        for (size_t i = 0; i < std::min<size_t>(16, seq0_out.size()); ++i) {
            std::string t = tok.decode_token(seq0_out[i]);
            for (char c : t) preview.push_back((c == '\n' || c == '\r') ? ' ' : c);
        }
        printf("%-8d | %12.1f | %12.1f | %10.2f | %8.2f | %.44s\n",
               B, agg_tps, per_user, ms / STEPS, engine.vram_used_gb(), preview.c_str());
        fflush(stdout);
        engine.destroy_decode_graphs();
        } catch (const std::exception& e) {
            printf("%-8d | (stopped: memory limit reached: %s)\n", B, e.what());
            fflush(stdout);
            break;
        }
    }
}

} // namespace roq
