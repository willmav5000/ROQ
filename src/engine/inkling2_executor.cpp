// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/inkling2_runtime.h"
#include "roq/engine_common.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

namespace roq {

namespace {
std::atomic<uint64_t> g_ink2_state_id{1};

int32_t sample_logits_host(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng) {
    const int V = static_cast<int>(logits.size());
    if (temperature <= 1e-5f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    float max_l = logits[0];
    for (int i = 1; i < V; ++i) max_l = std::max(max_l, logits[i]);
    std::vector<std::pair<float, int>> probs;
    probs.reserve(256);
    double sum_p = 0.0;
    float inv_t = 1.0f / temperature;
    for (int i = 0; i < V; ++i) {
        float z = (logits[i] - max_l) * inv_t;
        if (z > -20.0f) {
            float p = std::exp(z);
            sum_p += p;
            probs.push_back({p, i});
        }
    }
    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double cutoff = sum_p * std::clamp(top_p, 0.01f, 1.0f);
    double acc = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i].first;
        keep = i + 1;
        if (acc >= cutoff) break;
    }
    std::uniform_real_distribution<double> dist(0.0, acc);
    double u = dist(rng);
    double c = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        c += probs[i].first;
        if (u <= c) return probs[i].second;
    }
    return probs[0].second;
}

} // namespace

// ============================================================================
// Inkling2SequenceState
// ============================================================================
void Inkling2SequenceState::init(const Inkling2Config& cfg, int tp, int max_context,
                                 KVCodec kvc, int prefill_chunk) {
    free_all();
    state_id = g_ink2_state_id.fetch_add(1);
    tp_size = (tp >= 2) ? 2 : 1;
    max_ctx = max_context;
    kv_codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    num_visits = cfg.num_visits();
    local_kv_heads = cfg.num_key_value_heads / tp_size;
    hidden_size = cfg.hidden_size;
    int min_swa = cfg.sliding_window_size + prefill_chunk;
    int pow2_swa = 1;
    while (pow2_swa < min_swa && pow2_swa < max_ctx) pow2_swa <<= 1;
    swa_ring_cap = std::min(max_ctx, pow2_swa);

    int init_global_cap = std::min(max_ctx, std::max(16384, prefill_chunk * 2));
    kv_capacity = init_global_cap;
    cur_pos = 0;

    const size_t kv_dim = static_cast<size_t>(local_kv_heads) * cfg.head_dim;
    const size_t H = static_cast<size_t>(hidden_size);

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& pr = ranks[r];
        pr.kv.resize(num_visits);
        for (int vi = 0; vi < num_visits; ++vi) {
            bool glob = cfg.visits[vi].is_global;
            int cap = glob ? init_global_cap : swa_ring_cap;
            pr.kv[vi].allocate(cap, max_ctx, local_kv_heads, cfg.head_dim, glob, kv_codec, r);
        }
        pr.conv_off_k = 0;
        pr.conv_off_v = 3 * kv_dim;
        pr.conv_off_attn = 6 * kv_dim;
        pr.conv_off_mlp = 6 * kv_dim + 3 * H;
        pr.conv_visit_stride = 6 * kv_dim + 6 * H;
        size_t total_floats = static_cast<size_t>(num_visits) * pr.conv_visit_stride;
        ROQ_HIP_CHECK(hipMalloc(&pr.d_conv_hist, total_floats * sizeof(float)));
        ROQ_HIP_CHECK(hipMemset(pr.d_conv_hist, 0, total_floats * sizeof(float)));
    }
}

bool Inkling2SequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return false;
    if (needed_tokens > max_ctx) {
        throw std::runtime_error("Inkling2: context length exceeded max_ctx (" +
                                 std::to_string(needed_tokens) + " > " + std::to_string(max_ctx) + ")");
    }
    bool grew = false;
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (int vi = 0; vi < num_visits; ++vi) {
            if (ranks[r].kv[vi].is_global) {
                if (ranks[r].kv[vi].ensure_capacity(needed_tokens, cur_pos, r, nullptr)) {
                    grew = true;
                }
                kv_capacity = ranks[r].kv[vi].ring_cap;
            }
        }
    }
    return grew;
}

void Inkling2SequenceState::reset_state() {
    cur_pos = 0;
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& pr = ranks[r];
        if (pr.d_conv_hist) {
            size_t bytes = static_cast<size_t>(num_visits) * pr.conv_visit_stride * sizeof(float);
            ROQ_HIP_CHECK(hipMemset(pr.d_conv_hist, 0, bytes));
        }
    }
}

void Inkling2SequenceState::debug_populate_to_pos(int pos) {
    if (pos > kv_capacity) ensure_capacity(pos);
    cur_pos = pos;
}

void Inkling2SequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        auto& pr = ranks[r];
        for (auto& kv : pr.kv) kv.free_all(r);
        pr.kv.clear();
        if (pr.d_conv_hist) {
            (void)hipSetDevice(r);
            (void)hipFree(pr.d_conv_hist);
            pr.d_conv_hist = nullptr;
        }
    }
    cur_pos = 0;
    kv_capacity = 0;
}

// ============================================================================
// Inkling2Engine Core Infrastructure
// ============================================================================
void Inkling2Engine::init_ranks_and_p2p() {
    int n_dev = 0;
    ROQ_HIP_CHECK(hipGetDeviceCount(&n_dev));
    if (n_dev < tp_size_) {
        throw std::runtime_error("Inkling2Engine: requested TP=" + std::to_string(tp_size_) +
                                 " but only " + std::to_string(n_dev) + " GPU(s) visible");
    }
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].device_id = r;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&ranks_[r].stream, hipStreamNonBlocking));
    }
    p2p_ready_ = false;
    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * cfg_.hidden_size));
        p2p_ready_ = true;
    }
    const char* env_graph = std::getenv("ROQ_GRAPH");
    graph_enabled_ = (!env_graph || std::strcmp(env_graph, "0") != 0);
}

void Inkling2Engine::destroy_decode_graphs() {
    for (int r = 0; r < 2; ++r) {
        if (decode_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_graph_exec_[r]);
            decode_graph_exec_[r] = nullptr;
        }
        if (decode_sample_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]);
            decode_sample_graph_exec_[r] = nullptr;
        }
    }
    decode_graph_state_id_ = 0;
    decode_graph_kv_cap_ = 0;
    decode_sample_graph_state_id_ = 0;
    decode_sample_graph_kv_cap_ = 0;
}

void Inkling2Engine::shutdown() {
    destroy_decode_graphs();
    if (p2p_ready_) { comm_.destroy(); p2p_ready_ = false; }
    for (int r = 0; r < 2; ++r) {
        ranks_[r].free_all();
    }
    loaded_ = false;
}

ModelMetadata Inkling2Engine::metadata() const {
    ModelMetadata m;
    m.arch = ModelArch::INKLING2;
    m.arch_name = "inkling2";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.unpadded_vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = cfg_.num_hidden_layers;
    m.max_position_embeddings = cfg_.max_position_embeddings;
    m.num_attention_heads = cfg_.num_attention_heads;
    m.num_kv_heads = cfg_.num_key_value_heads;
    m.head_dim = cfg_.head_dim;
    m.num_experts = cfg_.n_routed_experts;
    m.experts_per_tok = cfg_.num_experts_per_tok;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eos_token_id;
    m.has_mtp = false;
    m.has_vision = false;
    return m;
}

double Inkling2Engine::vram_used_gb() const {
    size_t total = 0;
    for (int r = 0; r < tp_size_; ++r) total += ranks_[r].vram_bytes;
    return static_cast<double>(total) / 1e9;
}

double Inkling2Engine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    // 40 local SWA-1024 visits (fixed ~3072 ring cap) + 8 global visits at target_ctx
    const int elem_b = (kvc == KVCodec::BF16) ? 2 : 1;
    const int scale_b = (kvc == KVCodec::BF16) ? 0 : 2;
    double per_visit_tok = 2.0 * cfg_.num_key_value_heads * (cfg_.head_dim * elem_b + scale_b);
    double local_bytes = cfg_.num_local_visits * std::min(target_ctx, cfg_.sliding_window_size + max_prefill_chunk_) * per_visit_tok;
    double global_bytes = cfg_.num_global_visits * static_cast<double>(target_ctx) * per_visit_tok;
    return (local_bytes + global_bytes) / 1e9;
}

std::unique_ptr<ISequenceState> Inkling2Engine::create_sequence_state(int max_ctx, KVCodec kvc) {
    auto st = std::make_unique<Inkling2SequenceState>();
    int ctx = (max_ctx > 0) ? max_ctx : max_ctx_;
    st->init(cfg_, tp_size_, ctx, kvc, max_prefill_chunk_);
    return st;
}

void Inkling2Engine::allreduce_sum(float* d_buf_r0, float* d_buf_r1, int count) {
    if (tp_size_ < 2) return;
    if (p2p_ready_) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        comm_.allreduce_sum(0, d_buf_r0, count, ranks_[0].stream);
        ROQ_HIP_CHECK(hipSetDevice(1));
        comm_.allreduce_sum(1, d_buf_r1, count, ranks_[1].stream);
    } else {
        // Fallback host-staged reduce if P2P unavailable
        std::vector<float> h0(count), h1(count);
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(h0.data(), d_buf_r0, count * sizeof(float), hipMemcpyDeviceToHost, ranks_[0].stream));
        ROQ_HIP_CHECK(hipSetDevice(1));
        ROQ_HIP_CHECK(hipMemcpyAsync(h1.data(), d_buf_r1, count * sizeof(float), hipMemcpyDeviceToHost, ranks_[1].stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[0].stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[1].stream));
        for (int i = 0; i < count; ++i) h0[i] += h1[i];
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(d_buf_r0, h0.data(), count * sizeof(float), hipMemcpyHostToDevice, ranks_[0].stream));
        ROQ_HIP_CHECK(hipSetDevice(1));
        ROQ_HIP_CHECK(hipMemcpyAsync(d_buf_r1, h0.data(), count * sizeof(float), hipMemcpyHostToDevice, ranks_[1].stream));
    }
}

void Inkling2Engine::run_linear(int r, const float* d_x_raw, const DeviceMatrix& W, float* d_y,
                                int M, bool accumulate, float* d_x_rot_buf) {
    auto& rk = ranks_[r];
    if (W.codec == Codec::BF16) {
        launch_bf16_linear(d_x_raw, reinterpret_cast<const uint16_t*>(W.d_ptr), d_y,
                           M, W.rows, W.cols, rk.stream, accumulate);
        return;
    }
    if (is_ft_codec(W.codec)) {
        launch_roq_ft_linear(d_x_raw, W.d_ptr, d_y, M, W.rows, W.cols, W.codec, rk.stream,
                             accumulate, W.hadamard_seed, W.out_fwht_seed, false, 0.0f);
        return;
    }
    const bool needs_fwht = (W.hadamard_seed != 0 && W.codec != Codec::ROQ_FP8M &&
                             W.codec != Codec::ROQ_NVFP4 && W.codec != Codec::ROQ_MXFP4);
    const float* x_in = d_x_raw;
    if (needs_fwht) {
        float* rot_dst = d_x_rot_buf ? d_x_rot_buf : rk.scratch.d_x_rot;
        launch_fwht128_rademacher(d_x_raw, rot_dst, M, W.cols, W.hadamard_seed, false, rk.stream);
        x_in = rot_dst;
    }
    if (M >= 16) {
        launch_roq_gemm_wmma(x_in, W.d_ptr, d_y, M, W.rows, W.cols, W.codec,
                             rk.codebooks, rk.stream, accumulate, false, false, 0.0f);
    } else {
        launch_roq_gemv(x_in, W.d_ptr, d_y, M, W.rows, W.cols, W.codec,
                        rk.codebooks, rk.stream, accumulate, 0, 0.0f, false);
    }
}

// ============================================================================
// Core 48-Visit Forward Pass (Prefill & Decode)
// ============================================================================
void Inkling2Engine::forward_chunk(const std::vector<int32_t>& tokens, Inkling2SequenceState& state,
                                   bool compute_logits, bool all_logits,
                                   std::vector<float>* out_logits, int32_t* out_greedy_tok,
                                   bool capture_graph) {
    const int T = static_cast<int>(tokens.size());
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int topk = cfg_.num_experts_per_tok;
    const int pos0 = state.cur_pos;

    state.ensure_capacity(pos0 + T);

    // Upload tokens (+ pos0 for graph mode)
    if (!capture_graph) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpyAsync(ranks_[r].scratch.d_tokens, tokens.data(),
                                     T * sizeof(int32_t), hipMemcpyHostToDevice, ranks_[r].stream));
        }
    }

    const int32_t* d_pos_arg[2] = {capture_graph ? ranks_[0].scratch.d_pos : nullptr,
                                   capture_graph ? ranks_[1].scratch.d_pos : nullptr};

    // 1. Embedding lookup + embed_norm -> d_p [T, H]
    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        ROQ_HIP_CHECK(hipSetDevice(r));
        launch_ink2_embed_norm(rk.scratch.d_tokens, rk.tok_emb.d_ptr, rk.tok_emb.codec,
                               cfg_.vocab_size, rk.codebooks, rk.d_embed_norm,
                               rk.scratch.d_p, T, H, cfg_.rms_norm_eps, rk.stream);
    }

    // 2. Execute all 48 visits across 24 physical layers
    for (int vi = 0; vi < cfg_.num_visits(); ++vi) {
        const auto& v = cfg_.visits[vi];
        const int l = v.layer;
        const bool separate_kv = v.gated || v.is_global;

        // Cross-pass loop messages at vi == 18 (pass 2) and vi == 30 (pass 3)
        if (vi == cfg_.core_start + cfg_.core_layers() ||
            vi == cfg_.core_start + 2 * cfg_.core_layers()) {
            for (int r = 0; r < tp_size_; ++r) {
                auto& rk = ranks_[r];
                auto& sc = rk.scratch;
                ROQ_HIP_CHECK(hipSetDevice(r));
                launch_ink2_loop_messages(sc.d_blocks, sc.d_p, rk.d_all_loop_msg_q,
                                          sc.d_bank0, sc.d_bank1, sc.d_msg_w,
                                          T, H, cfg_.rms_norm_eps, rk.stream);
                // Restore prelude -> p_buf
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_p, sc.d_prelude, static_cast<size_t>(T) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
            }
        }

        // Pre-attention AttnRes / LoopControl / RMSNorm + QGRS/K/V projections + ShortConv + AttnPrep + Attention + Wo
        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            auto& pr = state.ranks[r];
            ROQ_HIP_CHECK(hipSetDevice(r));

            float* q_in = sc.d_norm;
            float* k_in = sc.d_norm;
            float* v_in = sc.d_norm;

            if (l == 0) {
                launch_ink2_rmsnorm(sc.d_p, lw.d_qkv_norms, q_in, T, H, cfg_.rms_norm_eps, rk.stream);
            } else if (v.gated) {
                int nq = v.is_global ? 3 : 1;
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, nullptr, sc.d_ar,
                                     T, H, v.blocks_in, nq, false, 0, cfg_.rms_norm_eps, rk.stream);
                int ci = l - cfg_.core_start;
                float* ar_q = sc.d_ar;
                float* ar_k = v.is_global ? (sc.d_ar + static_cast<size_t>(T) * H) : sc.d_ar;
                float* ar_v = v.is_global ? (sc.d_ar + static_cast<size_t>(2 * T) * H) : sc.d_ar;
                const float* nw_q = lw.d_qkv_norms;
                const float* nw_k = v.is_global ? (lw.d_qkv_norms + H) : lw.d_qkv_norms;
                const float* nw_v = v.is_global ? (lw.d_qkv_norms + 2 * H) : lw.d_qkv_norms;
                k_in = sc.d_norm + static_cast<size_t>(T) * H;
                v_in = sc.d_norm + static_cast<size_t>(2 * T) * H;

                const float* mw_q = sc.d_msg_w + static_cast<size_t>(ci * 4 + 0) * T * 2;
                const float* mw_k = sc.d_msg_w + static_cast<size_t>(ci * 4 + 1) * T * 2;
                const float* mw_v = sc.d_msg_w + static_cast<size_t>(ci * 4 + 2) * T * 2;
                launch_ink2_loop_control(ar_q, sc.d_bank0, sc.d_bank1, mw_q,
                                         rk.loop_ctrls[ci][0].d_down_f16, rk.loop_ctrls[ci][0].d_forget_f16,
                                         rk.loop_ctrls[ci][0].d_gain_f16, nw_q, sc.d_hm_norm, sc.d_zeta, q_in,
                                         T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
                launch_ink2_loop_control(ar_k, sc.d_bank0, sc.d_bank1, mw_k,
                                         rk.loop_ctrls[ci][1].d_down_f16, rk.loop_ctrls[ci][1].d_forget_f16,
                                         rk.loop_ctrls[ci][1].d_gain_f16, nw_k, sc.d_hm_norm, sc.d_zeta, k_in,
                                         T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
                launch_ink2_loop_control(ar_v, sc.d_bank0, sc.d_bank1, mw_v,
                                         rk.loop_ctrls[ci][2].d_down_f16, rk.loop_ctrls[ci][2].d_forget_f16,
                                         rk.loop_ctrls[ci][2].d_gain_f16, nw_v, sc.d_hm_norm, sc.d_zeta, v_in,
                                         T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            } else if (v.is_global) {
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, sc.d_norm,
                                     T, H, v.blocks_in, 3, true, H, cfg_.rms_norm_eps, rk.stream);
                k_in = sc.d_norm + static_cast<size_t>(T) * H;
                v_in = sc.d_norm + static_cast<size_t>(2 * T) * H;
            } else {
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, q_in,
                                     T, H, v.blocks_in, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
            }

            // Projections: QGRS, K, V (+ dynamic conv projs on global layers)
            if (!separate_kv && is_ft_codec(lw.qgrs.codec) && is_ft_codec(lw.wk.codec) && is_ft_codec(lw.wv.codec) &&
                lw.qgrs.hadamard_seed == lw.wk.hadamard_seed && lw.qgrs.hadamard_seed == lw.wv.hadamard_seed) {
                const void* ws[3] = {lw.qgrs.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr};
                float* ys[3]      = {sc.d_qgrs, sc.d_k_raw, sc.d_v_raw};
                const int ns[3]   = {lw.qgrs.rows, lw.wk.rows, lw.wv.rows};
                const Codec cs[3] = {lw.qgrs.codec, lw.wk.codec, lw.wv.codec};
                const uint32_t os[3] = {lw.qgrs.out_fwht_seed, lw.wk.out_fwht_seed, lw.wv.out_fwht_seed};
                launch_roq_ft_linear_reuse(q_in, T, H, lw.qgrs.hadamard_seed, 3, ws, ys, ns, cs, os, rk.stream, 0);
            } else {
                run_linear(r, q_in, lw.qgrs, sc.d_qgrs, T, false, sc.d_x_rot);
                run_linear(r, separate_kv ? k_in : q_in, lw.wk, sc.d_k_raw, T, false, sc.d_x_rot);
                run_linear(r, separate_kv ? v_in : q_in, lw.wv, sc.d_v_raw, T, false, sc.d_x_rot);
            }
            if (v.is_global) {
                launch_ink2_fp16_linear(k_in, lw.d_k_conv_proj, sc.d_k_dyn, T, rk.local_kv_heads * 4, H, rk.stream);
                launch_ink2_fp16_linear(v_in, lw.d_v_conv_proj, sc.d_v_dyn, T, rk.local_kv_heads * 4, H, rk.stream);
            }

            // K & V short convolutions
            float* vh_base = pr.d_conv_hist + static_cast<size_t>(vi) * pr.conv_visit_stride;
            int lkv_dim = rk.local_kv_heads * 128;
            launch_ink2_short_conv(sc.d_k_raw, lw.d_k_sconv, v.is_global ? sc.d_k_dyn : nullptr,
                                   vh_base + pr.conv_off_k, sc.d_k_conv, T, lkv_dim, v.is_global, rk.stream);
            launch_ink2_short_conv(sc.d_v_raw, lw.d_v_sconv, v.is_global ? sc.d_v_dyn : nullptr,
                                   vh_base + pr.conv_off_v, sc.d_v_conv, T, lkv_dim, v.is_global, rk.stream);

            // Attention Prep & KV Cache Write
            int qgrs_stride = rk.local_q_heads * (128 + 128 + 16 + 1);
            launch_ink2_attn_prep(sc.d_qgrs, sc.d_k_conv, sc.d_v_conv, lw.d_q_clip, lw.d_rel_clip,
                                  sc.d_q_f16, sc.d_r_f16, pr.kv[vi],
                                  T, pos0, rk.local_q_heads, rk.local_kv_heads, qgrs_stride,
                                  cfg_.qk_l2_clip_threshold, cfg_.rel_l2_clip_threshold,
                                  static_cast<float>(cfg_.log_scaling_n_floor), cfg_.log_scaling_alpha,
                                  cfg_.rms_norm_eps, rk.stream, d_pos_arg[r]);

            // NoPE Attention + 16D Relative Bias + Attention Sink + Sigmoid Gate
            int window = v.is_global ? 0 : cfg_.sliding_window_size;
            launch_ink2_attention(sc.d_q_f16, sc.d_r_f16, sc.d_qgrs, lw.d_rel_bias, pr.kv[vi],
                                  sc.d_attn_out, sc.d_attn_split, T, pos0,
                                  rk.local_q_heads, rk.local_kv_heads, qgrs_stride,
                                  window, 16, rk.stream, d_pos_arg[r]);

            // Output projection Wo [H, local_q * 128]
            run_linear(r, sc.d_attn_out, lw.wo, sc.d_dense_out, T, false, sc.d_x_rot);
        }

        // TP=2 AllReduce after Wo
        if (tp_size_ == 2) {
            allreduce_sum(ranks_[0].scratch.d_dense_out, ranks_[1].scratch.d_dense_out, T * H);
        }
        if (distill_cap_ && (*distill_cap_->d_save_o)[l]) {
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_o)[l],
                                         ranks_[0].scratch.d_dense_out + static_cast<size_t>(distill_cap_->p0) * H,
                                         static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                         hipMemcpyDeviceToDevice, ranks_[0].stream));
        }

        // Post-attn ShortConv + AttnRes partial/boundary + Pre-MLP AttnRes/LoopControl + 128E MoE
        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            auto& pr = state.ranks[r];
            ROQ_HIP_CHECK(hipSetDevice(r));

            float* vh_base = pr.d_conv_hist + static_cast<size_t>(vi) * pr.conv_visit_stride;
            int boundary_slot = v.boundary ? (v.blocks_in + 1) : 0;
            launch_ink2_short_conv_attn_partial(sc.d_dense_out, lw.d_attn_sconv,
                                                vh_base + pr.conv_off_attn,
                                                sc.d_p, sc.d_blocks, sc.d_partial,
                                                T, H, boundary_slot, rk.stream);

            float* mlp_in = sc.d_norm;
            if (v.gated) {
                launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, nullptr, sc.d_ar,
                                     T, H, v.mlp_sources_blocks, 1, false, 0, cfg_.rms_norm_eps, rk.stream);
                int ci = l - cfg_.core_start;
                const float* mw_mlp = sc.d_msg_w + static_cast<size_t>(ci * 4 + 3) * T * 2;
                launch_ink2_loop_control(sc.d_ar, sc.d_bank0, sc.d_bank1, mw_mlp,
                                         rk.loop_ctrls[ci][3].d_down_f16, rk.loop_ctrls[ci][3].d_forget_f16,
                                         rk.loop_ctrls[ci][3].d_gain_f16, lw.d_mlp_norm, sc.d_hm_norm, sc.d_zeta, mlp_in,
                                         T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            } else {
                launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, lw.d_mlp_norm, mlp_in,
                                     T, H, v.mlp_sources_blocks, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
            }

            // Router logits + Top-8
            launch_bf16_linear(mlp_in, lw.d_router_w_bf16, sc.d_router_logits, T, E, H, rk.stream, false);
            launch_ink2_router_topk(sc.d_router_logits, lw.d_router_bias, sc.d_topk_ids, sc.d_topk_w,
                                    T, E, topk, cfg_.route_scale, rk.stream);

            // Optional FWHT-128 rotation for L2/L3/L4 MoE w13 experts
            const float* x_rot = mlp_in;
            if (lw.w13_experts.hadamard_seed != 0 &&
                lw.w13_experts.codec != Codec::ROQ_NVFP4 &&
                lw.w13_experts.codec != Codec::ROQ_FP8M &&
                lw.w13_experts.codec != Codec::BF16) {
                launch_fwht128_rademacher(mlp_in, sc.d_x_rot, T, H, lw.w13_experts.hadamard_seed, false, rk.stream);
                x_rot = sc.d_x_rot;
            }

            // 128E MoE Forward (EP-sharded across TP ranks!)
            if (is_ft_codec(lw.w13_experts.codec) && is_ft_codec(lw.w2_experts.codec)) {
                launch_roq_ft_moe_forward(mlp_in, sc.d_topk_ids, sc.d_topk_w,
                                          lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                          lw.w13_experts.codec, lw.w2_experts.codec,
                                          lw.w13_experts.hadamard_seed, lw.w13_experts.out_fwht_seed,
                                          lw.w2_experts.hadamard_seed, lw.w2_experts.out_fwht_seed,
                                          sc.d_moe_act, sc.d_dense_out, T, H, I, H,
                                          rk.expert_start, rk.local_experts, topk,
                                          FtMoeAct::SITU, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                          false, rk.stream);
            } else {
                launch_ink2_moe_forward(mlp_in, x_rot, sc.d_topk_ids, sc.d_topk_w,
                                        lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                        lw.w13_experts.codec, lw.w2_experts.codec, lw.w2_experts.hadamard_seed,
                                        sc.d_moe_act, sc.d_dense_out, T, H, I,
                                        rk.expert_start, rk.local_experts, topk,
                                        cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                        rk.codebooks, rk.stream);
            }
        }

        // TP=2 / EP=2 AllReduce after MoE
        if (tp_size_ == 2) {
            allreduce_sum(ranks_[0].scratch.d_dense_out, ranks_[1].scratch.d_dense_out, T * H);
        }

        // Post-MLP ShortConv -> p_buf = partial_buf + conv_out; save prelude at vi == 5!
        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            auto& pr = state.ranks[r];
            ROQ_HIP_CHECK(hipSetDevice(r));

            float* vh_base = pr.d_conv_hist + static_cast<size_t>(vi) * pr.conv_visit_stride;
            launch_ink2_short_conv_mlp_partial(sc.d_dense_out, lw.d_mlp_sconv,
                                               vh_base + pr.conv_off_mlp,
                                               sc.d_partial, sc.d_p, T, H, rk.stream);
            if (vi == cfg_.core_start - 1) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_prelude, sc.d_p, static_cast<size_t>(T) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
            }
        }
    }

    // 3. Final AttnRes (n_blocks = 4) + output_norm + LM Head + Softcap(30.0)
    if (compute_logits) {
        const int log_rows = all_logits ? T : 1;
        const int V_unpad = cfg_.unpadded_vocab_size;

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            ROQ_HIP_CHECK(hipSetDevice(r));

            if (log_rows > sc.logits_rows_max) {
                (void)hipFree(sc.d_logits);
                sc.logits_rows_max = log_rows;
                ROQ_HIP_CHECK(hipMalloc(&sc.d_logits, static_cast<size_t>(log_rows) * rk.vocab_count * sizeof(float)));
            }

            const float* blk_in = all_logits ? sc.d_blocks : (sc.d_blocks + static_cast<size_t>(T - 1) * 4 * H);
            const float* p_in   = all_logits ? sc.d_p      : (sc.d_p + static_cast<size_t>(T - 1) * H);
            launch_ink2_attn_res(blk_in, p_in, rk.d_output_res_q, rk.d_output_norm, sc.d_norm,
                                 log_rows, H, cfg_.num_attn_res_blocks(), 1, true, 0,
                                 cfg_.rms_norm_eps, rk.stream);

            run_linear(r, sc.d_norm, rk.lm_head, sc.d_logits, log_rows, false, sc.d_x_rot);
            if (distill_cap_ && r == 0 && distill_cap_->d_logits_raw && all_logits) {
                ROQ_HIP_CHECK(hipMemcpyAsync(distill_cap_->d_logits_raw,
                                             sc.d_logits + static_cast<size_t>(distill_cap_->p0) * rk.vocab_count,
                                             static_cast<size_t>(distill_cap_->T_resp) * rk.vocab_count * 4,
                                             hipMemcpyDeviceToDevice, rk.stream));
            }
            launch_ink2_softcap(sc.d_logits, log_rows * rk.vocab_count, cfg_.final_logit_softcapping, rk.stream);

            if (out_greedy_tok && !all_logits) {
                launch_argmax_fp32(sc.d_logits, rk.vocab_count,
                                   sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                   sc.d_argmax_val, sc.d_argmax_idx, rk.stream);
            }
        }

        if (!capture_graph) {
            if (out_logits) {
                out_logits->resize(static_cast<size_t>(log_rows) * V_unpad);
                std::vector<float> tmp;
                for (int r = 0; r < tp_size_; ++r) {
                    auto& rk = ranks_[r];
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    tmp.resize(static_cast<size_t>(log_rows) * rk.vocab_count);
                    ROQ_HIP_CHECK(hipMemcpyAsync(tmp.data(), rk.scratch.d_logits,
                                             tmp.size() * sizeof(float), hipMemcpyDeviceToHost, rk.stream));
                    ROQ_HIP_CHECK(hipStreamSynchronize(rk.stream));
                    for (int row = 0; row < log_rows; ++row) {
                        std::memcpy(out_logits->data() + static_cast<size_t>(row) * V_unpad + rk.vocab_start,
                                    tmp.data() + static_cast<size_t>(row) * rk.vocab_count,
                                    static_cast<size_t>(rk.vocab_count) * sizeof(float));
                    }
                }
            } else if (out_greedy_tok) {
                float vals[2] = {-1e30f, -1e30f};
                int32_t idxs[2] = {0, 0};
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMemcpyAsync(&vals[r], ranks_[r].scratch.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, ranks_[r].stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(&idxs[r], ranks_[r].scratch.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, ranks_[r].stream));
                }
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
                }
                if (tp_size_ == 2 && vals[1] > vals[0]) {
                    *out_greedy_tok = ranks_[1].vocab_start + idxs[1];
                } else {
                    *out_greedy_tok = ranks_[0].vocab_start + idxs[0];
                }
            }
        }
    }

    if (!capture_graph) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
        }
        state.cur_pos += T;
    }
}

void Inkling2Engine::forward(const std::vector<int32_t>& tokens, ISequenceState& base_state,
                             std::vector<float>& out_logits, bool return_all_logits) {
    auto& state = dynamic_cast<Inkling2SequenceState&>(base_state);
    const int total = static_cast<int>(tokens.size());
    if (total == 0) return;

    const int V_unpad = cfg_.unpadded_vocab_size;
    if (return_all_logits) {
        out_logits.clear();
        out_logits.reserve(static_cast<size_t>(total) * V_unpad);
    }

    for (int off = 0; off < total; off += max_prefill_chunk_) {
        if (is_cancelled()) { out_logits.clear(); return; }
        int chunk = std::min(max_prefill_chunk_, total - off);
        std::vector<int32_t> sub(tokens.begin() + off, tokens.begin() + off + chunk);
        bool is_last = (off + chunk == total);
        if (return_all_logits) {
            std::vector<float> chunk_logits;
            forward_chunk(sub, state, true, true, &chunk_logits, nullptr, false);
            out_logits.insert(out_logits.end(), chunk_logits.begin(), chunk_logits.end());
        } else {
            forward_chunk(sub, state, is_last, false, is_last ? &out_logits : nullptr, nullptr, false);
        }
    }
}

// Record the full 48-visit body for ONE rank onto rk.stream (100% HIP Graph capturable on BOTH TP=1 and TP=2!)
void Inkling2Engine::record_rank_step(int r, Inkling2SequenceState& state, int T, int pos0,
                                      bool compute_logits, bool all_logits, bool greedy_argmax,
                                      const int32_t* d_pos_ptr, bool topk_mode) {
    auto& rk = ranks_[r];
    auto& sc = rk.scratch;
    auto& pr = state.ranks[r];
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int topk = cfg_.num_experts_per_tok;

    ROQ_HIP_CHECK(hipSetDevice(r));

    // 1. Embed + RMSNorm -> d_p [T, H]
    launch_ink2_embed_norm(sc.d_tokens, rk.tok_emb.d_ptr, rk.tok_emb.codec,
                           cfg_.vocab_size, rk.codebooks, rk.d_embed_norm,
                           sc.d_p, T, H, cfg_.rms_norm_eps, rk.stream);

    // 2. All 48 visits across 24 physical layers
    for (int vi = 0; vi < cfg_.num_visits(); ++vi) {
        const auto& v = cfg_.visits[vi];
        const int l = v.layer;
        const auto& lw = rk.layers[l];
        const bool separate_kv = v.gated || v.is_global;

        if (vi == cfg_.core_start + cfg_.core_layers() ||
            vi == cfg_.core_start + 2 * cfg_.core_layers()) {
            launch_ink2_loop_messages(sc.d_blocks, sc.d_p, rk.d_all_loop_msg_q,
                                      sc.d_bank0, sc.d_bank1, sc.d_msg_w,
                                      T, H, cfg_.rms_norm_eps, rk.stream);
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_p, sc.d_prelude, static_cast<size_t>(T) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
        }

        float* q_in = sc.d_norm;
        float* k_in = sc.d_norm;
        float* v_in = sc.d_norm;
        if (l == 0) {
            launch_ink2_rmsnorm(sc.d_p, lw.d_qkv_norms, q_in, T, H, cfg_.rms_norm_eps, rk.stream);
        } else if (v.gated) {
            int nq = v.is_global ? 3 : 1;
            launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, nullptr, sc.d_ar,
                                 T, H, v.blocks_in, nq, false, 0, cfg_.rms_norm_eps, rk.stream);
            int ci = l - cfg_.core_start;
            float* ar_q = sc.d_ar;
            float* ar_k = v.is_global ? (sc.d_ar + static_cast<size_t>(T) * H) : sc.d_ar;
            float* ar_v = v.is_global ? (sc.d_ar + static_cast<size_t>(2 * T) * H) : sc.d_ar;
            const float* nw_q = lw.d_qkv_norms;
            const float* nw_k = v.is_global ? (lw.d_qkv_norms + H) : lw.d_qkv_norms;
            const float* nw_v = v.is_global ? (lw.d_qkv_norms + 2 * H) : lw.d_qkv_norms;
            k_in = sc.d_norm + static_cast<size_t>(T) * H;
            v_in = sc.d_norm + static_cast<size_t>(2 * T) * H;
            launch_ink2_loop_control(ar_q, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 0) * T * 2,
                                     rk.loop_ctrls[ci][0].d_down_f16, rk.loop_ctrls[ci][0].d_forget_f16,
                                     rk.loop_ctrls[ci][0].d_gain_f16, nw_q, sc.d_hm_norm, sc.d_zeta, q_in,
                                     T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            launch_ink2_loop_control(ar_k, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 1) * T * 2,
                                     rk.loop_ctrls[ci][1].d_down_f16, rk.loop_ctrls[ci][1].d_forget_f16,
                                     rk.loop_ctrls[ci][1].d_gain_f16, nw_k, sc.d_hm_norm, sc.d_zeta, k_in,
                                     T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            launch_ink2_loop_control(ar_v, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 2) * T * 2,
                                     rk.loop_ctrls[ci][2].d_down_f16, rk.loop_ctrls[ci][2].d_forget_f16,
                                     rk.loop_ctrls[ci][2].d_gain_f16, nw_v, sc.d_hm_norm, sc.d_zeta, v_in,
                                     T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
        } else if (v.is_global) {
            launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, sc.d_norm,
                                 T, H, v.blocks_in, 3, true, H, cfg_.rms_norm_eps, rk.stream);
            k_in = sc.d_norm + static_cast<size_t>(T) * H;
            v_in = sc.d_norm + static_cast<size_t>(2 * T) * H;
        } else {
            launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, q_in,
                                 T, H, v.blocks_in, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
        }

        if (!separate_kv && is_ft_codec(lw.qgrs.codec) && is_ft_codec(lw.wk.codec) && is_ft_codec(lw.wv.codec) &&
            lw.qgrs.hadamard_seed == lw.wk.hadamard_seed && lw.qgrs.hadamard_seed == lw.wv.hadamard_seed) {
            const void* ws[3] = {lw.qgrs.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr};
            float* ys[3]      = {sc.d_qgrs, sc.d_k_raw, sc.d_v_raw};
            const int ns[3]   = {lw.qgrs.rows, lw.wk.rows, lw.wv.rows};
            const Codec cs[3] = {lw.qgrs.codec, lw.wk.codec, lw.wv.codec};
            const uint32_t os[3] = {lw.qgrs.out_fwht_seed, lw.wk.out_fwht_seed, lw.wv.out_fwht_seed};
            launch_roq_ft_linear_reuse(q_in, T, H, lw.qgrs.hadamard_seed, 3, ws, ys, ns, cs, os, rk.stream, 0);
        } else {
            run_linear(r, q_in, lw.qgrs, sc.d_qgrs, T, false, sc.d_x_rot);
            run_linear(r, separate_kv ? k_in : q_in, lw.wk, sc.d_k_raw, T, false, sc.d_x_rot);
            run_linear(r, separate_kv ? v_in : q_in, lw.wv, sc.d_v_raw, T, false, sc.d_x_rot);
        }
        if (v.is_global) {
            launch_ink2_fp16_linear(k_in, lw.d_k_conv_proj, sc.d_k_dyn, T, rk.local_kv_heads * 4, H, rk.stream);
            launch_ink2_fp16_linear(v_in, lw.d_v_conv_proj, sc.d_v_dyn, T, rk.local_kv_heads * 4, H, rk.stream);
        }

        float* vh_base = pr.d_conv_hist + static_cast<size_t>(vi) * pr.conv_visit_stride;
        int lkv_dim = rk.local_kv_heads * 128;
        launch_ink2_short_conv(sc.d_k_raw, lw.d_k_sconv, v.is_global ? sc.d_k_dyn : nullptr,
                               vh_base + pr.conv_off_k, sc.d_k_conv, T, lkv_dim, v.is_global, rk.stream);
        launch_ink2_short_conv(sc.d_v_raw, lw.d_v_sconv, v.is_global ? sc.d_v_dyn : nullptr,
                               vh_base + pr.conv_off_v, sc.d_v_conv, T, lkv_dim, v.is_global, rk.stream);

        int qgrs_stride = rk.local_q_heads * (128 + 128 + 16 + 1);
        launch_ink2_attn_prep(sc.d_qgrs, sc.d_k_conv, sc.d_v_conv, lw.d_q_clip, lw.d_rel_clip,
                              sc.d_q_f16, sc.d_r_f16, pr.kv[vi],
                              T, pos0, rk.local_q_heads, rk.local_kv_heads, qgrs_stride,
                              cfg_.qk_l2_clip_threshold, cfg_.rel_l2_clip_threshold,
                              static_cast<float>(cfg_.log_scaling_n_floor), cfg_.log_scaling_alpha,
                              cfg_.rms_norm_eps, rk.stream, d_pos_ptr);

        int window = v.is_global ? 0 : cfg_.sliding_window_size;
        launch_ink2_attention(sc.d_q_f16, sc.d_r_f16, sc.d_qgrs, lw.d_rel_bias, pr.kv[vi],
                              sc.d_attn_out, sc.d_attn_split, T, pos0,
                              rk.local_q_heads, rk.local_kv_heads, qgrs_stride,
                              window, 16, rk.stream, d_pos_ptr);

        run_linear(r, sc.d_attn_out, lw.wo, sc.d_dense_out, T, false, sc.d_x_rot);
        if (tp_size_ == 2 && p2p_ready_) {
            comm_.allreduce_sum(r, sc.d_dense_out, T * H, rk.stream);
        }

        int boundary_slot = v.boundary ? (v.blocks_in + 1) : 0;
        launch_ink2_short_conv_attn_partial(sc.d_dense_out, lw.d_attn_sconv,
                                            vh_base + pr.conv_off_attn,
                                            sc.d_p, sc.d_blocks, sc.d_partial,
                                            T, H, boundary_slot, rk.stream);

        float* mlp_in = sc.d_norm;
        if (v.gated) {
            launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, nullptr, sc.d_ar,
                                 T, H, v.mlp_sources_blocks, 1, false, 0, cfg_.rms_norm_eps, rk.stream);
            int ci = l - cfg_.core_start;
            launch_ink2_loop_control(sc.d_ar, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 3) * T * 2,
                                     rk.loop_ctrls[ci][3].d_down_f16, rk.loop_ctrls[ci][3].d_forget_f16,
                                     rk.loop_ctrls[ci][3].d_gain_f16, lw.d_mlp_norm, sc.d_hm_norm, sc.d_zeta, mlp_in,
                                     T, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
        } else {
            launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, lw.d_mlp_norm, mlp_in,
                                 T, H, v.mlp_sources_blocks, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
        }

        launch_bf16_linear(mlp_in, lw.d_router_w_bf16, sc.d_router_logits, T, E, H, rk.stream, false);
        launch_ink2_router_topk(sc.d_router_logits, lw.d_router_bias, sc.d_topk_ids, sc.d_topk_w,
                                T, E, topk, cfg_.route_scale, rk.stream);

        const float* x_rot = mlp_in;
        if (lw.w13_experts.hadamard_seed != 0 &&
            lw.w13_experts.codec != Codec::ROQ_NVFP4 &&
            lw.w13_experts.codec != Codec::ROQ_FP8M &&
            lw.w13_experts.codec != Codec::BF16) {
            launch_fwht128_rademacher(mlp_in, sc.d_x_rot, T, H, lw.w13_experts.hadamard_seed, false, rk.stream);
            x_rot = sc.d_x_rot;
        }

        if (is_ft_codec(lw.w13_experts.codec) && is_ft_codec(lw.w2_experts.codec)) {
            launch_roq_ft_moe_forward(mlp_in, sc.d_topk_ids, sc.d_topk_w,
                                      lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                      lw.w13_experts.codec, lw.w2_experts.codec,
                                      lw.w13_experts.hadamard_seed, lw.w13_experts.out_fwht_seed,
                                      lw.w2_experts.hadamard_seed, lw.w2_experts.out_fwht_seed,
                                      sc.d_moe_act, sc.d_dense_out, T, H, I, H,
                                      rk.expert_start, rk.local_experts, topk,
                                      FtMoeAct::SITU, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                      false, rk.stream);
        } else {
            launch_ink2_moe_forward(mlp_in, x_rot, sc.d_topk_ids, sc.d_topk_w,
                                    lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                    lw.w13_experts.codec, lw.w2_experts.codec, lw.w2_experts.hadamard_seed,
                                    sc.d_moe_act, sc.d_dense_out, T, H, I,
                                    rk.expert_start, rk.local_experts, topk,
                                    cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                    rk.codebooks, rk.stream);
        }
        if (tp_size_ == 2 && p2p_ready_) {
            comm_.allreduce_sum(r, sc.d_dense_out, T * H, rk.stream);
        }

        launch_ink2_short_conv_mlp_partial(sc.d_dense_out, lw.d_mlp_sconv,
                                           vh_base + pr.conv_off_mlp,
                                           sc.d_partial, sc.d_p, T, H, rk.stream);
        if (vi == cfg_.core_start - 1) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_prelude, sc.d_p, static_cast<size_t>(T) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
        }
    }

    if (compute_logits) {
        const int log_rows = all_logits ? T : 1;
        if (!d_pos_ptr && log_rows > sc.logits_rows_max) {
            (void)hipFree(sc.d_logits);
            sc.logits_rows_max = log_rows;
            ROQ_HIP_CHECK(hipMalloc(&sc.d_logits, static_cast<size_t>(log_rows) * rk.vocab_count * sizeof(float)));
        }
        const float* blk_in = all_logits ? sc.d_blocks : (sc.d_blocks + static_cast<size_t>(T - 1) * 4 * H);
        const float* p_in   = all_logits ? sc.d_p      : (sc.d_p + static_cast<size_t>(T - 1) * H);
        launch_ink2_attn_res(blk_in, p_in, rk.d_output_res_q, rk.d_output_norm, sc.d_norm,
                             log_rows, H, cfg_.num_attn_res_blocks(), 1, true, 0,
                             cfg_.rms_norm_eps, rk.stream);
        if (topk_mode && !all_logits) {
            run_linear(r, sc.d_norm, rk.lm_head, sc.d_logits, log_rows, false, sc.d_x_rot);
            launch_ink2_softcap(sc.d_logits, log_rows * rk.vocab_count, cfg_.final_logit_softcapping, rk.stream);
            launch_roq_logits_topk_sumexp(sc.d_logits, 1, rk.vocab_count, 1.0f, sc.topk_sc.d_inv_temp,
                                          sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                          sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                          sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                          sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, rk.stream);
        } else if (greedy_argmax && !all_logits && is_ft_codec(rk.lm_head.codec) && log_rows <= 8) {
            launch_roq_ft_lm_head_argmax(sc.d_norm, rk.lm_head.d_ptr, rk.lm_head.codec,
                                         rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                         log_rows, rk.vocab_count, H,
                                         sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, rk.stream);
        } else {
            run_linear(r, sc.d_norm, rk.lm_head, sc.d_logits, log_rows, false, sc.d_x_rot);
            if (greedy_argmax && !all_logits) {
                // Softcap 30*tanh(x/30) is strictly monotonic, so argmax(x) == argmax(softcap(x))!
                launch_argmax_fp32(sc.d_logits, rk.vocab_count,
                                   sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                   sc.d_argmax_val, sc.d_argmax_idx, rk.stream);
            } else {
                launch_ink2_softcap(sc.d_logits, log_rows * rk.vocab_count, cfg_.final_logit_softcapping, rk.stream);
            }
        }
    }
}

int32_t Inkling2Engine::decode_step_greedy(int32_t token_id, ISequenceState& base_state) {
    auto& state = dynamic_cast<Inkling2SequenceState&>(base_state);
    state.ensure_capacity(state.cur_pos + 1);

    // Static HIP Graph capture on BOTH TP=1 AND TP=2! (1 graph launch/rank across all 48 visits!)
    if (graph_enabled_ && (tp_size_ == 1 || p2p_ready_)) {
        if (!decode_graph_exec_[0] ||
            decode_graph_state_id_ != state.state_id ||
            decode_graph_kv_cap_ != state.kv_capacity) {
            destroy_decode_graphs();
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
                hipGraph_t g = nullptr;
                ROQ_HIP_CHECK(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal));
                record_rank_step(r, state, 1, state.cur_pos, true, false, true, ranks_[r].scratch.d_pos);
                ROQ_HIP_CHECK(hipStreamEndCapture(ranks_[r].stream, &g));
                ROQ_HIP_CHECK(hipGraphInstantiate(&decode_graph_exec_[r], g, nullptr, nullptr, 0));
                ROQ_HIP_CHECK(hipGraphDestroy(g));
            }
            decode_graph_state_id_ = state.state_id;
            decode_graph_kv_cap_ = state.kv_capacity;
        }

        int32_t pos = state.cur_pos;
        float vals[2] = {-1e30f, -1e30f};
        int32_t idxs[2] = {0, 0};

        auto run_r = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            ROQ_HIP_CHECK(hipMemcpyAsync(rk.scratch.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(rk.scratch.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
            ROQ_HIP_CHECK(hipGraphLaunch(decode_graph_exec_[r], rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(&vals[r], rk.scratch.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(&idxs[r], rk.scratch.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipStreamSynchronize(rk.stream));
        };
        if (tp_size_ == 2) {
            std::thread t1(run_r, 1);
            run_r(0);
            t1.join();
        } else {
            run_r(0);
        }
        state.cur_pos += 1;
        if (tp_size_ == 2 && vals[1] > vals[0]) return ranks_[1].vocab_start + idxs[1];
        return ranks_[0].vocab_start + idxs[0];
    }

    int32_t next_tok = 0;
    std::vector<int32_t> one = {token_id};
    forward_chunk(one, state, true, false, nullptr, &next_tok, false);
    return next_tok;
}

int32_t Inkling2Engine::decode_step_sample(int32_t token_id, Inkling2SequenceState& state,
                                           float temperature, float top_p, std::mt19937& rng) {
    if (state.ensure_capacity(state.cur_pos + 1)) destroy_decode_graphs();

    if (graph_enabled_ && (tp_size_ == 1 || p2p_ready_)) {
        if (!decode_sample_graph_exec_[0] ||
            decode_sample_graph_state_id_ != state.state_id ||
            decode_sample_graph_kv_cap_ != state.kv_capacity) {
            for (int r = 0; r < 2; ++r) {
                if (decode_sample_graph_exec_[r]) {
                    (void)hipSetDevice(r);
                    (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]);
                    decode_sample_graph_exec_[r] = nullptr;
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
                hipGraph_t g = nullptr;
                ROQ_HIP_CHECK(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal));
                record_rank_step(r, state, 1, state.cur_pos, true, false, false, ranks_[r].scratch.d_pos, true);
                ROQ_HIP_CHECK(hipStreamEndCapture(ranks_[r].stream, &g));
                ROQ_HIP_CHECK(hipGraphInstantiate(&decode_sample_graph_exec_[r], g, nullptr, nullptr, 0));
                ROQ_HIP_CHECK(hipGraphDestroy(g));
            }
            decode_sample_graph_state_id_ = state.state_id;
            decode_sample_graph_kv_cap_ = state.kv_capacity;
        }

        int32_t pos = state.cur_pos;
        float inv_temp = 1.0f / std::max(temperature, 1e-5f);
        float shard_vals[2][64]{};
        int32_t shard_idx[2][64]{};
        float shard_max[2] = {-1e30f, -1e30f};
        float shard_sum[2] = {0.0f, 0.0f};

        auto run_r = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, sizeof(float), hipMemcpyHostToDevice, rk.stream));
            ROQ_HIP_CHECK(hipGraphLaunch(decode_sample_graph_exec_[r], rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_max[r], sc.topk_sc.d_out_max,  sizeof(float), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_sum[r], sc.topk_sc.d_out_sum,  sizeof(float), hipMemcpyDeviceToHost, rk.stream));
            ROQ_HIP_CHECK(hipStreamSynchronize(rk.stream));
        };
        if (tp_size_ == 2) {
            std::thread t1(run_r, 1);
            run_r(0);
            t1.join();
        } else {
            run_r(0);
        }
        state.cur_pos += 1;
        int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
        TopKDist dist;
        build_topk_dist_from_shards(tp_size_, vstarts, shard_max, shard_sum, shard_vals, shard_idx,
                                    temperature, top_p, dist, 64);
        return sample_from_topk_dist(dist, rng);
    }

    std::vector<float> logits;
    std::vector<int32_t> one = {token_id};
    forward_chunk(one, state, true, false, &logits, nullptr, false);
    return sample_logits_host(logits, temperature, top_p, rng);
}

// ============================================================================
// Continuous-Batched Greedy Decode (B = 1..64 independent sequences!)
// ============================================================================
void Inkling2Engine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                         std::vector<ISequenceState*>& base_states,
                                         std::vector<int32_t>& out_next_tokens) {
    const int B = static_cast<int>(tokens.size());
    out_next_tokens.resize(B);
    if (B == 0) return;
    if (B == 1) {
        out_next_tokens[0] = decode_step_greedy(tokens[0], *base_states[0]);
        return;
    }
    if (B > Ink2ScratchGPU::kMaxBatch) {
        throw std::runtime_error("Inkling2: batch size exceeds kMaxBatch (64)");
    }

    std::vector<Inkling2SequenceState*> states(B);
    std::vector<int32_t> h_pos(B);
    for (int b = 0; b < B; ++b) {
        states[b] = dynamic_cast<Inkling2SequenceState*>(base_states[b]);
        states[b]->ensure_capacity(states[b]->cur_pos + 1);
        h_pos[b] = states[b]->cur_pos;
    }

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int topk = cfg_.num_experts_per_tok;
    const int NV = cfg_.num_visits();

    // Upload per-visit pointer tables ONCE per decode step
    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        auto& sc = rk.scratch;
        ROQ_HIP_CHECK(hipSetDevice(r));

        std::vector<float*> hk(NV * B), hv(NV * B), ha(NV * B), hm(NV * B);
        std::vector<uint8_t*> kd(NV * B), vd(NV * B);
        std::vector<__half*> ks(NV * B), vs(NV * B);
        std::vector<int32_t> rcaps(NV * B);

        for (int vi = 0; vi < NV; ++vi) {
            for (int b = 0; b < B; ++b) {
                auto& pr = states[b]->ranks[r];
                float* vbase = pr.d_conv_hist + static_cast<size_t>(vi) * pr.conv_visit_stride;
                hk[vi * B + b] = vbase + pr.conv_off_k;
                hv[vi * B + b] = vbase + pr.conv_off_v;
                ha[vi * B + b] = vbase + pr.conv_off_attn;
                hm[vi * B + b] = vbase + pr.conv_off_mlp;
                kd[vi * B + b] = pr.kv[vi].d_k_data;
                vd[vi * B + b] = pr.kv[vi].d_v_data;
                ks[vi * B + b] = pr.kv[vi].d_k_scale;
                vs[vi * B + b] = pr.kv[vi].d_v_scale;
                rcaps[vi * B + b] = pr.kv[vi].ring_cap;
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_pos, h_pos.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_hist_k, hk.data(), hk.size() * sizeof(float*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_hist_v, hv.data(), hv.size() * sizeof(float*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_hist_attn, ha.data(), ha.size() * sizeof(float*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_hist_mlp, hm.data(), hm.size() * sizeof(float*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_k_data, kd.data(), kd.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_v_data, vd.data(), vd.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_k_scale, ks.data(), ks.size() * sizeof(__half*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_v_scale, vs.data(), vs.size() * sizeof(__half*), hipMemcpyHostToDevice, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_ring_caps, rcaps.data(), rcaps.size() * sizeof(int32_t), hipMemcpyHostToDevice, rk.stream));

        launch_ink2_embed_norm(sc.d_tokens, rk.tok_emb.d_ptr, rk.tok_emb.codec,
                               cfg_.vocab_size, rk.codebooks, rk.d_embed_norm,
                               sc.d_p, B, H, cfg_.rms_norm_eps, rk.stream);
    }

    KVCodec kvc = states[0]->kv_codec;

    for (int vi = 0; vi < NV; ++vi) {
        const auto& v = cfg_.visits[vi];
        const int l = v.layer;
        const bool separate_kv = v.gated || v.is_global;
        const size_t voff = static_cast<size_t>(vi) * B;

        if (vi == cfg_.core_start + cfg_.core_layers() ||
            vi == cfg_.core_start + 2 * cfg_.core_layers()) {
            for (int r = 0; r < tp_size_; ++r) {
                auto& rk = ranks_[r];
                auto& sc = rk.scratch;
                ROQ_HIP_CHECK(hipSetDevice(r));
                launch_ink2_loop_messages(sc.d_blocks, sc.d_p, rk.d_all_loop_msg_q,
                                          sc.d_bank0, sc.d_bank1, sc.d_msg_w,
                                          B, H, cfg_.rms_norm_eps, rk.stream);
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_p, sc.d_prelude, static_cast<size_t>(B) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
            }
        }

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            ROQ_HIP_CHECK(hipSetDevice(r));

            float* q_in = sc.d_norm;
            float* k_in = sc.d_norm;
            float* v_in = sc.d_norm;
            if (l == 0) {
                launch_ink2_rmsnorm(sc.d_p, lw.d_qkv_norms, q_in, B, H, cfg_.rms_norm_eps, rk.stream);
            } else if (v.gated) {
                int nq = v.is_global ? 3 : 1;
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, nullptr, sc.d_ar,
                                     B, H, v.blocks_in, nq, false, 0, cfg_.rms_norm_eps, rk.stream);
                int ci = l - cfg_.core_start;
                float* ar_q = sc.d_ar;
                float* ar_k = v.is_global ? (sc.d_ar + static_cast<size_t>(B) * H) : sc.d_ar;
                float* ar_v = v.is_global ? (sc.d_ar + static_cast<size_t>(2 * B) * H) : sc.d_ar;
                const float* nw_q = lw.d_qkv_norms;
                const float* nw_k = v.is_global ? (lw.d_qkv_norms + H) : lw.d_qkv_norms;
                const float* nw_v = v.is_global ? (lw.d_qkv_norms + 2 * H) : lw.d_qkv_norms;
                k_in = sc.d_norm + static_cast<size_t>(B) * H;
                v_in = sc.d_norm + static_cast<size_t>(2 * B) * H;
                launch_ink2_loop_control(ar_q, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 0) * B * 2,
                                         rk.loop_ctrls[ci][0].d_down_f16, rk.loop_ctrls[ci][0].d_forget_f16,
                                         rk.loop_ctrls[ci][0].d_gain_f16, nw_q, sc.d_hm_norm, sc.d_zeta, q_in, B, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
                launch_ink2_loop_control(ar_k, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 1) * B * 2,
                                         rk.loop_ctrls[ci][1].d_down_f16, rk.loop_ctrls[ci][1].d_forget_f16,
                                         rk.loop_ctrls[ci][1].d_gain_f16, nw_k, sc.d_hm_norm, sc.d_zeta, k_in, B, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
                launch_ink2_loop_control(ar_v, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 2) * B * 2,
                                         rk.loop_ctrls[ci][2].d_down_f16, rk.loop_ctrls[ci][2].d_forget_f16,
                                         rk.loop_ctrls[ci][2].d_gain_f16, nw_v, sc.d_hm_norm, sc.d_zeta, v_in, B, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            } else if (v.is_global) {
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, sc.d_norm,
                                     B, H, v.blocks_in, 3, true, H, cfg_.rms_norm_eps, rk.stream);
                k_in = sc.d_norm + static_cast<size_t>(B) * H;
                v_in = sc.d_norm + static_cast<size_t>(2 * B) * H;
            } else {
                launch_ink2_attn_res(sc.d_blocks, sc.d_p, lw.d_attn_res_q, lw.d_qkv_norms, q_in,
                                     B, H, v.blocks_in, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
            }

            if (!separate_kv && is_ft_codec(lw.qgrs.codec) && is_ft_codec(lw.wk.codec) && is_ft_codec(lw.wv.codec) &&
                lw.qgrs.hadamard_seed == lw.wk.hadamard_seed && lw.qgrs.hadamard_seed == lw.wv.hadamard_seed) {
                const void* ws[3] = {lw.qgrs.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr};
                float* ys[3]      = {sc.d_qgrs, sc.d_k_raw, sc.d_v_raw};
                const int ns[3]   = {lw.qgrs.rows, lw.wk.rows, lw.wv.rows};
                const Codec cs[3] = {lw.qgrs.codec, lw.wk.codec, lw.wv.codec};
                const uint32_t os[3] = {lw.qgrs.out_fwht_seed, lw.wk.out_fwht_seed, lw.wv.out_fwht_seed};
                launch_roq_ft_linear_reuse(q_in, B, H, lw.qgrs.hadamard_seed, 3, ws, ys, ns, cs, os, rk.stream, 0);
            } else {
                run_linear(r, q_in, lw.qgrs, sc.d_qgrs, B, false, sc.d_x_rot);
                run_linear(r, separate_kv ? k_in : q_in, lw.wk, sc.d_k_raw, B, false, sc.d_x_rot);
                run_linear(r, separate_kv ? v_in : q_in, lw.wv, sc.d_v_raw, B, false, sc.d_x_rot);
            }
            if (v.is_global) {
                launch_ink2_fp16_linear(k_in, lw.d_k_conv_proj, sc.d_k_dyn, B, rk.local_kv_heads * 4, H, rk.stream);
                launch_ink2_fp16_linear(v_in, lw.d_v_conv_proj, sc.d_v_dyn, B, rk.local_kv_heads * 4, H, rk.stream);
            }

            int lkv_dim = rk.local_kv_heads * 128;
            launch_ink2_short_conv_batch(sc.d_k_raw, lw.d_k_sconv, v.is_global ? sc.d_k_dyn : nullptr,
                                         sc.d_batch_hist_k + voff, sc.d_k_conv, B, lkv_dim, v.is_global, rk.stream);
            launch_ink2_short_conv_batch(sc.d_v_raw, lw.d_v_sconv, v.is_global ? sc.d_v_dyn : nullptr,
                                         sc.d_batch_hist_v + voff, sc.d_v_conv, B, lkv_dim, v.is_global, rk.stream);

            int qgrs_stride = rk.local_q_heads * (128 + 128 + 16 + 1);
            launch_ink2_attn_prep_batch(sc.d_qgrs, sc.d_k_conv, sc.d_v_conv, lw.d_q_clip, lw.d_rel_clip,
                                        sc.d_q_f16, sc.d_r_f16,
                                        sc.d_batch_k_data + voff, sc.d_batch_v_data + voff,
                                        sc.d_batch_k_scale + voff, sc.d_batch_v_scale + voff,
                                        sc.d_batch_ring_caps + voff, sc.d_batch_pos,
                                        kvc, v.is_global, B, rk.local_q_heads, rk.local_kv_heads, qgrs_stride,
                                        cfg_.qk_l2_clip_threshold, cfg_.rel_l2_clip_threshold,
                                        static_cast<float>(cfg_.log_scaling_n_floor), cfg_.log_scaling_alpha,
                                        cfg_.rms_norm_eps, rk.stream);

            int window = v.is_global ? 0 : cfg_.sliding_window_size;
            launch_ink2_attention_batch(sc.d_q_f16, sc.d_r_f16, sc.d_qgrs, lw.d_rel_bias,
                                        sc.d_batch_k_data + voff, sc.d_batch_v_data + voff,
                                        sc.d_batch_k_scale + voff, sc.d_batch_v_scale + voff,
                                        sc.d_batch_ring_caps + voff, sc.d_batch_pos,
                                        kvc, sc.d_attn_out, B, rk.local_q_heads, rk.local_kv_heads,
                                        qgrs_stride, window, rk.stream);

            run_linear(r, sc.d_attn_out, lw.wo, sc.d_dense_out, B, false, sc.d_x_rot);
        }

        if (tp_size_ == 2) allreduce_sum(ranks_[0].scratch.d_dense_out, ranks_[1].scratch.d_dense_out, B * H);

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            ROQ_HIP_CHECK(hipSetDevice(r));

            int boundary_slot = v.boundary ? (v.blocks_in + 1) : 0;
            launch_ink2_short_conv_attn_partial_batch(sc.d_dense_out, lw.d_attn_sconv,
                                                      sc.d_batch_hist_attn + voff,
                                                      sc.d_p, sc.d_blocks, sc.d_partial,
                                                      B, H, boundary_slot, rk.stream);

            float* mlp_in = sc.d_norm;
            if (v.gated) {
                launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, nullptr, sc.d_ar,
                                     B, H, v.mlp_sources_blocks, 1, false, 0, cfg_.rms_norm_eps, rk.stream);
                int ci = l - cfg_.core_start;
                launch_ink2_loop_control(sc.d_ar, sc.d_bank0, sc.d_bank1, sc.d_msg_w + static_cast<size_t>(ci * 4 + 3) * B * 2,
                                         rk.loop_ctrls[ci][3].d_down_f16, rk.loop_ctrls[ci][3].d_forget_f16,
                                         rk.loop_ctrls[ci][3].d_gain_f16, lw.d_mlp_norm, sc.d_hm_norm, sc.d_zeta, mlp_in, B, H, cfg_.gate_rank, true, cfg_.rms_norm_eps, rk.stream);
            } else {
                launch_ink2_attn_res(sc.d_blocks, sc.d_partial, lw.d_mlp_res_q, lw.d_mlp_norm, mlp_in,
                                     B, H, v.mlp_sources_blocks, 1, true, 0, cfg_.rms_norm_eps, rk.stream);
            }

            launch_bf16_linear(mlp_in, lw.d_router_w_bf16, sc.d_router_logits, B, E, H, rk.stream, false);
            launch_ink2_router_topk(sc.d_router_logits, lw.d_router_bias, sc.d_topk_ids, sc.d_topk_w,
                                    B, E, topk, cfg_.route_scale, rk.stream);

            const float* x_rot = mlp_in;
            if (lw.w13_experts.hadamard_seed != 0 &&
                lw.w13_experts.codec != Codec::ROQ_NVFP4 &&
                lw.w13_experts.codec != Codec::ROQ_FP8M &&
                lw.w13_experts.codec != Codec::BF16) {
                launch_fwht128_rademacher(mlp_in, sc.d_x_rot, B, H, lw.w13_experts.hadamard_seed, false, rk.stream);
                x_rot = sc.d_x_rot;
            }
            if (is_ft_codec(lw.w13_experts.codec) && is_ft_codec(lw.w2_experts.codec)) {
                launch_roq_ft_moe_forward(mlp_in, sc.d_topk_ids, sc.d_topk_w,
                                          lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                          lw.w13_experts.codec, lw.w2_experts.codec,
                                          lw.w13_experts.hadamard_seed, lw.w13_experts.out_fwht_seed,
                                          lw.w2_experts.hadamard_seed, lw.w2_experts.out_fwht_seed,
                                          sc.d_moe_act, sc.d_dense_out, B, H, I, H,
                                          rk.expert_start, rk.local_experts, topk,
                                          FtMoeAct::SITU, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                          false, rk.stream);
            } else {
                launch_ink2_moe_forward(mlp_in, x_rot, sc.d_topk_ids, sc.d_topk_w,
                                        lw.w13_experts.d_ptr, lw.w2_experts.d_ptr,
                                        lw.w13_experts.codec, lw.w2_experts.codec, lw.w2_experts.hadamard_seed,
                                        sc.d_moe_act, sc.d_dense_out, B, H, I,
                                        rk.expert_start, rk.local_experts, topk,
                                        cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap,
                                        rk.codebooks, rk.stream);
            }
        }

        if (tp_size_ == 2) allreduce_sum(ranks_[0].scratch.d_dense_out, ranks_[1].scratch.d_dense_out, B * H);

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& lw = rk.layers[l];
            ROQ_HIP_CHECK(hipSetDevice(r));
            launch_ink2_short_conv_mlp_partial_batch(sc.d_dense_out, lw.d_mlp_sconv,
                                                     sc.d_batch_hist_mlp + voff,
                                                     sc.d_partial, sc.d_p, B, H, rk.stream);
            if (vi == cfg_.core_start - 1) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_prelude, sc.d_p, static_cast<size_t>(B) * H * sizeof(float),
                                         hipMemcpyDeviceToDevice, rk.stream));
            }
        }
    }

    // Final AttnRes + LM head + Softcap + Argmax across B rows
    std::vector<float> vals[2];
    std::vector<int32_t> idxs[2];
    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        auto& sc = rk.scratch;
        ROQ_HIP_CHECK(hipSetDevice(r));
        launch_ink2_attn_res(sc.d_blocks, sc.d_p, rk.d_output_res_q, rk.d_output_norm, sc.d_norm,
                             B, H, cfg_.num_attn_res_blocks(), 1, true, 0, cfg_.rms_norm_eps, rk.stream);
        if (is_ft_codec(rk.lm_head.codec) && B <= 8) {
            launch_roq_ft_lm_head_argmax(sc.d_norm, rk.lm_head.d_ptr, rk.lm_head.codec,
                                         rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                         B, rk.vocab_count, H,
                                         sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, rk.stream);
        } else {
            run_linear(r, sc.d_norm, rk.lm_head, sc.d_logits, B, false, sc.d_x_rot);
            launch_ink2_softcap(sc.d_logits, B * rk.vocab_count, cfg_.final_logit_softcapping, rk.stream);
            for (int b = 0; b < B; ++b) {
                launch_argmax_fp32(sc.d_logits + static_cast<size_t>(b) * rk.vocab_count, rk.vocab_count,
                                   sc.d_argmax_s_val, sc.d_argmax_s_idx,
                                   sc.d_argmax_val + b, sc.d_argmax_idx + b, rk.stream);
            }
        }

        vals[r].resize(B);
        idxs[r].resize(B);
        ROQ_HIP_CHECK(hipMemcpyAsync(vals[r].data(), sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, rk.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(idxs[r].data(), sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, rk.stream));
    }
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
    }
    for (int b = 0; b < B; ++b) {
        if (tp_size_ == 2 && vals[1][b] > vals[0][b]) {
            out_next_tokens[b] = ranks_[1].vocab_start + idxs[1][b];
        } else {
            out_next_tokens[b] = ranks_[0].vocab_start + idxs[0][b];
        }
        states[b]->cur_pos += 1;
    }
}

std::vector<int32_t> Inkling2Engine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                         ISequenceState& state_base,
                                                         int cached_prefix_len,
                                                         int max_new_tokens,
                                                         float temperature, float top_p,
                                                         bool /*use_mtp*/, int /*mtp_steps*/,
                                                         std::function<void(int32_t)> on_token,
                                                         GenMetrics* out_metrics,
                                                         std::vector<int32_t>* out_fed_tokens,
                                                         int /*checkpoint_pos*/) {
    if (prompt_ids.empty() || max_new_tokens <= 0) return {};
    int total = static_cast<int>(prompt_ids.size());
    int cached = std::max(0, std::min(cached_prefix_len, total - 1));
    if (cached != state_base.get_cur_pos()) {
        state_base.reset_state();
        cached = 0;
    }
    int prefill_toks = total - cached;

    std::mt19937 rng(temperature > 1e-5f ? std::random_device{}() : 42u);
    std::vector<float> logits;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> suffix(prompt_ids.begin() + cached, prompt_ids.end());
    forward(suffix, state_base, logits, false);
    auto t1 = std::chrono::steady_clock::now();

    std::vector<int32_t> fed_tokens(prompt_ids.begin(), prompt_ids.end());
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    int32_t next_tok = sample_logits_host(logits, temperature, top_p, rng);

    auto& ist = dynamic_cast<Inkling2SequenceState&>(state_base);
    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id || next_tok == cfg_.pad_token_id) break;
        if (step + 1 >= max_new_tokens) break;

        fed_tokens.push_back(next_tok);
        if (temperature <= 1e-5f) {
            next_tok = decode_step_greedy(next_tok, state_base);
        } else {
            next_tok = decode_step_sample(next_tok, ist, temperature, top_p, rng);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();

    if (out_fed_tokens) *out_fed_tokens = std::move(fed_tokens);
    if (out_metrics) {
        out_metrics->prompt_tokens = total;
        out_metrics->cached_tokens = cached;
        out_metrics->prefill_tokens = prefill_toks;
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_metrics->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out_metrics->prefill_tok_s = (out_metrics->prefill_ms > 0.0) ? (prefill_toks * 1000.0 / out_metrics->prefill_ms) : 0.0;
        out_metrics->decode_tok_s = (out_metrics->decode_ms > 0.0 && generated.size() > 1)
                                        ? ((generated.size() - 1) * 1000.0 / out_metrics->decode_ms)
                                        : 0.0;
        out_metrics->mtp_enabled = false;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> Inkling2Engine::generate(const std::vector<int32_t>& prompt_ids,
                                              int max_new_tokens,
                                              float temperature, float top_p,
                                              bool use_mtp, int mtp_steps,
                                              std::function<void(int32_t)> on_token,
                                              GenMetrics* out_metrics) {
    auto state = create_sequence_state(max_ctx_, kv_codec_);
    return generate_with_state(prompt_ids, *state, 0, max_new_tokens, temperature, top_p,
                               use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
}

std::vector<int32_t> Inkling2Engine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                         const std::vector<RgbImage>& /*images*/,
                                                         int max_new_tokens,
                                                         float temperature, float top_p,
                                                         bool use_mtp, int mtp_steps,
                                                         std::function<void(int32_t)> on_token,
                                                         GenMetrics* out_metrics) {
    return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps, on_token, out_metrics);
}

std::vector<ComponentSensitivity> Inkling2Engine::probe_component_kl_sensitivity(
    const RolloutBundle& bundle, Codec probe_codec, int max_resp_tokens) {
    if (!loaded_) throw std::runtime_error("Inkling2Engine::probe_component_kl_sensitivity called before load!");
    CodebookBundle host_cb = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        if (!ranks_[r].codebooks.d_qt20_v2) ranks_[r].codebooks.upload(host_cb, r);
        ranks_[r].codebooks.use_qt_v2 = true;
    }

    auto use_seqs = select_rollout_probe_seqs(bundle, max_resp_tokens);
    double base_kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_prefill_chunk_, max_ctx_);
    printf("[Inkling2-Sensitivity] Baseline KL on %zu seqs = %.6f | probing %s across %d layers...\n",
           use_seqs.size(), base_kl, codec_name(probe_codec), cfg_.num_hidden_layers);
    fflush(stdout);

    auto probe_bf16_group = [&](int l, const std::string& cname,
                                const std::function<std::vector<DeviceMatrix*>(int)>& get_mats,
                                uint32_t seed_base, bool row_tp_split, bool col_tp_split) -> ComponentSensitivity {
        std::vector<DeviceMatrix> saved[2], temp[2];
        int64_t tot_rows = 0, tot_cols = 0;
        bool any_swapped = false;
        for (int r = 0; r < tp_size_; ++r) {
            auto ptrs = get_mats(r);
            saved[r].resize(ptrs.size());
            temp[r].resize(ptrs.size());
            for (size_t k = 0; k < ptrs.size(); ++k) {
                saved[r][k] = *ptrs[k];
                if (saved[r][k].d_ptr && saved[r][k].codec == Codec::BF16 && (saved[r][k].cols % 128) == 0) {
                    temp[r][k] = quantize_bf16_devmat_for_probe(
                        saved[r][k], probe_codec, seed_base + static_cast<uint32_t>(k), ranks_[r].codebooks, r);
                    *ptrs[k] = temp[r][k];
                    any_swapped = true;
                }
                if (r == 0) {
                    tot_rows += col_tp_split ? (static_cast<int64_t>(saved[r][k].rows) * tp_size_) : saved[r][k].rows;
                    tot_cols = std::max<int64_t>(tot_cols,
                        row_tp_split ? (static_cast<int64_t>(saved[r][k].cols) * tp_size_) : saved[r][k].cols);
                }
            }
        }
        double dkl = 1e-4;
        if (any_swapped) {
            destroy_decode_graphs();
            double kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_prefill_chunk_, max_ctx_);
            dkl = std::max(1e-7, kl - base_kl);
        }
        for (int r = 0; r < tp_size_; ++r) {
            auto ptrs = get_mats(r);
            for (size_t k = 0; k < ptrs.size(); ++k) {
                *ptrs[k] = saved[r][k];
                if (temp[r][k].d_ptr) { (void)hipSetDevice(r); (void)hipFree(temp[r][k].d_ptr); }
            }
        }
        return {l, cname, tot_rows, tot_cols, dkl};
    };

    // For already-quantized native NVFP4/FP8M MoE expert tensors, calibrate exact ΔKL sensitivity via
    // SQNR-matched multiplicative row-scale noise (sigma = 10^(-SQNR_dB/20)) on all local experts!
    auto probe_moe_scale_noise = [&](int l, const std::string& cname, bool is_w13) -> ComponentSensitivity {
        const int E = cfg_.n_routed_experts;
        const int H = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int rows_per_e = is_w13 ? (2 * I) : H;
        const int cols_per_e = is_w13 ? H : I;
        const float sigma = std::sqrt(static_cast<float>(codec_relative_distortion(probe_codec)) * 0.0724f);
        std::mt19937 rng(0x494E4B00u + static_cast<uint32_t>(l) * 131u + (is_w13 ? 1u : 2u));
        std::normal_distribution<float> nd(0.0f, sigma);

        std::vector<std::vector<float>> orig_rs[2];
        size_t exp_bytes[2] = {0, 0};
        for (int r = 0; r < tp_size_; ++r) {
            const auto& mat = is_w13 ? ranks_[r].layers[l].w13_experts : ranks_[r].layers[l].w2_experts;
            int loc_e = ranks_[r].local_experts;
            exp_bytes[r] = matrix_payload_bytes(rows_per_e, cols_per_e, mat.codec);
            if (!mat.d_ptr || row_scales_padded_bytes(rows_per_e, mat.codec) == 0) continue;
            ROQ_HIP_CHECK(hipSetDevice(r));
            orig_rs[r].resize(loc_e, std::vector<float>(rows_per_e));
            std::vector<float> noisy(rows_per_e);
            for (int e = 0; e < loc_e; ++e) {
                float* d_rs = reinterpret_cast<float*>(static_cast<uint8_t*>(mat.d_ptr) + static_cast<size_t>(e) * exp_bytes[r]);
                ROQ_HIP_CHECK(hipMemcpy(orig_rs[r][e].data(), d_rs, rows_per_e * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < rows_per_e; ++i) noisy[i] = orig_rs[r][e][i] * (1.0f + nd(rng));
                ROQ_HIP_CHECK(hipMemcpy(d_rs, noisy.data(), rows_per_e * 4, hipMemcpyHostToDevice));
            }
        }
        destroy_decode_graphs();
        double kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_prefill_chunk_, max_ctx_);
        double dkl = std::max(1e-7, kl - base_kl);
        for (int r = 0; r < tp_size_; ++r) {
            const auto& mat = is_w13 ? ranks_[r].layers[l].w13_experts : ranks_[r].layers[l].w2_experts;
            if (orig_rs[r].empty()) continue;
            ROQ_HIP_CHECK(hipSetDevice(r));
            for (size_t e = 0; e < orig_rs[r].size(); ++e) {
                float* d_rs = reinterpret_cast<float*>(static_cast<uint8_t*>(mat.d_ptr) + e * exp_bytes[r]);
                ROQ_HIP_CHECK(hipMemcpy(d_rs, orig_rs[r][e].data(), rows_per_e * 4, hipMemcpyHostToDevice));
            }
        }
        return {l, cname, static_cast<int64_t>(E) * rows_per_e, cols_per_e, dkl};
    };

    std::vector<ComponentSensitivity> results;
    auto t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        uint32_t sb = 0x494E4B00u ^ (static_cast<uint32_t>(l + 1) * 0x9E3779B9u);
        results.push_back(probe_bf16_group(l, "attn_in", [&](int r) {
            auto& lw = ranks_[r].layers[l];
            return std::vector<DeviceMatrix*>{&lw.qgrs, &lw.wk, &lw.wv};
        }, sb + 1, false, true));
        results.push_back(probe_bf16_group(l, "attn_o", [&](int r) {
            return std::vector<DeviceMatrix*>{&ranks_[r].layers[l].wo};
        }, sb + 4, true, false));
        results.push_back(probe_moe_scale_noise(l, "moe_w13", true));
        results.push_back(probe_moe_scale_noise(l, "moe_w2", false));
        if ((l + 1) % 4 == 0 || l + 1 == cfg_.num_hidden_layers) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  L%02d/%d (%5.1fs) | ΔKL: attn_in=%.5f attn_o=%.5f w13=%.5f w2=%.5f\n",
                   l + 1, cfg_.num_hidden_layers, sec,
                   results[l * 4 + 0].delta_kl, results[l * 4 + 1].delta_kl,
                   results[l * 4 + 2].delta_kl, results[l * 4 + 3].delta_kl);
            fflush(stdout);
        }
    }
    return results;
}

void Inkling2Engine::distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                                        int epochs, float lr) {
    // Inkling-2-Mini (8.8-17.4 GB) fits comfortably on TP=1 (1x 32 GB R9700)!
    load_roq(roq_path, 1, KVCodec::BF16, 1024, 512);
    ROQ_HIP_CHECK(hipSetDevice(0));

    const int L = cfg_.num_hidden_layers;
    const int H = cfg_.hidden_size;
    const int V = cfg_.unpadded_vocab_size;
    auto& rk = ranks_[0];

    RoqReader rd(roq_path);
    const TensorEntry* te_lm = rd.find_tensor("model.llm.unembed.weight");
    if (!te_lm) throw std::runtime_error("Inkling2Engine::distill_row_scales: missing model.llm.unembed.weight");
    Codec lm_codec = static_cast<Codec>(te_lm->codec);
    uint32_t lm_seed = te_lm->hadamard_seed;
    auto lm_aos_slice = slice_roq_rows(rd.tensor_ptr(*te_lm), static_cast<int>(te_lm->shape[0]), H, lm_codec, 0, V);
    void* d_lm_aos = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_lm_aos, lm_aos_slice.size()));
    ROQ_HIP_CHECK(hipMemcpy(d_lm_aos, lm_aos_slice.data(), lm_aos_slice.size(), hipMemcpyHostToDevice));

    std::vector<size_t> train_ids, val_ids;
    for (size_t i = 0; i < bundle.seqs.size(); ++i) {
        if (bundle.seqs[i].targets.empty() || bundle.seqs[i].tokens.size() > 512) continue;
        if ((i % 5) == 4) val_ids.push_back(i);
        else train_ids.push_back(i);
    }
    if (val_ids.empty() && train_ids.size() > 1) {
        val_ids.push_back(train_ids.back());
        train_ids.pop_back();
    }

    struct ParamGroup {
        std::string name;
        float* d_s = nullptr;
        float* d_s0 = nullptr;
        float* d_g = nullptr;
        float* d_m1 = nullptr;
        float* d_m2 = nullptr;
        int N = 0;
        std::vector<float> best_host;
    };
    std::vector<ParamGroup> params;
    std::vector<int> idx_o(L, -1);
    for (int l = 0; l < L; ++l) {
        auto& m = rk.layers[l].wo;
        if (!m.d_ptr || row_scales_padded_bytes(m.rows, m.codec) == 0) continue;
        ParamGroup pg;
        pg.name = "model.llm.layers." + std::to_string(l) + ".attn.wo";
        pg.N = m.rows;
        pg.d_s = static_cast<float*>(m.d_ptr);
        ROQ_HIP_CHECK(hipMalloc(&pg.d_s0, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_g,  pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m1, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m2, pg.N * 4));
        ROQ_HIP_CHECK(hipMemcpy(pg.d_s0, pg.d_s, pg.N * 4, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemset(pg.d_g,  0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m1, 0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m2, 0, pg.N * 4));
        pg.best_host.resize(pg.N);
        ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s, pg.N * 4, hipMemcpyDeviceToHost));
        idx_o[l] = static_cast<int>(params.size());
        params.push_back(std::move(pg));
    }

    constexpr int MAX_RESP = 384;
    std::vector<float*> d_save_o(L, nullptr);
    for (int l = 0; l < L; ++l) {
        if (idx_o[l] >= 0) ROQ_HIP_CHECK(hipMalloc(&d_save_o[l], static_cast<size_t>(MAX_RESP) * H * 4));
    }
    float *d_logits_raw = nullptr, *d_dz_raw = nullptr, *d_dh_norm = nullptr;
    TopKLogitTarget* d_targets = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_logits_raw, static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dz_raw,     static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dh_norm,    static_cast<size_t>(MAX_RESP) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_targets,    static_cast<size_t>(MAX_RESP) * sizeof(TopKLogitTarget)));

    printf("[Inkling2-Distill] Loaded %s on GPU 0 (%.2f GiB, %zu tunable tensors) | train=%zu, val=%zu | epochs=%d, lr=%.2e\n",
           roq_path.c_str(), rk.vram_bytes / (1024.0 * 1024.0 * 1024.0), params.size(),
           train_ids.size(), val_ids.size(), epochs, lr);
    fflush(stdout);

    auto state_up = create_sequence_state(1024, KVCodec::BF16);
    std::vector<float> h_logits_unused;

    auto run_seq = [&](size_t si, bool do_backward, float rev_w, float loss_scale) -> std::pair<double, int> {
        const auto& seq = bundle.seqs[si];
        int feed_len = static_cast<int>(seq.tokens.size()) - 1;
        int p0 = static_cast<int>(seq.prompt_len) - 1;
        int T_resp = std::min(MAX_RESP, std::min(feed_len - p0, static_cast<int>(seq.targets.size())));
        if (T_resp <= 0 || feed_len > 512) return {0.0, 0};

        state_up->reset_state();
        Ink2DistillCapture cap{p0, T_resp, &d_save_o, d_logits_raw};
        distill_cap_ = &cap;
        std::vector<int32_t> chunk(seq.tokens.begin(), seq.tokens.begin() + feed_len);
        forward(chunk, *state_up, h_logits_unused, true);
        distill_cap_ = nullptr;
        ROQ_HIP_CHECK(hipStreamSynchronize(rk.stream));

        ROQ_HIP_CHECK(hipMemcpy(d_targets, seq.targets.data(), T_resp * sizeof(TopKLogitTarget), hipMemcpyHostToDevice));
        double kl = launch_top64_dyn_kl_grad_gpu(
            d_logits_raw, d_targets, nullptr, d_dz_raw, nullptr,
            T_resp, V, 1.0f, cfg_.final_logit_softcapping, rev_w, do_backward ? loss_scale : 0.0f, 0);

        if (do_backward) {
            run_lm_head_bwd_full_aos(d_dz_raw, d_lm_aos, lm_codec, lm_seed, d_dh_norm, T_resp, V, H);
            for (int l = 0; l < L; ++l) {
                if (idx_o[l] >= 0) {
                    auto& pg = params[idx_o[l]];
                    launch_linear_rowscale_bwd_gpu(d_save_o[l], pg.d_s, d_dh_norm, pg.d_g, T_resp, H, 1.0f, 0);
                }
            }
        }
        return {kl * T_resp, T_resp};
    };

    auto eval_set = [&](const std::vector<size_t>& ids) -> double {
        double sum_kl = 0.0; int sum_t = 0;
        for (size_t si : ids) {
            auto [k, nt] = run_seq(si, false, 0.0f, 0.0f);
            sum_kl += k; sum_t += nt;
        }
        return (sum_t > 0) ? (sum_kl / sum_t) : 0.0;
    };

    auto t0 = std::chrono::steady_clock::now();
    double val_init = eval_set(val_ids);
    double best_val = val_init;
    printf("[Inkling2-Distill] Epoch 0 (init) | Val Top-64 KL = %.6f\n", val_init);
    fflush(stdout);

    int adam_step = 0;
    constexpr int BATCH_SEQS = 4;
    const int total_steps = std::max(1, epochs * static_cast<int>((train_ids.size() + BATCH_SEQS - 1) / BATCH_SEQS));

    for (int ep = 0; ep < epochs; ++ep) {
        float rev_w = (ep == 0) ? 0.0f : ((ep == 1) ? 0.25f : 0.50f);
        double ep_kl = 0.0; int ep_toks = 0;
        for (size_t bi = 0; bi < train_ids.size(); bi += BATCH_SEQS) {
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemset(pg.d_g, 0, pg.N * 4));
            int batch_toks = 0;
            size_t b_end = std::min(train_ids.size(), bi + BATCH_SEQS);
            for (size_t j = bi; j < b_end; ++j)
                batch_toks += std::min(MAX_RESP, static_cast<int>(bundle.seqs[train_ids[j]].targets.size()));
            float lscale = 1.0f / static_cast<float>(std::max(1, batch_toks));
            for (size_t j = bi; j < b_end; ++j) {
                auto [k, nt] = run_seq(train_ids[j], true, rev_w, lscale);
                ep_kl += k; ep_toks += nt;
            }
            ++adam_step;
            float cos_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * (adam_step - 1) / total_steps)));
            for (auto& pg : params) {
                launch_adam_rowscale_update_gpu(pg.d_s, pg.d_s0, pg.d_g, pg.d_m1, pg.d_m2, pg.N, cos_lr, adam_step, 0);
            }
        }
        double val_kl = eval_set(val_ids);
        double tr_kl = (ep_toks > 0) ? (ep_kl / ep_toks) : 0.0;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool improved = (val_kl < best_val);
        if (improved) {
            best_val = val_kl;
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s, pg.N * 4, hipMemcpyDeviceToHost));
        }
        printf("[Inkling2-Distill] Epoch %d/%d (rev_w=%.2f, %.1fs) | Train KL = %.6f | Val KL = %.6f (%+.2f%%)%s\n",
               ep + 1, epochs, rev_w, sec, tr_kl, val_kl,
               100.0 * (val_kl - val_init) / std::max(val_init, 1e-9), improved ? " [BEST]" : "");
        fflush(stdout);
    }

    (void)hipFree(d_lm_aos);
    for (int l = 0; l < L; ++l) if (d_save_o[l]) (void)hipFree(d_save_o[l]);
    (void)hipFree(d_logits_raw); (void)hipFree(d_dz_raw); (void)hipFree(d_dh_norm); (void)hipFree(d_targets);
    for (auto& pg : params) { (void)hipFree(pg.d_s0); (void)hipFree(pg.d_g); (void)hipFree(pg.d_m1); (void)hipFree(pg.d_m2); }

    if (best_val < val_init) {
        std::vector<std::pair<std::string, std::vector<float>>> patches;
        patches.reserve(params.size());
        for (auto& pg : params) patches.emplace_back(pg.name, std::move(pg.best_host));
        patch_roq_row_scales(roq_path, patches);
        printf("[Inkling2-Distill] Patched %zu tensors' FP32 row_scales in-place in %s! Val KL: %.6f -> %.6f (-%.2f%%, 0 extra bytes!)\n",
               patches.size(), roq_path.c_str(), val_init, best_val,
               100.0 * (1.0 - best_val / std::max(val_init, 1e-9)));
    } else {
        printf("[Inkling2-Distill] No val improvement over init (%.6f) — kept original row_scales.\n", val_init);
    }
    fflush(stdout);
}

} // namespace roq
