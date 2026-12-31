// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/runtime.h"
#include "roq/engine_common.h"
#include "roq/quantizer.h"
#include "roq/vision.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define ROQ_CPU_PAUSE() _mm_pause()
#else
#define ROQ_CPU_PAUSE() ((void)0)
#endif

namespace roq {

void DualRankRunner::start() {
    if (started_) return;
    stop_flag_.store(false, std::memory_order_release);
    started_ = true;
    worker_ = std::thread([this]() {
        uint64_t last_gen = 0;
        while (true) {
            uint64_t g = job_gen_.load(std::memory_order_acquire);
            if (g == last_gen) {
                // Spin briefly (~5ms) between back-to-back decode tokens for <100ns wakeup, then sleep!
                int spins = 0;
                while ((g = job_gen_.load(std::memory_order_acquire)) == last_gen &&
                       !stop_flag_.load(std::memory_order_acquire) && spins < 200000) {
                    ROQ_CPU_PAUSE();
                    ++spins;
                }
                if (g == last_gen) {
                    if (stop_flag_.load(std::memory_order_acquire)) break;
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_release);
                    cv_.wait(lk, [&]() {
                        return job_gen_.load(std::memory_order_acquire) != last_gen ||
                               stop_flag_.load(std::memory_order_acquire);
                    });
                    sleeping_.store(false, std::memory_order_release);
                    g = job_gen_.load(std::memory_order_acquire);
                    if (g == last_gen && stop_flag_.load(std::memory_order_acquire)) break;
                }
            }
            if (stop_flag_.load(std::memory_order_acquire) && g == last_gen) break;
            last_gen = g;
            worker_exc_ = nullptr;
            try {
                (*cur_fn_)(1);
            } catch (...) {
                worker_exc_ = std::current_exception();
            }
            done_gen_.store(g, std::memory_order_release);
        }
    });
}

void DualRankRunner::stop() {
    if (!started_) return;
    stop_flag_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_one();
    }
    if (worker_.joinable()) worker_.join();
    started_ = false;
}

void DualRankRunner::run_both(const std::function<void(int)>& fn) {
    if (!started_) start();
    cur_fn_ = &fn;
    uint64_t next_gen = job_gen_.load(std::memory_order_relaxed) + 1;
    job_gen_.store(next_gen, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_one();
    }
    std::exception_ptr main_exc = nullptr;
    try {
        fn(0);
    } catch (...) {
        main_exc = std::current_exception();
    }
    while (done_gen_.load(std::memory_order_acquire) < next_gen) {
        ROQ_CPU_PAUSE();
    }
    if (main_exc) std::rethrow_exception(main_exc);
    if (worker_exc_) std::rethrow_exception(worker_exc_);
}

void SequenceState::allocate(const Qwen4Config& cfg, int tp, KVCodec kvc, int max_context) {
    free_all();
    cfg_ref = &cfg;
    tp_size = tp;
    kv_codec = kvc;
    max_ctx = max_context;
    cur_pos = 0;
    ple_prev_tokens[0] = cfg.eos_token_id;
    ple_prev_tokens[1] = cfg.eos_token_id;

    int num_gdn = 0, num_qsa = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_full_attention(l)) ++num_qsa;
        else ++num_gdn;
    }

    int local_qkv = 8192 / tp;
    int local_vh  = cfg.linear_num_value_heads / tp;
    int local_kvh = cfg.num_key_value_heads / tp;

    for (int r = 0; r < tp; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        rank[r].d_gdn_conv.resize(num_gdn, nullptr);
        rank[r].d_gdn_ssm.resize(num_gdn, nullptr);
        for (int i = 0; i < num_gdn; ++i) {
            ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_conv[i], local_qkv * 3 * sizeof(float)));
            ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_ssm[i], local_vh * 128 * 128 * sizeof(float)));
        }
        rank[r].qsa_kv.resize(num_qsa);
        for (int i = 0; i < num_qsa; ++i) {
            rank[r].qsa_kv[i].allocate(max_ctx, kvc, local_kvh, cfg.head_dim, std::min(max_ctx, 16384));
        }
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_ple_conv, cfg.hc_hidden_size() * 9 * sizeof(float)));
        rank[r].mtp_kv.allocate(max_ctx, kvc, local_kvh, cfg.head_dim, std::min(max_ctx, 16384));
    }
    reset(cfg);
}

bool SequenceState::ensure_capacity(int needed_tokens) {
    bool resized = false;
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : rank[r].qsa_kv) {
            if (kv.ensure_capacity(needed_tokens, r)) resized = true;
        }
        if (rank[r].mtp_kv.ensure_capacity(needed_tokens, r)) resized = true;
    }
    if (resized) {
        ++kv_generation;
        if (needed_tokens > max_ctx) max_ctx = needed_tokens;
    }
    return resized;
}

void SequenceState::debug_populate_to_pos(int pos) {
    cur_pos = pos;
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (auto& kv : rank[r].qsa_kv) {
            kv.cur_tokens = pos;
            int num_blks = pos / 4;
            ROQ_HIP_CHECK(hipMemset(kv.d_idx_block_k_fp8, 0, static_cast<size_t>(num_blks) * 128));
            ROQ_HIP_CHECK(hipMemset(kv.d_idx_block_k_scale, 0, static_cast<size_t>(num_blks) * sizeof(__half)));
        }
    }
}

void SequenceState::reset(const Qwen4Config& cfg) {
    cur_pos = 0;
    mrope_delta = 0;
    mtp_synced = false;
    mtp_last_hidden[0].clear();
    mtp_last_hidden[1].clear();
    ple_prev_tokens[0] = cfg.eos_token_id;
    ple_prev_tokens[1] = cfg.eos_token_id;
    int local_qkv = 8192 / tp_size;
    int local_vh  = cfg.linear_num_value_heads / tp_size;

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (auto* p : rank[r].d_gdn_conv) ROQ_HIP_CHECK(hipMemset(p, 0, local_qkv * 3 * sizeof(float)));
        for (auto* p : rank[r].d_gdn_ssm)  ROQ_HIP_CHECK(hipMemset(p, 0, local_vh * 128 * 128 * sizeof(float)));
        for (auto& kv : rank[r].qsa_kv) {
            kv.cur_tokens = 0;
            ROQ_HIP_CHECK(hipMemset(kv.d_idx_tail_k, 0, 4 * 128 * sizeof(float)));
        }
        ROQ_HIP_CHECK(hipMemset(rank[r].d_ple_conv, 0, cfg.hc_hidden_size() * 9 * sizeof(float)));
        rank[r].mtp_kv.cur_tokens = 0;
    }
}

void SequenceState::ensure_mtp_snapshots(const Qwen4Config& cfg) {
    if (rank[0].mtp_snaps_allocated) return;
    int num_gdn = static_cast<int>(rank[0].d_gdn_conv.size());
    int local_qkv = 8192 / tp_size;
    int local_vh  = cfg.linear_num_value_heads / tp_size;
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        rank[r].d_gdn_conv_snaps.resize(num_gdn, nullptr);
        rank[r].d_gdn_ssm_snaps.resize(num_gdn, nullptr);
        for (int i = 0; i < num_gdn; ++i) {
            ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_conv_snaps[i],
                                    static_cast<size_t>(MAX_MTP_VERIFY) * local_qkv * 3 * sizeof(float)));
            ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_ssm_snaps[i],
                                    static_cast<size_t>(MAX_MTP_VERIFY) * local_vh * 128 * 128 * sizeof(float)));
        }
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_ple_conv_snaps,
                                static_cast<size_t>(MAX_MTP_VERIFY) * cfg.hc_hidden_size() * 9 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_conv_ptrs,      num_gdn * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_conv_snap_ptrs, num_gdn * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_ssm_ptrs,       num_gdn * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_gdn_ssm_snap_ptrs,  num_gdn * sizeof(float*)));
        ROQ_HIP_CHECK(hipMemcpy(rank[r].d_gdn_conv_ptrs,      rank[r].d_gdn_conv.data(),       num_gdn * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(rank[r].d_gdn_conv_snap_ptrs, rank[r].d_gdn_conv_snaps.data(), num_gdn * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(rank[r].d_gdn_ssm_ptrs,       rank[r].d_gdn_ssm.data(),        num_gdn * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(rank[r].d_gdn_ssm_snap_ptrs,  rank[r].d_gdn_ssm_snaps.data(),  num_gdn * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&rank[r].d_mtp_last_hidden,   static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(float)));
        ROQ_HIP_CHECK(hipMemset(rank[r].d_mtp_last_hidden, 0, static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(float)));
        rank[r].mtp_snaps_allocated = true;
    }
}

void SequenceState::restore_mtp_snapshot_rank_async(int r, const Qwen4Config& cfg, int snap_idx, hipStream_t s) {
    if (snap_idx < 0 || snap_idx >= MAX_MTP_VERIFY || !rank[r].mtp_snaps_allocated) return;
    const int local_qkv = 8192 / tp_size;
    const int local_vh  = cfg.linear_num_value_heads / tp_size;
    const size_t conv_elems = static_cast<size_t>(local_qkv) * 3;
    const size_t ssm_elems  = static_cast<size_t>(local_vh) * 128 * 128;
    const size_t ple_elems  = static_cast<size_t>(cfg.hc_hidden_size()) * 9;
    launch_restore_mtp_snapshot_all(rank[r].d_gdn_conv_ptrs, rank[r].d_gdn_conv_snap_ptrs,
                                    rank[r].d_gdn_ssm_ptrs,  rank[r].d_gdn_ssm_snap_ptrs,
                                    static_cast<int>(rank[r].d_gdn_conv.size()), conv_elems, ssm_elems,
                                    rank[r].d_ple_conv, rank[r].d_ple_conv_snaps, ple_elems, snap_idx, s);
}

void SequenceState::restore_mtp_snapshot(const Qwen4Config& cfg, int snap_idx, hipStream_t s0, hipStream_t s1) {
    if (snap_idx < 0 || snap_idx >= MAX_MTP_VERIFY) return;
    hipStream_t streams[2] = {s0, s1};
    for (int r = 0; r < tp_size; ++r) {
        if (!rank[r].mtp_snaps_allocated) continue;
        ROQ_HIP_CHECK(hipSetDevice(r));
        restore_mtp_snapshot_rank_async(r, cfg, snap_idx, streams[r]);
    }
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamSynchronize(streams[r]));
    }
}

void SequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        (void)hipSetDevice(r);
        for (auto* p : rank[r].d_gdn_conv) if (p) (void)hipFree(p);
        for (auto* p : rank[r].d_gdn_ssm)  if (p) (void)hipFree(p);
        rank[r].d_gdn_conv.clear();
        rank[r].d_gdn_ssm.clear();
        for (auto* p : rank[r].d_gdn_conv_snaps) if (p) (void)hipFree(p);
        for (auto* p : rank[r].d_gdn_ssm_snaps)  if (p) (void)hipFree(p);
        rank[r].d_gdn_conv_snaps.clear();
        rank[r].d_gdn_ssm_snaps.clear();
        if (rank[r].d_ple_conv_snaps) { (void)hipFree(rank[r].d_ple_conv_snaps); rank[r].d_ple_conv_snaps = nullptr; }
        if (rank[r].d_gdn_conv_ptrs)      { (void)hipFree(rank[r].d_gdn_conv_ptrs);      rank[r].d_gdn_conv_ptrs = nullptr; }
        if (rank[r].d_gdn_conv_snap_ptrs) { (void)hipFree(rank[r].d_gdn_conv_snap_ptrs); rank[r].d_gdn_conv_snap_ptrs = nullptr; }
        if (rank[r].d_gdn_ssm_ptrs)       { (void)hipFree(rank[r].d_gdn_ssm_ptrs);       rank[r].d_gdn_ssm_ptrs = nullptr; }
        if (rank[r].d_gdn_ssm_snap_ptrs)  { (void)hipFree(rank[r].d_gdn_ssm_snap_ptrs);  rank[r].d_gdn_ssm_snap_ptrs = nullptr; }
        if (rank[r].d_mtp_last_hidden)    { (void)hipFree(rank[r].d_mtp_last_hidden);    rank[r].d_mtp_last_hidden = nullptr; }
        rank[r].mtp_snaps_allocated = false;
        for (auto& kv : rank[r].qsa_kv) kv.free();
        rank[r].qsa_kv.clear();
        if (rank[r].d_ple_conv) { (void)hipFree(rank[r].d_ple_conv); rank[r].d_ple_conv = nullptr; }
        rank[r].mtp_kv.free();
    }
}

void RankWorkspace::allocate(int max_t, int local_vocab, int dev) {
    free_on(dev);
    max_tokens = max_t;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    auto alloc_f = [&](float*& p, size_t n) {
        ROQ_HIP_CHECK(hipMalloc(&p, n * sizeof(float)));
        ROQ_HIP_CHECK(hipMemset(p, 0, n * sizeof(float)));
    };
    auto alloc_i = [&](int32_t*& p, size_t n) {
        ROQ_HIP_CHECK(hipMalloc(&p, n * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemset(p, 0, n * sizeof(int32_t)));
    };

    alloc_f(d_hyper,         static_cast<size_t>(max_t) * 8192);
    alloc_f(d_hyper_norm,    static_cast<size_t>(max_t) * 8192);
    alloc_f(d_hc_down,       static_cast<size_t>(max_t) * 256);
    alloc_f(d_hc_up,         static_cast<size_t>(max_t) * 8192);
    alloc_f(d_hc_inj_logits, static_cast<size_t>(max_t) * 16);
    alloc_f(d_hc_inj_w,      static_cast<size_t>(max_t) * 4);
    alloc_f(d_mixed,         static_cast<size_t>(max_t) * 2048);
    alloc_f(d_rot,           static_cast<size_t>(max_t) * 8192);
    alloc_f(d_qkv,           static_cast<size_t>(max_t) * 8192);
    alloc_f(d_qkv_conv,      static_cast<size_t>(max_t) * 8192);
    alloc_f(d_z,             static_cast<size_t>(max_t) * 4096);
    alloc_f(d_a,             static_cast<size_t>(max_t) * 32);
    alloc_f(d_b,             static_cast<size_t>(max_t) * 32);
    alloc_f(d_attn_v,        static_cast<size_t>(max_t) * 4096);
    alloc_f(d_attn_out,      static_cast<size_t>(max_t) * 4096);
    alloc_f(d_block_out,     static_cast<size_t>(max_t) * 2048);
    alloc_f(d_qsa_q,         static_cast<size_t>(max_t) * 4096);
    alloc_f(d_qsa_gate,      static_cast<size_t>(max_t) * 4096);
    alloc_f(d_qsa_k,         static_cast<size_t>(max_t) * 512);
    alloc_f(d_qsa_v,         static_cast<size_t>(max_t) * 512);
    alloc_f(d_idx_qk,        static_cast<size_t>(max_t) * 640);
    alloc_i(d_idx_sel,       static_cast<size_t>(max_t) * 512);
    alloc_i(d_idx_nsel,      static_cast<size_t>(max_t));
    alloc_i(d_topk_ids,      static_cast<size_t>(max_t) * 8);
    alloc_f(d_topk_w,        static_cast<size_t>(max_t) * 8);
    alloc_f(d_moe_inter,     static_cast<size_t>(max_t) * 9 * 512);
    alloc_f(d_shared_g,      static_cast<size_t>(max_t) * 512);
    alloc_f(d_shared_u,      static_cast<size_t>(max_t) * 512);
    alloc_f(d_shared_gate,   static_cast<size_t>(max_t) * 1);
    alloc_f(d_ple_emb,       static_cast<size_t>(max_t) * 2048);
    alloc_f(d_ple_k,         static_cast<size_t>(max_t) * 8192);
    alloc_f(d_ple_v,         static_cast<size_t>(max_t) * 2048);
    alloc_f(d_ple_gv,        static_cast<size_t>(max_t) * 8192);
    alloc_f(d_ple_gn,        static_cast<size_t>(max_t) * 8192);
    alloc_f(d_logits,        static_cast<size_t>(std::min(max_t, 512)) * local_vocab);
    alloc_f(d_last_hidden,   static_cast<size_t>(max_t) * 8192);

    alloc_i(d_decode_tok, 64);
    alloc_i(d_decode_pos, 64);
    alloc_f(d_argmax_vals, 48 * 2048);
    alloc_i(d_argmax_idx, 48 * 2048);
    alloc_f(d_rlogits, 2048);
    alloc_i(d_dedup, 1024);
    ROQ_HIP_CHECK(hipMalloc(&d_grid_bar, 4 * sizeof(uint32_t)));
    ROQ_HIP_CHECK(hipMemset(d_grid_bar, 0, 4 * sizeof(uint32_t)));
    alloc_f(d_out_val, 64);
    alloc_i(d_out_idx, 64);
    ROQ_HIP_CHECK(hipHostMalloc(&h_out_val, 64 * sizeof(float), hipHostMallocDefault));
    ROQ_HIP_CHECK(hipHostMalloc(&h_out_idx, 64 * sizeof(int32_t), hipHostMallocDefault));
    ROQ_HIP_CHECK(hipHostMalloc(&h_decode_tok, 64 * sizeof(int32_t), hipHostMallocDefault));
    ROQ_HIP_CHECK(hipHostMalloc(&h_decode_pos, 64 * sizeof(int32_t), hipHostMallocDefault));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_gdn_ptrs, 60 * 64 * sizeof(float*)));
    ROQ_HIP_CHECK(hipHostMalloc(&h_batch_gdn_ptrs, 60 * 64 * sizeof(float*), hipHostMallocDefault));
    topk_sc.allocate(dev);
    alloc_f(d_mtp_h_batch,   static_cast<size_t>(8) * 8192);
    alloc_f(d_spec_inv_temp, 48);
    alloc_f(d_spec_blk_max,  48 * 64);
    alloc_f(d_spec_blk_sum,  48 * 64);
    alloc_f(d_spec_out_vals, 48 * 64);
    alloc_i(d_spec_out_idx,  48 * 64);
    alloc_f(d_spec_out_max,  48);
    alloc_f(d_spec_out_sum,  48);
}

void RankWorkspace::free_on(int dev) {
    if (max_tokens == 0) return;
    (void)hipSetDevice(dev);
    auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    f(d_hyper); f(d_hyper_norm); f(d_hc_down); f(d_hc_up); f(d_hc_inj_logits); f(d_hc_inj_w);
    f(d_mixed); f(d_rot); f(d_qkv); f(d_qkv_conv); f(d_z); f(d_a); f(d_b);
    f(d_attn_v); f(d_attn_out); f(d_block_out); f(d_qsa_q); f(d_qsa_gate); f(d_qsa_k); f(d_qsa_v);
    f(d_idx_qk); f(d_idx_sel); f(d_idx_nsel); f(d_topk_ids); f(d_topk_w); f(d_moe_inter);
    f(d_shared_g); f(d_shared_u); f(d_shared_gate); f(d_ple_emb); f(d_ple_k); f(d_ple_v);
    f(d_ple_gv); f(d_ple_gn); f(d_logits); f(d_last_hidden);
    f(d_decode_tok); f(d_decode_pos); f(d_argmax_vals); f(d_argmax_idx); f(d_rlogits); f(d_dedup); f(d_grid_bar); f(d_out_val); f(d_out_idx);
    if (h_out_val)    { (void)hipHostFree(h_out_val);    h_out_val = nullptr; }
    if (h_out_idx)    { (void)hipHostFree(h_out_idx);    h_out_idx = nullptr; }
    if (h_decode_tok) { (void)hipHostFree(h_decode_tok); h_decode_tok = nullptr; }
    if (h_decode_pos) { (void)hipHostFree(h_decode_pos); h_decode_pos = nullptr; }
    f(d_batch_gdn_ptrs);
    if (h_batch_gdn_ptrs) { (void)hipHostFree(h_batch_gdn_ptrs); h_batch_gdn_ptrs = nullptr; }
    topk_sc.free_all(dev);
    f(d_mtp_h_batch); f(d_spec_inv_temp); f(d_spec_blk_max); f(d_spec_blk_sum);
    f(d_spec_out_vals); f(d_spec_out_idx); f(d_spec_out_max); f(d_spec_out_sum);
    max_tokens = 0;
}

void RoqEngine::destroy_decode_graphs() {
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        if (decode_graph_[r]) { (void)hipGraphExecDestroy(decode_graph_[r]); decode_graph_[r] = nullptr; }
        if (verify_graph_[r]) { (void)hipGraphExecDestroy(verify_graph_[r]); verify_graph_[r] = nullptr; }
        if (mtp_graph_[r])    { (void)hipGraphExecDestroy(mtp_graph_[r]);    mtp_graph_[r]    = nullptr; }
        if (d_pers_args_[r])   { (void)hipFree(d_pers_args_[r]);   d_pers_args_[r]   = nullptr; }
        if (d_pers_layers_[r]) { (void)hipFree(d_pers_layers_[r]); d_pers_layers_[r] = nullptr; }
        if (d_pers_mtp_[r])    { (void)hipFree(d_pers_mtp_[r]);    d_pers_mtp_[r]    = nullptr; }
    }
    decode_graph_state_id_ = 0;
    verify_graph_state_id_ = 0;
    verify_graph_K_ = 0;
    mtp_graph_state_id_ = 0;
    pers_state_id_ = 0;
    pers_mtp_state_id_ = 0;
}

namespace {
PersistentHCDesc make_pers_hc(const HCWeightsGPU& hc) {
    PersistentHCDesc d{};
    d.d_hc_norm      = hc.d_hc_norm;
    d.down_ptr       = hc.down.d_ptr;
    d.down_codec     = hc.down.codec;
    d.down_seed      = (hc.down.codec != Codec::BF16) ? hc.down.hadamard_seed : 0u;
    d.down_rows      = hc.down.rows;
    d.up_ptr         = hc.up.d_ptr;
    d.up_codec       = hc.up.codec;
    d.up_seed        = (hc.up.codec != Codec::BF16) ? hc.up.hadamard_seed : 0u;
    d.up_interleaved = hc.up_interleaved;
    d.inject_bf16    = static_cast<const uint16_t*>(hc.inject.d_ptr);
    return d;
}

PersistentLayerDesc make_pers_layer(const LayerWeightsGPU& lw,
                                    float* gdn_conv_st, float* gdn_ssm_st,
                                    const RoqKVCacheLayer* qsa_kv, float* ple_conv_st) {
    PersistentLayerDesc d{};
    d.is_full_attn = lw.is_full_attn;
    d.has_ple      = lw.has_ple;
    d.attn_hc      = make_pers_hc(lw.attn_hc);
    d.mlp_hc       = make_pers_hc(lw.mlp_hc);

    if (!lw.is_full_attn) {
        d.gdn_qkv_ptr   = lw.gdn_qkv.d_ptr;
        d.gdn_qkv_codec = lw.gdn_qkv.codec;
        d.gdn_qkv_seed  = (lw.gdn_qkv.codec != Codec::BF16) ? lw.gdn_qkv.hadamard_seed : 0u;
        d.gdn_qkv_rows  = lw.gdn_qkv.rows;
        d.gdn_z_ptr     = lw.gdn_z.d_ptr;
        d.gdn_z_codec   = lw.gdn_z.codec;
        d.gdn_z_rows    = lw.gdn_z.rows;
        d.gdn_a_bf16    = static_cast<const uint16_t*>(lw.gdn_a.d_ptr);
        d.gdn_a_rows    = lw.gdn_a.rows;
        d.gdn_b_bf16    = static_cast<const uint16_t*>(lw.gdn_b.d_ptr);
        d.gdn_b_rows    = lw.gdn_b.rows;
        d.gdn_out_ptr   = lw.gdn_out.d_ptr;
        d.gdn_out_codec = lw.gdn_out.codec;
        d.gdn_out_seed  = (lw.gdn_out.codec != Codec::BF16) ? lw.gdn_out.hadamard_seed : 0u;
        d.gdn_out_cols  = lw.gdn_out.cols;
        d.d_gdn_conv    = lw.d_gdn_conv;
        d.d_gdn_A_log   = lw.d_gdn_A_log;
        d.d_gdn_dt_bias = lw.d_gdn_dt_bias;
        d.d_gdn_norm    = lw.d_gdn_norm;
        d.d_gdn_conv_state = gdn_conv_st;
        d.d_gdn_ssm_state  = gdn_ssm_st;
    } else {
        d.idx_qk_ptr    = lw.idx_qk.d_ptr;
        d.idx_qk_codec  = lw.idx_qk.codec;
        d.idx_qk_seed   = (lw.idx_qk.codec != Codec::BF16) ? lw.idx_qk.hadamard_seed : 0u;
        d.d_idx_q_ln    = lw.d_idx_q_ln;
        d.d_idx_k_ln    = lw.d_idx_k_ln;
        d.qsa_q_ptr     = lw.qsa_q.d_ptr;
        d.qsa_q_codec   = lw.qsa_q.codec;
        d.qsa_q_seed    = (lw.qsa_q.codec != Codec::BF16) ? lw.qsa_q.hadamard_seed : 0u;
        d.qsa_k_ptr     = lw.qsa_k.d_ptr;
        d.qsa_k_codec   = lw.qsa_k.codec;
        d.qsa_k_rows    = lw.qsa_k.rows;
        d.qsa_v_ptr     = lw.qsa_v.d_ptr;
        d.qsa_v_codec   = lw.qsa_v.codec;
        d.qsa_v_rows    = lw.qsa_v.rows;
        d.qsa_o_ptr     = lw.qsa_o.d_ptr;
        d.qsa_o_codec   = lw.qsa_o.codec;
        d.qsa_o_seed    = (lw.qsa_o.codec != Codec::BF16) ? lw.qsa_o.hadamard_seed : 0u;
        d.qsa_o_cols    = lw.qsa_o.cols;
        d.d_qsa_q_norm  = lw.d_qsa_q_norm;
        d.d_qsa_k_norm  = lw.d_qsa_k_norm;
        if (qsa_kv) {
            d.kv_k_data     = qsa_kv->d_k_data;
            d.kv_v_data     = qsa_kv->d_v_data;
            d.kv_k_qjl      = qsa_kv->d_k_qjl;
            d.kv_k_stride   = qsa_kv->k_stride_bytes();
            d.kv_v_stride   = qsa_kv->v_stride_bytes();
            d.kv_seed       = qsa_kv->hadamard_seed;
            d.idx_blk_fp8   = qsa_kv->d_idx_block_k_fp8;
            d.idx_blk_scale = qsa_kv->d_idx_block_k_scale;
            d.idx_tail_k    = qsa_kv->d_idx_tail_k;
        }
    }

    d.moe_router_bf16   = static_cast<const uint16_t*>(lw.moe_router.d_ptr);
    d.shared_egate_bf16 = static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr);
    d.moe_gu_ptr        = lw.moe_experts_gu.d_ptr;
    d.moe_gu_codec      = lw.moe_experts_gu.codec;
    d.moe_gu_seed       = (lw.moe_experts_gu.codec != Codec::BF16) ? lw.moe_experts_gu.hadamard_seed : 0u;
    d.moe_dn_ptr        = lw.moe_experts_dn.d_ptr;
    d.moe_dn_codec      = lw.moe_experts_dn.codec;
    d.moe_dn_seed       = (lw.moe_experts_dn.codec != Codec::BF16) ? lw.moe_experts_dn.hadamard_seed : 0u;
    d.shared_gate_ptr   = lw.shared_gate.d_ptr;
    d.shared_up_ptr     = lw.shared_up.d_ptr;
    d.shared_down_ptr   = lw.shared_down.d_ptr;
    d.shared_codec      = lw.shared_gate.codec;
    d.shared_gu_seed    = (lw.shared_gate.codec != Codec::BF16) ? lw.shared_gate.hadamard_seed : 0u;
    d.shared_dn_seed    = (lw.shared_down.codec != Codec::BF16) ? lw.shared_down.hadamard_seed : 0u;

    if (lw.has_ple) {
        d.ple_key_ptr   = lw.ple_key_proj.d_ptr;
        d.ple_key_codec = lw.ple_key_proj.codec;
        d.ple_key_seed  = (lw.ple_key_proj.codec != Codec::BF16) ? lw.ple_key_proj.hadamard_seed : 0u;
        d.ple_val_ptr   = lw.ple_val_proj.d_ptr;
        d.ple_val_codec = lw.ple_val_proj.codec;
        d.ple_val_seed  = (lw.ple_val_proj.codec != Codec::BF16) ? lw.ple_val_proj.hadamard_seed : 0u;
        d.d_ple_norm_k  = lw.d_ple_norm_k;
        d.d_ple_norm_q  = lw.d_ple_norm_q;
        d.d_ple_norm_c  = lw.d_ple_norm_c;
        d.d_ple_conv_w  = lw.d_ple_conv;
        d.d_ple_conv_st = ple_conv_st;
    }
    return d;
}
} // namespace

bool RoqEngine::can_use_persistent_decode() const {
    if (is_bf16_ref_ || calib_.active || lora_reg_.has_active()) return false;
    const char* dis = std::getenv("ROQ_NO_PERSISTENT");
    if (dis && dis[0] == '1') return false;
    if (!lm_head_[0].is_soa || !final_mixer_[0].down.is_soa || !final_mixer_[0].up.is_soa) return false;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[0][l];
        if (!lw.attn_hc.down.is_soa || !lw.attn_hc.up.is_soa ||
            !lw.mlp_hc.down.is_soa  || !lw.mlp_hc.up.is_soa ||
            !lw.moe_experts_gu.is_soa || !lw.moe_experts_dn.is_soa) return false;
        if (!lw.is_full_attn) {
            if (!lw.gdn_qkv.is_soa || !lw.gdn_z.is_soa || !lw.gdn_out.is_soa) return false;
        } else {
            if (!lw.idx_qk.is_soa || !lw.qsa_q.is_soa || !lw.qsa_k.is_soa ||
                !lw.qsa_v.is_soa  || !lw.qsa_o.is_soa) return false;
        }
        if (lw.has_ple && (!lw.ple_key_proj.is_soa || !lw.ple_val_proj.is_soa)) return false;
    }
    return true;
}

void RoqEngine::ensure_persistent_decode(SequenceState& state) {
    static bool pers_had_snaps = false;
    bool now_snaps = state.rank[0].mtp_snaps_allocated;
    if (pers_state_id_ == state.state_id && pers_mrope_delta_ == state.mrope_delta &&
        pers_kv_gen_ == state.kv_generation && pers_kv_codec_ == state.kv_codec &&
        pers_had_snaps == now_snaps && d_pers_args_[0] != nullptr) return;
    pers_had_snaps = now_snaps;
    pers_use_vq_ = false;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        Codec c = layers_[0][l].moe_experts_dn.codec;
        if (c == Codec::EXPERT_MIXED || c == Codec::ROQ_L2 || c == Codec::ROQ_L3 || c == Codec::ROQ_L4_VQ) {
            pers_use_vq_ = true; break;
        }
    }
    ROQ_HIP_CHECK(hipSetDevice(0));
    pers_grid_     = persistent_decode_grid_size(pers_use_vq_, state.kv_codec);
    pers_ver_grid_ = persistent_verify_grid_size(pers_use_vq_, state.kv_codec);

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        if (d_pers_layers_[r] == nullptr) {
            ROQ_HIP_CHECK(hipMalloc(&d_pers_layers_[r], cfg_.num_hidden_layers * sizeof(PersistentLayerDesc)));
        }
        if (d_pers_args_[r] == nullptr) {
            ROQ_HIP_CHECK(hipMalloc(&d_pers_args_[r], sizeof(PersistentDecodeArgs)));
        }
        std::vector<PersistentLayerDesc> h_layers(cfg_.num_hidden_layers);
        int gdn_i = 0, qsa_i = 0;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = layers_[r][l];
            if (!lw.is_full_attn) {
                h_layers[l] = make_pers_layer(lw, state.rank[r].d_gdn_conv[gdn_i],
                                              state.rank[r].d_gdn_ssm[gdn_i], nullptr,
                                              lw.has_ple ? state.rank[r].d_ple_conv : nullptr);
                if (now_snaps) {
                    h_layers[l].d_gdn_conv_snaps = state.rank[r].d_gdn_conv_snaps[gdn_i];
                    h_layers[l].d_gdn_ssm_snaps  = state.rank[r].d_gdn_ssm_snaps[gdn_i];
                    if (lw.has_ple) h_layers[l].d_ple_conv_snaps = state.rank[r].d_ple_conv_snaps;
                }
                ++gdn_i;
            } else {
                h_layers[l] = make_pers_layer(lw, nullptr, nullptr, &state.rank[r].qsa_kv[qsa_i],
                                              lw.has_ple ? state.rank[r].d_ple_conv : nullptr);
                if (now_snaps && lw.has_ple) h_layers[l].d_ple_conv_snaps = state.rank[r].d_ple_conv_snaps;
                ++qsa_i;
            }
        }
        ROQ_HIP_CHECK(hipMemcpy(d_pers_layers_[r], h_layers.data(),
                                cfg_.num_hidden_layers * sizeof(PersistentLayerDesc), hipMemcpyHostToDevice));

        auto& w = ws_[r];
        PersistentDecodeArgs a{};
        a.num_layers   = cfg_.num_hidden_layers;
        a.hidden_size  = cfg_.hidden_size;
        a.hc_count     = cfg_.hc_count;
        a.local_kh     = cfg_.linear_num_key_heads / tp_size_;
        a.local_vh     = cfg_.linear_num_value_heads / tp_size_;
        a.local_qh     = cfg_.num_attention_heads / tp_size_;
        a.local_kvh    = cfg_.num_key_value_heads / tp_size_;
        a.head_dim     = cfg_.head_dim;
        a.rotary_dim   = cfg_.rotary_dim();
        a.local_inter  = cfg_.moe_intermediate_size / tp_size_;
        a.num_experts  = cfg_.num_experts;
        a.top_k        = cfg_.num_experts_per_tok;
        a.local_vocab  = local_vocab_[r];
        a.full_vocab   = cfg_.vocab_size;
        a.idx_compress = cfg_.indexer_compress_ratio;
        a.idx_topk     = cfg_.indexer_block_topk();
        a.idx_budget   = cfg_.indexer_budget;
        a.tp_size      = tp_size_;
        a.mrope_delta  = state.mrope_delta;
        a.rms_eps      = cfg_.rms_norm_eps;
        a.rope_theta   = cfg_.rope_theta;
        a.kv_codec     = state.kv_codec;
        a.save_last_hidden = has_mtp();

        a.embed_ptr    = static_cast<const uint8_t*>(embed_tokens_[r].d_ptr);
        a.embed_codec  = embed_tokens_[r].codec;
        a.embed_seed   = (embed_tokens_[r].codec != Codec::BF16) ? embed_tokens_[r].hadamard_seed : 0u;
        a.ple_staging  = ple_table_.d_staging[r];
        a.ple_codec    = ple_table_.codec;
        a.ple_seed     = ple_table_.hadamard_seed;
        a.final_mixer  = make_pers_hc(final_mixer_[r]);
        a.lm_head_ptr   = lm_head_[r].d_ptr;
        a.lm_head_codec = lm_head_[r].codec;
        a.lm_head_seed  = (lm_head_[r].codec != Codec::BF16) ? lm_head_[r].hadamard_seed : 0u;

        a.cb_4d        = dev_cb_[r].d_cb_4d_256;
        a.cb_4d_pos    = dev_cb_[r].d_cb_4d_pos_256;
        a.cb_2d        = dev_cb_[r].d_cb_2d_256;
        a.layers       = d_pers_layers_[r];

        a.d_tok_id     = w.d_decode_tok;
        a.d_pos        = w.d_decode_pos;
        a.d_hyper      = w.d_hyper;
        a.d_hyper_norm = w.d_hyper_norm;
        a.d_hc_down    = w.d_hc_down;
        a.d_hc_inj_w   = w.d_hc_inj_w;
        a.d_mixed      = w.d_mixed;
        a.d_rot        = w.d_rot;
        a.d_qkv        = w.d_qkv;
        a.d_qkv_conv   = w.d_qkv_conv;
        a.d_z          = w.d_z;
        a.d_a          = w.d_a;
        a.d_b          = w.d_b;
        a.d_attn_out   = w.d_attn_out;
        a.d_block_out  = w.d_block_out;
        a.d_qsa_q      = w.d_qsa_q;
        a.d_qsa_gate   = w.d_qsa_gate;
        a.d_qsa_k      = w.d_qsa_k;
        a.d_qsa_v      = w.d_qsa_v;
        a.d_idx_qk     = w.d_idx_qk;
        a.d_idx_sel    = w.d_idx_sel;
        a.d_idx_nsel   = w.d_idx_nsel;
        a.d_rlogits    = w.d_rlogits;
        a.d_topk_ids   = w.d_topk_ids;
        a.d_topk_w     = w.d_topk_w;
        a.d_moe_inter  = w.d_moe_inter;
        a.d_shared_gate = w.d_shared_gate;
        a.d_ple_emb    = w.d_ple_emb;
        a.d_ple_k      = w.d_ple_k;
        a.d_ple_v      = w.d_ple_v;
        a.d_ple_gv     = w.d_ple_gv;
        a.d_ple_gn     = w.d_ple_gn;
        a.d_last_hidden = w.d_last_hidden;
        a.d_argmax_vals = w.d_argmax_vals;
        a.d_argmax_idx  = w.d_argmax_idx;
        a.d_out_val     = w.d_out_val;
        a.d_out_idx     = w.d_out_idx;
        a.d_grid_bar    = w.d_grid_bar;
        a.d_dedup       = w.d_dedup;
        a.rank          = r;
        a.vocab_offset  = vocab_offset_[r];
        static uint64_t* d_prof0 = nullptr;
        if (r == 0 && std::getenv("ROQ_PERS_PROF")) {
            if (!d_prof0) { ROQ_HIP_CHECK(hipMalloc(&d_prof0, 16 * sizeof(uint64_t))); }
            a.d_prof_ns = d_prof0;
        }

        if (tp_size_ == 2) {
            const int peer = r ^ 1;
            a.p2p_wbuf       = comm_.p2p_direct ? comm_.buf[peer] : comm_.buf[r];
            a.p2p_rbuf       = comm_.p2p_direct ? comm_.buf[r]    : comm_.buf[peer];
            a.p2p_peer_flag  = comm_.p2p_direct ? comm_.gpu_flag[peer] : &comm_.flags[r];
            a.p2p_local_flag = comm_.p2p_direct ? comm_.gpu_flag[r]    : &comm_.flags[peer];
            a.p2p_seq_dev    = comm_.gpu_seq[r];
            a.p2p_slot_stride = comm_.max_elems;
        }

        ROQ_HIP_CHECK(hipMemcpy(d_pers_args_[r], &a, sizeof(PersistentDecodeArgs), hipMemcpyHostToDevice));
    }
    pers_state_id_ = state.state_id;
    pers_mrope_delta_ = state.mrope_delta;
    pers_kv_gen_ = state.kv_generation;
    pers_kv_codec_ = state.kv_codec;
}

bool RoqEngine::can_use_persistent_mtp() const {
    if (!has_mtp() || is_bf16_ref_ || calib_.active || lora_reg_.has_active()) return false;
    const char* dis = std::getenv("ROQ_NO_PERSISTENT");
    if (dis && dis[0] == '1') return false;
    const auto& m = mtp_[0];
    const auto& lw = m.layer0;
    return m.fc_emb.is_soa && m.fc_hid.is_soa &&
           m.final_mixer.down.is_soa && m.final_mixer.up.is_soa &&
           lw.attn_hc.down.is_soa && lw.attn_hc.up.is_soa &&
           lw.mlp_hc.down.is_soa && lw.mlp_hc.up.is_soa &&
           lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa && lw.qsa_o.is_soa &&
           lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
           lm_head_[0].is_soa;
}

void RoqEngine::ensure_persistent_mtp(SequenceState& state) {
    if (pers_mtp_state_id_ == state.state_id && pers_mtp_kv_gen_ == state.kv_generation && d_pers_mtp_[0] != nullptr) return;
    Codec mc = mtp_[0].layer0.moe_experts_dn.codec;
    bool use_vq = (mc == Codec::EXPERT_MIXED || mc == Codec::ROQ_L2 || mc == Codec::ROQ_L3 || mc == Codec::ROQ_L4_VQ);
    ROQ_HIP_CHECK(hipSetDevice(0));
    pers_mtp_grid_       = persistent_mtp_grid_size(use_vq);
    pers_mtp_chain_grid_ = persistent_mtp_chain_grid_size(use_vq, state.kv_codec);

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        if (d_pers_mtp_[r] == nullptr) {
            ROQ_HIP_CHECK(hipMalloc(&d_pers_mtp_[r], sizeof(PersistentMtpArgs)));
        }
        auto& w = ws_[r];
        const auto& m = mtp_[r];
        PersistentMtpArgs a{};
        a.hidden_size = cfg_.hidden_size;
        a.hc_count    = cfg_.hc_count;
        a.local_qh    = cfg_.num_attention_heads / tp_size_;
        a.local_kvh   = cfg_.num_key_value_heads / tp_size_;
        a.head_dim    = cfg_.head_dim;
        a.rotary_dim  = cfg_.rotary_dim();
        a.local_inter = cfg_.moe_intermediate_size / tp_size_;
        a.num_experts = cfg_.num_experts;
        a.top_k       = cfg_.num_experts_per_tok;
        a.local_vocab = local_vocab_[r];
        a.full_vocab  = cfg_.vocab_size;
        a.tp_size     = tp_size_;
        a.rank        = r;
        a.vocab_offset = vocab_offset_[r];
        a.rms_eps     = cfg_.rms_norm_eps;
        a.rope_theta  = cfg_.rope_theta;
        a.kv_codec    = state.rank[r].mtp_kv.codec;

        a.embed_ptr   = static_cast<const uint8_t*>(embed_tokens_[r].d_ptr);
        a.embed_codec = embed_tokens_[r].codec;
        a.embed_seed  = (embed_tokens_[r].codec != Codec::BF16) ? embed_tokens_[r].hadamard_seed : 0u;

        a.d_pre_norm_emb = m.d_pre_norm_emb;
        a.d_pre_norm_hid = m.d_pre_norm_hid;
        a.fc_emb_ptr     = m.fc_emb.d_ptr;
        a.fc_emb_codec   = m.fc_emb.codec;
        a.fc_emb_seed    = (m.fc_emb.codec != Codec::BF16) ? m.fc_emb.hadamard_seed : 0u;
        a.fc_hid_ptr     = m.fc_hid.d_ptr;
        a.fc_hid_codec   = m.fc_hid.codec;
        a.fc_hid_seed    = (m.fc_hid.codec != Codec::BF16) ? m.fc_hid.hadamard_seed : 0u;

        a.layer0      = make_pers_layer(m.layer0, nullptr, nullptr, &state.rank[r].mtp_kv, nullptr);
        a.final_mixer = make_pers_hc(m.final_mixer);

        a.lm_head_ptr   = lm_head_[r].d_ptr;
        a.lm_head_codec = lm_head_[r].codec;
        a.lm_head_seed  = (lm_head_[r].codec != Codec::BF16) ? lm_head_[r].hadamard_seed : 0u;

        a.cb_4d     = dev_cb_[r].d_cb_4d_256;
        a.cb_4d_pos = dev_cb_[r].d_cb_4d_pos_256;
        a.cb_2d     = dev_cb_[r].d_cb_2d_256;

        a.d_tok_id     = w.d_decode_tok;
        a.d_pos        = w.d_decode_pos;
        a.d_last_hidden = w.d_last_hidden;
        a.d_hyper      = w.d_hyper;
        a.d_hyper_norm = w.d_hyper_norm;
        a.d_hc_down    = w.d_hc_down;
        a.d_hc_inj_w   = w.d_hc_inj_w;
        a.d_mixed      = w.d_mixed;
        a.d_rot        = w.d_rot;
        a.d_qkv        = w.d_qkv;
        a.d_attn_out   = w.d_attn_out;
        a.d_block_out  = w.d_block_out;
        a.d_qsa_q      = w.d_qsa_q;
        a.d_qsa_gate   = w.d_qsa_gate;
        a.d_qsa_k      = w.d_qsa_k;
        a.d_qsa_v      = w.d_qsa_v;
        a.d_rlogits    = w.d_rlogits;
        a.d_topk_ids   = w.d_topk_ids;
        a.d_topk_w     = w.d_topk_w;
        a.d_moe_inter  = w.d_moe_inter;
        a.d_shared_gate = w.d_shared_gate;
        a.d_ple_emb    = w.d_ple_emb;
        a.d_ple_v      = w.d_ple_v;
        a.d_argmax_vals = w.d_argmax_vals;
        a.d_argmax_idx  = w.d_argmax_idx;
        a.d_out_val     = w.d_out_val;
        a.d_out_idx     = w.d_out_idx;
        a.d_grid_bar    = w.d_grid_bar;

        if (tp_size_ == 2) {
            const int peer = r ^ 1;
            a.p2p_wbuf       = comm_.p2p_direct ? comm_.buf[peer] : comm_.buf[r];
            a.p2p_rbuf       = comm_.p2p_direct ? comm_.buf[r]    : comm_.buf[peer];
            a.p2p_peer_flag  = comm_.p2p_direct ? comm_.gpu_flag[peer] : &comm_.flags[r];
            a.p2p_local_flag = comm_.p2p_direct ? comm_.gpu_flag[r]    : &comm_.flags[peer];
            a.p2p_seq_dev    = comm_.gpu_seq[r];
            a.p2p_slot_stride = comm_.max_elems;
        }
        ROQ_HIP_CHECK(hipMemcpy(d_pers_mtp_[r], &a, sizeof(PersistentMtpArgs), hipMemcpyHostToDevice));
    }
    pers_mtp_state_id_ = state.state_id;
    pers_mtp_kv_gen_ = state.kv_generation;
}

RoqEngine::RoqEngine() = default;

RoqEngine::~RoqEngine() {
    dual_runner_.stop();
    lora_reg_.clear_all();
    vision_.reset();
    free_calib_buffers();
    destroy_decode_graphs();
    ple_table_.free_all(tp_size_);
    auto free_hc = [](HCWeightsGPU& hc, int r) {
        if (hc.d_hc_norm) { (void)hipSetDevice(r); (void)hipFree(hc.d_hc_norm); hc.d_hc_norm = nullptr; }
        hc.down.free_on(r);
        hc.up.free_on(r);
        hc.inject.free_on(r);
    };
    auto free_layer = [&](LayerWeightsGPU& lw, int r) {
        free_hc(lw.attn_hc, r);
        free_hc(lw.mlp_hc, r);
        (void)hipSetDevice(r);
        auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        lw.gdn_qkv.free_on(r); lw.gdn_z.free_on(r); lw.gdn_a.free_on(r); lw.gdn_b.free_on(r); lw.gdn_out.free_on(r);
        ff(lw.d_gdn_conv); ff(lw.d_gdn_A_log); ff(lw.d_gdn_dt_bias); ff(lw.d_gdn_norm);
        lw.qsa_q.free_on(r); lw.qsa_k.free_on(r); lw.qsa_v.free_on(r); lw.qsa_o.free_on(r);
        ff(lw.d_qsa_q_norm); ff(lw.d_qsa_k_norm); lw.idx_qk.free_on(r); ff(lw.d_idx_q_ln); ff(lw.d_idx_k_ln);
        lw.moe_router.free_on(r); lw.moe_experts_gu.free_on(r); lw.moe_experts_dn.free_on(r);
        lw.shared_gate.free_on(r); lw.shared_up.free_on(r); lw.shared_down.free_on(r); lw.shared_e_gate.free_on(r);
        lw.ple_key_proj.free_on(r); lw.ple_val_proj.free_on(r);
        ff(lw.d_ple_norm_k); ff(lw.d_ple_norm_q); ff(lw.d_ple_norm_c); ff(lw.d_ple_conv);
    };
    for (int r = 0; r < tp_size_; ++r) {
        embed_tokens_[r].free_on(r);
        lm_head_[r].free_on(r);
        free_hc(final_mixer_[r], r);
        for (auto& lw : layers_[r]) free_layer(lw, r);
        layers_[r].clear();
        if (mtp_[r].present) {
            (void)hipSetDevice(r);
            if (mtp_[r].d_pre_norm_emb) (void)hipFree(mtp_[r].d_pre_norm_emb);
            if (mtp_[r].d_pre_norm_hid) (void)hipFree(mtp_[r].d_pre_norm_hid);
            mtp_[r].fc_emb.free_on(r); mtp_[r].fc_hid.free_on(r);
            free_hc(mtp_[r].final_mixer, r);
            free_layer(mtp_[r].layer0, r);
        }
        ws_[r].free_on(r);
        dev_cb_[r].free(r);
        if (stream_[r])     { (void)hipSetDevice(r); (void)hipStreamDestroy(stream_[r]); }
        if (ple_stream_[r]) { (void)hipSetDevice(r); (void)hipStreamDestroy(ple_stream_[r]); }
        if (ple_ready_[r])  { (void)hipSetDevice(r); (void)hipEventDestroy(ple_ready_[r]); }
    }
    if (tp_size_ == 2) comm_.destroy();
}

double RoqEngine::vram_used_gb() const {
    size_t used = 0;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        size_t free_b = 0, tot_b = 0;
        (void)hipMemGetInfo(&free_b, &tot_b);
        used += (tot_b - free_b);
    }
    return static_cast<double>(used) / 1e9;
}

std::unique_ptr<SequenceState> RoqEngine::create_state(int max_ctx, KVCodec kvc) {
    auto st = std::make_unique<SequenceState>();
    st->allocate(cfg_, tp_size_, kvc, max_ctx > 0 ? max_ctx : default_max_ctx_);
    return st;
}

std::unique_ptr<ISequenceState> RoqEngine::create_sequence_state(int max_ctx, KVCodec kvc) {
    return create_state(max_ctx, kvc);
}

ModelMetadata RoqEngine::metadata() const {
    ModelMetadata m;
    m.arch                    = ModelArch::QWEN4;
    m.arch_name               = "qwen4";
    m.model_name              = "Qwen4-35B-A3B";
    m.vocab_size              = cfg_.vocab_size;
    m.hidden_size             = cfg_.hidden_size;
    m.num_layers              = cfg_.num_hidden_layers;
    m.max_position_embeddings = cfg_.max_position_embeddings;
    m.num_attention_heads     = cfg_.num_attention_heads;
    m.num_kv_heads            = cfg_.num_key_value_heads;
    m.head_dim                = cfg_.head_dim;
    m.num_experts             = cfg_.num_experts;
    m.experts_per_tok         = cfg_.num_experts_per_tok;
    m.eos_token_id            = cfg_.eos_token_id;
    m.im_end_token_id         = 248046;
    m.has_mtp                 = has_mtp();
    m.has_vision              = has_vision();
    return m;
}

double RoqEngine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    RoqKVCacheLayer dummy;
    dummy.codec = kvc;
    dummy.num_kv_heads = cfg_.num_key_value_heads;
    dummy.head_dim = cfg_.head_dim;
    int num_qsa = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.is_full_attention(l)) ++num_qsa;
    }
    size_t per_tok_kv = static_cast<size_t>(cfg_.num_key_value_heads) * (dummy.k_stride_bytes() + dummy.v_stride_bytes());
    if (kvc == KVCodec::ROQ_KV2 || kvc == KVCodec::ROQ_KV3) {
        per_tok_kv += static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 8 + 4);
    }
    size_t per_tok_idx = 128 / cfg_.indexer_compress_ratio + 1;
    return static_cast<double>(target_ctx) * static_cast<double>(num_qsa) * (per_tok_kv + per_tok_idx) / 1e9;
}

void RoqEngine::forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                        std::vector<float>& out_logits, bool return_all_logits) {
    forward(tokens, static_cast<SequenceState&>(state), out_logits, return_all_logits);
}

int32_t RoqEngine::decode_step_greedy(int32_t token_id, ISequenceState& state) {
    return decode_step_greedy_graphed(token_id, static_cast<SequenceState&>(state));
}

void RoqEngine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                    std::vector<ISequenceState*>& states,
                                    std::vector<int32_t>& out_next_tokens) {
    std::vector<SequenceState*> qstates;
    qstates.reserve(states.size());
    for (auto* s : states) qstates.push_back(static_cast<SequenceState*>(s));
    decode_batch_greedy(tokens, qstates, out_next_tokens);
}

void RoqEngine::run_linear(int r, const DeviceMatrix& mat, const float* d_in, float* d_out,
                           int T, bool accumulate, bool input_already_rotated, float epilogue_silu_scale,
                           bool x_is_fp16) {
    const bool has_lora = (mat.lora != nullptr);
    const float base_epi = has_lora ? 0.0f : epilogue_silu_scale;
    auto finish_lora = [&]() {
        if (!has_lora) return;
        launch_lora_add(d_in, *mat.lora, d_out, T, mat.rows, 0, stream_[r]);
        if (epilogue_silu_scale > 0.0f) {
            launch_silu_scale_inplace(d_out, T * mat.rows, epilogue_silu_scale, stream_[r]);
        }
    };
    if (is_ft_codec(mat.codec)) {
        uint32_t in_seed = input_already_rotated ? 0u : mat.hadamard_seed;
        launch_roq_ft_linear(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols, mat.codec, stream_[r],
                             accumulate, in_seed, mat.out_fwht_seed, x_is_fp16, base_epi);
        finish_lora();
        return;
    }
    // Inline FWHT-128 is ONLY faster than a 5us pre-transform when N <= 640 (covers idx_qk 640 rows!)
    bool can_inline_fwht = (T == 1) && !x_is_fp16 && (mat.rows <= 640) &&
                           (mat.codec == Codec::ROQ_L4_INT || mat.codec == Codec::ROQ_L4_NF4 || mat.codec == Codec::ROQ_FP8M);
    if (can_inline_fwht) {
        uint32_t seed = input_already_rotated ? 0u : mat.hadamard_seed;
        launch_roq_gemv(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                        mat.codec, dev_cb_[r], stream_[r], accumulate, seed, base_epi, mat.is_soa);
        finish_lora();
        return;
    }

    const float* x_src = d_in;
    if (!input_already_rotated && mat.hadamard_seed != 0 && mat.codec != Codec::BF16) {
        launch_fwht128_rademacher(d_in, ws_[r].d_rot, T, mat.cols, mat.hadamard_seed, false, stream_[r]);
        x_src = ws_[r].d_rot;
    }
    if (T >= 7 && (mat.cols & 31) == 0) {
        launch_roq_gemm_wmma(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                             mat.codec, dev_cb_[r], stream_[r], accumulate, mat.is_soa,
                             x_is_fp16, (mat.codec != Codec::BF16) ? base_epi : 0.0f);
        if (!has_lora && epilogue_silu_scale > 0.0f && (mat.codec == Codec::BF16)) {
            launch_silu_scale_inplace(d_out, T * mat.rows, epilogue_silu_scale, stream_[r]);
        }
    } else {
        launch_roq_gemv(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                        mat.codec, dev_cb_[r], stream_[r], accumulate, 0u, base_epi, mat.is_soa);
        if (!has_lora && epilogue_silu_scale > 0.0f && mat.codec != Codec::ROQ_L4_INT && mat.codec != Codec::ROQ_L4_NF4 && mat.codec != Codec::ROQ_FP8M) {
            launch_silu_scale_inplace(d_out, T * mat.rows, epilogue_silu_scale, stream_[r]);
        }
    }
    finish_lora();
}

void RoqEngine::run_hc_block(int r, const HCWeightsGPU& hc, const float* d_hyper_in,
                             float* d_mixed_out, float* d_inj_w_out, int T,
                             bool norm_rot_already_done, bool hc_is_fp16, bool inject_is_part) {
    auto& w = ws_[r];
    const bool hc_has_lora = (hc.down.lora != nullptr || hc.up.lora != nullptr);
    if (!hc_has_lora && T <= 6 &&
        (hc.down.codec == Codec::ROQ_L4_INT || hc.down.codec == Codec::ROQ_L4_NF4 || hc.down.codec == Codec::ROQ_FP8M) &&
        (hc.up.codec == Codec::ROQ_L4_INT || hc.up.codec == Codec::ROQ_L4_NF4 || hc.up.codec == Codec::ROQ_FP8M)) {
        // Ultra-fused HC path (skips hc_norm_fwht128 when already fused into previous P2P/inject!)
        if (!norm_rot_already_done) {
            launch_hc_norm_fwht128(d_hyper_in, hc.d_hc_norm, w.d_hyper_norm, w.d_rot,
                                   T, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                   hc.down.hadamard_seed, stream_[r]);
        }
        launch_hc_down_and_inject(w.d_rot, w.d_hyper_norm, hc.down.d_ptr, hc.down.codec,
                                  (hc.inject.d_ptr && d_inj_w_out) ? static_cast<const uint16_t*>(hc.inject.d_ptr) : nullptr,
                                  w.d_hc_down, d_inj_w_out, T, hc.down.rows, hc.down.cols, cfg_.hc_count, stream_[r],
                                  hc.down.is_soa);
        launch_hc_up_and_mix(w.d_hc_down, w.d_hyper_norm, hc.up.d_ptr, hc.up.codec, hc.up.hadamard_seed,
                             d_mixed_out, T, cfg_.hc_count, cfg_.hidden_size, hc.down.rows, stream_[r],
                             nullptr, 0u, hc.up_interleaved, hc.up.is_soa);
        return;
    }

    if (!norm_rot_already_done) {
        launch_hc_pre_and_inject_weights(d_hyper_in, hc.d_hc_norm, nullptr, w.d_hyper_norm,
                                         T, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps, stream_[r]);
    }
    const bool down_pre_rot = norm_rot_already_done && (hc.down.codec != Codec::BF16) && !hc.down.lora;
    run_linear(r, hc.down, down_pre_rot ? w.d_rot : w.d_hyper_norm, w.d_hc_down, T, false, down_pre_rot,
               1.0f / static_cast<float>(cfg_.hc_count), hc_is_fp16 && down_pre_rot);
    static const bool use_hc_fused_wmma = (std::getenv("ROQ_NO_HC_FUSED") == nullptr);
    if (!hc_has_lora && use_hc_fused_wmma && T >= 16 && hc.up_interleaved && hc.up.is_soa && hc.up.cols == 256 && cfg_.hc_count == 4 &&
        (hc.up.codec == Codec::ROQ_L4_NF4 || hc.up.codec == Codec::ROQ_L4_INT || hc.up.codec == Codec::ROQ_FP8M)) {
        if (hc.inject.d_ptr != nullptr && d_inj_w_out != nullptr && !inject_is_part) {
            run_linear(r, hc.inject, w.d_hyper_norm, w.d_hc_inj_logits, T, false);
        }
        launch_hc_up_and_mix_wmma(w.d_hc_down, w.d_hyper_norm, hc.up.d_ptr, hc.up.codec,
                                  hc.up.hadamard_seed,
                                  (hc.inject.d_ptr && d_inj_w_out) ? w.d_hc_inj_logits : nullptr,
                                  d_mixed_out, d_inj_w_out,
                                  T, cfg_.hc_count, cfg_.hidden_size, hc.up.cols, stream_[r], true,
                                  hc_is_fp16, inject_is_part);
        return;
    }
    run_linear(r, hc.up, w.d_hc_down, w.d_hc_up, T, false);
    if (hc.inject.d_ptr != nullptr && d_inj_w_out != nullptr) {
        run_linear(r, hc.inject, w.d_hyper_norm, w.d_hc_inj_logits, T, false);
        launch_hc_mix_epilogue(w.d_hyper_norm, w.d_hc_up, w.d_hc_inj_logits,
                               d_mixed_out, d_inj_w_out, T, cfg_.hc_count, cfg_.hidden_size, stream_[r],
                               hc.up_interleaved);
    } else {
        launch_hc_mix_epilogue(w.d_hyper_norm, w.d_hc_up, nullptr,
                               d_mixed_out, nullptr, T, cfg_.hc_count, cfg_.hidden_size, stream_[r],
                               hc.up_interleaved);
    }
}

void RoqEngine::lookup_embed_tokens(int r, const int32_t* tokens, int T, float* d_out_hyper,
                                    bool from_device_ptr) {
    const int32_t* d_ids = nullptr;
    if (from_device_ptr) {
        d_ids = tokens;
    } else {
        int32_t* d_tmp = ws_[r].d_idx_nsel;
        ROQ_HIP_CHECK(hipMemcpyAsync(d_tmp, tokens, T * sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
        d_ids = d_tmp;
    }
    launch_embed_lookup_repeat_hc(embed_tokens_[r].d_ptr, embed_tokens_[r].codec,
                                  embed_tokens_[r].hadamard_seed, d_ids, d_out_hyper,
                                  T, cfg_.hidden_size, cfg_.hc_count, dev_cb_[r], stream_[r]);
}

void RoqEngine::enqueue_rank_chunk(int r, const int32_t* tokens, int T, SequenceState& state,
                                   bool use_dev_tok_pos, bool gpu_argmax_only,
                                   float* out_local_logits, bool return_all_logits,
                                   bool capture_last_hidden, bool save_mtp_snaps) {
    ROQ_HIP_CHECK(hipSetDevice(r));
    auto& w = ws_[r];
    hipStream_t s = stream_[r];
    const int32_t* d_pos = use_dev_tok_pos ? w.d_decode_pos : nullptr;

    // 1. Token embeddings replicated to [T, 4 * 2048] (tokens is ALREADY a device pointer!)
    lookup_embed_tokens(r, use_dev_tok_pos ? w.d_decode_tok : tokens, T, w.d_hyper, true);
    if (!use_dev_tok_pos && mm_vis_count_ > 0 && mm_vis_embeds_[r] != nullptr && mm_vis_tok_idx_[r] != nullptr) {
        launch_inject_vision_embeds_hc(w.d_hyper, mm_vis_embeds_[r], mm_vis_tok_idx_[r],
                                       mm_vis_count_, cfg_.hidden_size, cfg_.hc_count, s);
    }

    // 2. PLE staging upload (already copied before graph launch in graphed mode, or async behind Layer 0!)
    if (!use_dev_tok_pos) {
        size_t ple_bytes = static_cast<size_t>(T) * 16 * ple_table_.row_bytes;
        ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging,
                                     ple_bytes, hipMemcpyHostToDevice, ple_stream_[r]));
        ROQ_HIP_CHECK(hipEventRecord(ple_ready_[r], ple_stream_[r]));
    }

    int gdn_idx = 0, qsa_idx = 0;
    const int local_kh  = cfg_.linear_num_key_heads / tp_size_;
    const int local_vh  = cfg_.linear_num_value_heads / tp_size_;
    const int local_qh  = cfg_.num_attention_heads / tp_size_;
    const int local_kvh = cfg_.num_key_value_heads / tp_size_;
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;

    auto can_fuse_hc = [&](const HCWeightsGPU& hc) {
        return (!calib_.active && !hc.down.lora && !hc.up.lora &&
                (hc.down.codec == Codec::ROQ_L4_INT || hc.down.codec == Codec::ROQ_L4_NF4 || hc.down.codec == Codec::ROQ_FP8M) &&
                (hc.up.codec == Codec::ROQ_L4_INT || hc.up.codec == Codec::ROQ_L4_NF4 || hc.up.codec == Codec::ROQ_FP8M));
    };
    static const bool use_hc_fp16_env = (std::getenv("ROQ_NO_HC_FUSED") == nullptr && std::getenv("ROQ_NO_FP16_HC") == nullptr);
    auto can_hc_fp16 = [&](const HCWeightsGPU& hc) {
        return (use_hc_fp16_env && T >= 16 && can_fuse_hc(hc) &&
                hc.up_interleaved && hc.up.is_soa && hc.up.cols == 256 && cfg_.hc_count == 4);
    };
    bool next_hc_prefused = false;
    bool next_hc_fp16 = false;
    bool next_hc_inj_part = false;

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[r][l];

        // --- Optional PLE injection at Layer 1 (ple_layer_ids = [2]) ---
        if (lw.has_ple) {
            next_hc_prefused = false;
            next_hc_fp16 = false;
            next_hc_inj_part = false;
            if (!use_dev_tok_pos) ROQ_HIP_CHECK(hipStreamWaitEvent(s, ple_ready_[r], 0));
            launch_ple_dequant_rows(ple_table_.d_staging[r], w.d_ple_emb, T, 16, 128,
                                    ple_table_.codec, ple_table_.hadamard_seed, dev_cb_[r], s);
            // Deduplicated FWHT-128 / ROQ-FT reuse for ple_key_proj + ple_val_proj (share exact same seed!)
            if (is_ft_codec(lw.ple_key_proj.codec) && is_ft_codec(lw.ple_val_proj.codec) &&
                lw.ple_key_proj.hadamard_seed == lw.ple_val_proj.hadamard_seed) {
                const void* ws[2]    = {lw.ple_key_proj.d_ptr, lw.ple_val_proj.d_ptr};
                float* ys[2]         = {w.d_ple_k, w.d_ple_v};
                const int ns[2]      = {lw.ple_key_proj.rows, lw.ple_val_proj.rows};
                const Codec cs[2]    = {lw.ple_key_proj.codec, lw.ple_val_proj.codec};
                const uint32_t os[2] = {lw.ple_key_proj.out_fwht_seed, lw.ple_val_proj.out_fwht_seed};
                launch_roq_ft_linear_reuse(w.d_ple_emb, T, cfg_.ple_embed_dim, lw.ple_key_proj.hadamard_seed,
                                           2, ws, ys, ns, cs, os, s, 0);
                if (lw.ple_key_proj.lora) launch_lora_add(w.d_ple_emb, *lw.ple_key_proj.lora, w.d_ple_k, T, lw.ple_key_proj.rows, 0, s);
                if (lw.ple_val_proj.lora) launch_lora_add(w.d_ple_emb, *lw.ple_val_proj.lora, w.d_ple_v, T, lw.ple_val_proj.rows, 0, s);
            } else {
                bool ple_rot = (lw.ple_key_proj.hadamard_seed != 0 && lw.ple_key_proj.codec != Codec::BF16 &&
                                !lw.ple_key_proj.lora && !lw.ple_val_proj.lora);
                if (ple_rot) {
                    launch_fwht128_rademacher(w.d_ple_emb, w.d_rot, T, cfg_.ple_embed_dim,
                                              lw.ple_key_proj.hadamard_seed, false, s);
                }
                run_linear(r, lw.ple_key_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_k, T, false, ple_rot);
                run_linear(r, lw.ple_val_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_v, T, false, ple_rot);
            }
            launch_ple_gate_and_dilated_conv(
                w.d_hyper, w.d_ple_k, w.d_ple_v,
                lw.d_ple_norm_k, lw.d_ple_norm_q, lw.d_ple_norm_c, lw.d_ple_conv,
                state.rank[r].d_ple_conv, w.d_hyper, w.d_ple_gv, w.d_ple_gn,
                T, cfg_.hc_count, cfg_.hidden_size, cfg_.ple_conv_kernel_size, cfg_.ngram_size,
                cfg_.rms_norm_eps, s,
                save_mtp_snaps ? state.rank[r].d_ple_conv_snaps : nullptr);
        }

        // --- Attention / GDN Hyper-Connection Pre ---
        run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, T,
                     next_hc_prefused, next_hc_fp16, next_hc_inj_part);
        next_hc_prefused = false;
        next_hc_fp16 = false;
        next_hc_inj_part = false;
        if (calib_.active && r == 0) {
            launch_accum_diag_sq_fp32(w.d_hyper_norm, calib_.d_hc_attn_diag[l], T, cfg_.hc_hidden_size(), s);
            launch_accum_xxt_fp32(w.d_mixed, calib_.d_H_attn_in[l], T, cfg_.hidden_size, s);
        }

        if (!lw.is_full_attn) {
            // --- Gated DeltaNet (30 layers) — Fused QKVZAB + Conv1D + Inline FWHT-128! ---
            bool fused_gdn_conv = false;
            if (is_ft_codec(lw.gdn_qkv.codec) && is_ft_codec(lw.gdn_z.codec) &&
                lw.gdn_qkv.hadamard_seed == lw.gdn_z.hadamard_seed) {
                const void* ws[2]    = {lw.gdn_qkv.d_ptr, lw.gdn_z.d_ptr};
                float* ys[2]         = {w.d_qkv, w.d_z};
                const int ns[2]      = {lw.gdn_qkv.rows, lw.gdn_z.rows};
                const Codec cs[2]    = {lw.gdn_qkv.codec, lw.gdn_z.codec};
                const uint32_t os[2] = {lw.gdn_qkv.out_fwht_seed, lw.gdn_z.out_fwht_seed};
                launch_roq_ft_linear_reuse(w.d_mixed, T, cfg_.hidden_size, lw.gdn_qkv.hadamard_seed,
                                           2, ws, ys, ns, cs, os, s, 0);
                if (lw.gdn_qkv.lora) launch_lora_add(w.d_mixed, *lw.gdn_qkv.lora, w.d_qkv, T, lw.gdn_qkv.rows, 0, s);
                if (lw.gdn_z.lora)   launch_lora_add(w.d_mixed, *lw.gdn_z.lora,   w.d_z,   T, lw.gdn_z.rows,   0, s);
                run_linear(r, lw.gdn_a, w.d_mixed, w.d_a, T, false);
                run_linear(r, lw.gdn_b, w.d_mixed, w.d_b, T, false);
            } else {
                const bool gdn_has_lora = (lw.gdn_qkv.lora || lw.gdn_z.lora || lw.gdn_a.lora || lw.gdn_b.lora);
                bool gdn_rot = (lw.gdn_qkv.hadamard_seed != 0 && lw.gdn_qkv.codec != Codec::BF16 && !gdn_has_lora);
                bool can_gdn_fused = (T <= 6 && !gdn_has_lora &&
                    (lw.gdn_qkv.codec == Codec::ROQ_L4_INT || lw.gdn_qkv.codec == Codec::ROQ_L4_NF4 || lw.gdn_qkv.codec == Codec::ROQ_FP8M) &&
                    (lw.gdn_z.codec == Codec::ROQ_L4_INT || lw.gdn_z.codec == Codec::ROQ_L4_NF4 || lw.gdn_z.codec == Codec::ROQ_FP8M));
                bool inline_gdn_fwht = (can_gdn_fused && gdn_rot &&
                    (T == 1 || (T <= 5 && lw.gdn_qkv.is_soa && lw.gdn_z.is_soa && lw.gdn_qkv.codec == lw.gdn_z.codec)));
                if (gdn_rot && !inline_gdn_fwht) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, T, cfg_.hidden_size, lw.gdn_qkv.hadamard_seed, false, s);
                }
                if (can_gdn_fused) {
                    fused_gdn_conv = (T == 1 && !save_mtp_snaps);
                    launch_gdn_qkvzab_fused(gdn_rot && !inline_gdn_fwht ? w.d_rot : w.d_mixed, w.d_mixed,
                                            lw.gdn_qkv.d_ptr, lw.gdn_qkv.codec, lw.gdn_qkv.rows,
                                            lw.gdn_z.d_ptr, lw.gdn_z.codec, lw.gdn_z.rows,
                                            static_cast<const uint16_t*>(lw.gdn_a.d_ptr), lw.gdn_a.rows,
                                            static_cast<const uint16_t*>(lw.gdn_b.d_ptr), lw.gdn_b.rows,
                                            fused_gdn_conv ? w.d_qkv_conv : w.d_qkv, w.d_z, w.d_a, w.d_b,
                                            T, cfg_.hidden_size, s,
                                            fused_gdn_conv ? lw.d_gdn_conv : nullptr,
                                            fused_gdn_conv ? state.rank[r].d_gdn_conv[gdn_idx] : nullptr,
                                            inline_gdn_fwht ? lw.gdn_qkv.hadamard_seed : 0u,
                                            lw.gdn_qkv.is_soa && lw.gdn_z.is_soa);
                } else {
                    run_linear(r, lw.gdn_qkv, gdn_rot ? w.d_rot : w.d_mixed, w.d_qkv, T, false, gdn_rot);
                    run_linear(r, lw.gdn_z,   gdn_rot ? w.d_rot : w.d_mixed, w.d_z,   T, false, gdn_rot);
                    run_linear(r, lw.gdn_a,   w.d_mixed, w.d_a, T, false);
                    run_linear(r, lw.gdn_b,   w.d_mixed, w.d_b, T, false);
                }
            }

            if (!fused_gdn_conv) {
                launch_gdn_conv1d_silu(w.d_qkv, lw.d_gdn_conv, state.rank[r].d_gdn_conv[gdn_idx],
                                       w.d_qkv_conv, T, 8192 / tp_size_, cfg_.linear_conv_kernel_dim, s,
                                       save_mtp_snaps ? state.rank[r].d_gdn_conv_snaps[gdn_idx] : nullptr);
            }
            uint32_t out_seed = (lw.gdn_out.codec != Codec::BF16 && !lw.gdn_out.lora) ? lw.gdn_out.hadamard_seed : 0u;
            launch_gdn_recurrence_step(w.d_qkv_conv, w.d_a, w.d_b, lw.d_gdn_A_log, lw.d_gdn_dt_bias,
                                       state.rank[r].d_gdn_ssm[gdn_idx], w.d_attn_out,
                                       T, local_kh, local_vh, cfg_.linear_key_head_dim, s,
                                       save_mtp_snaps ? state.rank[r].d_gdn_ssm_snaps[gdn_idx] : nullptr,
                                       w.d_z, lw.d_gdn_norm, cfg_.rms_norm_eps, out_seed);
            if (calib_.active) {
                launch_accum_xxt_fp32(w.d_attn_out, calib_.d_H_attn_out[r][l], T, lw.gdn_out.cols, s);
            }
            run_linear(r, lw.gdn_out, w.d_attn_out, w.d_block_out, T, false, (out_seed != 0));
            ++gdn_idx;
        } else {
            // --- Qwen Sparse Attention + ROQ-KV (10 layers) — Fused Q(deinterleave)+K+V! ---
            auto& kv = state.rank[r].qsa_kv[qsa_idx];
            run_linear(r, lw.idx_qk, w.d_mixed, w.d_idx_qk, T, false);
            launch_qsa_indexer_update_and_select(
                w.d_idx_qk, lw.d_idx_q_ln, lw.d_idx_k_ln, kv, w.d_idx_sel, w.d_idx_nsel,
                state.cur_pos, T, cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(),
                cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, s, d_pos);

            if (is_ft_codec(lw.qsa_q.codec) && is_ft_codec(lw.qsa_k.codec) && is_ft_codec(lw.qsa_v.codec) &&
                lw.qsa_q.hadamard_seed == lw.qsa_k.hadamard_seed && lw.qsa_q.hadamard_seed == lw.qsa_v.hadamard_seed) {
                const void* ws[3]    = {lw.qsa_q.d_ptr, lw.qsa_k.d_ptr, lw.qsa_v.d_ptr};
                float* ys[3]         = {w.d_qkv, w.d_qsa_k, w.d_qsa_v};
                const int ns[3]      = {lw.qsa_q.rows, lw.qsa_k.rows, lw.qsa_v.rows};
                const Codec cs[3]    = {lw.qsa_q.codec, lw.qsa_k.codec, lw.qsa_v.codec};
                const uint32_t os[3] = {lw.qsa_q.out_fwht_seed, lw.qsa_k.out_fwht_seed, lw.qsa_v.out_fwht_seed};
                launch_roq_ft_linear_reuse(w.d_mixed, T, cfg_.hidden_size, lw.qsa_q.hadamard_seed,
                                           3, ws, ys, ns, cs, os, s, 0);
                if (lw.qsa_q.lora) launch_lora_add(w.d_mixed, *lw.qsa_q.lora, w.d_qkv,   T, lw.qsa_q.rows, 0, s);
                if (lw.qsa_k.lora) launch_lora_add(w.d_mixed, *lw.qsa_k.lora, w.d_qsa_k, T, lw.qsa_k.rows, 0, s);
                if (lw.qsa_v.lora) launch_lora_add(w.d_mixed, *lw.qsa_v.lora, w.d_qsa_v, T, lw.qsa_v.rows, 0, s);
                launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, T, local_qh, cfg_.head_dim, s);
            } else {
                const bool qsa_has_lora = (lw.qsa_q.lora || lw.qsa_k.lora || lw.qsa_v.lora);
                bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16 && !qsa_has_lora);
                bool can_qsa_fused = (T <= 6 && !qsa_has_lora &&
                    (lw.qsa_q.codec == Codec::ROQ_L4_INT || lw.qsa_q.codec == Codec::ROQ_L4_NF4 || lw.qsa_q.codec == Codec::ROQ_FP8M) &&
                    (lw.qsa_k.codec == Codec::ROQ_L4_INT || lw.qsa_k.codec == Codec::ROQ_L4_NF4 || lw.qsa_k.codec == Codec::ROQ_FP8M) &&
                    (lw.qsa_v.codec == Codec::ROQ_L4_INT || lw.qsa_v.codec == Codec::ROQ_L4_NF4 || lw.qsa_v.codec == Codec::ROQ_FP8M));
                bool inline_qsa_fwht = (can_qsa_fused && qsa_rot &&
                    (T == 1 || (T <= 5 && lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa &&
                                lw.qsa_q.codec == lw.qsa_k.codec && lw.qsa_q.codec == lw.qsa_v.codec)));
                if (qsa_rot && !inline_qsa_fwht) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, T, cfg_.hidden_size, lw.qsa_q.hadamard_seed, false, s);
                }
                const float* qkv_in = (qsa_rot && !inline_qsa_fwht) ? w.d_rot : w.d_mixed;
                if (can_qsa_fused) {
                    launch_qsa_qkv_deinterleave_fused(qkv_in,
                                                      lw.qsa_q.d_ptr, lw.qsa_q.codec, local_qh, cfg_.head_dim,
                                                      lw.qsa_k.d_ptr, lw.qsa_k.codec, lw.qsa_k.rows,
                                                      lw.qsa_v.d_ptr, lw.qsa_v.codec, lw.qsa_v.rows,
                                                      w.d_qsa_q, w.d_qsa_gate, w.d_qsa_k, w.d_qsa_v,
                                                      T, cfg_.hidden_size, s,
                                                      inline_qsa_fwht ? lw.qsa_q.hadamard_seed : 0u,
                                                      lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa);
                } else {
                    run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   T, false, qsa_rot);
                    launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, T, local_qh, cfg_.head_dim, s);
                    run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, T, false, qsa_rot);
                    run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, T, false, qsa_rot);
                }
            }

            launch_qsa_rope_and_kv_append(
                w.d_qsa_q, w.d_qsa_k, w.d_qsa_v, lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                state.cur_pos, T, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s, d_pos,
                (!use_dev_tok_pos) ? mm_mrope_pos3_[r] : nullptr, state.mrope_delta);

            bool pass_sparse = use_dev_tok_pos || (state.cur_pos + T > cfg_.indexer_budget);
            uint32_t o_seed = (!calib_.active && lw.qsa_o.codec != Codec::BF16 && !lw.qsa_o.lora) ? lw.qsa_o.hadamard_seed : 0u;
            launch_qsa_roqkv_attention(
                w.d_qsa_q, w.d_qsa_gate, kv,
                pass_sparse ? w.d_idx_sel : nullptr,
                pass_sparse ? w.d_idx_nsel : nullptr,
                w.d_attn_out, state.cur_pos, T, local_qh, local_kvh, cfg_.head_dim,
                cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(), dev_cb_[r], s, d_pos, o_seed);

            if (calib_.active) {
                launch_accum_xxt_fp32(w.d_attn_out, calib_.d_H_attn_out[r][l], T, lw.qsa_o.cols, s);
            }
            run_linear(r, lw.qsa_o, w.d_attn_out, w.d_block_out, T, false, (o_seed != 0));
            ++qsa_idx;
        }

        // Fused P2P All-Reduce + HC inject + next mlp_hc RMSNorm & FWHT-128 (+ fused hc.inject & FP16 HC for T>=16!)
        bool fuse_mlp_hc = can_fuse_hc(lw.mlp_hc);
        bool mlp_hc_fp16 = false;
        bool mlp_hc_inj_part = false;
        if (tp_size_ == 2 && T <= 6) {
            comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                          T, cfg_.hidden_size, cfg_.hc_count, s,
                                          fuse_mlp_hc ? lw.mlp_hc.d_hc_norm : nullptr,
                                          w.d_hyper_norm, w.d_rot, cfg_.rms_norm_eps,
                                          lw.mlp_hc.down.hadamard_seed);
        } else if (fuse_mlp_hc) {
            if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T * cfg_.hidden_size, s);
            if (distill_cap_ && r == 0 && (*distill_cap_->d_save_attn)[l]) {
                ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_attn)[l],
                                             w.d_block_out + static_cast<size_t>(distill_cap_->p0) * cfg_.hidden_size,
                                             static_cast<size_t>(distill_cap_->T_resp) * cfg_.hidden_size * 4,
                                             hipMemcpyDeviceToDevice, s));
            }
            mlp_hc_fp16 = can_hc_fp16(lw.mlp_hc);
            mlp_hc_inj_part = mlp_hc_fp16 && (lw.mlp_hc.inject.d_ptr != nullptr);
            launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                          lw.mlp_hc.d_hc_norm, w.d_hyper_norm, w.d_rot,
                                          cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                          lw.mlp_hc.down.hadamard_seed, s, T,
                                          mlp_hc_inj_part ? static_cast<const uint16_t*>(lw.mlp_hc.inject.d_ptr) : nullptr,
                                          mlp_hc_inj_part ? w.d_hc_inj_logits : nullptr,
                                          mlp_hc_fp16);
        } else {
            if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T * cfg_.hidden_size, s);
            if (distill_cap_ && r == 0 && (*distill_cap_->d_save_attn)[l]) {
                ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_attn)[l],
                                             w.d_block_out + static_cast<size_t>(distill_cap_->p0) * cfg_.hidden_size,
                                             static_cast<size_t>(distill_cap_->T_resp) * cfg_.hidden_size * 4,
                                             hipMemcpyDeviceToDevice, s));
            }
            launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                 T, cfg_.hc_count, cfg_.hidden_size, s);
            fuse_mlp_hc = false;
        }

        // --- MoE Hyper-Connection Pre ---
        run_hc_block(r, lw.mlp_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, T,
                     fuse_mlp_hc, mlp_hc_fp16, mlp_hc_inj_part);
        if (calib_.active) {
            if (r == 0) launch_accum_diag_sq_fp32(w.d_hyper_norm, calib_.d_hc_mlp_diag[l], T, cfg_.hc_hidden_size(), s);
            if (r == calib_.moe_in_rank) launch_accum_xxt_fp32(w.d_mixed, calib_.d_H_moe_in[l], T, cfg_.hidden_size, s);
        }

        // 1. Router (BF16) + fused shared_e_gate + fused FWHT-128 -> eliminates 40 fwht128 launches/tok!
        bool need_moe_rot = (lw.moe_experts_gu.hadamard_seed != 0 && lw.moe_experts_gu.codec != Codec::BF16);
        launch_moe_topk_router(w.d_mixed, static_cast<const uint16_t*>(lw.moe_router.d_ptr),
                               w.d_topk_ids, w.d_topk_w,
                               T, cfg_.hidden_size, cfg_.num_experts, cfg_.num_experts_per_tok, s,
                               static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr), w.d_shared_gate,
                               need_moe_rot ? w.d_rot : nullptr,
                               need_moe_rot ? lw.moe_experts_gu.hadamard_seed : 0u);

        // 2. Routed experts + fused shared expert (gate+up+SwiGLU + inline FWHT + down+sigmoid_add!)
        if (is_ft_codec(lw.moe_experts_gu.codec) && is_ft_codec(lw.moe_experts_dn.codec)) {
            launch_roq_ft_moe_forward(w.d_mixed, w.d_topk_ids, w.d_topk_w,
                                      lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                      lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                      lw.moe_experts_gu.hadamard_seed, lw.moe_experts_gu.out_fwht_seed,
                                      lw.moe_experts_dn.hadamard_seed, lw.moe_experts_dn.out_fwht_seed,
                                      w.d_moe_inter, w.d_block_out,
                                      T, cfg_.hidden_size, local_inter, cfg_.hidden_size,
                                      0, cfg_.num_experts, cfg_.num_experts_per_tok,
                                      FtMoeAct::SWIGLU, 0.0f, 0.0f, false, s);
            if (lw.moe_experts_dn.lora) {
                launch_lora_moe_down_add(w.d_moe_inter, nullptr, w.d_topk_ids, w.d_topk_w,
                                         *lw.moe_experts_dn.lora, w.d_block_out,
                                         T, cfg_.num_experts_per_tok, cfg_.num_experts_per_tok, s);
            }
            if (lw.shared_gate.d_ptr != nullptr && lw.shared_up.d_ptr != nullptr && lw.shared_down.d_ptr != nullptr) {
                const int sh_inter = lw.shared_gate.rows;
                if (is_ft_codec(lw.shared_gate.codec) && is_ft_codec(lw.shared_up.codec) &&
                    lw.shared_gate.hadamard_seed == lw.shared_up.hadamard_seed) {
                    const void* ws[2]    = {lw.shared_gate.d_ptr, lw.shared_up.d_ptr};
                    float* ys[2]         = {w.d_qkv, w.d_z};
                    const int ns[2]      = {sh_inter, sh_inter};
                    const Codec cs[2]    = {lw.shared_gate.codec, lw.shared_up.codec};
                    const uint32_t os[2] = {lw.shared_gate.out_fwht_seed, lw.shared_up.out_fwht_seed};
                    launch_roq_ft_linear_reuse(w.d_mixed, T, cfg_.hidden_size, lw.shared_gate.hadamard_seed,
                                               2, ws, ys, ns, cs, os, s, 0);
                    if (lw.shared_gate.lora) launch_lora_add(w.d_mixed, *lw.shared_gate.lora, w.d_qkv, T, sh_inter, 0, s);
                    if (lw.shared_up.lora)   launch_lora_add(w.d_mixed, *lw.shared_up.lora,   w.d_z,   T, sh_inter, 0, s);
                } else {
                    run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, T, false);
                    run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   T, false);
                }
                launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, T * sh_inter, s);
                run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, T, false);
                launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, T, cfg_.hidden_size, s);
            }
        } else {
            const float* moe_x = need_moe_rot ? w.d_rot : w.d_mixed;
            const bool sh_has_lora = (lw.shared_gate.lora || lw.shared_up.lora || lw.shared_down.lora);
            const bool moe_is_soa = lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
                                    (!lw.shared_gate.d_ptr || sh_has_lora || (lw.shared_gate.is_soa && lw.shared_up.is_soa && lw.shared_down.is_soa));
            launch_roq_moe_forward(moe_x, w.d_topk_ids, w.d_topk_w,
                                   lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                   lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                   lw.moe_experts_dn.hadamard_seed,
                                   w.d_block_out, w.d_moe_inter,
                                   T, cfg_.hidden_size, local_inter, cfg_.num_experts,
                                   cfg_.num_experts_per_tok, dev_cb_[r], s, false,
                                   sh_has_lora ? nullptr : w.d_mixed,
                                   sh_has_lora ? nullptr : lw.shared_gate.d_ptr,
                                   sh_has_lora ? nullptr : lw.shared_up.d_ptr,
                                   sh_has_lora ? nullptr : lw.shared_down.d_ptr,
                                   lw.shared_gate.codec,
                                   lw.shared_gate.hadamard_seed, lw.shared_down.hadamard_seed,
                                   sh_has_lora ? nullptr : w.d_shared_gate, moe_is_soa, w.d_dedup,
                                   lw.moe_experts_dn.lora);
            if (sh_has_lora && lw.shared_gate.d_ptr && lw.shared_up.d_ptr && lw.shared_down.d_ptr) {
                const int sh_inter = lw.shared_gate.rows;
                run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, T, false);
                run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   T, false);
                launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, T * sh_inter, s);
                run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, T, false);
                launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, T, cfg_.hidden_size, s);
            }
        }
        if (calib_.active) {
            launch_accum_moe_stats_fp32(w.d_topk_ids, w.d_moe_inter,
                                        calib_.d_route_counts[r][l], calib_.d_moe_dn_diag[r][l],
                                        T, cfg_.num_experts_per_tok, local_inter, cfg_.num_experts,
                                        cfg_.num_experts_per_tok + 1, s);
        }

        // Fused P2P All-Reduce + HC inject + next layer's attn_hc (or final_mixer) RMSNorm & FWHT-128!
        const HCWeightsGPU* next_hc = nullptr;
        if (l + 1 < cfg_.num_hidden_layers) {
            if (!layers_[r][l + 1].has_ple && can_fuse_hc(layers_[r][l + 1].attn_hc)) {
                next_hc = &layers_[r][l + 1].attn_hc;
            }
        } else if (can_fuse_hc(final_mixer_[r])) {
            next_hc = &final_mixer_[r];
        }
        next_hc_prefused = (next_hc != nullptr);

        if (tp_size_ == 2 && T <= 6) {
            comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                          T, cfg_.hidden_size, cfg_.hc_count, s,
                                          next_hc ? next_hc->d_hc_norm : nullptr,
                                          w.d_hyper_norm, w.d_rot, cfg_.rms_norm_eps,
                                          next_hc ? next_hc->down.hadamard_seed : 0u);
        } else if (next_hc != nullptr) {
            if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T * cfg_.hidden_size, s);
            if (distill_cap_ && r == 0 && (*distill_cap_->d_save_moe)[l]) {
                ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_moe)[l],
                                             w.d_block_out + static_cast<size_t>(distill_cap_->p0) * cfg_.hidden_size,
                                             static_cast<size_t>(distill_cap_->T_resp) * cfg_.hidden_size * 4,
                                             hipMemcpyDeviceToDevice, s));
            }
            next_hc_fp16 = can_hc_fp16(*next_hc);
            next_hc_inj_part = next_hc_fp16 && (next_hc->inject.d_ptr != nullptr);
            launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                          next_hc->d_hc_norm, w.d_hyper_norm, w.d_rot,
                                          cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                          next_hc->down.hadamard_seed, s, T,
                                          next_hc_inj_part ? static_cast<const uint16_t*>(next_hc->inject.d_ptr) : nullptr,
                                          next_hc_inj_part ? w.d_hc_inj_logits : nullptr,
                                          next_hc_fp16);
        } else {
            if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T * cfg_.hidden_size, s);
            if (distill_cap_ && r == 0 && (*distill_cap_->d_save_moe)[l]) {
                ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_moe)[l],
                                             w.d_block_out + static_cast<size_t>(distill_cap_->p0) * cfg_.hidden_size,
                                             static_cast<size_t>(distill_cap_->T_resp) * cfg_.hidden_size * 4,
                                             hipMemcpyDeviceToDevice, s));
            }
            launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                 T, cfg_.hc_count, cfg_.hidden_size, s);
            next_hc_prefused = false;
            next_hc_fp16 = false;
            next_hc_inj_part = false;
        }
    }

    // Capture 4-branch pre-mixer hyper state [T, 8192] BEFORE final_mixer for exact Qwen4 MTP!
    if (capture_last_hidden) {
        ROQ_HIP_CHECK(hipMemcpyAsync(w.d_last_hidden, w.d_hyper,
                                     static_cast<size_t>(T) * cfg_.hc_hidden_size() * sizeof(float),
                                     hipMemcpyDeviceToDevice, s));
    }

    // --- Final Hyper-Connection Mixer (collapses [T, 8192] -> [T, 2048]) ---
    run_hc_block(r, final_mixer_[r], w.d_hyper, w.d_mixed, nullptr, T,
                 next_hc_prefused, next_hc_fp16, false);
    if (calib_.active && r == 0) {
        launch_accum_xxt_fp32(w.d_mixed, calib_.d_H_lm_head, T, cfg_.hidden_size, s);
    }

    // --- LM Head (vocab-sharded across TP=2!) ---
    // NOTE: Do NOT do unpinned D2H hipMemcpyAsync here — caller copies after BOTH ranks are enqueued!
    if (gpu_argmax_only) {
        if (!lm_head_[r].lora && is_ft_codec(lm_head_[r].codec) && T <= 8) {
            launch_roq_ft_lm_head_argmax(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec,
                                         lm_head_[r].hadamard_seed, lm_head_[r].out_fwht_seed,
                                         T, local_vocab_[r], cfg_.hidden_size,
                                         w.d_argmax_vals, w.d_argmax_idx,
                                         w.d_out_val, w.d_out_idx, s);
        } else if (!lm_head_[r].lora && lm_head_[r].is_soa && T <= 5 &&
            (lm_head_[r].codec == Codec::ROQ_L4_NF4 || lm_head_[r].codec == Codec::ROQ_L4_INT || lm_head_[r].codec == Codec::ROQ_FP8M)) {
            uint32_t lm_seed = (lm_head_[r].codec != Codec::BF16) ? lm_head_[r].hadamard_seed : 0u;
            launch_roq_lm_head_argmax_batched(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec, lm_seed,
                                              T, local_vocab_[r], cfg_.hidden_size,
                                              w.d_argmax_vals, w.d_argmax_idx,
                                              w.d_out_val, w.d_out_idx, s);
        } else {
            run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, T, false);
            for (int k = 0; k < T; ++k) {
                launch_argmax_fp32(w.d_logits + static_cast<size_t>(k) * local_vocab_[r],
                                   local_vocab_[r], w.d_argmax_vals, w.d_argmax_idx,
                                   w.d_out_val + k, w.d_out_idx + k, s);
            }
        }
    } else if (out_local_logits != nullptr) {
        if (return_all_logits) {
            run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, T, false);
        } else {
            run_linear(r, lm_head_[r], w.d_mixed + static_cast<size_t>(T - 1) * cfg_.hidden_size,
                       w.d_logits, 1, false);
        }
    }
}

int32_t RoqEngine::decode_step_greedy_graphed(int32_t token_id, SequenceState& state) {
    if (state.ensure_capacity(state.cur_pos + 16)) {
        pers_state_id_ = 0;
        pers_mtp_state_id_ = 0;
        destroy_decode_graphs();
    }
    // 1. Gather 16 compressed PLE rows on CPU (<3 us)
    int64_t ngram_ids[16];
    cfg_.compute_ple_ngram_ids(&token_id, 1, state.ple_prev_tokens, ngram_ids);
    ple_table_.gather_to_staging(ngram_ids, 1);
    state.ple_prev_tokens[0] = state.ple_prev_tokens[1];
    state.ple_prev_tokens[1] = token_id;

    // Phase 3: Persistent Cooperative 1-Launch Decode Mega-Kernel!
    const size_t ple_bytes = 16 * ple_table_.row_bytes;
    if (can_use_persistent_decode()) {
        ensure_persistent_decode(state);
        if (tp_size_ == 2) {
            std::atomic<int> ready{0};
            dual_runner_.run_both([&](int r) {
                *ws_[r].h_decode_tok = token_id;
                *ws_[r].h_decode_pos = state.cur_pos;
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
                ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging, ple_bytes, hipMemcpyHostToDevice, stream_[r]));
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) { ROQ_CPU_PAUSE(); }
                launch_persistent_decode(d_pers_args_[r], pers_use_vq_, state.kv_codec, pers_grid_, stream_[r]);
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
                ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
            });
        } else {
            *ws_[0].h_decode_tok = token_id;
            *ws_[0].h_decode_pos = state.cur_pos;
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_tok, ws_[0].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_pos, ws_[0].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[0], ple_table_.h_staging, ple_bytes, hipMemcpyHostToDevice, stream_[0]));
            launch_persistent_decode(d_pers_args_[0], pers_use_vq_, state.kv_codec, pers_grid_, stream_[0]);
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_val, ws_[0].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[0]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[0]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
        }
        state.cur_pos += 1;
        for (int r = 0; r < tp_size_; ++r) {
            for (auto& kv : state.rank[r].qsa_kv) kv.cur_tokens = state.cur_pos;
        }
        if (std::getenv("ROQ_PERS_PROF") && state.cur_pos == 80) {
            PersistentDecodeArgs ha{};
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpy(&ha, d_pers_args_[0], sizeof(ha), hipMemcpyDeviceToHost));
            if (ha.d_prof_ns) {
                uint64_t p[16];
                ROQ_HIP_CHECK(hipMemcpy(p, ha.d_prof_ns, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
                // s_memrealtime is 100 MHz (10 ns/tick) -> divide by 100.0 for us!
                const char* nm[12] = {"embed","ple","hc(81x)","gdn_qkv(30x)","gdn_rec(30x)","gdn_out(30x)",
                                      "qsa(10x)","p2p(80x)","moe_rtr(40x)","moe_gu(40x)","moe_dn(40x)","lm_head"};
                double tot = 0;
                for (int i = 0; i < 12; ++i) tot += p[i] / 100.0;
                fprintf(stderr, "\n[PersistentProfile 1-tok total=%.2f us (%.1f tok/s)]\n", tot, 1e6 / tot);
                for (int i = 0; i < 12; ++i) {
                    fprintf(stderr, "  %-14s: %7.1f us (%4.1f%%)\n", nm[i], p[i] / 100.0, 100.0 * (p[i] / 100.0) / tot);
                }
            }
        }
        if (tp_size_ == 1) return *ws_[0].h_out_idx;
        return (*ws_[0].h_out_val >= *ws_[1].h_out_val)
                   ? (*ws_[0].h_out_idx)
                   : (vocab_offset_[1] + *ws_[1].h_out_idx);
    }

    // 2. Capture HIP Graph once per SequenceState (uses device pointers for tok/pos so it replays forever!)
    if (decode_graph_state_id_ != state.state_id || decode_graph_[0] == nullptr) {
        destroy_decode_graphs();
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamBeginCapture(stream_[r], hipStreamCaptureModeRelaxed));
            enqueue_rank_chunk(r, nullptr, 1, state, true, true, nullptr, false, false);
            hipGraph_t g = nullptr;
            ROQ_HIP_CHECK(hipStreamEndCapture(stream_[r], &g));
            ROQ_HIP_CHECK(hipGraphInstantiate(&decode_graph_[r], g, nullptr, nullptr, 0));
            ROQ_HIP_CHECK(hipGraphDestroy(g));
        }
        decode_graph_state_id_ = state.state_id;
    }

    // 3. Upload 8 bytes from PINNED memory + PLE rows & launch BOTH HIP Graphs SIMULTANEOUSLY!
    if (tp_size_ == 2) {
        std::atomic<int> ready{0};
        dual_runner_.run_both([&](int r) {
            *ws_[r].h_decode_tok = token_id;
            *ws_[r].h_decode_pos = state.cur_pos;
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging, ple_bytes, hipMemcpyHostToDevice, stream_[r]));
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) { ROQ_CPU_PAUSE(); }
            ROQ_HIP_CHECK(hipGraphLaunch(decode_graph_[r], stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        });
    } else {
        *ws_[0].h_decode_tok = token_id;
        *ws_[0].h_decode_pos = state.cur_pos;
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_tok, ws_[0].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_pos, ws_[0].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[0], ple_table_.h_staging, ple_bytes, hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipGraphLaunch(decode_graph_[0], stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_val, ws_[0].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
    }

    state.cur_pos += 1;
    for (int r = 0; r < tp_size_; ++r) {
        for (auto& kv : state.rank[r].qsa_kv) kv.cur_tokens = state.cur_pos;
    }

    if (tp_size_ == 1) return *ws_[0].h_out_idx;
    return (*ws_[0].h_out_val >= *ws_[1].h_out_val)
               ? (*ws_[0].h_out_idx)
               : (vocab_offset_[1] + *ws_[1].h_out_idx);
}

// Phase 4: True Continuous-Batched Decode (B=1..64 active sequences sharing ONE weight pass!)
// Supports heterogeneous per-sequence context lengths (16K..1M dynamic ROQ-KV4/FP8)!
void RoqEngine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                    std::vector<SequenceState*>& states,
                                    std::vector<int32_t>& out_next_tokens) {
    const int B = static_cast<int>(tokens.size());
    out_next_tokens.resize(B);
    if (B == 0) return;
    if (B == 1) {
        out_next_tokens[0] = decode_step_greedy_graphed(tokens[0], *states[0]);
        return;
    }
    if (B > 64) throw std::runtime_error("decode_batch_greedy supports B <= 64");

    // 1. Ensure dynamic KV capacity & gather PLE rows for all B active sequences
    for (int b = 0; b < B; ++b) {
        if (states[b]->ensure_capacity(states[b]->cur_pos + 16)) {
            pers_state_id_ = 0;
            pers_mtp_state_id_ = 0;
            destroy_decode_graphs();
        }
    }
    std::vector<int64_t> ngram_ids(static_cast<size_t>(B) * 16);
    for (int b = 0; b < B; ++b) {
        cfg_.compute_ple_ngram_ids(&tokens[b], 1, states[b]->ple_prev_tokens, ngram_ids.data() + static_cast<size_t>(b) * 16);
        states[b]->ple_prev_tokens[0] = states[b]->ple_prev_tokens[1];
        states[b]->ple_prev_tokens[1] = tokens[b];
    }
    ple_table_.gather_to_staging(ngram_ids.data(), B);
    const size_t ple_bytes = static_cast<size_t>(B) * 16 * ple_table_.row_bytes;

    auto run_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& w = ws_[r];
        hipStream_t s = stream_[r];

        std::memcpy(w.h_decode_tok, tokens.data(), static_cast<size_t>(B) * sizeof(int32_t));
        const int num_gdn = static_cast<int>(states[0]->rank[r].d_gdn_conv.size());
        for (int gi = 0; gi < num_gdn; ++gi) {
            for (int b = 0; b < B; ++b) {
                w.h_batch_gdn_ptrs[gi * 64 + b]             = states[b]->rank[r].d_gdn_conv[gi];
                w.h_batch_gdn_ptrs[(30 + gi) * 64 + b]      = states[b]->rank[r].d_gdn_ssm[gi];
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(w.d_batch_gdn_ptrs, w.h_batch_gdn_ptrs,
                                     60 * 64 * sizeof(float*), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(w.d_decode_tok, w.h_decode_tok,
                                     static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging,
                                     ple_bytes, hipMemcpyHostToDevice, s));

        lookup_embed_tokens(r, w.d_decode_tok, B, w.d_hyper, true);

        const int local_kh    = cfg_.linear_num_key_heads / tp_size_;
        const int local_vh    = cfg_.linear_num_value_heads / tp_size_;
        const int local_qh    = cfg_.num_attention_heads / tp_size_;
        const int local_kvh   = cfg_.num_key_value_heads / tp_size_;
        const int local_inter = cfg_.moe_intermediate_size / tp_size_;
        const int local_qkv   = 8192 / tp_size_;
        const int q_stride    = local_qh * cfg_.head_dim;
        const int kv_stride   = local_kvh * cfg_.head_dim;

        auto can_fuse_hc = [&](const HCWeightsGPU& hc) {
            return (!hc.down.lora && !hc.up.lora &&
                    (hc.down.codec == Codec::ROQ_L4_INT || hc.down.codec == Codec::ROQ_L4_NF4 || hc.down.codec == Codec::ROQ_FP8M) &&
                    (hc.up.codec == Codec::ROQ_L4_INT || hc.up.codec == Codec::ROQ_L4_NF4 || hc.up.codec == Codec::ROQ_FP8M));
        };
        bool next_hc_prefused = false;
        int gdn_idx = 0, qsa_idx = 0;

        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = layers_[r][l];

            if (lw.has_ple) {
                next_hc_prefused = false;
                launch_ple_dequant_rows(ple_table_.d_staging[r], w.d_ple_emb, B, 16, 128,
                                        ple_table_.codec, ple_table_.hadamard_seed, dev_cb_[r], s);
                bool ple_rot = (lw.ple_key_proj.hadamard_seed != 0 && lw.ple_key_proj.codec != Codec::BF16 &&
                                !lw.ple_key_proj.lora && !lw.ple_val_proj.lora);
                if (ple_rot) {
                    launch_fwht128_rademacher(w.d_ple_emb, w.d_rot, B, cfg_.ple_embed_dim,
                                              lw.ple_key_proj.hadamard_seed, false, s);
                }
                run_linear(r, lw.ple_key_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_k, B, false, ple_rot);
                run_linear(r, lw.ple_val_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_v, B, false, ple_rot);
                for (int b = 0; b < B; ++b) {
                    launch_ple_gate_and_dilated_conv(
                        w.d_hyper + static_cast<size_t>(b) * cfg_.hc_hidden_size(),
                        w.d_ple_k + static_cast<size_t>(b) * cfg_.hc_hidden_size(),
                        w.d_ple_v + static_cast<size_t>(b) * cfg_.hidden_size,
                        lw.d_ple_norm_k, lw.d_ple_norm_q, lw.d_ple_norm_c, lw.d_ple_conv,
                        states[b]->rank[r].d_ple_conv,
                        w.d_hyper + static_cast<size_t>(b) * cfg_.hc_hidden_size(),
                        w.d_ple_gv + static_cast<size_t>(b) * cfg_.hc_hidden_size(),
                        w.d_ple_gn + static_cast<size_t>(b) * cfg_.hc_hidden_size(),
                        1, cfg_.hc_count, cfg_.hidden_size, cfg_.ple_conv_kernel_size, cfg_.ngram_size,
                        cfg_.rms_norm_eps, s, nullptr);
                }
            }

            // Attention / GDN HC Pre (1 shared weight pass for all B sequences!)
            run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, B, next_hc_prefused);
            next_hc_prefused = false;

            if (!lw.is_full_attn) {
                const bool gdn_has_lora = (lw.gdn_qkv.lora || lw.gdn_z.lora || lw.gdn_a.lora || lw.gdn_b.lora);
                bool gdn_rot = (lw.gdn_qkv.hadamard_seed != 0 && lw.gdn_qkv.codec != Codec::BF16 && !gdn_has_lora);
                bool can_gdn_fused = (B <= 6 && !gdn_has_lora &&
                    (lw.gdn_qkv.codec == Codec::ROQ_L4_INT || lw.gdn_qkv.codec == Codec::ROQ_L4_NF4 || lw.gdn_qkv.codec == Codec::ROQ_FP8M) &&
                    (lw.gdn_z.codec == Codec::ROQ_L4_INT || lw.gdn_z.codec == Codec::ROQ_L4_NF4 || lw.gdn_z.codec == Codec::ROQ_FP8M));
                bool inline_gdn_fwht = (can_gdn_fused && gdn_rot && B <= 5 &&
                    lw.gdn_qkv.is_soa && lw.gdn_z.is_soa && lw.gdn_qkv.codec == lw.gdn_z.codec);
                if (gdn_rot && !inline_gdn_fwht) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, B, cfg_.hidden_size, lw.gdn_qkv.hadamard_seed, false, s);
                }
                if (can_gdn_fused) {
                    launch_gdn_qkvzab_fused(gdn_rot && !inline_gdn_fwht ? w.d_rot : w.d_mixed, w.d_mixed,
                                            lw.gdn_qkv.d_ptr, lw.gdn_qkv.codec, lw.gdn_qkv.rows,
                                            lw.gdn_z.d_ptr, lw.gdn_z.codec, lw.gdn_z.rows,
                                            static_cast<const uint16_t*>(lw.gdn_a.d_ptr), lw.gdn_a.rows,
                                            static_cast<const uint16_t*>(lw.gdn_b.d_ptr), lw.gdn_b.rows,
                                            w.d_qkv, w.d_z, w.d_a, w.d_b,
                                            B, cfg_.hidden_size, s, nullptr, nullptr,
                                            inline_gdn_fwht ? lw.gdn_qkv.hadamard_seed : 0u,
                                            lw.gdn_qkv.is_soa && lw.gdn_z.is_soa);
                } else {
                    run_linear(r, lw.gdn_qkv, gdn_rot ? w.d_rot : w.d_mixed, w.d_qkv, B, false, gdn_rot);
                    run_linear(r, lw.gdn_z,   gdn_rot ? w.d_rot : w.d_mixed, w.d_z,   B, false, gdn_rot);
                    run_linear(r, lw.gdn_a,   w.d_mixed, w.d_a, B, false);
                    run_linear(r, lw.gdn_b,   w.d_mixed, w.d_b, B, false);
                }
                uint32_t out_seed = (lw.gdn_out.codec != Codec::BF16 && !lw.gdn_out.lora) ? lw.gdn_out.hadamard_seed : 0u;
                launch_gdn_conv1d_silu_batched(w.d_qkv, lw.d_gdn_conv,
                                               w.d_batch_gdn_ptrs + gdn_idx * 64,
                                               w.d_qkv_conv, B, local_qkv, cfg_.linear_conv_kernel_dim, s);
                launch_gdn_recurrence_batched(w.d_qkv_conv, w.d_a, w.d_b,
                                              lw.d_gdn_A_log, lw.d_gdn_dt_bias,
                                              w.d_batch_gdn_ptrs + (30 + gdn_idx) * 64,
                                              w.d_attn_out, B, local_kh, local_vh, cfg_.linear_key_head_dim,
                                              w.d_z, lw.d_gdn_norm, cfg_.rms_norm_eps, out_seed, s);
                run_linear(r, lw.gdn_out, w.d_attn_out, w.d_block_out, B, false, (out_seed != 0));
                ++gdn_idx;
            } else {
                run_linear(r, lw.idx_qk, w.d_mixed, w.d_idx_qk, B, false);
                const bool qsa_has_lora = (lw.qsa_q.lora || lw.qsa_k.lora || lw.qsa_v.lora);
                bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16 && !qsa_has_lora);
                bool can_qsa_fused = (B <= 6 && !qsa_has_lora &&
                    (lw.qsa_q.codec == Codec::ROQ_L4_INT || lw.qsa_q.codec == Codec::ROQ_L4_NF4 || lw.qsa_q.codec == Codec::ROQ_FP8M) &&
                    (lw.qsa_k.codec == Codec::ROQ_L4_INT || lw.qsa_k.codec == Codec::ROQ_L4_NF4 || lw.qsa_k.codec == Codec::ROQ_FP8M) &&
                    (lw.qsa_v.codec == Codec::ROQ_L4_INT || lw.qsa_v.codec == Codec::ROQ_L4_NF4 || lw.qsa_v.codec == Codec::ROQ_FP8M));
                bool inline_qsa_fwht = (can_qsa_fused && qsa_rot && B <= 5 &&
                    lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa &&
                    lw.qsa_q.codec == lw.qsa_k.codec && lw.qsa_q.codec == lw.qsa_v.codec);
                if (qsa_rot && !inline_qsa_fwht) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, B, cfg_.hidden_size, lw.qsa_q.hadamard_seed, false, s);
                }
                const float* qkv_in = (qsa_rot && !inline_qsa_fwht) ? w.d_rot : w.d_mixed;
                if (can_qsa_fused) {
                    launch_qsa_qkv_deinterleave_fused(qkv_in,
                                                      lw.qsa_q.d_ptr, lw.qsa_q.codec, local_qh, cfg_.head_dim,
                                                      lw.qsa_k.d_ptr, lw.qsa_k.codec, lw.qsa_k.rows,
                                                      lw.qsa_v.d_ptr, lw.qsa_v.codec, lw.qsa_v.rows,
                                                      w.d_qsa_q, w.d_qsa_gate, w.d_qsa_k, w.d_qsa_v,
                                                      B, cfg_.hidden_size, s,
                                                      inline_qsa_fwht ? lw.qsa_q.hadamard_seed : 0u,
                                                      lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa);
                } else {
                    run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   B, false, qsa_rot);
                    launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, B, local_qh, cfg_.head_dim, s);
                    run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, B, false, qsa_rot);
                    run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, B, false, qsa_rot);
                }
                uint32_t o_seed = (lw.qsa_o.codec != Codec::BF16 && !lw.qsa_o.lora) ? lw.qsa_o.hadamard_seed : 0u;
                for (int b = 0; b < B; ++b) {
                    auto& kv = states[b]->rank[r].qsa_kv[qsa_idx];
                    const int pos = states[b]->cur_pos;
                    launch_qsa_indexer_update_and_select(
                        w.d_idx_qk + static_cast<size_t>(b) * 640, lw.d_idx_q_ln, lw.d_idx_k_ln,
                        kv, w.d_idx_sel + static_cast<size_t>(b) * 512, w.d_idx_nsel + b,
                        pos, 1, cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(),
                        cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, s, nullptr);
                    launch_qsa_rope_and_kv_append(
                        w.d_qsa_q + static_cast<size_t>(b) * q_stride,
                        w.d_qsa_k + static_cast<size_t>(b) * kv_stride,
                        w.d_qsa_v + static_cast<size_t>(b) * kv_stride,
                        lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                        pos, 1, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                        cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s, nullptr, nullptr, states[b]->mrope_delta);
                    bool pass_sparse = (pos + 1 > cfg_.indexer_budget);
                    launch_qsa_roqkv_attention(
                        w.d_qsa_q + static_cast<size_t>(b) * q_stride,
                        w.d_qsa_gate + static_cast<size_t>(b) * q_stride,
                        kv,
                        pass_sparse ? (w.d_idx_sel + static_cast<size_t>(b) * 512) : nullptr,
                        pass_sparse ? (w.d_idx_nsel + b) : nullptr,
                        w.d_attn_out + static_cast<size_t>(b) * q_stride,
                        pos, 1, local_qh, local_kvh, cfg_.head_dim,
                        cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(), dev_cb_[r], s, nullptr, o_seed);
                }
                run_linear(r, lw.qsa_o, w.d_attn_out, w.d_block_out, B, false, (o_seed != 0));
                ++qsa_idx;
            }

            // P2P AllReduce + HC Inject + mlp_hc Pre
            bool fuse_mlp_hc = can_fuse_hc(lw.mlp_hc);
            if (tp_size_ == 2 && B <= 6) {
                comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                              B, cfg_.hidden_size, cfg_.hc_count, s,
                                              fuse_mlp_hc ? lw.mlp_hc.d_hc_norm : nullptr,
                                              w.d_hyper_norm, w.d_rot, cfg_.rms_norm_eps,
                                              lw.mlp_hc.down.hadamard_seed);
            } else if (fuse_mlp_hc) {
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s);
                launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                              lw.mlp_hc.d_hc_norm, w.d_hyper_norm, w.d_rot,
                                              cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                              lw.mlp_hc.down.hadamard_seed, s, B);
            } else {
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s);
                launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                     B, cfg_.hc_count, cfg_.hidden_size, s);
                fuse_mlp_hc = false;
            }
            run_hc_block(r, lw.mlp_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, B, fuse_mlp_hc);

            // Batched MoE Router + Grouped Experts (1 shared weight pass for all B sequences!)
            bool need_moe_rot = (lw.moe_experts_gu.hadamard_seed != 0 && lw.moe_experts_gu.codec != Codec::BF16);
            launch_moe_topk_router(w.d_mixed, static_cast<const uint16_t*>(lw.moe_router.d_ptr),
                                   w.d_topk_ids, w.d_topk_w,
                                   B, cfg_.hidden_size, cfg_.num_experts, cfg_.num_experts_per_tok, s,
                                   static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr), w.d_shared_gate,
                                   need_moe_rot ? w.d_rot : nullptr,
                                   need_moe_rot ? lw.moe_experts_gu.hadamard_seed : 0u);
            if (is_ft_codec(lw.moe_experts_gu.codec) && is_ft_codec(lw.moe_experts_dn.codec)) {
                launch_roq_ft_moe_forward(w.d_mixed, w.d_topk_ids, w.d_topk_w,
                                          lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                          lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                          lw.moe_experts_gu.hadamard_seed, lw.moe_experts_gu.out_fwht_seed,
                                          lw.moe_experts_dn.hadamard_seed, lw.moe_experts_dn.out_fwht_seed,
                                          w.d_moe_inter, w.d_block_out,
                                          B, cfg_.hidden_size, local_inter, cfg_.hidden_size,
                                          0, cfg_.num_experts, cfg_.num_experts_per_tok,
                                          FtMoeAct::SWIGLU, 0.0f, 0.0f, false, s);
                if (lw.moe_experts_dn.lora) {
                    launch_lora_moe_down_add(w.d_moe_inter, nullptr, w.d_topk_ids, w.d_topk_w,
                                             *lw.moe_experts_dn.lora, w.d_block_out,
                                             B, cfg_.num_experts_per_tok, cfg_.num_experts_per_tok, s);
                }
                if (lw.shared_gate.d_ptr != nullptr && lw.shared_up.d_ptr != nullptr && lw.shared_down.d_ptr != nullptr) {
                    const int sh_inter = lw.shared_gate.rows;
                    if (is_ft_codec(lw.shared_gate.codec) && is_ft_codec(lw.shared_up.codec) &&
                        lw.shared_gate.hadamard_seed == lw.shared_up.hadamard_seed) {
                        const void* ws[2]    = {lw.shared_gate.d_ptr, lw.shared_up.d_ptr};
                        float* ys[2]         = {w.d_qkv, w.d_z};
                        const int ns[2]      = {sh_inter, sh_inter};
                        const Codec cs[2]    = {lw.shared_gate.codec, lw.shared_up.codec};
                        const uint32_t os[2] = {lw.shared_gate.out_fwht_seed, lw.shared_up.out_fwht_seed};
                        launch_roq_ft_linear_reuse(w.d_mixed, B, cfg_.hidden_size, lw.shared_gate.hadamard_seed,
                                                   2, ws, ys, ns, cs, os, s, 0);
                        if (lw.shared_gate.lora) launch_lora_add(w.d_mixed, *lw.shared_gate.lora, w.d_qkv, B, sh_inter, 0, s);
                        if (lw.shared_up.lora)   launch_lora_add(w.d_mixed, *lw.shared_up.lora,   w.d_z,   B, sh_inter, 0, s);
                    } else {
                        run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, B, false);
                        run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   B, false);
                    }
                    launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, B * sh_inter, s);
                    run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, B, false);
                    launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, B, cfg_.hidden_size, s);
                }
            } else {
                const float* moe_x = need_moe_rot ? w.d_rot : w.d_mixed;
                const bool sh_has_lora = (lw.shared_gate.lora || lw.shared_up.lora || lw.shared_down.lora);
                const bool moe_is_soa = lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
                                        (!lw.shared_gate.d_ptr || sh_has_lora || (lw.shared_gate.is_soa && lw.shared_up.is_soa && lw.shared_down.is_soa));
                launch_roq_moe_forward(moe_x, w.d_topk_ids, w.d_topk_w,
                                       lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                       lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                       lw.moe_experts_dn.hadamard_seed,
                                       w.d_block_out, w.d_moe_inter,
                                       B, cfg_.hidden_size, local_inter, cfg_.num_experts,
                                       cfg_.num_experts_per_tok, dev_cb_[r], s, false,
                                       sh_has_lora ? nullptr : w.d_mixed,
                                       sh_has_lora ? nullptr : lw.shared_gate.d_ptr,
                                       sh_has_lora ? nullptr : lw.shared_up.d_ptr,
                                       sh_has_lora ? nullptr : lw.shared_down.d_ptr,
                                       lw.shared_gate.codec,
                                       lw.shared_gate.hadamard_seed, lw.shared_down.hadamard_seed,
                                       sh_has_lora ? nullptr : w.d_shared_gate, moe_is_soa, w.d_dedup,
                                       lw.moe_experts_dn.lora);
                if (sh_has_lora && lw.shared_gate.d_ptr && lw.shared_up.d_ptr && lw.shared_down.d_ptr) {
                    const int sh_inter = lw.shared_gate.rows;
                    run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, B, false);
                    run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   B, false);
                    launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, B * sh_inter, s);
                    run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, B, false);
                    launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, B, cfg_.hidden_size, s);
                }
            }

            const HCWeightsGPU* next_hc = nullptr;
            if (l + 1 < cfg_.num_hidden_layers) {
                if (!layers_[r][l + 1].has_ple && can_fuse_hc(layers_[r][l + 1].attn_hc)) next_hc = &layers_[r][l + 1].attn_hc;
            } else if (can_fuse_hc(final_mixer_[r])) {
                next_hc = &final_mixer_[r];
            }
            next_hc_prefused = (next_hc != nullptr);
            if (tp_size_ == 2 && B <= 6) {
                comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                              B, cfg_.hidden_size, cfg_.hc_count, s,
                                              next_hc ? next_hc->d_hc_norm : nullptr,
                                              w.d_hyper_norm, w.d_rot, cfg_.rms_norm_eps,
                                              next_hc ? next_hc->down.hadamard_seed : 0u);
            } else if (next_hc != nullptr) {
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s);
                launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                              next_hc->d_hc_norm, w.d_hyper_norm, w.d_rot,
                                              cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                              next_hc->down.hadamard_seed, s, B);
            } else {
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s);
                launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                     B, cfg_.hc_count, cfg_.hidden_size, s);
                next_hc_prefused = false;
            }
        }

        // Final Mixer + Batched LM Head + Per-Sequence GPU Argmax (only 8*B bytes D2H!)
        run_hc_block(r, final_mixer_[r], w.d_hyper, w.d_mixed, nullptr, B, next_hc_prefused);
        if (!lm_head_[r].lora && is_ft_codec(lm_head_[r].codec) && B <= 8) {
            launch_roq_ft_lm_head_argmax(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec,
                                         lm_head_[r].hadamard_seed, lm_head_[r].out_fwht_seed,
                                         B, local_vocab_[r], cfg_.hidden_size,
                                         w.d_argmax_vals, w.d_argmax_idx,
                                         w.d_out_val, w.d_out_idx, s);
        } else if (!lm_head_[r].lora && lm_head_[r].is_soa && B <= 5 &&
            (lm_head_[r].codec == Codec::ROQ_L4_NF4 || lm_head_[r].codec == Codec::ROQ_L4_INT || lm_head_[r].codec == Codec::ROQ_FP8M)) {
            uint32_t lm_seed = (lm_head_[r].codec != Codec::BF16) ? lm_head_[r].hadamard_seed : 0u;
            launch_roq_lm_head_argmax_batched(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec, lm_seed,
                                              B, local_vocab_[r], cfg_.hidden_size,
                                              w.d_argmax_vals, w.d_argmax_idx,
                                              w.d_out_val, w.d_out_idx, s);
        } else {
            run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, B, false);
            for (int b = 0; b < B; ++b) {
                launch_argmax_fp32(w.d_logits + static_cast<size_t>(b) * local_vocab_[r], local_vocab_[r],
                                   w.d_argmax_vals, w.d_argmax_idx,
                                   w.d_out_val + b, w.d_out_idx + b, s);
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_val, w.d_out_val, static_cast<size_t>(B) * sizeof(float), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_idx, w.d_out_idx, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };

    if (tp_size_ == 2) dual_runner_.run_both(run_rank);
    else               run_rank(0);

    for (int b = 0; b < B; ++b) {
        states[b]->cur_pos += 1;
        for (int r = 0; r < tp_size_; ++r) {
            for (auto& kv : states[b]->rank[r].qsa_kv) kv.cur_tokens = states[b]->cur_pos;
        }
        if (tp_size_ == 1) {
            out_next_tokens[b] = ws_[0].h_out_idx[b];
        } else {
            out_next_tokens[b] = (ws_[0].h_out_val[b] >= ws_[1].h_out_val[b])
                                     ? ws_[0].h_out_idx[b]
                                     : (vocab_offset_[1] + ws_[1].h_out_idx[b]);
        }
    }
}

void RoqEngine::mtp_chain_draft(int32_t seed_tok, int draft_pos0, int draft_steps,
                                const int32_t* refresh_toks, int refresh_count, int refresh_pos0,
                                SequenceState& state, int32_t* out_drafts) {
    ensure_persistent_mtp(state);
    Codec mc = mtp_[0].layer0.moe_experts_dn.codec;
    bool use_vq = (mc == Codec::EXPERT_MIXED || mc == Codec::ROQ_L2 || mc == Codec::ROQ_L3 || mc == Codec::ROQ_L4_VQ);

    auto run_rank = [&](int r, std::atomic<int>* ready) {
        ws_[r].h_decode_tok[0] = seed_tok;
        for (int i = 0; i < refresh_count; ++i) ws_[r].h_decode_tok[1 + i] = refresh_toks[i];
        ws_[r].h_decode_pos[0] = draft_pos0;
        ws_[r].h_decode_pos[1] = draft_steps;
        ws_[r].h_decode_pos[2] = refresh_count;
        ws_[r].h_decode_pos[3] = refresh_pos0;

        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok,
                                     static_cast<size_t>(1 + refresh_count) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos,
                                     4 * sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
        if (ready) {
            ready->fetch_add(1, std::memory_order_acq_rel);
            while (ready->load(std::memory_order_acquire) < 2) { ROQ_CPU_PAUSE(); }
        }
        launch_persistent_mtp_chain(d_pers_mtp_[r], use_vq, state.kv_codec, pers_mtp_chain_grid_, stream_[r]);
        if (r == 0) {
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx,
                                         static_cast<size_t>(draft_steps) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_[0]));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
    };

    if (tp_size_ == 2) {
        std::atomic<int> ready{0};
        dual_runner_.run_both([&](int r) { run_rank(r, &ready); });
    } else {
        run_rank(0, nullptr);
    }
    for (int i = 0; i < draft_steps; ++i) out_drafts[i] = ws_[0].h_out_idx[i];
    for (int r = 0; r < tp_size_; ++r) state.rank[r].mtp_kv.cur_tokens = draft_pos0 + draft_steps;
}

void RoqEngine::verify_chunk_persistent(const int32_t* tokens, int K, int restore_slot,
                                        SequenceState& state, int32_t* out_argmax_tokens) {
    if (state.ensure_capacity(state.cur_pos + K + 16)) {
        pers_state_id_ = 0;
        pers_mtp_state_id_ = 0;
        destroy_decode_graphs();
    }
    ensure_persistent_decode(state);
    int64_t ngram_ids[SequenceState::MAX_MTP_VERIFY * 16];
    cfg_.compute_ple_ngram_ids(tokens, K, state.ple_prev_tokens, ngram_ids);
    ple_table_.gather_to_staging(ngram_ids, K);
    const size_t ple_bytes = static_cast<size_t>(K) * 16 * ple_table_.row_bytes;

    auto run_rank = [&](int r, std::atomic<int>* ready) {
        std::memcpy(ws_[r].h_decode_tok, tokens, static_cast<size_t>(K) * sizeof(int32_t));
        ws_[r].h_decode_pos[0] = state.cur_pos;
        ws_[r].h_decode_pos[1] = K;
        ws_[r].h_decode_pos[2] = restore_slot;

        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok,
                                     static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos,
                                     3 * sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging,
                                     ple_bytes, hipMemcpyHostToDevice, stream_[r]));
        if (ready) {
            ready->fetch_add(1, std::memory_order_acq_rel);
            while (ready->load(std::memory_order_acquire) < 2) { ROQ_CPU_PAUSE(); }
        }
        launch_persistent_verify(d_pers_args_[r], pers_use_vq_, state.kv_codec, pers_ver_grid_, stream_[r]);
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val,
                                     static_cast<size_t>(K) * sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx,
                                     static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
    };

    if (tp_size_ == 2) {
        std::atomic<int> ready{0};
        dual_runner_.run_both([&](int r) { run_rank(r, &ready); });
    } else {
        run_rank(0, nullptr);
    }

    for (int k = 0; k < K; ++k) {
        if (tp_size_ == 1) {
            out_argmax_tokens[k] = ws_[0].h_out_idx[k];
        } else {
            out_argmax_tokens[k] = (ws_[0].h_out_val[k] >= ws_[1].h_out_val[k])
                                       ? ws_[0].h_out_idx[k]
                                       : (vocab_offset_[1] + ws_[1].h_out_idx[k]);
        }
    }
    state.cur_pos += K;
}

void RoqEngine::verify_chunk_argmax_graphed(const int32_t* tokens, int K, SequenceState& state,
                                            int32_t* out_argmax_tokens, int restore_slot) {
    if (state.ensure_capacity(state.cur_pos + K + 16)) {
        pers_state_id_ = 0;
        pers_mtp_state_id_ = 0;
        destroy_decode_graphs();
    }
    // 1. Gather K * 16 compressed PLE rows on CPU
    int64_t ngram_ids[SequenceState::MAX_MTP_VERIFY * 16];
    cfg_.compute_ple_ngram_ids(tokens, K, state.ple_prev_tokens, ngram_ids);
    ple_table_.gather_to_staging(ngram_ids, K);

    // 2. Capture HIP Graph once per (state, K) for zero-overhead K-token verification + GPU Argmax!
    if (verify_graph_state_id_ != state.state_id || verify_graph_K_ != K || verify_graph_[0] == nullptr) {
        for (int r = 0; r < tp_size_; ++r) {
            if (verify_graph_[r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(verify_graph_[r]);
                verify_graph_[r] = nullptr;
            }
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamBeginCapture(stream_[r], hipStreamCaptureModeRelaxed));
            enqueue_rank_chunk(r, nullptr, K, state, true, true, nullptr, true, true, true);
            hipGraph_t g = nullptr;
            ROQ_HIP_CHECK(hipStreamEndCapture(stream_[r], &g));
            ROQ_HIP_CHECK(hipGraphInstantiate(&verify_graph_[r], g, nullptr, nullptr, 0));
            ROQ_HIP_CHECK(hipGraphDestroy(g));
        }
        verify_graph_state_id_ = state.state_id;
        verify_graph_K_ = K;
    }

    // 3. Upload K token IDs + pos + PLE rows from pinned host memory, optional 1-launch async rollback & launch BOTH HIP Graphs SIMULTANEOUSLY!
    const size_t ple_bytes = static_cast<size_t>(K) * 16 * ple_table_.row_bytes;
    if (tp_size_ == 2) {
        std::atomic<int> ready{0};
        dual_runner_.run_both([&](int r) {
            std::memcpy(ws_[r].h_decode_tok, tokens, static_cast<size_t>(K) * sizeof(int32_t));
            *ws_[r].h_decode_pos = state.cur_pos;
            ROQ_HIP_CHECK(hipSetDevice(r));
            if (restore_slot >= 0) {
                state.restore_mtp_snapshot_rank_async(r, cfg_, restore_slot, stream_[r]);
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok,
                                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos,
                                         sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging,
                                         ple_bytes, hipMemcpyHostToDevice, stream_[r]));
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) { ROQ_CPU_PAUSE(); }
            ROQ_HIP_CHECK(hipGraphLaunch(verify_graph_[r], stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val,
                                         static_cast<size_t>(K) * sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx,
                                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        });
    } else {
        std::memcpy(ws_[0].h_decode_tok, tokens, static_cast<size_t>(K) * sizeof(int32_t));
        *ws_[0].h_decode_pos = state.cur_pos;
        ROQ_HIP_CHECK(hipSetDevice(0));
        if (restore_slot >= 0) {
            state.restore_mtp_snapshot_rank_async(0, cfg_, restore_slot, stream_[0]);
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_tok, ws_[0].h_decode_tok,
                                     static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_pos, ws_[0].h_decode_pos,
                                     sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[0], ple_table_.h_staging,
                                     ple_bytes, hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipGraphLaunch(verify_graph_[0], stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_val, ws_[0].d_out_val,
                                     static_cast<size_t>(K) * sizeof(float), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx,
                                     static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
    }

    for (int k = 0; k < K; ++k) {
        if (tp_size_ == 1) {
            out_argmax_tokens[k] = ws_[0].h_out_idx[k];
        } else {
            out_argmax_tokens[k] = (ws_[0].h_out_val[k] >= ws_[1].h_out_val[k])
                                       ? ws_[0].h_out_idx[k]
                                       : (vocab_offset_[1] + ws_[1].h_out_idx[k]);
        }
    }
    state.cur_pos += K;
}

void RoqEngine::run_chunk(const int32_t* tokens, int T, SequenceState& state,
                          float* out_logits_host, bool return_all_logits,
                          bool capture_last_hidden, bool save_mtp_snaps) {
    std::vector<int64_t> ngram_ids(static_cast<size_t>(T) * 16);
    cfg_.compute_ple_ngram_ids(tokens, T, state.ple_prev_tokens, ngram_ids.data());
    ple_table_.gather_to_staging(ngram_ids.data(), T);

    if (T >= 2) {
        state.ple_prev_tokens[0] = tokens[T - 2];
        state.ple_prev_tokens[1] = tokens[T - 1];
    } else if (T == 1) {
        state.ple_prev_tokens[0] = state.ple_prev_tokens[1];
        state.ple_prev_tokens[1] = tokens[0];
    }

    int out_rows = return_all_logits ? T : 1;
    std::vector<float> loc0, loc1;
    float* p0 = nullptr;
    float* p1 = nullptr;
    if (out_logits_host != nullptr) {
        if (tp_size_ == 1) {
            p0 = out_logits_host;
        } else {
            loc0.resize(static_cast<size_t>(out_rows) * local_vocab_[0]);
            loc1.resize(static_cast<size_t>(out_rows) * local_vocab_[1]);
            p0 = loc0.data();
            p1 = loc1.data();
        }
    }

    if (state.ensure_capacity(state.cur_pos + T + 16)) {
        pers_state_id_ = 0;
        pers_mtp_state_id_ = 0;
        destroy_decode_graphs();
    }
    // Copy token IDs to BOTH GPUs BEFORE launching any rank kernels (avoids unpinned H2D blocking rank 1!)
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpy(ws_[r].d_idx_nsel, tokens, T * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    // Parallel async enqueue on BOTH GPUs — eliminates ~35 ms P2P rank-skew stall during prefill!
    if (tp_size_ == 2) {
        dual_runner_.run_both([&](int r) {
            enqueue_rank_chunk(r, ws_[r].d_idx_nsel, T, state, false, false, (r == 0) ? p0 : p1,
                               return_all_logits, capture_last_hidden, save_mtp_snaps);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        });
    } else {
        enqueue_rank_chunk(0, ws_[0].d_idx_nsel, T, state, false, false, p0,
                           return_all_logits, capture_last_hidden, save_mtp_snaps);
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
    }

    if (out_logits_host != nullptr) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpy(p0, ws_[0].d_logits,
                                static_cast<size_t>(out_rows) * local_vocab_[0] * sizeof(float),
                                hipMemcpyDeviceToHost));
        if (tp_size_ == 2) {
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMemcpy(p1, ws_[1].d_logits,
                                    static_cast<size_t>(out_rows) * local_vocab_[1] * sizeof(float),
                                    hipMemcpyDeviceToHost));
            for (int row = 0; row < out_rows; ++row) {
                float* dst = out_logits_host + static_cast<size_t>(row) * cfg_.vocab_size;
                std::memcpy(dst, loc0.data() + static_cast<size_t>(row) * local_vocab_[0], local_vocab_[0] * sizeof(float));
                std::memcpy(dst + vocab_offset_[1], loc1.data() + static_cast<size_t>(row) * local_vocab_[1], local_vocab_[1] * sizeof(float));
            }
        }
    }
    if (calib_.active) calib_.total_tokens += static_cast<uint64_t>(T);
    state.cur_pos += T;
}

int32_t RoqEngine::decode_step_sample(int32_t token_id, SequenceState& state,
                                      float temperature, float top_p, std::mt19937& rng) {
    int64_t ngram_ids[16];
    cfg_.compute_ple_ngram_ids(&token_id, 1, state.ple_prev_tokens, ngram_ids);
    ple_table_.gather_to_staging(ngram_ids, 1);
    state.ple_prev_tokens[0] = state.ple_prev_tokens[1];
    state.ple_prev_tokens[1] = token_id;

    if (state.ensure_capacity(state.cur_pos + 16)) {
        pers_state_id_ = 0;
        pers_mtp_state_id_ = 0;
        destroy_decode_graphs();
    }
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpy(ws_[r].d_idx_nsel, &token_id, sizeof(int32_t), hipMemcpyHostToDevice));
    }

    float inv_temp = 1.0f / std::max(temperature, 1e-4f);
    float shard_vals[2][64]{};
    int32_t shard_idx[2][64]{};
    float shard_max[2] = {-1e30f, -1e30f};
    float shard_sum[2] = {0.0f, 0.0f};
    float dummy_ptr_tag = 0.0f;

    auto run_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        enqueue_rank_chunk(r, ws_[r].d_idx_nsel, 1, state, false, false, &dummy_ptr_tag, false, false, false);
        auto& w = ws_[r];
        launch_roq_logits_topk_sumexp(w.d_logits, 1, local_vocab_[r], inv_temp, nullptr,
                                      w.d_argmax_vals, w.d_argmax_idx,
                                      w.topk_sc.d_blk_max, w.topk_sc.d_blk_sum,
                                      w.topk_sc.d_out_vals, w.topk_sc.d_out_idx,
                                      w.topk_sc.d_out_max, w.topk_sc.d_out_sum, stream_[r]);
        ROQ_HIP_CHECK(hipMemcpyAsync(shard_vals[r], w.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(shard_idx[r],  w.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(&shard_max[r], w.topk_sc.d_out_max,  sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipMemcpyAsync(&shard_sum[r], w.topk_sc.d_out_sum,  sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
    };
    if (tp_size_ == 2) dual_runner_.run_both(run_r);
    else run_r(0);

    state.cur_pos += 1;
    TopKDist dist;
    build_topk_dist_from_shards(tp_size_, vocab_offset_, shard_max, shard_sum,
                                shard_vals, shard_idx, temperature, top_p, dist, 64);
    return sample_from_topk_dist(dist, rng);
}

void RoqEngine::forward(const std::vector<int32_t>& tokens, SequenceState& state,
                        std::vector<float>& out_logits, bool return_all_logits) {
    const int N = static_cast<int>(tokens.size());
    if (N == 0) return;

    if (return_all_logits) out_logits.resize(static_cast<size_t>(N) * cfg_.vocab_size);
    else                   out_logits.resize(cfg_.vocab_size);

    const int step_max = return_all_logits ? std::min(max_chunk_, 512) : max_chunk_;
    for (int off = 0; off < N; off += step_max) {
        if (is_cancelled()) { out_logits.clear(); return; }
        int cur = std::min(step_max, N - off);
        bool is_last = (off + cur == N);
        float* dst = nullptr;
        if (return_all_logits) dst = out_logits.data() + static_cast<size_t>(off) * cfg_.vocab_size;
        else if (is_last)      dst = out_logits.data();
        run_chunk(tokens.data() + off, cur, state, dst, return_all_logits, is_last && has_mtp());
    }
}

namespace {
int32_t sample_token(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng) {
    return sample_token_logits(logits, temperature, top_p, rng);
}
} // namespace

std::vector<int32_t> RoqEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                    ISequenceState& state_base,
                                                    int cached_prefix_len,
                                                    int max_new_tokens, float temperature, float top_p,
                                                    bool use_mtp, int mtp_steps,
                                                    std::function<void(int32_t)> on_token,
                                                    GenMetrics* out_metrics,
                                                    std::vector<int32_t>* out_fed_tokens,
                                                    int /*checkpoint_pos*/) {
    auto& state = dynamic_cast<SequenceState&>(state_base);
    int total = static_cast<int>(prompt_ids.size());
    if (total == 0 || max_new_tokens <= 0) return {};

    int cached = std::max(0, std::min(cached_prefix_len, total - 1));
    if (cached != state.cur_pos) {
        state.reset(cfg_);
        cached = 0;
    }
    int prefill_toks = total - cached;
    bool mtp_active = use_mtp && has_mtp() && temperature <= 1e-4f && mtp_steps > 1;
    if (mtp_active && cached > 0 && !state.mtp_synced) {
        mtp_active = false;
    }
    if (!mtp_active) state.mtp_synced = false;

    std::mt19937 rng(temperature > 1e-4f ? std::random_device{}() : 42u);
    std::vector<float> logits;

    auto t_pf0 = std::chrono::steady_clock::now();
    if (mtp_active && cached > 0 && !state.mtp_last_hidden[0].empty()) {
        // Close boundary (mtp_last_hidden[cached-1], prompt_ids[cached]) into mtp_kv[cached-1]
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ws_[r].d_last_hidden, state.mtp_last_hidden[r].data(),
                                    static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(float),
                                    hipMemcpyHostToDevice));
        }
        mtp_prefill_chunk(&prompt_ids[cached], 1, cached - 1, state);
    }
    std::vector<int32_t> suffix(prompt_ids.begin() + cached, prompt_ids.end());
    forward(suffix, state, logits, false);
    if (is_cancelled() || logits.empty()) return {};
    auto t_pf1 = std::chrono::steady_clock::now();

    std::vector<int32_t> fed_tokens(prompt_ids.begin(), prompt_ids.end());
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);

    int32_t next_tok = sample_token(logits, temperature, top_p, rng);
    generated.push_back(next_tok);
    if (on_token) on_token(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    int mtp_proposed = 0, mtp_accepted = 0, mtp_verify_steps = 0;

    if (!mtp_active) {
        if (temperature <= 1e-4f) {
            // Ultra-fast HIP-Graphed GPU-Argmax decode path!
            while (static_cast<int>(generated.size()) < max_new_tokens) {
                if (next_tok == cfg_.eos_token_id || next_tok == 248046) break;
                fed_tokens.push_back(next_tok);
                next_tok = decode_step_greedy_graphed(next_tok, state);
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
            }
        } else {
            while (static_cast<int>(generated.size()) < max_new_tokens) {
                if (next_tok == cfg_.eos_token_id || next_tok == 248046) break;
                fed_tokens.push_back(next_tok);
                next_tok = decode_step_sample(next_tok, state, temperature, top_p, rng);
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
            }
        }
    } else {
        // Native Qwen4 MTP K-step 100% lossless speculative decoding (bit-exact greedy match!)
        state.ensure_mtp_snapshots(cfg_);

        // Prime mtp_kv on the suffix's final captured chunk [0 .. S_last - 2] and shift last row [S_last - 1] to slot 0
        int S = static_cast<int>(suffix.size());
        int last_chunk_len = (S % max_chunk_ == 0) ? max_chunk_ : (S % max_chunk_);
        int last_chunk_start = total - last_chunk_len;
        if (last_chunk_len > 1) {
            mtp_prefill_chunk(prompt_ids.data() + last_chunk_start + 1, last_chunk_len - 1, last_chunk_start, state);
        }
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            if (last_chunk_len > 1) {
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_last_hidden,
                                             ws_[r].d_last_hidden + static_cast<size_t>(last_chunk_len - 1) * cfg_.hc_hidden_size(),
                                             cfg_.hc_hidden_size() * sizeof(float), hipMemcpyDeviceToDevice, stream_[r]));
                ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
            }
        }

        const bool use_pers_mtp = can_use_persistent_decode() && can_use_persistent_mtp();
        const bool use_pers_ver = use_pers_mtp && (std::getenv("ROQ_USE_PERS_VER") != nullptr);
        int pending_restore_slot = -1;
        int pending_refresh_count = 0;
        int pending_refresh_pos0 = 0;
        int32_t pending_refresh_toks[SequenceState::MAX_MTP_VERIFY] = {};

        while (static_cast<int>(generated.size()) < max_new_tokens) {
            if (next_tok == cfg_.eos_token_id || next_tok == 248046) break;
            const int max_k = use_pers_mtp ? 5 : SequenceState::MAX_MTP_VERIFY;
            int K = std::min({mtp_steps, max_k,
                              max_new_tokens - static_cast<int>(generated.size())});
            if (K <= 1) {
                if (pending_restore_slot >= 0) {
                    state.restore_mtp_snapshot(cfg_, pending_restore_slot, stream_[0], stream_[1]);
                    pending_restore_slot = -1;
                }
                fed_tokens.push_back(next_tok);
                next_tok = decode_step_greedy_graphed(next_tok, state);
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
                continue;
            }

            int saved_pos = state.cur_pos;
            int32_t saved_ple_prev[2] = {state.ple_prev_tokens[0], state.ple_prev_tokens[1]};

            std::vector<int32_t> batch_tokens(K);
            batch_tokens[0] = next_tok;

            if (use_pers_mtp) {
                auto tm0 = std::chrono::steady_clock::now();
                // LAUNCH 1: Inline mtp_kv refresh + ALL K-1 chained drafts + P2P argmax!
                mtp_chain_draft(next_tok, saved_pos - 1, K - 1,
                                pending_refresh_toks, pending_refresh_count, pending_refresh_pos0,
                                state, batch_tokens.data() + 1);
                mtp_proposed += (K - 1);
                ++mtp_verify_steps;
                auto tm1 = std::chrono::steady_clock::now();

                int32_t target_toks[SequenceState::MAX_MTP_VERIFY];
                if (use_pers_ver) {
                    // Opt-in persistent verify mega-kernel
                    verify_chunk_persistent(batch_tokens.data(), K, pending_restore_slot, state, target_toks);
                } else {
                    verify_chunk_argmax_graphed(batch_tokens.data(), K, state, target_toks, pending_restore_slot);
                    pending_restore_slot = -1;
                }
                auto tm2 = std::chrono::steady_clock::now();

                static bool printed_ver_prof = false;
                if (!printed_ver_prof && std::getenv("ROQ_PERS_PROF") && saved_pos >= 80) {
                    printed_ver_prof = true;
                    double d_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                    double v_ms = std::chrono::duration<double, std::milli>(tm2 - tm1).count();
                    if (!use_pers_ver) {
                        fprintf(stderr, "\n[GraphedVerify K=%d: draft=%.2f ms, verify=%.2f ms, total=%.2f ms]\n",
                                K, d_ms, v_ms, d_ms + v_ms);
                    } else {
                        PersistentDecodeArgs ha{};
                        ROQ_HIP_CHECK(hipSetDevice(0));
                        ROQ_HIP_CHECK(hipMemcpy(&ha, d_pers_args_[0], sizeof(ha), hipMemcpyDeviceToHost));
                        if (ha.d_prof_ns) {
                            uint64_t p[16];
                            ROQ_HIP_CHECK(hipMemcpy(p, ha.d_prof_ns, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
                            const char* nm[12] = {"embed","ple","hc(81x)","gdn_qkv(30x)","gdn_rec(30x)","gdn_out(30x)",
                                                  "qsa(10x)","p2p(80x)","moe_rtr(40x)","moe_gu(40x)","moe_dn(40x)","lm_head"};
                            double tot = 0;
                            for (int i = 0; i < 12; ++i) tot += p[i] / 100.0;
                            fprintf(stderr, "\n[PersistentVerify K=%d: draft=%.2f ms, verify=%.2f ms (in-kern=%.2f ms)]\n",
                                    K, d_ms, v_ms, tot / 1000.0);
                            for (int i = 0; i < 12; ++i) {
                                fprintf(stderr, "  %-14s: %7.1f us (%4.1f%%)\n", nm[i], p[i] / 100.0, 100.0 * (p[i] / 100.0) / tot);
                            }
                        }
                    }
                }

                int accepted = 0;
                int32_t verified_next = -1;
                bool hit_eos = false;
                for (int k = 0; k < K; ++k) {
                    int32_t target_tok = target_toks[k];
                    if (k + 1 < K && target_tok == batch_tokens[k + 1]) {
                        ++accepted;
                        ++mtp_accepted;
                        generated.push_back(target_tok);
                        if (on_token) on_token(target_tok);
                        if (target_tok == cfg_.eos_token_id || target_tok == 248046) {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        verified_next = target_tok;
                        break;
                    }
                }

                // Zero-copy rollback & deferred inline mtp_kv refresh (0 hipMemcpy, 0 extra launches!)
                int keep_cnt = hit_eos ? accepted : (accepted + 1); // exclude EOS draft from fed_tokens!
                int restore_idx = keep_cnt - 1;
                pending_restore_slot = (keep_cnt < K) ? restore_idx : -1;
                pending_refresh_count = restore_idx;
                pending_refresh_pos0  = saved_pos;
                for (int i = 0; i < restore_idx; ++i) pending_refresh_toks[i] = batch_tokens[1 + i];

                for (int i = 0; i < keep_cnt; ++i) fed_tokens.push_back(batch_tokens[i]);
                if (restore_idx == 0) {
                    state.ple_prev_tokens[0] = saved_ple_prev[1];
                    state.ple_prev_tokens[1] = batch_tokens[0];
                } else {
                    state.ple_prev_tokens[0] = batch_tokens[restore_idx - 1];
                    state.ple_prev_tokens[1] = batch_tokens[restore_idx];
                }
                state.cur_pos = saved_pos + keep_cnt;
                for (int r = 0; r < tp_size_; ++r) {
                    for (auto& kv : state.rank[r].qsa_kv) kv.cur_tokens = state.cur_pos;
                    state.rank[r].mtp_kv.cur_tokens = state.cur_pos - 1;
                }
                if (hit_eos) break;
                if (verified_next >= 0 && static_cast<int>(generated.size()) < max_new_tokens) {
                    next_tok = verified_next;
                    generated.push_back(next_tok);
                    if (on_token) on_token(next_tok);
                }
                continue;
            }

            int32_t cur_draft = next_tok;
            for (int k = 1; k < K; ++k) {
                cur_draft = mtp_draft_next(cur_draft, saved_pos - 1 + (k - 1), state);
                batch_tokens[k] = cur_draft;
            }
            mtp_proposed += (K - 1);
            ++mtp_verify_steps;

            int32_t target_toks[SequenceState::MAX_MTP_VERIFY];
            verify_chunk_argmax_graphed(batch_tokens.data(), K, state, target_toks);

            int accepted = 0;
            int32_t verified_next = -1;
            bool hit_eos = false;
            for (int k = 0; k < K; ++k) {
                int32_t target_tok = target_toks[k];
                if (k + 1 < K && target_tok == batch_tokens[k + 1]) {
                    ++accepted;
                    ++mtp_accepted;
                    generated.push_back(target_tok);
                    if (on_token) on_token(target_tok);
                    if (target_tok == cfg_.eos_token_id || target_tok == 248046) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    verified_next = target_tok;
                    break;
                }
            }

            int keep_cnt = hit_eos ? accepted : (accepted + 1);
            int restore_idx = keep_cnt - 1;
            // Exact rollback of GDN SSM, GDN conv, PLE conv, PLE prev tokens, QSA KV, MTP KV, and d_last_hidden!
            if (keep_cnt < K) {
                state.restore_mtp_snapshot(cfg_, restore_idx, stream_[0], stream_[1]);
            }
            for (int i = 0; i < keep_cnt; ++i) fed_tokens.push_back(batch_tokens[i]);
            if (restore_idx == 0) {
                state.ple_prev_tokens[0] = saved_ple_prev[1];
                state.ple_prev_tokens[1] = batch_tokens[0];
            } else {
                state.ple_prev_tokens[0] = batch_tokens[restore_idx - 1];
                state.ple_prev_tokens[1] = batch_tokens[restore_idx];
            }
            // Refresh mtp_kv[saved_pos .. saved_pos + restore_idx - 1] with exact main-model hidden states
            if (restore_idx > 0) {
                mtp_prefill_chunk(batch_tokens.data() + 1, restore_idx, saved_pos, state);
            }
            state.cur_pos = saved_pos + keep_cnt;
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                for (auto& kv : state.rank[r].qsa_kv) kv.cur_tokens = state.cur_pos;
                state.rank[r].mtp_kv.cur_tokens = state.cur_pos - 1;
                if (restore_idx != 0) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_last_hidden,
                                                 ws_[r].d_last_hidden + static_cast<size_t>(restore_idx) * cfg_.hc_hidden_size(),
                                                 cfg_.hc_hidden_size() * sizeof(float), hipMemcpyDeviceToDevice, stream_[r]));
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
            }

            if (hit_eos) break;
            if (verified_next >= 0 && static_cast<int>(generated.size()) < max_new_tokens) {
                next_tok = verified_next;
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
            }
        }

        // Flush any deferred rollback/refresh so cached state is 100% clean for Turn k+1!
        if (pending_restore_slot >= 0) {
            state.restore_mtp_snapshot(cfg_, pending_restore_slot, stream_[0], stream_[1]);
            pending_restore_slot = -1;
        }
        if (pending_refresh_count > 0) {
            mtp_prefill_chunk(pending_refresh_toks, pending_refresh_count, pending_refresh_pos0, state);
        }
        const int hidden_row_idx = (pending_refresh_count > 0) ? pending_refresh_count : 0;
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            state.mtp_last_hidden[r].resize(cfg_.hc_hidden_size());
            const float* src = ws_[r].d_last_hidden + static_cast<size_t>(hidden_row_idx) * cfg_.hc_hidden_size();
            ROQ_HIP_CHECK(hipMemcpy(state.mtp_last_hidden[r].data(), src,
                                    static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(float),
                                    hipMemcpyDeviceToHost));
            state.rank[r].mtp_kv.cur_tokens = state.cur_pos - 1;
        }
        state.mtp_synced = true;
    }
    auto t_dec1 = std::chrono::steady_clock::now();

    if (out_fed_tokens) *out_fed_tokens = std::move(fed_tokens);
    if (out_metrics) {
        out_metrics->prompt_tokens = total;
        out_metrics->cached_tokens = cached;
        out_metrics->prefill_tokens = prefill_toks;
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        out_metrics->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out_metrics->prefill_tok_s = prefill_toks / std::max(out_metrics->prefill_ms / 1000.0, 1e-6);
        out_metrics->decode_tok_s = std::max(0, out_metrics->generated_tokens - 1) / std::max(out_metrics->decode_ms / 1000.0, 1e-6);
        out_metrics->mtp_enabled = mtp_active;
        out_metrics->mtp_drafted = mtp_proposed;
        out_metrics->mtp_accepted = mtp_accepted;
        out_metrics->mtp_verify_steps = mtp_verify_steps;
        out_metrics->mtp_accept_rate = mtp_proposed > 0 ? (static_cast<double>(mtp_accepted) / mtp_proposed) : 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> RoqEngine::generate(const std::vector<int32_t>& prompt_ids,
                                         int max_new_tokens, float temperature, float top_p,
                                         bool use_mtp, int mtp_steps,
                                         std::function<void(int32_t)> on_token,
                                         GenMetrics* out_metrics) {
    auto state = create_state(static_cast<int>(prompt_ids.size()) + max_new_tokens + 64, default_kv_codec_);
    auto out = generate_with_state(prompt_ids, *state, 0, max_new_tokens, temperature, top_p,
                                   use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
    destroy_decode_graphs(); // temporary state is about to be destroyed
    return out;
}

void RoqEngine::free_calib_buffers() {
    auto free_vec = [](std::vector<float*>& v, int dev) {
        if (v.empty()) return;
        (void)hipSetDevice(dev);
        for (auto* p : v) if (p) (void)hipFree(p);
        v.clear();
    };
    free_vec(calib_.d_H_attn_in, 0);
    free_vec(calib_.d_hc_attn_diag, 0);
    free_vec(calib_.d_hc_mlp_diag, 0);
    free_vec(calib_.d_H_moe_in, calib_.moe_in_rank);
    for (int r = 0; r < tp_size_; ++r) {
        free_vec(calib_.d_H_attn_out[r], r);
        free_vec(calib_.d_route_counts[r], r);
        free_vec(calib_.d_moe_dn_diag[r], r);
    }
    if (calib_.d_H_lm_head) {
        (void)hipSetDevice(0);
        (void)hipFree(calib_.d_H_lm_head);
        calib_.d_H_lm_head = nullptr;
    }
    calib_.active = false;
    calib_.total_tokens = 0;
}

void RoqEngine::start_calib_collection() {
    free_calib_buffers();
    const int L = cfg_.num_hidden_layers;
    const int H = cfg_.hidden_size;
    const int HC = cfg_.hc_hidden_size();
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;
    const int local_attn_out = 4096 / tp_size_;
    calib_.moe_in_rank = (tp_size_ == 2) ? 1 : 0;

    auto alloc_zero = [](float*& p, size_t elems) {
        ROQ_HIP_CHECK(hipMalloc(&p, elems * sizeof(float)));
        ROQ_HIP_CHECK(hipMemset(p, 0, elems * sizeof(float)));
    };

    ROQ_HIP_CHECK(hipSetDevice(0));
    calib_.d_H_attn_in.resize(L, nullptr);
    calib_.d_hc_attn_diag.resize(L, nullptr);
    calib_.d_hc_mlp_diag.resize(L, nullptr);
    for (int l = 0; l < L; ++l) {
        alloc_zero(calib_.d_H_attn_in[l], static_cast<size_t>(H) * H);
        alloc_zero(calib_.d_hc_attn_diag[l], HC);
        alloc_zero(calib_.d_hc_mlp_diag[l], HC);
    }
    alloc_zero(calib_.d_H_lm_head, static_cast<size_t>(H) * H);

    ROQ_HIP_CHECK(hipSetDevice(calib_.moe_in_rank));
    calib_.d_H_moe_in.resize(L, nullptr);
    for (int l = 0; l < L; ++l) {
        alloc_zero(calib_.d_H_moe_in[l], static_cast<size_t>(H) * H);
    }

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        calib_.d_H_attn_out[r].resize(L, nullptr);
        calib_.d_route_counts[r].resize(L, nullptr);
        calib_.d_moe_dn_diag[r].resize(L, nullptr);
        for (int l = 0; l < L; ++l) {
            alloc_zero(calib_.d_H_attn_out[r][l], static_cast<size_t>(local_attn_out) * local_attn_out);
            alloc_zero(calib_.d_route_counts[r][l], cfg_.num_experts);
            alloc_zero(calib_.d_moe_dn_diag[r][l], static_cast<size_t>(cfg_.num_experts) * local_inter);
        }
    }
    calib_.total_tokens = 0;
    calib_.active = true;
}

void RoqEngine::finish_calib_collection(CalibHessians& out) {
    const int L = cfg_.num_hidden_layers;
    const int H = cfg_.hidden_size;
    const int HC = cfg_.hc_hidden_size();
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;
    out.init(L);
    out.total_tokens = calib_.total_tokens;

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipDeviceSynchronize());
    }

    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipMemcpy(out.H_lm_head.data(), calib_.d_H_lm_head,
                            static_cast<size_t>(H) * H * sizeof(float), hipMemcpyDeviceToHost));
    for (int l = 0; l < L; ++l) {
        ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_attn_in.data(), calib_.d_H_attn_in[l],
                                static_cast<size_t>(H) * H * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_hc_attn_diag.data(), calib_.d_hc_attn_diag[l],
                                HC * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_hc_mlp_diag.data(), calib_.d_hc_mlp_diag[l],
                                HC * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(out.layers[l].route_counts.data(), calib_.d_route_counts[0][l],
                                cfg_.num_experts * sizeof(float), hipMemcpyDeviceToHost));
        if (tp_size_ == 2) {
            ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_attn_out_r0.data(), calib_.d_H_attn_out[0][l],
                                    static_cast<size_t>(H) * H * sizeof(float), hipMemcpyDeviceToHost));
        }
    }

    ROQ_HIP_CHECK(hipSetDevice(calib_.moe_in_rank));
    for (int l = 0; l < L; ++l) {
        ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_moe_in.data(), calib_.d_H_moe_in[l],
                                static_cast<size_t>(H) * H * sizeof(float), hipMemcpyDeviceToHost));
    }

    if (tp_size_ == 2) {
        ROQ_HIP_CHECK(hipSetDevice(1));
        for (int l = 0; l < L; ++l) {
            ROQ_HIP_CHECK(hipMemcpy(out.layers[l].H_attn_out_r1.data(), calib_.d_H_attn_out[1][l],
                                    static_cast<size_t>(H) * H * sizeof(float), hipMemcpyDeviceToHost));
        }
    }

    // Stitch TP-sharded per-expert down_proj diagonal Hessians [256, 512]
    std::vector<float> tmp_dn(static_cast<size_t>(cfg_.num_experts) * local_inter);
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (int l = 0; l < L; ++l) {
            ROQ_HIP_CHECK(hipMemcpy(tmp_dn.data(), calib_.d_moe_dn_diag[r][l],
                                    tmp_dn.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (int e = 0; e < cfg_.num_experts; ++e) {
                std::memcpy(out.layers[l].H_moe_dn_diag.data() + static_cast<size_t>(e) * cfg_.moe_intermediate_size + r * local_inter,
                            tmp_dn.data() + static_cast<size_t>(e) * local_inter,
                            local_inter * sizeof(float));
            }
        }
    }

    free_calib_buffers();
}

bool RoqEngine::has_vision() const {
    return vision_ != nullptr && vision_->is_loaded();
}

bool RoqEngine::attach_vision_from_dir(const std::string& model_dir) {
    if (has_vision()) return true;
    if (model_dir.empty()) return false;
    try {
        SafeTensorsDir st(model_dir);
        if (!st.has_tensor("model.visual.patch_embed.proj.weight")) return false;
        auto v = std::make_unique<VisionEncoder>();
        if (v->load_from_bf16(st, 0)) {
            vision_ = std::move(v);
            return true;
        }
    } catch (...) {}
    return false;
}

std::vector<int32_t> RoqEngine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                    const std::vector<RgbImage>& images,
                                                    int max_new_tokens, float temperature, float top_p,
                                                    bool use_mtp, int mtp_steps,
                                                    std::function<void(int32_t)> on_token,
                                                    GenMetrics* out_metrics) {
    if (images.empty()) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps, on_token, out_metrics);
    }
    if (!has_vision()) {
        throw std::runtime_error("Model does not contain Qwen4 Vision Encoder weights (re-quantize with --include-vision)!");
    }

    auto t_pf0 = std::chrono::steady_clock::now();

    // 1. Encode all input images with 27-layer Qwen4 ViT on GPU 0!
    constexpr int32_t kVisionStart = 248053;
    constexpr int32_t kVisionEnd   = 248054;
    constexpr int32_t kImagePad    = 248056;

    struct EncodedImg {
        std::vector<float> embeds; // [n_vis, 2048]
        int grid_h = 0, grid_w = 0;
        int n_vis = 0;
    };
    std::vector<EncodedImg> enc(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        vision_->encode_image(images[i], dev_cb_[0], enc[i].embeds, enc[i].grid_h, enc[i].grid_w, stream_[0]);
        enc[i].n_vis = (enc[i].grid_h / 2) * (enc[i].grid_w / 2);
    }

    // 2. Expand prompt_ids with N_vis <|image_pad|> tokens per image + build exact 3D M-RoPE positions!
    std::vector<int32_t> expanded;
    std::vector<int32_t> mrope_pos3; // [T * 3] (pos_t, pos_h, pos_w)
    std::vector<float>   all_vis_embeds;
    std::vector<int32_t> all_vis_tok_pos;

    bool has_placeholder = std::find(prompt_ids.begin(), prompt_ids.end(), kImagePad) != prompt_ids.end();
    size_t img_cursor = 0;
    int cur_rope_pos = 0;

    auto emit_image = [&](size_t idx) {
        const auto& ei = enc[idx];
        int lh = ei.grid_h / 2;
        int lw = ei.grid_w / 2;
        for (int h = 0; h < lh; ++h) {
            for (int w = 0; w < lw; ++w) {
                int tok_pos = static_cast<int>(expanded.size());
                expanded.push_back(kImagePad);
                all_vis_tok_pos.push_back(tok_pos);
                mrope_pos3.push_back(cur_rope_pos);      // T
                mrope_pos3.push_back(cur_rope_pos + h);  // H
                mrope_pos3.push_back(cur_rope_pos + w);  // W
            }
        }
        all_vis_embeds.insert(all_vis_embeds.end(), ei.embeds.begin(), ei.embeds.end());
        cur_rope_pos += std::max(lh, lw);
    };

    if (has_placeholder) {
        for (int32_t id : prompt_ids) {
            if (id == kImagePad && img_cursor < enc.size()) {
                emit_image(img_cursor++);
            } else {
                expanded.push_back(id);
                mrope_pos3.push_back(cur_rope_pos);
                mrope_pos3.push_back(cur_rope_pos);
                mrope_pos3.push_back(cur_rope_pos);
                ++cur_rope_pos;
            }
        }
    } else {
        // Insert <|vision_start|> <image_pad>... <|vision_end|> right after "<|im_start|>user\n" (or at start)
        size_t insert_at = 0;
        for (size_t i = 0; i + 2 < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == 248045) { insert_at = i + 3; break; } // after <|im_start|> user \n
        }
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (i == insert_at) {
                for (size_t im = 0; im < enc.size(); ++im) {
                    expanded.push_back(kVisionStart);
                    mrope_pos3.push_back(cur_rope_pos); mrope_pos3.push_back(cur_rope_pos); mrope_pos3.push_back(cur_rope_pos);
                    ++cur_rope_pos;
                    emit_image(im);
                    expanded.push_back(kVisionEnd);
                    mrope_pos3.push_back(cur_rope_pos); mrope_pos3.push_back(cur_rope_pos); mrope_pos3.push_back(cur_rope_pos);
                    ++cur_rope_pos;
                }
            }
            expanded.push_back(prompt_ids[i]);
            mrope_pos3.push_back(cur_rope_pos);
            mrope_pos3.push_back(cur_rope_pos);
            mrope_pos3.push_back(cur_rope_pos);
            ++cur_rope_pos;
        }
    }

    const int N = static_cast<int>(expanded.size());
    int max_p = 0;
    for (int32_t p : mrope_pos3) if (p > max_p) max_p = p;
    int mrope_delta = (max_p + 1) - N;

    auto state = create_state(N + max_new_tokens + 64, default_kv_codec_);
    state->mrope_delta = mrope_delta;
    std::mt19937 rng(42);
    std::vector<float> logits(cfg_.vocab_size);

    // 3. Chunked multimodal prefill with GPU visual embedding injection & exact 3D M-RoPE!
    for (int off = 0; off < N; off += max_chunk_) {
        int cur = std::min(max_chunk_, N - off);
        bool is_last = (off + cur == N);

        // Gather visual tokens falling inside [off, off + cur)
        std::vector<float> chunk_vis;
        std::vector<int32_t> chunk_idx;
        for (size_t v = 0; v < all_vis_tok_pos.size(); ++v) {
            int tp = all_vis_tok_pos[v];
            if (tp >= off && tp < off + cur) {
                chunk_idx.push_back(tp - off);
                const float* ep = all_vis_embeds.data() + v * cfg_.hidden_size;
                chunk_vis.insert(chunk_vis.end(), ep, ep + cfg_.hidden_size);
            }
        }

        float* d_vis[2] = {nullptr, nullptr};
        int32_t* d_vidx[2] = {nullptr, nullptr};
        int32_t* d_mp3[2] = {nullptr, nullptr};
        mm_vis_count_ = static_cast<int>(chunk_idx.size());

        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&d_mp3[r], static_cast<size_t>(cur) * 3 * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemcpy(d_mp3[r], mrope_pos3.data() + static_cast<size_t>(off) * 3,
                                    static_cast<size_t>(cur) * 3 * sizeof(int32_t), hipMemcpyHostToDevice));
            mm_mrope_pos3_[r] = d_mp3[r];
            if (mm_vis_count_ > 0) {
                ROQ_HIP_CHECK(hipMalloc(&d_vis[r], chunk_vis.size() * sizeof(float)));
                ROQ_HIP_CHECK(hipMalloc(&d_vidx[r], chunk_idx.size() * sizeof(int32_t)));
                ROQ_HIP_CHECK(hipMemcpy(d_vis[r], chunk_vis.data(), chunk_vis.size() * sizeof(float), hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(d_vidx[r], chunk_idx.data(), chunk_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice));
                mm_vis_embeds_[r] = d_vis[r];
                mm_vis_tok_idx_[r] = d_vidx[r];
            }
        }

        run_chunk(expanded.data() + off, cur, *state, is_last ? logits.data() : nullptr,
                  false, is_last && has_mtp());

        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            if (d_mp3[r])  (void)hipFree(d_mp3[r]);
            if (d_vis[r])  (void)hipFree(d_vis[r]);
            if (d_vidx[r]) (void)hipFree(d_vidx[r]);
            mm_mrope_pos3_[r] = nullptr;
            mm_vis_embeds_[r] = nullptr;
            mm_vis_tok_idx_[r] = nullptr;
        }
        mm_vis_count_ = 0;
    }

    auto t_pf1 = std::chrono::steady_clock::now();

    // 4. Decode using our exact fast graphed decode path (respects state->mrope_delta!)
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    int32_t next_tok = sample_token(logits, temperature, top_p, rng);
    generated.push_back(next_tok);
    if (on_token) on_token(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    if (temperature <= 1e-4f) {
        while (static_cast<int>(generated.size()) < max_new_tokens) {
            if (next_tok == cfg_.eos_token_id || next_tok == 248046) break;
            next_tok = decode_step_greedy_graphed(next_tok, *state);
            generated.push_back(next_tok);
            if (on_token) on_token(next_tok);
        }
        destroy_decode_graphs();
    } else {
        while (static_cast<int>(generated.size()) < max_new_tokens) {
            if (next_tok == cfg_.eos_token_id || next_tok == 248046) break;
            next_tok = decode_step_sample(next_tok, *state, temperature, top_p, rng);
            generated.push_back(next_tok);
            if (on_token) on_token(next_tok);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();

    if (out_metrics) {
        out_metrics->prompt_tokens = N;
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        out_metrics->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out_metrics->prefill_tok_s = out_metrics->prompt_tokens / std::max(out_metrics->prefill_ms / 1000.0, 1e-6);
        out_metrics->decode_tok_s = std::max(0, out_metrics->generated_tokens - 1) / std::max(out_metrics->decode_ms / 1000.0, 1e-6);
        out_metrics->mtp_accept_rate = 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<ComponentSensitivity> RoqEngine::probe_component_kl_sensitivity(
    const RolloutBundle& bundle, Codec probe_codec, int max_resp_tokens) {
    CodebookBundle host_cb = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        if (!dev_cb_[r].d_qt20_v2) dev_cb_[r].upload(host_cb, r);
        dev_cb_[r].use_qt_v2 = true;
    }

    auto use_seqs = select_rollout_probe_seqs(bundle, max_resp_tokens);
    double base_kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_chunk_, default_max_ctx_);
    printf("[Qwen4-Sensitivity] Baseline KL on %zu seqs = %.6f | probing %s across %d layers...\n",
           use_seqs.size(), base_kl, codec_name(probe_codec), cfg_.num_hidden_layers);
    fflush(stdout);

    auto probe_group = [&](int l, const std::string& cname,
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
                        saved[r][k], probe_codec, seed_base + static_cast<uint32_t>(k), dev_cb_[r], r);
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
            double kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_chunk_, default_max_ctx_);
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

    std::vector<ComponentSensitivity> results;
    auto t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        uint32_t lseed = 0x524F0000u + static_cast<uint32_t>(l) * 37u;
        bool is_qsa = cfg_.is_full_attention(l);
        results.push_back(probe_group(l, "attn_in", [&](int r) {
            auto& lw = layers_[r][l];
            return is_qsa ? std::vector<DeviceMatrix*>{&lw.qsa_q, &lw.qsa_k, &lw.qsa_v}
                          : std::vector<DeviceMatrix*>{&lw.gdn_qkv, &lw.gdn_z};
        }, is_qsa ? (lseed + 10) : (lseed + 20), false, true));
        results.push_back(probe_group(l, "attn_out", [&](int r) {
            auto& lw = layers_[r][l];
            return std::vector<DeviceMatrix*>{is_qsa ? &lw.qsa_o : &lw.gdn_out};
        }, is_qsa ? (lseed + 11) : (lseed + 21), true, false));
        results.push_back(probe_group(l, "shared_mlp", [&](int r) {
            auto& lw = layers_[r][l];
            return std::vector<DeviceMatrix*>{&lw.shared_gate, &lw.shared_up, &lw.shared_down};
        }, lseed + 30, false, false));
        results.push_back(probe_group(l, "hc_mix", [&](int r) {
            auto& lw = layers_[r][l];
            return std::vector<DeviceMatrix*>{&lw.attn_hc.down, &lw.attn_hc.up, &lw.mlp_hc.down, &lw.mlp_hc.up};
        }, lseed + 1, false, false));

        if ((l + 1) % 8 == 0 || l + 1 == cfg_.num_hidden_layers) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  L%02d/%d (%5.1fs) | ΔKL: attn_in=%.5f attn_out=%.5f shared=%.5f hc=%.5f\n",
                   l + 1, cfg_.num_hidden_layers, sec,
                   results[l * 4 + 0].delta_kl, results[l * 4 + 1].delta_kl,
                   results[l * 4 + 2].delta_kl, results[l * 4 + 3].delta_kl);
            fflush(stdout);
        }
    }
    return results;
}

void RoqEngine::distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                                   int epochs, float lr) {
    namespace fs = std::filesystem;
    size_t fsz = fs::file_size(roq_path);
    int use_tp = (fsz < 24ULL * 1024 * 1024 * 1024) ? 1 : 2;
    load_roq(roq_path, use_tp, KVCodec::BF16, 1024, 512);
    ROQ_HIP_CHECK(hipSetDevice(0));

    const int L = cfg_.num_hidden_layers;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;

    RoqReader rd(roq_path);
    const TensorEntry* te_lm = rd.find_tensor("lm_head.weight");
    if (!te_lm) throw std::runtime_error("RoqEngine::distill_row_scales: missing lm_head.weight");
    Codec lm_codec = static_cast<Codec>(te_lm->codec);
    uint32_t lm_seed = te_lm->hadamard_seed;
    void* d_lm_aos = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_lm_aos, te_lm->data_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_lm_aos, rd.tensor_ptr(*te_lm), te_lm->data_bytes, hipMemcpyHostToDevice));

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
        float* d_s_r0 = nullptr;
        float* d_s_r1 = nullptr;
        float* d_s0 = nullptr;
        float* d_g = nullptr;
        float* d_m1 = nullptr;
        float* d_m2 = nullptr;
        int N = 0;
        std::vector<float> best_host;
    };
    std::vector<ParamGroup> params;
    auto add_param = [&](const std::string& name, DeviceMatrix& m0, DeviceMatrix* m1) -> int {
        if (!m0.d_ptr || row_scales_padded_bytes(m0.rows, m0.codec) == 0 || m0.rows != H) return -1;
        ParamGroup pg;
        pg.name = name;
        pg.N = m0.rows;
        pg.d_s_r0 = static_cast<float*>(m0.d_ptr);
        pg.d_s_r1 = (use_tp == 2 && m1 && m1->d_ptr) ? static_cast<float*>(m1->d_ptr) : nullptr;
        ROQ_HIP_CHECK(hipMalloc(&pg.d_s0, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_g,  pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m1, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m2, pg.N * 4));
        ROQ_HIP_CHECK(hipMemcpy(pg.d_s0, pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemset(pg.d_g,  0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m1, 0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m2, 0, pg.N * 4));
        pg.best_host.resize(pg.N);
        ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
        int idx = static_cast<int>(params.size());
        params.push_back(std::move(pg));
        return idx;
    };

    std::vector<int> idx_attn(L, -1), idx_sh(L, -1);
    for (int l = 0; l < L; ++l) {
        std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        auto& l0 = layers_[0][l];
        auto* l1 = (use_tp == 2) ? &layers_[1][l] : nullptr;
        if (l0.is_full_attn) {
            idx_attn[l] = add_param(pfx + "self_attn.o_proj.weight", l0.qsa_o, l1 ? &l1->qsa_o : nullptr);
        } else {
            idx_attn[l] = add_param(pfx + "linear_attn.out_proj.weight", l0.gdn_out, l1 ? &l1->gdn_out : nullptr);
        }
        idx_sh[l] = add_param(pfx + "mlp.shared_expert.down_proj.weight", l0.shared_down, l1 ? &l1->shared_down : nullptr);
    }

    constexpr int MAX_RESP = 384;
    std::vector<float*> d_save_attn(L, nullptr), d_save_moe(L, nullptr);
    for (int l = 0; l < L; ++l) {
        if (idx_attn[l] >= 0) ROQ_HIP_CHECK(hipMalloc(&d_save_attn[l], static_cast<size_t>(MAX_RESP) * H * 4));
        if (idx_sh[l] >= 0)   ROQ_HIP_CHECK(hipMalloc(&d_save_moe[l],  static_cast<size_t>(MAX_RESP) * H * 4));
    }
    float *d_logits_raw = nullptr, *d_dz_raw = nullptr, *d_dh_norm = nullptr;
    TopKLogitTarget* d_targets = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_logits_raw, static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dz_raw,     static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dh_norm,    static_cast<size_t>(MAX_RESP) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_targets,    static_cast<size_t>(MAX_RESP) * sizeof(TopKLogitTarget)));

    printf("[Qwen4-Distill] Loaded %s (TP=%d, %zu tunable tensors) | train=%zu, val=%zu | epochs=%d, lr=%.2e\n",
           roq_path.c_str(), use_tp, params.size(), train_ids.size(), val_ids.size(), epochs, lr);
    fflush(stdout);

    auto state_up = create_state(1024, KVCodec::BF16);
    std::vector<float> h_logits;

    auto run_seq = [&](size_t si, bool do_backward, float rev_w, float loss_scale) -> std::pair<double, int> {
        const auto& seq = bundle.seqs[si];
        int feed_len = static_cast<int>(seq.tokens.size()) - 1;
        int p0 = static_cast<int>(seq.prompt_len) - 1;
        int T_resp = std::min(MAX_RESP, std::min(feed_len - p0, static_cast<int>(seq.targets.size())));
        if (T_resp <= 0 || feed_len > 512) return {0.0, 0};

        state_up->reset(cfg_);
        Q4DistillCapture cap{p0, T_resp, &d_save_attn, &d_save_moe};
        distill_cap_ = do_backward ? &cap : nullptr;
        std::vector<int32_t> chunk(seq.tokens.begin(), seq.tokens.begin() + feed_len);
        forward(chunk, *state_up, h_logits, true);
        distill_cap_ = nullptr;

        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpy(d_logits_raw, h_logits.data() + static_cast<size_t>(p0) * V,
                                static_cast<size_t>(T_resp) * V * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_targets, seq.targets.data(), T_resp * sizeof(TopKLogitTarget), hipMemcpyHostToDevice));
        double kl = launch_top64_dyn_kl_grad_gpu(
            d_logits_raw, d_targets, nullptr, d_dz_raw, nullptr,
            T_resp, V, 1.0f, 0.0f, rev_w, do_backward ? loss_scale : 0.0f, 0);

        if (do_backward) {
            run_lm_head_bwd_full_aos(d_dz_raw, d_lm_aos, lm_codec, lm_seed, d_dh_norm, T_resp, V, H);
            for (int l = 0; l < L; ++l) {
                if (idx_attn[l] >= 0) {
                    auto& pg = params[idx_attn[l]];
                    launch_linear_rowscale_bwd_gpu(d_save_attn[l], pg.d_s_r0, d_dh_norm, pg.d_g, T_resp, H, 1.0f, 0);
                }
                if (idx_sh[l] >= 0) {
                    auto& pg = params[idx_sh[l]];
                    launch_linear_rowscale_bwd_gpu(d_save_moe[l], pg.d_s_r0, d_dh_norm, pg.d_g, T_resp, H, 0.5f, 0);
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
    printf("[Qwen4-Distill] Epoch 0 (init) | Val Top-64 KL = %.6f\n", val_init);
    fflush(stdout);

    int adam_step = 0;
    constexpr int BATCH_SEQS = 4;
    const int total_steps = std::max(1, epochs * static_cast<int>((train_ids.size() + BATCH_SEQS - 1) / BATCH_SEQS));
    std::vector<float> h_sync(H);

    for (int ep = 0; ep < epochs; ++ep) {
        float rev_w = (ep == 0) ? 0.0f : ((ep == 1) ? 0.25f : 0.50f);
        double ep_kl = 0.0; int ep_toks = 0;
        for (size_t bi = 0; bi < train_ids.size(); bi += BATCH_SEQS) {
            ROQ_HIP_CHECK(hipSetDevice(0));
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
                launch_adam_rowscale_update_gpu(pg.d_s_r0, pg.d_s0, pg.d_g, pg.d_m1, pg.d_m2, pg.N, cos_lr, adam_step, 0);
                if (pg.d_s_r1) {
                    ROQ_HIP_CHECK(hipSetDevice(0));
                    ROQ_HIP_CHECK(hipMemcpy(h_sync.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
                    ROQ_HIP_CHECK(hipSetDevice(1));
                    ROQ_HIP_CHECK(hipMemcpy(pg.d_s_r1, h_sync.data(), pg.N * 4, hipMemcpyHostToDevice));
                }
            }
        }
        double val_kl = eval_set(val_ids);
        double tr_kl = (ep_toks > 0) ? (ep_kl / ep_toks) : 0.0;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool improved = (val_kl < best_val);
        if (improved) {
            best_val = val_kl;
            ROQ_HIP_CHECK(hipSetDevice(0));
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
        }
        printf("[Qwen4-Distill] Epoch %d/%d (rev_w=%.2f, %.1fs) | Train KL = %.6f | Val KL = %.6f (%+.2f%%)%s\n",
               ep + 1, epochs, rev_w, sec, tr_kl, val_kl,
               100.0 * (val_kl - val_init) / std::max(val_init, 1e-9), improved ? " [BEST]" : "");
        fflush(stdout);
    }

    ROQ_HIP_CHECK(hipSetDevice(0));
    (void)hipFree(d_lm_aos);
    for (int l = 0; l < L; ++l) {
        if (d_save_attn[l]) (void)hipFree(d_save_attn[l]);
        if (d_save_moe[l])  (void)hipFree(d_save_moe[l]);
    }
    (void)hipFree(d_logits_raw); (void)hipFree(d_dz_raw); (void)hipFree(d_dh_norm); (void)hipFree(d_targets);
    for (auto& pg : params) { (void)hipFree(pg.d_s0); (void)hipFree(pg.d_g); (void)hipFree(pg.d_m1); (void)hipFree(pg.d_m2); }

    if (best_val < val_init) {
        std::vector<std::pair<std::string, std::vector<float>>> patches;
        patches.reserve(params.size());
        for (auto& pg : params) patches.emplace_back(pg.name, std::move(pg.best_host));
        patch_roq_row_scales(roq_path, patches);
        printf("[Qwen4-Distill] Patched %zu tensors' FP32 row_scales in-place in %s! Val KL: %.6f -> %.6f (-%.2f%%, 0 extra bytes!)\n",
               patches.size(), roq_path.c_str(), val_init, best_val,
               100.0 * (1.0 - best_val / std::max(val_init, 1e-9)));
    } else {
        printf("[Qwen4-Distill] No val improvement over init (%.6f) — kept original row_scales.\n", val_init);
    }
    fflush(stdout);
}

} // namespace roq
