// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/codecs.h"
#include "roq/model_registry.h"
#include "roq/quantizer.h"
#include "roq/runtime.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace roq {

std::vector<uint8_t> slice_roq_rows(const void* src_payload, int total_rows, int cols, Codec codec,
                                    int row_start, int row_count) {
    if (row_count <= 0 || cols <= 0) return {};
    if (codec == Codec::ROQ_RANS) {
        const auto* hdr = static_cast<const RansHeader*>(src_payload);
        const uint8_t* h0 = static_cast<const uint8_t*>(src_payload) + sizeof(RansHeader);
        int in_nrg = static_cast<int>(hdr->rows) / 4;
        size_t in_off_sz = align_up(static_cast<size_t>(in_nrg + 1) * sizeof(uint32_t), 16);
        const uint32_t* in_rg = reinterpret_cast<const uint32_t*>(h0);
        const uint8_t* in_tiles = h0 + in_off_sz;

        int rg0 = row_start / 4;
        int out_nrg = row_count / 4;
        uint32_t b0 = in_rg[rg0];
        uint32_t blen = in_rg[rg0 + out_nrg] - b0;
        size_t out_off_sz = align_up(static_cast<size_t>(out_nrg + 1) * sizeof(uint32_t), 16);
        size_t out_half_b = out_off_sz + align_up(static_cast<size_t>(blen), 16);

        std::vector<uint8_t> out(sizeof(RansHeader) + out_half_b, 0);
        RansHeader oh = *hdr;
        oh.rows = static_cast<uint32_t>(row_count);
        oh.num_halves = 1;
        oh.half_bytes[0] = static_cast<uint32_t>(out_half_b);
        oh.half_bytes[1] = 0;
        std::memcpy(out.data(), &oh, sizeof(RansHeader));
        uint32_t* out_rg = reinterpret_cast<uint32_t*>(out.data() + sizeof(RansHeader));
        for (int i = 0; i <= out_nrg; ++i) out_rg[i] = in_rg[rg0 + i] - b0;
        if (blen > 0) std::memcpy(out.data() + sizeof(RansHeader) + out_off_sz, in_tiles + b0, blen);
        return out;
    }
    if (codec == Codec::BF16) {
        size_t bytes = static_cast<size_t>(row_count) * cols * 2;
        std::vector<uint8_t> out(bytes);
        std::memcpy(out.data(),
                    static_cast<const uint8_t*>(src_payload) + static_cast<size_t>(row_start) * cols * 2,
                    bytes);
        return out;
    }
    if (is_ft_codec(codec)) {
        size_t src_rs = row_scales_padded_bytes(total_rows, codec);
        size_t dst_rs = row_scales_padded_bytes(row_count, codec);
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(codec);
        size_t n_tr   = static_cast<size_t>(row_count / 16);
        size_t tr0    = static_cast<size_t>(row_start / 16);
        std::vector<uint8_t> out(dst_rs + n_tr * trow_b, 0);
        std::memcpy(out.data(), static_cast<const float*>(src_payload) + row_start,
                    static_cast<size_t>(row_count) * sizeof(float));
        std::memcpy(out.data() + dst_rs,
                    static_cast<const uint8_t*>(src_payload) + src_rs + tr0 * trow_b,
                    n_tr * trow_b);
        return out;
    }
    size_t src_rs_bytes = row_scales_padded_bytes(total_rows, codec);
    size_t dst_rs_bytes = row_scales_padded_bytes(row_count, codec);
    size_t row_blk_bytes = static_cast<size_t>(cols / ROQ_BLOCK_ELEMS) * block_bytes_for_codec(codec);
    size_t dst_total = dst_rs_bytes + static_cast<size_t>(row_count) * row_blk_bytes;

    std::vector<uint8_t> out(dst_total, 0);
    if (dst_rs_bytes > 0) {
        std::memcpy(out.data(),
                    static_cast<const float*>(src_payload) + row_start,
                    static_cast<size_t>(row_count) * sizeof(float));
    }
    const uint8_t* src_blks = static_cast<const uint8_t*>(src_payload) + src_rs_bytes;
    std::memcpy(out.data() + dst_rs_bytes,
                src_blks + static_cast<size_t>(row_start) * row_blk_bytes,
                static_cast<size_t>(row_count) * row_blk_bytes);
    return out;
}

std::vector<uint8_t> slice_roq_cols(const void* src_payload, int rows, int total_cols, Codec codec,
                                    int col_start, int col_count) {
    if (rows <= 0 || col_count <= 0) return {};
    if (codec == Codec::ROQ_RANS) {
        const auto* hdr = static_cast<const RansHeader*>(src_payload);
        int h = (hdr->num_halves >= 2 && col_start > 0) ? 1 : 0;
        size_t h_off = sizeof(RansHeader) + (h == 1 ? static_cast<size_t>(hdr->half_bytes[0]) : 0u);
        size_t h_len = static_cast<size_t>(hdr->half_bytes[h]);
        std::vector<uint8_t> out(sizeof(RansHeader) + h_len, 0);
        RansHeader oh = *hdr;
        oh.cols = static_cast<uint32_t>(col_count);
        oh.num_halves = 1;
        oh.half_bytes[0] = static_cast<uint32_t>(h_len);
        oh.half_bytes[1] = 0;
        std::memcpy(out.data(), &oh, sizeof(RansHeader));
        std::memcpy(out.data() + sizeof(RansHeader),
                    static_cast<const uint8_t*>(src_payload) + h_off, h_len);
        return out;
    }
    if (codec == Codec::BF16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows) * col_count * 2);
        const uint8_t* sp = static_cast<const uint8_t*>(src_payload);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out.data() + static_cast<size_t>(r) * col_count * 2,
                        sp + (static_cast<size_t>(r) * total_cols + col_start) * 2,
                        static_cast<size_t>(col_count) * 2);
        }
        return out;
    }
    if (is_ft_codec(codec)) {
        size_t rs_b  = row_scales_padded_bytes(rows, codec);
        size_t tb    = ft_tile_bytes(codec);
        size_t src_trow = static_cast<size_t>(total_cols / 16) * tb;
        size_t dst_trow = static_cast<size_t>(col_count / 16) * tb;
        size_t col_off  = static_cast<size_t>(col_start / 16) * tb;
        int n_tr = rows / 16;
        std::vector<uint8_t> out(rs_b + static_cast<size_t>(n_tr) * dst_trow, 0);
        std::memcpy(out.data(), src_payload, static_cast<size_t>(rows) * sizeof(float));
        const uint8_t* sp = static_cast<const uint8_t*>(src_payload) + rs_b;
        uint8_t* dp = out.data() + rs_b;
        for (int tr = 0; tr < n_tr; ++tr) {
            std::memcpy(dp + static_cast<size_t>(tr) * dst_trow,
                        sp + static_cast<size_t>(tr) * src_trow + col_off,
                        dst_trow);
        }
        return out;
    }
    size_t rs_bytes = row_scales_padded_bytes(rows, codec);
    size_t bsz = block_bytes_for_codec(codec);
    size_t src_row_bytes = static_cast<size_t>(total_cols / ROQ_BLOCK_ELEMS) * bsz;
    size_t dst_row_bytes = static_cast<size_t>(col_count / ROQ_BLOCK_ELEMS) * bsz;
    size_t col_blk_off   = static_cast<size_t>(col_start / ROQ_BLOCK_ELEMS) * bsz;

    std::vector<uint8_t> out(rs_bytes + static_cast<size_t>(rows) * dst_row_bytes, 0);
    if (rs_bytes > 0) {
        std::memcpy(out.data(), src_payload, static_cast<size_t>(rows) * sizeof(float));
    }
    const uint8_t* src_blks = static_cast<const uint8_t*>(src_payload) + rs_bytes;
    uint8_t* dst_blks = out.data() + rs_bytes;
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst_blks + static_cast<size_t>(r) * dst_row_bytes,
                    src_blks + static_cast<size_t>(r) * src_row_bytes + col_blk_off,
                    dst_row_bytes);
    }
    return out;
}

std::vector<uint8_t> slice_experts_gate_up(const void* src, int num_experts, int full_inter, int hidden,
                                           int r, int tp, Codec& out_codec) {
    const ExpertSlice* in_slices = static_cast<const ExpertSlice*>(src);
    int local_inter = full_inter / tp;
    Codec first_c = static_cast<Codec>(in_slices[0].codec);
    bool all_same = true;
    for (int e = 1; e < num_experts; ++e) {
        if (static_cast<Codec>(in_slices[e].codec) != first_c) { all_same = false; break; }
    }

    std::vector<std::vector<uint8_t>> per_e(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        Codec c = static_cast<Codec>(in_slices[e].codec);
        const uint8_t* ep = static_cast<const uint8_t*>(src) + in_slices[e].rel_offset;
        if (tp == 1) {
            per_e[e].assign(ep, ep + in_slices[e].bytes);
        } else {
            auto sg = slice_roq_rows(ep, 2 * full_inter, hidden, c, r * local_inter, local_inter);
            auto su = slice_roq_rows(ep, 2 * full_inter, hidden, c, full_inter + r * local_inter, local_inter);
            if (is_ft_codec(c)) {
                size_t dst_rs = row_scales_padded_bytes(2 * local_inter, c);
                size_t src_rs = row_scales_padded_bytes(local_inter, c);
                size_t trow_b = static_cast<size_t>(hidden / 16) * ft_tile_bytes(c);
                size_t half_t = static_cast<size_t>(local_inter / 16) * trow_b;
                per_e[e].assign(dst_rs + 2 * half_t, 0);
                std::memcpy(per_e[e].data(), sg.data(), static_cast<size_t>(local_inter) * 4);
                std::memcpy(per_e[e].data() + static_cast<size_t>(local_inter) * 4, su.data(), static_cast<size_t>(local_inter) * 4);
                std::memcpy(per_e[e].data() + dst_rs, sg.data() + src_rs, half_t);
                std::memcpy(per_e[e].data() + dst_rs + half_t, su.data() + src_rs, half_t);
            } else {
                size_t dst_rs = row_scales_padded_bytes(2 * local_inter, c);
                size_t src_rs = row_scales_padded_bytes(local_inter, c);
                size_t row_b  = static_cast<size_t>(hidden / ROQ_BLOCK_ELEMS) * block_bytes_for_codec(c);
                per_e[e].assign(dst_rs + static_cast<size_t>(2 * local_inter) * row_b, 0);
                std::memcpy(per_e[e].data(), sg.data(), local_inter * 4);
                std::memcpy(per_e[e].data() + local_inter * 4, su.data(), local_inter * 4);
                std::memcpy(per_e[e].data() + dst_rs, sg.data() + src_rs, local_inter * row_b);
                std::memcpy(per_e[e].data() + dst_rs + local_inter * row_b, su.data() + src_rs, local_inter * row_b);
            }
        }
    }

    size_t expected_stride = matrix_payload_bytes(2 * local_inter, hidden, first_c);
    if (all_same && per_e[0].size() == expected_stride) {
        out_codec = first_c;
        std::vector<uint8_t> out(static_cast<size_t>(num_experts) * expected_stride, 0);
        for (int e = 0; e < num_experts; ++e) {
            std::memcpy(out.data() + static_cast<size_t>(e) * expected_stride, per_e[e].data(), expected_stride);
        }
        return out;
    }

    out_codec = Codec::EXPERT_MIXED;
    size_t hdr_bytes = align_up(static_cast<size_t>(num_experts) * sizeof(ExpertSlice), 128);
    std::vector<ExpertSlice> out_slices(num_experts);
    size_t cur = hdr_bytes;
    for (int e = 0; e < num_experts; ++e) {
        out_slices[e].codec = in_slices[e].codec;
        out_slices[e].hadamard_seed = in_slices[e].hadamard_seed;
        out_slices[e].rel_offset = cur;
        out_slices[e].bytes = per_e[e].size();
        cur = align_up(cur + per_e[e].size(), 128);
    }

    std::vector<uint8_t> out(cur, 0);
    std::memcpy(out.data(), out_slices.data(), num_experts * sizeof(ExpertSlice));
    for (int e = 0; e < num_experts; ++e) {
        std::memcpy(out.data() + out_slices[e].rel_offset, per_e[e].data(), per_e[e].size());
    }
    return out;
}

std::vector<uint8_t> slice_experts_down(const void* src, int num_experts, int hidden, int full_inter,
                                        int r, int tp, Codec& out_codec) {
    const ExpertSlice* in_slices = static_cast<const ExpertSlice*>(src);
    int local_inter = full_inter / tp;
    Codec first_c = static_cast<Codec>(in_slices[0].codec);
    bool all_same = true;
    for (int e = 1; e < num_experts; ++e) {
        if (static_cast<Codec>(in_slices[e].codec) != first_c) { all_same = false; break; }
    }

    std::vector<std::vector<uint8_t>> per_e(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        Codec c = static_cast<Codec>(in_slices[e].codec);
        const uint8_t* ep = static_cast<const uint8_t*>(src) + in_slices[e].rel_offset;
        if (tp == 1) {
            per_e[e].assign(ep, ep + in_slices[e].bytes);
        } else {
            per_e[e] = slice_roq_cols(ep, hidden, full_inter, c, r * local_inter, local_inter);
        }
    }

    size_t expected_stride = matrix_payload_bytes(hidden, local_inter, first_c);
    if (all_same && per_e[0].size() == expected_stride) {
        out_codec = first_c;
        std::vector<uint8_t> out(static_cast<size_t>(num_experts) * expected_stride, 0);
        for (int e = 0; e < num_experts; ++e) {
            std::memcpy(out.data() + static_cast<size_t>(e) * expected_stride, per_e[e].data(), expected_stride);
        }
        return out;
    }

    out_codec = Codec::EXPERT_MIXED;
    size_t hdr_bytes = align_up(static_cast<size_t>(num_experts) * sizeof(ExpertSlice), 128);
    std::vector<ExpertSlice> out_slices(num_experts);
    size_t cur = hdr_bytes;
    for (int e = 0; e < num_experts; ++e) {
        out_slices[e].codec = in_slices[e].codec;
        out_slices[e].hadamard_seed = in_slices[e].hadamard_seed;
        out_slices[e].rel_offset = cur;
        out_slices[e].bytes = per_e[e].size();
        cur = align_up(cur + per_e[e].size(), 128);
    }

    std::vector<uint8_t> out(cur, 0);
    std::memcpy(out.data(), out_slices.data(), num_experts * sizeof(ExpertSlice));
    for (int e = 0; e < num_experts; ++e) {
        std::memcpy(out.data() + out_slices[e].rel_offset, per_e[e].data(), per_e[e].size());
    }
    return out;
}

int32_t sample_token_logits(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng) {
    const int V = static_cast<int>(logits.size());
    if (temperature <= 1e-4f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    float max_l = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(256);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        float p = std::exp((logits[i] - max_l) / temperature);
        sum += p;
        if (p > 1e-6f) probs.push_back({p, i});
    }
    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    constexpr size_t kDefaultTopK = 20; // Matches Qwen4 generation_config.json (top_k=20, top_p=0.95)
    if (probs.size() > kDefaultTopK) {
        std::partial_sort(probs.begin(), probs.begin() + kDefaultTopK, probs.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        probs.resize(kDefaultTopK);
    } else {
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    double topk_sum = 0.0;
    for (const auto& pr : probs) topk_sum += pr.first;
    double cutoff = std::max(1e-6, static_cast<double>(top_p)) * topk_sum;
    double kept_sum = 0.0;
    size_t keep = 0;
    for (; keep < probs.size(); ++keep) {
        kept_sum += probs[keep].first;
        if (kept_sum >= cutoff) { ++keep; break; }
    }
    if (keep == 0) { keep = 1; kept_sum = probs[0].first; }
    double r = std::uniform_real_distribution<double>(0.0, kept_sum)(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i].first;
        if (acc >= r) return probs[i].second;
    }
    return probs[keep - 1].second;
}

void build_topk_dist_from_shards(int tp_size,
                                 const int vocab_starts[2],
                                 const float shard_max[2],
                                 const float shard_sumexp[2],
                                 const float shard_vals[2][64],
                                 const int32_t shard_idx[2][64],
                                 float temperature, float top_p,
                                 TopKDist& out, int top_k) {
    out.count = 0;
    int n_shards = (tp_size >= 2) ? 2 : 1;
    float g_max = shard_max[0];
    if (n_shards == 2 && shard_max[1] > g_max) g_max = shard_max[1];

    struct Cand { float val; int32_t id; };
    Cand cands[TopKDist::kMaxCands];
    int nc = 0;
    for (int r = 0; r < n_shards; ++r) {
        int base = vocab_starts[r];
        for (int k = 0; k < TopKDist::kPerShard; ++k) {
            int32_t li = shard_idx[r][k];
            float lv = shard_vals[r][k];
            if (li >= 0 && lv > -1e30f) {
                cands[nc++] = {lv, base + li};
            }
        }
    }
    if (nc == 0) {
        out.count = 1;
        out.ids[0] = 0;
        out.probs[0] = 1.0f;
        return;
    }
    std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) { return a.val > b.val; });

    if (temperature <= 1e-4f) {
        out.count = 1;
        out.ids[0] = cands[0].id;
        out.probs[0] = 1.0f;
        return;
    }

    int k_lim = std::min(nc, std::max(1, std::min(top_k, TopKDist::kMaxCands)));
    double inv_t = 1.0 / static_cast<double>(temperature);
    double z_full = 0.0;
    for (int r = 0; r < n_shards; ++r) {
        z_full += static_cast<double>(shard_sumexp[r]) *
                  std::exp((static_cast<double>(shard_max[r]) - static_cast<double>(g_max)) * inv_t);
    }
    (void)z_full;

    double raw_p[TopKDist::kMaxCands];
    double topk_sum = 0.0;
    for (int i = 0; i < k_lim; ++i) {
        double p = std::exp((static_cast<double>(cands[i].val) - static_cast<double>(g_max)) * inv_t);
        raw_p[i] = p;
        topk_sum += p;
    }
    if (topk_sum <= 0.0) {
        out.count = 1;
        out.ids[0] = cands[0].id;
        out.probs[0] = 1.0f;
        return;
    }

    double cutoff = std::max(1e-6, static_cast<double>(top_p)) * topk_sum;
    double kept_sum = 0.0;
    int keep = 0;
    for (; keep < k_lim; ++keep) {
        kept_sum += raw_p[keep];
        if (kept_sum >= cutoff) { ++keep; break; }
    }
    if (keep <= 0) { keep = 1; kept_sum = raw_p[0]; }

    out.count = keep;
    double inv_kept = 1.0 / kept_sum;
    for (int i = 0; i < keep; ++i) {
        out.ids[i] = cands[i].id;
        out.probs[i] = static_cast<float>(raw_p[i] * inv_kept);
    }
}

int32_t sample_from_topk_dist(const TopKDist& dist, std::mt19937& rng) {
    if (dist.count <= 1) return (dist.count == 1) ? dist.ids[0] : 0;
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double acc = 0.0;
    for (int i = 0; i < dist.count; ++i) {
        acc += static_cast<double>(dist.probs[i]);
        if (acc >= u) return dist.ids[i];
    }
    return dist.ids[dist.count - 1];
}

float topk_dist_prob(const TopKDist& dist, int32_t tok) {
    for (int i = 0; i < dist.count; ++i) {
        if (dist.ids[i] == tok) return dist.probs[i];
    }
    return 0.0f;
}

int32_t sample_residual_topk_dist(const TopKDist& p, const TopKDist& q, std::mt19937& rng) {
    double res[TopKDist::kMaxCands];
    double sum = 0.0;
    for (int i = 0; i < p.count; ++i) {
        double d = static_cast<double>(p.probs[i]) - static_cast<double>(topk_dist_prob(q, p.ids[i]));
        if (d < 0.0) d = 0.0;
        res[i] = d;
        sum += d;
    }
    if (sum <= 1e-12) return sample_from_topk_dist(p, rng);
    double u = std::uniform_real_distribution<double>(0.0, sum)(rng);
    double acc = 0.0;
    for (int i = 0; i < p.count; ++i) {
        acc += res[i];
        if (acc >= u && res[i] > 0.0) return p.ids[i];
    }
    return p.ids[p.count - 1];
}

std::vector<size_t> select_rollout_probe_seqs(const RolloutBundle& bundle, int max_resp_tokens) {
    std::vector<size_t> use_seqs;
    int covered = 0;
    for (size_t si = 0; si < bundle.seqs.size(); ++si) {
        if (bundle.seqs[si].targets.empty()) continue;
        use_seqs.push_back(si);
        covered += static_cast<int>(bundle.seqs[si].targets.size());
        if (covered >= max_resp_tokens) break;
    }
    if (use_seqs.empty()) {
        throw std::runtime_error("RolloutBundle has zero response tokens for sensitivity probe!");
    }
    return use_seqs;
}

double eval_rollout_kl_engine(IModelEngine& engine, const RolloutBundle& bundle,
                              const std::vector<size_t>& use_seqs,
                              int max_chunk, int max_ctx) {
    const int V = engine.metadata().vocab_size;
    auto state = engine.create_sequence_state(max_ctx, KVCodec::BF16);
    double kl_sum = 0.0;
    size_t n_tok = 0;
    std::vector<float> logits;
    for (size_t si : use_seqs) {
        const auto& seq = bundle.seqs[si];
        if (seq.tokens.size() < 2 || seq.prompt_len == 0) continue;
        state->reset_state();
        const int feed_len = static_cast<int>(seq.tokens.size()) - 1;
        const int p0 = static_cast<int>(seq.prompt_len) - 1;
        for (int off = 0; off < feed_len; off += max_chunk) {
            int len = std::min(max_chunk, feed_len - off);
            std::vector<int32_t> chunk(seq.tokens.begin() + off, seq.tokens.begin() + off + len);
            bool need_any = (off + len > p0);
            engine.forward(chunk, *state, logits, need_any);
            if (need_any) {
                int s_in = std::max(0, p0 - off);
                for (int j = s_in; j < len; ++j) {
                    int tidx = (off + j) - p0;
                    if (tidx >= 0 && tidx < static_cast<int>(seq.targets.size())) {
                        kl_sum += compute_top64_kl(&logits[static_cast<size_t>(j) * V], V, seq.targets[tidx], 0.0f);
                        ++n_tok;
                    }
                }
            }
        }
    }
    return (n_tok > 0) ? (kl_sum / static_cast<double>(n_tok)) : 0.0;
}

DeviceMatrix quantize_bf16_devmat_for_probe(const DeviceMatrix& orig, Codec probe_codec,
                                            uint32_t seed, const DeviceCodebooks& cb, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t n = static_cast<size_t>(orig.rows) * orig.cols;
    std::vector<uint16_t> h_bf16(n);
    ROQ_HIP_CHECK(hipMemcpy(h_bf16.data(), orig.d_ptr, n * 2, hipMemcpyDeviceToHost));
    std::vector<float> h_fp32(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(h_bf16[i]) << 16;
        std::memcpy(&h_fp32[i], &u, 4);
    }
    std::vector<uint8_t> payload = is_qt_codec(probe_codec)
        ? quantize_matrix_qt_gptq_gpu(h_fp32.data(), nullptr, nullptr, orig.rows, orig.cols, probe_codec, seed, cb, dev)
        : quantize_matrix_gpu(h_fp32.data(), nullptr, orig.rows, orig.cols, probe_codec, seed, cb, dev);
    DeviceMatrix out;
    out.codec = probe_codec;
    out.hadamard_seed = seed;
    out.rows = orig.rows;
    out.cols = orig.cols;
    out.bytes = payload.size();
    out.is_soa = false;
    ROQ_HIP_CHECK(hipMalloc(&out.d_ptr, payload.size()));
    ROQ_HIP_CHECK(hipMemcpy(out.d_ptr, payload.data(), payload.size(), hipMemcpyHostToDevice));
    return out;
}

void run_lm_head_bwd_full_aos(const float* d_dz_raw_gpu0, const void* d_lm_aos_gpu0,
                              Codec lm_codec, uint32_t lm_seed,
                              float* d_dh_norm_gpu0, int T, int V, int H) {
    launch_lm_head_transpose_grad_gpu(d_dz_raw_gpu0, d_lm_aos_gpu0, lm_codec, lm_seed,
                                      d_dh_norm_gpu0, T, V, H, 0);
}

void resolve_model_dir_args(std::string& model_path,
                            std::string& tok_path,
                            bool tok_explicit,
                            std::string& draft_from_dir,
                            std::string& vision_from_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;

    auto has_tokenizer_file = [&](const fs::path& dir) -> bool {
        if (!fs::is_directory(dir, ec)) return false;
        for (const char* f : {"tokenizer.json", "tekken.json", "tokenizer.model"}) {
            if (fs::exists(dir / f, ec)) return true;
        }
        return false;
    };

    auto has_safetensors = [&](const fs::path& dir) -> bool {
        if (!fs::is_directory(dir, ec)) return false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") return true;
        }
        return false;
    };

    fs::path mp(model_path);
    fs::path model_dir;

    if (!model_path.empty() && fs::is_directory(mp, ec)) {
        model_dir = mp;
        fs::path best_roq;
        uintmax_t best_sz = 0;
        int roq_count = 0;
        for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".roq") {
                uintmax_t sz = entry.file_size(ec);
                ++roq_count;
                if (sz >= best_sz) {
                    best_sz = sz;
                    best_roq = entry.path();
                }
            }
        }
        if (best_roq.empty()) {
            throw std::runtime_error("No .roq checkpoint file found in directory: " + model_dir.string());
        }
        model_path = best_roq.string();
        if (roq_count > 1) {
            printf("[ROQ] Auto-selected largest checkpoint in %s: %s (%.2f GB)\n",
                   model_dir.c_str(), best_roq.filename().c_str(), static_cast<double>(best_sz) / 1e9);
        }
    } else if (!model_path.empty() && mp.has_parent_path()) {
        model_dir = mp.parent_path();
    }

    if (!tok_explicit && !model_dir.empty()) {
        if (has_tokenizer_file(model_dir)) {
            tok_path = model_dir.string();
        } else if (has_tokenizer_file(model_dir / "tokenizer-compat")) {
            tok_path = (model_dir / "tokenizer-compat").string();
        }
    }

    if (draft_from_dir.empty() && !model_dir.empty()) {
        std::string base = model_dir.string();
        while (base.size() > 1 && base.back() == '/') base.pop_back();
        const std::vector<fs::path> candidates = {
            fs::path(base + "-assistant"),
            model_dir / "assistant",
            model_dir / "draft",
        };
        for (const auto& c : candidates) {
            if (has_safetensors(c)) {
                draft_from_dir = c.string();
                break;
            }
        }
    }

    if (vision_from_dir.empty() && !model_dir.empty() && has_safetensors(model_dir)) {
        vision_from_dir = model_dir.string();
    }
}

} // namespace roq
