// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace roq {

struct PplKlResult {
    double ppl = 0.0;
    double mean_nll = 0.0;
    double mean_kl_vs_ref = 0.0;
    double top1_agreement = 0.0;
    double top5_agreement = 0.0;
    int    eval_tokens = 0;
};

// Compute exact log-softmax at target token & optional KL(P_ref || P_q) against saved reference logits!
PplKlResult evaluate_ppl_and_kl(IModelEngine& engine,
                                const std::vector<int32_t>& tokens,
                                int window_len, int max_eval_tokens,
                                KVCodec kvc,
                                std::vector<std::vector<float>>* save_or_ref_logits,
                                bool is_reference_run) {
    const int V = engine.metadata().vocab_size;
    const int N = std::min(static_cast<int>(tokens.size()), max_eval_tokens + 1);
    auto state = engine.create_sequence_state(window_len + 64, kvc);

    double sum_nll = 0.0;
    double sum_kl = 0.0;
    int top1_match = 0;
    int top5_match = 0;
    int count = 0;

    if (is_reference_run && save_or_ref_logits) {
        save_or_ref_logits->clear();
    }

    for (int start = 0; start + 1 < N; start += window_len) {
        int end = std::min(N, start + window_len);
        int len = end - start;
        if (len < 2) break;

        state->reset_state();
        std::vector<int32_t> seg(tokens.begin() + start, tokens.begin() + end - 1);
        std::vector<float> logits;
        engine.forward(seg, *state, logits, true);

        for (int t = 0; t < len - 1; ++t) {
            const float* row = logits.data() + static_cast<size_t>(t) * V;
            int32_t target = tokens[start + t + 1];

            float max_l = row[0];
            int argmax_q = 0;
            for (int v = 1; v < V; ++v) {
                if (row[v] > max_l) { max_l = row[v]; argmax_q = v; }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(row[v] - max_l));
            double log_z = max_l + std::log(sum_exp);
            double nll = log_z - static_cast<double>(row[target]);
            sum_nll += nll;

            if (save_or_ref_logits) {
                if (is_reference_run) {
                    // Store top-256 or full log-probs? Storing full float row for 512-1024 tokens = ~500 MB (tiny in 123 GB RAM!)
                    std::vector<float> lp(V);
                    for (int v = 0; v < V; ++v) lp[v] = static_cast<float>(static_cast<double>(row[v]) - log_z);
                    save_or_ref_logits->push_back(std::move(lp));
                } else if (count < static_cast<int>(save_or_ref_logits->size())) {
                    const auto& ref_lp = (*save_or_ref_logits)[count];
                    double kl = 0.0;
                    int argmax_ref = 0;
                    float best_r = ref_lp[0];
                    for (int v = 0; v < V; ++v) {
                        if (ref_lp[v] > best_r) { best_r = ref_lp[v]; argmax_ref = v; }
                        double p_ref = std::exp(static_cast<double>(ref_lp[v]));
                        if (p_ref > 1e-9) {
                            double q_lp = static_cast<double>(row[v]) - log_z;
                            kl += p_ref * (static_cast<double>(ref_lp[v]) - q_lp);
                        }
                    }
                    sum_kl += std::max(0.0, kl);
                    if (std::isfinite(row[argmax_ref]) && argmax_q == argmax_ref) {
                        ++top1_match;
                        ++top5_match;
                    } else if (std::isfinite(row[argmax_ref])) {
                        // Exact Top-5 check: is argmax_ref within the top-5 logits of the quantized model?
                        float ref_q_val = row[argmax_ref];
                        int strictly_greater = 0;
                        for (int v = 0; v < V; ++v) {
                            if (row[v] > ref_q_val) {
                                ++strictly_greater;
                                if (strictly_greater >= 5) break;
                            }
                        }
                        if (strictly_greater < 5) ++top5_match;
                    }
                }
            }
            ++count;
        }
    }

    PplKlResult r;
    r.eval_tokens = count;
    r.mean_nll = count > 0 ? (sum_nll / count) : 0.0;
    r.ppl = std::exp(r.mean_nll);
    r.mean_kl_vs_ref = count > 0 ? (sum_kl / count) : 0.0;
    r.top1_agreement = count > 0 ? (static_cast<double>(top1_match) / count) : 0.0;
    r.top5_agreement = count > 0 ? (static_cast<double>(top5_match) / count) : 0.0;
    return r;
}

} // namespace roq
