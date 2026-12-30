// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/codecs.h"
#include "roq/format.h"
#include <cstdint>

namespace roq {

// ============================================================================
// ROQ v4: Zero-LUT Algebraic 16x16-Tile Trellis Codecs (ROQ_FT15 .. ROQ_FT60 + ROQ_PLAIN8)
//
// Designed 1-to-1 for AMD RDNA 4 (gfx1201) Wave32 hardware:
//   - 16x16 tile = 256 weights = 64 steps x V=4 weights/step
//   - Exactly 2 steps (8 uint8 weights = int32x2) per Wave32 lane!
//   - Decodes straight into packed 4x uint8 registers (ZERO LDS LUTs!)
//   - Feeds directly into:
//       * Decode GEMV : __builtin_amdgcn_sudot4(false, q_u8, true, x_i8, acc, false)
//       * Prefill GEMM: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, q_u8, true, x_i8, acc, false)
//   - Two-sided FWHT-128 rotations: W_rot = V * W * U^T, where V uses deterministic out_seed!
// ============================================================================

ROQ_HD uint32_t ft_out_seed(uint32_t in_seed) {
    return (in_seed == 0u) ? 0u : ((in_seed ^ 0x9E3779B9u) | 1u);
}

// Unified SyAv low-bit odd-multiplier table (t1.5, t1.75, t2, t2.5, t3)
static constexpr uint32_t kFtSyAvK[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
static constexpr uint32_t kFtSyAvMask = 0x87878787u;

// Unified Split-Trellis Q2/Q3 odd-multiplier tables (t3.5, t4, t5, t6)
static constexpr uint32_t kFtSplitK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
static constexpr uint32_t kFtSplitK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

struct FtCodecSpec {
    int   L;        // State width in bits (24 or 32)
    int   kS;       // Total bits per 4-weight step
    int   kS_c;     // Coarse bits per step (split-trellis; 0 for monolithic)
    int   f_bits;   // Fine bits per weight (0 for monolithic; 2/3/4 for split)
    int   W;        // Total u32 words per 16x16 tile (256 weights)
    int   W_c;      // Coarse u32 words per tile
    int   W_f;      // Fine u32 words per tile
    uint32_t sc;    // Coarse multiplier (split-trellis)
    uint32_t delta; // Fine multiplier (split-trellis)
    bool  is_syav;
    bool  is_q2;
    bool  is_plain8;
    float centre;   // Mean value subtracted from decoded u8 q
    float unit;     // Scale factor: w_rot = (q - centre) * unit * s_row
};

ROQ_HD constexpr FtCodecSpec get_ft_spec(Codec c) {
    switch (c) {
        // Sub-2-bit SyAv extensions (1.50 & 1.75 bpw) — AMD ROQ v4 exclusive!
        case Codec::ROQ_FT15:
            return {32, 6, 0, 0, 12, 12, 0, 0u, 0u, true,  false, false, 32347.0f / 256.0f, 0.01680f};
        case Codec::ROQ_FT175:
            return {32, 7, 0, 0, 14, 14, 0, 0u, 0u, true,  false, false, 32347.0f / 256.0f, 0.01780f};
        // Standard 2.0 .. 6.0 bpw algebraic trellis ladder (exact FITQ 1.0 normative constants)
        case Codec::ROQ_FT20:
            return {32, 8, 0, 0, 16, 16, 0, 0u, 0u, true,  false, false, 32347.0f / 256.0f, 0.01878814958035946f};
        case Codec::ROQ_FT25:
            return {32, 10, 0, 0, 20, 20, 0, 0u, 0u, true, false, false, 32347.0f / 256.0f, 0.020539404824376106f};
        case Codec::ROQ_FT30:
            return {32, 12, 0, 0, 24, 24, 0, 0u, 0u, true, false, false, 32347.0f / 256.0f, 0.02089974470436573f};
        case Codec::ROQ_FT35:
            return {24, 14, 6, 2, 28, 12, 16, 1u, 4u, false, true,  false, 21.0f,  0.14546477794647217f};
        case Codec::ROQ_FT40:
            return {32, 16, 8, 2, 32, 16, 16, 1u, 4u, false, false, false, 28.5f,  0.12019883841276169f};
        case Codec::ROQ_FT50:
            return {32, 20, 8, 3, 40, 16, 24, 4u, 7u, false, false, false, 114.5f, 0.033017490059137344f};
        case Codec::ROQ_FT60:
            return {32, 24, 8, 4, 48, 16, 32, 4u, 3u, false, false, false, 112.5f, 0.036778420209884644f};
        case Codec::ROQ_PLAIN8:
            return {0,  32, 0, 0, 64, 64,  0, 0u, 0u, false, false, true,  128.0f, 1.0f};
        default:
            return {0,  0,  0, 0,  0,  0,  0, 0u, 0u, false, false, false, 0.0f,   0.0f};
    }
}

// ============================================================================
// Normative Algebraic Core Step Functions (Zero-LUT, 32-bit Integer Only)
// ============================================================================
ROQ_HD uint32_t ft_word_syav(uint32_t x, int phase) {
    uint32_t r1 = x * kFtSyAvK[phase & 3];
    uint32_t t = r1 & kFtSyAvMask;
    return r1 + t + (t << 4);
}

ROQ_HD uint32_t ft_coarse_q2(uint32_t x, int phase) {
    uint32_t A = x * kFtSplitK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

ROQ_HD uint32_t ft_coarse_q3(uint32_t x, int phase) {
    uint32_t A = x * kFtSplitK0[phase & 3];
    uint32_t B = x * kFtSplitK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

ROQ_HD uint32_t ft_fine_word(const uint32_t* wf, int t, int f_bits) {
    if (f_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        const uint32_t u0 = wf[3 * g + 0];
        const uint32_t u1 = wf[3 * g + 1];
        const uint32_t u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// Fast zero-loop circular MSB-first L-bit window extraction for 256-value tiles (B = 64 * kS = 32 * W_ring, zero pad bits!)
// Extracts bits [(t+1)*kS - L .. (t+1)*kS - 1] mod B, oldest bit MSB, newest bit LSB.
template <int W_RING, int L_BITS, int KS>
ROQ_HD uint32_t ft_extract_window_tpl(const uint32_t* w, int t) {
    constexpr int B = 64 * KS;
    int start = (t + 1) * KS - L_BITS;
    if (start < 0) start += B;
    const int wi = start >> 5;
    const int bo = start & 31;
    const uint32_t w0 = w[wi];
    uint32_t val32;
    if (bo == 0) {
        val32 = w0;
    } else {
        const int wi1 = (wi + 1 == W_RING) ? 0 : (wi + 1);
        const uint32_t w1 = w[wi1];
        val32 = (w0 << bo) | (w1 >> (32 - bo));
    }
    if constexpr (L_BITS == 24) {
        return val32 >> 8;
    } else {
        return val32;
    }
}

// Compile-time specialized step decoder returning 4 packed uint8 weights in a single uint32_t!
template <Codec C>
ROQ_HD uint32_t ft_decode_step_tpl(const uint32_t* w, int t) {
    if constexpr (C == Codec::ROQ_FT15) {
        uint32_t x = ft_extract_window_tpl<12, 32, 6>(w, t);
        return ft_word_syav(x, t);
    } else if constexpr (C == Codec::ROQ_FT175) {
        uint32_t x = ft_extract_window_tpl<14, 32, 7>(w, t);
        return ft_word_syav(x, t);
    } else if constexpr (C == Codec::ROQ_FT20) {
        uint32_t x = ft_extract_window_tpl<16, 32, 8>(w, t);
        return ft_word_syav(x, t);
    } else if constexpr (C == Codec::ROQ_FT25) {
        uint32_t x = ft_extract_window_tpl<20, 32, 10>(w, t);
        return ft_word_syav(x, t);
    } else if constexpr (C == Codec::ROQ_FT30) {
        uint32_t x = ft_extract_window_tpl<24, 32, 12>(w, t);
        return ft_word_syav(x, t);
    } else if constexpr (C == Codec::ROQ_FT35) {
        uint32_t x  = ft_extract_window_tpl<12, 24, 6>(w, t);
        uint32_t cv = ft_coarse_q2(x, t);
        uint32_t fv = ft_fine_word(w + 12, t, 2);
        return cv + (fv << 2); // sc=1, delta=4
    } else if constexpr (C == Codec::ROQ_FT40) {
        uint32_t x  = ft_extract_window_tpl<16, 32, 8>(w, t);
        uint32_t cv = ft_coarse_q3(x, t);
        uint32_t fv = ft_fine_word(w + 16, t, 2);
        return cv + (fv << 2); // sc=1, delta=4
    } else if constexpr (C == Codec::ROQ_FT50) {
        uint32_t x  = ft_extract_window_tpl<16, 32, 8>(w, t);
        uint32_t cv = ft_coarse_q3(x, t);
        uint32_t fv = ft_fine_word(w + 16, t, 3);
        return (cv << 2) + 7u * fv; // sc=4, delta=7
    } else if constexpr (C == Codec::ROQ_FT60) {
        uint32_t x  = ft_extract_window_tpl<16, 32, 8>(w, t);
        uint32_t cv = ft_coarse_q3(x, t);
        uint32_t fv = ft_fine_word(w + 16, t, 4);
        return (cv << 2) + 3u * fv; // sc=4, delta=3
    } else if constexpr (C == Codec::ROQ_PLAIN8) {
        return w[t];
    } else {
        return 0u;
    }
}

// Precomputed loop-invariant per-lane decode plan (hoisted OUTSIDE the K-loop!)
// Eliminates all branches, modulo checks, and phase-table lookups inside the hot inner loop.
struct FtLanePlan {
    int wi0, wi0_n, sh0;      // step0 window: (w[wi0] << sh0) | (w[wi0_n] >> (32-sh0)) (if sh0==0 -> w[wi0])
    int wi1, wi1_n, sh1;      // step1 window
    uint32_t k0_0, k1_0;      // phase multipliers for step0
    uint32_t k0_1, k1_1;      // phase multipliers for step1
    // Split-trellis fine word indices & shifts (for f=2, 3, 4)
    int f_idx0, f_sh0;
    int f_idx1, f_sh1;
    int f_s0, f_s1;           // step & 7 (for f=3)
};

template <Codec C>
ROQ_HD FtLanePlan make_ft_lane_plan(int step0) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    FtLanePlan p{};
    const int step1 = step0 + 1;
    if constexpr (C == Codec::ROQ_PLAIN8) {
        p.wi0 = step0;
        p.wi1 = step1;
        return p;
    }
    constexpr int KS = spec.is_syav ? spec.kS : spec.kS_c;
    constexpr int W_RING = spec.W_c;
    constexpr int L_BITS = spec.L;
    constexpr int B = 64 * KS;

    auto fill_win = [](int t, int& wi, int& wi_n, int& sh) {
        int start = (t + 1) * KS - L_BITS;
        if (start < 0) start += B;
        wi = start >> 5;
        sh = start & 31;
        wi_n = (wi + 1 == W_RING) ? 0 : (wi + 1);
    };
    fill_win(step0, p.wi0, p.wi0_n, p.sh0);
    fill_win(step1, p.wi1, p.wi1_n, p.sh1);

    if constexpr (spec.is_syav) {
        p.k0_0 = kFtSyAvK[step0 & 3];
        p.k0_1 = kFtSyAvK[step1 & 3];
    } else {
        p.k0_0 = kFtSplitK0[step0 & 3];
        p.k1_0 = kFtSplitK1[step0 & 3];
        p.k0_1 = kFtSplitK0[step1 & 3];
        p.k1_1 = kFtSplitK1[step1 & 3];
        if constexpr (spec.f_bits == 2) {
            p.f_idx0 = spec.W_c + (step0 >> 2); p.f_sh0 = 2 * (step0 & 3);
            p.f_idx1 = spec.W_c + (step1 >> 2); p.f_sh1 = 2 * (step1 & 3);
        } else if constexpr (spec.f_bits == 3) {
            p.f_idx0 = spec.W_c + 3 * (step0 >> 3); p.f_s0 = step0 & 7;
            p.f_idx1 = spec.W_c + 3 * (step1 >> 3); p.f_s1 = step1 & 7;
        } else if constexpr (spec.f_bits == 4) {
            p.f_idx0 = spec.W_c + (step0 >> 1); p.f_sh0 = 4 * (step0 & 1);
            p.f_idx1 = spec.W_c + (step1 >> 1); p.f_sh1 = 4 * (step1 & 1);
        }
    }
    return p;
}

ROQ_HD uint32_t ft_align_msb(uint32_t hi, uint32_t lo, int sh) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__GFX12__))
    // Single-cycle RDNA 4 v_alignbit_b32: funnelshift_l(lo, hi, sh) = (hi << sh) | (lo >> (32-sh))!
    return (sh == 0) ? hi : __funnelshift_l(lo, hi, sh);
#else
    return (sh == 0) ? hi : ((hi << sh) | (lo >> (32 - sh)));
#endif
}

template <Codec C>
ROQ_HD void ft_decode_pair_fast(const uint32_t* __restrict__ w, const FtLanePlan& p,
                                uint32_t& q0, uint32_t& q1) {
    if constexpr (C == Codec::ROQ_PLAIN8) {
        q0 = w[p.wi0];
        q1 = w[p.wi1];
        return;
    }
    constexpr FtCodecSpec spec = get_ft_spec(C);
    uint32_t x0 = ft_align_msb(w[p.wi0], w[p.wi0_n], p.sh0);
    uint32_t x1 = ft_align_msb(w[p.wi1], w[p.wi1_n], p.sh1);
    if constexpr (spec.L == 24) {
        x0 >>= 8;
        x1 >>= 8;
    }
    if constexpr (spec.is_syav) {
        uint32_t r0 = x0 * p.k0_0;
        uint32_t t0 = r0 & kFtSyAvMask;
        q0 = r0 + t0 + (t0 << 4);
        uint32_t r1 = x1 * p.k0_1;
        uint32_t t1 = r1 & kFtSyAvMask;
        q1 = r1 + t1 + (t1 << 4);
    } else {
        uint32_t a0 = x0 * p.k0_0;
        uint32_t a1 = x1 * p.k0_1;
        uint32_t c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu);
        uint32_t c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu);
        if constexpr (!spec.is_q2) {
            c0 += (x0 * p.k1_0) & 0x0F0F0F0Fu;
            c1 += (x1 * p.k1_1) & 0x0F0F0F0Fu;
        }
        uint32_t f0, f1;
        if constexpr (spec.f_bits == 2) {
            uint32_t uf = w[p.f_idx0]; // step0 & step1 are an aligned even/odd pair -> SAME word!
            f0 = (uf >> p.f_sh0) & 0x03030303u;
            f1 = (uf >> p.f_sh1) & 0x03030303u;
            q0 = c0 + (f0 << 2);
            q1 = c1 + (f1 << 2);
        } else if constexpr (spec.f_bits == 3) {
            // step0 is always even (0, 2, 4, 6), step1 is always step0 + 1 (1, 3, 5, 7)!
            const uint32_t* wg = w + p.f_idx0;
            if (p.f_s0 == 0) {
                uint32_t u0 = wg[0];
                f0 = u0 & 0x07070707u;
                f1 = (u0 >> 3) & 0x07070707u;
            } else if (p.f_s0 == 2) {
                uint32_t u1 = wg[1];
                f0 = u1 & 0x07070707u;
                f1 = (u1 >> 3) & 0x07070707u;
            } else if (p.f_s0 == 4) {
                uint32_t u2 = wg[2];
                f0 = u2 & 0x07070707u;
                f1 = (u2 >> 3) & 0x07070707u;
            } else {
                uint32_t u0 = wg[0], u1 = wg[1], u2 = wg[2];
                f0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = (c0 << 2) + 7u * f0;
            q1 = (c1 << 2) + 7u * f1;
        } else {
            // f_bits == 4: step0 is always even, step1 is odd -> SAME word!
            uint32_t uf = w[p.f_idx0];
            f0 = uf & 0x0F0F0F0Fu;
            f1 = (uf >> 4) & 0x0F0F0F0Fu;
            q0 = (c0 << 2) + 3u * f0;
            q1 = (c1 << 2) + 3u * f1;
        }
    }
}

#if defined(__HIPCC__)
// Core register-only __shfl decoder given already-loaded tile words tw0 (and tw1 if W > 32)
template <Codec C>
__device__ __forceinline__ void ft_decode_pair_from_regs(uint32_t tw0, uint32_t tw1,
                                                         const FtLanePlan& p,
                                                         uint32_t& q0, uint32_t& q1) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    auto fetch = [&](int idx) -> uint32_t {
        if constexpr (W <= 32) {
            return __shfl(tw0, idx, 32);
        } else {
            uint32_t lo = __shfl(tw0, idx & 31, 32);
            uint32_t hi = __shfl(tw1, idx & 31, 32);
            return (idx & 32) ? hi : lo;
        }
    };

    // Coarse words always lie in [0 .. W_c-1] with W_c <= 24 <= 32 -> always in tw0!
    uint32_t x0 = ft_align_msb(__shfl(tw0, p.wi0, 32), __shfl(tw0, p.wi0_n, 32), p.sh0);
    uint32_t x1 = ft_align_msb(__shfl(tw0, p.wi1, 32), __shfl(tw0, p.wi1_n, 32), p.sh1);
    if constexpr (spec.L == 24) {
        x0 >>= 8;
        x1 >>= 8;
    }
    if constexpr (spec.is_syav) {
        uint32_t r0 = x0 * p.k0_0;
        uint32_t t0 = r0 & kFtSyAvMask;
        q0 = r0 + t0 + (t0 << 4);
        uint32_t r1 = x1 * p.k0_1;
        uint32_t t1 = r1 & kFtSyAvMask;
        q1 = r1 + t1 + (t1 << 4);
    } else {
        uint32_t a0 = x0 * p.k0_0;
        uint32_t a1 = x1 * p.k0_1;
        uint32_t c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu);
        uint32_t c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu);
        if constexpr (!spec.is_q2) {
            c0 += (x0 * p.k1_0) & 0x0F0F0F0Fu;
            c1 += (x1 * p.k1_1) & 0x0F0F0F0Fu;
        }
        uint32_t f0, f1;
        if constexpr (spec.f_bits == 2) {
            uint32_t uf = fetch(p.f_idx0);
            f0 = (uf >> p.f_sh0) & 0x03030303u;
            f1 = (uf >> p.f_sh1) & 0x03030303u;
            q0 = c0 + (f0 << 2);
            q1 = c1 + (f1 << 2);
        } else if constexpr (spec.f_bits == 3) {
            uint32_t u0 = fetch(p.f_idx0 + 0);
            uint32_t u1 = fetch(p.f_idx0 + 1);
            uint32_t u2 = fetch(p.f_idx0 + 2);
            uint32_t u_sel = (p.f_s0 == 0) ? u0 : ((p.f_s0 == 2) ? u1 : u2);
            uint32_t f0_std = u_sel & 0x07070707u;
            uint32_t f1_std = (u_sel >> 3) & 0x07070707u;
            uint32_t f0_6   = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            uint32_t f1_6   = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            bool is6 = (p.f_s0 == 6);
            f0 = is6 ? f0_6 : f0_std;
            f1 = is6 ? f1_6 : f1_std;
            q0 = (c0 << 2) + 7u * f0;
            q1 = (c1 << 2) + 7u * f1;
        } else {
            uint32_t uf = fetch(p.f_idx0);
            f0 = uf & 0x0F0F0F0Fu;
            f1 = (uf >> 4) & 0x0F0F0F0Fu;
            q0 = (c0 << 2) + 3u * f0;
            q1 = (c1 << 2) + 3u * f1;
        }
    }
}

// Ultra-fast Wave32 Coalesced Tile Load + Register-Only __shfl Decode!
template <Codec C>
__device__ __forceinline__ void ft_decode_pair_shfl(const uint32_t* __restrict__ w,
                                                    const FtLanePlan& p,
                                                    int lane,
                                                    uint32_t& q0, uint32_t& q1) {
    if constexpr (C == Codec::ROQ_PLAIN8) {
        q0 = w[p.wi0];
        q1 = w[p.wi1];
        return;
    }
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const uint32_t tw0 = (W >= 32 || lane < W) ? w[lane] : 0u;
    uint32_t tw1 = 0u;
    if constexpr (W > 32) {
        if (lane + 32 < W) tw1 = w[lane + 32];
    }
    ft_decode_pair_from_regs<C>(tw0, tw1, p, q0, q1);
}

// Compile-time zero-branch slice of tile K_IDX (0..3) from a contiguous 4-tile burst buffer raw[]
template <int W, int K_IDX>
__device__ __forceinline__ void ft_slice_tile_from_burst(const uint32_t* raw, int lane,
                                                         uint32_t& tw0, uint32_t& tw1) {
    constexpr int OFF  = K_IDX * W;
    constexpr int SEG0 = OFF >> 5;
    constexpr int REM  = OFF & 31;
    if constexpr (REM == 0) {
        tw0 = raw[SEG0];
    } else {
        constexpr int LOW_CNT = 32 - REM;
        if constexpr (W <= LOW_CNT) {
            tw0 = __shfl(raw[SEG0], (lane + REM) & 31, 32);
        } else {
            uint32_t lo = __shfl(raw[SEG0], (lane + REM) & 31, 32);
            uint32_t hi = __shfl(raw[SEG0 + 1], (lane - LOW_CNT) & 31, 32);
            tw0 = (lane < LOW_CNT) ? lo : hi;
        }
    }
    tw1 = 0u;
    if constexpr (W > 32) {
        constexpr int OFF1  = OFF + 32;
        constexpr int SEG1  = OFF1 >> 5;
        constexpr int REM1  = OFF1 & 31;
        constexpr int NEED1 = W - 32;
        if constexpr (REM1 == 0) {
            tw1 = raw[SEG1];
        } else {
            constexpr int LOW1 = 32 - REM1;
            if constexpr (NEED1 <= LOW1) {
                tw1 = __shfl(raw[SEG1], (lane + REM1) & 31, 32);
            } else {
                uint32_t lo = __shfl(raw[SEG1], (lane + REM1) & 31, 32);
                uint32_t hi = __shfl(raw[SEG1 + 1], (lane - LOW1) & 31, 32);
                tw1 = (lane < LOW1) ? lo : hi;
            }
        }
    }
}

// 4-Tile Pipelined Full-Cache-Line Burst Decode!
// Issues ALL global loads for 4 consecutive tiles (64 K-cols) back-to-back BEFORE any __shfl wait!
// For FT20 (64w=2x128B), FT30 (96w=3x128B), FT40 (128w=4x128B), FT50 (160w=5x128B), FT60 (192w=6x128B):
// ZERO masked-off lanes, 100% full 128B cache-line utilization, 4x memory-level parallelism!
template <Codec C>
__device__ __forceinline__ void ft_decode_4tiles_shfl(const uint32_t* __restrict__ w4,
                                                      const FtLanePlan& p,
                                                      int lane,
                                                      uint32_t q0[4], uint32_t q1[4]) {
    if constexpr (C == Codec::ROQ_PLAIN8) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t* wk = w4 + k * 64;
            q0[k] = wk[p.wi0];
            q1[k] = wk[p.wi1];
        }
        return;
    }
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    constexpr int TOT_W = 4 * W;
    constexpr int N_FULL = TOT_W >> 5;
    constexpr int TAIL_W = TOT_W & 31;
    constexpr int N_LOAD = N_FULL + (TAIL_W > 0 ? 1 : 0);

    uint32_t raw[N_LOAD];
    #pragma unroll
    for (int s = 0; s < N_FULL; ++s) {
        raw[s] = w4[(s << 5) + lane];
    }
    if constexpr (TAIL_W > 0) {
        raw[N_FULL] = (lane < TAIL_W) ? w4[(N_FULL << 5) + lane] : 0u;
    }

    uint32_t tw0, tw1;
    ft_slice_tile_from_burst<W, 0>(raw, lane, tw0, tw1);
    ft_decode_pair_from_regs<C>(tw0, tw1, p, q0[0], q1[0]);
    ft_slice_tile_from_burst<W, 1>(raw, lane, tw0, tw1);
    ft_decode_pair_from_regs<C>(tw0, tw1, p, q0[1], q1[1]);
    ft_slice_tile_from_burst<W, 2>(raw, lane, tw0, tw1);
    ft_decode_pair_from_regs<C>(tw0, tw1, p, q0[2], q1[2]);
    ft_slice_tile_from_burst<W, 3>(raw, lane, tw0, tw1);
    ft_decode_pair_from_regs<C>(tw0, tw1, p, q0[3], q1[3]);
}
#endif

ROQ_HD uint32_t ft_decode_step(const uint32_t* w, int t, Codec c) {
    switch (c) {
        case Codec::ROQ_FT15:   return ft_decode_step_tpl<Codec::ROQ_FT15>(w, t);
        case Codec::ROQ_FT175:  return ft_decode_step_tpl<Codec::ROQ_FT175>(w, t);
        case Codec::ROQ_FT20:   return ft_decode_step_tpl<Codec::ROQ_FT20>(w, t);
        case Codec::ROQ_FT25:   return ft_decode_step_tpl<Codec::ROQ_FT25>(w, t);
        case Codec::ROQ_FT30:   return ft_decode_step_tpl<Codec::ROQ_FT30>(w, t);
        case Codec::ROQ_FT35:   return ft_decode_step_tpl<Codec::ROQ_FT35>(w, t);
        case Codec::ROQ_FT40:   return ft_decode_step_tpl<Codec::ROQ_FT40>(w, t);
        case Codec::ROQ_FT50:   return ft_decode_step_tpl<Codec::ROQ_FT50>(w, t);
        case Codec::ROQ_FT60:   return ft_decode_step_tpl<Codec::ROQ_FT60>(w, t);
        case Codec::ROQ_PLAIN8: return ft_decode_step_tpl<Codec::ROQ_PLAIN8>(w, t);
        default:                return 0u;
    }
}

ROQ_HD void ft_decode_tile(const uint32_t* w, uint8_t q[256], Codec c) {
    for (int t = 0; t < 64; ++t) {
        uint32_t r = ft_decode_step(w, t, c);
        q[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
        q[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        q[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        q[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
    }
}

} // namespace roq
