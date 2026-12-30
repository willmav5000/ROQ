// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "roq/format.h"
#include <cstdint>
#include <cstring>
#include <vector>

namespace roq {

// ============================================================================
// Phase 3: 16-Byte-Aligned SoA Layout for ROQ-L4-NF4, ROQ-L4-INT, and ROQ-FP8M
//
// EXACT SAME BYTE FOOTPRINT as AoS (zero extra VRAM, zero .roq file changes!):
//   [0 .. rs_bytes)                 : float row_scales[N]  (128B-aligned end)
//   [rs_bytes .. ms_offset)         : uint4 q[N * (K / 32 or K / 16)] (100% 16B-aligned!)
//   [ms_offset .. total_bytes)      : uint8_t micro_scales[N * (K / 32)] (4B per 128-block)
//
// Enables 128-bit coalesced uint4 (global_load_dwordx4) loads of 32 4-bit weights
// (= 1 exact micro-scale group!) or 16 FP8 weights per instruction on gfx1201!
// ============================================================================

inline constexpr bool codec_supports_soa(Codec c) {
    return (c == Codec::ROQ_L4_NF4 || c == Codec::ROQ_L4_INT || c == Codec::ROQ_FP8M);
}

inline constexpr size_t soa_q_bytes(size_t rows, size_t cols, Codec c) {
    if (c == Codec::ROQ_L4_NF4 || c == Codec::ROQ_L4_INT) return rows * (cols >> 1);
    if (c == Codec::ROQ_FP8M) return rows * cols;
    return 0;
}

// Repack a single [rows, cols] matrix payload in-place from AoS -> SoA!
inline void repack_matrix_aos_to_soa(uint8_t* payload, size_t rows, size_t cols, Codec c) {
    if (!codec_supports_soa(c) || rows == 0 || cols == 0) return;
    const size_t num_blocks = cols >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(rows, c);
    uint8_t* body = payload + rs_bytes;

    if (c == Codec::ROQ_L4_NF4 || c == Codec::ROQ_L4_INT) {
        const size_t q_bytes  = rows * num_blocks * 64;
        const size_t ms_bytes = rows * num_blocks * 4;
        std::vector<uint8_t> tmp(q_bytes + ms_bytes);
        uint8_t* dst_q  = tmp.data();
        uint8_t* dst_ms = tmp.data() + q_bytes;
        const BlockL4Int* src = reinterpret_cast<const BlockL4Int*>(body);
        for (size_t i = 0; i < rows * num_blocks; ++i) {
            std::memcpy(dst_q  + i * 64, src[i].q, 64);
            std::memcpy(dst_ms + i * 4,  src[i].micro_scales, 4);
        }
        std::memcpy(body, tmp.data(), tmp.size());
    } else if (c == Codec::ROQ_FP8M) {
        const size_t q_bytes  = rows * num_blocks * 128;
        const size_t ms_bytes = rows * num_blocks * 4;
        std::vector<uint8_t> tmp(q_bytes + ms_bytes);
        uint8_t* dst_q  = tmp.data();
        uint8_t* dst_ms = tmp.data() + q_bytes;
        const BlockFP8M* src = reinterpret_cast<const BlockFP8M*>(body);
        for (size_t i = 0; i < rows * num_blocks; ++i) {
            std::memcpy(dst_q  + i * 128, src[i].q, 128);
            std::memcpy(dst_ms + i * 4,   src[i].micro_scales, 4);
        }
        std::memcpy(body, tmp.data(), tmp.size());
    }
}

// Repack a 3D routed-expert blob (either homogeneous ROQ_L4_NF4/INT/FP8M OR EXPERT_MIXED!)
inline void repack_experts_aos_to_soa(uint8_t* payload, size_t num_experts,
                                      size_t rows, size_t cols, Codec codec) {
    if (codec == Codec::EXPERT_MIXED) {
        ExpertSlice* slices = reinterpret_cast<ExpertSlice*>(payload);
        for (size_t e = 0; e < num_experts; ++e) {
            Codec ec = static_cast<Codec>(slices[e].codec);
            if (codec_supports_soa(ec)) {
                repack_matrix_aos_to_soa(payload + slices[e].rel_offset, rows, cols, ec);
            }
        }
    } else if (codec_supports_soa(codec)) {
        const size_t stride = matrix_payload_bytes(rows, cols, codec);
        for (size_t e = 0; e < num_experts; ++e) {
            repack_matrix_aos_to_soa(payload + e * stride, rows, cols, codec);
        }
    }
}

} // namespace roq
