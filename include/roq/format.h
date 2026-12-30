// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace roq {

static constexpr char ROQ_MAGIC[8] = {'R', 'O', 'Q', '1', '\0', '\0', '\0', '\0'};
static constexpr uint32_t ROQ_VERSION = 1;
static constexpr uint64_t ROQ_PAGE_ALIGN = 4096;
static constexpr uint32_t ROQ_BLOCK_ELEMS = 128;   // Exact 4x Wave32 (gfx1201)
static constexpr uint32_t ROQ_MICRO_ELEMS = 32;    // Exact 1x Wave32 microscale group

enum class Tier : uint32_t {
    BF16_REF = 0,
    ULTRA    = 1,   // ~17 GB (~2.35 bpw avg)
    PRO      = 2,   // ~23 GB (~3.25 bpw avg)
    MAX      = 3,   // ~29 GB (~4.15 bpw avg)
};

enum class Codec : uint32_t {
    FP32         = 0,
    BF16         = 1,
    FP16         = 2,
    ROQ_FP8M     = 3,   // 8.25 bpw: 128B FP8 E4M3 + 4B FP8 microscales + per-row FP32 super-scale (WMMA FP8)
    ROQ_L4_INT   = 4,   // 4.25 bpw: FWHT-128 + 64B signed INT4 + 4B FP8 microscales (v_dot8_i32_iu4 / WMMA IU4)
    ROQ_L4_VQ    = 5,   // 4.25 bpw: FWHT-128 + 64B 2D-Spherical-VQ (256 centroids, 1KB LDS) + 4B FP8 microscales
    ROQ_L3       = 6,   // 3.25 bpw: FWHT-128 + 48B 4D-SignMag-VQ (4096 centroids, 2KB LDS) + 4B FP8 microscales
    ROQ_L2       = 7,   // 2.25 bpw: FWHT-128 + 32B 4D-Spherical-VQ (256 centroids, 2KB LDS) + 4B FP8 microscales
    ROQ_NG2      = 8,   // 2.125 bpw: PLE 128-dim row FWHT-128 + 32B 4D-VQ + 2B FP16 scale
    ROQ_NG3      = 9,   // 3.125 bpw: PLE 128-dim row FWHT-128 + 48B 4D-SignMag-VQ + 2B FP16 scale
    ROQ_NG4      = 10,  // 4.125 bpw: PLE 128-dim row FWHT-128 + 64B 2D-VQ + 2B FP16 scale
    EXPERT_MIXED = 11,  // Rank-3 [E, out, in] MoE tensor with per-expert codec table
    ROQ_L4_NF4   = 12,  // 4.25 bpw: FWHT-128 + 64B 16-level Lloyd-Max Gaussian LUT + 4B FP8 microscales
    ROQ_MXFP4    = 13,  // 4.25 bpw: Native OCP MXFP4 (64B packed E2M1 + 4B UE8M0 scales per 128 weights, zero row scales)
    ROQ_NVFP4    = 14,  // 4.50 bpw: Native ModelOpt NVFP4 (64B packed E2M1 + 8B FP8 E4M3 scales per 128 weights + FP32 row scale)
    ROQ_L175     = 15,  // 1.75 bpw: FWHT-128 + 24B packed 6-bit 4D-VQ (64 centroids, 512B LDS) + 4B FP8 microscales
    ROQ_E8S2     = 16,  // 2.00 bpw: FWHT-128 + 32B 8D-SignMag-VQ (256 pos centroids x 256 signs = 65536, 4KB LDS, 16B aligned)
    ROQ_RANS     = 17,  // Variable-rate (0.75-2.50 bpw): FWHT-128 + Dead-Zone ECSQ + 8-stream Wave32 M=256 byte-renorm rANS!
    ROQ_QT10     = 18,  // 1.00 bpw: FWHT-128 + 16B Tail-Biting 10-bit 2D-Gaussian Trellis (V=2, b=2, 1KB LDS, 16B aligned!)
    ROQ_QT125    = 19,  // 1.25 bpw: FWHT-128 + 20B Tail-Biting 10-bit 2D-Gaussian Trellis (V=4, b=5, 1KB LDS)
    ROQ_QT15     = 20,  // 1.50 bpw: FWHT-128 + 24B Tail-Biting 10-bit 2D-Gaussian Trellis (V=2, b=3, 1KB LDS)
    ROQ_QT20     = 21,  // 2.00 bpw: FWHT-128 + 32B Tail-Biting 10-bit 2D-Gaussian Trellis (V=2, b=4, 1KB LDS, 16B aligned!)
    ROQ_T158     = 22,  // 1.75 bpw: FWHT-128 + 26B Base-3 Packed Ternary {-1,0,+1} (5 trits/byte) + 2B FP16 scale (v_dot4_i32_i8!)
    ROQ_QT175    = 23,  // 1.75 bpw: FWHT-128 + 28B Tail-Biting 10-bit 4D-Gaussian Trellis (V=4, b=7, 9.62 dB SQNR)
    ROQ_QT25     = 24,  // 2.50 bpw: FWHT-128 + 40B Tail-Biting 10-bit 2D-Gaussian Trellis (V=2, b=5, 14.12 dB SQNR)
    ROQ_QT30     = 25,  // 3.00 bpw: FWHT-128 + 48B Tail-Biting 10-bit 2D-Gaussian Trellis (V=2, b=6, 16.91 dB SQNR)
    // ROQ v4: AMD RDNA 4 (gfx1201) Zero-LUT Algebraic 16x16-Tile Trellis (direct v_dot4_i32_iu8 & v_wmma_i32_16x16x16_iu8!)
    ROQ_FT15     = 26,  // 1.50 bpw: 2-sided RHT + 16x16 SyAv algebraic trellis (kS=6, W=12 u32/tile, 0 LUTs)
    ROQ_FT175    = 27,  // 1.75 bpw: 2-sided RHT + 16x16 SyAv algebraic trellis (kS=7, W=14 u32/tile, 0 LUTs)
    ROQ_FT20     = 28,  // 2.00 bpw: 2-sided RHT + 16x16 SyAv algebraic trellis (kS=8, W=16 u32/tile, 0 LUTs)
    ROQ_FT25     = 29,  // 2.50 bpw: 2-sided RHT + 16x16 SyAv algebraic trellis (kS=10, W=20 u32/tile, 0 LUTs)
    ROQ_FT30     = 30,  // 3.00 bpw: 2-sided RHT + 16x16 SyAv algebraic trellis (kS=12, W=24 u32/tile, 0 LUTs)
    ROQ_FT35     = 31,  // 3.50 bpw: 2-sided RHT + 16x16 Split-Q2+2f algebraic trellis (W=28 u32/tile, 0 LUTs)
    ROQ_FT40     = 32,  // 4.00 bpw: 2-sided RHT + 16x16 Split-Q3+2f algebraic trellis (W=32 u32/tile, 0 LUTs)
    ROQ_FT50     = 33,  // 5.00 bpw: 2-sided RHT + 16x16 Split-Q3+3f algebraic trellis (W=40 u32/tile, 0 LUTs)
    ROQ_FT60     = 34,  // 6.00 bpw: 2-sided RHT + 16x16 Split-Q3+4f algebraic trellis (W=48 u32/tile, 0 LUTs)
    ROQ_PLAIN8   = 35,  // 8.00 bpw: 2-sided RHT + 16x16 tiled uint8 (q = u - 128, u in 1..255, direct INT8 WMMA)
};

inline constexpr bool is_qt_codec(Codec c) {
    return c == Codec::ROQ_QT10 || c == Codec::ROQ_QT125 || c == Codec::ROQ_QT15 ||
           c == Codec::ROQ_QT175 || c == Codec::ROQ_QT20 || c == Codec::ROQ_QT25 ||
           c == Codec::ROQ_QT30;
}

inline constexpr bool is_ft_codec(Codec c) {
    return c == Codec::ROQ_FT15 || c == Codec::ROQ_FT175 || c == Codec::ROQ_FT20 ||
           c == Codec::ROQ_FT25 || c == Codec::ROQ_FT30  || c == Codec::ROQ_FT35 ||
           c == Codec::ROQ_FT40 || c == Codec::ROQ_FT50  || c == Codec::ROQ_FT60 ||
           c == Codec::ROQ_PLAIN8;
}

inline constexpr size_t ft_tile_words(Codec c) {
    switch (c) {
        case Codec::ROQ_FT15:   return 12;
        case Codec::ROQ_FT175:  return 14;
        case Codec::ROQ_FT20:   return 16;
        case Codec::ROQ_FT25:   return 20;
        case Codec::ROQ_FT30:   return 24;
        case Codec::ROQ_FT35:   return 28;
        case Codec::ROQ_FT40:   return 32;
        case Codec::ROQ_FT50:   return 40;
        case Codec::ROQ_FT60:   return 48;
        case Codec::ROQ_PLAIN8: return 64;
        default:                return 0;
    }
}

inline constexpr size_t ft_tile_bytes(Codec c) {
    return ft_tile_words(c) * sizeof(uint32_t);
}

enum class KVCodec : uint32_t {
    BF16    = 0,
    FP8     = 1,
    ROQ_KV4 = 2,   // FWHT-256 + 2D-VQ K4/V4 (4.25b)
    ROQ_KV3 = 3,   // FWHT-256 + 4D-SignMag-VQ K3 (+1b QJL optional) / V3 (3.125b)
    ROQ_KV2 = 4,   // FWHT-256 + 4D-VQ K2 (+1b QJL) / V2 (2.25b)
};

enum HeaderFlags : uint32_t {
    ROQ_FLAG_GFX1201_SWIZZLED = 1u << 0,
    ROQ_FLAG_HAS_MTP          = 1u << 1,
    ROQ_FLAG_HAS_VISION       = 1u << 2,
    ROQ_FLAG_HAS_PLE_HOT_IDS  = 1u << 3,
    ROQ_FLAG_HAS_CODEBOOKS    = 1u << 4,
    ROQ_FLAG_QT_V2            = 1u << 5,  // 20-iter Viterbi-EM 1024-state ROQ-QT v2 tables + WAVA tail-biting!
    ROQ_FLAG_HAS_AUDIO        = 1u << 6,  // Native audio input encoder (e.g. LFM3-Omni speech encoder)
    ROQ_FLAG_HAS_AUDIO_OUT    = 1u << 7,  // Native speech output (Depth Decoder + LiquidCodec 24kHz)
};

enum TensorFlags : uint32_t {
    TENSOR_FLAG_NONE        = 0,
    TENSOR_FLAG_TP_COL      = 1u << 0,  // Split along dim 0 (out_features) across TP ranks
    TENSOR_FLAG_TP_ROW      = 1u << 1,  // Split along dim 1 (in_features) across TP ranks
    TENSOR_FLAG_HOST_PINNED = 1u << 2,  // Keep in pinned host RAM (e.g., PLE table)
    TENSOR_FLAG_FWHT_IN     = 1u << 3,  // Input columns pre-rotated with FWHT-128 + hadamard_seed
    TENSOR_FLAG_FWHT_OUT    = 1u << 4,  // Output rows pre-rotated with FWHT-128 + ft_out_seed(hadamard_seed)
};

#pragma pack(push, 1)
struct FileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t tier;
    uint32_t flags;
    uint32_t num_tensors;
    uint64_t total_params;
    uint64_t metadata_offset;     // 4096-aligned JSON metadata (config, recipe, hot PLE IDs)
    uint64_t metadata_bytes;
    uint64_t codebooks_offset;    // 4096-aligned universal VQ codebooks (2D-256, 4D-256, 4D-SignMag-256)
    uint64_t codebooks_bytes;
    uint64_t tensor_dir_offset;   // Array of num_tensors TensorEntry structs
    uint64_t tensor_data_offset;  // Start of 4096-aligned tensor payload region
    uint64_t total_file_bytes;
    uint32_t header_crc32c;
    uint8_t  reserved[4096 - 92];
};
static_assert(sizeof(FileHeader) == 4096, "FileHeader must be exactly 4096 bytes");

struct TensorEntry {
    char     name[128];
    uint32_t codec;
    uint32_t ndims;
    uint64_t shape[4];
    uint64_t data_offset;     // Byte offset from start of file (4096-aligned)
    uint64_t data_bytes;
    uint32_t hadamard_seed;   // Seed for Rademacher sign flips D before FWHT-128
    uint32_t flags;
    uint32_t crc32c;
    uint32_t reserved;
};
static_assert(sizeof(TensorEntry) == 200, "TensorEntry size check");

// Header inside an EXPERT_MIXED tensor payload (followed by 256 ExpertSlice structs)
struct ExpertSlice {
    uint32_t codec;           // ROQ_L2, ROQ_L3, ROQ_L4_INT, ROQ_L4_VQ, or ROQ_FP8M
    uint32_t hadamard_seed;
    uint64_t rel_offset;      // Offset relative to tensor data_offset (128-byte aligned)
    uint64_t bytes;
};
static_assert(sizeof(ExpertSlice) == 24, "ExpertSlice size check");
#pragma pack(pop)

// Block payload byte sizes per 128 weights
inline constexpr size_t block_bytes_for_codec(Codec c) {
    switch (c) {
        case Codec::FP32:       return 512;
        case Codec::BF16:       return 256;
        case Codec::FP16:       return 256;
        case Codec::ROQ_FP8M:   return 132; // 128B FP8 E4M3 + 4B FP8 microscales
        case Codec::ROQ_L4_INT: return 68;  // 64B packed INT4 + 4B FP8 microscales
        case Codec::ROQ_L4_NF4: return 68;  // 64B packed NF4 (Lloyd-Max 16) + 4B FP8 microscales
        case Codec::ROQ_MXFP4:  return 68;  // 64B packed OCP E2M1 + 4B UE8M0 microscales
        case Codec::ROQ_NVFP4:  return 72;  // 64B packed FP4 E2M1 + 8B FP8 E4M3 microscales (1 per 16)
        case Codec::ROQ_L4_VQ:  return 68;  // 64B 2D-VQ indices + 4B FP8 microscales
        case Codec::ROQ_L3:     return 52;  // 48B 4D-SignMag-VQ (32x12b) + 4B FP8 microscales
        case Codec::ROQ_L2:     return 36;  // 32B 4D-VQ indices + 4B FP8 microscales
        case Codec::ROQ_L175:   return 28;  // 24B packed 6-bit 4D-VQ (64 centroids) + 4B FP8 microscales
        case Codec::ROQ_E8S2:   return 32;  // 16B 8D pos-VQ idx + 16B sign bits (EXACT 2.00 bpw, 16B aligned!)
        case Codec::ROQ_QT10:   return 16;  // 16B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 1.00 bpw, 16B aligned!)
        case Codec::ROQ_QT125:  return 20;  // 20B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 1.25 bpw)
        case Codec::ROQ_QT15:   return 24;  // 24B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 1.50 bpw)
        case Codec::ROQ_QT175:  return 28;  // 28B tail-biting 10-bit 4D-Gaussian Trellis (EXACT 1.75 bpw)
        case Codec::ROQ_QT20:   return 32;  // 32B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 2.00 bpw, 16B aligned!)
        case Codec::ROQ_QT25:   return 40;  // 40B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 2.50 bpw)
        case Codec::ROQ_QT30:   return 48;  // 48B tail-biting 10-bit 2D-Gaussian Trellis (EXACT 3.00 bpw, 16B aligned!)
        case Codec::ROQ_T158:   return 28;  // 26B base-3 5-trits/byte ternary {-1,0,+1} + 2B FP16 scale (1.75 bpw, 4B aligned!)
        case Codec::ROQ_FT15:   return 24;  // 48B per 16x16 tile (1.50 bpw)
        case Codec::ROQ_FT175:  return 28;  // 56B per 16x16 tile (1.75 bpw)
        case Codec::ROQ_FT20:   return 32;  // 64B per 16x16 tile (2.00 bpw)
        case Codec::ROQ_FT25:   return 40;  // 80B per 16x16 tile (2.50 bpw)
        case Codec::ROQ_FT30:   return 48;  // 96B per 16x16 tile (3.00 bpw)
        case Codec::ROQ_FT35:   return 56;  // 112B per 16x16 tile (3.50 bpw)
        case Codec::ROQ_FT40:   return 64;  // 128B per 16x16 tile (4.00 bpw)
        case Codec::ROQ_FT50:   return 80;  // 160B per 16x16 tile (5.00 bpw)
        case Codec::ROQ_FT60:   return 96;  // 192B per 16x16 tile (6.00 bpw)
        case Codec::ROQ_PLAIN8: return 128; // 256B per 16x16 tile (8.00 bpw)
        case Codec::ROQ_NG2:    return 34;  // 32B 4D-VQ indices + 2B FP16 scale
        case Codec::ROQ_NG3:    return 52;  // 48B 4D-SignMag-VQ + 2B FP16 scale + 2B pad (4B aligned)
        case Codec::ROQ_NG4:    return 66;  // 64B 2D-VQ indices + 2B FP16 scale
        default:                return 0;
    }
}

inline const char* codec_name(Codec c) {
    switch (c) {
        case Codec::FP32:         return "FP32";
        case Codec::BF16:         return "BF16";
        case Codec::FP16:         return "FP16";
        case Codec::ROQ_FP8M:     return "ROQ-FP8M";
        case Codec::ROQ_L4_INT:   return "ROQ-L4-INT";
        case Codec::ROQ_L4_NF4:   return "ROQ-L4-NF4";
        case Codec::ROQ_MXFP4:    return "ROQ-MXFP4";
        case Codec::ROQ_NVFP4:    return "ROQ-NVFP4";
        case Codec::ROQ_L4_VQ:    return "ROQ-L4-VQ";
        case Codec::ROQ_L3:       return "ROQ-L3";
        case Codec::ROQ_L2:       return "ROQ-L2";
        case Codec::ROQ_L175:     return "ROQ-L175";
        case Codec::ROQ_E8S2:     return "ROQ-E8S2";
        case Codec::ROQ_RANS:     return "ROQ-RANS";
        case Codec::ROQ_QT10:     return "ROQ-QT10";
        case Codec::ROQ_QT125:    return "ROQ-QT125";
        case Codec::ROQ_QT15:     return "ROQ-QT15";
        case Codec::ROQ_QT175:    return "ROQ-QT175";
        case Codec::ROQ_QT20:     return "ROQ-QT20";
        case Codec::ROQ_QT25:     return "ROQ-QT25";
        case Codec::ROQ_QT30:     return "ROQ-QT30";
        case Codec::ROQ_T158:     return "ROQ-T158";
        case Codec::ROQ_FT15:     return "ROQ-FT15";
        case Codec::ROQ_FT175:    return "ROQ-FT175";
        case Codec::ROQ_FT20:     return "ROQ-FT20";
        case Codec::ROQ_FT25:     return "ROQ-FT25";
        case Codec::ROQ_FT30:     return "ROQ-FT30";
        case Codec::ROQ_FT35:     return "ROQ-FT35";
        case Codec::ROQ_FT40:     return "ROQ-FT40";
        case Codec::ROQ_FT50:     return "ROQ-FT50";
        case Codec::ROQ_FT60:     return "ROQ-FT60";
        case Codec::ROQ_PLAIN8:   return "ROQ-PLAIN8";
        case Codec::ROQ_NG2:      return "ROQ-NG2";
        case Codec::ROQ_NG3:      return "ROQ-NG3";
        case Codec::ROQ_NG4:      return "ROQ-NG4";
        case Codec::EXPERT_MIXED: return "EXPERT-MIXED";
        default:                  return "UNKNOWN";
    }
}

// Compute total byte size for a quantized 2D matrix [rows, cols]
// Format: [rows * FP32 row_super_scales (128B-aligned)] + [rows * (cols/128) * block_bytes]
inline constexpr size_t align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

inline constexpr size_t row_scales_padded_bytes(size_t rows, Codec c) {
    if (c == Codec::FP32 || c == Codec::BF16 || c == Codec::FP16 ||
        c == Codec::ROQ_MXFP4 || c == Codec::ROQ_T158 ||
        c == Codec::ROQ_NG2 || c == Codec::ROQ_NG3 || c == Codec::ROQ_NG4) {
        return 0;
    }
    return align_up(rows * sizeof(float), 128);
}

inline constexpr size_t matrix_payload_bytes(size_t rows, size_t cols, Codec c) {
    if (c == Codec::FP32) return rows * cols * 4;
    if (c == Codec::BF16 || c == Codec::FP16) return rows * cols * 2;
    if (is_ft_codec(c)) {
        size_t tr = (rows + 15) / 16;
        size_t tc = (cols + 15) / 16;
        return row_scales_padded_bytes(rows, c) + tr * tc * ft_tile_bytes(c);
    }
    size_t blocks_per_row = (cols + ROQ_BLOCK_ELEMS - 1) / ROQ_BLOCK_ELEMS;
    return row_scales_padded_bytes(rows, c) + rows * blocks_per_row * block_bytes_for_codec(c);
}

// Universal Codebook Bundle stored once in .roq header and loaded into 2KB LDS
struct CodebookBundle {
    // 1. 256 x 4D centroids trained on N(0, I_4) for ROQ-L2 / ROQ-NG2 / ROQ-KV2 (2048 bytes in FP16)
    float cb_4d_256[256][4];
    // 2. 256 x 4D positive-orthant magnitude centroids trained on |N(0, I_4)| for ROQ-L3 / ROQ-NG3 / ROQ-KV3
    float cb_4d_pos_256[256][4];
    // 3. 256 x 2D centroids trained on N(0, I_2) for ROQ-L4-VQ / ROQ-NG4 / ROQ-KV4 (1024 bytes in FP16)
    float cb_2d_256[256][2];
    // 4. 16-level optimal scalar Gaussian Lloyd-Max centroids (optional non-uniform 4-bit)
    float cb_1d_16[16];
};

// Deterministic CRC32C utility
uint32_t crc32c(const void* data, size_t len, uint32_t init = 0);

// Generate universal optimal Gaussian VQ codebooks (deterministic seed)
CodebookBundle build_universal_codebooks();
void build_cb4d_64(float out_cb[64][4]);
void build_cb8d_pos_256(float out_cb[256][8]);

// Pre-trained Viterbi-EM 1024-state FP16 tables for ROQ-QT v2/v3 (36 KB total, zero hash ALU!)
extern const uint16_t kQt10V2_fp16[2048];
extern const uint16_t kQt125V2_0_fp16[2048];
extern const uint16_t kQt125V2_1_fp16[2048];
extern const uint16_t kQt15V2_fp16[2048];
extern const uint16_t kQt175V2_0_fp16[2048];
extern const uint16_t kQt175V2_1_fp16[2048];
extern const uint16_t kQt20V2_fp16[2048];
extern const uint16_t kQt25V2_fp16[2048];
extern const uint16_t kQt30V2_fp16[2048];

// Container Reader/Writer
class RoqWriter {
public:
    explicit RoqWriter(const std::string& path, Tier tier, uint32_t flags);
    ~RoqWriter();

    void set_metadata_json(const std::string& json);
    void set_codebooks(const CodebookBundle& cb);
    void add_tensor(const std::string& name, Codec codec,
                    const std::vector<uint64_t>& shape,
                    const void* data, size_t bytes,
                    uint32_t hadamard_seed = 0, uint32_t flags = 0);
    // Streaming tensor writer for multi-GB tensors (e.g., 52 GB Engram tables, MoE layers) with O(1) RAM!
    void begin_streaming_tensor(const std::string& name, Codec codec,
                                const std::vector<uint64_t>& shape,
                                size_t total_bytes,
                                uint32_t hadamard_seed = 0, uint32_t flags = 0);
    void write_streaming_chunk(const void* data, size_t bytes);
    void end_streaming_tensor();
    void finalize();

private:
    std::string path_;
    Tier tier_;
    uint32_t flags_;
    std::string metadata_json_;
    CodebookBundle codebooks_;
    bool has_codebooks_ = false;
    int fd_ = -1;
    uint64_t cur_offset_ = 0;
    std::vector<TensorEntry> entries_;
    std::vector<std::vector<uint8_t>> staged_headers_;
    bool finalized_ = false;
};

class FastFileReader;

class RoqReader {
public:
    explicit RoqReader(const std::string& path);
    ~RoqReader();

    const std::string& path() const { return path_; }
    const FileHeader& header() const { return header_; }
    const std::string& metadata_json() const { return metadata_json_; }
    const CodebookBundle& codebooks() const { return codebooks_; }
    const std::vector<TensorEntry>& tensors() const { return entries_; }
    const TensorEntry* find_tensor(const std::string& name) const;
    const void* tensor_ptr(const TensorEntry& e) const;
    // Fast smart read: cachestat() -> warm parallel mmap copy OR cold io_uring O_DIRECT (zero page-cache bloat!)
    void read_at(uint64_t file_offset, void* dst, size_t bytes, bool evict_cache = false) const;
    void read_tensor(const TensorEntry& e, void* dst, bool evict_cache = false) const;
    void advise_random(const TensorEntry& e) const;
    void advise_dontneed(const TensorEntry& e) const;
    const FastFileReader& fast_io() const { return *fast_io_; }
    size_t file_size() const { return mmap_size_; }
    int  fd() const { return fd_; }

private:
    std::string path_;
    int fd_ = -1;
    void* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
    FileHeader header_{};
    std::string metadata_json_;
    CodebookBundle codebooks_{};
    std::vector<TensorEntry> entries_;
    std::unordered_map<std::string, size_t> name_index_;
    std::unique_ptr<FastFileReader> fast_io_;
};

// In-place patch FP32 row_scales at offset 0 of specified quantized tensors in an existing .roq file
// Updates per-tensor CRC32C and header CRC32C (0 extra bytes, 0 runtime overhead!)
void patch_roq_row_scales(const std::string& path,
                          const std::vector<std::pair<std::string, std::vector<float>>>& patches);

} // namespace roq
