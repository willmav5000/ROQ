// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/media.h"
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"
#pragma GCC diagnostic pop

namespace roq {

namespace {

constexpr int    kMaxImageDim     = 16384;
constexpr size_t kMaxImagePixels  = 128ull * 1024 * 1024;
constexpr size_t kMaxMediaBytes   = 128ull * 1024 * 1024; // 128 MB cap for video/audio/image downloads & files
constexpr double kPi              = 3.14159265358979323846;

inline uint16_t rd_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}
inline uint32_t rd_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint16_t rd_be16(const uint8_t* p) {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | p[1]);
}
inline uint32_t rd_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline void check_image_dims(int w, int h, const char* fmt) {
    if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
        static_cast<size_t>(w) * static_cast<size_t>(h) > kMaxImagePixels) {
        throw std::runtime_error(std::string("Invalid or oversized ") + fmt + " dimensions (" +
                                 std::to_string(w) + "x" + std::to_string(h) + ")");
    }
}

void* dlopen_any(std::initializer_list<const char*> names, int extra_flags = RTLD_LOCAL) {
    for (const char* n : names) {
        if (void* h = ::dlopen(n, RTLD_LAZY | extra_flags)) return h;
    }
    return nullptr;
}

// Pure-RAM seekable Linux memfd so GStreamer decodebin/qtdemux/matroskademux work on ANY container (even moov-at-end MP4!)
struct MemFdGuard {
    int fd = -1;
    std::string proc_path;

    explicit MemFdGuard(const uint8_t* data, size_t len) {
        fd = ::memfd_create("roq_media", MFD_CLOEXEC);
        if (fd < 0) throw std::runtime_error("memfd_create failed");
        size_t written = 0;
        while (written < len) {
            ssize_t n = ::write(fd, data + written, std::min<size_t>(len - written, 4ull * 1024 * 1024));
            if (n <= 0) {
                ::close(fd);
                fd = -1;
                throw std::runtime_error("Failed writing media bytes to memfd");
            }
            written += static_cast<size_t>(n);
        }
        ::lseek(fd, 0, SEEK_SET);
        proc_path = "/proc/self/fd/" + std::to_string(fd);
    }
    ~MemFdGuard() {
        if (fd >= 0) ::close(fd);
    }
    MemFdGuard(const MemFdGuard&) = delete;
    MemFdGuard& operator=(const MemFdGuard&) = delete;
};

// Composite RGBA onto opaque white (matches PIL / Qwen-VL preprocessing)
RgbImage composite_rgba_to_rgb(const uint8_t* rgba, int w, int h, int row_stride_bytes) {
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t* src = rgba + static_cast<size_t>(y) * row_stride_bytes;
        uint8_t* dst = img.rgb.data() + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            int a = src[x * 4 + 3];
            if (a == 255) {
                dst[x * 3 + 0] = src[x * 4 + 0];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 2];
            } else if (a == 0) {
                dst[x * 3 + 0] = 255;
                dst[x * 3 + 1] = 255;
                dst[x * 3 + 2] = 255;
            } else {
                int inv_a = 255 - a;
                dst[x * 3 + 0] = static_cast<uint8_t>((src[x * 4 + 0] * a + 255 * inv_a + 127) / 255);
                dst[x * 3 + 1] = static_cast<uint8_t>((src[x * 4 + 1] * a + 255 * inv_a + 127) / 255);
                dst[x * 3 + 2] = static_cast<uint8_t>((src[x * 4 + 2] * a + 255 * inv_a + 127) / 255);
            }
        }
    }
    return img;
}

// ============================================================================
// JPEG EXIF Orientation Parser & Exact Pixel Transform (Orientations 1..8)
// ============================================================================
int parse_jpeg_exif_orientation(const uint8_t* data, size_t len) {
    if (len < 12 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t pos = 2;
    while (pos + 4 <= len) {
        if (data[pos] != 0xFF) break;
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) break;
        uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) break; // EOI or SOS
        if (pos + 2 > len) break;
        uint16_t seg_len = rd_be16(data + pos);
        if (seg_len < 2 || pos + seg_len > len) break;
        if (marker == 0xE1 && seg_len >= 16 && std::memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t* tiff = data + pos + 8;
            size_t tlen = seg_len - 8;
            if (tlen < 8) break;
            bool le = (tiff[0] == 'I' && tiff[1] == 'I');
            bool be = (tiff[0] == 'M' && tiff[1] == 'M');
            if (!le && !be) break;
            auto r16 = [&](size_t o) { return le ? rd_le16(tiff + o) : rd_be16(tiff + o); };
            auto r32 = [&](size_t o) { return le ? rd_le32(tiff + o) : rd_be32(tiff + o); };
            uint32_t ifd0 = r32(4);
            if (ifd0 + 2 > tlen) break;
            uint16_t n_ent = r16(ifd0);
            for (uint16_t i = 0; i < n_ent; ++i) {
                size_t e = static_cast<size_t>(ifd0) + 2 + static_cast<size_t>(i) * 12;
                if (e + 12 > tlen) break;
                if (r16(e) == 0x0112 && r16(e + 2) == 3 && r32(e + 4) == 1) {
                    int orient = static_cast<int>(r16(e + 8));
                    return (orient >= 1 && orient <= 8) ? orient : 1;
                }
            }
            break;
        }
        pos += seg_len;
    }
    return 1;
}

RgbImage apply_exif_orientation(const RgbImage& src, int orient) {
    if (orient <= 1 || orient > 8) return src;
    const int sw = src.width, sh = src.height;
    const bool swap_wh = (orient >= 5);
    RgbImage dst;
    dst.width  = swap_wh ? sh : sw;
    dst.height = swap_wh ? sw : sh;
    dst.rgb.resize(src.rgb.size());
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            int dx = x, dy = y;
            switch (orient) {
                case 2: dx = sw - 1 - x; dy = y;          break;
                case 3: dx = sw - 1 - x; dy = sh - 1 - y; break;
                case 4: dx = x;          dy = sh - 1 - y; break;
                case 5: dx = y;          dy = x;          break;
                case 6: dx = sh - 1 - y; dy = x;          break;
                case 7: dx = sh - 1 - y; dy = sw - 1 - x; break;
                case 8: dx = y;          dy = sw - 1 - x; break;
                default: break;
            }
            const uint8_t* sp = src.rgb.data() + (static_cast<size_t>(y) * sw + x) * 3;
            uint8_t* dp       = dst.rgb.data() + (static_cast<size_t>(dy) * dst.width + dx) * 3;
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
    return dst;
}

// ============================================================================
// Runtime dlopen WebP Decoder (lossy VP8, lossless VP8L, VP8X + alpha)
// ============================================================================
bool is_webp_magic(const uint8_t* data, size_t len) {
    return len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

RgbImage decode_webp(const uint8_t* data, size_t len) {
    using WebPDecodeRGBAFn = uint8_t*(*)(const uint8_t*, size_t, int*, int*);
    using WebPFreeFn       = void(*)(void*);

    static std::once_flag once;
    static WebPDecodeRGBAFn fn_decode_rgba = nullptr;
    static WebPFreeFn fn_free = nullptr;
    std::call_once(once, []() {
        if (void* h = dlopen_any({"libwebp.so.7", "libwebp.so.6", "libwebp.so"})) {
            fn_decode_rgba = reinterpret_cast<WebPDecodeRGBAFn>(::dlsym(h, "WebPDecodeRGBA"));
            fn_free        = reinterpret_cast<WebPFreeFn>(::dlsym(h, "WebPFree"));
        }
    });
    if (!fn_decode_rgba || !fn_free) {
        throw std::runtime_error("WebP image received but libwebp runtime library is not installed");
    }
    int w = 0, h = 0;
    uint8_t* rgba = fn_decode_rgba(data, len, &w, &h);
    if (!rgba) throw std::runtime_error("Failed to decode WebP image");
    try {
        check_image_dims(w, h, "WebP");
        RgbImage img = composite_rgba_to_rgb(rgba, w, h, w * 4);
        fn_free(rgba);
        return img;
    } catch (...) {
        fn_free(rgba);
        throw;
    }
}

// ============================================================================
// Runtime dlopen HEIF / HEIC / AVIF Decoder (libheif 1.x opaque C ABI)
// ============================================================================
bool is_heif_or_avif_magic(const uint8_t* data, size_t len) {
    if (len < 12 || std::memcmp(data + 4, "ftyp", 4) != 0) return false;
    static const char* const kBrands[] = {
        "heic", "heix", "hevc", "hevx", "heim", "heis", "hevm", "hevs",
        "mif1", "msf1", "avif", "avis"
    };
    size_t box_size = rd_be32(data);
    size_t scan_end = std::min(len, std::max<size_t>(12, std::min<size_t>(box_size, 64)));
    for (size_t off = 8; off + 4 <= scan_end; off += 4) {
        if (off == 12) continue;
        for (const char* b : kBrands) {
            if (std::memcmp(data + off, b, 4) == 0) return true;
        }
    }
    return false;
}

RgbImage decode_heif_avif(const uint8_t* data, size_t len) {
    struct HeifError { int code; int subcode; const char* message; };
    using CtxAllocFn  = void*(*)();
    using CtxFreeFn   = void(*)(void*);
    using ReadMemFn   = HeifError(*)(void*, const void*, size_t, const void*);
    using GetPrimFn   = HeifError(*)(void*, void**);
    using HandleRelFn = void(*)(const void*);
    using HasAlphaFn  = int(*)(const void*);
    using DecodeFn    = HeifError(*)(const void*, void**, int, int, const void*);
    using ImgRelFn    = void(*)(const void*);
    using ImgDimFn    = int(*)(const void*, int);
    using GetPlaneFn  = const uint8_t*(*)(const void*, int, int*);

    static std::once_flag once;
    static CtxAllocFn  fn_alloc = nullptr;
    static CtxFreeFn   fn_free = nullptr;
    static ReadMemFn   fn_read = nullptr;
    static GetPrimFn   fn_prim = nullptr;
    static HandleRelFn fn_hrel = nullptr;
    static HasAlphaFn  fn_alpha = nullptr;
    static DecodeFn    fn_dec = nullptr;
    static ImgRelFn    fn_irel = nullptr;
    static ImgDimFn    fn_w = nullptr;
    static ImgDimFn    fn_h = nullptr;
    static GetPlaneFn  fn_plane = nullptr;

    std::call_once(once, []() {
        if (void* h = dlopen_any({"libheif.so.1", "libheif.so"})) {
            fn_alloc = reinterpret_cast<CtxAllocFn>(::dlsym(h, "heif_context_alloc"));
            fn_free  = reinterpret_cast<CtxFreeFn>(::dlsym(h, "heif_context_free"));
            fn_read  = reinterpret_cast<ReadMemFn>(::dlsym(h, "heif_context_read_from_memory_without_copy"));
            fn_prim  = reinterpret_cast<GetPrimFn>(::dlsym(h, "heif_context_get_primary_image_handle"));
            fn_hrel  = reinterpret_cast<HandleRelFn>(::dlsym(h, "heif_image_handle_release"));
            fn_alpha = reinterpret_cast<HasAlphaFn>(::dlsym(h, "heif_image_handle_has_alpha_channel"));
            fn_dec   = reinterpret_cast<DecodeFn>(::dlsym(h, "heif_decode_image"));
            fn_irel  = reinterpret_cast<ImgRelFn>(::dlsym(h, "heif_image_release"));
            fn_w     = reinterpret_cast<ImgDimFn>(::dlsym(h, "heif_image_get_width"));
            fn_h     = reinterpret_cast<ImgDimFn>(::dlsym(h, "heif_image_get_height"));
            fn_plane = reinterpret_cast<GetPlaneFn>(::dlsym(h, "heif_image_get_plane_readonly"));
        }
    });

    if (!fn_alloc || !fn_free || !fn_read || !fn_prim || !fn_hrel || !fn_dec || !fn_irel || !fn_w || !fn_h || !fn_plane) {
        throw std::runtime_error("HEIF/HEIC/AVIF image received but libheif runtime library is not installed");
    }

    void* ctx = fn_alloc();
    if (!ctx) throw std::runtime_error("libheif failed to allocate context");
    void* handle = nullptr;
    void* himg = nullptr;
    auto cleanup = [&]() {
        if (himg) fn_irel(himg);
        if (handle) fn_hrel(handle);
        if (ctx) fn_free(ctx);
    };

    try {
        HeifError err = fn_read(ctx, data, len, nullptr);
        if (err.code != 0) throw std::runtime_error(std::string("HEIF/AVIF read failed: ") + (err.message ? err.message : "unknown"));
        err = fn_prim(ctx, &handle);
        if (err.code != 0 || !handle) throw std::runtime_error(std::string("HEIF/AVIF primary image failed: ") + (err.message ? err.message : "unknown"));
        bool has_alpha = fn_alpha ? (fn_alpha(handle) != 0) : false;
        constexpr int kColorspaceRGB = 1, kChromaRGB = 10, kChromaRGBA = 11, kChannelInterleaved = 10;
        err = fn_dec(handle, &himg, kColorspaceRGB, has_alpha ? kChromaRGBA : kChromaRGB, nullptr);
        if (err.code != 0 || !himg) throw std::runtime_error(std::string("HEIF/AVIF decode failed: ") + (err.message ? err.message : "unknown"));
        int w = fn_w(himg, kChannelInterleaved);
        int h = fn_h(himg, kChannelInterleaved);
        check_image_dims(w, h, "HEIF/AVIF");
        int stride = 0;
        const uint8_t* plane = fn_plane(himg, kChannelInterleaved, &stride);
        if (!plane || stride < w * (has_alpha ? 4 : 3)) throw std::runtime_error("HEIF/AVIF returned invalid plane");
        RgbImage out;
        if (has_alpha) {
            out = composite_rgba_to_rgb(plane, w, h, stride);
        } else {
            out.width = w;
            out.height = h;
            out.rgb.resize(static_cast<size_t>(w) * h * 3);
            for (int y = 0; y < h; ++y) {
                std::memcpy(out.rgb.data() + static_cast<size_t>(y) * w * 3,
                            plane + static_cast<size_t>(y) * stride,
                            static_cast<size_t>(w) * 3);
            }
        }
        cleanup();
        return out;
    } catch (...) {
        cleanup();
        throw;
    }
}

// ============================================================================
// Runtime dlopen TIFF Decoder (libtiff 4.x in-memory TIFFClientOpen)
// ============================================================================
bool is_tiff_magic(const uint8_t* data, size_t len) {
    if (len < 4) return false;
    bool le = (data[0] == 'I' && data[1] == 'I' && (data[2] == 42 || data[2] == 43) && data[3] == 0);
    bool be = (data[0] == 'M' && data[1] == 'M' && data[2] == 0 && (data[3] == 42 || data[3] == 43));
    return le || be;
}

struct TiffMemStream { const uint8_t* data; size_t size; size_t pos; };
int64_t tiff_mem_read(void* h, void* buf, int64_t sz) {
    auto* m = static_cast<TiffMemStream*>(h);
    if (sz <= 0 || m->pos >= m->size) return 0;
    size_t avail = std::min<size_t>(static_cast<size_t>(sz), m->size - m->pos);
    std::memcpy(buf, m->data + m->pos, avail);
    m->pos += avail;
    return static_cast<int64_t>(avail);
}
int64_t tiff_mem_write(void*, void*, int64_t) { return -1; }
uint64_t tiff_mem_seek(void* h, uint64_t off, int whence) {
    auto* m = static_cast<TiffMemStream*>(h);
    int64_t next = 0;
    if (whence == SEEK_SET) next = static_cast<int64_t>(off);
    else if (whence == SEEK_CUR) next = static_cast<int64_t>(m->pos) + static_cast<int64_t>(off);
    else if (whence == SEEK_END) next = static_cast<int64_t>(m->size) + static_cast<int64_t>(off);
    else return static_cast<uint64_t>(-1);
    if (next < 0) return static_cast<uint64_t>(-1);
    m->pos = std::min<size_t>(static_cast<size_t>(next), m->size);
    return static_cast<uint64_t>(m->pos);
}
int tiff_mem_close(void*) { return 0; }
uint64_t tiff_mem_size(void* h) { return static_cast<TiffMemStream*>(h)->size; }
int tiff_mem_map(void*, void**, uint64_t*) { return 0; }
void tiff_mem_unmap(void*, void*, uint64_t) {}

RgbImage decode_tiff(const uint8_t* data, size_t len) {
    using ReadFn  = int64_t(*)(void*, void*, int64_t);
    using WriteFn = int64_t(*)(void*, void*, int64_t);
    using SeekFn  = uint64_t(*)(void*, uint64_t, int);
    using CloseFn = int(*)(void*);
    using SizeFn  = uint64_t(*)(void*);
    using MapFn   = int(*)(void*, void**, uint64_t*);
    using UnmapFn = void(*)(void*, void*, uint64_t);
    using OpenFn  = void*(*)(const char*, const char*, void*, ReadFn, WriteFn, SeekFn, CloseFn, SizeFn, MapFn, UnmapFn);
    using FieldFn = int(*)(void*, uint32_t, ...);
    using RgbaFn  = int(*)(void*, uint32_t, uint32_t, uint32_t*, int, int);
    using TCloseFn = void(*)(void*);
    using WarnFn   = void*(*)(void*);

    static std::once_flag once;
    static OpenFn fn_open = nullptr;
    static FieldFn fn_field = nullptr;
    static RgbaFn fn_rgba = nullptr;
    static TCloseFn fn_close = nullptr;

    std::call_once(once, []() {
        if (void* h = dlopen_any({"libtiff.so.6", "libtiff.so.5", "libtiff.so"})) {
            fn_open  = reinterpret_cast<OpenFn>(::dlsym(h, "TIFFClientOpen"));
            fn_field = reinterpret_cast<FieldFn>(::dlsym(h, "TIFFGetField"));
            fn_rgba  = reinterpret_cast<RgbaFn>(::dlsym(h, "TIFFReadRGBAImageOriented"));
            fn_close = reinterpret_cast<TCloseFn>(::dlsym(h, "TIFFClose"));
            if (auto fn_w = reinterpret_cast<WarnFn>(::dlsym(h, "TIFFSetWarningHandler"))) fn_w(nullptr);
            if (auto fn_e = reinterpret_cast<WarnFn>(::dlsym(h, "TIFFSetErrorHandler"))) fn_e(nullptr);
        }
    });

    if (!fn_open || !fn_field || !fn_rgba || !fn_close) {
        throw std::runtime_error("TIFF image received but libtiff runtime library is not installed");
    }

    TiffMemStream ms{data, len, 0};
    void* tif = fn_open("memory", "rm", &ms, tiff_mem_read, tiff_mem_write, tiff_mem_seek,
                        tiff_mem_close, tiff_mem_size, tiff_mem_map, tiff_mem_unmap);
    if (!tif) throw std::runtime_error("Failed to open TIFF stream");
    try {
        uint32_t w = 0, h = 0;
        if (!fn_field(tif, 256u, &w) || !fn_field(tif, 257u, &h)) {
            throw std::runtime_error("Failed to read TIFF dimensions");
        }
        check_image_dims(static_cast<int>(w), static_cast<int>(h), "TIFF");
        std::vector<uint32_t> raster(static_cast<size_t>(w) * h);
        if (!fn_rgba(tif, w, h, raster.data(), 1 /*ORIENTATION_TOPLEFT*/, 0)) {
            throw std::runtime_error("Failed to decode TIFF raster");
        }
        fn_close(tif);
        tif = nullptr;
        return composite_rgba_to_rgb(reinterpret_cast<const uint8_t*>(raster.data()),
                                     static_cast<int>(w), static_cast<int>(h), static_cast<int>(w) * 4);
    } catch (...) {
        if (tif) fn_close(tif);
        throw;
    }
}

// ============================================================================
// Runtime dlopen GStreamer 1.0 (Universal Video, Audio & Fallback Image Transcode)
// 100% opaque C handles, zero build-time -dev packages, zero struct offset fragility!
// ============================================================================
struct GstMapInfoABI {
    void*    memory;
    int      flags;
    int      _pad0;
    uint8_t* data;
    size_t   size;
    size_t   maxsize;
    void*    user_data[4];
    void*    _gst_reserved[4];
};

struct GstApi {
    using InitCheckFn  = int(*)(int*, char***, void**);
    using ParseFn      = void*(*)(const char*, void**);
    using GetByNameFn  = void*(*)(void*, const char*);
    using SetStateFn   = int(*)(void*, int);
    using GetStateFn   = int(*)(void*, int*, int*, uint64_t);
    using QueryDurFn   = int(*)(void*, int, int64_t*);
    using PullSampleFn = void*(*)(void*, uint64_t);
    using IsEosFn      = int(*)(void*);
    using SampleBufFn  = void*(*)(void*);
    using SampleCapsFn = void*(*)(void*);
    using CapsStructFn = void*(*)(void*, unsigned int);
    using StructIntFn  = int(*)(void*, const char*, int*);
    using StructFracFn = int(*)(void*, const char*, int*, int*);
    using BufMapFn     = int(*)(void*, GstMapInfoABI*, int);
    using BufUnmapFn   = void(*)(void*, GstMapInfoABI*);
    using MiniUnrefFn  = void(*)(void*);
    using ObjUnrefFn   = void(*)(void*);

    bool         ready = false;
    InitCheckFn  init_check = nullptr;
    ParseFn      parse_launch = nullptr;
    GetByNameFn  bin_get_by_name = nullptr;
    SetStateFn   set_state = nullptr;
    GetStateFn   get_state = nullptr;
    QueryDurFn   query_duration = nullptr;
    PullSampleFn try_pull_sample = nullptr;
    IsEosFn      is_eos = nullptr;
    SampleBufFn  sample_get_buffer = nullptr;
    SampleCapsFn sample_get_caps = nullptr;
    CapsStructFn caps_get_structure = nullptr;
    StructIntFn  structure_get_int = nullptr;
    StructFracFn structure_get_fraction = nullptr;
    BufMapFn     buffer_map = nullptr;
    BufUnmapFn   buffer_unmap = nullptr;
    MiniUnrefFn  mini_object_unref = nullptr;
    ObjUnrefFn   object_unref = nullptr;

    static const GstApi& instance() {
        static GstApi api;
        static std::once_flag once;
        std::call_once(once, []() {
            void* hgst = dlopen_any({"libgstreamer-1.0.so.0", "libgstreamer-1.0.so"}, RTLD_GLOBAL);
            void* happ = dlopen_any({"libgstapp-1.0.so.0", "libgstapp-1.0.so"}, RTLD_GLOBAL);
            if (!hgst || !happ) return;
            api.init_check             = reinterpret_cast<InitCheckFn>(::dlsym(hgst, "gst_init_check"));
            api.parse_launch           = reinterpret_cast<ParseFn>(::dlsym(hgst, "gst_parse_launch"));
            api.bin_get_by_name        = reinterpret_cast<GetByNameFn>(::dlsym(hgst, "gst_bin_get_by_name"));
            api.set_state              = reinterpret_cast<SetStateFn>(::dlsym(hgst, "gst_element_set_state"));
            api.get_state              = reinterpret_cast<GetStateFn>(::dlsym(hgst, "gst_element_get_state"));
            api.query_duration         = reinterpret_cast<QueryDurFn>(::dlsym(hgst, "gst_element_query_duration"));
            api.sample_get_buffer      = reinterpret_cast<SampleBufFn>(::dlsym(hgst, "gst_sample_get_buffer"));
            api.sample_get_caps        = reinterpret_cast<SampleCapsFn>(::dlsym(hgst, "gst_sample_get_caps"));
            api.caps_get_structure     = reinterpret_cast<CapsStructFn>(::dlsym(hgst, "gst_caps_get_structure"));
            api.structure_get_int      = reinterpret_cast<StructIntFn>(::dlsym(hgst, "gst_structure_get_int"));
            api.structure_get_fraction = reinterpret_cast<StructFracFn>(::dlsym(hgst, "gst_structure_get_fraction"));
            api.buffer_map             = reinterpret_cast<BufMapFn>(::dlsym(hgst, "gst_buffer_map"));
            api.buffer_unmap           = reinterpret_cast<BufUnmapFn>(::dlsym(hgst, "gst_buffer_unmap"));
            api.mini_object_unref      = reinterpret_cast<MiniUnrefFn>(::dlsym(hgst, "gst_mini_object_unref"));
            api.object_unref           = reinterpret_cast<ObjUnrefFn>(::dlsym(hgst, "gst_object_unref"));
            api.try_pull_sample        = reinterpret_cast<PullSampleFn>(::dlsym(happ, "gst_app_sink_try_pull_sample"));
            api.is_eos                 = reinterpret_cast<IsEosFn>(::dlsym(happ, "gst_app_sink_is_eos"));

            if (api.init_check && api.parse_launch && api.bin_get_by_name && api.set_state &&
                api.try_pull_sample && api.is_eos && api.sample_get_buffer && api.sample_get_caps &&
                api.caps_get_structure && api.structure_get_int && api.buffer_map && api.buffer_unmap &&
                api.mini_object_unref && api.object_unref) {
                if (api.init_check(nullptr, nullptr, nullptr) != 0) {
                    api.ready = true;
                }
            }
        });
        return api;
    }
};

RgbImage extract_gst_rgb_frame(const GstApi& gst, void* sample, double* out_fps = nullptr) {
    void* caps = gst.sample_get_caps(sample);
    if (!caps) throw std::runtime_error("GStreamer video sample missing caps");
    void* st = gst.caps_get_structure(caps, 0);
    if (!st) throw std::runtime_error("GStreamer video sample missing caps structure");
    int w = 0, h = 0;
    if (!gst.structure_get_int(st, "width", &w) || !gst.structure_get_int(st, "height", &h)) {
        throw std::runtime_error("GStreamer video sample missing width/height");
    }
    check_image_dims(w, h, "video frame");
    if (out_fps && gst.structure_get_fraction) {
        int num = 0, den = 1;
        if (gst.structure_get_fraction(st, "framerate", &num, &den) && num > 0 && den > 0) {
            *out_fps = static_cast<double>(num) / static_cast<double>(den);
        }
    }
    void* buf = gst.sample_get_buffer(sample);
    if (!buf) throw std::runtime_error("GStreamer video sample missing buffer");
    GstMapInfoABI mi{};
    if (!gst.buffer_map(buf, &mi, 1 /*GST_MAP_READ*/)) {
        throw std::runtime_error("GStreamer failed to map video buffer");
    }
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3);
    // GStreamer video/x-raw,format=RGB pads rows to 4-byte alignment
    size_t packed_stride = static_cast<size_t>(w) * 3;
    size_t aligned_stride = (packed_stride + 3) & ~size_t(3);
    size_t src_stride = (mi.size >= aligned_stride * static_cast<size_t>(h)) ? aligned_stride : packed_stride;
    if (mi.size < src_stride * static_cast<size_t>(h)) {
        gst.buffer_unmap(buf, &mi);
        throw std::runtime_error("GStreamer video buffer truncated");
    }
    for (int y = 0; y < h; ++y) {
        std::memcpy(img.rgb.data() + static_cast<size_t>(y) * packed_stride,
                    mi.data + static_cast<size_t>(y) * src_stride,
                    packed_stride);
    }
    gst.buffer_unmap(buf, &mi);
    return img;
}

bool decode_image_gstreamer(const uint8_t* data, size_t len, RgbImage& out) {
    const auto& gst = GstApi::instance();
    if (!gst.ready) return false;
    MemFdGuard mfd(data, len);
    std::string desc = "filesrc location=" + mfd.proc_path +
                       " ! decodebin ! videoconvert ! video/x-raw,format=RGB ! appsink name=sink sync=false max-buffers=1";
    void* pipe = gst.parse_launch(desc.c_str(), nullptr);
    if (!pipe) return false;
    void* sink = gst.bin_get_by_name(pipe, "sink");
    if (!sink) { gst.object_unref(pipe); return false; }

    bool ok = false;
    gst.set_state(pipe, 4 /*GST_STATE_PLAYING*/);
    void* sample = gst.try_pull_sample(sink, 5000000000ull /*5s*/);
    if (sample) {
        try {
            out = extract_gst_rgb_frame(gst, sample);
            ok = true;
        } catch (...) {
            ok = false;
        }
        gst.mini_object_unref(sample);
    }
    gst.set_state(pipe, 1 /*GST_STATE_NULL*/);
    gst.object_unref(sink);
    gst.object_unref(pipe);
    return ok;
}

bool decode_audio_gstreamer(const uint8_t* data, size_t len, const AudioSpec& spec, AudioClip& out) {
    const auto& gst = GstApi::instance();
    if (!gst.ready) return false;
    MemFdGuard mfd(data, len);
    int rate = std::max(1000, spec.target_sample_rate);
    int ch   = std::max(1, spec.target_channels);
    std::string desc = "filesrc location=" + mfd.proc_path +
                       " ! decodebin ! audioconvert ! audioresample ! audio/x-raw,format=F32LE,channels=" +
                       std::to_string(ch) + ",rate=" + std::to_string(rate) +
                       " ! appsink name=sink sync=false max-buffers=16";
    void* pipe = gst.parse_launch(desc.c_str(), nullptr);
    if (!pipe) return false;
    void* sink = gst.bin_get_by_name(pipe, "sink");
    if (!sink) { gst.object_unref(pipe); return false; }

    const size_t max_samples = (spec.max_duration_sec > 0.0)
        ? static_cast<size_t>(std::ceil(spec.max_duration_sec * rate)) * static_cast<size_t>(ch)
        : (static_cast<size_t>(rate) * static_cast<size_t>(ch) * 600);

    out = AudioClip{};
    out.sample_rate = rate;
    out.channels = ch;

    gst.set_state(pipe, 4 /*GST_STATE_PLAYING*/);
    while (out.pcm.size() < max_samples) {
        void* sample = gst.try_pull_sample(sink, 5000000000ull /*5s*/);
        if (!sample) break;
        void* buf = gst.sample_get_buffer(sample);
        if (buf) {
            GstMapInfoABI mi{};
            if (gst.buffer_map(buf, &mi, 1 /*GST_MAP_READ*/)) {
                size_t n_f = mi.size / sizeof(float);
                size_t take = std::min(n_f, max_samples - out.pcm.size());
                const float* fp = reinterpret_cast<const float*>(mi.data);
                size_t old_sz = out.pcm.size();
                out.pcm.resize(old_sz + take);
                for (size_t i = 0; i < take; ++i) {
                    float v = fp[i];
                    out.pcm[old_sz + i] = std::isfinite(v) ? std::max(-1.0f, std::min(1.0f, v)) : 0.0f;
                }
                gst.buffer_unmap(buf, &mi);
            }
        }
        gst.mini_object_unref(sample);
    }
    gst.set_state(pipe, 1 /*GST_STATE_NULL*/);
    gst.object_unref(sink);
    gst.object_unref(pipe);

    if (out.pcm.empty()) return false;
    out.duration_sec = static_cast<double>(out.pcm.size() / static_cast<size_t>(ch)) / static_cast<double>(rate);
    return true;
}

bool decode_video_gstreamer(const uint8_t* data, size_t len, const VideoSpec& spec, VideoClip& out) {
    const auto& gst = GstApi::instance();
    if (!gst.ready) return false;
    MemFdGuard mfd(data, len);
    std::string desc = "filesrc location=" + mfd.proc_path +
                       " ! decodebin ! videoconvert ! video/x-raw,format=RGB ! appsink name=sink sync=false max-buffers=4";
    void* pipe = gst.parse_launch(desc.c_str(), nullptr);
    if (!pipe) return false;
    void* sink = gst.bin_get_by_name(pipe, "sink");
    if (!sink) { gst.object_unref(pipe); return false; }

    const int max_frames = std::max(1, spec.max_frames);
    const double target_fps = std::max(0.05, spec.target_fps);
    const double max_dur = std::max(1.0, spec.max_duration_sec);

    out = VideoClip{};
    double fps = 0.0;
    double step_sec = 1.0 / target_fps;
    double next_keep_t = 0.0;
    size_t frame_idx = 0;

    gst.set_state(pipe, 4 /*GST_STATE_PLAYING*/);
    // Query duration after first sample so caps & demuxer are negotiated
    double queried_dur = 0.0;
    while (true) {
        void* sample = gst.try_pull_sample(sink, (frame_idx == 0) ? 10000000000ull : 3000000000ull);
        if (!sample) break;

        if (frame_idx == 0) {
            double detected_fps = 0.0;
            RgbImage first_raw = extract_gst_rgb_frame(gst, sample, &detected_fps);
            gst.mini_object_unref(sample);
            fps = (detected_fps > 0.1 && detected_fps < 1000.0) ? detected_fps : 25.0;
            out.source_fps = fps;
            if (gst.query_duration) {
                int64_t dur_ns = -1;
                if (gst.query_duration(pipe, 3 /*GST_FORMAT_TIME*/, &dur_ns) && dur_ns > 0) {
                    queried_dur = std::min(max_dur, static_cast<double>(dur_ns) * 1e-9);
                    if (queried_dur > step_sec * max_frames) {
                        step_sec = queried_dur / static_cast<double>(max_frames);
                    }
                }
            }
            out.frames.push_back(adjust_image_for_model(first_raw, spec.frame_spec));
            out.timestamps_sec.push_back(0.0);
            next_keep_t = step_sec;
            ++frame_idx;
            continue;
        }

        double t_sec = static_cast<double>(frame_idx) / fps;
        ++frame_idx;
        if (t_sec > max_dur) {
            gst.mini_object_unref(sample);
            break;
        }
        if (t_sec + 1e-6 >= next_keep_t) {
            try {
                RgbImage raw = extract_gst_rgb_frame(gst, sample);
                out.frames.push_back(adjust_image_for_model(raw, spec.frame_spec));
                out.timestamps_sec.push_back(t_sec);
            } catch (...) {
                // Skip corrupt frame cleanly
            }
            next_keep_t = t_sec + step_sec;
            // If duration was unknown and we accumulated > 2*max_frames, thin in-place & double stride!
            if (static_cast<int>(out.frames.size()) >= max_frames * 2) {
                std::vector<RgbImage> thinned_f;
                std::vector<double> thinned_t;
                thinned_f.reserve(max_frames);
                thinned_t.reserve(max_frames);
                for (size_t i = 0; i < out.frames.size(); i += 2) {
                    thinned_f.push_back(std::move(out.frames[i]));
                    thinned_t.push_back(out.timestamps_sec[i]);
                }
                out.frames = std::move(thinned_f);
                out.timestamps_sec = std::move(thinned_t);
                step_sec *= 2.0;
                next_keep_t = t_sec + step_sec;
            }
        }
        gst.mini_object_unref(sample);
    }

    gst.set_state(pipe, 1 /*GST_STATE_NULL*/);
    gst.object_unref(sink);
    gst.object_unref(pipe);

    if (out.frames.empty()) return false;
    out.duration_sec = (queried_dur > 0.0) ? queried_dur : (static_cast<double>(frame_idx) / std::max(1.0, fps));

    // Uniform final cap to <= max_frames
    if (static_cast<int>(out.frames.size()) > max_frames) {
        std::vector<RgbImage> sel_f;
        std::vector<double> sel_t;
        sel_f.reserve(max_frames);
        sel_t.reserve(max_frames);
        const size_t n = out.frames.size();
        for (int k = 0; k < max_frames; ++k) {
            size_t idx = (max_frames == 1) ? 0 : static_cast<size_t>((static_cast<double>(k) * (n - 1)) / (max_frames - 1) + 0.5);
            idx = std::min(idx, n - 1);
            sel_f.push_back(std::move(out.frames[idx]));
            sel_t.push_back(out.timestamps_sec[idx]);
        }
        out.frames = std::move(sel_f);
        out.timestamps_sec = std::move(sel_t);
    }
    return true;
}

// ============================================================================
// Built-In Zero-Dependency Audio Decoders (WAV / AIFF / AU) + libsndfile + libmpg123
// ============================================================================
inline float ulaw_to_f32(uint8_t u) {
    u = static_cast<uint8_t>(~u);
    int t = ((u & 0x0F) << 3) + 0x84;
    t <<= (u & 0x70) >> 4;
    int s = (u & 0x80) ? (0x84 - t) : (t - 0x84);
    return static_cast<float>(s) / 32768.0f;
}

inline float alaw_to_f32(uint8_t a) {
    a ^= 0x55;
    int t = (a & 0x0F) << 4;
    int seg = (a & 0x70) >> 4;
    if (seg == 0) t += 8;
    else if (seg == 1) t += 0x108;
    else { t += 0x108; t <<= (seg - 1); }
    int s = (a & 0x80) ? t : -t;
    return static_cast<float>(s) / 32768.0f;
}

bool decode_wav_builtin(const uint8_t* data, size_t len, AudioClip& out) {
    if (len < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) return false;
    uint16_t audio_fmt = 0, channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    const uint8_t* pcm_ptr = nullptr;
    size_t pcm_bytes = 0;
    bool has_fmt = false;

    size_t pos = 12;
    while (pos + 8 <= len) {
        const uint8_t* cid = data + pos;
        uint32_t csz = rd_le32(data + pos + 4);
        size_t payload = pos + 8;
        size_t avail = std::min<size_t>(csz, len - payload);
        if (std::memcmp(cid, "fmt ", 4) == 0 && avail >= 16) {
            audio_fmt       = rd_le16(data + payload);
            channels        = rd_le16(data + payload + 2);
            sample_rate     = rd_le32(data + payload + 4);
            bits_per_sample = rd_le16(data + payload + 14);
            if (audio_fmt == 0xFFFE && avail >= 40) {
                audio_fmt = rd_le16(data + payload + 24); // SubFormat GUID first 2 bytes
            }
            has_fmt = true;
        } else if (std::memcmp(cid, "data", 4) == 0) {
            pcm_ptr = data + payload;
            pcm_bytes = avail;
            if (has_fmt) break;
        }
        pos = payload + csz + (csz & 1u);
    }
    if (!has_fmt || !pcm_ptr || channels == 0 || sample_rate == 0 || pcm_bytes == 0) return false;

    out = AudioClip{};
    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = static_cast<int>(channels);

    if (audio_fmt == 1 /*PCM*/) {
        size_t bps = bits_per_sample / 8;
        if (bps == 0 || bps > 4) return false;
        size_t n = pcm_bytes / bps;
        out.pcm.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* p = pcm_ptr + i * bps;
            if (bps == 1) {
                out.pcm[i] = (static_cast<int>(p[0]) - 128) / 128.0f;
            } else if (bps == 2) {
                int16_t v = static_cast<int16_t>(rd_le16(p));
                out.pcm[i] = static_cast<float>(v) / 32768.0f;
            } else if (bps == 3) {
                int32_t v = static_cast<int32_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16));
                if (v & 0x800000) v |= ~0xFFFFFF;
                out.pcm[i] = static_cast<float>(v) / 8388608.0f;
            } else {
                int32_t v = static_cast<int32_t>(rd_le32(p));
                out.pcm[i] = static_cast<float>(static_cast<double>(v) / 2147483648.0);
            }
        }
    } else if (audio_fmt == 3 /*IEEE Float*/) {
        if (bits_per_sample == 32) {
            size_t n = pcm_bytes / 4;
            out.pcm.resize(n);
            std::memcpy(out.pcm.data(), pcm_ptr, n * 4);
        } else if (bits_per_sample == 64) {
            size_t n = pcm_bytes / 8;
            out.pcm.resize(n);
            for (size_t i = 0; i < n; ++i) {
                double d = 0.0;
                std::memcpy(&d, pcm_ptr + i * 8, 8);
                out.pcm[i] = static_cast<float>(d);
            }
        } else return false;
    } else if (audio_fmt == 6 /*A-law*/ && bits_per_sample == 8) {
        out.pcm.resize(pcm_bytes);
        for (size_t i = 0; i < pcm_bytes; ++i) out.pcm[i] = alaw_to_f32(pcm_ptr[i]);
    } else if (audio_fmt == 7 /*u-law*/ && bits_per_sample == 8) {
        out.pcm.resize(pcm_bytes);
        for (size_t i = 0; i < pcm_bytes; ++i) out.pcm[i] = ulaw_to_f32(pcm_ptr[i]);
    } else {
        return false; // Let libsndfile / GStreamer decode ADPCM / MP3-in-WAV / etc.
    }
    out.duration_sec = static_cast<double>(out.pcm.size() / static_cast<size_t>(channels)) / static_cast<double>(sample_rate);
    return !out.pcm.empty();
}

// Runtime dlopen libsndfile (FLAC, OGG/Vorbis, Opus, MP3, AIFF, CAF, W64, RF64, AU, WAV)
struct SfMemCtx { const uint8_t* data; int64_t len; int64_t pos; };
int64_t sf_vio_get_filelen(void* u) { return static_cast<SfMemCtx*>(u)->len; }
int64_t sf_vio_seek(int64_t off, int whence, void* u) {
    auto* m = static_cast<SfMemCtx*>(u);
    int64_t n = (whence == SEEK_SET) ? off : ((whence == SEEK_CUR) ? m->pos + off : m->len + off);
    if (n < 0 || n > m->len) return -1;
    m->pos = n;
    return m->pos;
}
int64_t sf_vio_read(void* ptr, int64_t count, void* u) {
    auto* m = static_cast<SfMemCtx*>(u);
    if (count <= 0 || m->pos >= m->len) return 0;
    int64_t take = std::min(count, m->len - m->pos);
    std::memcpy(ptr, m->data + m->pos, static_cast<size_t>(take));
    m->pos += take;
    return take;
}
int64_t sf_vio_write(const void*, int64_t, void*) { return 0; }
int64_t sf_vio_tell(void* u) { return static_cast<SfMemCtx*>(u)->pos; }

bool decode_audio_sndfile(const uint8_t* data, size_t len, const AudioSpec& spec, AudioClip& out) {
    struct SfInfoABI { int64_t frames; int samplerate; int channels; int format; int sections; int seekable; };
    struct SfVirtualIoABI {
        int64_t (*get_filelen)(void*);
        int64_t (*seek)(int64_t, int, void*);
        int64_t (*read)(void*, int64_t, void*);
        int64_t (*write)(const void*, int64_t, void*);
        int64_t (*tell)(void*);
    };
    using OpenVirtFn = void*(*)(SfVirtualIoABI*, int, SfInfoABI*, void*);
    using ReadFltFn  = int64_t(*)(void*, float*, int64_t);
    using CloseFn    = int(*)(void*);

    static std::once_flag once;
    static OpenVirtFn fn_open = nullptr;
    static ReadFltFn  fn_read = nullptr;
    static CloseFn    fn_close = nullptr;
    std::call_once(once, []() {
        if (void* h = dlopen_any({"libsndfile.so.1", "libsndfile.so"})) {
            fn_open  = reinterpret_cast<OpenVirtFn>(::dlsym(h, "sf_open_virtual"));
            fn_read  = reinterpret_cast<ReadFltFn>(::dlsym(h, "sf_readf_float"));
            fn_close = reinterpret_cast<CloseFn>(::dlsym(h, "sf_close"));
        }
    });
    if (!fn_open || !fn_read || !fn_close) return false;

    SfVirtualIoABI vio{sf_vio_get_filelen, sf_vio_seek, sf_vio_read, sf_vio_write, sf_vio_tell};
    SfMemCtx ctx{data, static_cast<int64_t>(len), 0};
    SfInfoABI info{};
    void* sf = fn_open(&vio, 0x10 /*SFM_READ*/, &info, &ctx);
    if (!sf) return false;

    if (info.samplerate <= 0 || info.channels <= 0 || info.channels > 32) {
        fn_close(sf);
        return false;
    }

    int64_t max_frames = (spec.max_duration_sec > 0.0)
        ? static_cast<int64_t>(std::ceil(spec.max_duration_sec * info.samplerate))
        : static_cast<int64_t>(info.samplerate) * 600;
    out = AudioClip{};
    out.sample_rate = info.samplerate;
    out.channels = info.channels;

    constexpr int64_t kChunkFrames = 8192;
    std::vector<float> buf(static_cast<size_t>(kChunkFrames) * info.channels);
    int64_t total_frames = 0;
    while (total_frames < max_frames) {
        int64_t want = std::min(kChunkFrames, max_frames - total_frames);
        int64_t got = fn_read(sf, buf.data(), want);
        if (got <= 0) break;
        out.pcm.insert(out.pcm.end(), buf.data(), buf.data() + static_cast<size_t>(got) * info.channels);
        total_frames += got;
    }
    fn_close(sf);
    if (out.pcm.empty()) return false;
    out.duration_sec = static_cast<double>(total_frames) / static_cast<double>(info.samplerate);
    return true;
}

// Runtime dlopen libmpg123 (MP3 fallback on systems with older libsndfile)
bool decode_audio_mpg123(const uint8_t* data, size_t len, const AudioSpec& spec, AudioClip& out) {
    using InitFn     = int(*)();
    using NewFn      = void*(*)(const char*, int*);
    using DeleteFn   = void(*)(void*);
    using OpenFeedFn = int(*)(void*);
    using FeedFn     = int(*)(void*, const unsigned char*, size_t);
    using ReadFn     = int(*)(void*, unsigned char*, size_t, size_t*);
    using FormatFn   = int(*)(void*, long*, int*, int*);
    using ParamFn    = int(*)(void*, int, long, double);

    static std::once_flag once;
    static NewFn      fn_new = nullptr;
    static DeleteFn   fn_del = nullptr;
    static OpenFeedFn fn_open = nullptr;
    static FeedFn     fn_feed = nullptr;
    static ReadFn     fn_read = nullptr;
    static FormatFn   fn_fmt = nullptr;
    static ParamFn    fn_param = nullptr;
    std::call_once(once, []() {
        if (void* h = dlopen_any({"libmpg123.so.0", "libmpg123.so"})) {
            auto fn_init = reinterpret_cast<InitFn>(::dlsym(h, "mpg123_init"));
            if (fn_init) fn_init();
            fn_new   = reinterpret_cast<NewFn>(::dlsym(h, "mpg123_new"));
            fn_del   = reinterpret_cast<DeleteFn>(::dlsym(h, "mpg123_delete"));
            fn_open  = reinterpret_cast<OpenFeedFn>(::dlsym(h, "mpg123_open_feed"));
            fn_feed  = reinterpret_cast<FeedFn>(::dlsym(h, "mpg123_feed"));
            fn_read  = reinterpret_cast<ReadFn>(::dlsym(h, "mpg123_read"));
            fn_fmt   = reinterpret_cast<FormatFn>(::dlsym(h, "mpg123_getformat"));
            fn_param = reinterpret_cast<ParamFn>(::dlsym(h, "mpg123_param"));
        }
    });
    if (!fn_new || !fn_del || !fn_open || !fn_feed || !fn_read || !fn_fmt) return false;

    int err = 0;
    void* mh = fn_new(nullptr, &err);
    if (!mh) return false;
    if (fn_param) {
        // MPG123_ADD_FLAGS=1, MPG123_QUIET=0x20 | MPG123_FORCE_FLOAT=0x400
        fn_param(mh, 1, 0x420L, 0.0);
    }
    if (fn_open(mh) != 0) { fn_del(mh); return false; }

    out = AudioClip{};
    long rate = 0; int ch = 0, enc = 0;
    std::vector<uint8_t> tmp(32768);
    size_t off = 0;
    bool got_fmt = false;
    size_t max_samples = 600ull * 48000 * 2;

    while (off < len && out.pcm.size() < max_samples) {
        size_t chunk = std::min<size_t>(16384, len - off);
        if (fn_feed(mh, data + off, chunk) != 0) break;
        off += chunk;
        while (out.pcm.size() < max_samples) {
            size_t done = 0;
            int rc = fn_read(mh, tmp.data(), tmp.size(), &done);
            if (rc == -11 /*MPG123_NEW_FORMAT*/) {
                fn_fmt(mh, &rate, &ch, &enc);
                if (rate > 0 && ch > 0) {
                    out.sample_rate = static_cast<int>(rate);
                    out.channels = ch;
                    got_fmt = true;
                    if (spec.max_duration_sec > 0.0) {
                        max_samples = static_cast<size_t>(std::ceil(spec.max_duration_sec * rate)) * static_cast<size_t>(ch);
                    }
                }
            }
            if (done > 0 && got_fmt) {
                if (enc & 0x200 /*MPG123_ENC_FLOAT_32*/) {
                    const float* fp = reinterpret_cast<const float*>(tmp.data());
                    size_t n = std::min(done / 4, max_samples - out.pcm.size());
                    out.pcm.insert(out.pcm.end(), fp, fp + n);
                } else {
                    const int16_t* sp = reinterpret_cast<const int16_t*>(tmp.data());
                    size_t n = std::min(done / 2, max_samples - out.pcm.size());
                    for (size_t i = 0; i < n; ++i) out.pcm.push_back(static_cast<float>(sp[i]) / 32768.0f);
                }
            }
            if (rc == -10 /*MPG123_NEED_MORE*/ || rc == -12 /*MPG123_DONE*/ || (rc < 0 && rc != -11)) break;
        }
    }
    fn_del(mh);
    if (!got_fmt || out.pcm.empty()) return false;
    out.duration_sec = static_cast<double>(out.pcm.size() / static_cast<size_t>(out.channels)) / static_cast<double>(out.sample_rate);
    return true;
}

// ============================================================================
// Runtime dlopen libcurl HTTP(S) Fetcher (zero build-time libcurl-dev!)
// ============================================================================
struct CurlBuf {
    std::vector<uint8_t> data;
    bool overflow = false;
};

size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    auto* b = static_cast<CurlBuf*>(userdata);
    if (b->data.size() + n > kMaxMediaBytes) {
        b->overflow = true;
        return 0;
    }
    b->data.insert(b->data.end(), reinterpret_cast<uint8_t*>(ptr), reinterpret_cast<uint8_t*>(ptr) + n);
    return n;
}

std::vector<uint8_t> fetch_http_bytes(const std::string& url) {
    using InitFn    = void*(*)();
    using SetoptFn  = int(*)(void*, int, ...);
    using PerformFn = int(*)(void*);
    using CleanupFn = void(*)(void*);
    using StrerrFn  = const char*(*)(int);

    static std::once_flag once;
    static InitFn    fn_init = nullptr;
    static SetoptFn  fn_setopt = nullptr;
    static PerformFn fn_perform = nullptr;
    static CleanupFn fn_cleanup = nullptr;
    static StrerrFn  fn_strerr = nullptr;

    std::call_once(once, []() {
        if (void* h = dlopen_any({"libcurl.so.4", "libcurl.so"})) {
            fn_init    = reinterpret_cast<InitFn>(::dlsym(h, "curl_easy_init"));
            fn_setopt  = reinterpret_cast<SetoptFn>(::dlsym(h, "curl_easy_setopt"));
            fn_perform = reinterpret_cast<PerformFn>(::dlsym(h, "curl_easy_perform"));
            fn_cleanup = reinterpret_cast<CleanupFn>(::dlsym(h, "curl_easy_cleanup"));
            fn_strerr  = reinterpret_cast<StrerrFn>(::dlsym(h, "curl_easy_strerror"));
        }
    });

    if (!fn_init || !fn_setopt || !fn_perform || !fn_cleanup) {
        throw std::runtime_error("Cannot fetch HTTP(S) media URL (libcurl runtime not available): " + url);
    }

    void* curl = fn_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");
    CurlBuf cb;
    fn_setopt(curl, 10002 /*CURLOPT_URL*/, url.c_str());
    fn_setopt(curl, 20011 /*CURLOPT_WRITEFUNCTION*/, curl_write_cb);
    fn_setopt(curl, 10001 /*CURLOPT_WRITEDATA*/, &cb);
    fn_setopt(curl, 52    /*CURLOPT_FOLLOWLOCATION*/, 1L);
    fn_setopt(curl, 68    /*CURLOPT_MAXREDIRS*/, 5L);
    fn_setopt(curl, 13    /*CURLOPT_TIMEOUT*/, 30L);
    fn_setopt(curl, 78    /*CURLOPT_CONNECTTIMEOUT*/, 8L);
    fn_setopt(curl, 45    /*CURLOPT_FAILONERROR*/, 1L);
    fn_setopt(curl, 99    /*CURLOPT_NOSIGNAL*/, 1L);
    fn_setopt(curl, 10018 /*CURLOPT_USERAGENT*/, "ROQ-Serve/1.0");
    int rc = fn_perform(curl);
    fn_cleanup(curl);

    if (cb.overflow) throw std::runtime_error("Remote media exceeded 128 MB limit: " + url);
    if (rc != 0) {
        const char* msg = fn_strerr ? fn_strerr(rc) : "HTTP error";
        throw std::runtime_error(std::string("Failed to fetch media URL (") + msg + "): " + url);
    }
    return cb.data;
}

std::string percent_decode_uri(const std::string& in) {
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            int hi = hex(in[i + 1]), lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

std::vector<uint8_t> read_local_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error(
            "Cannot open local media file (if client is remote, send as data: base64 URI or HTTP(S) URL): " + path);
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    if (sz == 0) throw std::runtime_error("Media file is empty: " + path);
    if (sz > kMaxMediaBytes) throw std::runtime_error("Media file exceeds 128 MB limit: " + path);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

} // namespace

// ============================================================================
// Public Base64 & Media URL Fetcher
// ============================================================================
std::vector<uint8_t> decode_base64(const std::string& b64) {
    // Supports BOTH standard (+/) and URL-safe (-_) Base64, ignoring whitespace/newlines
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : b64) {
        if (T[c] == -1) { if (c == '=') break; continue; }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::vector<uint8_t> fetch_media_url_bytes(const std::string& url) {
    if (url.empty()) throw std::runtime_error("Empty media URL");
    if (url.rfind("data:", 0) == 0) {
        auto comma = url.find(',');
        if (comma == std::string::npos) throw std::runtime_error("Malformed data: URI (missing comma)");
        std::string meta = url.substr(5, comma - 5);
        std::string payload = url.substr(comma + 1);
        if (meta.find(";base64") != std::string::npos || meta.find(";BASE64") != std::string::npos) {
            return decode_base64(payload);
        }
        std::string dec = percent_decode_uri(payload);
        return std::vector<uint8_t>(dec.begin(), dec.end());
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        return fetch_http_bytes(url);
    }
    if (url.rfind("file://", 0) == 0) {
        std::string path = url.substr(7);
        if (path.rfind("localhost/", 0) == 0) path = path.substr(9);
        return read_local_file_bytes(percent_decode_uri(path));
    }
    return read_local_file_bytes(url);
}

// ============================================================================
// Public Image Decoders & Auto-Adjustment
// ============================================================================
RgbImage load_image_memory(const uint8_t* data, size_t len) {
    if (!data || len < 4) throw std::runtime_error("Empty or truncated image payload");

    if (is_webp_magic(data, len)) return decode_webp(data, len);
    if (is_heif_or_avif_magic(data, len)) return decode_heif_avif(data, len);
    if (is_tiff_magic(data, len)) return decode_tiff(data, len);

    if (len <= static_cast<size_t>(std::numeric_limits<int>::max())) {
        int info_w = 0, info_h = 0, info_comp = 0;
        if (stbi_info_from_memory(data, static_cast<int>(len), &info_w, &info_h, &info_comp)) {
            check_image_dims(info_w, info_h, "image");
            bool has_alpha = (info_comp == 2 || info_comp == 4);
            int w = 0, h = 0, comp = 0;
            uint8_t* px = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, has_alpha ? 4 : 3);
            if (!px) {
                const char* reason = stbi_failure_reason();
                throw std::runtime_error(std::string("Image decode failed: ") + (reason ? reason : "corrupt stream"));
            }
            RgbImage img;
            if (has_alpha) {
                img = composite_rgba_to_rgb(px, w, h, w * 4);
            } else {
                img.width = w;
                img.height = h;
                img.rgb.assign(px, px + static_cast<size_t>(w) * h * 3);
            }
            stbi_image_free(px);
            if (data[0] == 0xFF && data[1] == 0xD8) {
                int orient = parse_jpeg_exif_orientation(data, len);
                if (orient > 1) img = apply_exif_orientation(img, orient);
            }
            return img;
        }
    }

    // Ultimate fallback via GStreamer decodebin (exotic formats: JP2, EXR, JXL, ICO, SVG, etc.)
    RgbImage gst_img;
    if (decode_image_gstreamer(data, len, gst_img)) return gst_img;

    char hex[32];
    std::snprintf(hex, sizeof(hex), "%02x %02x %02x %02x", data[0], data[1], data[2], data[3]);
    throw std::runtime_error(
        std::string("Unsupported or corrupt image format [magic=") + hex +
        "] (supported: JPEG, PNG, WebP, GIF, HEIC/HEIF, AVIF, TIFF, BMP, TGA, PSD, HDR, PNM)");
}

RgbImage load_image_file(const std::string& path) {
    auto bytes = read_local_file_bytes(path);
    return load_image_memory(bytes.data(), bytes.size());
}

RgbImage load_image_url(const std::string& url) {
    auto bytes = fetch_media_url_bytes(url);
    return load_image_memory(bytes.data(), bytes.size());
}

RgbImage adjust_image_for_model(const RgbImage& src, const ImageSpec& spec) {
    if (src.width <= 0 || src.height <= 0 || src.rgb.size() < static_cast<size_t>(src.width) * src.height * 3) {
        throw std::runtime_error("Cannot resize empty RgbImage");
    }
    const int factor = std::max(1, spec.patch_factor);
    const int min_px = std::max(factor * factor, spec.min_pixels);
    const int max_px = std::max(min_px, spec.max_pixels);
    int h = src.height, w = src.width;

    int h_bar = std::max(factor, static_cast<int>(std::llround(double(h) / factor)) * factor);
    int w_bar = std::max(factor, static_cast<int>(std::llround(double(w) / factor)) * factor);

    if (static_cast<int64_t>(h_bar) * w_bar > max_px) {
        double beta = std::sqrt(double(h) * double(w) / double(max_px));
        h_bar = std::max(factor, static_cast<int>(std::floor(double(h) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(double(w) / beta / factor)) * factor);
    } else if (static_cast<int64_t>(h_bar) * w_bar < min_px) {
        double beta = std::sqrt(double(min_px) / (double(h) * double(w)));
        h_bar = std::max(factor, static_cast<int>(std::ceil(double(h) * beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::ceil(double(w) * beta / factor)) * factor);
    }

    // Optional hard side cap (applied after min/max_pixels so max_side is ALWAYS guaranteed!)
    if (spec.max_side > 0) {
        int cap = std::max(factor, (spec.max_side / factor) * factor);
        if (w_bar > cap || h_bar > cap) {
            double s = static_cast<double>(cap) / static_cast<double>(std::max(w_bar, h_bar));
            w_bar = std::min(cap, std::max(factor, static_cast<int>(std::floor(w_bar * s / factor)) * factor));
            h_bar = std::min(cap, std::max(factor, static_cast<int>(std::floor(h_bar * s / factor)) * factor));
        }
    }

    // Extreme aspect ratio safeguard: strictly guarantee w_bar * h_bar <= max_px!
    while (static_cast<int64_t>(h_bar) * w_bar > max_px) {
        if (w_bar >= h_bar && w_bar > factor) w_bar -= factor;
        else if (h_bar > factor) h_bar -= factor;
        else break;
    }

    if (h_bar == h && w_bar == w) return src;

    RgbImage dst;
    dst.width = w_bar;
    dst.height = h_bar;
    dst.rgb.resize(static_cast<size_t>(w_bar) * h_bar * 3);

    const float scale_x = static_cast<float>(w) / static_cast<float>(w_bar);
    const float scale_y = static_cast<float>(h) / static_cast<float>(h_bar);

    // Use area-averaging box filter when downscaling sharply (keeps 4K screenshots / text razor-sharp!)
    if (scale_x > 1.5f || scale_y > 1.5f) {
        for (int y = 0; y < h_bar; ++y) {
            float y0f = y * scale_y;
            float y1f = (y + 1) * scale_y;
            int y0 = std::max(0, static_cast<int>(std::floor(y0f)));
            int y1 = std::min(h - 1, static_cast<int>(std::ceil(y1f)) - 1);
            if (y1 < y0) y1 = y0;
            for (int x = 0; x < w_bar; ++x) {
                float x0f = x * scale_x;
                float x1f = (x + 1) * scale_x;
                int x0 = std::max(0, static_cast<int>(std::floor(x0f)));
                int x1 = std::min(w - 1, static_cast<int>(std::ceil(x1f)) - 1);
                if (x1 < x0) x1 = x0;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                float wsum = 0.0f;
                for (int sy = y0; sy <= y1; ++sy) {
                    float wy = std::min(y1f, static_cast<float>(sy + 1)) - std::max(y0f, static_cast<float>(sy));
                    if (wy <= 0.0f) wy = 1.0f;
                    const uint8_t* row = src.rgb.data() + static_cast<size_t>(sy) * w * 3;
                    for (int sx = x0; sx <= x1; ++sx) {
                        float wx = std::min(x1f, static_cast<float>(sx + 1)) - std::max(x0f, static_cast<float>(sx));
                        if (wx <= 0.0f) wx = 1.0f;
                        float wt = wx * wy;
                        wsum += wt;
                        acc[0] += wt * row[sx * 3 + 0];
                        acc[1] += wt * row[sx * 3 + 1];
                        acc[2] += wt * row[sx * 3 + 2];
                    }
                }
                float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                uint8_t* dp = dst.rgb.data() + (static_cast<size_t>(y) * w_bar + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    dp[c] = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::lround(acc[c] * inv)))));
                }
            }
        }
        return dst;
    }

    // Bilinear resize for gentle downscale / upscale
    for (int y = 0; y < h_bar; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(static_cast<float>(h - 1), sy));
        int y0 = static_cast<int>(std::floor(sy));
        int y1 = std::min(y0 + 1, h - 1);
        float wy = sy - y0;
        for (int x = 0; x < w_bar; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(static_cast<float>(w - 1), sx));
            int x0 = static_cast<int>(std::floor(sx));
            int x1 = std::min(x0 + 1, w - 1);
            float wx = sx - x0;
            for (int c = 0; c < 3; ++c) {
                float p00 = src.rgb[(static_cast<size_t>(y0) * w + x0) * 3 + c];
                float p01 = src.rgb[(static_cast<size_t>(y0) * w + x1) * 3 + c];
                float p10 = src.rgb[(static_cast<size_t>(y1) * w + x0) * 3 + c];
                float p11 = src.rgb[(static_cast<size_t>(y1) * w + x1) * 3 + c];
                float v = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) +
                          wy * ((1.0f - wx) * p10 + wx * p11);
                dst.rgb[(static_cast<size_t>(y) * w_bar + x) * 3 + c] =
                    static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::lround(v)))));
            }
        }
    }
    return dst;
}

RgbImage smart_resize_image(const RgbImage& src, int min_pixels, int max_pixels, int factor) {
    ImageSpec spec;
    spec.min_pixels = min_pixels;
    spec.max_pixels = max_pixels;
    spec.patch_factor = factor;
    return adjust_image_for_model(src, spec);
}

// ============================================================================
// Public Audio Decoders & Model Auto-Conversion (Channel Mix + Lanczos-3 Resample)
// ============================================================================
AudioClip adjust_audio_for_model(const AudioClip& src, const AudioSpec& spec) {
    if (src.pcm.empty() || src.sample_rate <= 0 || src.channels <= 0) {
        throw std::runtime_error("Cannot normalize empty AudioClip");
    }
    const int src_ch = src.channels;
    const int dst_ch = std::max(1, spec.target_channels);
    const int src_sr = src.sample_rate;
    const int dst_sr = std::max(1000, spec.target_sample_rate);
    const size_t src_frames = src.pcm.size() / static_cast<size_t>(src_ch);

    // 1. Channel conversion (downmix to mono or upmix) + NaN sanitization
    std::vector<float> ch_buf(src_frames * static_cast<size_t>(dst_ch), 0.0f);
    if (src_ch == dst_ch) {
        for (size_t i = 0; i < ch_buf.size(); ++i) {
            float v = src.pcm[i];
            ch_buf[i] = std::isfinite(v) ? std::max(-1.0f, std::min(1.0f, v)) : 0.0f;
        }
    } else if (dst_ch == 1) {
        float inv_c = 1.0f / static_cast<float>(src_ch);
        for (size_t f = 0; f < src_frames; ++f) {
            float sum = 0.0f;
            for (int c = 0; c < src_ch; ++c) {
                float v = src.pcm[f * src_ch + c];
                if (std::isfinite(v)) sum += v;
            }
            ch_buf[f] = std::max(-1.0f, std::min(1.0f, sum * inv_c));
        }
    } else {
        for (size_t f = 0; f < src_frames; ++f) {
            for (int c = 0; c < dst_ch; ++c) {
                float v = src.pcm[f * src_ch + (c % src_ch)];
                ch_buf[f * dst_ch + c] = std::isfinite(v) ? std::max(-1.0f, std::min(1.0f, v)) : 0.0f;
            }
        }
    }

    // 2. Duration clamp before resampling (avoid resampling 2 hours of audio unnecessarily!)
    size_t keep_src_frames = src_frames;
    if (spec.max_duration_sec > 0.0) {
        size_t max_in = static_cast<size_t>(std::ceil(spec.max_duration_sec * src_sr));
        if (keep_src_frames > max_in) keep_src_frames = max_in;
    }

    AudioClip dst;
    dst.sample_rate = dst_sr;
    dst.channels = dst_ch;

    if (src_sr == dst_sr) {
        dst.pcm.assign(ch_buf.begin(), ch_buf.begin() + keep_src_frames * static_cast<size_t>(dst_ch));
        dst.duration_sec = static_cast<double>(keep_src_frames) / static_cast<double>(dst_sr);
        return dst;
    }

    // 3. Anti-aliased Lanczos-3 windowed sinc resampler
    const double ratio = static_cast<double>(dst_sr) / static_cast<double>(src_sr);
    const size_t dst_frames = std::max<size_t>(1, static_cast<size_t>(std::llround(keep_src_frames * ratio)));
    dst.pcm.resize(dst_frames * static_cast<size_t>(dst_ch), 0.0f);

    const double cutoff = std::min(1.0, ratio); // Low-pass filter at Nyquist when downsampling!
    constexpr int kA = 3;
    const double radius = static_cast<double>(kA) / cutoff;

    auto sinc = [](double x) -> double {
        if (std::fabs(x) < 1e-9) return 1.0;
        double px = kPi * x;
        return std::sin(px) / px;
    };

    for (size_t df = 0; df < dst_frames; ++df) {
        double center = (static_cast<double>(df) + 0.5) / ratio - 0.5;
        int i0 = std::max<int>(0, static_cast<int>(std::floor(center - radius)));
        int i1 = std::min<int>(static_cast<int>(keep_src_frames) - 1, static_cast<int>(std::ceil(center + radius)));
        double wsum = 0.0;
        double acc[8] = {};
        for (int sf = i0; sf <= i1; ++sf) {
            double d = (static_cast<double>(sf) - center) * cutoff;
            if (std::fabs(d) >= kA) continue;
            double wt = sinc(d) * sinc(d / kA);
            wsum += wt;
            for (int c = 0; c < dst_ch && c < 8; ++c) {
                acc[c] += wt * ch_buf[static_cast<size_t>(sf) * dst_ch + c];
            }
        }
        double inv = (std::fabs(wsum) > 1e-9) ? (1.0 / wsum) : 0.0;
        for (int c = 0; c < dst_ch && c < 8; ++c) {
            float v = static_cast<float>(acc[c] * inv);
            dst.pcm[df * dst_ch + c] = std::max(-1.0f, std::min(1.0f, v));
        }
    }
    dst.duration_sec = static_cast<double>(dst_frames) / static_cast<double>(dst_sr);
    return dst;
}

AudioClip load_audio_memory(const uint8_t* data, size_t len, const AudioSpec& spec) {
    if (!data || len < 4) throw std::runtime_error("Empty or truncated audio payload");

    AudioClip raw;
    // 1. Built-in zero-dependency WAV (PCM / Float / u-law / A-law)
    if (decode_wav_builtin(data, len, raw)) {
        return adjust_audio_for_model(raw, spec);
    }
    // 2. Runtime libsndfile (FLAC, OGG/Vorbis, Opus, MP3, AIFF, CAF, W64, RF64, AU, WAV variants)
    if (decode_audio_sndfile(data, len, spec, raw)) {
        return adjust_audio_for_model(raw, spec);
    }
    // 3. Runtime libmpg123 (MP3 fallback on older distros)
    if (decode_audio_mpg123(data, len, spec, raw)) {
        return adjust_audio_for_model(raw, spec);
    }
    // 4. Runtime GStreamer 1.0 (M4A, AAC, MP4, WebM, MKV, MOV, WMA, AMR, AC3, DTS — auto-converted to model spec!)
    if (decode_audio_gstreamer(data, len, spec, raw)) {
        return raw;
    }

    char hex[32];
    std::snprintf(hex, sizeof(hex), "%02x %02x %02x %02x", data[0], data[1], data[2], data[3]);
    throw std::runtime_error(
        std::string("Unsupported or corrupt audio format [magic=") + hex +
        "] (supported: WAV, MP3, FLAC, OGG/Vorbis, Opus, M4A/AAC, AIFF, WebM, MP4/MKV/MOV audio)");
}

AudioClip load_audio_file(const std::string& path, const AudioSpec& spec) {
    auto bytes = read_local_file_bytes(path);
    return load_audio_memory(bytes.data(), bytes.size(), spec);
}

AudioClip load_audio_url(const std::string& url, const AudioSpec& spec) {
    auto bytes = fetch_media_url_bytes(url);
    return load_audio_memory(bytes.data(), bytes.size(), spec);
}

// ============================================================================
// Public Video Decoders & Automatic Frame Sampling + Resolution Normalization
// ============================================================================
VideoClip load_video_memory(const uint8_t* data, size_t len, const VideoSpec& spec) {
    if (!data || len < 4) throw std::runtime_error("Empty or truncated video payload");

    // 1. Built-in zero-dependency Animated GIF multi-frame extractor (stb_image)
    if (len >= 6 && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0) &&
        len <= static_cast<size_t>(std::numeric_limits<int>::max())) {
        int* delays_ms = nullptr;
        int w = 0, h = 0, z = 0, comp = 0;
        uint8_t* frames_rgba = stbi_load_gif_from_memory(data, static_cast<int>(len), &delays_ms, &w, &h, &z, &comp, 4);
        if (frames_rgba && z > 0) {
            try {
                check_image_dims(w, h, "GIF");
                std::vector<double> ts(z, 0.0);
                double acc_s = 0.0;
                for (int f = 0; f < z; ++f) {
                    ts[f] = acc_s;
                    int dms = (delays_ms && delays_ms[f] > 0) ? delays_ms[f] : 100;
                    acc_s += dms * 1e-3;
                }
                VideoClip clip;
                clip.duration_sec = acc_s;
                clip.source_fps = (acc_s > 0.0) ? (static_cast<double>(z) / acc_s) : 10.0;
                int keep = std::min(z, std::max(1, spec.max_frames));
                size_t frame_bytes = static_cast<size_t>(w) * h * 4;
                for (int k = 0; k < keep; ++k) {
                    int idx = (keep == 1) ? 0 : static_cast<int>((static_cast<double>(k) * (z - 1)) / (keep - 1) + 0.5);
                    RgbImage raw = composite_rgba_to_rgb(frames_rgba + static_cast<size_t>(idx) * frame_bytes, w, h, w * 4);
                    clip.frames.push_back(adjust_image_for_model(raw, spec.frame_spec));
                    clip.timestamps_sec.push_back(ts[idx]);
                }
                stbi_image_free(frames_rgba);
                if (delays_ms) STBI_FREE(delays_ms);
                return clip;
            } catch (...) {
                stbi_image_free(frames_rgba);
                if (delays_ms) STBI_FREE(delays_ms);
                throw;
            }
        }
        if (frames_rgba) stbi_image_free(frames_rgba);
        if (delays_ms) STBI_FREE(delays_ms);
    }

    // 2. Runtime GStreamer 1.0 (MP4, H.264/H.265/AV1/VP9, WebM, MKV, MOV, AVI, FLV, MPEG-TS, Animated WebP)
    VideoClip clip;
    if (decode_video_gstreamer(data, len, spec, clip)) {
        return clip;
    }

    // 3. Fallback: if a still image was sent in a video slot, wrap it as a 1-frame normalized VideoClip
    try {
        RgbImage img = load_image_memory(data, len);
        clip.duration_sec = 0.0;
        clip.source_fps = 1.0;
        clip.frames.push_back(adjust_image_for_model(img, spec.frame_spec));
        clip.timestamps_sec.push_back(0.0);
        return clip;
    } catch (...) {}

    char hex[32];
    std::snprintf(hex, sizeof(hex), "%02x %02x %02x %02x", data[0], data[1], data[2], data[3]);
    throw std::runtime_error(
        std::string("Unsupported or corrupt video format [magic=") + hex +
        "] (supported: MP4, WebM, MKV, MOV, AVI, FLV, MPEG-TS, Animated GIF)");
}

VideoClip load_video_file(const std::string& path, const VideoSpec& spec) {
    auto bytes = read_local_file_bytes(path);
    return load_video_memory(bytes.data(), bytes.size(), spec);
}

VideoClip load_video_url(const std::string& url, const VideoSpec& spec) {
    auto bytes = fetch_media_url_bytes(url);
    return load_video_memory(bytes.data(), bytes.size(), spec);
}

} // namespace roq
