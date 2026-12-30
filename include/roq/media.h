// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace roq {

// ============================================================================
// Normalized Multimodal Payloads & Model-Driven Auto-Conversion Specs
// Supports automatic format decoding, resizing, resampling, channel downmix,
// EXIF auto-orientation, alpha compositing, and video frame sampling in pure
// C++20 (zero Python dependencies, zero extra build-time -dev packages).
// ============================================================================

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3], row-major RGB8
};

struct ImageSpec {
    int  min_pixels            = 256 * 256;
    int  max_pixels            = 768 * 768;
    int  patch_factor          = 32;   // Width & height snapped to multiples of patch_factor
    int  max_side              = 0;    // Optional hard max width/height cap (0 = no cap beyond max_pixels)
    bool composite_alpha_white = true; // Blend transparent pixels onto opaque white
};

struct AudioClip {
    int    sample_rate  = 16000;
    int    channels     = 1;
    double duration_sec = 0.0;
    std::vector<float> pcm; // Interleaved FP32 in [-1.0, 1.0]
};

struct AudioSpec {
    int    target_sample_rate = 16000; // Standard LLM audio encoder rate (16 kHz)
    int    target_channels    = 1;     // Mono
    double max_duration_sec   = 300.0; // Auto-clamp oversized clips
};

struct VideoClip {
    double duration_sec = 0.0;
    double source_fps   = 0.0;
    std::vector<RgbImage> frames;          // Already resized/normalized to VideoSpec::frame_spec
    std::vector<double>   timestamps_sec;
};

struct VideoSpec {
    int       max_frames       = 16;    // Uniformly cap extracted frames to fit context budget
    double    target_fps       = 1.0;   // Target sampling FPS for shorter clips
    double    max_duration_sec = 600.0; // Maximum decoded video duration
    ImageSpec frame_spec       = {256 * 256, 512 * 512, 32, 0, true};
};

// Shared Base64 (standard + URL-safe) & URI/URL byte fetcher (data:, http://, https://, file://, local path)
std::vector<uint8_t> decode_base64(const std::string& b64);
std::vector<uint8_t> fetch_media_url_bytes(const std::string& url);

// Image decode & automatic model-spec adjustment
// Formats: JPEG (+ EXIF orientation), PNG (all bit depths/interlaced/alpha), WebP, GIF,
//          HEIC/HEIF, AVIF, TIFF, BMP, TGA, PSD, HDR, PIC, PNM (PPM/PGM/PBM), + GStreamer fallback
RgbImage load_image_memory(const uint8_t* data, size_t len);
RgbImage load_image_file(const std::string& path);
RgbImage load_image_url(const std::string& url);
RgbImage adjust_image_for_model(const RgbImage& src, const ImageSpec& spec);
RgbImage smart_resize_image(const RgbImage& src, int min_pixels = 256 * 256,
                            int max_pixels = 768 * 768, int factor = 32);

// Audio decode & automatic model-spec conversion (channel downmix + anti-aliased Lanczos-3 resampling)
// Formats: WAV (PCM 8/16/24/32, IEEE float 32/64, u-law/A-law), AIFF/AIFC, AU, FLAC, OGG/Vorbis,
//          Opus, MP3, M4A/AAC, MP4/WebM/MKV/MOV audio tracks, CAF, WMA, AC3
AudioClip load_audio_memory(const uint8_t* data, size_t len, const AudioSpec& spec = {});
AudioClip load_audio_file(const std::string& path, const AudioSpec& spec = {});
AudioClip load_audio_url(const std::string& url, const AudioSpec& spec = {});
AudioClip adjust_audio_for_model(const AudioClip& src, const AudioSpec& spec);

// Video decode, uniform frame sampling & automatic per-frame image adjustment
// Formats: MP4 (H.264/H.265/AV1/VP9/MPEG4), WebM, MKV, MOV, AVI, FLV, MPEG-TS, Animated GIF, Animated WebP
VideoClip load_video_memory(const uint8_t* data, size_t len, const VideoSpec& spec = {});
VideoClip load_video_file(const std::string& path, const VideoSpec& spec = {});
VideoClip load_video_url(const std::string& url, const VideoSpec& spec = {});

} // namespace roq
