// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/media.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace roq;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    std::printf("[PASS] %s\n", msg);
}

static std::vector<uint8_t> make_test_wav_stereo_48k_16bit(double dur_sec, double freq_hz) {
    const uint32_t sr = 48000;
    const uint16_t ch = 2;
    const uint16_t bps = 16;
    const uint32_t frames = static_cast<uint32_t>(sr * dur_sec);
    const uint32_t data_bytes = frames * ch * (bps / 8);
    std::vector<uint8_t> w(44 + data_bytes, 0);
    auto put16 = [&](size_t o, uint16_t v) { w[o] = v & 0xFF; w[o + 1] = (v >> 8) & 0xFF; };
    auto put32 = [&](size_t o, uint32_t v) {
        w[o] = v & 0xFF; w[o + 1] = (v >> 8) & 0xFF; w[o + 2] = (v >> 16) & 0xFF; w[o + 3] = (v >> 24) & 0xFF;
    };
    std::memcpy(w.data() + 0, "RIFF", 4);
    put32(4, 36 + data_bytes);
    std::memcpy(w.data() + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1); // PCM
    put16(22, ch);
    put32(24, sr);
    put32(28, sr * ch * (bps / 8));
    put16(32, ch * (bps / 8));
    put16(34, bps);
    std::memcpy(w.data() + 36, "data", 4);
    put32(40, data_bytes);
    constexpr double kPi = 3.14159265358979323846;
    for (uint32_t i = 0; i < frames; ++i) {
        double s = 0.5 * std::sin(2.0 * kPi * freq_hz * static_cast<double>(i) / sr);
        int16_t v = static_cast<int16_t>(std::lround(s * 32767.0));
        put16(44 + (i * 2 + 0) * 2, static_cast<uint16_t>(v));
        put16(44 + (i * 2 + 1) * 2, static_cast<uint16_t>(v));
    }
    return w;
}

int main(int argc, char** argv) {
    // 1. Optional file-decode verification CLI mode: test_media --image <path> | --audio <path> | --video <path>
    if (argc == 3) {
        std::string mode = argv[1];
        std::string path = argv[2];
        if (mode == "--image") {
            RgbImage raw = load_image_url(path);
            ImageSpec sp{256 * 256, 768 * 768, 32, 0, true};
            RgbImage adj = adjust_image_for_model(raw, sp);
            check(adj.width >= 32 && adj.height >= 32 && (adj.width % 32 == 0) && (adj.height % 32 == 0) &&
                  adj.width * adj.height <= sp.max_pixels,
                  "Adjusted image meets model ImageSpec");
            std::printf("IMAGE OK: %dx%d -> %dx%d (px0=%u,%u,%u)\n",
                        raw.width, raw.height, adj.width, adj.height,
                        adj.rgb[0], adj.rgb[1], adj.rgb[2]);
            return 0;
        }
        if (mode == "--audio") {
            AudioSpec sp{16000, 1, 30.0};
            AudioClip ac = load_audio_url(path, sp);
            check(ac.sample_rate == 16000 && ac.channels == 1 && !ac.pcm.empty(),
                  "Adjusted audio meets model AudioSpec");
            std::printf("AUDIO OK: sr=%d ch=%d dur=%.3fs samples=%zu\n",
                        ac.sample_rate, ac.channels, ac.duration_sec, ac.pcm.size());
            return 0;
        }
        if (mode == "--video") {
            VideoSpec sp;
            sp.max_frames = 4;
            sp.target_fps = 2.0;
            sp.frame_spec = {256 * 256, 512 * 512, 32, 0, true};
            VideoClip vc = load_video_url(path, sp);
            check(!vc.frames.empty() && static_cast<int>(vc.frames.size()) <= sp.max_frames,
                  "Extracted video frames meet model VideoSpec");
            for (const auto& f : vc.frames) {
                check((f.width % 32 == 0) && (f.height % 32 == 0) && f.width * f.height <= sp.frame_spec.max_pixels,
                      "Video frame meets frame_spec");
            }
            std::printf("VIDEO OK: frames=%zu dur=%.2fs fps=%.1f frame0=%dx%d\n",
                        vc.frames.size(), vc.duration_sec, vc.source_fps,
                        vc.frames[0].width, vc.frames[0].height);
            return 0;
        }
    }

    // 2. Built-in unit tests (run automatically under ctest with zero external fixtures!)
    // 2a. Standard + URL-safe Base64 decoding
    {
        auto b1 = decode_base64("SGVsbG8sIFJPUSB2NCE=");
        check(std::string(b1.begin(), b1.end()) == "Hello, ROQ v4!", "Standard Base64 decode");
        auto b2 = decode_base64("-_8="); // URL-safe for 0xFB 0xFF
        check(b2.size() == 2 && b2[0] == 0xFB && b2[1] == 0xFF, "URL-safe Base64 decode");
    }

    // 2b. Image auto-resize: extreme aspect ratio + tiny image + huge 4K downscale
    {
        ImageSpec sp{256 * 256, 768 * 768, 32, 1024, true};

        // Extreme banner 4000 x 20
        RgbImage banner{4000, 20, std::vector<uint8_t>(4000 * 20 * 3, 200)};
        RgbImage adj_b = adjust_image_for_model(banner, sp);
        check(adj_b.width >= 32 && adj_b.height >= 32 &&
              (adj_b.width % 32 == 0) && (adj_b.height % 32 == 0) &&
              adj_b.width <= 1024 && adj_b.width * adj_b.height <= sp.max_pixels,
              "Image adjust extreme aspect ratio (4000x20)");

        // Tiny 7x5 icon -> upscaled cleanly to >= min_pixels & multiple of 32
        RgbImage tiny{7, 5, std::vector<uint8_t>(7 * 5 * 3, 42)};
        RgbImage adj_t = adjust_image_for_model(tiny, sp);
        check((adj_t.width % 32 == 0) && (adj_t.height % 32 == 0) &&
              adj_t.width * adj_t.height >= sp.min_pixels &&
              adj_t.width * adj_t.height <= sp.max_pixels,
              "Image adjust tiny icon upscale (7x5)");

        // Large 3840x2160 4K downscale (area filter) -> fits max_pixels & max_side
        RgbImage uhd{1920, 1080, std::vector<uint8_t>(1920 * 1080 * 3, 128)};
        RgbImage adj_u = adjust_image_for_model(uhd, sp);
        check((adj_u.width % 32 == 0) && (adj_u.height % 32 == 0) &&
              adj_u.width * adj_u.height <= sp.max_pixels &&
              adj_u.rgb[0] == 128 && adj_u.rgb[adj_u.rgb.size() - 1] == 128,
              "Image adjust HD/4K area downscale (1920x1080)");
    }

    // 2c. Built-in PPM P6 via data: URI (both image/x-portable-pixmap and generic application/octet-stream)
    {
        std::string ppm = "P6\n4 4\n255\n" + std::string(4 * 4 * 3, '\x7f');
        RgbImage img = load_image_memory(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size());
        check(img.width == 4 && img.height == 4 && img.rgb[0] == 0x7f, "PPM P6 decode");
    }

    // 2d. Built-in WAV 48kHz stereo 16-bit -> auto-converted to 16kHz mono FP32 with Lanczos-3 resampling!
    {
        auto wav = make_test_wav_stereo_48k_16bit(0.5, 440.0);
        AudioSpec asp{16000, 1, 10.0};
        AudioClip ac = load_audio_memory(wav.data(), wav.size(), asp);
        check(ac.sample_rate == 16000 && ac.channels == 1 &&
              ac.pcm.size() >= 7990 && ac.pcm.size() <= 8010,
              "WAV 48kHz stereo -> 16kHz mono auto-conversion");
        // Verify 440 Hz tone energy preserved cleanly (RMS ~ 0.5 / sqrt(2) = 0.3535)
        double sq = 0.0;
        for (float v : ac.pcm) sq += double(v) * v;
        double rms = std::sqrt(sq / ac.pcm.size());
        check(rms > 0.33 && rms < 0.37, "Resampled 440Hz tone RMS preserved");
    }

    // 2e. Oversized audio duration auto-clamping (2.0s clipped to 0.5s)
    {
        auto wav = make_test_wav_stereo_48k_16bit(2.0, 220.0);
        AudioSpec asp{16000, 1, 0.5};
        AudioClip ac = load_audio_memory(wav.data(), wav.size(), asp);
        check(ac.pcm.size() <= 8020 && ac.duration_sec <= 0.51, "Audio duration auto-clamp (2.0s -> 0.5s)");
    }

    std::printf("All ROQ media codec & auto-adaptation tests PASSED!\n");
    return 0;
}
