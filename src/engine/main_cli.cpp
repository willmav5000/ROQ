// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/lfm_multimodal.h"
#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include "roq/vision.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace roq;

static KVCodec parse_kv(const std::string& s) {
    if (s == "bf16") return KVCodec::BF16;
    if (s == "fp8")  return KVCodec::FP8;
    if (s == "kv4" || s == "roq-kv4") return KVCodec::ROQ_KV4;
    if (s == "kv3" || s == "roq-kv3") return KVCodec::ROQ_KV3;
    if (s == "kv2" || s == "roq-kv2") return KVCodec::ROQ_KV2;
    return KVCodec::ROQ_KV3;
}

int main(int argc, char** argv) {
    std::string model_path = "/mnt/models/roq/qwen4-35b-a3b-pro.roq";
    std::string bf16_ref_dir;
    std::string tok_path   = "/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json";
    bool tok_explicit = false;
    std::string vision_from_dir;
    std::string draft_from_dir;
    std::string lora_path;
    float lora_scale = 1.0f;
    bool no_vision = false;
    std::string prompt     = "Explain how AMD RDNA 4 Wave32 WMMA instructions accelerate quantized MoE inference.";
    std::vector<std::string> image_paths;
    std::vector<std::string> video_paths;
    std::vector<std::string> audio_paths;
    std::string audio_out_path;
    int tp = 2;
    bool tp_explicit = false;
    int pp = 1;
    int max_tokens = 256;
    int max_ctx = 1048576; // Full 1M Qwen4 context (dynamically grows from 16K -> 1M, guaranteed >= 250K!)
    float temperature = 0.0f;
    bool use_mtp = false;
    int mtp_steps = -1;
    bool thinking = false;
    KVCodec kvc = KVCodec::FP8;
    bool kv_explicit = false;
    ModelArch force_arch = ModelArch::UNKNOWN;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list-archs") {
            printf("Registered ROQ architectures (AMD gfx1201 native):\n");
            for (const auto& d : ModelRegistry::instance().list()) {
                printf("  %-14s [%-12s]  %s — %s\n",
                       d.name.c_str(), d.engine_ready ? "READY" : "PLUG-IN SLOT",
                       d.display_name.c_str(), d.summary.c_str());
            }
            return 0;
        }
        else if (a == "--arch" && i + 1 < argc) {
            force_arch = parse_model_arch(argv[++i]);
            if (force_arch == ModelArch::UNKNOWN) {
                fprintf(stderr, "Unknown --arch '%s'. Run --list-archs to see supported families.\n", argv[i]);
                return 1;
            }
        }
        else if ((a == "--model" || a == "--model-dir") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--bf16-ref" && i + 1 < argc) bf16_ref_dir = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) { tok_path = argv[++i]; tok_explicit = true; }
        else if (a == "--vision-from" && i + 1 < argc) vision_from_dir = argv[++i];
        else if (a == "--draft-from" && i + 1 < argc) draft_from_dir = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc) lora_scale = std::stof(argv[++i]);
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--video" && i + 1 < argc) video_paths.push_back(argv[++i]);
        else if (a == "--audio" && i + 1 < argc) audio_paths.push_back(argv[++i]);
        else if (a == "--audio-out" && i + 1 < argc) audio_out_path = argv[++i];
        else if (a == "--tp" && i + 1 < argc) { tp = std::stoi(argv[++i]); tp_explicit = true; }
        else if (a == "--pp" && i + 1 < argc) pp = std::max(1, std::stoi(argv[++i]));
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) { kvc = parse_kv(argv[++i]); kv_explicit = true; }
        else if (a == "--no-mtp") use_mtp = false;
        else if (a == "--mtp") {
            if (i + 1 < argc && argv[i + 1][0] == '0' && argv[i + 1][1] == '\0') {
                use_mtp = false;
                ++i;
            } else {
                use_mtp = true;
                if (i + 1 < argc && argv[i + 1][0] >= '1' && argv[i + 1][0] <= '9') {
                    const char* s = argv[i + 1];
                    bool all_digits = true;
                    for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') { all_digits = false; break; }
                    if (all_digits) {
                        int val = std::stoi(s);
                        if (val >= 1 && val <= 31) { mtp_steps = val; ++i; }
                    }
                }
            }
        }
        else if (a == "--mtp-steps" && i + 1 < argc) mtp_steps = std::stoi(argv[++i]);
        else if (a == "--thinking") thinking = true;
    }
    if (pp > 1 && !tp_explicit) tp = 1;
    if (bf16_ref_dir.empty()) {
        resolve_model_dir_args(model_path, tok_path, tok_explicit, draft_from_dir, vision_from_dir);
    } else if (!tok_explicit) {
        tok_path = bf16_ref_dir;
    }
    if (!kv_explicit && tp == 1 && pp == 1 && max_ctx > 262144) {
        // Auto-select near-lossless ROQ-KV4 (5.88 GB @ 1M ctx) on 1x R9700 so full 1M context fits all tiers!
        kvc = KVCodec::ROQ_KV4;
    }

    auto tok = TokenizerRegistry::open(tok_path);
    std::unique_ptr<IModelEngine> engine;
    if (!bf16_ref_dir.empty()) {
        int ref_ctx = std::min(max_ctx, 8192);
        engine = ModelRegistry::instance().open_bf16_reference(bf16_ref_dir, tp, ref_ctx, 256, force_arch);
    } else {
        int prefill_chunk = 2048;
        if (const char* e = std::getenv("ROQ_PREFILL_CHUNK")) {
            const int v = std::atoi(e);
            if (v >= 64) prefill_chunk = v;
        }
        engine = ModelRegistry::instance().open_roq(model_path, tp, kvc, max_ctx, prefill_chunk, force_arch, pp);
    }
    if ((!engine->has_vision() || !engine->has_audio()) && !no_vision &&
        (!image_paths.empty() || !video_paths.empty() || !audio_paths.empty() || !audio_out_path.empty() || !vision_from_dir.empty())) {
        std::string vdir = vision_from_dir;
        if (vdir.empty()) {
            std::error_code ec;
            std::filesystem::path tp_p(tok_path);
            if (std::filesystem::is_directory(tp_p, ec)) vdir = tp_p.string();
            else if (tp_p.has_parent_path()) vdir = tp_p.parent_path().string();
        }
        if (!vdir.empty()) engine->attach_vision_from_dir(vdir);
    }
    if (use_mtp && !engine->has_mtp()) {
        std::string mdir = !draft_from_dir.empty() ? draft_from_dir : vision_from_dir;
        if (mdir.empty()) {
            std::error_code ec;
            std::filesystem::path tp_p(tok_path);
            if (std::filesystem::is_directory(tp_p, ec)) mdir = tp_p.string();
            else if (tp_p.has_parent_path()) mdir = tp_p.parent_path().string();
        }
        if (!mdir.empty()) engine->attach_mtp_from_dir(mdir);
    }
    if (mtp_steps <= 0) mtp_steps = engine->default_mtp_steps();
    std::string lora_banner = "OFF";
    if (!lora_path.empty()) {
        std::string lora_name;
        std::string actual_path = lora_path;
        auto eq = lora_path.find('=');
        if (eq != std::string::npos && eq > 0 && lora_path.find('/', 0) > eq) {
            lora_name = lora_path.substr(0, eq);
            actual_path = lora_path.substr(eq + 1);
        } else {
            std::string trimmed = actual_path;
            while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
            std::filesystem::path lp(trimmed);
            lora_name = (lp.extension() == ".safetensors") ? lp.stem().string() : lp.filename().string();
            if (lora_name.empty()) lora_name = "default";
        }
        int matched = engine->load_lora_adapter(lora_name, actual_path, lora_scale);
        engine->set_active_lora(lora_name, 1.0f);
        char lbuf[160];
        std::snprintf(lbuf, sizeof(lbuf), "%s(%d mods, scale=%.3g, +%.3f GB)",
                      lora_name.c_str(), matched, lora_scale, engine->lora_vram_gb());
        lora_banner = lbuf;
    }
    const auto meta = engine->metadata();
    printf("[roq-cli] Loaded arch=%s (%s) | tokenizer=%s | vocab=%d | layers=%d | mtp=%s | vision=%s | audio=%s | lora=%s\n",
           meta.arch_name.c_str(), meta.model_name.c_str(), tok->format_name(),
           meta.vocab_size, meta.num_layers,
           (use_mtp && engine->has_mtp()) ? ("ON(k=" + std::to_string(mtp_steps) + ")").c_str()
                                          : (engine->has_mtp() ? "ready" : "OFF"),
           engine->has_vision() ? "ON" : "OFF",
           engine->has_audio() ? (engine->supports_audio_output() ? "ON(in+out)" : "ON(in)") : "OFF",
           lora_banner.c_str());

    std::vector<RgbImage> images;
    std::vector<VideoClip> videos;
    std::string media_prefix;
    const ImageSpec img_spec = engine->vision_image_spec();
    const std::string img_ph = engine->image_placeholder_text();
    const std::string vid_ph = engine->video_placeholder_text();
    for (const auto& ip : image_paths) {
        RgbImage raw = load_image_url(ip);
        RgbImage adj = adjust_image_for_model(raw, img_spec);
        printf("[roq-cli] Loaded image %s (%dx%d -> %dx%d)\n",
               ip.c_str(), raw.width, raw.height, adj.width, adj.height);
        images.push_back(std::move(adj));
        if (engine->has_vision()) media_prefix += img_ph;
    }
    VideoSpec vid_spec = engine->video_spec();
    if (!engine->supports_native_video()) vid_spec.frame_spec = img_spec;
    for (const auto& vp : video_paths) {
        VideoClip vc = load_video_url(vp, vid_spec);
        printf("[roq-cli] Loaded video %s (%.1fs @ %.1ffps -> %zu normalized frames)\n",
               vp.c_str(), vc.duration_sec, vc.source_fps, vc.frames.size());
        if (engine->supports_native_video()) {
            videos.push_back(std::move(vc));
            if (engine->has_vision()) media_prefix += vid_ph;
        } else {
            for (auto& fr : vc.frames) {
                images.push_back(std::move(fr));
                if (engine->has_vision()) media_prefix += img_ph;
            }
        }
    }
    const AudioSpec aud_spec = engine->audio_spec();
    const std::string aud_ph = engine->audio_placeholder_text();
    std::vector<AudioClip> audios;
    for (const auto& ap : audio_paths) {
        AudioClip ac = load_audio_url(ap, aud_spec);
        printf("[roq-cli] Loaded audio %s (%.2fs, %dHz %dch FP32)\n",
               ap.c_str(), ac.duration_sec, ac.sample_rate, ac.channels);
        if (engine->has_audio()) {
            audios.push_back(std::move(ac));
            media_prefix += aud_ph;
        } else {
            fprintf(stderr, "[roq-cli] Note: loaded model has no audio encoder; audio normalized but not injected.\n");
        }
    }

    std::string full_prompt = media_prefix.empty() ? prompt : (media_prefix + prompt);
    auto prompt_ids = tok->apply_chat_template({{"user", full_prompt}}, true, thinking);
    printf("\nPrompt (%zu text tokens, %zu images, %zu videos, %zu audios): %s\n---\n",
           prompt_ids.size(), images.size(), videos.size(), audios.size(), prompt.c_str());
    fflush(stdout);

    GenMetrics m{};
    auto on_tok = [&](int32_t id) {
        if (id == tok->eos_id() || id == tok->im_end_id()) return;
        std::string piece = tok->decode_token(id);
        fwrite(piece.data(), 1, piece.size(), stdout);
        fflush(stdout);
    };
    const bool want_aud_out = !audio_out_path.empty();
    AudioClip out_audio_clip;
    if (images.empty() && videos.empty() && audios.empty() && !want_aud_out) {
        engine->generate(prompt_ids, max_tokens, temperature, 0.95f, use_mtp, mtp_steps, on_tok, &m);
    } else {
        engine->generate_omni(prompt_ids, images, videos, audios, max_tokens, temperature, 0.95f,
                              use_mtp, mtp_steps, on_tok, &m, want_aud_out,
                              want_aud_out ? &out_audio_clip : nullptr);
    }
    if (want_aud_out && !out_audio_clip.pcm.empty()) {
        Lfm3SpeechDecoder::write_wav_file(audio_out_path, out_audio_clip);
        printf("\n[roq-cli] Wrote synthesized speech WAV: %s (%.2fs @ %d Hz)\n",
               audio_out_path.c_str(), out_audio_clip.duration_sec, out_audio_clip.sample_rate);
    }

    int pf_toks = (m.prefill_tokens > 0) ? m.prefill_tokens : m.prompt_tokens;
    double cache_pct = (m.prompt_tokens > 0) ? (100.0 * m.cached_tokens / m.prompt_tokens) : 0.0;
    char mtp_str[96];
    if (m.mtp_enabled) {
        if (m.mtp_verify_steps > 0) {
            double tok_per_step = static_cast<double>(m.mtp_accepted + m.mtp_verify_steps) / m.mtp_verify_steps;
            std::snprintf(mtp_str, sizeof(mtp_str), "%.1f%% (%d/%d, %.2f tok/step)",
                          m.mtp_accept_rate * 100.0, m.mtp_accepted, m.mtp_drafted, tok_per_step);
        } else {
            std::snprintf(mtp_str, sizeof(mtp_str), "0.0%% (0/0)");
        }
    } else {
        std::snprintf(mtp_str, sizeof(mtp_str), "off");
    }
    printf("\n---\n[Metrics] Prefill: %.1f tok/s (%d/%d tok, %.1f ms) | Decode: %.1f tok/s (%d tok, %.1f ms) | Cache: %.1f%% (%d/%d) | MTP: %s | VRAM: %.2f GB\n",
           m.prefill_tok_s, pf_toks, m.prompt_tokens, m.prefill_ms,
           m.decode_tok_s, m.generated_tokens, m.decode_ms,
           cache_pct, m.cached_tokens, m.prompt_tokens,
           mtp_str, m.vram_used_gb);
    return 0;
}
