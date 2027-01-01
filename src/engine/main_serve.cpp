// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/json.h"
#include "roq/lfm_multimodal.h"
#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include "roq/vision.h"
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace roq;

namespace {

std::atomic<bool> g_running{true};
std::atomic<int>  g_sig_count{0};
int               g_sig_pipe[2] = {-1, -1};

void sig_handler(int) {
    g_running.store(false, std::memory_order_release);
    if (g_sig_pipe[1] >= 0) {
        char b = 1;
        ssize_t r = ::write(g_sig_pipe[1], &b, 1);
        (void)r;
    }
    // Second Ctrl+C while already shutting down -> immediate exit so OS reclaims all VRAM/sockets!
    if (g_sig_count.fetch_add(1, std::memory_order_acq_rel) >= 1) {
        ::_exit(130);
    }
}

void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // No SA_RESTART so blocking syscalls unblock immediately
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
}

bool send_all(int fd, const std::string& s) {
    if (fd < 0) return false;
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool is_client_disconnected(int fd, bool check_rdhup) {
    if (fd < 0) return true;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
    if (check_rdhup) pfd.events |= POLLRDHUP;
#endif
    int pr = ::poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP)) return true;
#ifdef POLLRDHUP
    if (check_rdhup && (pfd.revents & POLLRDHUP)) {
        char tmp = 0;
        ssize_t n = ::recv(fd, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return true;
    }
#endif
    if (check_rdhup && (pfd.revents & POLLIN)) {
        char tmp = 0;
        ssize_t n = ::recv(fd, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return true;
    }
    return false;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Decode HTTP Transfer-Encoding: chunked body if used by a client
bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string hex = raw.substr(pos, crlf - pos);
        auto semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        size_t chunk_len = 0;
        try { chunk_len = std::stoull(hex, nullptr, 16); } catch (...) { return false; }
        pos = crlf + 2;
        if (chunk_len == 0) return true;
        if (pos + chunk_len + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len + 2;
    }
    return false;
}

// Infer JSON Schema primitive type (matching qwen4_detector.py)
std::string infer_schema_type(const Json& schema) {
    if (!schema.is_object()) return "";
    const Json& dt = schema.get("type");
    if (dt.is_string()) return to_lower_ascii(dt.as_string());
    if (dt.is_array()) {
        for (const auto& item : dt.as_array()) {
            if (item.is_string() && to_lower_ascii(item.as_string()) != "null") {
                return to_lower_ascii(item.as_string());
            }
        }
        return "null";
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        const Json& u = schema.get(uk);
        if (u.is_array()) {
            for (const auto& ch : u.as_array()) {
                std::string t = infer_schema_type(ch);
                if (!t.empty() && t != "null") return t;
            }
        }
    }
    if (schema.contains("properties")) return "object";
    if (schema.contains("items")) return "array";
    return "";
}

std::vector<ToolDef> parse_tools_json(const Json& req_json) {
    std::vector<ToolDef> out;
    const Json& tools = req_json.get("tools");
    if (!tools.is_array()) return out;
    for (const auto& t : tools.as_array()) {
        if (!t.is_object()) continue;
        Json canonical = Json::object();
        const Json* fn_ptr = nullptr;
        if (t.get("type").as_string() == "function" && t.get("function").is_object()) {
            canonical = t;
            fn_ptr = &t.get("function");
        } else if (t.get("function").is_object()) {
            canonical.set("type", "function");
            canonical.set("function", t.get("function"));
            fn_ptr = &t.get("function");
        } else {
            canonical.set("type", "function");
            canonical.set("function", t);
            fn_ptr = &t;
        }
        ToolDef td;
        td.name = fn_ptr->get("name").as_string();
        td.raw_json = canonical.dump();
        const Json& params = fn_ptr->get("parameters");
        const Json& props = params.get("properties");
        if (props.is_object()) {
            for (const auto& kv : props.as_object()) {
                std::string kind = infer_schema_type(kv.second);
                if (!kind.empty()) td.param_types[kv.first] = kind;
            }
        }
        out.push_back(std::move(td));
    }
    return out;
}

std::string encode_base64(const uint8_t* data, size_t len) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t b0 = data[i];
        uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kTab[v & 63] : '=');
    }
    return out;
}

std::vector<ChatMessage> parse_messages_json(const Json& req_json,
                                             std::vector<RgbImage>& out_images,
                                             std::vector<VideoClip>& out_videos,
                                             std::vector<AudioClip>& out_audio,
                                             bool model_has_vision,
                                             bool model_has_audio,
                                             bool model_native_video,
                                             const std::string& img_placeholder,
                                             const std::string& vid_placeholder,
                                             const std::string& aud_placeholder,
                                             const ImageSpec& img_spec,
                                             const VideoSpec& vid_spec,
                                             const AudioSpec& aud_spec,
                                             size_t& ignored_visual,
                                             size_t& ignored_audio) {
    ignored_visual = 0;
    ignored_audio = 0;
    std::vector<ChatMessage> msgs;
    const Json& arr = req_json.get("messages");
    if (!arr.is_array()) return msgs;

    auto extract_media_source = [](const Json& part, const char* primary_key, const char* alt_key,
                                   std::string& b64_inline, std::string& url) {
        b64_inline.clear();
        url.clear();
        const Json& pri = part.get(primary_key);
        if (pri.is_object()) {
            if (pri.get("data").is_string() && !pri.get("data").as_string().empty()) b64_inline = pri.get("data").as_string();
            if (pri.get("url").is_string() && !pri.get("url").as_string().empty()) url = pri.get("url").as_string();
        } else if (pri.is_string()) {
            url = pri.as_string();
        }
        const Json& src = part.get("source");
        if (src.is_object()) {
            std::string stype = src.get("type").as_string();
            if (b64_inline.empty() && stype == "base64" && src.get("data").is_string() && !src.get("data").as_string().empty()) {
                b64_inline = src.get("data").as_string();
            } else if (url.empty() && src.get("url").is_string()) {
                url = src.get("url").as_string();
            }
        }
        if (b64_inline.empty()) {
            if (part.get("data").is_string() && !part.get("data").as_string().empty()) b64_inline = part.get("data").as_string();
            else if (part.get("b64_json").is_string() && !part.get("b64_json").as_string().empty()) b64_inline = part.get("b64_json").as_string();
        }
        if (url.empty()) {
            if (part.get("url").is_string() && !part.get("url").as_string().empty()) url = part.get("url").as_string();
            else if (alt_key && part.get(alt_key).is_string() && !part.get(alt_key).as_string().empty()) url = part.get(alt_key).as_string();
        }
    };

    for (const auto& m : arr.as_array()) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        cm.role = m.get("role").as_string();
        if (cm.role.empty()) cm.role = "user";

        const Json& content = m.get("content");
        if (content.is_string()) {
            cm.content = content.as_string();
        } else if (content.is_array()) {
            for (const auto& part : content.as_array()) {
                if (part.is_string()) {
                    cm.content += part.as_string();
                } else if (part.is_object()) {
                    std::string ptype = part.get("type").as_string();
                    if (ptype == "text" || ptype == "input_text") {
                        cm.content += part.get("text").as_string();
                    } else if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                        if (!model_has_vision) {
                            ++ignored_visual;
                            continue;
                        }
                        std::string b64_inline, url;
                        extract_media_source(part, "image_url", "image", b64_inline, url);
                        try {
                            RgbImage raw;
                            if (!b64_inline.empty()) {
                                if (b64_inline.rfind("data:", 0) == 0) {
                                    raw = load_image_url(b64_inline);
                                } else {
                                    auto bytes = decode_base64(b64_inline);
                                    raw = load_image_memory(bytes.data(), bytes.size());
                                }
                            } else if (!url.empty()) {
                                raw = load_image_url(url);
                            } else {
                                continue;
                            }
                            out_images.push_back(adjust_image_for_model(raw, img_spec));
                            cm.content += img_placeholder;
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[roq-serve] Image decode warning: %s\n", ex.what());
                        }
                    } else if (ptype == "video_url" || ptype == "video" || ptype == "input_video") {
                        if (!model_has_vision) {
                            ++ignored_visual;
                            continue;
                        }
                        std::string b64_inline, url;
                        extract_media_source(part, "video_url", "video", b64_inline, url);
                        try {
                            VideoSpec vs = vid_spec;
                            if (!model_native_video) vs.frame_spec = img_spec;
                            VideoClip vc;
                            if (!b64_inline.empty()) {
                                if (b64_inline.rfind("data:", 0) == 0) {
                                    vc = load_video_url(b64_inline, vs);
                                } else {
                                    auto bytes = decode_base64(b64_inline);
                                    vc = load_video_memory(bytes.data(), bytes.size(), vs);
                                }
                            } else if (!url.empty()) {
                                vc = load_video_url(url, vs);
                            } else {
                                continue;
                            }
                            if (model_native_video) {
                                out_videos.push_back(std::move(vc));
                                cm.content += vid_placeholder;
                            } else {
                                for (auto& fr : vc.frames) {
                                    out_images.push_back(std::move(fr));
                                    cm.content += img_placeholder;
                                }
                            }
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[roq-serve] Video decode warning: %s\n", ex.what());
                        }
                    } else if (ptype == "input_audio" || ptype == "audio_url" || ptype == "audio") {
                        if (!model_has_audio) {
                            ++ignored_audio;
                            continue;
                        }
                        std::string b64_inline, url;
                        extract_media_source(part, (ptype == "input_audio") ? "input_audio" : "audio_url",
                                             "audio", b64_inline, url);
                        try {
                            if (!b64_inline.empty()) {
                                if (b64_inline.rfind("data:", 0) == 0) {
                                    out_audio.push_back(load_audio_url(b64_inline, aud_spec));
                                } else {
                                    auto bytes = decode_base64(b64_inline);
                                    out_audio.push_back(load_audio_memory(bytes.data(), bytes.size(), aud_spec));
                                }
                            } else if (!url.empty()) {
                                out_audio.push_back(load_audio_url(url, aud_spec));
                            } else {
                                continue;
                            }
                            cm.content += aud_placeholder;
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[roq-serve] Audio decode warning: %s\n", ex.what());
                        }
                    }
                }
            }
        } else if (!content.is_null()) {
            cm.content = content.dump();
        }

        if (m.contains("reasoning_content") && m.get("reasoning_content").is_string()) {
            cm.reasoning_content = m.get("reasoning_content").as_string();
        } else if (m.contains("reasoning") && m.get("reasoning").is_string()) {
            cm.reasoning_content = m.get("reasoning").as_string();
        }
        if (m.contains("tool_call_id") && m.get("tool_call_id").is_string()) {
            cm.tool_call_id = m.get("tool_call_id").as_string();
        }
        const Json& tcs = m.get("tool_calls");
        if (tcs.is_array()) {
            for (const auto& tc_j : tcs.as_array()) {
                if (!tc_j.is_object()) continue;
                ToolCall tc;
                tc.id = tc_j.get("id").as_string();
                const Json& fn = tc_j.get("function");
                if (fn.is_object()) {
                    tc.name = fn.get("name").as_string();
                    const Json& args = fn.get("arguments");
                    tc.arguments_json = args.is_string() ? args.as_string() : args.dump();
                } else {
                    tc.name = tc_j.get("name").as_string();
                    const Json& args = tc_j.get("arguments");
                    tc.arguments_json = args.is_string() ? args.as_string() : args.dump();
                }
                if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

size_t partial_tag_suffix(const std::string& buf, const std::string& tag) {
    size_t max_len = std::min(buf.size(), tag.size() - 1);
    for (size_t sz = max_len; sz > 0; --sz) {
        if (tag.compare(0, sz, buf, buf.size() - sz, sz) == 0) return sz;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = "/mnt/models/roq/qwen4-35b-a3b-max.roq";
    std::string bf16_ref_dir;
    std::string tok_path   = "/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json";
    bool tok_explicit = false;
    std::string vision_from_dir;
    std::string draft_from_dir;
    std::vector<std::pair<std::string, std::string>> lora_specs; // (name, path)
    float default_lora_scale = 1.0f;
    bool no_vision = false;
    std::string model_name;
    bool model_name_explicit = false;
    std::string host = "127.0.0.1";
    int port = 8090;
    int tp = 2;
    bool tp_explicit = false;
    int pp = 1;
    int max_ctx = 1048576;
    int max_batch = 16;
    int default_max_tokens = 32768;
    bool use_mtp = false;
    int mtp_steps = -1;
    int prefix_cache_slots = -1; // -1 = auto (1 slot if VRAM > 45 GB else 4 slots), 0 = disabled
    bool default_thinking = false;
    KVCodec kvc = KVCodec::FP8;
    bool kv_explicit = false;
    std::string api_key;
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
        else if (a == "--lora" && i + 1 < argc) {
            std::string spec = argv[++i];
            std::string lname, lpath = spec;
            auto eq = spec.find('=');
            if (eq != std::string::npos && eq > 0 && spec.find('/', 0) > eq) {
                lname = spec.substr(0, eq);
                lpath = spec.substr(eq + 1);
            } else {
                std::string trimmed = lpath;
                while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
                std::filesystem::path lp(trimmed);
                lname = (lp.extension() == ".safetensors") ? lp.stem().string() : lp.filename().string();
                if (lname.empty()) lname = "lora-" + std::to_string(lora_specs.size() + 1);
            }
            lora_specs.emplace_back(std::move(lname), std::move(lpath));
        }
        else if (a == "--lora-scale" && i + 1 < argc) default_lora_scale = std::stof(argv[++i]);
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--name" && i + 1 < argc) { model_name = argv[++i]; model_name_explicit = true; }
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--tp" && i + 1 < argc) { tp = std::stoi(argv[++i]); tp_explicit = true; }
        else if (a == "--pp" && i + 1 < argc) pp = std::max(1, std::stoi(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--max-batch" && i + 1 < argc) max_batch = std::max(1, std::min(64, std::stoi(argv[++i])));
        else if (a == "--max-tokens" && i + 1 < argc) default_max_tokens = std::max(1, std::stoi(argv[++i]));
        else if (a == "--thinking") default_thinking = true;
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--api-key-file" && i + 1 < argc) {
            std::ifstream kf(argv[++i]);
            if (kf && std::getline(kf, api_key)) {
                while (!api_key.empty() && (api_key.back() == '\r' || api_key.back() == '\n' || api_key.back() == ' ')) {
                    api_key.pop_back();
                }
            } else {
                fprintf(stderr, "Failed to read API key file: %s\n", argv[i]);
                return 1;
            }
        }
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
        else if (a == "--prefix-cache-slots" && i + 1 < argc) prefix_cache_slots = std::max(0, std::stoi(argv[++i]));
        else if (a == "--no-prefix-cache") prefix_cache_slots = 0;
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            kv_explicit = true;
            if (kv == "bf16") kvc = KVCodec::BF16;
            else if (kv == "fp8") kvc = KVCodec::FP8;
            else if (kv == "kv4") kvc = KVCodec::ROQ_KV4;
            else if (kv == "kv2") kvc = KVCodec::ROQ_KV2;
            else kvc = KVCodec::ROQ_KV3;
        }
    }
    if (pp > 1 && !tp_explicit) tp = 1;
    if (bf16_ref_dir.empty()) {
        resolve_model_dir_args(model_path, tok_path, tok_explicit, draft_from_dir, vision_from_dir);
    } else if (!tok_explicit) {
        tok_path = bf16_ref_dir;
    }
    if (!kv_explicit && tp == 1 && pp == 1 && max_ctx > 262144) {
        kvc = KVCodec::ROQ_KV4;
    }

    if (::pipe(g_sig_pipe) == 0) {
        for (int i = 0; i < 2; ++i) {
            int fl = ::fcntl(g_sig_pipe[i], F_GETFL, 0);
            if (fl >= 0) ::fcntl(g_sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
            ::fcntl(g_sig_pipe[i], F_SETFD, FD_CLOEXEC);
        }
    }
    install_signal_handlers();

    auto tok = TokenizerRegistry::open(tok_path);
    if (!tok) {
        fprintf(stderr, "Failed to load tokenizer: %s\n", tok_path.c_str());
        return 1;
    }
    std::unique_ptr<IModelEngine> engine;
    if (!bf16_ref_dir.empty()) {
        engine = ModelRegistry::instance().open_bf16_reference(bf16_ref_dir, tp, std::min(max_ctx, 16384), 256, force_arch);
        if (!kv_explicit) kvc = KVCodec::BF16;
    } else {
        engine = ModelRegistry::instance().open_roq(model_path, tp, kvc, max_ctx, 2048, force_arch, pp);
    }
    // Auto-attach vision/video weights from SafeTensors dir if .roq omits packed vision tensors!
    if (!engine->has_vision() && !no_vision) {
        std::string vdir = vision_from_dir;
        if (vdir.empty()) {
            std::error_code ec;
            std::filesystem::path tp_p(tok_path);
            if (std::filesystem::is_directory(tp_p, ec)) vdir = tp_p.string();
            else if (tp_p.has_parent_path()) vdir = tp_p.parent_path().string();
        }
        if (!vdir.empty()) engine->attach_vision_from_dir(vdir);
    }
    // Auto-attach MTP / DFly2.1 / DFlash-2 draft weights from SafeTensors dir if .roq omits them!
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
    // Re-install signal handlers AFTER ROCm/HSA init in case runtime modified signal dispositions,
    // and abort cleanly if Ctrl+C arrived during model loading!
    install_signal_handlers();
    if (!g_running.load(std::memory_order_acquire)) {
        printf("\n[roq-serve] Interrupted during load — unloading model from VRAM...\n");
        fflush(stdout);
        engine.reset();
        printf("[roq-serve] Unloaded cleanly.\n");
        fflush(stdout);
        return 0;
    }
    const auto meta = engine->metadata();
    if (!model_name_explicit) {
        if (!meta.model_name.empty()) {
            std::string slug = "roq-";
            for (char c : meta.model_name) {
                if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-' || c == '_')
                    slug.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                else if (slug.back() != '-') slug.push_back('-');
            }
            model_name = slug;
        } else {
            model_name = "roq-" + meta.arch_name;
        }
    }
    const bool is_tekken = (std::string(tok->format_name()).find("tekken") != std::string::npos);

    // Load any requested unmodified PEFT LoRA / rsLoRA adapters into GPU memory for <0.05 ms hot-swapping
    std::vector<std::string> loaded_loras;
    std::unordered_set<std::string> loaded_lora_set;
    for (const auto& [lname, lpath] : lora_specs) {
        int matched = engine->load_lora_adapter(lname, lpath, default_lora_scale);
        if (loaded_lora_set.insert(lname).second) {
            loaded_loras.push_back(lname);
        }
        printf("[roq-serve] Loaded LoRA '%s' from %s (%d modules, scale=%.3g)\n",
               lname.c_str(), lpath.c_str(), matched, default_lora_scale);
        fflush(stdout);
    }
    engine->set_active_lora("", 1.0f);
    const double lora_vram_gb = engine->lora_vram_gb();
    const double vram_gb = engine->vram_used_gb();
    if (prefix_cache_slots < 0) {
        prefix_cache_slots = (vram_gb > 45.0) ? 1 : 4;
    }

    // Startup HIP Graph & Prefill Kernel Pre-Warming BEFORE ::listen() so /health only succeeds
    // once ALL prefill (T=64), decode, stochastic, and MTP HIP Graphs + scratch buffers are warm!
    std::unique_ptr<ISequenceState> prewarmed_state;
    if (g_running.load(std::memory_order_acquire)) {
        auto tw0 = std::chrono::steady_clock::now();
        prewarmed_state = engine->create_sequence_state(max_ctx, kvc);
        if (prewarmed_state) {
            std::vector<int32_t> warm_prompt(64, 4);
            for (int i = 0; i < 64; ++i) warm_prompt[i] = 1 + (i % 16);
            const bool mtp_ok = (use_mtp && engine->has_mtp());
            // Warm T=64 prefill (Grouped MoE + Chunk16 GDP + WMMA) + greedy (temp=0) decode/MTP graphs
            engine->generate_with_state(warm_prompt, *prewarmed_state, 0, 4, 0.0f, 0.95f, mtp_ok, mtp_steps);
            prewarmed_state->reset_state();
            // Warm stochastic (temp=0.7) decode/MTP graphs
            std::vector<int32_t> short_prompt = {1, 2, 3, 4};
            engine->generate_with_state(short_prompt, *prewarmed_state, 0, 4, 0.7f, 0.95f, mtp_ok, mtp_steps);
            prewarmed_state->reset_state();
            if (mtp_ok) {
                engine->generate_with_state(short_prompt, *prewarmed_state, 0, 2, 0.0f, 0.95f, false, 1);
                prewarmed_state->reset_state();
                engine->generate_with_state(short_prompt, *prewarmed_state, 0, 2, 0.7f, 0.95f, false, 1);
                prewarmed_state->reset_state();
            }
            double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            printf("[roq-serve] Pre-warmed HIP Graphs & Prefill Kernels (greedy + stochastic%s) in %.1f ms\n",
                   mtp_ok ? " + MTP" : "", warm_ms);
            fflush(stdout);
        }
    }

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    ::listen(server_fd, 128);
    const int max_spec_b = (use_mtp && engine->has_mtp()) ? engine->max_spec_batch_size() : 0;
    const bool use_spec_batch = (max_spec_b >= 2);
    std::string mtp_banner = (use_mtp && engine->has_mtp())
                                 ? (use_spec_batch
                                        ? ("ON(k=" + std::to_string(mtp_steps) + ", B=1.." + std::to_string(max_spec_b) + ")")
                                        : ("ON(k=" + std::to_string(mtp_steps) + ")"))
                                 : "OFF";
    std::string cache_banner = (prefix_cache_slots > 0)
                                   ? ("ON(" + std::to_string(prefix_cache_slots) + " slots)")
                                   : "OFF";
    std::string aud_banner = engine->has_audio()
                                 ? (engine->supports_audio_output() ? "ON(in+out)" : "ON(in)")
                                 : "OFF";
    std::string lora_banner = "OFF";
    if (!loaded_loras.empty()) {
        lora_banner = std::to_string(loaded_loras.size()) + " [";
        for (size_t i = 0; i < loaded_loras.size(); ++i) {
            if (i > 0) lora_banner += ",";
            lora_banner += loaded_loras[i];
        }
        char lvbuf[48];
        std::snprintf(lvbuf, sizeof(lvbuf), "] (+%.3f GB)", lora_vram_gb);
        lora_banner += lvbuf;
    }
    printf("[roq-serve] Listening on http://%s:%d/v1 (arch=%s, model=%s, TP=%d, PP=%d, max_ctx=%d, max_batch=%d, MTP=%s, Vision=%s, Audio=%s, LoRA=%s, PrefixCache=%s, Auth=%s, VRAM=%.2f GB)\n",
           host.c_str(), port, meta.arch_name.c_str(), model_name.c_str(), engine->tp_size(), engine->pp_size(), max_ctx, max_batch,
           mtp_banner.c_str(), engine->has_vision() ? (engine->supports_native_video() ? "ON(img+video)" : "ON") : "OFF",
           aud_banner.c_str(), lora_banner.c_str(), cache_banner.c_str(), api_key.empty() ? "OFF" : "Bearer", vram_gb);
    fflush(stdout);

    const std::string cors_hdr =
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n";

    struct ServeRequest {
        int cfd = -1;
        uint64_t req_id = 0;
        bool is_chat = true;
        std::string response_model;
        std::string lora_name;
        float lora_scale = 1.0f;
        std::vector<int32_t> prompt_ids;
        int checkpoint_pos = -1;
        std::vector<RgbImage> images;
        std::vector<VideoClip> videos;
        std::vector<AudioClip> audio_clips;
        bool want_audio_out = false;
        AudioClip out_audio;
        std::vector<ToolDef> tools;
        std::vector<std::string> stop_seqs;
        int max_tokens = 256;
        float temp = 0.0f;
        float top_p = 0.95f;
        uint64_t rng_seed = 42ULL;
        bool stream = false;
        bool thinking_on = false;

        // Live continuous-batching decode state & telemetry
        std::unique_ptr<ISequenceState> state;
        std::vector<int32_t> fed_tokens;
        int32_t last_tok = 0;
        int generated = 0;
        int cached_tokens = 0;
        int prefill_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double prefill_tok_s = 0.0;
        double decode_tok_s = 0.0;
        bool has_engine_metrics = false;
        bool mtp_used = false;
        int mtp_drafted = 0;
        int mtp_accepted = 0;
        int mtp_verify_steps = 0;
        double mtp_accept_rate = 0.0;
        int peak_batch = 1;
        std::chrono::steady_clock::time_point dec_t0{};
        std::string accum_text;
        bool sse_headers_sent = false;
        bool sse_role_sent = false;
        bool hit_eos_or_stop = false;
        bool is_http11 = true;
        bool client_disconnected = false;

        // Streaming state for <think>...</think>, <tool_call>...</tool_call>, and Muse-Glimmer headers
        bool in_thinking = false;
        bool in_tool_call = false;
        bool mg_in_header = false;
        std::string stream_buf;
        int emitted_tool_calls = 0;
    };

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::unique_ptr<ServeRequest>> pending_q;
    std::atomic<uint64_t> total_reqs{0};
    std::atomic<uint64_t> total_prompt_toks{0};
    std::atomic<uint64_t> total_cached_toks{0};
    std::atomic<uint64_t> total_gen_toks{0};
    std::atomic<uint64_t> total_mtp_drafted{0};
    std::atomic<uint64_t> total_mtp_accepted{0};
    std::atomic<uint64_t> total_mtp_verify_steps{0};
    std::atomic<int> active_batch_size{0};
    std::atomic<int> prefix_cache_used{0};
    std::atomic<double> last_prefill_tok_s{0.0};
    std::atomic<double> last_decode_tok_s{0.0};
    std::mutex active_lora_mu;
    std::string active_lora_snapshot;

    auto set_engine_lora = [&](const std::string& lname, float lscale) {
        const float eff_scale = lname.empty() ? 1.0f : lscale;
        engine->set_active_lora(lname, eff_scale);
        std::lock_guard<std::mutex> lk(active_lora_mu);
        active_lora_snapshot = lname;
    };
    auto lora_matches = [](const std::string& a_name, float a_scale,
                           const std::string& b_name, float b_scale) -> bool {
        if (a_name != b_name) return false;
        return a_name.empty() || std::fabs(a_scale - b_scale) < 1e-5f;
    };

    auto ensure_sse_headers = [&](ServeRequest& r) {
        if (!r.sse_headers_sent) {
            if (!send_all(r.cfd, "HTTP/1.1 200 OK\r\n" + cors_hdr +
                                 "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")) {
                r.client_disconnected = true;
                r.hit_eos_or_stop = true;
            }
            r.sse_headers_sent = true;
        }
    };

    auto send_sse_delta = [&](ServeRequest& r, Json delta, const char* finish_reason = nullptr,
                              const Json* usage = nullptr) {
        if (r.client_disconnected) return;
        ensure_sse_headers(r);
        if (r.client_disconnected) return;
        if (!r.sse_role_sent && r.is_chat) {
            delta.set("role", "assistant");
            r.sse_role_sent = true;
        }
        Json choice = Json::object();
        choice.set("index", 0);
        if (r.is_chat) choice.set("delta", std::move(delta));
        else           choice.set("text", delta.get("content").as_string());
        choice.set("finish_reason", finish_reason ? Json(finish_reason) : Json(nullptr));

        Json choices = Json::array();
        choices.push_back(std::move(choice));

        Json chunk = Json::object();
        chunk.set("id", "roq-" + std::to_string(r.req_id));
        chunk.set("object", r.is_chat ? "chat.completion.chunk" : "text_completion");
        chunk.set("model", r.response_model.empty() ? model_name : r.response_model);
        chunk.set("choices", std::move(choices));
        if (usage) {
            chunk.set("usage", *usage);
        }
        if (!send_all(r.cfd, "data: " + chunk.dump() + "\n\n")) {
            r.client_disconnected = true;
            r.hit_eos_or_stop = true;
        }
    };

    auto flush_stream_buffer = [&](ServeRequest& r, bool is_final) {
        if (!r.is_chat) {
            if (!r.stream_buf.empty()) {
                Json d = Json::object();
                d.set("content", r.stream_buf);
                send_sse_delta(r, std::move(d));
                r.stream_buf.clear();
            }
            return;
        }

        // 1. Handle reasoning_content while inside <think>...</think> (Qwen), [THINK]...[/THINK] (Mistral-5),
        //    <|message_model|><|content_thinking|>...<|end_message|> (Inkling-2),
        //    or <|start|>assistant to=self<|message|>...<|eom|> (Muse-Glimmer)
        if (meta.arch == ModelArch::MUSE_GLIMMER) {
            const std::string kStart = "<|start|>";
            const std::string kMsg   = "<|message|>";
            const std::string kEom   = "<|eom|>";
            const std::string kEot   = "<|eot|>";
            const std::string kEos   = "<|end_of_text|>";
            for (const auto& stg : {kEot, kEos}) {
                size_t p = r.stream_buf.find(stg);
                if (p != std::string::npos) r.stream_buf.erase(p, stg.size());
            }
            while (!r.stream_buf.empty()) {
                if (r.mg_in_header) {
                    size_t mp = r.stream_buf.find(kMsg);
                    if (mp != std::string::npos) {
                        std::string hdr = r.stream_buf.substr(0, mp);
                        r.stream_buf.erase(0, mp + kMsg.size());
                        r.mg_in_header = false;
                        if (hdr.find("to=self") != std::string::npos) {
                            r.in_thinking = true;
                        } else if (hdr.find("to=user") == std::string::npos &&
                                   hdr.find("to=commentary") == std::string::npos &&
                                   hdr.find("to=") != std::string::npos) {
                            r.in_tool_call = true;
                        }
                        continue;
                    }
                    if (!is_final && r.stream_buf.size() < 128) break;
                    // Fallback if final or unexpectedly long without <|message|>
                    r.mg_in_header = false;
                }
                if (r.in_thinking) {
                    size_t em = r.stream_buf.find(kEom);
                    size_t st = r.stream_buf.find(kStart);
                    size_t end_t = std::min(em, st);
                    if (end_t != std::string::npos) {
                        std::string part = r.stream_buf.substr(0, end_t);
                        if (!part.empty()) {
                            Json d = Json::object();
                            d.set("reasoning_content", part);
                            send_sse_delta(r, std::move(d));
                        }
                        if (end_t == em) r.stream_buf.erase(0, em + kEom.size());
                        else             r.stream_buf.erase(0, st);
                        r.in_thinking = false;
                        r.mg_in_header = true;
                        continue;
                    }
                    size_t keep = is_final ? 0 : std::max(partial_tag_suffix(r.stream_buf, kEom),
                                                          partial_tag_suffix(r.stream_buf, kStart));
                    if (r.stream_buf.size() > keep) {
                        std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                        r.stream_buf.erase(0, emit.size());
                        Json d = Json::object();
                        d.set("reasoning_content", emit);
                        send_sse_delta(r, std::move(d));
                    }
                    break;
                }
                if (r.in_tool_call) {
                    size_t em = r.stream_buf.find(kEom);
                    size_t at_end = r.stream_buf.find("</atem:function_calls>");
                    if (em != std::string::npos || at_end != std::string::npos || is_final) {
                        size_t end_i = (em != std::string::npos) ? (em + kEom.size())
                                       : (at_end != std::string::npos ? (at_end + 22) : r.stream_buf.size());
                        std::string block = r.stream_buf.substr(0, end_i);
                        r.stream_buf.erase(0, end_i);
                        r.in_tool_call = false;
                        if (em != std::string::npos) r.mg_in_header = true;
                        auto parsed = tok->parse_assistant_response(block, r.tools);
                        for (const auto& tc : parsed.tool_calls) {
                            int idx = r.emitted_tool_calls++;
                            Json fn = Json::object();
                            fn.set("name", tc.name);
                            fn.set("arguments", tc.arguments_json);
                            Json item = Json::object();
                            item.set("index", idx);
                            item.set("id", "call_roq_" + std::to_string(r.req_id) + "_" + std::to_string(idx));
                            item.set("type", "function");
                            item.set("function", std::move(fn));
                            Json tcs = Json::array();
                            tcs.push_back(std::move(item));
                            Json d = Json::object();
                            d.set("tool_calls", std::move(tcs));
                            send_sse_delta(r, std::move(d));
                        }
                        continue;
                    }
                    break;
                }
                if (r.stream_buf.find("<atem:function_calls>") == 0) {
                    r.in_tool_call = true;
                    continue;
                }
                size_t p_st = r.stream_buf.find(kStart);
                size_t p_em = r.stream_buf.find(kEom);
                size_t p_at = r.stream_buf.find("<atem:function_calls>");
                size_t earliest = std::min({p_st, p_em, p_at});
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        Json d = Json::object();
                        d.set("content", r.stream_buf.substr(0, earliest));
                        send_sse_delta(r, std::move(d));
                    }
                    if (earliest == p_em) {
                        r.stream_buf.erase(0, earliest + kEom.size());
                        r.mg_in_header = true;
                    } else if (earliest == p_st) {
                        r.stream_buf.erase(0, earliest);
                        r.mg_in_header = true;
                    } else {
                        r.stream_buf.erase(0, earliest);
                    }
                    continue;
                }
                size_t keep = is_final ? 0 : std::max({
                    partial_tag_suffix(r.stream_buf, kStart),
                    partial_tag_suffix(r.stream_buf, kEom),
                    partial_tag_suffix(r.stream_buf, kEot),
                    partial_tag_suffix(r.stream_buf, "<atem:function_calls>")
                });
                if (r.stream_buf.size() > keep) {
                    std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                    r.stream_buf.erase(0, emit.size());
                    Json d = Json::object();
                    d.set("content", emit);
                    send_sse_delta(r, std::move(d));
                }
                break;
            }
            return;
        }

        if (meta.arch == ModelArch::INKLING2) {
            const std::string kMsgModel  = "<|message_model|>";
            const std::string kThink     = "<|content_thinking|>";
            const std::string kText      = "<|content_text|>";
            const std::string kToolJson  = "<|content_invoke_tool_json|>";
            const std::string kEndMsg    = "<|end_message|>";
            const std::string kEndSample = "<|content_model_end_sampling|>";

            // Strip any <|content_model_end_sampling|>
            size_t es = r.stream_buf.find(kEndSample);
            if (es != std::string::npos) r.stream_buf.erase(es, kEndSample.size());

            while (!r.stream_buf.empty()) {
                if (r.in_thinking) {
                    size_t em = r.stream_buf.find(kEndMsg);
                    if (em != std::string::npos) {
                        std::string part = r.stream_buf.substr(0, em);
                        if (!part.empty()) {
                            Json d = Json::object();
                            d.set("reasoning_content", part);
                            send_sse_delta(r, std::move(d));
                        }
                        r.stream_buf.erase(0, em + kEndMsg.size());
                        r.in_thinking = false;
                        continue;
                    }
                    size_t keep = is_final ? 0 : partial_tag_suffix(r.stream_buf, kEndMsg);
                    if (r.stream_buf.size() > keep) {
                        std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                        r.stream_buf.erase(0, emit.size());
                        Json d = Json::object();
                        d.set("reasoning_content", emit);
                        send_sse_delta(r, std::move(d));
                    }
                    break;
                }
                if (r.in_tool_call) {
                    size_t em = r.stream_buf.find(kEndMsg);
                    if (em != std::string::npos || is_final) {
                        size_t end_i = (em != std::string::npos) ? (em + kEndMsg.size()) : r.stream_buf.size();
                        std::string block = kMsgModel + r.stream_buf.substr(0, end_i);
                        r.stream_buf.erase(0, end_i);
                        r.in_tool_call = false;
                        auto parsed = tok->parse_assistant_response(block, r.tools);
                        for (const auto& tc : parsed.tool_calls) {
                            int idx = r.emitted_tool_calls++;
                            Json fn = Json::object();
                            fn.set("name", tc.name);
                            fn.set("arguments", tc.arguments_json);
                            Json item = Json::object();
                            item.set("index", idx);
                            item.set("id", "call_roq_" + std::to_string(r.req_id) + "_" + std::to_string(idx));
                            item.set("type", "function");
                            item.set("function", std::move(fn));
                            Json tcs = Json::array();
                            tcs.push_back(std::move(item));
                            Json d = Json::object();
                            d.set("tool_calls", std::move(tcs));
                            send_sse_delta(r, std::move(d));
                        }
                        continue;
                    }
                    break;
                }
                // Check for control tag openings
                size_t p_mm = r.stream_buf.find(kMsgModel);
                size_t p_th = r.stream_buf.find(kThink);
                size_t p_tx = r.stream_buf.find(kText);
                size_t p_tl = r.stream_buf.find(kToolJson);
                size_t p_em = r.stream_buf.find(kEndMsg);
                size_t earliest = std::min({p_mm, p_th, p_tx, p_tl, p_em});
                if (earliest != std::string::npos) {
                    if (earliest > 0 && earliest != p_tl) {
                        Json d = Json::object();
                        d.set("content", r.stream_buf.substr(0, earliest));
                        send_sse_delta(r, std::move(d));
                    }
                    if (earliest == p_mm) {
                        r.stream_buf.erase(0, earliest + kMsgModel.size());
                    } else if (earliest == p_th) {
                        r.stream_buf.erase(0, earliest + kThink.size());
                        r.in_thinking = true;
                    } else if (earliest == p_tx) {
                        r.stream_buf.erase(0, earliest + kText.size());
                    } else if (earliest == p_tl) {
                        r.in_tool_call = true;
                    } else if (earliest == p_em) {
                        r.stream_buf.erase(0, earliest + kEndMsg.size());
                    }
                    continue;
                }
                size_t keep = is_final ? 0 : std::max({
                    partial_tag_suffix(r.stream_buf, kMsgModel),
                    partial_tag_suffix(r.stream_buf, kThink),
                    partial_tag_suffix(r.stream_buf, kText),
                    partial_tag_suffix(r.stream_buf, kToolJson),
                    partial_tag_suffix(r.stream_buf, kEndMsg),
                    partial_tag_suffix(r.stream_buf, kEndSample)
                });
                if (r.stream_buf.size() > keep) {
                    std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                    r.stream_buf.erase(0, emit.size());
                    Json d = Json::object();
                    d.set("content", emit);
                    send_sse_delta(r, std::move(d));
                }
                break;
            }
            return;
        }

        if (is_tekken) {
            if (!r.in_thinking && !r.in_tool_call) {
                size_t open_t = r.stream_buf.find("[THINK]");
                if (open_t != std::string::npos) {
                    if (open_t > 0) {
                        Json d = Json::object();
                        d.set("content", r.stream_buf.substr(0, open_t));
                        send_sse_delta(r, std::move(d));
                    }
                    r.stream_buf.erase(0, open_t + 7);
                    r.in_thinking = true;
                }
            }
            if (r.in_thinking) {
                size_t close_pos = r.stream_buf.find("[/THINK]");
                if (close_pos != std::string::npos) {
                    std::string rpart = r.stream_buf.substr(0, close_pos);
                    if (!rpart.empty()) {
                        Json d = Json::object();
                        d.set("reasoning_content", rpart);
                        send_sse_delta(r, std::move(d));
                    }
                    r.stream_buf.erase(0, close_pos + 8);
                    r.in_thinking = false;
                } else {
                    size_t keep = is_final ? 0 : partial_tag_suffix(r.stream_buf, "[/THINK]");
                    if (r.stream_buf.size() > keep) {
                        std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                        r.stream_buf.erase(0, emit.size());
                        Json d = Json::object();
                        d.set("reasoning_content", emit);
                        send_sse_delta(r, std::move(d));
                    }
                    return;
                }
            }
            if (!r.in_tool_call) {
                size_t tc_pos = r.stream_buf.find("[TOOL_CALLS]");
                if (tc_pos != std::string::npos) {
                    if (tc_pos > 0) {
                        Json d = Json::object();
                        d.set("content", r.stream_buf.substr(0, tc_pos));
                        send_sse_delta(r, std::move(d));
                    }
                    r.stream_buf.erase(0, tc_pos);
                    r.in_tool_call = true;
                } else {
                    size_t keep = is_final ? 0 : std::max(partial_tag_suffix(r.stream_buf, "[TOOL_CALLS]"),
                                                          partial_tag_suffix(r.stream_buf, "[THINK]"));
                    if (r.stream_buf.size() > keep) {
                        std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                        r.stream_buf.erase(0, emit.size());
                        Json d = Json::object();
                        d.set("content", emit);
                        send_sse_delta(r, std::move(d));
                    }
                    return;
                }
            }
            if (r.in_tool_call && is_final && !r.stream_buf.empty()) {
                auto parsed = tok->parse_assistant_response(r.stream_buf, r.tools);
                r.stream_buf.clear();
                r.in_tool_call = false;
                for (const auto& tc : parsed.tool_calls) {
                    int idx = r.emitted_tool_calls++;
                    Json fn = Json::object();
                    fn.set("name", tc.name);
                    fn.set("arguments", tc.arguments_json);
                    Json item = Json::object();
                    item.set("index", idx);
                    item.set("id", "call_roq_" + std::to_string(r.req_id) + "_" + std::to_string(idx));
                    item.set("type", "function");
                    item.set("function", std::move(fn));
                    Json tcs = Json::array();
                    tcs.push_back(std::move(item));
                    Json d = Json::object();
                    d.set("tool_calls", std::move(tcs));
                    send_sse_delta(r, std::move(d));
                }
            }
            return;
        }

        const std::string kThinkClose = (meta.arch == ModelArch::HY_V4_FLASH) ? "</think:opensource>" : "</think>";
        if (r.in_thinking) {
            size_t close_pos = r.stream_buf.find(kThinkClose);
            if (close_pos != std::string::npos) {
                std::string rpart = r.stream_buf.substr(0, close_pos);
                if (!rpart.empty()) {
                    Json d = Json::object();
                    d.set("reasoning_content", rpart);
                    send_sse_delta(r, std::move(d));
                }
                r.stream_buf.erase(0, close_pos + kThinkClose.size());
                r.in_thinking = false;
            } else {
                size_t keep = is_final ? 0 : partial_tag_suffix(r.stream_buf, kThinkClose);
                if (r.stream_buf.size() > keep) {
                    std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                    r.stream_buf.erase(0, emit.size());
                    Json d = Json::object();
                    d.set("reasoning_content", emit);
                    send_sse_delta(r, std::move(d));
                }
                return;
            }
        }

        // 2. Handle normal text + tool-call block detection:
        //    - Qwen4 / LFM3  : <tool_call>...</tool_call>
        //    - DeepSeek-V4.1 : <｜DSML｜ calls>...</｜DSML｜ calls>
        //    - Hy4.1-flash   : <tool_calls:opensource>...</tool_calls:opensource>
        //    - LFM2          : <|tool_call_start|>...<|tool_call_end|>
        std::string kOpen  = "<tool_call>";
        std::string kClose = "</tool_call>";
        if (meta.arch == ModelArch::DEEPSEEK_V4) {
            kOpen  = "<｜DSML｜ calls>";
            kClose = "</｜DSML｜ calls>";
        } else if (meta.arch == ModelArch::HY_V4_FLASH) {
            kOpen  = "<tool_calls:opensource>";
            kClose = "</tool_calls:opensource>";
        } else if (meta.arch == ModelArch::LFM2) {
            kOpen  = "<|tool_call_start|>";
            kClose = "<|tool_call_end|>";
        }
        while (!r.stream_buf.empty()) {
            if (!r.in_tool_call) {
                size_t open_pos = r.stream_buf.find(kOpen);
                if (open_pos != std::string::npos) {
                    if (open_pos > 0) {
                        Json d = Json::object();
                        d.set("content", r.stream_buf.substr(0, open_pos));
                        send_sse_delta(r, std::move(d));
                    }
                    r.stream_buf.erase(0, open_pos);
                    r.in_tool_call = true;
                } else {
                    size_t keep = is_final ? 0 : partial_tag_suffix(r.stream_buf, kOpen);
                    if (r.stream_buf.size() > keep) {
                        std::string emit = r.stream_buf.substr(0, r.stream_buf.size() - keep);
                        r.stream_buf.erase(0, emit.size());
                        Json d = Json::object();
                        d.set("content", emit);
                        send_sse_delta(r, std::move(d));
                    }
                    break;
                }
            }
            if (r.in_tool_call) {
                size_t close_pos = r.stream_buf.find(kClose);
                if (close_pos == std::string::npos && !is_final) break; // wait for closing tag
                size_t end_i = (close_pos != std::string::npos) ? (close_pos + kClose.size()) : r.stream_buf.size();
                std::string one_block = r.stream_buf.substr(0, end_i);
                r.stream_buf.erase(0, end_i);
                r.in_tool_call = false;

                auto parsed = tok->parse_assistant_response(one_block, r.tools);
                if (parsed.tool_calls.empty()) {
                    if (!one_block.empty()) {
                        Json d = Json::object();
                        d.set("content", one_block);
                        send_sse_delta(r, std::move(d));
                    }
                    continue;
                }
                for (const auto& tc : parsed.tool_calls) {
                    int idx = r.emitted_tool_calls++;
                    Json fn = Json::object();
                    fn.set("name", tc.name);
                    fn.set("arguments", tc.arguments_json);
                    Json item = Json::object();
                    item.set("index", idx);
                    item.set("id", "call_roq_" + std::to_string(r.req_id) + "_" + std::to_string(idx));
                    item.set("type", "function");
                    item.set("function", std::move(fn));
                    Json tcs = Json::array();
                    tcs.push_back(std::move(item));
                    Json d = Json::object();
                    d.set("tool_calls", std::move(tcs));
                    send_sse_delta(r, std::move(d));
                }
            }
        }
    };

    auto finish_request = [&](ServeRequest& r) {
        double dec_ms = r.decode_ms;
        double dec_tps = r.decode_tok_s;
        if (!r.has_engine_metrics) {
            int dec_toks = std::max(0, r.generated - 1);
            if (dec_toks > 0) {
                dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r.dec_t0).count();
                dec_tps = dec_toks / std::max(dec_ms / 1000.0, 1e-6);
            } else {
                dec_ms = 0.0;
                dec_tps = 0.0;
            }
        }
        int prompt_toks = static_cast<int>(r.prompt_ids.size());
        int cached_toks = r.cached_tokens;
        int prefill_toks = (r.prefill_tokens > 0) ? r.prefill_tokens : std::max(0, prompt_toks - cached_toks);
        double cache_rate = (prompt_toks > 0) ? (static_cast<double>(cached_toks) / prompt_toks) : 0.0;
        double tok_per_step = (r.mtp_used && r.mtp_verify_steps > 0)
                                  ? (static_cast<double>(r.mtp_accepted + r.mtp_verify_steps) / r.mtp_verify_steps)
                                  : 0.0;
        bool hit_len = (!r.hit_eos_or_stop && r.generated >= r.max_tokens);
        const char* final_reason = hit_len ? "length" : "stop";

        Json ptd = Json::object();
        ptd.set("cached_tokens", static_cast<int64_t>(cached_toks));

        Json usage = Json::object();
        usage.set("prompt_tokens", static_cast<int64_t>(prompt_toks));
        usage.set("completion_tokens", static_cast<int64_t>(r.generated));
        usage.set("total_tokens", static_cast<int64_t>(prompt_toks + r.generated));
        usage.set("prompt_tokens_details", std::move(ptd));
        usage.set("cached_tokens", static_cast<int64_t>(cached_toks));
        usage.set("prefill_tokens", static_cast<int64_t>(prefill_toks));
        usage.set("prefill_ms", r.prefill_ms);
        usage.set("decode_ms", dec_ms);
        usage.set("prefill_tok_s", r.prefill_tok_s);
        usage.set("decode_tok_s", dec_tps);
        usage.set("cache_hit_rate", cache_rate);
        usage.set("mtp_enabled", r.mtp_used);
        usage.set("mtp_drafted", static_cast<int64_t>(r.mtp_drafted));
        usage.set("mtp_accepted", static_cast<int64_t>(r.mtp_accepted));
        usage.set("mtp_verify_steps", static_cast<int64_t>(r.mtp_verify_steps));
        usage.set("mtp_accept_rate", r.mtp_accept_rate);
        usage.set("mtp_tok_per_step", tok_per_step);
        usage.set("batch_size", static_cast<int64_t>(r.peak_batch));

        if (r.client_disconnected) {
            if (r.cfd >= 0) { ::close(r.cfd); r.cfd = -1; }
            printf("[roq-serve] #%llu | Cancelled (client disconnected) | prompt=%d tok | generated=%d tok\n",
                   (unsigned long long)r.req_id, prompt_toks, r.generated);
            fflush(stdout);
            return;
        }

        if (r.stream) {
            flush_stream_buffer(r, true);
            final_reason = (r.emitted_tool_calls > 0) ? "tool_calls" : (hit_len ? "length" : "stop");
            send_sse_delta(r, Json::object(), final_reason, &usage);
            if (!r.client_disconnected) (void)send_all(r.cfd, "data: [DONE]\n\n");
        } else {
            Json resp = Json::object();
            resp.set("id", "roq-" + std::to_string(r.req_id));
            resp.set("model", r.response_model.empty() ? model_name : r.response_model);
            resp.set("usage", std::move(usage));

            if (r.is_chat) {
                resp.set("object", "chat.completion");
                auto parsed = tok->parse_assistant_response(r.accum_text, r.tools);
                Json msg = Json::object();
                msg.set("role", "assistant");
                if (!parsed.content.empty() || parsed.tool_calls.empty()) {
                    msg.set("content", parsed.content);
                } else {
                    msg.set("content", nullptr);
                }
                if (!parsed.reasoning_content.empty()) {
                    msg.set("reasoning_content", parsed.reasoning_content);
                }
                if (r.want_audio_out && !r.out_audio.pcm.empty()) {
                    auto wav_bytes = Lfm3SpeechDecoder::encode_wav_pcm16(r.out_audio);
                    Json aud_obj = Json::object();
                    aud_obj.set("id", "audio_roq_" + std::to_string(r.req_id));
                    aud_obj.set("data", encode_base64(wav_bytes.data(), wav_bytes.size()));
                    aud_obj.set("transcript", parsed.content);
                    msg.set("audio", std::move(aud_obj));
                }
                const char* reason = hit_len ? "length" : "stop";
                if (!parsed.tool_calls.empty()) {
                    Json tcs = Json::array();
                    int idx = 0;
                    for (const auto& tc : parsed.tool_calls) {
                        Json fn = Json::object();
                        fn.set("name", tc.name);
                        fn.set("arguments", tc.arguments_json);
                        Json item = Json::object();
                        item.set("id", "call_roq_" + std::to_string(r.req_id) + "_" + std::to_string(idx++));
                        item.set("type", "function");
                        item.set("function", std::move(fn));
                        tcs.push_back(std::move(item));
                    }
                    msg.set("tool_calls", std::move(tcs));
                    reason = "tool_calls";
                }
                final_reason = reason;
                Json choice = Json::object();
                choice.set("index", 0);
                choice.set("message", std::move(msg));
                choice.set("finish_reason", reason);
                Json choices = Json::array();
                choices.push_back(std::move(choice));
                resp.set("choices", std::move(choices));
            } else {
                resp.set("object", "text_completion");
                Json choice = Json::object();
                choice.set("index", 0);
                choice.set("text", r.accum_text);
                choice.set("finish_reason", hit_len ? "length" : "stop");
                Json choices = Json::array();
                choices.push_back(std::move(choice));
                resp.set("choices", std::move(choices));
            }
            std::string json = resp.dump();
            send_all(r.cfd, "HTTP/1.1 200 OK\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(json.size()) + "\r\n\r\n" + json);
        }
        ::close(r.cfd);
        r.cfd = -1;

        // Update cumulative telemetry counters
        total_prompt_toks += static_cast<uint64_t>(prompt_toks);
        total_cached_toks += static_cast<uint64_t>(cached_toks);
        total_gen_toks += static_cast<uint64_t>(r.generated);
        total_mtp_drafted += static_cast<uint64_t>(r.mtp_drafted);
        total_mtp_accepted += static_cast<uint64_t>(r.mtp_accepted);
        total_mtp_verify_steps += static_cast<uint64_t>(r.mtp_verify_steps);
        last_prefill_tok_s.store(r.prefill_tok_s);
        last_decode_tok_s.store(dec_tps);

        // Live TensorFold-style CLI telemetry line on every completed request!
        char mtp_str[96];
        if (r.mtp_used) {
            if (r.mtp_verify_steps > 0) {
                std::snprintf(mtp_str, sizeof(mtp_str), "%.1f%% (%d/%d, %.2f tok/step)",
                              r.mtp_accept_rate * 100.0, r.mtp_accepted, r.mtp_drafted, tok_per_step);
            } else {
                std::snprintf(mtp_str, sizeof(mtp_str), "0.0%% (0/0)");
            }
        } else {
            std::snprintf(mtp_str, sizeof(mtp_str), "off");
        }
        std::string lora_tag;
        if (!r.lora_name.empty()) {
            char lt[96];
            std::snprintf(lt, sizeof(lt), " | LoRA=%s(%.3g)", r.lora_name.c_str(), r.lora_scale);
            lora_tag = lt;
        }
        printf("[roq-serve] #%llu | Prefill: %.1f tok/s (%d/%d tok, %.1f ms) | Decode: %.1f tok/s (%d tok, %.1f ms) | Cache: %.1f%% (%d/%d) | MTP: %s | B=%d%s | %s\n",
               (unsigned long long)r.req_id,
               r.prefill_tok_s, prefill_toks, prompt_toks, r.prefill_ms,
               dec_tps, r.generated, dec_ms,
               cache_rate * 100.0, cached_toks, prompt_toks,
               mtp_str, r.peak_batch, lora_tag.c_str(), final_reason);
        fflush(stdout);
    };

    auto emit_token = [&](ServeRequest& r, int32_t id) {
        if (id == tok->eos_id() || id == tok->im_end_id()) {
            r.hit_eos_or_stop = true;
            return;
        }
        std::string piece = tok->decode_token(id);
        r.accum_text += piece;
        if (r.stream) {
            r.stream_buf += piece;
            flush_stream_buffer(r, false);
        }
    };

    // Dedicated Continuous-Batching GPU Scheduler Thread with LRU Prefix KV Cache!
    std::thread scheduler([&]() {
        struct PrefixCacheEntry {
            std::vector<int32_t> fed_tokens;
            std::unique_ptr<ISequenceState> state;
            std::string lora_name;
            float lora_scale = 1.0f;
        };
        std::vector<PrefixCacheEntry> prefix_cache;

        auto acquire_state = [&](const std::vector<int32_t>& prompt_ids, bool want_mtp,
                                 const std::string& req_lora, float req_lora_scale,
                                 int& out_cached) -> std::unique_ptr<ISequenceState> {
            out_cached = 0;
            const int P = static_cast<int>(prompt_ids.size());
            if (prefix_cache_slots > 0 && P > 1 && !prefix_cache.empty()) {
                int best_idx = -1;
                int best_len = 0;
                for (int i = 0; i < static_cast<int>(prefix_cache.size()); ++i) {
                    const auto& e = prefix_cache[i];
                    if (!e.state || e.fed_tokens.empty()) continue;
                    // Never reuse KV cache computed under a different LoRA adapter or scale!
                    if (!lora_matches(e.lora_name, e.lora_scale, req_lora, req_lora_scale)) continue;
                    int cur_pos = e.state->get_cur_pos();
                    if (cur_pos != static_cast<int>(e.fed_tokens.size())) continue;
                    int lim = std::min(P - 1, cur_pos);
                    int lcp = 0;
                    while (lcp < lim && e.fed_tokens[lcp] == prompt_ids[lcp]) ++lcp;
                    if (lcp == 0) continue;
                    int usable = e.state->best_reusable_prefix(lcp, want_mtp);
                    if (usable > best_len) {
                        best_len = usable;
                        best_idx = i;
                    }
                }
                if (best_idx >= 0 && best_len > 0) {
                    auto st = std::move(prefix_cache[best_idx].state);
                    prefix_cache.erase(prefix_cache.begin() + best_idx);
                    prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
                    if (st->truncate_to(best_len)) {
                        out_cached = best_len;
                        return st;
                    }
                    st->reset_state();
                    return st;
                }
            }
            // No prefix hit: reuse an empty prewarmed slot immediately, or recycle LRU only once full
            // so Base and LoRA conversations can coexist across up to prefix_cache_slots cached states!
            for (int i = 0; i < static_cast<int>(prefix_cache.size()); ++i) {
                if (prefix_cache[i].fed_tokens.empty()) {
                    auto st = std::move(prefix_cache[i].state);
                    prefix_cache.erase(prefix_cache.begin() + i);
                    prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
                    st->reset_state();
                    return st;
                }
            }
            if (!prefix_cache.empty() && static_cast<int>(prefix_cache.size()) >= std::max(1, prefix_cache_slots)) {
                auto st = std::move(prefix_cache.front().state);
                prefix_cache.erase(prefix_cache.begin());
                prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
                st->reset_state();
                return st;
            }
            return engine->create_sequence_state(max_ctx, kvc);
        };

        auto release_state = [&](std::unique_ptr<ISequenceState> st, std::vector<int32_t> fed_tokens,
                                 std::string req_lora, float req_lora_scale) {
            if (!st) return;
            if (prefix_cache_slots > 0 && !fed_tokens.empty() &&
                st->get_cur_pos() == static_cast<int>(fed_tokens.size())) {
                while (static_cast<int>(prefix_cache.size()) >= prefix_cache_slots) {
                    engine->destroy_decode_graphs();
                    prefix_cache.erase(prefix_cache.begin());
                }
                prefix_cache.push_back({std::move(fed_tokens), std::move(st), std::move(req_lora), req_lora_scale});
                prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
            } else {
                engine->destroy_decode_graphs();
                st.reset();
            }
        };

        std::vector<std::unique_ptr<ServeRequest>> active;
        std::vector<float> logits;

        if (prewarmed_state) {
            prefix_cache.push_back({{}, std::move(prewarmed_state), "", 1.0f});
            prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
        }

        while (g_running.load(std::memory_order_acquire)) {
            // 1. Admit new pending requests up to max_batch (or wait if completely idle)
            {
                std::unique_lock<std::mutex> lk(q_mu);
                if (active.empty() && pending_q.empty()) {
                    q_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending_q.empty() || !g_running.load(std::memory_order_acquire);
                    });
                }
                while (g_running.load(std::memory_order_acquire) && !pending_q.empty() &&
                       static_cast<int>(active.size()) < max_batch) {
                    // Never co-batch requests with different active LoRA adapters or scales!
                    if (!active.empty() &&
                        !lora_matches(active.front()->lora_name, active.front()->lora_scale,
                                      pending_q.front()->lora_name, pending_q.front()->lora_scale)) {
                        break;
                    }
                    auto req = std::move(pending_q.front());
                    pending_q.pop_front();
                    bool next_compatible = !pending_q.empty() &&
                                           lora_matches(req->lora_name, req->lora_scale,
                                                        pending_q.front()->lora_name, pending_q.front()->lora_scale);
                    bool solo_mtp = (use_mtp && engine->has_mtp() && active.empty() && !next_compatible);
                    lk.unlock();

                    // Skip requests whose client already timed out/disconnected while waiting in queue!
                    if (is_client_disconnected(req->cfd, req->is_http11)) {
                        printf("[roq-serve] #%llu | Cancelled before start (client disconnected, prompt=%zu tok)\n",
                               (unsigned long long)req->req_id, req->prompt_ids.size());
                        fflush(stdout);
                        if (req->cfd >= 0) { ::close(req->cfd); req->cfd = -1; }
                        lk.lock();
                        continue;
                    }

                    struct CancelGuard {
                        IModelEngine* eng = nullptr;
                        ~CancelGuard() { if (eng) eng->set_cancel_check(nullptr); }
                    };

                    set_engine_lora(req->lora_name, req->lora_scale);

                    // Multimodal (image/video/audio I/O), or stochastic/solo-MTP when batched spec is unavailable
                    const bool has_media = (!req->images.empty() || !req->videos.empty() ||
                                            !req->audio_clips.empty() || req->want_audio_out);
                    if (has_media || (!use_spec_batch && (req->temp > 1e-4f || solo_mtp))) {
                        GenMetrics gm{};
                        if (req->stream) ensure_sse_headers(*req);
                        auto cb = [&](int32_t id) { emit_token(*req, id); ++req->generated; };
                        engine->set_cancel_check([&]() {
                            if (!g_running.load(std::memory_order_acquire)) return true;
                            if (req->client_disconnected || is_client_disconnected(req->cfd, req->is_http11)) {
                                req->client_disconnected = true;
                                return true;
                            }
                            return false;
                        });
                        CancelGuard cg{engine.get()};
                        if (!has_media) {
                            int cached_len = 0;
                            req->state = acquire_state(req->prompt_ids, solo_mtp, req->lora_name, req->lora_scale, cached_len);
                            engine->generate_with_state(req->prompt_ids, *req->state, cached_len,
                                                        req->max_tokens, req->temp, req->top_p,
                                                        solo_mtp, mtp_steps, cb, &gm, &req->fed_tokens,
                                                        req->checkpoint_pos);
                        } else {
                            engine->generate_omni(req->prompt_ids, req->images, req->videos, req->audio_clips,
                                                  req->max_tokens, req->temp, req->top_p,
                                                  use_mtp, mtp_steps, cb, &gm, req->want_audio_out,
                                                  req->want_audio_out ? &req->out_audio : nullptr);
                        }
                        if (!g_running.load(std::memory_order_acquire) || req->client_disconnected) {
                            if (req->cfd >= 0) { ::close(req->cfd); req->cfd = -1; }
                            if (req->state) {
                                req->state->reset_state();
                                if (prefix_cache_slots > 0 && static_cast<int>(prefix_cache.size()) < prefix_cache_slots) {
                                    prefix_cache.push_back({{}, std::move(req->state), "", 1.0f});
                                    prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
                                } else {
                                    engine->destroy_decode_graphs();
                                    req->state.reset();
                                }
                            }
                            printf("[roq-serve] #%llu | Cancelled (%s, prompt=%zu tok, gen=%d tok)\n",
                                   (unsigned long long)req->req_id,
                                   !g_running.load(std::memory_order_acquire) ? "shutdown" : "client disconnected",
                                   req->prompt_ids.size(), req->generated);
                            fflush(stdout);
                            lk.lock();
                            continue;
                        }
                        req->cached_tokens = gm.cached_tokens;
                        req->prefill_tokens = (gm.prefill_tokens > 0) ? gm.prefill_tokens
                                                                      : static_cast<int>(req->prompt_ids.size());
                        req->prefill_ms = gm.prefill_ms;
                        req->decode_ms = gm.decode_ms;
                        req->prefill_tok_s = gm.prefill_tok_s;
                        req->decode_tok_s = gm.decode_tok_s;
                        req->has_engine_metrics = true;
                        req->mtp_used = gm.mtp_enabled;
                        req->mtp_drafted = gm.mtp_drafted;
                        req->mtp_accepted = gm.mtp_accepted;
                        req->mtp_verify_steps = gm.mtp_verify_steps;
                        req->mtp_accept_rate = gm.mtp_accept_rate;
                        req->generated = gm.generated_tokens;
                        req->peak_batch = 1;
                        finish_request(*req);
                        release_state(std::move(req->state), std::move(req->fed_tokens), req->lora_name, req->lora_scale);
                    } else {
                        // Prefill (with prefix KV cache reuse!) & admit into continuous-batching active pool
                        // Supports BOTH plain greedy continuous batching AND batched speculative decoding (greedy + stochastic)!
                        int cached_len = 0;
                        req->state = acquire_state(req->prompt_ids, use_spec_batch, req->lora_name, req->lora_scale, cached_len);
                        int P = static_cast<int>(req->prompt_ids.size());
                        int pf_toks = std::max(1, P - cached_len);
                        int cp = (req->checkpoint_pos > cached_len && req->checkpoint_pos < P) ? req->checkpoint_pos : P;

                        auto tp0 = std::chrono::steady_clock::now();
                        bool deferred_cp = false;
                        logits.clear();
                        engine->set_cancel_check([&]() {
                            if (!g_running.load(std::memory_order_acquire)) return true;
                            if (req->client_disconnected || is_client_disconnected(req->cfd, req->is_http11)) {
                                req->client_disconnected = true;
                                return true;
                            }
                            return false;
                        });
                        {
                            CancelGuard cg{engine.get()};
                            if (use_spec_batch) {
                                std::vector<int32_t> suffix(req->prompt_ids.begin() + cached_len, req->prompt_ids.end());
                                int cp_rel = (cp < P) ? (cp - cached_len) : -1;
                                engine->prefill_for_spec(suffix, *req->state, logits, cp_rel);
                                deferred_cp = (cp_rel < 0);
                                req->mtp_used = true;
                            } else if (cp < P && req->state->needs_prefill_checkpoint()) {
                                std::vector<int32_t> p1(req->prompt_ids.begin() + cached_len, req->prompt_ids.begin() + cp);
                                engine->forward(p1, *req->state, logits, false);
                                if (!engine->is_cancelled() && !logits.empty()) {
                                    req->state->save_checkpoint();
                                    std::vector<int32_t> p2(req->prompt_ids.begin() + cp, req->prompt_ids.end());
                                    engine->forward(p2, *req->state, logits, false);
                                }
                            } else {
                                std::vector<int32_t> suffix(req->prompt_ids.begin() + cached_len, req->prompt_ids.end());
                                engine->forward(suffix, *req->state, logits, false);
                                deferred_cp = true;
                            }
                        }
                        if (!g_running.load(std::memory_order_acquire) || req->client_disconnected ||
                            static_cast<int>(logits.size()) < meta.vocab_size) {
                            double abort_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                            printf("[roq-serve] #%llu | Cancelled during prefill (%s, prompt=%d tok, elapsed=%.1f ms)\n",
                                   (unsigned long long)req->req_id,
                                   !g_running.load(std::memory_order_acquire) ? "shutdown" : "client disconnected",
                                   P, abort_ms);
                            fflush(stdout);
                            if (req->cfd >= 0) { ::close(req->cfd); req->cfd = -1; }
                            if (req->state) {
                                req->state->reset_state();
                                if (prefix_cache_slots > 0 && static_cast<int>(prefix_cache.size()) < prefix_cache_slots) {
                                    prefix_cache.push_back({{}, std::move(req->state), "", 1.0f});
                                    prefix_cache_used.store(static_cast<int>(prefix_cache.size()));
                                } else {
                                    engine->destroy_decode_graphs();
                                    req->state.reset();
                                }
                            }
                            lk.lock();
                            continue;
                        }
                        int32_t tok0 = 0;
                        if (req->temp <= 1e-4f) {
                            float bv = logits[0];
                            for (int v = 1; v < meta.vocab_size; ++v) {
                                if (logits[v] > bv) { bv = logits[v]; tok0 = v; }
                            }
                        } else {
                            std::mt19937 rng0(static_cast<uint32_t>(req->rng_seed));
                            req->rng_seed = req->rng_seed * 6364136223846793005ULL + 1442695040888963407ULL;
                            tok0 = sample_token_logits(logits, req->temp, req->top_p, rng0);
                        }
                        auto tp1 = std::chrono::steady_clock::now();
                        req->cached_tokens = cached_len;
                        req->prefill_tokens = pf_toks;
                        req->prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                        req->prefill_tok_s = pf_toks / std::max(req->prefill_ms / 1000.0, 1e-6);
                        req->fed_tokens = req->prompt_ids;

                        req->last_tok = tok0;
                        req->generated = 1;
                        req->dec_t0 = std::chrono::steady_clock::now();
                        emit_token(*req, tok0);
                        if (deferred_cp) req->state->save_checkpoint();

                        if (req->generated >= req->max_tokens || req->hit_eos_or_stop || req->client_disconnected) {
                            finish_request(*req);
                            release_state(std::move(req->state), std::move(req->fed_tokens), req->lora_name, req->lora_scale);
                        } else {
                            active.push_back(std::move(req));
                        }
                    }

                    lk.lock();
                }
            }

            active_batch_size.store(static_cast<int>(active.size()));
            if (active.empty()) continue;

            // Ensure active batch LoRA matches (O(1) no-op when already active)
            set_engine_lora(active.front()->lora_name, active.front()->lora_scale);

            // 2. Step ALL active requests simultaneously via ONE shared weight pass!
            if (use_spec_batch) {
                std::vector<std::unique_ptr<ServeRequest>> keep;
                keep.reserve(active.size());
                for (size_t off = 0; off < active.size(); off += static_cast<size_t>(max_spec_b)) {
                    const size_t slen = std::min<size_t>(static_cast<size_t>(max_spec_b), active.size() - off);
                    std::vector<SpecBatchSeqInput> spec_in(slen);
                    for (size_t i = 0; i < slen; ++i) {
                        auto& r = *active[off + i];
                        if (static_cast<int>(slen) > r.peak_batch) r.peak_batch = static_cast<int>(slen);
                        spec_in[i].state       = r.state.get();
                        spec_in[i].last_tok    = r.last_tok;
                        spec_in[i].max_emit    = std::max(1, r.max_tokens - r.generated);
                        spec_in[i].temperature = r.temp;
                        spec_in[i].top_p       = r.top_p;
                        spec_in[i].rng_seed    = r.rng_seed;
                        spec_in[i].eos_id      = -1;
                    }
                    std::vector<SpecBatchSeqResult> spec_out;
                    engine->decode_batch_spec(spec_in, mtp_steps, spec_out);

                    for (size_t i = 0; i < slen; ++i) {
                        auto& r = *active[off + i];
                        const auto& res = spec_out[i];
                        r.mtp_used = true;
                        r.mtp_drafted += res.drafted;
                        r.mtp_accepted += res.accepted;
                        if (res.drafted > 0) r.mtp_verify_steps += 1;
                        r.mtp_accept_rate = (r.mtp_drafted > 0)
                                                ? (static_cast<double>(r.mtp_accepted) / r.mtp_drafted)
                                                : 0.0;
                        r.rng_seed = r.rng_seed * 6364136223846793005ULL + 1442695040888963407ULL;

                        const size_t fed_before = r.fed_tokens.size();
                        r.fed_tokens.insert(r.fed_tokens.end(), res.fed_tokens.begin(), res.fed_tokens.end());

                        for (size_t j = 0; j < res.tokens.size(); ++j) {
                            const int32_t nt = res.tokens[j];
                            r.last_tok = nt;
                            ++r.generated;
                            emit_token(r, nt);
                            if (r.generated >= r.max_tokens || r.hit_eos_or_stop || r.client_disconnected) {
                                if (j + 1 < res.tokens.size()) {
                                    const int trunc_pos = static_cast<int>(fed_before + j + 1);
                                    if (r.state->truncate_to(trunc_pos)) {
                                        r.fed_tokens.resize(static_cast<size_t>(trunc_pos));
                                    }
                                }
                                break;
                            }
                        }

                        if (!r.client_disconnected && (r.generated % 16 == 0) &&
                            is_client_disconnected(r.cfd, r.is_http11)) {
                            r.client_disconnected = true;
                        }
                        if (r.generated >= r.max_tokens || r.hit_eos_or_stop || r.client_disconnected) {
                            finish_request(r);
                            release_state(std::move(r.state), std::move(r.fed_tokens), r.lora_name, r.lora_scale);
                        } else {
                            keep.push_back(std::move(active[off + i]));
                        }
                    }
                }
                active = std::move(keep);
            } else {
                const int cur_batch = static_cast<int>(active.size());
                std::vector<int32_t> step_toks(active.size());
                std::vector<ISequenceState*> step_states(active.size());
                std::vector<int32_t> next_toks;
                for (size_t i = 0; i < active.size(); ++i) {
                    if (cur_batch > active[i]->peak_batch) active[i]->peak_batch = cur_batch;
                    step_toks[i] = active[i]->last_tok;
                    step_states[i] = active[i]->state.get();
                    active[i]->fed_tokens.push_back(active[i]->last_tok);
                }
                engine->decode_batch_greedy(step_toks, step_states, next_toks);

                // 3. Stream deltas & retire completed requests immediately!
                std::vector<std::unique_ptr<ServeRequest>> keep;
                keep.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    auto& r = *active[i];
                    int32_t nt = next_toks[i];
                    r.last_tok = nt;
                    ++r.generated;
                    emit_token(r, nt);
                    if (!r.client_disconnected && (r.generated % 16 == 0) &&
                        is_client_disconnected(r.cfd, r.is_http11)) {
                        r.client_disconnected = true;
                    }
                    if (r.generated >= r.max_tokens || r.hit_eos_or_stop || r.client_disconnected) {
                        finish_request(r);
                        release_state(std::move(r.state), std::move(r.fed_tokens), r.lora_name, r.lora_scale);
                    } else {
                        keep.push_back(std::move(active[i]));
                    }
                }
                active = std::move(keep);
            }
            active_batch_size.store(static_cast<int>(active.size()));
        }
        // Close any in-flight / queued client sockets and release all KV caches before engine teardown
        for (auto& sp : active) {
            if (sp && sp->cfd >= 0) { ::close(sp->cfd); sp->cfd = -1; }
        }
        active.clear();
        active_batch_size.store(0);
        {
            std::lock_guard<std::mutex> lk(q_mu);
            for (auto& sp : pending_q) {
                if (sp && sp->cfd >= 0) { ::close(sp->cfd); sp->cfd = -1; }
            }
            pending_q.clear();
        }
        prefix_cache.clear();
        prefix_cache_used.store(0);
    });

    while (g_running.load(std::memory_order_acquire)) {
        // Poll BOTH server_fd AND self-pipe so SIGINT/SIGTERM delivered to ANY worker/ROCm thread
        // unblocks the accept loop in <1 ms instead of stalling forever in accept()!
        struct pollfd pfds[2];
        pfds[0].fd = server_fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = g_sig_pipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        int nfds = (g_sig_pipe[0] >= 0) ? 2 : 1;
        int pr = ::poll(pfds, nfds, 200);
        if (!g_running.load(std::memory_order_acquire)) break;
        if (pr <= 0 || !(pfds[0].revents & POLLIN)) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(server_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;

        // Lightweight detached HTTP reader thread so accept() NEVER stalls while clients stream!
        std::thread([&, cfd]() {
            std::string req;
            char buf[16384];
            size_t content_len = 0;
            bool has_content_len = false;
            bool is_chunked = false;
            size_t hdr_end = std::string::npos;

            while (true) {
                ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<size_t>(n));
                if (hdr_end == std::string::npos) {
                    hdr_end = req.find("\r\n\r\n");
                    if (hdr_end != std::string::npos) {
                        std::string hlow = to_lower_ascii(req.substr(0, hdr_end));
                        auto cl = hlow.find("content-length:");
                        if (cl != std::string::npos) {
                            has_content_len = true;
                            try { content_len = std::stoull(req.substr(cl + 15)); } catch (...) { content_len = 0; }
                        }
                        if (hlow.find("transfer-encoding:") != std::string::npos && hlow.find("chunked") != std::string::npos) {
                            is_chunked = true;
                        }
                    }
                }
                if (hdr_end != std::string::npos) {
                    if (is_chunked) {
                        if (req.find("\r\n0\r\n\r\n", hdr_end + 4) != std::string::npos ||
                            req.compare(hdr_end + 4, 5, "0\r\n\r\n") == 0) {
                            break;
                        }
                    } else if (has_content_len) {
                        if (req.size() >= hdr_end + 4 + content_len) break;
                    } else {
                        break;
                    }
                }
            }

            if (req.empty()) { ::close(cfd); return; }
            std::string first_line = req.substr(0, req.find("\r\n"));
            std::string headers = (hdr_end != std::string::npos) ? req.substr(0, hdr_end) : req;
            std::string raw_body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";
            std::string body = raw_body;
            if (is_chunked) {
                std::string decoded;
                if (decode_chunked_body(raw_body, decoded)) body = std::move(decoded);
            } else if (has_content_len && body.size() > content_len) {
                body.resize(content_len);
            }

            if (first_line.rfind("OPTIONS ", 0) == 0) {
                send_all(cfd, "HTTP/1.1 204 No Content\r\n" + cors_hdr + "Content-Length: 0\r\n\r\n");
                ::close(cfd);
                return;
            }

            if (first_line.find("GET /metrics") != std::string::npos || first_line.find("GET /health") != std::string::npos) {
                uint64_t pt = total_prompt_toks.load();
                uint64_t ct = total_cached_toks.load();
                uint64_t md = total_mtp_drafted.load();
                uint64_t ma = total_mtp_accepted.load();
                uint64_t ms = total_mtp_verify_steps.load();
                double cum_cache_rate = (pt > 0) ? (static_cast<double>(ct) / pt) : 0.0;
                double cum_mtp_rate = (md > 0) ? (static_cast<double>(ma) / md) : 0.0;
                double cum_mtp_tps = (ms > 0) ? (static_cast<double>(ma + ms) / ms) : 0.0;
                std::string cur_lora;
                {
                    std::lock_guard<std::mutex> lk(active_lora_mu);
                    cur_lora = active_lora_snapshot;
                }
                Json loras_arr = Json::array();
                for (const auto& ln : loaded_loras) loras_arr.push_back(ln);
                Json hj = Json::object();
                hj.set("status", "ok");
                hj.set("arch", meta.arch_name);
                hj.set("model", model_name);
                hj.set("has_vision", engine->has_vision());
                hj.set("has_audio", engine->has_audio());
                hj.set("has_audio_out", engine->supports_audio_output());
                hj.set("loras", std::move(loras_arr));
                hj.set("active_lora", cur_lora);
                hj.set("lora_vram_gb", lora_vram_gb);
                hj.set("vram_gb", engine->vram_used_gb());
                hj.set("max_ctx", static_cast<int64_t>(max_ctx));
                hj.set("max_batch", static_cast<int64_t>(max_batch));
                hj.set("active_batch", static_cast<int64_t>(active_batch_size.load()));
                hj.set("requests", static_cast<int64_t>(total_reqs.load()));
                hj.set("prompt_tokens", static_cast<int64_t>(pt));
                hj.set("cached_tokens", static_cast<int64_t>(ct));
                hj.set("cache_hit_rate", cum_cache_rate);
                hj.set("generated_tokens", static_cast<int64_t>(total_gen_toks.load()));
                hj.set("mtp_drafted", static_cast<int64_t>(md));
                hj.set("mtp_accepted", static_cast<int64_t>(ma));
                hj.set("mtp_verify_steps", static_cast<int64_t>(ms));
                hj.set("mtp_accept_rate", cum_mtp_rate);
                hj.set("mtp_tok_per_step", cum_mtp_tps);
                hj.set("last_prefill_tok_s", last_prefill_tok_s.load());
                hj.set("last_decode_tok_s", last_decode_tok_s.load());
                hj.set("prefix_cache_slots", static_cast<int64_t>(prefix_cache_slots));
                hj.set("prefix_cache_used", static_cast<int64_t>(prefix_cache_used.load()));
                std::string json = hj.dump();
                send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(json.size()) + "\r\n\r\n" + json);
                ::close(cfd);
                return;
            }

            // Optional Bearer API key check on /v1/* endpoints
            if (!api_key.empty()) {
                std::string expected = "Bearer " + api_key;
                if (headers.find(expected) == std::string::npos) {
                    std::string err = "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}";
                    send_all(cfd, "HTTP/1.1 401 Unauthorized\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                                  std::to_string(err.size()) + "\r\n\r\n" + err);
                    ::close(cfd);
                    return;
                }
            }

            if (first_line.find("GET /v1/models") != std::string::npos) {
                Json data = Json::array();
                {
                    Json bm = Json::object();
                    bm.set("id", model_name);
                    bm.set("object", "model");
                    bm.set("owned_by", "roq-amd-gfx1201");
                    data.push_back(std::move(bm));
                }
                for (const auto& ln : loaded_loras) {
                    Json lm = Json::object();
                    lm.set("id", ln);
                    lm.set("object", "model");
                    lm.set("owned_by", "roq-lora");
                    lm.set("parent", model_name);
                    data.push_back(std::move(lm));
                }
                Json resp = Json::object();
                resp.set("object", "list");
                resp.set("data", std::move(data));
                std::string json = resp.dump();
                send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(json.size()) + "\r\n\r\n" + json);
                ::close(cfd);
            } else if (first_line.find("POST /v1/chat/completions") != std::string::npos ||
                       first_line.find("POST /v1/completions") != std::string::npos) {
                Json req_json;
                if (!Json::try_parse(body, req_json) || !req_json.is_object()) {
                    std::string err = "{\"error\":{\"message\":\"Invalid JSON request body\",\"type\":\"invalid_request_error\"}}";
                    send_all(cfd, "HTTP/1.1 400 Bad Request\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                                  std::to_string(err.size()) + "\r\n\r\n" + err);
                    ::close(cfd);
                    return;
                }

                auto sr = std::make_unique<ServeRequest>();
                sr->cfd = cfd;
                sr->req_id = ++total_reqs;
                sr->is_chat = (first_line.find("/v1/chat/completions") != std::string::npos);
                sr->is_http11 = (first_line.find("HTTP/1.1") != std::string::npos);
                sr->response_model = model_name;
                if (!loaded_lora_set.empty()) {
                    std::string req_model = req_json.contains("model") && req_json.get("model").is_string()
                                                ? req_json.get("model").as_string() : "";
                    std::string explicit_lora;
                    if (req_json.contains("lora") && req_json.get("lora").is_string()) {
                        explicit_lora = req_json.get("lora").as_string();
                    } else if (req_json.contains("lora_adapter") && req_json.get("lora_adapter").is_string()) {
                        explicit_lora = req_json.get("lora_adapter").as_string();
                    }
                    if (!explicit_lora.empty() && loaded_lora_set.count(explicit_lora)) {
                        sr->lora_name = explicit_lora;
                        sr->response_model = explicit_lora;
                    } else if (!req_model.empty() && loaded_lora_set.count(req_model)) {
                        sr->lora_name = req_model;
                        sr->response_model = req_model;
                    }
                    if (!sr->lora_name.empty() && req_json.contains("lora_scale") && req_json.get("lora_scale").is_number()) {
                        sr->lora_scale = static_cast<float>(req_json.get("lora_scale").as_double(1.0));
                    }
                }

                int req_max = default_max_tokens;
                if (req_json.contains("max_completion_tokens") && req_json.get("max_completion_tokens").is_number()) {
                    req_max = static_cast<int>(req_json.get("max_completion_tokens").as_int(default_max_tokens));
                } else if (req_json.contains("max_tokens") && req_json.get("max_tokens").is_number()) {
                    req_max = static_cast<int>(req_json.get("max_tokens").as_int(default_max_tokens));
                }
                sr->max_tokens = std::max(1, req_max);
                sr->temp = req_json.contains("temperature") && req_json.get("temperature").is_number()
                               ? static_cast<float>(req_json.get("temperature").as_double(0.0))
                               : 0.0f;
                sr->top_p = req_json.contains("top_p") && req_json.get("top_p").is_number()
                                ? static_cast<float>(req_json.get("top_p").as_double(0.95))
                                : 0.95f;
                if (req_json.contains("seed") && req_json.get("seed").is_number()) {
                    sr->rng_seed = static_cast<uint64_t>(req_json.get("seed").as_int(42));
                } else if (sr->temp > 1e-4f) {
                    sr->rng_seed = static_cast<uint64_t>(std::random_device{}()) ^
                                   (sr->req_id * 0x9E3779B97F4A7C15ULL);
                }
                sr->stream = req_json.get("stream").as_bool(false);

                if (sr->is_chat) {
                    if (req_json.contains("modalities") && req_json.get("modalities").is_array()) {
                        for (const auto& mod : req_json.get("modalities").as_array()) {
                            if (mod.is_string() && mod.as_string() == "audio") sr->want_audio_out = true;
                        }
                    }
                    size_t ignored_vis = 0, ignored_aud = 0;
                    auto msgs = parse_messages_json(req_json, sr->images, sr->videos, sr->audio_clips,
                                                    engine->has_vision(), engine->has_audio(),
                                                    engine->supports_native_video(),
                                                    engine->image_placeholder_text(),
                                                    engine->video_placeholder_text(),
                                                    engine->audio_placeholder_text(),
                                                    engine->vision_image_spec(), engine->video_spec(),
                                                    engine->audio_spec(),
                                                    ignored_vis, ignored_aud);
                    if (ignored_vis > 0) {
                        fprintf(stderr, "[roq-serve] Note: %zu image/video attachment(s) skipped (model '%s' has no vision encoder)\n",
                                ignored_vis, model_name.c_str());
                    }
                    if (ignored_aud > 0) {
                        fprintf(stderr, "[roq-serve] Note: %zu audio attachment(s) skipped (model '%s' has no audio encoder)\n",
                                ignored_aud, model_name.c_str());
                    }
                    if (msgs.empty()) msgs.push_back({"user", "Hello"});
                    sr->tools = parse_tools_json(req_json);

                    ChatTemplateOptions opts;
                    opts.add_generation_prompt = true;
                    opts.tools = sr->tools;
                    opts.enable_thinking = default_thinking;
                    if (req_json.contains("enable_thinking") && req_json.get("enable_thinking").is_bool()) {
                        opts.enable_thinking = req_json.get("enable_thinking").as_bool();
                    } else if (req_json.get("chat_template_kwargs").is_object() &&
                               req_json.get("chat_template_kwargs").contains("enable_thinking")) {
                        opts.enable_thinking = req_json.get("chat_template_kwargs").get("enable_thinking").as_bool(default_thinking);
                    }
                    std::string raw_re;
                    if (req_json.contains("reasoning_effort") && req_json.get("reasoning_effort").is_string()) {
                        raw_re = req_json.get("reasoning_effort").as_string();
                    } else if (req_json.get("chat_template_kwargs").is_object() &&
                               req_json.get("chat_template_kwargs").get("reasoning_effort").is_string()) {
                        raw_re = req_json.get("chat_template_kwargs").get("reasoning_effort").as_string();
                    }
                    if (!raw_re.empty()) {
                        std::string re = to_lower_ascii(raw_re);
                        if (re == "off" || re == "none" || re == "no_think") {
                            opts.enable_thinking = false;
                            opts.reasoning_effort = "off";
                        } else if (re == "low" || re == "medium" || re == "high" || re == "max" || re == "xhigh") {
                            opts.enable_thinking = true;
                            opts.reasoning_effort = (re == "medium" && meta.arch != ModelArch::MUSE_GLIMMER && meta.arch != ModelArch::INKLING2)
                                                        ? "high" : re;
                        }
                    }
                    sr->thinking_on = opts.enable_thinking;
                    sr->in_thinking = (is_tekken || meta.arch == ModelArch::INKLING2 || meta.arch == ModelArch::MUSE_GLIMMER)
                                          ? false : opts.enable_thinking;
                    sr->mg_in_header = (meta.arch == ModelArch::MUSE_GLIMMER) &&
                                       !(!opts.enable_thinking && opts.reasoning_effort == "off" && opts.tools.empty());
                    sr->prompt_ids = tok->apply_chat_template(msgs, opts);
                    ChatTemplateOptions cp_opts = opts;
                    cp_opts.add_generation_prompt = false;
                    auto cp_ids = tok->apply_chat_template(msgs, cp_opts);
                    if (!cp_ids.empty() && cp_ids.size() <= sr->prompt_ids.size() &&
                        std::equal(cp_ids.begin(), cp_ids.end(), sr->prompt_ids.begin())) {
                        sr->checkpoint_pos = static_cast<int>(cp_ids.size());
                    }
                } else {
                    std::string p = req_json.get("prompt").as_string();
                    sr->prompt_ids = tok->encode(p, true);
                }

                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    pending_q.push_back(std::move(sr));
                }
                q_cv.notify_one();
            } else {
                std::string nf = "{\"error\":\"not found\"}";
                send_all(cfd, "HTTP/1.1 404 Not Found\r\n" + cors_hdr + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(nf.size()) + "\r\n\r\n" + nf);
                ::close(cfd);
            }
        }).detach();
    }
    printf("\n[roq-serve] Shutting down and unloading model from VRAM...\n");
    fflush(stdout);
    ::close(server_fd);
    q_cv.notify_all();
    scheduler.join();
    engine.reset(); // Explicitly destroy HIP graphs, stop Tp2Runner, free DualR9700Comm & all VRAM
    if (g_sig_pipe[0] >= 0) ::close(g_sig_pipe[0]);
    if (g_sig_pipe[1] >= 0) ::close(g_sig_pipe[1]);
    printf("[roq-serve] Unloaded cleanly.\n");
    fflush(stdout);
    return 0;
}
