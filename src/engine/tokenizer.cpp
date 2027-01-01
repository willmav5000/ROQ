// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/tokenizer.h"
#include "roq/json.h"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

namespace {

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 codepoint at s[pos], returning byte length (>= 1)
size_t utf8_next_cp(const std::string& s, size_t pos, uint32_t& cp) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) { cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((c0 & 0x0Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((c0 & 0x07u) << 18) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
        return 4;
    }
    cp = c0;
    return 1;
}

bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Exclude common Unicode punctuation/symbols ranges (General Punctuation, Box Drawing, Math, Arrows, CJK Punct)
    if (cp == 0xA0) return false;
    if (cp >= 0x2000 && cp <= 0x206F) return false;
    if (cp >= 0x2190 && cp <= 0x27BF) return false;
    if (cp >= 0x3000 && cp <= 0x303F) return false;
    if (cp >= 0xFF00 && cp <= 0xFF0F) return false;
    if (cp >= 0xFF1A && cp <= 0xFF20) return false;
    if (cp >= 0xFF3B && cp <= 0xFF40) return false;
    if (cp >= 0xFF5B && cp <= 0xFF65) return false;
    if (cp >= 0x1F300 && cp <= 0x1FAFF) return false;
    return true;
}

bool is_unicode_strict_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE)) return true; // Latin-1 upper
    if (cp >= 0x0391 && cp <= 0x03AB && cp != 0x03A2) return true;            // Greek upper
    if (cp >= 0x0410 && cp <= 0x042F) return true;                            // Cyrillic upper
    return false;
}

bool is_unicode_strict_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if ((cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF)) return true; // Latin-1 lower
    if (cp >= 0x03B1 && cp <= 0x03CB) return true;                             // Greek lower
    if (cp >= 0x0430 && cp <= 0x044F) return true;                             // Cyrillic lower
    return false;
}

bool is_unicode_upper_cls(uint32_t cp) {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return is_unicode_letter_or_mark(cp) && !is_unicode_strict_lower(cp);
}

bool is_unicode_lower_cls(uint32_t cp) {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return is_unicode_letter_or_mark(cp) && !is_unicode_strict_upper(cp);
}

// Match case-insensitive English contraction (?i:'s|'t|'re|'ve|'m|'ll|'d) at s[pos]
size_t match_contraction(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Fast JSON string unescaper for tokenizer.json
std::string parse_json_str(const std::string& s, size_t& i) {
    while (i < s.size() && s[i] != '"') ++i;
    if (i >= s.size()) return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            char c = s[i++];
            switch (c) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        uint32_t cp = std::stoul(s.substr(i, 4), nullptr, 16);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            uint32_t lo = std::stoul(s.substr(i + 2, 4), nullptr, 16);
                            i += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        out += utf8_encode(cp);
                    }
                    break;
                }
                default: out.push_back(c); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size()) ++i; // closing quote
    return out;
}

void skip_ws_t(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

Json coerce_tool_param_value(const std::string& raw, const std::string& kind) {
    if (kind == "string") return Json(raw);
    Json parsed;
    if (!Json::try_parse(raw, parsed)) return Json(raw);
    if (kind == "integer") {
        if (parsed.is_int()) return parsed;
        if (parsed.is_number()) {
            double d = parsed.as_double();
            if (std::isfinite(d) && std::floor(d) == d) return Json(static_cast<int64_t>(d));
        }
        return Json(raw);
    }
    if (kind == "number")  return parsed.is_number() ? parsed : Json(raw);
    if (kind == "boolean") return parsed.is_bool() ? parsed : Json(raw);
    if (kind == "object")  return parsed.is_object() ? parsed : Json(raw);
    if (kind == "array")   return parsed.is_array() ? parsed : Json(raw);
    if (kind == "null")    return parsed.is_null() ? parsed : Json(raw);
    return parsed;
}

} // namespace

void Qwen4Tokenizer::init_byte_tables() {
    byte_to_unicode_.resize(256);
    std::vector<bool> direct(256, false);
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string u = utf8_encode(cp);
        byte_to_unicode_[b] = u;
        unicode_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

bool Qwen4Tokenizer::load(const std::string& tokenizer_json_path) {
    init_byte_tables();
    std::ifstream ifs(tokenizer_json_path);
    if (!ifs.good()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string txt = ss.str();

    // 1. Parse "added_tokens" array (special tokens!)
    size_t pos = txt.find("\"added_tokens\"");
    if (pos != std::string::npos) {
        pos = txt.find('[', pos);
        if (pos != std::string::npos) {
            ++pos;
            while (pos < txt.size()) {
                skip_ws_t(txt, pos);
                if (pos >= txt.size() || txt[pos] == ']') break;
                if (txt[pos] == '{') {
                    size_t obj_end = txt.find('}', pos);
                    std::string obj = txt.substr(pos, obj_end - pos + 1);
                    int32_t id = -1;
                    std::string content;
                    size_t ip = obj.find("\"id\"");
                    if (ip != std::string::npos) {
                        ip = obj.find(':', ip) + 1;
                        id = std::stoi(obj.substr(ip));
                    }
                    size_t cp = obj.find("\"content\"");
                    if (cp != std::string::npos) {
                        cp = obj.find(':', cp) + 1;
                        content = parse_json_str(obj, cp);
                    }
                    if (id >= 0 && !content.empty()) {
                        if (id >= static_cast<int32_t>(id_to_token_.size())) {
                            id_to_token_.resize(id + 1);
                        }
                        id_to_token_[id] = content;
                        token_to_id_[content] = id;
                        special_to_id_[content] = id;
                        if (content == "<|endoftext|>")      eos_id_ = id;
                        else if (content == "<|im_start|>")  im_start_id_ = id;
                        else if (content == "<|im_end|>")    im_end_id_ = id;
                        else if (content == "<think>")       think_start_id_ = id;
                        else if (content == "</think>")      think_end_id_ = id;
                        else if (content == "<tool_call>")   tool_call_start_id_ = id;
                        else if (content == "</tool_call>")  tool_call_end_id_ = id;
                        else if (content == "<|vision_start|>") vision_start_id_ = id;
                        else if (content == "<|vision_end|>")   vision_end_id_ = id;
                        else if (content == "<|image_pad|>")    image_pad_id_ = id;
                        // Inkling-2 special tokens
                        else if (content == "<|message_user|>")              { ink_msg_user_id_ = id; is_inkling2_ = true; }
                        else if (content == "<|message_model|>")             ink_msg_model_id_ = id;
                        else if (content == "<|message_system|>")            ink_msg_system_id_ = id;
                        else if (content == "<|message_tool|>")              ink_msg_tool_id_ = id;
                        else if (content == "<|content_text|>")              ink_content_text_id_ = id;
                        else if (content == "<|content_thinking|>")          ink_content_thinking_id_ = id;
                        else if (content == "<|content_xml|>")               ink_content_xml_id_ = id;
                        else if (content == "<|content_invoke_tool_json|>")  ink_content_tool_json_id_ = id;
                        else if (content == "<|end_message|>")               ink_end_msg_id_ = id;
                        else if (content == "<|content_model_end_sampling|>") ink_end_sampling_id_ = id;
                        // Muse-Glimmer special tokens
                        else if (content == "<|begin_of_text|>")             mg_bos_id_ = id;
                        else if (content == "<|end_of_text|>")               eos_id_ = id;
                        else if (content == "<|start|>")                     mg_start_id_ = id;
                        else if (content == "<|message|>")                   mg_message_id_ = id;
                        else if (content == "<|eom|>")                       mg_eom_id_ = id;
                        else if (content == "<|eot|>")                       mg_eot_id_ = id;
                        else if (content == "<|patch|>")                     mg_patch_id_ = id;
                        else if (content == "<|video|>")                     { mg_video_id_ = id; lfm_video_id_ = id; }
                        else if (content == "<｜begin▁of▁sentence｜>")       ds_bos_id_ = id;
                        else if (content == "<｜end▁of▁sentence｜>")         ds_eos_id_ = id;
                        else if (content == "<｜System｜>")                  ds_system_id_ = id;
                        else if (content == "<｜User｜>")                    ds_user_id_ = id;
                        else if (content == "<｜Assistant｜>")               ds_assistant_id_ = id;
                        else if (content == "｜DSML｜")                      ds_dsml_id_ = id;
                        else if (content == "<｜deepseek_image｜>")          ds_image_id_ = id;
                        // LiquidAI LFM3 & LFM2/LFM2.5 special tokens
                        else if (content == "<|startoftext|>")               lfm_bos_id_ = id;
                        else if (content == "<tools>")                       lfm_tools_start_id_ = id;
                        else if (content == "<|image|>")                     lfm_image_id_ = id;
                        else if (content == "<|audio|>")                     lfm_audio_id_ = id;
                        else if (content == "<|audio_out|>")                 lfm_audio_out_id_ = id;
                        else if (content == "<image>")                       lfm2_image_id_ = id;
                        else if (content == "<|tool_call_start|>")           lfm2_tool_call_start_id_ = id;
                        else if (content == "<|tool_call_end|>")             lfm2_tool_call_end_id_ = id;
                        // Tencent Hy4.1-flash special tokens
                        else if (content == "<｜hy_start:opensource｜>")       hy_start_id_ = id;
                        else if (content == "<｜hy_middle:opensource｜>")      hy_middle_id_ = id;
                        else if (content == "<｜hy_end:opensource｜>")         hy_end_id_ = id;
                        else if (content == "<think:opensource>")             hy_think_start_id_ = id;
                        else if (content == "</think:opensource>")            hy_think_end_id_ = id;
                        else if (content == "<tool_calls:opensource>")        hy_toolcalls_start_id_ = id;
                        else if (content == "</tool_calls:opensource>")       hy_toolcalls_end_id_ = id;
                        else if (content == "<tool_call:opensource>")         hy_toolcall_start_id_ = id;
                        else if (content == "</tool_call:opensource>")        hy_toolcall_end_id_ = id;
                        else if (content == "<arg_key:opensource>")           hy_argkey_start_id_ = id;
                        else if (content == "</arg_key:opensource>")          hy_argkey_end_id_ = id;
                        else if (content == "<arg_value:opensource>")         hy_argval_start_id_ = id;
                        else if (content == "</arg_value:opensource>")        hy_argval_end_id_ = id;
                        else if (content == "<tool_response:opensource>")     hy_toolresp_start_id_ = id;
                        else if (content == "</tool_response:opensource>")    hy_toolresp_end_id_ = id;
                        else if (content == "<｜reasoning_mode:opensource｜>") hy_reasoning_mode_id_ = id;
                        else if (content == "<｜hy_image▁start:opensource｜>") hy_img_start_id_ = id;
                        else if (content == "<｜hy_image▁end:opensource｜>")   hy_img_end_id_ = id;
                        else if (content == "<｜hy_image▁pad:opensource｜>")   hy_img_pad_id_ = id;
                        else if (content == "<｜hy_video▁start:opensource｜>") hy_vid_start_id_ = id;
                        else if (content == "<｜hy_video▁end:opensource｜>")   hy_vid_end_id_ = id;
                        else if (content == "<｜hy_video▁pad:opensource｜>")   hy_vid_pad_id_ = id;
                    }
                    pos = obj_end + 1;
                } else {
                    ++pos;
                }
            }
        }
    }
    if (is_inkling2_ && ink_end_sampling_id_ >= 0) {
        eos_id_ = ink_end_sampling_id_;
        im_end_id_ = ink_end_sampling_id_;
    }
    if (!is_inkling2_ && mg_start_id_ >= 0 && mg_message_id_ >= 0 && mg_eot_id_ >= 0) {
        is_muse_glimmer_ = true;
        im_end_id_ = mg_eot_id_;
    }
    if (!is_inkling2_ && !is_muse_glimmer_ && ds_user_id_ >= 0 && ds_assistant_id_ >= 0) {
        is_deepseek_v4_ = true;
        if (ds_eos_id_ >= 0) { eos_id_ = ds_eos_id_; im_end_id_ = ds_eos_id_; }
        ds_think_start_id_ = think_start_id_;
        ds_think_end_id_   = think_end_id_;
    }
    if (!is_inkling2_ && !is_muse_glimmer_ && !is_deepseek_v4_ &&
        lfm_bos_id_ >= 0 && im_start_id_ >= 0 && im_end_id_ >= 0) {
        // Distinguish LFM3 (liquid7.1: has <|vision_start|> or <tools> or <|audio|>) from LFM2/LFM2.5
        if (lfm_tools_start_id_ >= 0 || lfm_audio_id_ >= 0 ||
            (special_to_id_.count("<|vision_start|>") && lfm_image_id_ >= 0)) {
            is_lfm3_ = true;
        } else {
            is_lfm2_ = true;
        }
        eos_id_ = im_end_id_;
    }
    if (!is_inkling2_ && !is_muse_glimmer_ && !is_deepseek_v4_ && !is_lfm3_ && !is_lfm2_ &&
        hy_start_id_ >= 0 && hy_middle_id_ >= 0 && hy_end_id_ >= 0) {
        is_hy_v4_flash_ = true;
        eos_id_ = hy_end_id_;
        im_end_id_ = hy_end_id_;
    }
    special_sorted_.assign(special_to_id_.begin(), special_to_id_.end());
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // 2. Parse "model" -> "vocab" dictionary
    size_t mpos = txt.find("\"model\"");
    if (mpos == std::string::npos) return false;
    size_t vpos = txt.find("\"vocab\"", mpos);
    if (vpos == std::string::npos) return false;
    vpos = txt.find('{', vpos);
    if (vpos == std::string::npos) return false;
    ++vpos;
    while (vpos < txt.size()) {
        skip_ws_t(txt, vpos);
        if (vpos >= txt.size() || txt[vpos] == '}') { ++vpos; break; }
        std::string tok = parse_json_str(txt, vpos);
        skip_ws_t(txt, vpos);
        if (vpos < txt.size() && txt[vpos] == ':') ++vpos;
        skip_ws_t(txt, vpos);
        int32_t id = 0;
        while (vpos < txt.size() && txt[vpos] >= '0' && txt[vpos] <= '9') {
            id = id * 10 + (txt[vpos++] - '0');
        }
        if (id >= static_cast<int32_t>(id_to_token_.size())) id_to_token_.resize(id + 1);
        id_to_token_[id] = tok;
        token_to_id_[tok] = id;
        skip_ws_t(txt, vpos);
        if (vpos < txt.size() && txt[vpos] == ',') ++vpos;
    }

    // 3. Parse "merges" array (supports both ["a b", ...] and [["a", "b"], ...])
    size_t mgpos = txt.find("\"merges\"", vpos);
    if (mgpos != std::string::npos) {
        mgpos = txt.find('[', mgpos);
        if (mgpos != std::string::npos) {
            ++mgpos;
            int32_t rank = 0;
            while (mgpos < txt.size()) {
                skip_ws_t(txt, mgpos);
                if (mgpos >= txt.size() || txt[mgpos] == ']') break;
                std::string a, b;
                if (txt[mgpos] == '[') {
                    ++mgpos;
                    a = parse_json_str(txt, mgpos);
                    skip_ws_t(txt, mgpos);
                    if (mgpos < txt.size() && txt[mgpos] == ',') ++mgpos;
                    b = parse_json_str(txt, mgpos);
                    while (mgpos < txt.size() && txt[mgpos] != ']') ++mgpos;
                    if (mgpos < txt.size()) ++mgpos;
                } else if (txt[mgpos] == '"') {
                    std::string pair = parse_json_str(txt, mgpos);
                    auto sp = pair.find(' ');
                    if (sp != std::string::npos) {
                        a = pair.substr(0, sp);
                        b = pair.substr(sp + 1);
                    }
                } else {
                    ++mgpos;
                    continue;
                }
                auto ia = token_to_id_.find(a);
                auto ib = token_to_id_.find(b);
                if (ia != token_to_id_.end() && ib != token_to_id_.end()) {
                    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                                   static_cast<uint32_t>(ib->second);
                    merge_ranks_[key] = rank;
                }
                ++rank;
                skip_ws_t(txt, mgpos);
                if (mgpos < txt.size() && txt[mgpos] == ',') ++mgpos;
            }
        }
    }

    return !id_to_token_.empty();
}

void Qwen4Tokenizer::encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    std::vector<int32_t> ids;
    ids.reserve(piece.size());
    for (unsigned char c : piece) {
        auto it = token_to_id_.find(byte_to_unicode_[c]);
        if (it != token_to_id_.end()) ids.push_back(it->second);
    }

    while (ids.size() >= 2) {
        int best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) << 32) |
                           static_cast<uint32_t>(ids[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;

        std::string merged = id_to_token_[ids[best_idx]] + id_to_token_[ids[best_idx + 1]];
        auto mit = token_to_id_.find(merged);
        if (mit == token_to_id_.end()) break;
        ids[best_idx] = mit->second;
        ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (int32_t id : ids) out.push_back(id);
}

// Exact Qwen4 pre-tokenizer matching official regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// | \p{N}
// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        if (allow_special && (text[pos] == '<' || ((is_deepseek_v4_ || is_hy_v4_flash_) && static_cast<unsigned char>(text[pos]) == 0xEF))) {
            bool matched = false;
            for (const auto& kv : special_sorted_) {
                if (pos + kv.first.size() <= n && text.compare(pos, kv.first.size(), kv.first) == 0) {
                    out.push_back(kv.second);
                    pos += kv.first.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        const size_t start = pos;

        if (is_deepseek_v4_ || is_hy_v4_flash_) {
            // Exact DeepSeek-V4.1 Sequence pre-tokenizer:
            //  1) \p{N}{1,3}
            //  2) [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+ (CJK / Kana)
            //  3) [ascii-punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |  ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
            uint32_t cp0 = 0;
            size_t len0 = utf8_next_cp(text, pos, cp0);
            auto is_cjk_kana = [](uint32_t c) {
                return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF);
            };
            auto is_ascii_punct = [](uint32_t c) {
                return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) ||
                       (c >= 0x5B && c <= 0x60) || (c >= 0x7B && c <= 0x7E);
            };
            auto is_ascii_alpha = [](uint32_t c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
            };

            // 1) \p{N}{1,3}
            if (is_unicode_digit(cp0)) {
                int cnt = 0;
                while (pos < n && cnt < 3) {
                    uint32_t c = 0; size_t l = utf8_next_cp(text, pos, c);
                    if (!is_unicode_digit(c)) break;
                    pos += l; ++cnt;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
            // 2) CJK / Kana run
            if (is_cjk_kana(cp0)) {
                pos += len0;
                while (pos < n) {
                    uint32_t c = 0; size_t l = utf8_next_cp(text, pos, c);
                    if (!is_cjk_kana(c)) break;
                    pos += l;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
            // 3a) [ascii-punct][A-Za-z]+
            if (is_ascii_punct(cp0) && pos + len0 < n) {
                uint32_t cp1 = 0; size_t len1 = utf8_next_cp(text, pos + len0, cp1);
                if (is_ascii_alpha(cp1)) {
                    pos += len0 + len1;
                    while (pos < n) {
                        uint32_t c = 0; size_t l = utf8_next_cp(text, pos, c);
                        if (!is_ascii_alpha(c)) break;
                        pos += l;
                    }
                    encode_bpe_piece(text.substr(start, pos - start), out);
                    continue;
                }
            }
            // 3b) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ (non-CJK letters; space prefix allowed, punct NOT)
            if (is_unicode_letter_or_mark(cp0) && !is_cjk_kana(cp0)) {
                pos += len0;
                while (pos < n) {
                    uint32_t c = 0; size_t l = utf8_next_cp(text, pos, c);
                    if (!is_unicode_letter_or_mark(c) || is_cjk_kana(c)) break;
                    pos += l;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
            if ((cp0 == ' ' || cp0 == '\t') && pos + len0 < n) {
                uint32_t cp1 = 0; size_t len1 = utf8_next_cp(text, pos + len0, cp1);
                if (is_unicode_letter_or_mark(cp1) && !is_cjk_kana(cp1)) {
                    pos += len0 + len1;
                    while (pos < n) {
                        uint32_t c = 0; size_t l = utf8_next_cp(text, pos, c);
                        if (!is_unicode_letter_or_mark(c) || is_cjk_kana(c)) break;
                        pos += l;
                    }
                    encode_bpe_piece(text.substr(start, pos - start), out);
                    continue;
                }
            }
            // 3c)  ?[\p{P}\p{S}]+[\r\n]*
            {
                size_t p = pos;
                if (cp0 == ' ' && p + 1 < n) {
                    uint32_t cp1 = 0; utf8_next_cp(text, p + 1, cp1);
                    if (!is_unicode_ws(cp1) && !is_unicode_letter_or_mark(cp1) && !is_unicode_digit(cp1)) p += 1;
                }
                size_t ps = p;
                while (p < n) {
                    if (allow_special && p > pos && (text[p] == '<' || static_cast<unsigned char>(text[p]) == 0xEF)) break;
                    uint32_t c = 0; size_t l = utf8_next_cp(text, p, c);
                    if (is_unicode_ws(c) || is_unicode_letter_or_mark(c) || is_unicode_digit(c)) break;
                    p += l;
                }
                if (p > ps) {
                    while (p < n && (text[p] == '\r' || text[p] == '\n')) ++p;
                    pos = p;
                    encode_bpe_piece(text.substr(start, pos - start), out);
                    continue;
                }
            }
            // 3d) \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_ws(cp0)) {
                size_t p = pos, last_nl = std::string::npos;
                while (p < n) {
                    uint32_t c = 0; size_t l = utf8_next_cp(text, p, c);
                    if (!is_unicode_ws(c)) break;
                    p += l;
                    if (c == '\r' || c == '\n') last_nl = p;
                }
                if (last_nl != std::string::npos) {
                    pos = last_nl;
                } else if (p < n && p > pos + len0) {
                    // leave last space for next word
                    size_t prev = pos, cur = pos;
                    while (cur < p) {
                        uint32_t c = 0; size_t l = utf8_next_cp(text, cur, c);
                        prev = cur; cur += l;
                    }
                    pos = (prev > pos) ? prev : p;
                } else {
                    pos = p;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
            pos += len0;
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }

        if (is_inkling2_ || is_muse_glimmer_) {
            // Exact o200k_base (Inkling-2 & Muse-Glimmer) pre-tokenizer regex:
            //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
            // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
            // | \p{N}{1,3}
            // |  ?[^\s\p{L}\p{N}]+[\r\n/]*
            // | \s*[\r\n]+
            // | \s+(?!\S)
            // | \s+
            uint32_t cp0 = 0;
            size_t len0 = utf8_next_cp(text, pos, cp0);

            // Alt 1 & Alt 2: optional non-[\r\n\p{L}\p{N}] prefix + upper/lower word + optional contraction
            {
                bool has_prefix = (cp0 != '\r' && cp0 != '\n' &&
                                   !is_unicode_letter_or_mark(cp0) && !is_unicode_digit(cp0));
                size_t p = has_prefix ? (pos + len0) : pos;
                if (p < n) {
                    size_t u = p;
                    while (u < n) {
                        uint32_t c = 0;
                        size_t l = utf8_next_cp(text, u, c);
                        if (is_unicode_upper_cls(c)) u += l;
                        else break;
                    }
                    size_t lo = u;
                    while (lo < n) {
                        uint32_t c = 0;
                        size_t l = utf8_next_cp(text, lo, c);
                        if (is_unicode_lower_cls(c)) lo += l;
                        else break;
                    }
                    if (lo > p) {
                        size_t end_w = lo;
                        end_w += match_contraction(text, end_w);
                        pos = end_w;
                        encode_bpe_piece(text.substr(start, pos - start), out);
                        continue;
                    }
                }
            }

            // Alt 3: \p{N}{1,3} (1 to 3 consecutive digits!)
            if (is_unicode_digit(cp0)) {
                pos += len0;
                for (int d = 1; d < 3 && pos < n; ++d) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, pos, c);
                    if (is_unicode_digit(c)) pos += l;
                    else break;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }

            // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            {
                size_t p = pos;
                if (cp0 == ' ' && p + 1 < n) {
                    uint32_t cp1 = 0;
                    utf8_next_cp(text, p + 1, cp1);
                    if (!is_unicode_ws(cp1) && !is_unicode_letter_or_mark(cp1) && !is_unicode_digit(cp1)) {
                        p += 1;
                    }
                }
                size_t punct_start = p;
                while (p < n) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, p, c);
                    if (!is_unicode_ws(c) && !is_unicode_letter_or_mark(c) && !is_unicode_digit(c)) {
                        p += l;
                    } else {
                        break;
                    }
                }
                if (p > punct_start) {
                    while (p < n && (text[p] == '\r' || text[p] == '\n' || text[p] == '/')) ++p;
                    pos = p;
                    encode_bpe_piece(text.substr(start, pos - start), out);
                    continue;
                }
            }

            // Alt 5: \s*[\r\n]+ / Alt 6: \s+(?!\S) / Alt 7: \s+
            if (is_unicode_ws(cp0)) {
                size_t p = pos;
                size_t last_nl_end = std::string::npos;
                while (p < n) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, p, c);
                    if (!is_unicode_ws(c)) break;
                    p += l;
                    if (c == '\r' || c == '\n') last_nl_end = p;
                }
                if (last_nl_end != std::string::npos) {
                    pos = last_nl_end;
                    encode_bpe_piece(text.substr(start, pos - start), out);
                    continue;
                }
                if (p < n) {
                    size_t prev = pos;
                    size_t cur = pos;
                    while (cur < p) {
                        uint32_t c = 0;
                        size_t l = utf8_next_cp(text, cur, c);
                        prev = cur;
                        cur += l;
                    }
                    if (prev > pos) {
                        pos = prev;
                        encode_bpe_piece(text.substr(start, pos - start), out);
                        continue;
                    }
                }
                pos = p;
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }

            pos += len0;
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }

        // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(text, pos); clen > 0) {
            pos += clen;
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }

        uint32_t cp0 = 0;
        size_t len0 = utf8_next_cp(text, pos, cp0);

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp0)) {
            pos += len0;
            while (pos < n) {
                uint32_t c = 0;
                size_t l = utf8_next_cp(text, pos, c);
                if (is_unicode_letter_or_mark(c)) pos += l;
                else break;
            }
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_digit(cp0) && pos + len0 < n) {
            uint32_t cp1 = 0;
            size_t len1 = utf8_next_cp(text, pos + len0, cp1);
            if (is_unicode_letter_or_mark(cp1)) {
                pos += len0 + len1;
                while (pos < n) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, pos, c);
                    if (is_unicode_letter_or_mark(c)) pos += l;
                    else break;
                }
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
        }

        // Alt 3: \p{N} (Qwen4: 1 digit) or \p{N}{1,3} (LFM2/LFM3: up to 3 consecutive digits)
        if (is_unicode_digit(cp0)) {
            pos += len0;
            if (is_lfm3_ || is_lfm2_) {
                for (int d = 1; d < 3 && pos < n; ++d) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, pos, c);
                    if (is_unicode_digit(c)) pos += l;
                    else break;
                }
            }
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }

        // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t p = pos;
            if (cp0 == ' ' && p + 1 < n) {
                uint32_t cp1 = 0;
                utf8_next_cp(text, p + 1, cp1);
                if (!is_unicode_ws(cp1) && !is_unicode_letter_or_mark(cp1) && !is_unicode_digit(cp1)) {
                    p += 1;
                }
            }
            size_t punct_start = p;
            while (p < n) {
                uint32_t c = 0;
                size_t l = utf8_next_cp(text, p, c);
                if (!is_unicode_ws(c) && !is_unicode_letter_or_mark(c) && !is_unicode_digit(c)) {
                    p += l;
                } else {
                    break;
                }
            }
            if (p > punct_start) {
                while (p < n && (text[p] == '\r' || text[p] == '\n')) ++p;
                pos = p;
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
        }

        // Alt 5: \s*[\r\n]+
        if (is_unicode_ws(cp0)) {
            size_t p = pos;
            size_t last_nl_end = std::string::npos;
            while (p < n) {
                uint32_t c = 0;
                size_t l = utf8_next_cp(text, p, c);
                if (!is_unicode_ws(c)) break;
                p += l;
                if (c == '\r' || c == '\n') last_nl_end = p;
            }
            if (last_nl_end != std::string::npos) {
                pos = last_nl_end;
                encode_bpe_piece(text.substr(start, pos - start), out);
                continue;
            }
            // Alt 6: \s+(?!\S)  (all whitespace except the last char before a non-ws char)
            if (p < n) {
                // Find start of last whitespace char before p
                size_t prev = pos;
                size_t cur = pos;
                while (cur < p) {
                    uint32_t c = 0;
                    size_t l = utf8_next_cp(text, cur, c);
                    prev = cur;
                    cur += l;
                }
                if (prev > pos) {
                    pos = prev;
                } else {
                    // Alt 7: single whitespace char before non-ws
                    pos = p;
                }
            } else {
                // Trailing whitespace to end of string
                pos = p;
            }
            encode_bpe_piece(text.substr(start, pos - start), out);
            continue;
        }

        // Fallback single codepoint
        pos += len0;
        encode_bpe_piece(text.substr(start, pos - start), out);
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) return "";
    const std::string& tok = id_to_token_[id];
    if (special_to_id_.count(tok)) return tok;

    std::string bytes;
    size_t i = 0;
    while (i < tok.size()) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        std::string sym = tok.substr(i, len);
        auto it = unicode_to_byte_.find(sym);
        if (it != unicode_to_byte_.end()) bytes.push_back(static_cast<char>(it->second));
        else bytes += sym;
        i += len;
    }
    return bytes;
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

void Qwen4Tokenizer::append_text_sanitized(const std::string& text, std::vector<int32_t>& out,
                                           bool allow_vision_tags) const {
    if (text.empty()) return;
    if (!allow_vision_tags) {
        auto ids = encode(text, false);
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }
    // Preserve only explicit multimodal placeholders while sanitizing all other special tokens
    const std::string vtag = "<|vision_start|><|image_pad|><|vision_end|>";
    size_t pos = 0;
    while (pos < text.size()) {
        size_t found = text.find(vtag, pos);
        if (found == std::string::npos) {
            auto ids = encode(text.substr(pos), false);
            out.insert(out.end(), ids.begin(), ids.end());
            break;
        }
        if (found > pos) {
            auto ids = encode(text.substr(pos, found - pos), false);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        out.push_back(vision_start_id_);
        out.push_back(image_pad_id_);
        out.push_back(vision_end_id_);
        pos = found + vtag.size();
    }
}

std::vector<int32_t> Qwen4Tokenizer::apply_chat_template(
    const std::vector<Message>& messages, bool add_generation_prompt, bool enable_thinking) const {
    ChatTemplateOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    opts.enable_thinking = enable_thinking;
    opts.reasoning_effort = enable_thinking ? "high" : "off";
    return apply_chat_template(messages, opts);
}

// Exact Qwen4 Chat Encoding matching official `encoding_qwen4.py` & `chat_template.jinja`:
//   1. Mandatory initial system turn:
//        <|im_start|>system\nReasoning effort is set to {high|low|off}.[ + # Tools\n...\n<tools>\n...\n</tools>...]<|im_end|>\n
//   2. Message turns (anti-injection: user/system/tool content encoded with allow_special=false!):
//        system / developer -> <|im_start|>system\n{content}<|im_end|>\n
//        user               -> <|im_start|>user\n{content}<|im_end|>\n
//        assistant          -> <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n
//        tool               -> <|im_start|>tool\n{content}\n<|im_end|>\n
//   3. Generation prompt:
//        <|im_start|>assistant\n<think>          (when effort != "off")
//        <|im_start|>assistant\n<think></think>  (when effort == "off")
std::vector<int32_t> Qwen4Tokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages, const ChatTemplateOptions& opts) const {
    if (is_lfm3_ || is_lfm2_) {
        std::vector<int32_t> out;
        auto push_enc = [&](const std::string& s, bool allow_spec = false) {
            if (s.empty()) return;
            auto ids = encode(s, allow_spec);
            out.insert(out.end(), ids.begin(), ids.end());
        };
        auto push_user_content = [&](const std::string& text) {
            if (text.empty()) return;
            // Preserve exact multimodal placeholder tokens while sanitizing all other special tokens
            std::vector<std::pair<std::string, std::vector<int32_t>>> tags;
            if (is_lfm3_) {
                if (vision_start_id_ >= 0 && lfm_image_id_ >= 0 && vision_end_id_ >= 0) {
                    tags.push_back({"<|vision_start|><|image|><|vision_end|>",
                                    {vision_start_id_, lfm_image_id_, vision_end_id_}});
                }
                if (vision_start_id_ >= 0 && lfm_video_id_ >= 0 && vision_end_id_ >= 0) {
                    tags.push_back({"<|vision_start|><|video|><|vision_end|>",
                                    {vision_start_id_, lfm_video_id_, vision_end_id_}});
                }
                if (vision_start_id_ >= 0 && lfm_audio_id_ >= 0 && vision_end_id_ >= 0) {
                    tags.push_back({"<|vision_start|><|audio|><|vision_end|>",
                                    {vision_start_id_, lfm_audio_id_, vision_end_id_}});
                }
                if (lfm_image_id_ >= 0)     tags.push_back({"<|image|>", {lfm_image_id_}});
                if (lfm_video_id_ >= 0)     tags.push_back({"<|video|>", {lfm_video_id_}});
                if (lfm_audio_id_ >= 0)     tags.push_back({"<|audio|>", {lfm_audio_id_}});
                if (lfm_audio_out_id_ >= 0) tags.push_back({"<|audio_out|>", {lfm_audio_out_id_}});
            } else {
                if (lfm2_image_id_ >= 0)    tags.push_back({"<image>", {lfm2_image_id_}});
            }
            size_t pos = 0;
            while (pos < text.size()) {
                size_t best_pos = std::string::npos;
                size_t best_idx = 0;
                for (size_t ti = 0; ti < tags.size(); ++ti) {
                    size_t f = text.find(tags[ti].first, pos);
                    if (f != std::string::npos && (f < best_pos || (f == best_pos && tags[ti].first.size() > tags[best_idx].first.size()))) {
                        best_pos = f;
                        best_idx = ti;
                    }
                }
                if (best_pos == std::string::npos) {
                    push_enc(text.substr(pos), false);
                    break;
                }
                if (best_pos > pos) push_enc(text.substr(pos, best_pos - pos), false);
                for (int32_t tid : tags[best_idx].second) out.push_back(tid);
                pos = best_pos + tags[best_idx].first.size();
            }
        };

        if (lfm_bos_id_ >= 0) out.push_back(lfm_bos_id_);

        std::string sys_prompt;
        size_t start_i = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            sys_prompt = messages[0].content;
            start_i = 1;
        }
        if (!opts.tools.empty()) {
            if (is_lfm3_) {
                if (!sys_prompt.empty()) sys_prompt += "\n\n";
                sys_prompt += "<tools>\n";
                for (size_t ti = 0; ti < opts.tools.size(); ++ti) {
                    if (ti > 0) sys_prompt += "\n";
                    Json parsed;
                    if (Json::try_parse(opts.tools[ti].raw_json, parsed) && parsed.is_object() &&
                        parsed.contains("function") && parsed.get("function").is_object()) {
                        sys_prompt += parsed.get("function").dump();
                    } else {
                        sys_prompt += opts.tools[ti].raw_json;
                    }
                }
                sys_prompt += "\n</tools>";
            } else {
                if (!sys_prompt.empty()) sys_prompt += "\n";
                sys_prompt += "List of tools: <|tool_list_start|>[";
                for (size_t ti = 0; ti < opts.tools.size(); ++ti) {
                    if (ti > 0) sys_prompt += ", ";
                    Json parsed;
                    if (Json::try_parse(opts.tools[ti].raw_json, parsed) && parsed.is_object() &&
                        parsed.contains("function") && parsed.get("function").is_object()) {
                        sys_prompt += parsed.get("function").dump();
                    } else {
                        sys_prompt += opts.tools[ti].raw_json;
                    }
                }
                sys_prompt += "]<|tool_list_end|>";
            }
        }
        if (!sys_prompt.empty()) {
            out.push_back(im_start_id_);
            push_enc("system\n", false);
            push_enc(sys_prompt, !opts.tools.empty());
            out.push_back(im_end_id_);
            push_enc("\n", false);
        }

        int last_user = -1;
        for (size_t i = start_i; i < messages.size(); ++i) {
            if (messages[i].role == "user") last_user = static_cast<int>(i);
        }

        for (size_t i = start_i; i < messages.size(); ++i) {
            const auto& m = messages[i];
            out.push_back(im_start_id_);
            push_enc(m.role + "\n", false);
            if (m.role == "assistant") {
                if (is_lfm3_) {
                    bool keep_think = opts.preserve_thinking || static_cast<int>(i) > last_user;
                    if (keep_think && !m.reasoning_content.empty()) {
                        out.push_back(think_start_id_);
                        push_enc(m.reasoning_content, false);
                        out.push_back(think_end_id_);
                    } else {
                        out.push_back(think_start_id_);
                        out.push_back(think_end_id_);
                    }
                }
                push_enc(m.content, false);
                if (!m.tool_calls.empty()) {
                    if (is_lfm3_) {
                        for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                            if (ti > 0) push_enc("\n\n", false);
                            std::string block = "<tool_call>\n<function=" + m.tool_calls[ti].name + ">\n";
                            Json args_obj;
                            if (!m.tool_calls[ti].arguments_json.empty() &&
                                Json::try_parse(m.tool_calls[ti].arguments_json, args_obj) && args_obj.is_object()) {
                                for (const auto& kv : args_obj.as_object()) {
                                    std::string vstr = kv.second.is_string() ? kv.second.as_string() : kv.second.dump();
                                    block += "<parameter=" + kv.first + ">\n" + vstr + "\n</parameter>\n";
                                }
                            }
                            block += "</function>\n</tool_call>";
                            push_enc(block, true);
                        }
                    } else {
                        std::string block = "<|tool_call_start|>[";
                        for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                            if (ti > 0) block += ", ";
                            block += m.tool_calls[ti].name + "(";
                            Json args_obj;
                            if (!m.tool_calls[ti].arguments_json.empty() &&
                                Json::try_parse(m.tool_calls[ti].arguments_json, args_obj) && args_obj.is_object()) {
                                bool first = true;
                                for (const auto& kv : args_obj.as_object()) {
                                    if (!first) block += ", ";
                                    first = false;
                                    block += kv.first + "=" + (kv.second.is_string() ? ("'" + kv.second.as_string() + "'") : kv.second.dump());
                                }
                            }
                            block += ")";
                        }
                        block += "]<|tool_call_end|>";
                        push_enc(block, true);
                    }
                }
            } else if (m.role == "tool") {
                if (is_lfm3_) {
                    push_enc("<tool_response>\n", true);
                    push_enc(m.content, false);
                    push_enc("\n</tool_response>", true);
                } else {
                    push_enc("<|tool_response_start|>", true);
                    push_enc(m.content, false);
                    push_enc("<|tool_response_end|>", true);
                }
            } else {
                push_user_content(m.content);
            }
            out.push_back(im_end_id_);
            push_enc("\n", false);
        }

        if (opts.add_generation_prompt) {
            out.push_back(im_start_id_);
            push_enc("assistant\n", false);
            if (is_lfm3_) {
                bool want_think = opts.enable_thinking ||
                    (!opts.reasoning_effort.empty() && opts.reasoning_effort != "off" && opts.reasoning_effort != "none");
                if (think_start_id_ >= 0) out.push_back(think_start_id_);
                if (!want_think && think_end_id_ >= 0) out.push_back(think_end_id_);
            }
        }
        return out;
    }

    if (is_hy_v4_flash_) {
        // Exact Tencent Hy4.1-flash chat_template.jinja encoding!
        std::vector<int32_t> out;
        auto push_text = [&](const std::string& s, bool allow_spec = false) {
            if (s.empty()) return;
            auto ids = encode(s, allow_spec);
            out.insert(out.end(), ids.begin(), ids.end());
        };
        auto push_vision_text = [&](const std::string& s) {
            const std::string img_tag = "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>";
            const std::string vid_tag = "<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>";
            size_t p = 0;
            while (p < s.size()) {
                size_t fi = s.find(img_tag, p);
                size_t fv = s.find(vid_tag, p);
                size_t fn = std::min(fi, fv);
                if (fn == std::string::npos) { push_text(s.substr(p), false); break; }
                if (fn > p) push_text(s.substr(p, fn - p), false);
                if (fn == fi) {
                    out.push_back(hy_img_start_id_); out.push_back(hy_img_pad_id_); out.push_back(hy_img_end_id_);
                    p = fn + img_tag.size();
                } else {
                    out.push_back(hy_vid_start_id_); out.push_back(hy_vid_pad_id_); out.push_back(hy_vid_end_id_);
                    p = fn + vid_tag.size();
                }
            }
        };

        bool thinking = opts.enable_thinking;
        if (opts.reasoning_effort == "off" || opts.reasoning_effort == "none" || opts.reasoning_effort == "no_think") {
            thinking = false;
        } else if (!opts.reasoning_effort.empty()) {
            thinking = true;
        }
        std::string re_str = thinking ? "high" : "no_think";

        bool has_tools = !opts.tools.empty();
        bool preserved = has_tools ? true : opts.preserve_thinking;
        int last_user = -1;
        for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
            if (messages[i].role == "user") last_user = i;
        }

        auto emit_tools_prompt = [&]() {
            push_text("# Tools\n\nYou may call one or more functions to assist with the user query."
                      "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", false);
            for (size_t ti = 0; ti < opts.tools.size(); ++ti) {
                if (ti > 0) push_text("\n", false);
                Json parsed;
                if (Json::try_parse(opts.tools[ti].raw_json, parsed) && parsed.is_object() &&
                    parsed.contains("function") && parsed.get("function").is_object()) {
                    push_text(parsed.get("function").dump(), false);
                } else {
                    push_text(opts.tools[ti].raw_json, false);
                }
            }
            push_text("\n</tools>\n\nFor function call returns, you should first print ", false);
            out.push_back(hy_toolcalls_start_id_);
            push_text("\nFor each function call, you should return object like:\n", false);
            out.push_back(hy_toolcall_start_id_);
            push_text("{function-name}", false);
            out.push_back(hy_argkey_start_id_); push_text("{arg-key-1}", false); out.push_back(hy_argkey_end_id_);
            out.push_back(hy_argval_start_id_); push_text("{arg-value-1}", false); out.push_back(hy_argval_end_id_);
            out.push_back(hy_argkey_start_id_); push_text("{arg-key-2}", false); out.push_back(hy_argkey_end_id_);
            out.push_back(hy_argval_start_id_); push_text("{arg-value-2}", false); out.push_back(hy_argval_end_id_);
            push_text("...", false);
            out.push_back(hy_toolcall_end_id_);
            push_text("\nAt the end of function call returns, you should print ", false);
            out.push_back(hy_toolcalls_end_id_);
        };

        bool has_leading_sys = (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer"));
        if (!has_leading_sys) {
            out.push_back(hy_start_id_);
            push_text("system", false);
            out.push_back(hy_middle_id_);
            if (has_tools) emit_tools_prompt();
            out.push_back(hy_reasoning_mode_id_);
            push_text("reasoning_effort:" + re_str, false);
            out.push_back(hy_end_id_);
        }

        bool last_is_assistant = false;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            std::string role = (m.role == "developer") ? "system" : m.role;
            if (role == "system") {
                out.push_back(hy_start_id_);
                push_text("system", false);
                out.push_back(hy_middle_id_);
                if (i == 0) {
                    if (has_tools) emit_tools_prompt();
                    if (has_tools && !m.content.empty()) push_text("\n\n", false);
                    push_text(m.content, false);
                    out.push_back(hy_reasoning_mode_id_);
                    push_text("reasoning_effort:" + re_str, false);
                } else {
                    push_text(m.content, false);
                }
                out.push_back(hy_end_id_);
            } else if (role == "user") {
                out.push_back(hy_start_id_);
                push_text("user", false);
                out.push_back(hy_middle_id_);
                push_vision_text(m.content);
                out.push_back(hy_end_id_);
            } else if (role == "assistant") {
                out.push_back(hy_start_id_);
                push_text("assistant", false);
                out.push_back(hy_middle_id_);
                out.push_back(hy_think_start_id_);
                if (thinking && (preserved || static_cast<int>(i) > last_user) && !m.reasoning_content.empty()) {
                    push_text(m.reasoning_content, false);
                }
                out.push_back(hy_think_end_id_);
                push_text(m.content, false);
                if (!m.tool_calls.empty()) {
                    out.push_back(hy_toolcalls_start_id_);
                    for (const auto& tc : m.tool_calls) {
                        out.push_back(hy_toolcall_start_id_);
                        push_text(tc.name, false);
                        Json args_obj;
                        if (!tc.arguments_json.empty() && Json::try_parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
                            for (const auto& kv : args_obj.as_object()) {
                                out.push_back(hy_argkey_start_id_);
                                push_text(kv.first, false);
                                out.push_back(hy_argkey_end_id_);
                                out.push_back(hy_argval_start_id_);
                                push_text(kv.second.is_string() ? kv.second.as_string() : kv.second.dump(), false);
                                out.push_back(hy_argval_end_id_);
                            }
                        }
                        out.push_back(hy_toolcall_end_id_);
                    }
                    out.push_back(hy_toolcalls_end_id_);
                }
                out.push_back(hy_end_id_);
            } else if (role == "tool") {
                out.push_back(hy_start_id_);
                push_text("tool", false);
                out.push_back(hy_middle_id_);
                while (true) {
                    out.push_back(hy_toolresp_start_id_);
                    push_vision_text(messages[i].content);
                    out.push_back(hy_toolresp_end_id_);
                    if (i + 1 < messages.size() && messages[i + 1].role == "tool") ++i;
                    else break;
                }
                out.push_back(hy_end_id_);
            } else {
                out.push_back(hy_start_id_);
                push_text(role, false);
                out.push_back(hy_middle_id_);
                push_text(m.content, false);
                out.push_back(hy_end_id_);
            }
            last_is_assistant = (i + 1 == messages.size() && role == "assistant");
        }

        if (opts.add_generation_prompt && !last_is_assistant) {
            out.push_back(hy_start_id_);
            push_text("assistant", false);
            out.push_back(hy_middle_id_);
            out.push_back(hy_think_start_id_);
            if (!thinking) out.push_back(hy_think_end_id_);
        }
        return out;
    }

    if (is_deepseek_v4_) {
        // Exact DeepSeek-V4.1-Flash chat_template.jinja encoding!
        std::vector<int32_t> out;
        auto push_text = [&](const std::string& s, bool allow_spec = false) {
            if (s.empty()) return;
            auto ids = encode(s, allow_spec);
            out.insert(out.end(), ids.begin(), ids.end());
        };

        bool thinking = opts.enable_thinking;
        if (opts.reasoning_effort == "off" || opts.reasoning_effort == "none") thinking = false;
        else if (!opts.reasoning_effort.empty()) thinking = true;

        int budget = 75;
        if (opts.reasoning_effort == "low" || opts.reasoning_effort == "minimal") budget = 50;
        else if (opts.reasoning_effort == "max") budget = 100;

        if (ds_bos_id_ >= 0) out.push_back(ds_bos_id_);

        int last_user = -1;
        for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
            if (messages[i].role == "user" || (messages[i].role == "system" && i > 0)) last_user = i;
        }
        bool has_tools = !opts.tools.empty();
        bool effective_drop = !opts.preserve_thinking && !has_tools;

        std::string tools_block;
        if (has_tools) {
            tools_block = "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. "
                          "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
                          "<｜DSML｜ calls>\n"
                          "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
                          "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
                          "...\n"
                          "</｜DSML｜ invoke>\n"
                          "</｜DSML｜ calls>\n\n"
                          "String parameters should be specified as is and set `string=\"true\"`. "
                          "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                          "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
                          "Otherwise, output directly after </think> with tool calls or final response.\n\n"
                          "### Available Tool Schemas\n\n";
            for (size_t ti = 0; ti < opts.tools.size(); ++ti) {
                if (ti > 0) tools_block += "\n";
                Json parsed;
                if (Json::try_parse(opts.tools[ti].raw_json, parsed) && parsed.is_object() &&
                    parsed.contains("function") && parsed.get("function").is_object()) {
                    tools_block += parsed.get("function").dump();
                } else {
                    tools_block += opts.tools[ti].raw_json;
                }
            }
            tools_block += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
        }

        // Handle leading system message (or inject synthetic system message if thinking or tools)
        bool has_leading_sys = (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer"));
        if (thinking || has_leading_sys || has_tools) {
            if (ds_system_id_ >= 0) out.push_back(ds_system_id_);
            if (thinking) {
                push_text("Reasoning Effort: " + std::to_string(budget) +
                          " (range 1-100, the higher the value, the more thorough the reasoning)\n\n", false);
            }
            if (has_leading_sys) push_text(messages[0].content, false);
            if (has_tools) push_text(tools_block, true);
        }

        size_t start_i = has_leading_sys ? 1 : 0;
        std::vector<std::string> last_asst_tc_ids;
        for (size_t i = start_i; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "system" || m.role == "developer") {
                if (ds_system_id_ >= 0) out.push_back(ds_system_id_);
                push_text(m.content, false);
            } else if (m.role == "user" || m.role == "tool") {
                // Match chat_template.jinja: merge consecutive user/tool messages into ONE <｜User｜> turn
                // joined by "\n\n", ordering tool results to match the preceding assistant's tool_calls IDs.
                size_t j = i;
                while (j + 1 < messages.size() && (messages[j + 1].role == "user" || messages[j + 1].role == "tool")) {
                    ++j;
                }
                if (ds_user_id_ >= 0) out.push_back(ds_user_id_);

                // Collect & reorder tool results in this contiguous block if >1
                std::vector<size_t> tool_idxs;
                for (size_t k = i; k <= j; ++k) {
                    if (messages[k].role == "tool") tool_idxs.push_back(k);
                }
                std::vector<size_t> sorted_tools = tool_idxs;
                if (sorted_tools.size() > 1 && !last_asst_tc_ids.empty()) {
                    auto order_of = [&](size_t idx) -> size_t {
                        const std::string& cid = messages[idx].tool_call_id;
                        if (!cid.empty()) {
                            for (size_t ti = 0; ti < last_asst_tc_ids.size(); ++ti) {
                                if (last_asst_tc_ids[ti] == cid) return ti;
                            }
                        }
                        return 0;
                    };
                    std::stable_sort(sorted_tools.begin(), sorted_tools.end(),
                                     [&](size_t a, size_t b) { return order_of(a) < order_of(b); });
                }

                size_t t_cursor = 0;
                const std::string img_tag = "<｜deepseek_image｜>";
                for (size_t k = i; k <= j; ++k) {
                    if (k > i) push_text("\n\n", false);
                    if (messages[k].role == "tool") {
                        const auto& tm = messages[sorted_tools[t_cursor++]];
                        push_text("<tool_result>" + tm.content + "</tool_result>", false);
                    } else {
                        const auto& um = messages[k];
                        size_t p = 0;
                        while (p < um.content.size()) {
                            size_t f = um.content.find(img_tag, p);
                            if (f == std::string::npos) { push_text(um.content.substr(p), false); break; }
                            if (f > p) push_text(um.content.substr(p, f - p), false);
                            out.push_back(ds_image_id_);
                            p = f + img_tag.size();
                        }
                    }
                }
                i = j;
            } else if (m.role == "assistant") {
                if (ds_assistant_id_ >= 0) out.push_back(ds_assistant_id_);
                bool keep_think = thinking && (!effective_drop || static_cast<int>(i) > last_user);
                if (keep_think) {
                    if (ds_think_start_id_ >= 0) out.push_back(ds_think_start_id_);
                    if (!m.reasoning_content.empty()) push_text(m.reasoning_content, false);
                    if (ds_think_end_id_ >= 0) out.push_back(ds_think_end_id_);
                } else {
                    if (ds_think_end_id_ >= 0) out.push_back(ds_think_end_id_);
                }
                push_text(m.content, false);
                last_asst_tc_ids.clear();
                if (!m.tool_calls.empty()) {
                    std::string dsml = "\n\n<｜DSML｜ calls>\n";
                    for (const auto& tc : m.tool_calls) {
                        last_asst_tc_ids.push_back(tc.id);
                        dsml += "<｜DSML｜ invoke name=\"" + tc.name + "\">\n";
                        Json args_obj;
                        if (!tc.arguments_json.empty() && Json::try_parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
                            for (const auto& kv : args_obj.as_object()) {
                                bool is_str = kv.second.is_string();
                                dsml += "<｜DSML｜ parameter name=\"" + kv.first + "\" string=\"" +
                                        (is_str ? "true" : "false") + "\">" +
                                        (is_str ? kv.second.as_string() : kv.second.dump()) +
                                        "</｜DSML｜ parameter>\n";
                            }
                        }
                        dsml += "</｜DSML｜ invoke>\n";
                    }
                    dsml += "</｜DSML｜ calls>";
                    push_text(dsml, true);
                }
                if (ds_eos_id_ >= 0) out.push_back(ds_eos_id_);
            }
        }

        if (opts.add_generation_prompt) {
            if (ds_assistant_id_ >= 0) out.push_back(ds_assistant_id_);
            if (thinking) {
                if (ds_think_start_id_ >= 0) out.push_back(ds_think_start_id_);
            } else {
                if (ds_think_end_id_ >= 0) out.push_back(ds_think_end_id_);
            }
        }
        return out;
    }

    if (is_muse_glimmer_) {
        // Exact Muse-Glimmer chat_template.jinja encoding!
        auto esc_mg = [](const std::string& s) -> std::string {
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size(); ++i) {
                if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
                    out += "< |";
                    ++i;
                } else {
                    out.push_back(s[i]);
                }
            }
            return out;
        };
        auto esc_hdr = [&](const std::string& s) -> std::string {
            std::string e = esc_mg(s);
            for (char& c : e) if (c == '\r' || c == '\n') c = ' ';
            return e;
        };
        auto esc_attr = [&](const std::string& s) -> std::string {
            std::string h = esc_hdr(s);
            std::string out;
            out.reserve(h.size());
            for (char c : h) {
                if (c == '&') out += "&amp;";
                else if (c == '"') out += "&quot;";
                else if (c == '\'') out += "&#39;";
                else if (c == '<') out += "&lt;";
                else if (c == '>') out += "&gt;";
                else out.push_back(c);
            }
            return out;
        };

        std::vector<int32_t> out;
        auto push_raw = [&](const std::string& s) {
            if (s.empty()) return;
            auto ids = encode(s, false);
            out.insert(out.end(), ids.begin(), ids.end());
        };

        if (mg_bos_id_ >= 0) out.push_back(mg_bos_id_);

        std::string instructions;
        size_t rest_start = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            instructions = esc_mg(messages[0].content);
            rest_start = 1;
        }

        std::vector<std::string> sys_parts;
        sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
        sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
        if (!instructions.empty()) sys_parts.push_back(instructions);

        if (!opts.tools.empty()) {
            std::string td;
            td += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
            td += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
            td += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
            td += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
            td += "Here are the functions available in JSONSchema format:\n";
            td += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
            for (const auto& t : opts.tools) {
                Json parsed;
                std::string fn_name = t.name;
                std::string fn_desc;
                std::string fn_params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
                if (Json::try_parse(t.raw_json, parsed) && parsed.is_object()) {
                    const Json& fn = (parsed.contains("function") && parsed.get("function").is_object())
                                         ? parsed.get("function") : parsed;
                    if (fn.contains("name") && fn.get("name").is_string()) fn_name = fn.get("name").as_string();
                    if (fn.contains("description") && fn.get("description").is_string()) fn_desc = fn.get("description").as_string();
                    if (fn.contains("parameters") && fn.get("parameters").is_object() && !fn.get("parameters").as_object().empty()) {
                        Json pcopy = fn.get("parameters");
                        if (!pcopy.contains("additionalProperties")) pcopy.set("additionalProperties", Json(false));
                        fn_params = pcopy.dump();
                    }
                }
                td += "\n{\"name\": " + esc_mg(Json(fn_name).dump()) +
                      ", \"description\": " + esc_mg(Json(fn_desc).dump()) +
                      ", \"parameters\": " + esc_mg(fn_params) + "}";
            }
            td += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
            td += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
            td += "to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n";
            td += "to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n";
            td += "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
            sys_parts.push_back(std::move(td));
        }

        // Map reasoning_effort to official Muse-Glimmer reasoning_strength: low=8, medium=32, high=256, xhigh=512
        int r_strength = opts.enable_thinking ? 256 : 8;
        if (opts.reasoning_effort == "off" || opts.reasoning_effort == "none" || opts.reasoning_effort == "low") r_strength = 8;
        else if (opts.reasoning_effort == "medium") r_strength = 32;
        else if (opts.reasoning_effort == "high") r_strength = 256;
        else if (opts.reasoning_effort == "xhigh" || opts.reasoning_effort == "max") r_strength = 512;
        sys_parts.push_back("Reasoning strength: " + std::to_string(r_strength) + ".");

        // Valid recipients section
        {
            std::string vr = "Use the appropriate recipient for each message:\n\n";
            vr += "- \"self\": private reasoning and tool planning.\n";
            vr += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
            std::string rec_list = "\"self\", \"commentary\"";
            if (!opts.tools.empty()) {
                vr += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
                rec_list += ", \"[func_name] (e.g., " + esc_hdr(opts.tools[0].name) + ")\"";
            }
            vr += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
            vr += "\n# Valid recipients: " + rec_list + ", \"user\".";
            sys_parts.push_back(std::move(vr));
        }

        std::string sys_body;
        for (size_t i = 0; i < sys_parts.size(); ++i) {
            if (i > 0) sys_body += "\n\n";
            sys_body += sys_parts[i];
        }
        out.push_back(mg_start_id_);
        push_raw("system");
        out.push_back(mg_message_id_);
        push_raw(sys_body);
        out.push_back(mg_eot_id_);

        for (size_t i = rest_start; i < messages.size(); ++i) {
            const auto& m = messages[i];
            const std::string& role = m.role;
            bool same_next = (i + 1 < messages.size() && messages[i + 1].role == role);
            int32_t end_tok = same_next ? mg_eom_id_ : mg_eot_id_;
            if (role == "system" || role == "developer") {
                out.push_back(mg_start_id_);
                push_raw(role);
                out.push_back(mg_message_id_);
                push_raw(esc_mg(m.content));
                out.push_back(mg_eot_id_);
            } else if (role == "user") {
                out.push_back(mg_start_id_);
                push_raw("user");
                out.push_back(mg_message_id_);
                // Preserve exact <|patch|> and <|video|> placeholders (matching chat_template.jinja) while escaping all other text
                const std::string kPatch = "<|patch|>";
                const std::string kVid   = "<|video|>";
                size_t p = 0;
                while (p < m.content.size()) {
                    size_t fp = m.content.find(kPatch, p);
                    size_t fv = m.content.find(kVid, p);
                    size_t fn = std::min(fp, fv);
                    if (fn == std::string::npos) {
                        push_raw(esc_mg(m.content.substr(p)));
                        break;
                    }
                    if (fn > p) push_raw(esc_mg(m.content.substr(p, fn - p)));
                    if (fn == fp) {
                        out.push_back(mg_patch_id_);
                        p = fn + kPatch.size();
                    } else {
                        out.push_back(mg_video_id_);
                        p = fn + kVid.size();
                    }
                }
                out.push_back(mg_eot_id_);
            } else if (role == "tool") {
                std::string tname = m.tool_call_id;
                if (!m.tool_call_id.empty()) {
                    for (const auto& prev : messages) {
                        if (prev.role == "assistant") {
                            for (const auto& tc : prev.tool_calls) {
                                if (tc.id == m.tool_call_id) { tname = tc.name; break; }
                            }
                        }
                    }
                }
                if (tname.empty()) tname = "tool";
                out.push_back(mg_start_id_);
                push_raw("tool " + esc_hdr(tname));
                out.push_back(mg_message_id_);
                push_raw("<tool_output name=\"" + esc_attr(tname) + "\">\n" + esc_mg(m.content) + "\n</tool_output>");
                out.push_back(mg_eot_id_);
            } else if (role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    out.push_back(mg_start_id_);
                    push_raw("assistant to=self");
                    out.push_back(mg_message_id_);
                    push_raw(esc_mg(m.reasoning_content));
                    out.push_back(mg_eom_id_);
                }
                std::string body = esc_mg(m.content);
                if (!m.tool_calls.empty()) {
                    if (!body.empty()) {
                        out.push_back(mg_start_id_);
                        push_raw("assistant to=commentary");
                        out.push_back(mg_message_id_);
                        push_raw(body);
                        out.push_back(mg_eom_id_);
                    }
                    for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                        const auto& tc = m.tool_calls[ti];
                        out.push_back(mg_start_id_);
                        push_raw("assistant to=" + esc_hdr(tc.name));
                        out.push_back(mg_message_id_);
                        std::string atem = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(tc.name) + "\">\n";
                        Json args_obj;
                        if (!tc.arguments_json.empty() && Json::try_parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
                            for (const auto& kv : args_obj.as_object()) {
                                atem += "<atem:parameter name=\"" + esc_attr(kv.first) + "\">";
                                if (kv.second.is_string()) atem += esc_mg(kv.second.as_string());
                                else atem += esc_mg(kv.second.dump());
                                atem += "</atem:parameter>\n";
                            }
                        }
                        atem += "</atem:invoke>\n</atem:function_calls>";
                        push_raw(atem);
                        out.push_back((ti + 1 == m.tool_calls.size()) ? end_tok : mg_eom_id_);
                    }
                } else {
                    out.push_back(mg_start_id_);
                    push_raw("assistant to=user");
                    out.push_back(mg_message_id_);
                    push_raw(body);
                    out.push_back(mg_eot_id_);
                }
            }
        }

        if (opts.add_generation_prompt) {
            out.push_back(mg_start_id_);
            if (!opts.enable_thinking && opts.reasoning_effort == "off" && opts.tools.empty()) {
                push_raw("assistant to=user");
                out.push_back(mg_message_id_);
            } else {
                push_raw("assistant");
            }
        }
        return out;
    }

    if (is_inkling2_) {
        // Exact Inkling-2 chat_template.jinja encoding!
        auto map_effort = [&](const std::string& eff) -> std::string {
            if (eff == "none" || eff == "off" || eff == "0") return "0";
            if (eff == "minimal") return "0.1";
            if (eff == "low")     return "0.2";
            if (eff == "medium")  return "0.7";
            if (eff == "high")    return "0.9";
            if (eff == "xhigh" || eff == "max") return "0.99";
            if (!eff.empty()) return eff;
            return opts.enable_thinking ? "0.9" : "0";
        };
        std::string eff_num = map_effort(opts.reasoning_effort);

        std::vector<int32_t> out;
        auto push_raw = [&](const std::string& s) {
            auto ids = encode(s, false);
            out.insert(out.end(), ids.begin(), ids.end());
        };
        auto emit_effort = [&]() {
            out.push_back(ink_msg_system_id_);
            out.push_back(ink_content_text_id_);
            push_raw("Thinking effort level: " + eff_num);
            out.push_back(ink_end_msg_id_);
        };

        // 1. Optional tool_declare block (matching chat_template.jinja exactly)
        if (!opts.tools.empty()) {
            Json specs = Json::array();
            for (const auto& t : opts.tools) {
                Json parsed;
                if (Json::try_parse(t.raw_json, parsed) && parsed.is_object()) {
                    const Json& fn = (parsed.contains("function") && parsed.get("function").is_object())
                                         ? parsed.get("function")
                                         : parsed;
                    Json spec = Json::object();
                    spec.set("description", fn.contains("description") ? fn.get("description") : Json(""));
                    spec.set("name", fn.contains("name") ? fn.get("name") : Json(t.name));
                    spec.set("parameters", fn.contains("parameters") ? fn.get("parameters") : Json::object());
                    spec.set("type", parsed.contains("type") ? parsed.get("type") : Json("function"));
                    specs.push_back(std::move(spec));
                }
            }
            out.push_back(ink_msg_system_id_);
            push_raw("tool_declare");
            out.push_back(ink_content_xml_id_);
            push_raw(specs.dump());
            out.push_back(ink_end_msg_id_);
        }

        // 2. Render conversation turns; emit effort right before first non-system turn
        bool effort_emitted = false;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            std::string role = (m.role == "developer") ? "system" : m.role;
            if (!effort_emitted && role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            if (role == "system") {
                out.push_back(ink_msg_system_id_);
                out.push_back(ink_content_text_id_);
                push_raw(m.content);
                out.push_back(ink_end_msg_id_);
            } else if (role == "user") {
                out.push_back(ink_msg_user_id_);
                out.push_back(ink_content_text_id_);
                push_raw(m.content);
                out.push_back(ink_end_msg_id_);
            } else if (role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    out.push_back(ink_msg_model_id_);
                    out.push_back(ink_content_thinking_id_);
                    push_raw(m.reasoning_content);
                    out.push_back(ink_end_msg_id_);
                }
                if (!m.content.empty() || (m.tool_calls.empty() && m.reasoning_content.empty())) {
                    out.push_back(ink_msg_model_id_);
                    out.push_back(ink_content_text_id_);
                    push_raw(m.content);
                    out.push_back(ink_end_msg_id_);
                }
                for (const auto& tc : m.tool_calls) {
                    out.push_back(ink_msg_model_id_);
                    push_raw(tc.name);
                    out.push_back(ink_content_tool_json_id_);
                    Json call_obj = Json::object();
                    call_obj.set("name", Json(tc.name));
                    Json args_obj;
                    if (!tc.arguments_json.empty() && Json::try_parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
                        call_obj.set("args", std::move(args_obj));
                    } else {
                        call_obj.set("args", Json::object());
                    }
                    push_raw(call_obj.dump());
                    out.push_back(ink_end_msg_id_);
                }
                out.push_back(ink_end_sampling_id_);
            } else if (role == "tool") {
                out.push_back(ink_msg_tool_id_);
                // Resolve tool name from matching assistant tool_call_id if available
                std::string tname;
                if (!m.tool_call_id.empty()) {
                    for (const auto& prev : messages) {
                        if (prev.role == "assistant") {
                            for (const auto& tc : prev.tool_calls) {
                                if (tc.id == m.tool_call_id) { tname = tc.name; break; }
                            }
                        }
                    }
                }
                if (!tname.empty()) push_raw(tname);
                out.push_back(ink_content_text_id_);
                push_raw(m.content);
                out.push_back(ink_end_msg_id_);
            }
        }
        if (!effort_emitted) emit_effort();
        // Note: Inkling-2 chat_template.jinja intentionally does NOT append an empty <|message_model|>
        // prefix — the model emits <|message_model|><|content_thinking|>... or <|message_model|><|content_text|>... itself!
        return out;
    }

    std::string effort = opts.reasoning_effort;
    if (effort.empty()) effort = opts.enable_thinking ? "high" : "off";

    std::vector<int32_t> out;
    auto push_raw = [&](const std::string& s) {
        auto ids = encode(s, false);
        out.insert(out.end(), ids.begin(), ids.end());
    };

    // 1. Mandatory Qwen4 protocol system block (Reasoning effort + optional Tools!)
    out.push_back(im_start_id_);
    push_raw("system\nReasoning effort is set to " + effort + ".");
    if (!opts.tools.empty()) {
        std::string tools_hdr =
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& t : opts.tools) {
            tools_hdr += t.raw_json;
            tools_hdr.push_back('\n');
        }
        tools_hdr += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        push_raw(tools_hdr);
        out.push_back(tool_call_start_id_);
        push_raw("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        out.push_back(tool_call_end_id_);
    }
    out.push_back(im_end_id_);
    push_raw("\n");

    // Track last user index for preserve_thinking=false
    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == "user") last_user = static_cast<int>(i);
        }
    }

    // 2. Render conversation turns
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            out.push_back(im_start_id_);
            push_raw(role + "\n");
            append_text_sanitized(m.content, out, role == "user");
            out.push_back(im_end_id_);
            push_raw("\n");
        } else if (role == "assistant") {
            std::string reasoning;
            if (opts.preserve_thinking || static_cast<int>(i) >= last_user) {
                reasoning = trim_ws(m.reasoning_content);
            }
            std::string content = trim_ws(m.content);
            out.push_back(im_start_id_);
            push_raw("assistant\n");
            out.push_back(think_start_id_);
            if (!reasoning.empty()) append_text_sanitized(reasoning, out, false);
            out.push_back(think_end_id_);
            if (!content.empty()) append_text_sanitized(content, out, false);
            for (const auto& tc : m.tool_calls) {
                out.push_back(tool_call_start_id_);
                push_raw("\n<function=" + tc.name + ">\n");
                Json args_obj;
                if (!tc.arguments_json.empty() && Json::try_parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
                    for (const auto& kv : args_obj.as_object()) {
                        push_raw("<parameter=" + kv.first + ">\n");
                        std::string vstr = kv.second.is_string() ? kv.second.as_string() : kv.second.dump();
                        push_raw(vstr + "\n</parameter>\n");
                    }
                }
                push_raw("</function>\n");
                out.push_back(tool_call_end_id_);
            }
            out.push_back(im_end_id_);
            push_raw("\n");
        } else if (role == "tool") {
            out.push_back(im_start_id_);
            push_raw("tool\n");
            append_text_sanitized(m.content, out, true);
            push_raw("\n");
            out.push_back(im_end_id_);
            push_raw("\n");
        }
    }

    // 3. Generation prompt
    if (opts.add_generation_prompt) {
        out.push_back(im_start_id_);
        push_raw("assistant\n");
        out.push_back(think_start_id_);
        if (effort == "off") {
            out.push_back(think_end_id_);
        }
    }
    return out;
}

// Official Qwen4 response parser matching `qwen4_detector.py`:
// Splits optional <think>...</think> reasoning, normal text content, and <tool_call><function=...>...</tool_call>
ParsedAssistantResponse Qwen4Tokenizer::parse_assistant_response(
    const std::string& raw_text, const std::vector<ToolDef>& tools) const {
    if (is_muse_glimmer_) {
        ParsedAssistantResponse res;
        // Parse sequence of Muse-Glimmer segments:
        //   [ to=self]<|message|>...<|eom|>
        //   <|start|>assistant to=user<|message|>...<|eot|>
        //   <|start|>assistant to=commentary<|message|>...<|eom|>
        //   <|start|>assistant to=<fn><|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>
        const std::string kStart = "<|start|>";
        const std::string kMsg   = "<|message|>";
        const std::string kEom   = "<|eom|>";
        const std::string kEot   = "<|eot|>";
        const std::string kEos   = "<|end_of_text|>";

        std::string s = raw_text;
        for (const auto& stop_tag : {kEot, kEos}) {
            size_t p = s.find(stop_tag);
            if (p != std::string::npos) s = s.substr(0, p);
        }

        int call_idx = 0;
        auto parse_atem_calls = [&](const std::string& body) -> bool {
            const std::string kInvOpen = "<atem:invoke";
            const std::string kInvClose = "</atem:invoke>";
            size_t scan = 0;
            bool found_any = false;
            while (scan < body.size()) {
                size_t io = body.find(kInvOpen, scan);
                if (io == std::string::npos) break;
                size_t gt = body.find('>', io + kInvOpen.size());
                if (gt == std::string::npos) break;
                std::string hdr = body.substr(io, gt - io);
                std::string fn_name;
                size_t np = hdr.find("name=\"");
                if (np != std::string::npos) {
                    size_t ne = hdr.find('"', np + 6);
                    if (ne != std::string::npos) fn_name = hdr.substr(np + 6, ne - (np + 6));
                }
                size_t ic = body.find(kInvClose, gt + 1);
                std::string ibody = (ic != std::string::npos) ? body.substr(gt + 1, ic - (gt + 1)) : body.substr(gt + 1);
                scan = (ic != std::string::npos) ? (ic + kInvClose.size()) : body.size();
                if (fn_name.empty()) continue;

                const std::unordered_map<std::string, std::string>* ptypes = nullptr;
                for (const auto& td : tools) {
                    if (td.name == fn_name) { ptypes = &td.param_types; break; }
                }

                Json args = Json::object();
                size_t ps = 0;
                const std::string kPOpen = "<atem:parameter";
                const std::string kPClose = "</atem:parameter>";
                while (ps < ibody.size()) {
                    size_t po = ibody.find(kPOpen, ps);
                    if (po == std::string::npos) break;
                    size_t pgt = ibody.find('>', po + kPOpen.size());
                    if (pgt == std::string::npos) break;
                    std::string phdr = ibody.substr(po, pgt - po);
                    std::string pname;
                    size_t pnp = phdr.find("name=\"");
                    if (pnp != std::string::npos) {
                        size_t pne = phdr.find('"', pnp + 6);
                        if (pne != std::string::npos) pname = phdr.substr(pnp + 6, pne - (pnp + 6));
                    }
                    size_t pc = ibody.find(kPClose, pgt + 1);
                    if (pc == std::string::npos) break;
                    std::string raw_val = ibody.substr(pgt + 1, pc - (pgt + 1));
                    ps = pc + kPClose.size();
                    if (!pname.empty()) {
                        std::string kind;
                        if (ptypes) {
                            auto it = ptypes->find(pname);
                            if (it != ptypes->end()) kind = it->second;
                        }
                        args.set(pname, coerce_tool_param_value(raw_val, kind));
                    }
                }
                ToolCall tc;
                tc.id = "call_roq_" + std::to_string(++call_idx);
                tc.name = fn_name;
                tc.arguments_json = args.dump();
                res.tool_calls.push_back(std::move(tc));
                found_any = true;
            }
            return found_any;
        };

        if (s.find(kMsg) == std::string::npos && s.find(kStart) == std::string::npos) {
            if (!parse_atem_calls(s)) res.content = trim_ws(s);
            return res;
        }

        size_t pos = 0;
        while (pos < s.size()) {
            size_t eom = s.find(kEom, pos);
            size_t next_start = s.find(kStart, pos + (s.compare(pos, kStart.size(), kStart) == 0 ? kStart.size() : 0));
            size_t seg_end = std::min(eom, next_start);
            std::string seg = (seg_end != std::string::npos) ? s.substr(pos, seg_end - pos) : s.substr(pos);
            if (seg_end == std::string::npos) pos = s.size();
            else if (seg_end == eom) pos = eom + kEom.size();
            else pos = next_start;

            size_t mp = seg.find(kMsg);
            if (mp == std::string::npos) {
                std::string t = trim_ws(seg);
                if (!t.empty() && t.find(kStart) == std::string::npos && t.find("to=") == std::string::npos) {
                    if (!res.content.empty()) res.content += "\n";
                    res.content += t;
                }
                continue;
            }
            std::string hdr = seg.substr(0, mp);
            std::string body = seg.substr(mp + kMsg.size());
            std::string recipient;
            size_t to_p = hdr.find("to=");
            if (to_p != std::string::npos) {
                recipient = trim_ws(hdr.substr(to_p + 3));
                size_t sp = recipient.find_first_of(" \t\r\n");
                if (sp != std::string::npos) recipient = recipient.substr(0, sp);
            }
            if (recipient == "self") {
                std::string t = trim_ws(body);
                if (!t.empty()) {
                    if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
                    res.reasoning_content += t;
                }
            } else if (body.find("<atem:invoke") != std::string::npos) {
                parse_atem_calls(body);
            } else if (recipient == "user" || recipient == "commentary" || recipient.empty()) {
                std::string t = trim_ws(body);
                if (!t.empty()) {
                    if (!res.content.empty()) res.content += "\n";
                    res.content += t;
                }
            }
        }
        res.content = trim_ws(res.content);
        return res;
    }

    if (is_inkling2_) {
        ParsedAssistantResponse res;
        // Parse sequence of Inkling-2 messages:
        //   <|message_model|><|content_thinking|>...<|end_message|>
        //   <|message_model|><|content_text|>...<|end_message|>
        //   <|message_model|>{fn}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
        //   <|content_model_end_sampling|>
        const std::string kMsgModel  = "<|message_model|>";
        const std::string kThink     = "<|content_thinking|>";
        const std::string kText      = "<|content_text|>";
        const std::string kToolJson  = "<|content_invoke_tool_json|>";
        const std::string kEndMsg    = "<|end_message|>";
        const std::string kEndSample = "<|content_model_end_sampling|>";

        std::string s = raw_text;
        size_t es = s.find(kEndSample);
        if (es != std::string::npos) s = s.substr(0, es);

        // If raw text doesn't contain any Inkling-2 control tags, return directly as content
        if (s.find(kMsgModel) == std::string::npos &&
            s.find(kThink) == std::string::npos &&
            s.find(kText) == std::string::npos &&
            s.find(kToolJson) == std::string::npos) {
            res.content = trim_ws(s);
            return res;
        }

        size_t pos = 0;
        int call_idx = 0;
        while (pos < s.size()) {
            size_t mm = s.find(kMsgModel, pos);
            size_t seg_start = (mm != std::string::npos) ? (mm + kMsgModel.size()) : pos;
            size_t em = s.find(kEndMsg, seg_start);
            std::string seg = (em != std::string::npos)
                                  ? s.substr(seg_start, em - seg_start)
                                  : s.substr(seg_start);
            pos = (em != std::string::npos) ? (em + kEndMsg.size()) : s.size();

            size_t p_think = seg.find(kThink);
            size_t p_text  = seg.find(kText);
            size_t p_tool  = seg.find(kToolJson);

            if (p_think != std::string::npos && (p_text == std::string::npos || p_think < p_text) &&
                (p_tool == std::string::npos || p_think < p_tool)) {
                std::string piece = trim_ws(seg.substr(p_think + kThink.size()));
                if (!piece.empty()) {
                    if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
                    res.reasoning_content += piece;
                }
            } else if (p_tool != std::string::npos && (p_text == std::string::npos || p_tool < p_text)) {
                std::string header_fn = trim_ws(seg.substr(0, p_tool));
                std::string payload = trim_ws(seg.substr(p_tool + kToolJson.size()));
                Json parsed;
                std::string fn_name = header_fn;
                std::string args_str = "{}";
                if (Json::try_parse(payload, parsed) && parsed.is_object()) {
                    if (parsed.contains("name") && parsed.get("name").is_string()) {
                        fn_name = parsed.get("name").as_string();
                    }
                    if (parsed.contains("args") && parsed.get("args").is_object()) {
                        args_str = parsed.get("args").dump();
                    } else if (parsed.contains("arguments") && parsed.get("arguments").is_object()) {
                        args_str = parsed.get("arguments").dump();
                    }
                }
                if (!fn_name.empty()) {
                    ToolCall tc;
                    tc.id = "call_roq_" + std::to_string(++call_idx);
                    tc.name = fn_name;
                    tc.arguments_json = args_str;
                    res.tool_calls.push_back(std::move(tc));
                }
            } else if (p_text != std::string::npos) {
                std::string piece = seg.substr(p_text + kText.size());
                if (!res.content.empty() && !piece.empty()) res.content += "\n";
                res.content += piece;
            }
            if (mm == std::string::npos) break;
        }
        res.content = trim_ws(res.content);
        return res;
    }

    if (is_hy_v4_flash_) {
        ParsedAssistantResponse res;
        std::string body = raw_text;

        const std::string kHyEnd = "<｜hy_end:opensource｜>";
        size_t ep = body.find(kHyEnd);
        if (ep != std::string::npos) body = body.substr(0, ep);

        const std::string kThOpen  = "<think:opensource>";
        const std::string kThClose = "</think:opensource>";
        size_t close_t = body.find(kThClose);
        if (close_t != std::string::npos) {
            size_t open_t = body.find(kThOpen);
            size_t r0 = (open_t != std::string::npos && open_t < close_t) ? (open_t + kThOpen.size()) : 0;
            res.reasoning_content = trim_ws(body.substr(r0, close_t - r0));
            body = body.substr(close_t + kThClose.size());
        }

        const std::string kTcsOpen  = "<tool_calls:opensource>";
        const std::string kTcsClose = "</tool_calls:opensource>";
        const std::string kTcOpen   = "<tool_call:opensource>";
        const std::string kTcClose  = "</tool_call:opensource>";
        const std::string kAkOpen   = "<arg_key:opensource>";
        const std::string kAkClose  = "</arg_key:opensource>";
        const std::string kAvOpen   = "<arg_value:opensource>";
        const std::string kAvClose  = "</arg_value:opensource>";

        size_t tcs_p = body.find(kTcsOpen);
        size_t tc_p  = body.find(kTcOpen);
        size_t first_tc = std::min(tcs_p, tc_p);
        if (first_tc == std::string::npos) {
            res.content = trim_ws(body);
            return res;
        }
        res.content = trim_ws(body.substr(0, first_tc));
        std::string blk = body.substr(first_tc);
        size_t tcs_end = blk.find(kTcsClose);
        if (tcs_end != std::string::npos) blk = blk.substr(0, tcs_end);

        size_t scan = 0;
        int call_idx = 0;
        while (scan < blk.size()) {
            size_t c0 = blk.find(kTcOpen, scan);
            if (c0 == std::string::npos) break;
            size_t c1 = blk.find(kTcClose, c0 + kTcOpen.size());
            std::string call_str = (c1 != std::string::npos)
                ? blk.substr(c0 + kTcOpen.size(), c1 - (c0 + kTcOpen.size()))
                : blk.substr(c0 + kTcOpen.size());
            scan = (c1 != std::string::npos) ? (c1 + kTcClose.size()) : blk.size();

            size_t first_ak = call_str.find(kAkOpen);
            std::string fn_name = trim_ws((first_ak != std::string::npos) ? call_str.substr(0, first_ak) : call_str);
            if (fn_name.empty()) continue;

            const std::unordered_map<std::string, std::string>* ptypes = nullptr;
            for (const auto& td : tools) {
                if (td.name == fn_name) { ptypes = &td.param_types; break; }
            }

            Json args = Json::object();
            size_t ascan = (first_ak != std::string::npos) ? first_ak : call_str.size();
            while (ascan < call_str.size()) {
                size_t k0 = call_str.find(kAkOpen, ascan);
                if (k0 == std::string::npos) break;
                size_t k1 = call_str.find(kAkClose, k0 + kAkOpen.size());
                if (k1 == std::string::npos) break;
                std::string kname = trim_ws(call_str.substr(k0 + kAkOpen.size(), k1 - (k0 + kAkOpen.size())));
                size_t v0 = call_str.find(kAvOpen, k1 + kAkClose.size());
                if (v0 == std::string::npos) break;
                size_t v1 = call_str.find(kAvClose, v0 + kAvOpen.size());
                if (v1 == std::string::npos) break;
                std::string raw_v = call_str.substr(v0 + kAvOpen.size(), v1 - (v0 + kAvOpen.size()));
                ascan = v1 + kAvClose.size();
                std::string kind;
                if (ptypes) {
                    auto it = ptypes->find(kname);
                    if (it != ptypes->end()) kind = it->second;
                }
                args.set(kname, coerce_tool_param_value(raw_v, kind));
            }
            ToolCall tc;
            tc.id = "call_roq_" + std::to_string(++call_idx);
            tc.name = fn_name;
            tc.arguments_json = args.dump();
            res.tool_calls.push_back(std::move(tc));
        }
        return res;
    }

    ParsedAssistantResponse res;
    std::string body = raw_text;

    // 1. Extract reasoning_content if </think> is present (prompt already starts with <think> when thinking is ON!)
    size_t close_think = body.find("</think>");
    if (close_think != std::string::npos) {
        size_t open_think = body.find("<think>");
        size_t r_start = (open_think != std::string::npos && open_think < close_think) ? (open_think + 7) : 0;
        res.reasoning_content = trim_ws(body.substr(r_start, close_think - r_start));
        body = body.substr(close_think + 8);
    }

    // 2. Extract DeepSeek-V4.1 <｜DSML｜ calls> blocks if present (supports 1 or multiple blocks)
    const std::string kDsmlOpen = "<｜DSML｜ calls>";
    const std::string kDsmlClose = "</｜DSML｜ calls>";
    size_t dsml_pos = body.find(kDsmlOpen);
    if (is_deepseek_v4_ && dsml_pos != std::string::npos) {
        res.content = trim_ws(body.substr(0, dsml_pos));
        const std::string kInvOpen  = "<｜DSML｜ invoke name=\"";
        const std::string kInvClose = "</｜DSML｜ invoke>";
        const std::string kParOpen  = "<｜DSML｜ parameter name=\"";
        const std::string kParClose = "</｜DSML｜ parameter>";
        int call_idx = 0;
        size_t bscan = dsml_pos;
        while (bscan < body.size()) {
            size_t b0 = body.find(kDsmlOpen, bscan);
            if (b0 == std::string::npos) break;
            size_t dsml_end = body.find(kDsmlClose, b0 + kDsmlOpen.size());
            std::string calls_blk = (dsml_end != std::string::npos)
                ? body.substr(b0 + kDsmlOpen.size(), dsml_end - (b0 + kDsmlOpen.size()))
                : body.substr(b0 + kDsmlOpen.size());
            bscan = (dsml_end != std::string::npos) ? (dsml_end + kDsmlClose.size()) : body.size();
            size_t iscan = 0;
            while (iscan < calls_blk.size()) {
                size_t i0 = calls_blk.find(kInvOpen, iscan);
                if (i0 == std::string::npos) break;
                size_t n_start = i0 + kInvOpen.size();
                size_t n_end = calls_blk.find('"', n_start);
                if (n_end == std::string::npos) break;
                std::string fn_name = calls_blk.substr(n_start, n_end - n_start);
                size_t gt = calls_blk.find('>', n_end);
                if (gt == std::string::npos) break;
                size_t ic = calls_blk.find(kInvClose, gt + 1);
                std::string ibody = (ic != std::string::npos) ? calls_blk.substr(gt + 1, ic - (gt + 1)) : calls_blk.substr(gt + 1);
                iscan = (ic != std::string::npos) ? (ic + kInvClose.size()) : calls_blk.size();

                Json args = Json::object();
                size_t pscan = 0;
                while (pscan < ibody.size()) {
                    size_t p0 = ibody.find(kParOpen, pscan);
                    if (p0 == std::string::npos) break;
                    size_t pn0 = p0 + kParOpen.size();
                    size_t pn1 = ibody.find('"', pn0);
                    if (pn1 == std::string::npos) break;
                    std::string pname = ibody.substr(pn0, pn1 - pn0);
                    size_t pgt = ibody.find('>', pn1);
                    if (pgt == std::string::npos) break;
                    std::string attrs = ibody.substr(pn1, pgt - pn1);
                    bool is_str_attr = (attrs.find("string=\"false\"") == std::string::npos);
                    size_t pc = ibody.find(kParClose, pgt + 1);
                    if (pc == std::string::npos) break;
                    std::string raw_v = ibody.substr(pgt + 1, pc - (pgt + 1));
                    pscan = pc + kParClose.size();
                    if (!is_str_attr) {
                        Json pv;
                        if (Json::try_parse(raw_v, pv)) { args.set(pname, std::move(pv)); continue; }
                    }
                    args.set(pname, Json(raw_v));
                }
                ToolCall tc;
                tc.id = "call_roq_" + std::to_string(++call_idx);
                tc.name = fn_name;
                tc.arguments_json = args.dump();
                res.tool_calls.push_back(std::move(tc));
            }
        }
        return res;
    }

    // 2b. Extract LFM2 <|tool_call_start|>[fn(k=v, ...)]<|tool_call_end|> blocks if present
    const std::string kLfm2Open  = "<|tool_call_start|>";
    const std::string kLfm2Close = "<|tool_call_end|>";
    size_t lfm2_tc = body.find(kLfm2Open);
    if (is_lfm2_ && lfm2_tc != std::string::npos) {
        res.content = trim_ws(body.substr(0, lfm2_tc));
        size_t lfm2_end = body.find(kLfm2Close, lfm2_tc + kLfm2Open.size());
        std::string blk = trim_ws((lfm2_end != std::string::npos)
            ? body.substr(lfm2_tc + kLfm2Open.size(), lfm2_end - (lfm2_tc + kLfm2Open.size()))
            : body.substr(lfm2_tc + kLfm2Open.size()));
        if (!blk.empty() && blk.front() == '[' && blk.back() == ']') {
            blk = trim_ws(blk.substr(1, blk.size() - 2));
        }
        size_t p = 0;
        int call_idx = 0;
        while (p < blk.size()) {
            while (p < blk.size() && (blk[p] == ' ' || blk[p] == ',' || blk[p] == '\n' || blk[p] == '\r')) ++p;
            if (p >= blk.size()) break;
            size_t lp = blk.find('(', p);
            if (lp == std::string::npos) break;
            std::string fn_name = trim_ws(blk.substr(p, lp - p));
            // Find matching ')' respecting quotes & nested brackets
            size_t cur = lp + 1;
            int depth = 1;
            char in_q = 0;
            while (cur < blk.size() && depth > 0) {
                char c = blk[cur];
                if (in_q) {
                    if (c == '\\' && cur + 1 < blk.size()) { cur += 2; continue; }
                    if (c == in_q) in_q = 0;
                } else {
                    if (c == '\'' || c == '"') in_q = c;
                    else if (c == '(' || c == '[' || c == '{') ++depth;
                    else if (c == ')' || c == ']' || c == '}') --depth;
                }
                ++cur;
            }
            std::string args_str = (cur > lp + 1) ? blk.substr(lp + 1, cur - lp - 2) : "";
            p = cur;

            Json args = Json::object();
            size_t ap = 0;
            while (ap < args_str.size()) {
                while (ap < args_str.size() && (args_str[ap] == ' ' || args_str[ap] == ',')) ++ap;
                size_t eq = args_str.find('=', ap);
                if (eq == std::string::npos) break;
                std::string k = trim_ws(args_str.substr(ap, eq - ap));
                size_t vs = eq + 1;
                while (vs < args_str.size() && args_str[vs] == ' ') ++vs;
                size_t ve = vs;
                int vd = 0;
                char vq = 0;
                while (ve < args_str.size()) {
                    char c = args_str[ve];
                    if (vq) {
                        if (c == '\\' && ve + 1 < args_str.size()) { ve += 2; continue; }
                        if (c == vq) vq = 0;
                    } else {
                        if (c == '\'' || c == '"') vq = c;
                        else if (c == '[' || c == '{' || c == '(') ++vd;
                        else if (c == ']' || c == '}' || c == ')') --vd;
                        else if (c == ',' && vd == 0) break;
                    }
                    ++ve;
                }
                std::string raw_v = trim_ws(args_str.substr(vs, ve - vs));
                ap = (ve < args_str.size()) ? (ve + 1) : ve;
                if (raw_v.size() >= 2 && ((raw_v.front() == '\'' && raw_v.back() == '\'') ||
                                          (raw_v.front() == '"' && raw_v.back() == '"'))) {
                    std::string unq;
                    for (size_t qi = 1; qi + 1 < raw_v.size(); ++qi) {
                        if (raw_v[qi] == '\\' && qi + 2 < raw_v.size()) {
                            char nc = raw_v[++qi];
                            if (nc == 'n') unq.push_back('\n');
                            else if (nc == 'r') unq.push_back('\r');
                            else if (nc == 't') unq.push_back('\t');
                            else unq.push_back(nc);
                        } else unq.push_back(raw_v[qi]);
                    }
                    args.set(k, Json(unq));
                } else {
                    Json pv;
                    if (Json::try_parse(raw_v, pv)) args.set(k, std::move(pv));
                    else args.set(k, Json(raw_v));
                }
            }
            ToolCall tc;
            tc.id = "call_roq_" + std::to_string(++call_idx);
            tc.name = fn_name;
            tc.arguments_json = args.dump();
            res.tool_calls.push_back(std::move(tc));
        }
        return res;
    }

    // 2. Extract Qwen4 / LFM3 XML <tool_call> blocks
    const std::string kOpen = "<tool_call>";
    const std::string kClose = "</tool_call>";
    size_t first_tc = body.find(kOpen);
    if (first_tc == std::string::npos) {
        res.content = body;
        return res;
    }

    res.content = trim_ws(body.substr(0, first_tc));
    size_t scan = first_tc;
    int call_idx = 0;
    while (scan < body.size()) {
        size_t tc_start = body.find(kOpen, scan);
        if (tc_start == std::string::npos) break;
        size_t tc_end = body.find(kClose, tc_start + kOpen.size());
        if (tc_end == std::string::npos) break;

        std::string block = body.substr(tc_start + kOpen.size(), tc_end - (tc_start + kOpen.size()));
        scan = tc_end + kClose.size();

        // Parse <function=NAME> ... </function>
        size_t fn_pos = block.find("<function=");
        if (fn_pos == std::string::npos) continue;
        size_t fn_gt = block.find('>', fn_pos + 10);
        if (fn_gt == std::string::npos) continue;
        std::string fn_name = trim_ws(block.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
        if (fn_name.empty()) continue;

        size_t fn_end = block.rfind("</function>");
        std::string fn_body = (fn_end != std::string::npos && fn_end > fn_gt)
                                  ? block.substr(fn_gt + 1, fn_end - (fn_gt + 1))
                                  : block.substr(fn_gt + 1);

        // Look up schema types for this function if provided
        const std::unordered_map<std::string, std::string>* ptypes = nullptr;
        for (const auto& td : tools) {
            if (td.name == fn_name) { ptypes = &td.param_types; break; }
        }

        Json args = Json::object();
        size_t pscan = 0;
        while (pscan < fn_body.size()) {
            size_t p_open = fn_body.find("<parameter=", pscan);
            if (p_open == std::string::npos) break;
            size_t p_gt = fn_body.find('>', p_open + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = fn_body.substr(p_open + 11, p_gt - (p_open + 11));
            size_t val_start = p_gt + 1;
            if (val_start < fn_body.size() && fn_body[val_start] == '\r') ++val_start;
            if (val_start < fn_body.size() && fn_body[val_start] == '\n') ++val_start;

            size_t p_close = fn_body.find("</parameter>", val_start);
            if (p_close == std::string::npos) break;
            size_t val_end = p_close;
            if (val_end > val_start && fn_body[val_end - 1] == '\n') --val_end;
            if (val_end > val_start && fn_body[val_end - 1] == '\r') --val_end;

            std::string raw_val = fn_body.substr(val_start, val_end - val_start);
            std::string kind;
            if (ptypes) {
                auto it = ptypes->find(pname);
                if (it != ptypes->end()) kind = it->second;
            }
            args.set(pname, coerce_tool_param_value(raw_val, kind));
            pscan = p_close + 12;
        }

        ToolCall tc;
        tc.id = "call_roq_" + std::to_string(++call_idx);
        tc.name = fn_name;
        tc.arguments_json = args.dump();
        res.tool_calls.push_back(std::move(tc));
    }

    return res;
}

std::unique_ptr<ITokenizer> TokenizerRegistry::open(const std::string& tokenizer_path) {
    std::string resolved = tokenizer_path;
    {
        std::error_code ec;
        std::filesystem::path p(tokenizer_path);
        if (std::filesystem::is_directory(p, ec)) {
            if (std::filesystem::exists(p / "tekken.json", ec)) {
                resolved = (p / "tekken.json").string();
            } else if (std::filesystem::exists(p / "tokenizer-compat" / "tokenizer.json", ec)) {
                resolved = (p / "tokenizer-compat" / "tokenizer.json").string();
            } else if (std::filesystem::exists(p / "tokenizer.json", ec)) {
                resolved = (p / "tokenizer.json").string();
            }
        }
    }
    if (resolved.find("tekken.json") != std::string::npos) {
        auto tok = std::make_unique<TekkenTokenizer>();
        if (!tok->load(resolved)) return nullptr;
        return tok;
    }
    auto tok = std::make_unique<Qwen4Tokenizer>();
    if (!tok->load(resolved)) {
        return nullptr;
    }
    return tok;
}

} // namespace roq
