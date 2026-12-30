// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/tokenizer.h"
#include "roq/json.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

namespace roq {

namespace {

// ---- Base64 decoder (RFC 4648) ----
std::string base64_decode(const char* data, size_t len) {
    static constexpr auto kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(c - '0' + 52);
        t['+'] = 62;
        t['/'] = 63;
        return t;
    }();

    std::string out;
    out.reserve((len * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char ch = static_cast<unsigned char>(data[i]);
        if (ch == '=') break;
        int8_t v = kTable[ch];
        if (v < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFF));
        }
    }
    return out;
}

// ---- UTF-8 codepoint scanner & Unicode category classifier for Tekken v15 ----
struct Utf8Step {
    uint32_t cp;
    size_t len;
};

Utf8Step scan_utf8(const std::string& s, size_t i) {
    unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) return {b0, 1};
    if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80) return {cp, 2};
        }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800) return {cp, 3};
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000 && cp <= 0x10FFFF) return {cp, 4};
        }
    }
    return {0xFFFD, 1};
}

bool is_space_cp(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    return cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_number_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9)) return true;
    if ((cp >= 0x0966 && cp <= 0x096F) || (cp >= 0xFF10 && cp <= 0xFF19)) return true;
    if (cp >= 0x2070 && cp <= 0x2089) return true;
    return false;
}

bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x0483 && cp <= 0x0489) ||
           (cp >= 0x0591 && cp <= 0x05BD) || (cp >= 0x064B && cp <= 0x065F) ||
           (cp >= 0x0900 && cp <= 0x0903) || (cp >= 0x093A && cp <= 0x094F) ||
           (cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0xFE20 && cp <= 0xFE2F);
}

// ASCII + Latin + Greek/Cyrillic/Hebrew/Arabic/Devanagari/CJK/Hiragana/Katakana/Hangul letters
bool is_upper_only_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 0x00C0 && cp <= 0x00DE && cp != 0x00D7) return true;
    if (cp >= 0x0100 && cp <= 0x017E && (cp % 2 == 0)) return true;
    if (cp >= 0x0391 && cp <= 0x03AB) return true;
    if (cp >= 0x0400 && cp <= 0x042F) return true;
    return false;
}

bool is_lower_only_cp(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp == 0x00B5 || (cp >= 0x00DF && cp <= 0x00FF && cp != 0x00F7)) return true;
    if (cp >= 0x0101 && cp <= 0x017F && (cp % 2 == 1)) return true;
    if (cp >= 0x03B1 && cp <= 0x03CE) return true;
    if (cp >= 0x0430 && cp <= 0x045F) return true;
    return false;
}

// Caseless letters (Lo / Lm): CJK, Hiragana, Katakana, Hangul, Arabic, Hebrew, Devanagari, Thai, etc.
bool is_other_letter_cp(uint32_t cp) {
    if (cp == 0x00AA || cp == 0x00BA) return true;
    if (cp >= 0x0180 && cp <= 0x02FF) return true;
    if (cp >= 0x0531 && cp <= 0x064A) return true;
    if (cp >= 0x066E && cp <= 0x1FFF && !is_number_cp(cp) && !is_mark_cp(cp) && !is_space_cp(cp)) return true;
    if (cp >= 0x3041 && cp <= 0x30FF) return true; // Hiragana + Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

bool is_letter_cp(uint32_t cp) {
    return is_upper_only_cp(cp) || is_lower_only_cp(cp) || is_other_letter_cp(cp);
}

// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
bool is_upperish_cp(uint32_t cp) {
    return is_upper_only_cp(cp) || is_other_letter_cp(cp) || is_mark_cp(cp);
}

// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
bool is_lowerish_cp(uint32_t cp) {
    return is_lower_only_cp(cp) || is_other_letter_cp(cp) || is_mark_cp(cp);
}

// [^\r\n\p{L}\p{N}]
bool is_lead_cp(uint32_t cp) {
    return cp != '\r' && cp != '\n' && !is_letter_cp(cp) && !is_number_cp(cp);
}

// [^\s\p{L}\p{N}]
bool is_punct_cp(uint32_t cp) {
    return !is_space_cp(cp) && !is_letter_cp(cp) && !is_number_cp(cp);
}

bool is_crlf_slash_cp(uint32_t cp) {
    return cp == '\r' || cp == '\n' || cp == '/';
}

template <typename Pred>
size_t scan_run(const std::string& s, size_t i, Pred pred) {
    while (i < s.size()) {
        auto st = scan_utf8(s, i);
        if (!pred(st.cp)) break;
        i += st.len;
    }
    return i;
}

// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
size_t match_upper_then_lower(const std::string& s, size_t j) {
    size_t p = j;
    size_t last_both = std::string::npos;
    while (p < s.size()) {
        auto st = scan_utf8(s, p);
        if (!is_upperish_cp(st.cp)) break;
        if (is_lowerish_cp(st.cp)) last_both = p + st.len;
        p += st.len;
    }
    if (p < s.size()) {
        auto st = scan_utf8(s, p);
        if (is_lowerish_cp(st.cp)) return scan_run(s, p, is_lowerish_cp);
    }
    return last_both;
}

// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
size_t match_upper_run(const std::string& s, size_t j) {
    size_t e = scan_run(s, j, is_upperish_cp);
    if (e == j) return std::string::npos;
    return scan_run(s, e, is_lowerish_cp);
}

// Exact Tekken v15 regex piece boundary (matches nemochonk_tekken.zig nextPiece bit-for-bit)
size_t tekken_next_piece(const std::string& s, size_t i) {
    if (i >= s.size()) return std::string::npos;
    auto c = scan_utf8(s, i);

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    if (is_lead_cp(c.cp)) {
        size_t e = match_upper_then_lower(s, i + c.len);
        if (e != std::string::npos) return e;
    }
    {
        size_t e = match_upper_then_lower(s, i);
        if (e != std::string::npos) return e;
    }

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    if (is_lead_cp(c.cp)) {
        size_t e = match_upper_run(s, i + c.len);
        if (e != std::string::npos) return e;
    }
    {
        size_t e = match_upper_run(s, i);
        if (e != std::string::npos) return e;
    }

    // Alt 3 & 4: Right-to-left 3-digit grouping \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    if (is_number_cp(c.cp)) {
        size_t cnt = 0;
        size_t p = i;
        while (p < s.size()) {
            auto nc = scan_utf8(s, p);
            if (!is_number_cp(nc.cp)) break;
            ++cnt;
            p += nc.len;
        }
        size_t take = (cnt % 3 == 0) ? 3 : (cnt % 3);
        size_t e = i;
        for (size_t k = 0; k < take; ++k) {
            e += scan_utf8(s, e).len;
        }
        return e;
    }

    // Alt 5: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        size_t p0 = (c.cp == ' ') ? (i + c.len) : i;
        size_t p1 = scan_run(s, p0, is_punct_cp);
        if (p1 > p0) return scan_run(s, p1, is_crlf_slash_cp);
    }

    // Alt 6, 7, 8: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if (is_space_cp(c.cp)) {
        size_t p = i;
        size_t last_nl = std::string::npos;
        size_t prev_space = i;
        size_t count = 0;
        while (p < s.size()) {
            auto sc = scan_utf8(s, p);
            if (!is_space_cp(sc.cp)) break;
            prev_space = p;
            p += sc.len;
            ++count;
            if (sc.cp == '\r' || sc.cp == '\n') last_nl = p;
        }
        if (last_nl != std::string::npos) return last_nl;
        if (p < s.size() && count > 1) return prev_space;
        return p;
    }

    return i + c.len;
}

// ---- Fast streaming JSON helpers for 261K-entry tekken.json ----
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

bool read_json_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                    }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool read_json_uint(const std::string& s, size_t& i, uint32_t& out) {
    skip_ws(s, i);
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    uint64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    out = static_cast<uint32_t>(v);
    return true;
}

void skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    char c = s[i];
    if (c == '"') {
        ++i;
        while (i < s.size()) {
            if (s[i] == '\\') { i += 2; continue; }
            if (s[i] == '"') { ++i; return; }
            ++i;
        }
    } else if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (i < s.size()) {
            char ch = s[i++];
            if (in_str) {
                if (ch == '\\' && i < s.size()) ++i;
                else if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == open) ++depth;
                else if (ch == close && --depth == 0) return;
            }
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
            ++i;
        }
    }
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

size_t skip_spaces_pos(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

size_t find_balanced_json_end(const std::string& s, size_t start) {
    if (start >= s.size()) return std::string::npos;
    char open = s[start];
    char close = (open == '{') ? '}' : (open == '[' ? ']' : 0);
    if (!close) return std::string::npos;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = start; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == open) ++depth;
            else if (c == close) {
                if (--depth == 0) return i + 1;
            }
        }
    }
    return std::string::npos;
}

std::string strip_glued_call_id(const std::string& raw_name) {
    size_t pos = raw_name.rfind("call_");
    if (pos != std::string::npos && pos > 0) {
        size_t suf_len = raw_name.size() - (pos + 5);
        if (suf_len >= 12) {
            bool all_hex = true;
            for (size_t i = pos + 5; i < raw_name.size(); ++i) {
                if (!std::isxdigit(static_cast<unsigned char>(raw_name[i]))) {
                    all_hex = false;
                    break;
                }
            }
            if (all_hex) return trim_ws(raw_name.substr(0, pos));
        }
    }
    return trim_ws(raw_name);
}

} // namespace

bool TekkenTokenizer::load(const std::string& tekken_json_path) {
    std::ifstream ifs(tekken_json_path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string raw = ss.str();

    num_special_ = 1000;
    vocab_size_ = 262144;
    std::vector<std::pair<uint32_t, std::string>> vocab_entries;
    vocab_entries.reserve(261144);
    std::vector<SpecialTok> sp_entries;

    size_t i = 0;
    skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '{') return false;
    ++i;

    std::string key, tmp_s;
    while (i < raw.size()) {
        skip_ws(raw, i);
        if (i < raw.size() && raw[i] == '}') { ++i; break; }
        if (i < raw.size() && raw[i] == ',') { ++i; continue; }
        if (!read_json_string(raw, i, key)) return false;
        skip_ws(raw, i);
        if (i >= raw.size() || raw[i] != ':') return false;
        ++i;
        skip_ws(raw, i);

        if (key == "config") {
            if (i >= raw.size() || raw[i] != '{') return false;
            ++i;
            std::string ck;
            while (i < raw.size()) {
                skip_ws(raw, i);
                if (raw[i] == '}') { ++i; break; }
                if (raw[i] == ',') { ++i; continue; }
                if (!read_json_string(raw, i, ck)) return false;
                skip_ws(raw, i);
                if (raw[i] != ':') return false;
                ++i;
                if (ck == "default_num_special_tokens") {
                    read_json_uint(raw, i, num_special_);
                } else if (ck == "default_vocab_size") {
                    uint32_t vs = 262144;
                    read_json_uint(raw, i, vs);
                    vocab_size_ = static_cast<int>(vs);
                } else {
                    skip_json_value(raw, i);
                }
            }
        } else if (key == "special_tokens") {
            if (i >= raw.size() || raw[i] != '[') return false;
            ++i;
            while (i < raw.size()) {
                skip_ws(raw, i);
                if (raw[i] == ']') { ++i; break; }
                if (raw[i] == ',') { ++i; continue; }
                if (raw[i] != '{') return false;
                ++i;
                SpecialTok sp;
                std::string sk;
                while (i < raw.size()) {
                    skip_ws(raw, i);
                    if (raw[i] == '}') { ++i; break; }
                    if (raw[i] == ',') { ++i; continue; }
                    if (!read_json_string(raw, i, sk)) return false;
                    skip_ws(raw, i);
                    if (raw[i] != ':') return false;
                    ++i;
                    if (sk == "rank") {
                        read_json_uint(raw, i, sp.rank);
                    } else if (sk == "token_str") {
                        read_json_string(raw, i, sp.str);
                    } else if (sk == "is_control") {
                        skip_ws(raw, i);
                        if (raw.compare(i, 4, "true") == 0) { sp.is_control = true; i += 4; }
                        else if (raw.compare(i, 5, "false") == 0) { sp.is_control = false; i += 5; }
                        else skip_json_value(raw, i);
                    } else {
                        skip_json_value(raw, i);
                    }
                }
                sp_entries.push_back(std::move(sp));
            }
        } else if (key == "vocab") {
            if (i >= raw.size() || raw[i] != '[') return false;
            ++i;
            std::string vk, b64;
            while (i < raw.size()) {
                skip_ws(raw, i);
                if (raw[i] == ']') { ++i; break; }
                if (raw[i] == ',') { ++i; continue; }
                if (raw[i] != '{') return false;
                ++i;
                uint32_t rank = 0;
                b64.clear();
                while (i < raw.size()) {
                    skip_ws(raw, i);
                    if (raw[i] == '}') { ++i; break; }
                    if (raw[i] == ',') { ++i; continue; }
                    if (!read_json_string(raw, i, vk)) return false;
                    skip_ws(raw, i);
                    if (raw[i] != ':') return false;
                    ++i;
                    if (vk == "rank") {
                        read_json_uint(raw, i, rank);
                    } else if (vk == "token_bytes") {
                        read_json_string(raw, i, b64);
                    } else {
                        skip_json_value(raw, i);
                    }
                }
                vocab_entries.emplace_back(rank, base64_decode(b64.data(), b64.size()));
            }
        } else {
            skip_json_value(raw, i);
        }
    }

    uint32_t n_vocab = (static_cast<uint32_t>(vocab_size_) > num_special_)
                           ? (static_cast<uint32_t>(vocab_size_) - num_special_)
                           : static_cast<uint32_t>(vocab_entries.size());
    vocab_size_ = static_cast<int>(num_special_ + n_vocab);
    vocab_bytes_.assign(n_vocab, {});
    ranks_.clear();
    ranks_.reserve(n_vocab);
    for (auto& kv : vocab_entries) {
        if (kv.first < n_vocab) {
            vocab_bytes_[kv.first] = std::move(kv.second);
            ranks_[vocab_bytes_[kv.first]] = kv.first;
        }
    }

    specials_.resize(num_special_);
    for (uint32_t idx = 0; idx < num_special_; ++idx) {
        specials_[idx] = {idx, "", true};
    }
    special_lookup_.clear();
    named_specials_.clear();
    for (const auto& sp : sp_entries) {
        if (sp.rank < num_special_) {
            specials_[sp.rank] = sp;
            if (!sp.str.empty()) {
                special_lookup_[sp.str] = sp.rank;
                if (sp.str.rfind("<SPECIAL_", 0) != 0) {
                    named_specials_.push_back(sp);
                }
            }
        }
    }
    std::sort(named_specials_.begin(), named_specials_.end(),
              [](const SpecialTok& a, const SpecialTok& b) { return a.str.size() > b.str.size(); });

    if (auto it = special_lookup_.find("<s>"); it != special_lookup_.end()) bos_id_ = static_cast<int32_t>(it->second);
    if (auto it = special_lookup_.find("</s>"); it != special_lookup_.end()) eos_id_ = static_cast<int32_t>(it->second);

    return !vocab_bytes_.empty();
}

void TekkenTokenizer::bpe_merge(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (auto it = ranks_.find(piece); it != ranks_.end()) {
        out.push_back(static_cast<int32_t>(num_special_ + it->second));
        return;
    }
    if (piece.size() == 1) {
        out.push_back(static_cast<int32_t>(num_special_ + static_cast<unsigned char>(piece[0])));
        return;
    }

    struct Part { size_t start; uint32_t rank; };
    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();

    std::vector<Part> parts(piece.size() + 1);
    size_t n = piece.size();
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = kInf;
        if (i + 1 < n) {
            auto it = ranks_.find(piece.substr(i, 2));
            if (it != ranks_.end()) r = it->second;
        }
        parts[i] = {i, r};
    }
    parts[n] = {piece.size(), kInf};

    while (n > 1) {
        uint32_t best_r = kInf;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (parts[i].rank < best_r) {
                best_r = parts[i].rank;
                best_i = i;
            }
        }
        if (best_r == kInf) break;

        for (size_t k = best_i + 1; k < n; ++k) parts[k] = parts[k + 1];
        --n;

        if (best_i > 0) {
            size_t s0 = parts[best_i - 1].start;
            size_t e0 = parts[best_i + 1].start;
            auto it = ranks_.find(piece.substr(s0, e0 - s0));
            parts[best_i - 1].rank = (it != ranks_.end()) ? it->second : kInf;
        }
        if (best_i + 1 < n) {
            size_t s1 = parts[best_i].start;
            size_t e1 = parts[best_i + 2].start;
            auto it = ranks_.find(piece.substr(s1, e1 - s1));
            parts[best_i].rank = (it != ranks_.end()) ? it->second : kInf;
        } else {
            parts[best_i].rank = kInf;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        std::string seg = piece.substr(parts[i].start, parts[i + 1].start - parts[i].start);
        auto it = ranks_.find(seg);
        uint32_t r = (it != ranks_.end()) ? it->second : static_cast<unsigned char>(seg[0]);
        out.push_back(static_cast<int32_t>(num_special_ + r));
    }
}

void TekkenTokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out) const {
    size_t i = 0;
    while (i < text.size()) {
        size_t end = tekken_next_piece(text, i);
        if (end == std::string::npos || end <= i) break;
        bpe_merge(text.substr(i, end - i), out);
        i = end;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special || named_specials_.empty()) {
        encode_plain(text, out);
        return out;
    }
    size_t pos = 0, scan = 0;
    while (scan < text.size()) {
        char b = text[scan];
        if (b == '[' || b == '<') {
            const SpecialTok* matched = nullptr;
            for (const auto& sp : named_specials_) {
                if (text.size() - scan >= sp.str.size() &&
                    text.compare(scan, sp.str.size(), sp.str) == 0) {
                    matched = &sp;
                    break;
                }
            }
            if (matched) {
                if (scan > pos) encode_plain(text.substr(pos, scan - pos), out);
                out.push_back(static_cast<int32_t>(matched->rank));
                scan += matched->str.size();
                pos = scan;
                continue;
            }
        }
        ++scan;
    }
    if (pos < text.size()) encode_plain(text.substr(pos), out);
    return out;
}

std::string TekkenTokenizer::decode_token(int32_t id) const {
    if (id < 0) return "";
    uint32_t uid = static_cast<uint32_t>(id);
    if (uid < num_special_) {
        const auto& sp = specials_[uid];
        if (!sp.str.empty() && !sp.is_control) return sp.str;
        // Preserve structural reasoning & tool-call control tags so response parser & streaming work cleanly
        if (sp.str == "[THINK]" || sp.str == "[/THINK]" ||
            sp.str == "[TOOL_CALLS]" || sp.str == "[ARGS]" || sp.str == "[CALL_ID]") {
            return sp.str;
        }
        return "";
    }
    uint32_t rank = uid - num_special_;
    if (rank < vocab_bytes_.size()) return vocab_bytes_[rank];
    return "";
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::vector<int32_t> TekkenTokenizer::apply_chat_template(const std::vector<Message>& messages,
                                                          bool add_generation_prompt,
                                                          bool enable_thinking) const {
    ChatTemplateOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    opts.enable_thinking = enable_thinking;
    return apply_chat_template(messages, opts);
}

std::vector<int32_t> TekkenTokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                                          const ChatTemplateOptions& opts) const {
    auto push_seg = [&](std::vector<int32_t>& out, const std::string& text, bool allow_sp) {
        if (text.empty()) return;
        auto ids = encode(text, allow_sp);
        out.insert(out.end(), ids.begin(), ids.end());
    };

    std::vector<int32_t> out;
    out.push_back(bos_id_);

    // 1. Leading system / developer messages
    size_t start_idx = 0;
    std::string sys_buf;
    while (start_idx < messages.size() &&
           (messages[start_idx].role == "system" || messages[start_idx].role == "developer")) {
        if (!messages[start_idx].content.empty()) {
            if (!sys_buf.empty()) sys_buf += "\n\n";
            sys_buf += messages[start_idx].content;
        }
        ++start_idx;
    }
    if (!sys_buf.empty()) {
        push_seg(out, "[SYSTEM_PROMPT]", true);
        push_seg(out, sys_buf, false);
        push_seg(out, "[/SYSTEM_PROMPT]", true);
    }

    // 2. Model settings (reasoning_effort: low / high / max; none/off omits block)
    const std::string& re = opts.reasoning_effort;
    bool effort_none = (re == "none" || re == "off");
    if (!effort_none && (opts.enable_thinking || !re.empty())) {
        std::string eff = "high";
        if (re == "low" || re == "minimal") eff = "low";
        else if (re == "max" || re == "xhigh") eff = "max";
        push_seg(out, "[MODEL_SETTINGS]", true);
        push_seg(out, std::string("{\"reasoning_effort\":\"") + eff + "\"}", false);
        push_seg(out, "[/MODEL_SETTINGS]", true);
    }

    // 3. Available tools
    if (!opts.tools.empty()) {
        std::string tbuf = "[";
        for (size_t i = 0; i < opts.tools.size(); ++i) {
            if (i > 0) tbuf.push_back(',');
            tbuf += opts.tools[i].raw_json;
        }
        tbuf.push_back(']');
        push_seg(out, "[AVAILABLE_TOOLS]", true);
        push_seg(out, tbuf, false);
        push_seg(out, "[/AVAILABLE_TOOLS]", true);
    }

    // 4. Conversation turns
    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            push_seg(out, "[INST]", true);
            // Preserve exact [IMG] placeholder tokens (id=10) while sanitizing all other user special tokens
            const std::string kImg = "[IMG]";
            auto img_it = special_lookup_.find(kImg);
            if (img_it != special_lookup_.end() && m.content.find(kImg) != std::string::npos) {
                size_t p = 0;
                while (p < m.content.size()) {
                    size_t f = m.content.find(kImg, p);
                    if (f == std::string::npos) { push_seg(out, m.content.substr(p), false); break; }
                    if (f > p) push_seg(out, m.content.substr(p, f - p), false);
                    out.push_back(static_cast<int32_t>(img_it->second));
                    p = f + kImg.size();
                }
            } else {
                push_seg(out, m.content, false);
            }
            push_seg(out, "[/INST]", true);
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty() && opts.preserve_thinking) {
                push_seg(out, "[THINK]", true);
                push_seg(out, m.reasoning_content, false);
                push_seg(out, "[/THINK]", true);
            }
            if (!m.content.empty()) push_seg(out, m.content, false);
            for (const auto& tc : m.tool_calls) {
                std::string args = trim_ws(tc.arguments_json);
                if (args.empty()) args = "{}";
                push_seg(out, "[TOOL_CALLS]", true);
                push_seg(out, tc.name, false);
                push_seg(out, "[ARGS]", true);
                push_seg(out, args, false);
            }
            out.push_back(eos_id_);
        } else if (m.role == "tool") {
            push_seg(out, "[TOOL_RESULTS]", true);
            push_seg(out, "[TOOL_CONTENT]", true);
            push_seg(out, m.content, false);
            push_seg(out, "[/TOOL_RESULTS]", true);
        } else if (m.role == "system" || m.role == "developer") {
            push_seg(out, "[SYSTEM_PROMPT]", true);
            push_seg(out, m.content, false);
            push_seg(out, "[/SYSTEM_PROMPT]", true);
        }
    }

    // If caller explicitly disabled reasoning (reasoning_effort=off/none), pre-close [THINK][/THINK]
    // so Mistral-5 skips internal chain-of-thought and answers or invokes tools immediately!
    if (opts.add_generation_prompt && effort_none) {
        push_seg(out, "[THINK][/THINK]", true);
    }

    return out;
}

ParsedAssistantResponse TekkenTokenizer::parse_assistant_response(
    const std::string& raw_text, const std::vector<ToolDef>& /*tools*/) const {
    ParsedAssistantResponse res;
    std::string body = raw_text;

    // 1. Extract [THINK]...[/THINK] reasoning block
    const std::string kThinkOpen = "[THINK]";
    const std::string kThinkClose = "[/THINK]";
    size_t t_close = body.find(kThinkClose);
    if (t_close != std::string::npos) {
        size_t t_open = body.find(kThinkOpen);
        size_t r_start = (t_open != std::string::npos && t_open < t_close)
                             ? (t_open + kThinkOpen.size())
                             : 0;
        res.reasoning_content = trim_ws(body.substr(r_start, t_close - r_start));
        body = body.substr(t_close + kThinkClose.size());
    }

    // 2. Parse Mistral-5 [TOOL_CALLS] blocks ([ARGS]{...}, ({...}), {...}, or JSON array)
    const std::string kOpen = "[TOOL_CALLS]";
    const std::string kArgs = "[ARGS]";
    const std::string kCallId = "[CALL_ID]";

    size_t first = body.find(kOpen);
    if (first == std::string::npos) {
        res.content = trim_ws(body);
        return res;
    }

    res.content = trim_ws(body.substr(0, first));
    int call_idx = 0;
    size_t at = first;
    while (at != std::string::npos) {
        size_t body_start = skip_spaces_pos(body, at + kOpen.size());
        if (body_start >= body.size()) break;

        if (body[body_start] == '[') {
            size_t arr_end = find_balanced_json_end(body, body_start);
            if (arr_end == std::string::npos) break;
            Json parsed;
            if (Json::try_parse(body.substr(body_start, arr_end - body_start), parsed) && parsed.is_array()) {
                for (const auto& item : parsed.as_array()) {
                    if (!item.is_object()) continue;
                    std::string nm = strip_glued_call_id(item.get("name").as_string());
                    if (nm.empty()) continue;
                    std::string args_str = "{}";
                    if (item.contains("arguments")) {
                        const auto& av = item.get("arguments");
                        args_str = av.is_string() ? av.as_string() : av.dump();
                    }
                    res.tool_calls.push_back({"call_roq_" + std::to_string(++call_idx), nm, args_str});
                }
            }
            at = body.find(kOpen, arr_end);
            continue;
        }

        // Single call: NAME [CALL_ID]... [ARGS]{...} | NAME({...}) | NAME{...}
        size_t scan = body_start;
        bool parsed_one = false;
        size_t next_pos = body_start;
        while (scan < body.size()) {
            if (body.compare(scan, kOpen.size(), kOpen) == 0) break;
            if (body.compare(scan, kCallId.size(), kCallId) == 0) {
                scan += kCallId.size();
                continue;
            }
            if (body.compare(scan, kArgs.size(), kArgs) == 0) {
                std::string hdr = body.substr(body_start, scan - body_start);
                size_t idp = hdr.find(kCallId);
                std::string name = strip_glued_call_id(idp != std::string::npos ? hdr.substr(0, idp) : hdr);
                size_t js = skip_spaces_pos(body, scan + kArgs.size());
                size_t je = find_balanced_json_end(body, js);
                if (je != std::string::npos && !name.empty()) {
                    res.tool_calls.push_back({"call_roq_" + std::to_string(++call_idx), name, body.substr(js, je - js)});
                    next_pos = je;
                    parsed_one = true;
                }
                break;
            }
            if (body[scan] == '(') {
                std::string hdr = body.substr(body_start, scan - body_start);
                size_t idp = hdr.find(kCallId);
                std::string name = strip_glued_call_id(idp != std::string::npos ? hdr.substr(0, idp) : hdr);
                size_t js = skip_spaces_pos(body, scan + 1);
                if (js < body.size() && body[js] == '{') {
                    size_t je = find_balanced_json_end(body, js);
                    if (je != std::string::npos && !name.empty()) {
                        size_t after = skip_spaces_pos(body, je);
                        if (after < body.size() && body[after] == ')') {
                            res.tool_calls.push_back({"call_roq_" + std::to_string(++call_idx), name, body.substr(js, je - js)});
                            next_pos = after + 1;
                            parsed_one = true;
                        }
                    }
                }
                break;
            }
            if (body[scan] == '{') {
                std::string hdr = body.substr(body_start, scan - body_start);
                size_t idp = hdr.find(kCallId);
                std::string name = strip_glued_call_id(idp != std::string::npos ? hdr.substr(0, idp) : hdr);
                size_t je = find_balanced_json_end(body, scan);
                if (je != std::string::npos && !name.empty()) {
                    res.tool_calls.push_back({"call_roq_" + std::to_string(++call_idx), name, body.substr(scan, je - scan)});
                    next_pos = je;
                    parsed_one = true;
                }
                break;
            }
            ++scan;
        }
        at = body.find(kOpen, parsed_one ? next_pos : body_start);
    }

    return res;
}

std::vector<uint32_t> TekkenTokenizer::build_ascii_shortlist(uint32_t max_short) const {
    uint32_t target = std::min<uint32_t>(static_cast<uint32_t>(vocab_size_), max_short);
    std::vector<uint32_t> out;
    out.reserve(target);
    std::vector<uint8_t> picked(vocab_size_, 0);

    auto take = [&](uint32_t id) {
        if (out.size() < target && id < static_cast<uint32_t>(vocab_size_) && !picked[id]) {
            picked[id] = 1;
            out.push_back(id);
        }
    };

    // 1. Specials (0..num_special_-1)
    for (uint32_t id = 0; id < num_special_; ++id) take(id);
    // 2. Raw single-byte tokens (num_special_..num_special_+255)
    for (uint32_t id = num_special_; id < num_special_ + 256; ++id) take(id);
    // 3. Pure ASCII + common Latin/math UTF-8 tokens in BPE merge-rank order
    for (size_t r = 0; r < vocab_bytes_.size() && out.size() < target; ++r) {
        const std::string& bytes = vocab_bytes_[r];
        if (bytes.empty()) continue;
        bool ok = true;
        size_t bi = 0;
        while (bi < bytes.size()) {
            unsigned char b0 = static_cast<unsigned char>(bytes[bi]);
            if (b0 < 0x80) { ++bi; continue; }
            auto st = scan_utf8(bytes, bi);
            if (st.cp == 0xFFFD ||
                !((st.cp >= 0x00A0 && st.cp <= 0x024F) || (st.cp >= 0x2000 && st.cp <= 0x22FF))) {
                ok = false;
                break;
            }
            bi += st.len;
        }
        if (ok) take(num_special_ + static_cast<uint32_t>(r));
    }
    // 4. Fill any remainder with lowest-rank tokens
    for (uint32_t id = 0; id < static_cast<uint32_t>(vocab_size_) && out.size() < target; ++id) {
        take(id);
    }
    return out;
}

} // namespace roq
