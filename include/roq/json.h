// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace roq {

// Lightweight zero-dependency RFC 8259 JSON parser & serializer for OpenAI API + Qwen4 tool calling
class Json {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Json() : type_(Type::Null) {}
    Json(std::nullptr_t) : type_(Type::Null) {}
    Json(bool b) : type_(Type::Bool), b_(b) {}
    Json(int v) : type_(Type::Int), i_(v) {}
    Json(int64_t v) : type_(Type::Int), i_(v) {}
    Json(double v) : type_(Type::Double), d_(v) {}
    Json(const char* s) : type_(Type::String), s_(s ? s : "") {}
    Json(std::string s) : type_(Type::String), s_(std::move(s)) {}

    static Json array() { Json j; j.type_ = Type::Array; return j; }
    static Json object() { Json j; j.type_ = Type::Object; return j; }

    Type type() const { return type_; }
    bool is_null()   const { return type_ == Type::Null; }
    bool is_bool()   const { return type_ == Type::Bool; }
    bool is_int()    const { return type_ == Type::Int; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array()  const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? b_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (type_ == Type::Int) return i_;
        if (type_ == Type::Double) return static_cast<int64_t>(d_);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type_ == Type::Double) return d_;
        if (type_ == Type::Int) return static_cast<double>(i_);
        return def;
    }
    const std::string& as_string() const {
        static const std::string kEmpty;
        return is_string() ? s_ : kEmpty;
    }
    const std::vector<Json>& as_array() const {
        static const std::vector<Json> kEmpty;
        return is_array() ? arr_ : kEmpty;
    }
    std::vector<Json>& as_array_mut() {
        if (type_ != Type::Array) { type_ = Type::Array; arr_.clear(); }
        return arr_;
    }
    const std::vector<std::pair<std::string, Json>>& as_object() const {
        static const std::vector<std::pair<std::string, Json>> kEmpty;
        return is_object() ? obj_ : kEmpty;
    }

    void push_back(Json v) {
        if (type_ != Type::Array) { type_ = Type::Array; arr_.clear(); }
        arr_.push_back(std::move(v));
    }

    void set(const std::string& key, Json val) {
        if (type_ != Type::Object) { type_ = Type::Object; obj_.clear(); }
        for (auto& kv : obj_) {
            if (kv.first == key) { kv.second = std::move(val); return; }
        }
        obj_.emplace_back(key, std::move(val));
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        for (const auto& kv : obj_) if (kv.first == key) return true;
        return false;
    }

    const Json& get(const std::string& key) const {
        static const Json kNull;
        if (!is_object()) return kNull;
        for (const auto& kv : obj_) if (kv.first == key) return kv.second;
        return kNull;
    }

    std::string dump() const {
        std::string out;
        dump_into(out);
        return out;
    }

    static std::string escape_string(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        return out;
    }

    static bool try_parse(const std::string& text, Json& out) {
        size_t pos = 0;
        if (!parse_value(text, pos, out)) return false;
        skip_ws(text, pos);
        return pos == text.size();
    }

    static Json parse(const std::string& text) {
        Json out;
        size_t pos = 0;
        if (!parse_value(text, pos, out)) {
            throw std::runtime_error("Invalid JSON input");
        }
        return out;
    }

private:
    Type type_ = Type::Null;
    bool b_ = false;
    int64_t i_ = 0;
    double d_ = 0.0;
    std::string s_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_; // preserves insertion order!

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
        if (i + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    static bool parse_string(const std::string& s, size_t& i, std::string& out) {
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
                        uint32_t cp = 0;
                        if (!parse_hex4(s, i, cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            size_t save = i;
                            i += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(s, i, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                i = save;
                            }
                        }
                        append_utf8(out, cp);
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

    static bool parse_value(const std::string& s, size_t& i, Json& out) {
        skip_ws(s, i);
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') {
            std::string str;
            if (!parse_string(s, i, str)) return false;
            out = Json(std::move(str));
            return true;
        }
        if (c == '{') {
            ++i;
            Json obj = Json::object();
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; out = std::move(obj); return true; }
            while (i < s.size()) {
                skip_ws(s, i);
                std::string key;
                if (!parse_string(s, i, key)) return false;
                skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                Json val;
                if (!parse_value(s, i, val)) return false;
                obj.set(key, std::move(val));
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; out = std::move(obj); return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++i;
            Json arr = Json::array();
            skip_ws(s, i);
            if (i < s.size() && s[i] == ']') { ++i; out = std::move(arr); return true; }
            while (i < s.size()) {
                Json elem;
                if (!parse_value(s, i, elem)) return false;
                arr.push_back(std::move(elem));
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; out = std::move(arr); return true; }
                return false;
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0)  { i += 4; out = Json(true); return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = Json(false); return true; }
        if (s.compare(i, 4, "null") == 0)  { i += 4; out = Json(nullptr); return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = i;
            if (s[i] == '-') ++i;
            bool is_float = false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i < s.size() && s[i] == '.') {
                is_float = true; ++i;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
                is_float = true; ++i;
                if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            std::string num = s.substr(start, i - start);
            try {
                if (is_float) out = Json(std::stod(num));
                else          out = Json(static_cast<int64_t>(std::stoll(num)));
                return true;
            } catch (...) {
                try { out = Json(std::stod(num)); return true; } catch (...) { return false; }
            }
        }
        return false;
    }

    void dump_into(std::string& out) const {
        switch (type_) {
            case Type::Null:   out += "null"; break;
            case Type::Bool:   out += (b_ ? "true" : "false"); break;
            case Type::Int:    out += std::to_string(i_); break;
            case Type::Double: {
                if (!std::isfinite(d_)) { out += "null"; break; }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", d_);
                out += buf;
                break;
            }
            case Type::String:
                out.push_back('"');
                out += escape_string(s_);
                out.push_back('"');
                break;
            case Type::Array:
                out.push_back('[');
                for (size_t k = 0; k < arr_.size(); ++k) {
                    if (k > 0) out.push_back(',');
                    arr_[k].dump_into(out);
                }
                out.push_back(']');
                break;
            case Type::Object:
                out.push_back('{');
                for (size_t k = 0; k < obj_.size(); ++k) {
                    if (k > 0) out.push_back(',');
                    out.push_back('"');
                    out += escape_string(obj_[k].first);
                    out += "\":";
                    obj_[k].second.dump_into(out);
                }
                out.push_back('}');
                break;
        }
    }
};

} // namespace roq
