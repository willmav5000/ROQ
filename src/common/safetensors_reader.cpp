// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/safetensors.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t fp32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Minimal fast JSON parser specifically for safetensors header {"tensor":{"dtype":"BF16","shape":[...],"data_offsets":[a,b]}, ...}
void skip_ws(const char* s, size_t len, size_t& i) {
    while (i < len && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

std::string parse_string(const char* s, size_t len, size_t& i) {
    skip_ws(s, len, i);
    if (i >= len || s[i] != '"') throw std::runtime_error("Expected '\"' in safetensors JSON");
    ++i;
    std::string out;
    while (i < len && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < len) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i >= len) throw std::runtime_error("Unterminated string in safetensors JSON");
    ++i;
    return out;
}

int64_t parse_int(const char* s, size_t len, size_t& i) {
    skip_ws(s, len, i);
    bool neg = false;
    if (i < len && s[i] == '-') { neg = true; ++i; }
    int64_t v = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i++] - '0');
    }
    return neg ? -v : v;
}

void skip_value(const char* s, size_t len, size_t& i) {
    skip_ws(s, len, i);
    if (i >= len) return;
    if (s[i] == '"') {
        parse_string(s, len, i);
    } else if (s[i] == '{') {
        ++i;
        skip_ws(s, len, i);
        while (i < len && s[i] != '}') {
            parse_string(s, len, i);
            skip_ws(s, len, i);
            if (i < len && s[i] == ':') ++i;
            skip_value(s, len, i);
            skip_ws(s, len, i);
            if (i < len && s[i] == ',') ++i;
            skip_ws(s, len, i);
        }
        if (i < len) ++i;
    } else if (s[i] == '[') {
        ++i;
        skip_ws(s, len, i);
        while (i < len && s[i] != ']') {
            skip_value(s, len, i);
            skip_ws(s, len, i);
            if (i < len && s[i] == ',') ++i;
            skip_ws(s, len, i);
        }
        if (i < len) ++i;
    } else {
        while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
    }
}

} // namespace

SafeTensorsDir::SafeTensorsDir(const std::string& dir_path) {
    std::vector<std::string> files;
    if (fs::is_regular_file(dir_path)) {
        files.push_back(dir_path);
    } else {
        for (const auto& entry : fs::directory_iterator(dir_path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                files.push_back(entry.path().string());
            }
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in " + dir_path);
    }

    shards_.resize(files.size());
    for (size_t idx = 0; idx < files.size(); ++idx) {
        shards_[idx].path = files[idx];
        shards_[idx].fd = ::open(files[idx].c_str(), O_RDONLY);
        if (shards_[idx].fd < 0) {
            throw std::runtime_error("Failed to open shard: " + files[idx]);
        }
        struct stat st{};
        if (::fstat(shards_[idx].fd, &st) != 0) {
            throw std::runtime_error("fstat failed on shard: " + files[idx]);
        }
        shards_[idx].size = static_cast<size_t>(st.st_size);
        shards_[idx].base = ::mmap(nullptr, shards_[idx].size, PROT_READ, MAP_PRIVATE, shards_[idx].fd, 0);
        if (shards_[idx].base == MAP_FAILED) {
            throw std::runtime_error("mmap failed on shard: " + files[idx]);
        }
        parse_shard(idx);
    }
}

SafeTensorsDir::~SafeTensorsDir() {
    for (auto& s : shards_) {
        if (s.base && s.base != MAP_FAILED) ::munmap(s.base, s.size);
        if (s.fd >= 0) ::close(s.fd);
    }
}

void SafeTensorsDir::evict_file_cache() const {
    for (const auto& s : shards_) {
        if (s.fd >= 0) {
            (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
}

void SafeTensorsDir::parse_shard(size_t shard_idx) {
    const uint8_t* base = static_cast<const uint8_t*>(shards_[shard_idx].base);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, 8);
    const char* s = reinterpret_cast<const char*>(base + 8);
    const size_t data_base = 8 + static_cast<size_t>(hdr_len);

    size_t i = 0;
    skip_ws(s, hdr_len, i);
    if (i >= hdr_len || s[i] != '{') throw std::runtime_error("Malformed safetensors header");
    ++i;
    while (i < hdr_len) {
        skip_ws(s, hdr_len, i);
        if (i >= hdr_len || s[i] == '}') break;
        std::string tname = parse_string(s, hdr_len, i);
        skip_ws(s, hdr_len, i);
        if (i < hdr_len && s[i] == ':') ++i;
        if (tname == "__metadata__") {
            skip_value(s, hdr_len, i);
        } else {
            SafeTensorInfo info;
            info.name = tname;
            info.shard_idx = shard_idx;
            skip_ws(s, hdr_len, i);
            if (i < hdr_len && s[i] == '{') ++i;
            while (i < hdr_len) {
                skip_ws(s, hdr_len, i);
                if (i >= hdr_len || s[i] == '}') { ++i; break; }
                std::string k = parse_string(s, hdr_len, i);
                skip_ws(s, hdr_len, i);
                if (i < hdr_len && s[i] == ':') ++i;
                if (k == "dtype") {
                    info.dtype = parse_string(s, hdr_len, i);
                } else if (k == "shape") {
                    skip_ws(s, hdr_len, i);
                    if (s[i] == '[') ++i;
                    while (i < hdr_len) {
                        skip_ws(s, hdr_len, i);
                        if (s[i] == ']') { ++i; break; }
                        info.shape.push_back(parse_int(s, hdr_len, i));
                        skip_ws(s, hdr_len, i);
                        if (s[i] == ',') ++i;
                    }
                } else if (k == "data_offsets") {
                    skip_ws(s, hdr_len, i);
                    if (s[i] == '[') ++i;
                    int64_t a = parse_int(s, hdr_len, i);
                    skip_ws(s, hdr_len, i);
                    if (s[i] == ',') ++i;
                    int64_t b = parse_int(s, hdr_len, i);
                    skip_ws(s, hdr_len, i);
                    if (s[i] == ']') ++i;
                    info.data_offset = data_base + static_cast<size_t>(a);
                    info.data_bytes = static_cast<size_t>(b - a);
                } else {
                    skip_value(s, hdr_len, i);
                }
                skip_ws(s, hdr_len, i);
                if (i < hdr_len && s[i] == ',') ++i;
            }
            tensors_[tname] = std::move(info);
        }
        skip_ws(s, hdr_len, i);
        if (i < hdr_len && s[i] == ',') ++i;
    }
}

bool SafeTensorsDir::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const SafeTensorInfo& SafeTensorsDir::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Tensor not found: " + name);
    return it->second;
}

const void* SafeTensorsDir::data_ptr(const std::string& name) const {
    const auto& ti = info(name);
    return static_cast<const uint8_t*>(shards_[ti.shard_idx].base) + ti.data_offset;
}

std::vector<std::string> SafeTensorsDir::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<float> SafeTensorsDir::read_as_fp32(const std::string& name) const {
    const auto& ti = info(name);
    const void* ptr = data_ptr(name);
    size_t n = static_cast<size_t>(ti.numel());
    std::vector<float> out(n);
    if (ti.dtype == "F32") {
        std::memcpy(out.data(), ptr, n * 4);
    } else if (ti.dtype == "BF16") {
        const uint16_t* src = static_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(src[i]);
    } else if (ti.dtype == "F16") {
        const uint16_t* src = static_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(src[i]);
    } else {
        throw std::runtime_error("Unsupported dtype for fp32 read: " + ti.dtype + " (" + name + ")");
    }
    return out;
}

std::vector<uint16_t> SafeTensorsDir::read_as_bf16(const std::string& name) const {
    const auto& ti = info(name);
    const void* ptr = data_ptr(name);
    size_t n = static_cast<size_t>(ti.numel());
    std::vector<uint16_t> out(n);
    if (ti.dtype == "BF16") {
        std::memcpy(out.data(), ptr, n * 2);
    } else if (ti.dtype == "F32") {
        const float* src = static_cast<const float*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp32_to_bf16(src[i]);
    } else if (ti.dtype == "F16") {
        const uint16_t* src = static_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp32_to_bf16(fp16_to_fp32(src[i]));
    } else {
        throw std::runtime_error("Unsupported dtype for bf16 read: " + ti.dtype + " (" + name + ")");
    }
    return out;
}

} // namespace roq
