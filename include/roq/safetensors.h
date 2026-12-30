// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace roq {

struct SafeTensorInfo {
    std::string name;
    std::string dtype;         // "BF16", "F32", "F16", "U32", "I64", etc.
    std::vector<int64_t> shape;
    size_t shard_idx = 0;
    size_t data_offset = 0;    // Relative to shard mmap base
    size_t data_bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

class SafeTensorsDir {
public:
    explicit SafeTensorsDir(const std::string& dir_path);
    ~SafeTensorsDir();

    bool has_tensor(const std::string& name) const;
    const SafeTensorInfo& info(const std::string& name) const;
    const void* data_ptr(const std::string& name) const;
    std::vector<std::string> tensor_names() const;

    // Copy tensor to float32 host buffer (handles BF16, FP16, FP32)
    std::vector<float> read_as_fp32(const std::string& name) const;
    // Copy raw BF16 uint16_t buffer (handles BF16 directly, converts FP32->BF16 if needed)
    std::vector<uint16_t> read_as_bf16(const std::string& name) const;
    // Evict Linux kernel page cache for all mmap'd shards (prevents OOM/swap thrash on 500GB models!)
    void evict_file_cache() const;

private:
    struct Shard {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<Shard> shards_;
    std::unordered_map<std::string, SafeTensorInfo> tensors_;

    void parse_shard(size_t shard_idx);
};

} // namespace roq
