// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define ROQ_HIP_CHECK(expr)                                                     \
    do {                                                                        \
        hipError_t _err = (expr);                                               \
        if (_err != hipSuccess) {                                               \
            char _buf[512];                                                     \
            std::snprintf(_buf, sizeof(_buf),                                   \
                          "HIP error %s (%d) at %s:%d in %s",                   \
                          hipGetErrorString(_err), static_cast<int>(_err),      \
                          __FILE__, __LINE__, #expr);                           \
            throw std::runtime_error(_buf);                                     \
        }                                                                       \
    } while (0)

namespace roq {

// Enforce AMD RDNA 4 (gfx1201) Wave32 hardware at runtime
inline void verify_gfx1201_devices(int min_devices = 1) {
    int count = 0;
    ROQ_HIP_CHECK(hipGetDeviceCount(&count));
    if (count < min_devices) {
        throw std::runtime_error("ROQ requires at least " + std::to_string(min_devices) +
                                 " AMD RDNA 4 (gfx1201) GPU(s), found " + std::to_string(count));
    }
    for (int d = 0; d < count; ++d) {
        hipDeviceProp_t prop{};
        ROQ_HIP_CHECK(hipGetDeviceProperties(&prop, d));
        std::string arch(prop.gcnArchName);
        if (arch.find("gfx1201") == std::string::npos && arch.find("gfx12") == std::string::npos) {
            throw std::runtime_error("ROQ is exclusively engineered for AMD RDNA 4 (gfx1201); "
                                     "device " + std::to_string(d) + " is " + arch);
        }
    }
}

// AMD RDNA 4 (gfx1201) hardware CP/MEC dispatch cliff avoidance:
// Launching 64,256..65,536 total threads in X (e.g. 256 blocks x 256 threads = 65,536)
// incurs a +14.5us hardware stall per launch on gfx1201! Padding grid_x by +1 block
// (early-exited by kernel bounds check) eliminates the stall completely (4.4x faster!).
inline uint32_t gfx1201_safe_grid_x(uint32_t gx, uint32_t wg_x) {
    uint64_t t = static_cast<uint64_t>(gx) * static_cast<uint64_t>(wg_x);
    if (t >= 64256 && t <= 65536) {
        return (65536u / wg_x) + 1u;
    }
    return gx;
}

} // namespace roq
