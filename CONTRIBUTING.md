# Contributing to ROQ

Thank you for your interest in contributing to **ROQ (ROCm-Optimal Quantization & Inference Engine)**!

ROQ is engineered **exclusively for AMD ROCm/HIP hardware** (currently targeting RDNA 4 `gfx1201` / Wave32) with pure C++20/HIP runtime execution, zero CUDA dependencies, and zero Python runtime requirements.

---

## Scope & Design Principles

- **AMD ROCm/HIP Exclusive**: All kernels, codecs, memory layouts, and P2P paths are designed specifically for AMD GPUs (Wave32, `v_dot4_i32_iu8`, `v_dot2_f32_f16`, `v_cvt_pk_f32_fp8`, `gfx1201` WMMA, direct-VRAM PCIe P2P). We do not accept CUDA ports or generic cross-vendor abstractions that compromise RDNA 4 performance.
- **Zero-Spill Kernel Standard**: Every new or modified HIP kernel must compile with **`ScratchSize [bytes/lane]: 0`** and **`VGPRs Spill: 0`** on `gfx1201`.
- **Full Long-Context Preservation**: Inference changes must preserve dynamic long-context scaling (`16K → 250K–1,048,576` tokens) without silent truncation.
- **Zero Python Runtime Dependencies**: `roq-quantize`, `roq-calib`, `roq-cli`, `roq-serve`, and `roq-bench` must remain standalone C++20/HIP binaries. Python scripts in `tools/` are strictly for offline benchmarking and chart generation.

---

## Development Setup

### Prerequisites

- Linux (`x86_64`) with `amdgpu` driver and 1× or 2× AMD RDNA 4 (`gfx1201`) GPUs
- ROCm 7.x toolchain (`clang++` HIP compiler), CMake ≥ 3.24, Ninja, `zlib1g-dev`

### Build & Test

```bash
cmake -B build -S . -G Ninja \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

### Register & Scratch Audit (Required for Kernel PRs)

Before opening a PR that adds or modifies `.hip` kernels, verify zero scratch and zero VGPR/SGPR spills:

```bash
/opt/rocm/core-7.14/lib/llvm/bin/clang++ \
  -x hip --offload-arch=gfx1201 -O3 -std=c++20 -Iinclude -D__HIP_PLATFORM_AMD__ \
  -Rpass-analysis=kernel-resource-usage \
  -c src/kernels/<modified_file>.hip -o /tmp/audit.o
rm -f /tmp/audit.o
```

Confirm `ScratchSize [bytes/lane]: 0`, `SGPRs Spill: 0`, and `VGPRs Spill: 0` on all affected kernels.

---

## Adding a New Model Architecture Plug-In

ROQ uses a plug-in `ModelRegistry` (`include/roq/model_registry.h`). To add a new architecture family:

1. **Config**: Add `include/roq/<arch>_config.h` and `src/common/<arch>_config.cpp` with auto-detection from HuggingFace `config.json` / `params.json`.
2. **Kernels**: Add `include/roq/<arch>_kernels.h` and `src/kernels/<arch>_ops.hip` (reusing shared `ROQ-FT`, `FWHT`, `DualR9700Comm`, and `multimodal_vision` primitives where possible).
3. **Runtime**: Add `include/roq/<arch>_runtime.h` and loader/executor implementation in `src/engine/`, registering the plug-in in `src/engine/model_registry.cpp`.
4. **Quantizer**: Add `src/quantizer/<arch>_quantize.cpp` and wire auto-detection in `src/quantizer/main_quantize.cpp`.
5. **Tests & Launcher**: Add a GPU unit test `tests/test_<arch>_ops.hip` registered in `CMakeLists.txt` (including Static HIP Graph parity if graphed) and a portable launcher script in `scripts/` using repo-relative path resolution (no hardcoded local paths).

---

## Code Standards & Repository Hygiene

- **SPDX License Headers**: Every new first-party source file must begin with:
  ```cpp
  // Copyright (c) 2026 Will Mather
  // SPDX-License-Identifier: Apache-2.0
  ```
  (Use `#` comment syntax for CMake, shell, and Python files, placed immediately after any `#!/usr/bin/env` shebang.)
- **Third-Party Code**: Vendored third-party files belong strictly in `third_party/` with their original copyright and license headers preserved intact, and must be documented in [NOTICE](NOTICE).
- **Benchmarks & Documentation**: Place benchmark tables, raw logs, per-task JSONs, and SVG charts under `benchmarks/` rather than directly in `README.md`, and link to them from `benchmarks/README.md` and `README.md`.
- **Portable Scripts**: Never commit hardcoded machine-specific paths in `scripts/` or tests.
- **Clean Commits**: Keep commits focused and descriptive, and verify `ctest` passes cleanly before pushing.

---

## Pull Requests & Licensing

1. Fork the repository and create a feature branch from `main`.
2. Build with zero new warnings, verify `SCR=0B` on modified kernels, and ensure all `ctest` targets pass.
3. Open a Pull Request describing the motivation, architectural changes, test evidence, and (for performance changes) measured before/after numbers on AMD hardware.

By submitting a contribution to ROQ, you agree that your contribution will be licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE), Section 5).

Please also review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).
