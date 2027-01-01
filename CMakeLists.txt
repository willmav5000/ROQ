# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

# Auto-detect ROCm 7.x / 10.x installation and HIP clang++ compiler BEFORE project()
if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
    set(ROQ_ROCM_PATH "$ENV{ROCM_PATH}")
else()
    set(ROQ_ROCM_PATH "/opt/rocm")
endif()

if(NOT DEFINED CMAKE_HIP_COMPILER AND NOT DEFINED ENV{HIPCXX})
    file(GLOB _roq_core_clangs LIST_DIRECTORIES false "${ROQ_ROCM_PATH}/core-*/lib/llvm/bin/clang++")
    list(SORT _roq_core_clangs ORDER DESCENDING)
    set(_roq_hip_candidates
        "${ROQ_ROCM_PATH}/llvm/bin/clang++"
        "${ROQ_ROCM_PATH}/lib/llvm/bin/clang++"
        "${ROQ_ROCM_PATH}/core/lib/llvm/bin/clang++"
        ${_roq_core_clangs}
        "${ROQ_ROCM_PATH}/bin/hipcc"
    )
    foreach(_roq_hip_cand IN LISTS _roq_hip_candidates)
        if(EXISTS "${_roq_hip_cand}")
            set(CMAKE_HIP_COMPILER "${_roq_hip_cand}" CACHE FILEPATH "AMD ROCm HIP compiler" FORCE)
            break()
        endif()
    endforeach()
endif()

# Strictly target AMD RDNA 4 (gfx1201) — Radeon AI PRO R9700
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "AMD GPU target architecture" FORCE)
endif()

project(roq LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

list(APPEND CMAKE_PREFIX_PATH
    "${ROQ_ROCM_PATH}"
    "${ROQ_ROCM_PATH}/lib/cmake"
    "${ROQ_ROCM_PATH}/core"
    "${ROQ_ROCM_PATH}/core/lib/cmake"
)

find_package(hip REQUIRED)
find_package(Threads REQUIRED)

# Optional ROCm math/comm libs
find_library(ROCBLAS_LIB rocblas HINTS "${ROQ_ROCM_PATH}/lib" "${ROQ_ROCM_PATH}/core/lib")
find_library(HIPBLASLT_LIB hipblaslt HINTS "${ROQ_ROCM_PATH}/lib" "${ROQ_ROCM_PATH}/core/lib")
find_library(RCCL_LIB rccl HINTS "${ROQ_ROCM_PATH}/lib" "${ROQ_ROCM_PATH}/core/lib")

message(STATUS "ROQ: ROCM_PATH=${ROQ_ROCM_PATH} | HIP_COMPILER=${CMAKE_HIP_COMPILER} | ARCH=${CMAKE_HIP_ARCHITECTURES}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3 -ffast-math -Wall -Wextra -Wno-unused-parameter -DROQ_GFX1201=1")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# Core common library (container, config, codebooks, safetensors, tokenizer)
add_library(roq_common STATIC
    src/common/codebooks.cpp
    src/common/qt_v2_tables.cpp
    src/common/fast_io.cpp
    src/common/format_io.cpp
    src/common/qwen4_config.cpp
    src/common/mistral5_config.cpp
    src/common/inkling2_config.cpp
    src/common/deepseek_v4_config.cpp
    src/common/lfm_config.cpp
    src/common/hy_v4_flash_config.cpp
    src/common/safetensors_reader.cpp
    src/quantizer/calib_io.cpp
    src/quantizer/bit_allocator.cpp
)
target_link_libraries(roq_common PUBLIC Threads::Threads hip::host)

# gfx1201-exclusive HIP kernel library
add_library(roq_kernels STATIC
    src/kernels/fwht_wave32.hip
    src/kernels/roq_gemv_decode.hip
    src/kernels/roq_gemm_wmma.hip
    src/kernels/roq_ft_kernels.hip
    src/kernels/roq_lora.hip
    src/kernels/roq_moe_fused.hip
    src/kernels/qwen4_hc_fused.hip
    src/kernels/qwen4_gdn_fused.hip
    src/kernels/qwen4_qsa_roqkv.hip
    src/kernels/qwen4_ple_tiered.hip
    src/kernels/qwen4_vision.hip
    src/kernels/multimodal_vision.hip
    src/kernels/mistral5_ops.hip
    src/kernels/inkling2_ops.hip
    src/kernels/muse_glimmer_ops.hip
    src/kernels/deepseek_v4_ops.hip
    src/kernels/lfm_ops.hip
    src/kernels/hy_v4_flash_ops.hip
    src/kernels/p2p_allreduce.hip
    src/kernels/roq_persistent_decode.hip
    src/kernels/roq_persistent_verify.hip
    src/quantizer/lattice_encoder.hip
    src/quantizer/ft_encoder.hip
    src/quantizer/ldlq_twosided.hip
)
set_target_properties(roq_kernels PROPERTIES
    HIP_ARCHITECTURES "gfx1201"
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(roq_kernels PUBLIC roq_common hip::host PRIVATE hip::device)

# Microbenchmark executable
add_executable(roq-microbench src/bench/microbench_kernels.hip)
set_target_properties(roq-microbench PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(roq-microbench PRIVATE roq_kernels roq_common hip::host)

# Multi-GPU quantizer executable (enabled once Phase 4 sources exist)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/quantizer/main_quantize.cpp")
    add_executable(roq-quantize
        src/quantizer/hessian_collector.hip
        src/quantizer/mistral5_quantize.cpp
        src/quantizer/inkling2_quantize.cpp
        src/quantizer/muse_glimmer_quantize.cpp
        src/quantizer/deepseek_v4_quantize.cpp
        src/quantizer/lfm_quantize.cpp
        src/quantizer/hy_v4_flash_quantize.cpp
        src/quantizer/vision_quantize.cpp
        src/quantizer/main_quantize.cpp
    )
    set_target_properties(roq-quantize PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(roq-quantize PRIVATE roq_kernels roq_common hip::host Threads::Threads)
endif()

# Inference engine, CLI, server & benchmark suite (enabled once Phase 3/5 sources exist)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/tp2_executor.cpp")
    add_library(roq_engine STATIC
        src/common/lora_loader.cpp
        src/engine/engine_common.cpp
        src/engine/model_registry.cpp
        src/engine/model_loader.cpp
        src/engine/tp2_executor.cpp
        src/engine/mtp_speculative.cpp
        src/engine/mistral5_loader.cpp
        src/engine/mistral5_executor.cpp
        src/engine/inkling2_loader.cpp
        src/engine/inkling2_executor.cpp
        src/engine/muse_glimmer_engine.cpp
        src/engine/deepseek_v4_loader.cpp
        src/engine/deepseek_v4_executor.cpp
        src/engine/lfm_multimodal.cpp
        src/engine/lfm_engine.cpp
        src/engine/hy_v4_flash_loader.cpp
        src/engine/hy_v4_flash_executor.cpp
        src/engine/tokenizer.cpp
        src/engine/tekken_tokenizer.cpp
        src/engine/media_codec.cpp
        src/engine/vision_encoder.cpp
        src/engine/multimodal_vision.cpp
    )
    target_link_libraries(roq_engine PUBLIC roq_kernels roq_common hip::host Threads::Threads z ${CMAKE_DL_LIBS})
    if(RCCL_LIB)
        target_link_libraries(roq_engine PUBLIC ${RCCL_LIB})
        target_compile_definitions(roq_engine PUBLIC ROQ_HAS_RCCL=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/quantizer/main_calib.cpp")
        add_executable(roq-calib src/quantizer/main_calib.cpp)
        target_link_libraries(roq-calib PRIVATE roq_engine)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/main_cli.cpp")
        add_executable(roq-cli src/engine/main_cli.cpp)
        target_link_libraries(roq-cli PRIVATE roq_engine)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/main_serve.cpp")
        add_executable(roq-serve src/engine/main_serve.cpp)
        target_link_libraries(roq-serve PRIVATE roq_engine)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bench/main_bench.cpp")
        add_executable(roq-bench
            src/bench/eval_ppl_kl.cpp
            src/bench/eval_longctx.cpp
            src/bench/main_bench.cpp
        )
        target_link_libraries(roq-bench PRIVATE roq_engine)
    endif()
endif()

# CTest unit tests
enable_testing()
add_executable(test_codecs tests/test_codecs.hip)
set_target_properties(test_codecs PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_codecs PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_codecs COMMAND test_codecs)

add_executable(test_qwen4_ops tests/test_qwen4_ops.hip)
set_target_properties(test_qwen4_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_qwen4_ops PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_qwen4_ops COMMAND test_qwen4_ops)

add_executable(test_mistral5_ops tests/test_mistral5_ops.hip src/quantizer/lattice_encoder.hip)
set_target_properties(test_mistral5_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_mistral5_ops PRIVATE roq_engine roq_kernels roq_common hip::host)
add_test(NAME test_mistral5_ops COMMAND test_mistral5_ops)

add_executable(test_inkling2_ops tests/test_inkling2_ops.hip)
set_target_properties(test_inkling2_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_inkling2_ops PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_inkling2_ops COMMAND test_inkling2_ops)

add_executable(test_muse_glimmer_ops tests/test_muse_glimmer_ops.hip)
set_target_properties(test_muse_glimmer_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_muse_glimmer_ops PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_muse_glimmer_ops COMMAND test_muse_glimmer_ops)

add_executable(test_deepseek_v4_ops tests/test_deepseek_v4_ops.hip)
set_target_properties(test_deepseek_v4_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_deepseek_v4_ops PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_deepseek_v4_ops COMMAND test_deepseek_v4_ops)

add_executable(test_p2p tests/test_p2p.hip)
set_target_properties(test_p2p PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_p2p PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_p2p COMMAND test_p2p)

add_executable(test_ft_codecs tests/test_ft_codecs.hip)
set_target_properties(test_ft_codecs PROPERTIES HIP_ARCHITECTURES "gfx1201")
target_link_libraries(test_ft_codecs PRIVATE roq_kernels roq_common hip::host)
add_test(NAME test_ft_codecs COMMAND test_ft_codecs)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_registry.cpp")
    add_executable(test_registry tests/test_registry.cpp)
    target_link_libraries(test_registry PRIVATE roq_engine)
    add_test(NAME test_registry COMMAND test_registry)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_media.cpp")
    add_executable(test_media tests/test_media.cpp)
    target_link_libraries(test_media PRIVATE roq_engine)
    add_test(NAME test_media COMMAND test_media)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multimodal_vision.hip")
    add_executable(test_multimodal_vision tests/test_multimodal_vision.hip)
    set_target_properties(test_multimodal_vision PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(test_multimodal_vision PRIVATE roq_engine)
    add_test(NAME test_multimodal_vision COMMAND test_multimodal_vision)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lfm_ops.hip")
    add_executable(test_lfm_ops tests/test_lfm_ops.hip)
    set_target_properties(test_lfm_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(test_lfm_ops PRIVATE roq_engine)
    add_test(NAME test_lfm_ops COMMAND test_lfm_ops)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hy_v4_flash_ops.hip")
    add_executable(test_hy_v4_flash_ops tests/test_hy_v4_flash_ops.hip)
    set_target_properties(test_hy_v4_flash_ops PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(test_hy_v4_flash_ops PRIVATE roq_engine)
    add_test(NAME test_hy_v4_flash_ops COMMAND test_hy_v4_flash_ops)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fast_io.hip")
    add_executable(test_fast_io tests/test_fast_io.hip)
    set_target_properties(test_fast_io PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(test_fast_io PRIVATE roq_common hip::host Threads::Threads)
    add_test(NAME test_fast_io COMMAND test_fast_io)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lora.hip")
    add_executable(test_lora tests/test_lora.hip)
    set_target_properties(test_lora PROPERTIES HIP_ARCHITECTURES "gfx1201")
    target_link_libraries(test_lora PRIVATE roq_engine)
    add_test(NAME test_lora COMMAND test_lora)
endif()
