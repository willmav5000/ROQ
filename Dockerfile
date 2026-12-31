# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
#
# ROQ (ROCm-Optimal Quantization & Inference Engine) Container Image
# Supports both AMD ROCm 7.14+ and ROCm 10.x (TheRock) base images targeting RDNA 4 (gfx1201).
#
# Build (default ROCm 7.14):
#   docker build -t roq:gfx1201 .
#
# Build with ROCm 10.x:
#   docker build --build-arg ROCM_BASE=rocm/dev-ubuntu-24.04:10.1.0-full -t roq:rocm10-gfx1201 .
#
# Run OpenAI server on 1x or 2x AMD Radeon AI PRO R9700:
#   docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
#     --ipc=host --shm-size=16g -p 8080:8080 -v /path/to/models:/models \
#     roq:gfx1201 --model-dir /models/muse-glimmer-roq --host 0.0.0.0 --port 8080 --tp 1

ARG ROCM_BASE=rocm/dev-ubuntu-24.04:7.14.0-full
FROM ${ROCM_BASE} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build zlib1g-dev git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/roq
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY tests ./tests
COPY third_party ./third_party

ARG HIP_ARCH=gfx1201
RUN cmake -B build -S . -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=${HIP_ARCH} \
    && cmake --build build -j"$(nproc)"

FROM ${ROCM_BASE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        zlib1g ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/roq/build/roq-serve      /usr/local/bin/roq-serve
COPY --from=builder /src/roq/build/roq-cli        /usr/local/bin/roq-cli
COPY --from=builder /src/roq/build/roq-bench      /usr/local/bin/roq-bench
COPY --from=builder /src/roq/build/roq-quantize   /usr/local/bin/roq-quantize
COPY --from=builder /src/roq/build/roq-calib      /usr/local/bin/roq-calib
COPY --from=builder /src/roq/build/roq-microbench /usr/local/bin/roq-microbench

EXPOSE 8080
ENTRYPOINT ["roq-serve"]
CMD ["--list-archs"]
