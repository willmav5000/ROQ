#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
#
# Turnkey ROQ OpenAI API launcher — accepts either a local .roq file/directory
# OR a Hugging Face repo ID (e.g. willmav5000/Muse-Glimmer-1.5-30B-ROQ).
#
# Examples:
#   ./scripts/roq-run.sh willmav5000/Muse-Glimmer-1.5-30B-ROQ
#   TP=1 DRAFT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant ./scripts/roq-run.sh willmav5000/Muse-Glimmer-1.5-30B-ROQ --mtp 15
#   PP=3 ./scripts/roq-run.sh /mnt/models/nemochonk-flash-422b-roq --mtp 3
#   ./scripts/roq-run.sh ./muse-glimmer-roq --tp 2 --port 8080

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${REPO_ROOT}/build/roq-serve"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    cat <<'EOF'
Usage: ./scripts/roq-run.sh <local-dir-or-.roq | hf-owner/repo> [extra roq-serve args...]

Environment overrides:
  HOST=127.0.0.1        Bind address (default: 127.0.0.1)
  PORT=8080             HTTP port (default: 8080)
  TP=1                  Tensor parallel GPUs (1 or 2; default: auto = 1 if PP>1 else 2)
  PP=1                  Pipeline layer-split GPUs (1..8, e.g. PP=3 for 3x R9700 = 96 GB)
  CTX=1048576           Max dynamic context (default: 1048576)
  KV=fp8                KV cache precision (bf16, fp8, kv4, kv3, kv2)
  DRAFT_REPO=           Optional HF drafter repo (e.g. meta-models/Muse-Glimmer-1.5-30B-assistant)
  ROQ_CACHE_DIR=        Download cache directory (default: $HOME/.cache/roq)
EOF
    exit 0
fi

TARGET="$1"
shift
EXTRA_ARGS=("$@")

# Auto-build ROQ if build/roq-serve does not exist yet
if [[ ! -x "${BIN}" ]]; then
    echo "[roq-run] Building ROQ (gfx1201, ROCm auto-detect)..."
    cmake -B "${REPO_ROOT}/build" -S "${REPO_ROOT}" -G Ninja
    cmake --build "${REPO_ROOT}/build" -j"$(nproc)"
fi

CACHE_DIR="${ROQ_CACHE_DIR:-${HOME}/.cache/roq}"
MODEL_ARG=""

if [[ -e "${TARGET}" ]]; then
    MODEL_ARG="${TARGET}"
elif [[ "${TARGET}" == */* ]]; then
    SLUG="${TARGET//\//__}"
    LOCAL_DIR="${CACHE_DIR}/${SLUG}"
    mkdir -p "${LOCAL_DIR}"
    if ! find "${LOCAL_DIR}" -maxdepth 1 -name '*.roq' | grep -q .; then
        echo "[roq-run] Downloading ${TARGET} -> ${LOCAL_DIR}..."
        if command -v hf >/dev/null 2>&1; then
            hf download "${TARGET}" --local-dir "${LOCAL_DIR}"
        elif command -v huggingface-cli >/dev/null 2>&1; then
            huggingface-cli download "${TARGET}" --local-dir "${LOCAL_DIR}"
        else
            echo "[roq-run] Error: neither 'hf' nor 'huggingface-cli' found in PATH." >&2
            echo "          Install with: pip install huggingface_hub  (or download manually to a local directory)" >&2
            exit 1
        fi
    fi
    MODEL_ARG="${LOCAL_DIR}"
else
    echo "[roq-run] Error: '${TARGET}' does not exist locally and is not an 'owner/repo' Hugging Face ID." >&2
    exit 1
fi

DRAFT_ARGS=()
if [[ -n "${DRAFT_REPO:-}" ]]; then
    if [[ -d "${DRAFT_REPO}" ]]; then
        DRAFT_ARGS=(--draft-from "${DRAFT_REPO}")
    else
        DSLUG="${DRAFT_REPO//\//__}"
        DDIR="${CACHE_DIR}/${DSLUG}"
        mkdir -p "${DDIR}"
        if ! find "${DDIR}" -maxdepth 1 -name '*.safetensors' | grep -q .; then
            echo "[roq-run] Downloading drafter ${DRAFT_REPO} -> ${DDIR}..."
            if command -v hf >/dev/null 2>&1; then
                hf download "${DRAFT_REPO}" --local-dir "${DDIR}"
            else
                huggingface-cli download "${DRAFT_REPO}" --local-dir "${DDIR}"
            fi
        fi
        DRAFT_ARGS=(--draft-from "${DDIR}")
    fi
fi

PP_VAL="${PP:-1}"
if [[ -n "${TP:-}" ]]; then
    TP_VAL="${TP}"
elif [[ "${PP_VAL}" -gt 1 ]]; then
    TP_VAL="1"
else
    TP_VAL="2"
fi

HOST_VAL="${HOST:-127.0.0.1}"
PORT_VAL="${PORT:-8080}"
CTX_VAL="${CTX:-1048576}"
KV_VAL="${KV:-fp8}"

CMD=(
    "${BIN}"
    --model-dir "${MODEL_ARG}"
    --host "${HOST_VAL}"
    --port "${PORT_VAL}"
    --tp "${TP_VAL}"
    --pp "${PP_VAL}"
    --ctx "${CTX_VAL}"
    --kv "${KV_VAL}"
)
if [[ ${#DRAFT_ARGS[@]} -gt 0 ]]; then
    CMD+=("${DRAFT_ARGS[@]}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[roq-run] Launching: ${CMD[*]}"
exec "${CMD[@]}"
