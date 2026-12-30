#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# ROQ DeepSeek-V4.1-Flash-1214 OpenAI-Compatible API Server Launcher
# Hardware: 2x AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, TP=2, VRAM + Zero-Copy Pinned Host GTT)
# Tiers   : v4-ultra (1.55 bpw active / 213.53 GB, 100% VRAM+GTT resident, 18.0 tok/s, 1M ctx)
#           v4-turbo (2.11 bpw active / 250.14 GB, +15.05% dPPL / 94.60% Top-5 vs Native, 1M ctx)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="${BIN:-$REPO_DIR/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"

TIER="${TIER:-v4-ultra}"
MODEL_PATH="${MODEL:-}"
TOKENIZER_DIR="${TOKENIZER:-/mnt/models/DeepSeek-V4.1-Flash-1214}"
HOST="0.0.0.0"
PORT="8080"
TP="2"
MAX_CTX="1048576"
MAX_TOKENS="32768"
API_KEY=""
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- extra roq-serve args]

Options:
  --tier <v4-ultra|v4-turbo|v4-pro>   ROQ v4 tier (default: v4-ultra)
  --model <path.roq>                  Explicit .roq checkpoint path
  --tokenizer <dir|tokenizer.json>    Tokenizer path (default: $TOKENIZER_DIR)
  --host <ip>                         Bind host (default: $HOST)
  --port <port>                       Bind port (default: $PORT)
  --tp <1|2>                          Tensor/Expert parallel GPUs (default: $TP)
  --max-ctx <tokens>                  Max context length (default: $MAX_CTX; min 250000)
  --max-tokens <tokens>               Default max output tokens (default: $MAX_TOKENS)
  --api-key <key>                     Optional Bearer API key
  -h, --help                          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)       TIER="$2"; shift 2 ;;
        --model)      MODEL_PATH="$2"; shift 2 ;;
        --tokenizer)  TOKENIZER_DIR="$2"; shift 2 ;;
        --host)       HOST="$2"; shift 2 ;;
        --port)       PORT="$2"; shift 2 ;;
        --tp)         TP="$2"; shift 2 ;;
        --max-ctx)    MAX_CTX="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --api-key)    API_KEY="$2"; shift 2 ;;
        -h|--help)    usage; exit 0 ;;
        --)           shift; EXTRA_ARGS+=("$@"); break ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$MODEL_PATH" ]]; then
    MODEL_PATH="${ROQ_DIR}/deepseek-v4.1-flash-${TIER}.roq"
fi

if [[ ! -x "$BIN" ]]; then
    echo "Error: $BIN not found. Build first: cmake --build \"$REPO_DIR/build\" --target roq-serve -j\$(nproc)" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Error: ROQ checkpoint not found: $MODEL_PATH" >&2
    exit 1
fi

MODEL_ID="roq-deepseek-v4.1-flash-${TIER}"
echo "Starting ROQ DeepSeek-V4.1-Flash OpenAI API Server (AMD RDNA 4 gfx1201, TP=${TP})"
echo "  Model     : ${MODEL_ID} (${MODEL_PATH})"
echo "  Tokenizer : DeepSeek-V4.1 BPE (${TOKENIZER_DIR})"
echo "  Context   : ${MAX_CTX} tokens (CSA2 dynamic 16K -> ${MAX_CTX}, <0.9 GB KV/GPU)"
echo "  API       : http://${HOST}:${PORT}/v1"

ARGS=(
    --model "$MODEL_PATH"
    --tokenizer "$TOKENIZER_DIR"
    --name "$MODEL_ID"
    --arch deepseek_v4
    --host "$HOST"
    --port "$PORT"
    --tp "$TP"
    --ctx "$MAX_CTX"
    --max-tokens "$MAX_TOKENS"
)
if [[ -n "$API_KEY" ]]; then
    ARGS+=(--api-key "$API_KEY")
fi

exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
