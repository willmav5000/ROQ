#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================
# ROQ LiquidAI LFM3 (LFM3-Omni-2B / LFM3-VL-2B / LFM3-Audio-2B / LFM3-1.7B)
# OpenAI-Compatible API Server Launcher (AMD RDNA 4 gfx1201)
# Supports Text, Image, Native Temporal-2 Video, Audio Input, & 24kHz Speech WAV!
#
# Usage:
#   ./scripts/run-roq-lfm3-omni.sh [v4-nano|v4-ultra|v4-turbo|v4-pro|max|pro|turbo|ultra|bf16] [256k|512k|1m] [tp1|tp2]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BIN="${BIN:-${REPO_DIR}/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"
MODEL_DIR="${MODEL_DIR:-/mnt/models/LFM3-Omni-2B}"
TOKENIZER="${TOKENIZER:-${MODEL_DIR}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
MAX_BATCH="${MAX_BATCH:-32}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
KV="${KV:-fp8}"
API_KEY="${API_KEY:-}"

TIER="v4-turbo"
CTX=1048576
TP=1
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        v4-nano|v4-ultra|v4-turbo|v4-pro|ultra|turbo|pro|max|bf16) TIER="$arg" ;;
        256k|256K) CTX=262144 ;;
        512k|512K) CTX=524288 ;;
        1m|1M)     CTX=1048576 ;;
        tp1|TP1)   TP=1 ;;
        tp2|TP2)   TP=2 ;;
        -h|--help)
            cat <<EOF
Usage: $0 [v4-nano|v4-ultra|v4-turbo|v4-pro|max|pro|turbo|ultra|bf16] [256k|512k|1m] [tp1|tp2] [extra roq-serve args...]
Environment overrides: BIN, ROQ_DIR, MODEL_DIR, MODEL, TOKENIZER, HOST, PORT, KV, MAX_BATCH, MAX_TOKENS, API_KEY
EOF
            exit 0 ;;
        *) EXTRA_ARGS+=("$arg") ;;
    esac
done

ARGS=(--tokenizer "$TOKENIZER" --host "$HOST" --port "$PORT" --tp "$TP" --ctx "$CTX" --kv "$KV"
      --max-batch "$MAX_BATCH" --max-tokens "$MAX_TOKENS" --arch lfm3)

if [[ "$TIER" == "bf16" ]]; then
    ARGS+=(--bf16-ref "$MODEL_DIR" --name "roq-lfm3-omni-2b-bf16")
else
    MODEL="${MODEL:-${ROQ_DIR}/lfm3-omni-2b-${TIER}.roq}"
    ARGS+=(--model "$MODEL" --name "roq-lfm3-omni-2b-${TIER}")
fi

if [[ -n "$API_KEY" ]]; then
    ARGS+=(--api-key "$API_KEY")
fi

echo "Starting ROQ LFM3-Omni-2B OpenAI API Server (AMD RDNA 4 gfx1201, TP=${TP}, Tier=${TIER}, Ctx=${CTX})..."
exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
