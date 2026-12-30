#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
#
# Launch the ROQ OpenAI-compatible API server for Tencent Hy4.1-flash
# on 2x AMD Radeon AI PRO R9700 (gfx1201, Wave32, 100% pure ROCm/HIP).
#
# Usage:
#   ./scripts/run-roq-hy4.1-flash.sh [v4-turbo|v4-pro|v4-ultra] [extra roq-serve flags...]
#   ROQ_PORT=8080 ROQ_CTX=1048576 ./scripts/run-roq-hy4.1-flash.sh v4-turbo

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROQ_DIR="${ROQ_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="$ROQ_DIR/build/roq-serve"

TIER="${1:-v4-turbo}"
if [[ $# -gt 0 ]]; then shift; fi

MODEL_DIR="${ROQ_MODEL_DIR:-/mnt/models/roq}"
TOK_DIR="${ROQ_TOKENIZER_DIR:-/mnt/models/Hy4.1-flash}"
MODEL="${ROQ_MODEL:-$MODEL_DIR/hy4.1-flash-${TIER}.roq}"
TOKENIZER="${ROQ_TOKENIZER:-$TOK_DIR/tokenizer.json}"

HOST="${ROQ_HOST:-0.0.0.0}"
PORT="${ROQ_PORT:-8080}"
TP="${ROQ_TP:-2}"
CTX="${ROQ_CTX:-1048576}"
KV="${ROQ_KV:-fp8}"
MAX_BATCH="${ROQ_MAX_BATCH:-16}"
MAX_TOKENS="${ROQ_MAX_TOKENS:-32768}"
MTP="${ROQ_MTP:-1}"
MTP_STEPS="${ROQ_MTP_STEPS:-7}"
THINKING="${ROQ_THINKING:-1}"
API_KEY="${ROQ_API_KEY:-}"
MODEL_NAME="${ROQ_MODEL_NAME:-roq-hy4.1-flash-${TIER}}"

if [[ ! -x "$BIN" ]]; then
    echo "Error: $BIN not found. Build ROQ first:" >&2
    echo "  cd $ROQ_DIR && cmake --build build -j\$(nproc)" >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "Error: Model checkpoint not found: $MODEL" >&2
    echo "Quantize first with:" >&2
    echo "  $ROQ_DIR/build/roq-quantize --input $TOK_DIR --output-dir $MODEL_DIR --tiers $TIER" >&2
    exit 1
fi

ARGS=(
    --arch hy_v4_flash
    --model "$MODEL"
    --tokenizer "$TOKENIZER"
    --name "$MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --tp "$TP"
    --ctx "$CTX"
    --kv "$KV"
    --max-batch "$MAX_BATCH"
    --max-tokens "$MAX_TOKENS"
)

if [[ "$MTP" == "1" ]]; then
    ARGS+=(--mtp "$MTP_STEPS")
else
    ARGS+=(--no-mtp)
fi
if [[ "$THINKING" == "1" ]]; then
    ARGS+=(--thinking)
fi
if [[ -n "$API_KEY" ]]; then
    ARGS+=(--api-key "$API_KEY")
fi

echo "Starting ROQ Tencent Hy4.1-flash OpenAI API Server (AMD RDNA 4 gfx1201, TP=${TP})"
echo "  Model     : $MODEL_NAME ($MODEL)"
echo "  Tokenizer : $TOKENIZER"
echo "  Context   : $CTX tokens (dynamic 16K -> $CTX, MLA latent KV=$KV)"
echo "  DFly2.1   : $( [[ "$MTP" == "1" ]] && echo "enabled (block 8, depth $MTP_STEPS)" || echo "disabled" )"
echo "  API       : http://${HOST}:${PORT}/v1"

exec "$BIN" "${ARGS[@]}" "$@"
