#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="${BIN:-$REPO_DIR/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"
TOKENIZER="${TOKENIZER:-/mnt/models/tensorfold/inkling-2-mini}"

if [[ ! -x "$BIN" ]]; then
  echo "Missing ROQ server binary: $BIN" >&2
  echo "Build with: cmake --build \"$REPO_DIR/build\" --target roq-serve -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -e "$TOKENIZER" ]]; then
  echo "Missing Inkling-2 tokenizer path: $TOKENIZER" >&2
  exit 1
fi

# Optional shorthand positional arguments (in any order before extra flags):
#   Tier    : ultra | turbo | pro | max   (default: max)
#   Context : 256k | 512k | 1m            (default: 1m = 1,048,576; floor >= 250,000)
#   GPUs    : tp1 | tp2                   (default: tp2; all 4 tiers also fit tp1 on 1x 32GB R9700!)
TIER="${TIER:-max}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    ultra|turbo|pro|max) TIER="$1"; shift ;;
    256k|256K)           CONTEXT=262144;  shift ;;
    512k|512K)           CONTEXT=524288;  shift ;;
    1m|1M)               CONTEXT=1048576; shift ;;
    tp1|TP1)             TP=1; shift ;;
    tp2|TP2)             TP=2; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: ./run-roq-inkling2-mini.sh [ultra|turbo|pro|max] [256k|512k|1m] [tp1|tp2] [extra roq-serve args...]

Tiers (/mnt/models/roq/inkling2-mini-<tier>.roq, vs 19.53 GB / 18.19 GiB official NVFP4+MXFP8+BF16):
  ultra : ROQ-Ultra (2.72 bpw ·  8.85 GB /  8.24 GiB) | 2.21x smaller; mixed L3/L2 w13 + L2 w2 + L4-NF4 attn + FP8M head
  turbo : ROQ-Turbo (3.36 bpw · 10.95 GB / 10.20 GiB) | 1.78x smaller; asymmetric L3 w13 + L2 w2 + FP8M attn/head
  pro   : ROQ-Pro   (4.40 bpw · 14.33 GB / 13.35 GiB) | lossless NVFP4 w13 + L3 w2 + L4-NF4 tail + FP8M dense/head (1M ctx on 1x GPU!)
  max   : ROQ-Max   (5.35 bpw · 17.43 GB / 16.23 GiB) | lossless native ROQ-NVFP4 (L0..19) + lossless ROQ-FP8M (L20..23 + dense) [default]

Environment variables:
  TIER=max               (ultra | turbo | pro | max)
  CONTEXT=1048576        (minimum 262144; dynamic 16K -> CONTEXT growth; 40 SWA-1024 + 8 global visits)
  TP=2                   (1 or 2 AMD R9700 GPUs; all 4 tiers support both tp1 and tp2!)
  KV=fp8                 (fp8 | bf16; fp8 fits full 1M context on 2x R9700 with 50% VRAM free)
  MAX_BATCH=16           (1..64 concurrent requests in continuous batching)
  MAX_TOKENS=32768       (default max output tokens when client omits max_tokens)
  HOST=0.0.0.0           (bind address; non-loopback auto-loads ~/.tensorfold/api.key if present)
  PORT=8080              (HTTP listen port)
  API_KEY_FILE=~/.tensorfold/api.key
  REQUIRE_AUTH=1         (set 0 to allow unauthenticated LAN binding)
EOF
      exit 0
      ;;
    *) break ;;
  esac
done

MODEL="${MODEL:-${ROQ_DIR}/inkling2-mini-${TIER}.roq}"
if [[ ! -f "$MODEL" ]]; then
  echo "Missing ROQ checkpoint: $MODEL" >&2
  exit 1
fi

TP="${TP:-2}"
CONTEXT="${CONTEXT:-1048576}"
if (( CONTEXT < 250000 )); then
  echo "CONTEXT=$CONTEXT is below the 250,000 minimum floor; clamping to 262144." >&2
  CONTEXT=262144
fi

KV="${KV:-fp8}"
MAX_BATCH="${MAX_BATCH:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
MODEL_NAME="${MODEL_NAME:-roq-inkling2-mini-${TIER}}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/.tensorfold/api.key}"
REQUIRE_AUTH="${REQUIRE_AUTH:-1}"

ARGS=(
  --model "$MODEL"
  --tokenizer "$TOKENIZER"
  --name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tp "$TP"
  --ctx "$CONTEXT"
  --kv "$KV"
  --max-batch "$MAX_BATCH"
  --max-tokens "$MAX_TOKENS"
)

EXTRA_ARGS=("$@")
if [[ "$REQUIRE_AUTH" != "0" && "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && "$HOST" != "::1" ]]; then
  has_auth=0
  for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "$arg" == "--api-key-file" || "$arg" == "--api-key" ]]; then
      has_auth=1
      break
    fi
  done
  if [[ "$has_auth" -eq 0 ]]; then
    if [[ -f "$API_KEY_FILE" ]]; then
      ARGS+=(--api-key-file "$API_KEY_FILE")
    else
      echo "Binding HOST=$HOST requires an API key file (or set REQUIRE_AUTH=0)." >&2
      echo "  printf 'your-secret-key\\n' > $API_KEY_FILE && chmod 600 $API_KEY_FILE" >&2
      exit 1
    fi
  fi
fi

printf 'Starting ROQ Inkling-2-Mini OpenAI API Server (AMD RDNA 4 gfx1201, TP=%s)\n' "$TP"
printf '  Model     : %s (%s)\n' "$MODEL_NAME" "$MODEL"
printf '  Tokenizer : Inkling-2 HF-BPE (%s)\n' "$TOKENIZER"
printf '  Context   : %s tokens (dynamic 16K -> %s, 40 SWA-1024 + 8 Global KV=%s)\n' "$CONTEXT" "$CONTEXT" "$KV"
printf '  Batching  : continuous batching up to %s concurrent requests\n' "$MAX_BATCH"
printf '  Max Out   : %s tokens (default when client omits max_tokens)\n' "$MAX_TOKENS"
printf '  API       : http://%s:%s/v1\n' "$HOST" "$PORT"
printf '  Endpoints : /v1/chat/completions, /v1/completions, /v1/models, /health, /metrics\n'

exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
