#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="${BIN:-$REPO_DIR/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"
TOKENIZER="${TOKENIZER:-/mnt/models/NemoChonk-Flash-422B-A24B-Preview}"

if [[ ! -x "$BIN" ]]; then
  echo "Missing ROQ server binary: $BIN" >&2
  echo "Build with: cmake --build \"$REPO_DIR/build\" --target roq-serve -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -e "$TOKENIZER" ]]; then
  echo "Missing Tekken v15 tokenizer path: $TOKENIZER" >&2
  exit 1
fi

# Optional shorthand positional arguments (in any order before extra flags):
#   Tier    : ultra | turbo | pro | max | v4-ultra | v4-turbo | v4-pro (default: ultra)
#   Context : 256k | 512k | 1m            (default: 1m = 1,048,576; floor >= 250,000)
#   GPUs    : tp1 | tp2                   (default: tp2)
TIER="${TIER:-ultra}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    ultra|turbo|pro|max|v4-ultra|v4-turbo|v4-pro) TIER="$1"; shift ;;
    256k|256K)           CONTEXT=262144;  shift ;;
    512k|512K)           CONTEXT=524288;  shift ;;
    1m|1M)               CONTEXT=1048576; shift ;;
    tp1|TP1)             TP=1; shift ;;
    tp2|TP2)             TP=2; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: ./run-roq-mistral5-422b.sh [ultra|turbo|pro|max|v4-ultra|v4-turbo|v4-pro] [256k|512k|1m] [tp1|tp2] [extra roq-serve args...]

Tiers (/mnt/models/roq/nemochonk-flash-422b-<tier>.roq, vs 258.26 GB / 240.52 GiB Official Native MXFP4/BF16):
  ultra    : ROQ-Ultra (1.09 bpw · 57.73 GB / 53.77 GiB) | 100% PURE VRAM on 2x R9700 (0.00 GB System RAM!), ROQ-QT v2 (VEM+WAVA) + ReLU^2 Cauchy-Schwarz + 4KB-LDS 16-WG/CU W2 [default]
  turbo    : ROQ-Turbo (1.66 bpw · 87.65 GB / 81.63 GiB) | 100% live neurons, VRAM + Zero-Copy Pinned GTT (0/36 Host-Staged, Static HIP Graph ON, 13.6 GiB smaller than EXL3 95.2 GiB)
  v4-turbo : ROQ-v4-Turbo (~84 GB) | ROQ-QT20/15 Step-128 GPTQ routed experts + ROQ v4 algebraic trellis (ROQ-FT40/50 + 2-sided RHT) on dense/GDP/DSA/shared/lm_head
  v4-ultra : ROQ-v4-Ultra (~54 GB) | 100% PURE VRAM on 2x R9700 with ROQ v4 algebraic trellis (ROQ-FT30/50) on dense/GDP/DSA/shared/lm_head
  pro      : ROQ-Pro   (2.62 bpw · 138.08 GB / 128.60 GiB) | 100% live neurons, asymmetric ROQ-L3 W1 + ROQ-L2 W2 + FP8M non-experts

Environment variables:
  TIER=ultra             (ultra | turbo | pro)
  CONTEXT=1048576        (minimum 262144; dynamic 16K -> CONTEXT growth)
  TP=2                   (2x AMD R9700 GPUs with 3-tier VRAM/GTT/mmap placement)
  KV=fp8                 (fp8 | bf16; fp8 fits full 1M DSA context in VRAM)
  MAX_BATCH=16           (1..64 concurrent requests in continuous batching)
  MAX_TOKENS=32768       (default max output tokens when client omits max_tokens)
  MTP=1                  (1 = enable native MTP-3 speculative decoding when single-stream; 0 = off)
  MTP_STEPS=3            (MTP draft depth, default 3)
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

MODEL="${MODEL:-${ROQ_DIR}/nemochonk-flash-422b-${TIER}.roq}"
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
MTP="${MTP:-1}"
MTP_STEPS="${MTP_STEPS:-3}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
MODEL_NAME="${MODEL_NAME:-roq-mistral5-flash-422b-${TIER}}"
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

if [[ "$MTP" != "0" ]]; then
  ARGS+=(--mtp --mtp-steps "$MTP_STEPS")
fi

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

printf 'Starting ROQ Mistral-5 Flash 422B-A24B OpenAI API Server (AMD RDNA 4 gfx1201, TP=%s)\n' "$TP"
printf '  Model     : %s (%s)\n' "$MODEL_NAME" "$MODEL"
printf '  Tokenizer : Tekken v15 (%s)\n' "$TOKENIZER"
printf '  Context   : %s tokens (dynamic 16K -> %s, DSA KV=%s)\n' "$CONTEXT" "$CONTEXT" "$KV"
printf '  Batching  : continuous batching up to %s concurrent requests\n' "$MAX_BATCH"
printf '  Max Out   : %s tokens (default when client omits max_tokens)\n' "$MAX_TOKENS"
printf '  MTP       : %s\n' "$([[ "$MTP" != "0" ]] && echo "enabled (depth ${MTP_STEPS})" || echo 'disabled')"
printf '  API       : http://%s:%s/v1\n' "$HOST" "$PORT"
printf '  Endpoints : /v1/chat/completions, /v1/completions, /v1/models, /health, /metrics\n'

exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
