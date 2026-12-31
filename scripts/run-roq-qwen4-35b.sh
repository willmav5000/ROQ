#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="${BIN:-$REPO_DIR/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"
if [[ -z "${TOKENIZER:-}" ]]; then
  if [[ -f /mnt/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json ]]; then
    TOKENIZER="/mnt/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"
  else
    TOKENIZER="/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"
  fi
fi

if [[ ! -x "$BIN" ]]; then
  echo "Missing ROQ server binary: $BIN" >&2
  echo "Build with: cmake --build \"$REPO_DIR/build\" --target roq-serve -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  echo "Missing tokenizer: $TOKENIZER" >&2
  exit 1
fi

# Optional shorthand positional arguments (in any order before extra flags):
#   Tier    : ultra | turbo | pro | max | v4-ultra | v4-turbo | v4-pro (default: max)
#   Context : 256k | 512k | 1m            (default: 1m = 1,048,576; floor >= 250,000)
#   GPUs    : tp1 | tp2                   (default: tp2)
TIER="${TIER:-max}"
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
Usage: ./run-roq-qwen4-35b.sh [ultra|turbo|pro|max] [256k|512k|1m] [tp1|tp2] [extra roq-serve args...]

Tiers (/mnt/models/roq/qwen4-35b-a3b-<tier>.roq):
  ultra : ROQ-Ultra (2.52 bpw · 17.92 GB, 6.34x) | smallest footprint, fits 1x R9700 + 1M ctx effortlessly
  turbo : ROQ-Turbo (3.54 bpw · 25.17 GB, 4.52x) | fastest raw decode (182.6 RAW / 226.5 MTP-3 / 555.8 batched)
  pro   : ROQ-Pro   (3.64 bpw · 25.88 GB, 4.39x) | balanced Hessian mixed-precision tier
  max   : ROQ-Max   (4.21 bpw · 29.94 GB, 3.80x) | BF16-parity quality (0.059 KL, 91% MTP, 209 tok/s) [default]

Environment variables:
  TIER=max               (ultra | turbo | pro | max)
  CONTEXT=1048576        (minimum 262144; dynamic 16K -> CONTEXT growth)
  TP=2                   (1 or 2 AMD R9700 GPUs)
  KV=auto                (auto | fp8 | kv4 | kv3 | kv2 | bf16; auto picks kv4 on TP=1, fp8 on TP=2)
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

MODEL="${MODEL:-${ROQ_DIR}/qwen4-35b-a3b-${TIER}.roq}"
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

KV="${KV:-auto}"
if [[ "$KV" == "auto" ]]; then
  if [[ "$TP" == "1" ]]; then
    KV="kv4"
  else
    KV="fp8"
  fi
fi

MAX_BATCH="${MAX_BATCH:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MTP="${MTP:-1}"
MTP_STEPS="${MTP_STEPS:-3}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
MODEL_NAME="${MODEL_NAME:-roq-qwen4-35b-a3b-${TIER}}"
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

printf 'Starting ROQ Qwen4-35B-A3B OpenAI API Server (AMD RDNA 4 gfx1201, TP=%s)\n' "$TP"
printf '  Model     : %s (%s)\n' "$MODEL_NAME" "$MODEL"
printf '  Context   : %s tokens (dynamic 16K -> %s, KV=%s)\n' "$CONTEXT" "$CONTEXT" "$KV"
printf '  Batching  : continuous batching up to %s concurrent requests\n' "$MAX_BATCH"
printf '  Max Out   : %s tokens (default when client omits max_tokens)\n' "$MAX_TOKENS"
printf '  MTP       : %s\n' "$([[ "$MTP" != "0" ]] && echo "enabled (depth ${MTP_STEPS})" || echo 'disabled')"
printf '  Vision    : enabled (27-layer Qwen4 ViT ROQ-FP8M, OpenAI image_url)\n'
printf '  API       : http://%s:%s/v1\n' "$HOST" "$PORT"
printf '  Endpoints : /v1/chat/completions, /v1/completions, /v1/models, /health, /metrics\n'

exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
