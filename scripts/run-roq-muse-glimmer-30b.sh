#!/usr/bin/env bash
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="${BIN:-$REPO_DIR/build/roq-serve}"
ROQ_DIR="${ROQ_DIR:-/mnt/models/roq}"
TOKENIZER="${TOKENIZER:-/mnt/models/Muse-Glimmer-1.5-30B}"

if [[ ! -x "$BIN" ]]; then
  echo "Missing ROQ server binary: $BIN" >&2
  echo "Build with: cmake --build \"$REPO_DIR/build\" --target roq-serve -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -e "$TOKENIZER" ]]; then
  echo "Missing Muse-Glimmer tokenizer path: $TOKENIZER" >&2
  exit 1
fi

# Optional shorthand positional arguments (in any order before extra flags):
#   Tier    : v4-ultra | v4-turbo | v4-pro | ultra | turbo | pro | max  (default: v4-turbo — 10.49 GB, 71.7 tok/s, 103.2% fin / 97.5% raw BF16!)
#   Context : 256k | 512k | 1m            (default: 1m = 1,048,576; floor >= 250,000)
#   GPUs    : tp1 | tp2                   (default: tp2)
TIER="${TIER:-v4-turbo}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    v4-nano|v4-ultra|v4-turbo|v4-pro|ultra|turbo|pro|max) TIER="$1"; shift ;;
    256k|256K)           CONTEXT=262144;  shift ;;
    512k|512K)           CONTEXT=524288;  shift ;;
    1m|1M)               CONTEXT=1048576; shift ;;
    tp1|TP1)             TP=1; shift ;;
    tp2|TP2)             TP=2; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: ./run-roq-muse-glimmer-30b.sh [v4-ultra|v4-turbo|v4-pro|ultra|turbo|pro|max] [256k|512k|1m] [tp1|tp2] [extra roq-serve args...]

ROQ v4 Tiers (Zero-LUT Algebraic Trellis + 2-Sided RHT + Block-16 LDLQ vs 59.58 GB BF16):
  v4-pro   : ROQ-v4-Pro   (4.08 bpw · 14.20 GB / 13.22 GiB) | 0.0328 KL (beats 19.49 GB v3-Max!), 60.8 tok/s TP=2
  v4-turbo : ROQ-v4-Turbo (3.01 bpw · 10.49 GB /  9.77 GiB) | 71.7 tok/s TP=2, 103.2% fin / 97.5% raw BF16 (beats Ora 10.74 GB!) [default]
  v4-ultra : ROQ-v4-Ultra (2.48 bpw ·  8.65 GB /  8.05 GiB) | 79.8 tok/s TP=2, 1,614 tok/s prefill, fits 12 GB GPU (beats Ora 8.88 GB!)

ROQ v3 Legacy Tiers (/mnt/models/roq/muse-glimmer-30b-<tier>.roq):
  max   : ROQ-Max   (5.60 bpw · 19.49 GB / 18.15 GiB) | MCKP FP8M/L4-NF4/QT30 + Stage-2 KL (0.0381 KL)
  pro   : ROQ-Pro   (4.48 bpw · 15.59 GB / 14.52 GiB) | MCKP FP8M/L4-NF4/QT30 + Stage-2 KL (0.0617 KL)
  turbo : ROQ-Turbo (3.50 bpw · 12.20 GB / 11.36 GiB) | MCKP L4-NF4/QT30/QT25/QT20 + Stage-2 KL (0.1138 KL)
  ultra : ROQ-Ultra (2.75 bpw ·  9.59 GB /  8.94 GiB) | MCKP L4-NF4/QT30/QT25/QT20/QT175 + Stage-2 KL (0.2091 KL)

Environment variables:
  TIER=v4-turbo          (v4-ultra | v4-turbo | v4-pro | ultra | turbo | pro | max)
  CONTEXT=1048576        (minimum 262144; dynamic 16K -> CONTEXT growth; 13 global NoPE layers = only 7.0 GB FP8 KV for full 1M ctx!)
  TP=2                   (1 = single AMD R9700 32 GB; 2 = dual AMD R9700 64 GB P2P)
  KV=fp8                 (fp8 | bf16)
  MTP=1                  (1 = enable native DFlash-2 Block-16 speculative drafting if assistant weights exist; 0 = disable)
  MTP_STEPS=15           (1..15 speculative draft tokens per block-16 verify step)
  DRAFT_DIR=             (optional path to Muse-Glimmer-1.5-30B-assistant; auto-discovered from TOKENIZER-assistant)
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

MODEL="${MODEL:-${ROQ_DIR}/muse-glimmer-30b-${TIER}.roq}"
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
MTP="${MTP:-1}"
MTP_STEPS="${MTP_STEPS:-15}"
DRAFT_DIR="${DRAFT_DIR:-}"
MAX_BATCH="${MAX_BATCH:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
MODEL_NAME="${MODEL_NAME:-roq-muse-glimmer-30b-${TIER}}"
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
  ARGS+=(--mtp "$MTP_STEPS")
  if [[ -n "$DRAFT_DIR" ]]; then
    ARGS+=(--draft-from "$DRAFT_DIR")
  fi
else
  ARGS+=(--no-mtp)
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

printf 'Starting ROQ Muse-Glimmer-1.5-30B OpenAI API Server (AMD RDNA 4 gfx1201, TP=%s)\n' "$TP"
printf '  Model     : %s (%s)\n' "$MODEL_NAME" "$MODEL"
printf '  Tokenizer : o200k_base + ATEM (%s)\n' "$TOKENIZER"
printf '  Context   : %s tokens (dynamic 16K -> %s, 39x SWA-2048 + 13x NoPE KV=%s)\n' "$CONTEXT" "$CONTEXT" "$KV"
printf '  DFlash-2  : %s (block-16, k=%s)\n' "$([[ "$MTP" != "0" ]] && echo "auto" || echo "OFF")" "$MTP_STEPS"
printf '  Batching  : continuous batching up to %s concurrent requests\n' "$MAX_BATCH"
printf '  Max Out   : %s tokens (default when client omits max_tokens)\n' "$MAX_TOKENS"
printf '  API       : http://%s:%s/v1\n' "$HOST" "$PORT"
printf '  Endpoints : /v1/chat/completions, /v1/completions, /v1/models, /health, /metrics\n'

exec "$BIN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
