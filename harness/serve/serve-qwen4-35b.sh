#!/usr/bin/env bash
# Local RTX 4070 12 GB inference script for Qwen4-35B-A3B (Unsloth 2-shard GGUF, direct load).
#
#   harness/serve/serve-qwen4-35b.sh [PORT] [CACHE_GB|auto] [extra serve flags...]
#
# Works directly with Unsloth's published 2-shard GGUF (41-block in-file MTP + merged tensors +
# shard 2 PLE) OR a converted trunk40 GGUF — no external split conversion required.
#
# Expected default directory ($HOME/Models/qwen4-35b-a3b):
#   Download from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (e.g. UD-IQ4_XS, UD-IQ3_XXS,
#   or UD-Q4_K_XL shard 1 + shared shard 2 PLE table).
#
# Env overrides: BIN, MODEL, FILES, MTP (1), MTP_N (2), SAMPLING (greedy), FRAC (0.4),
#                CONTEXT (8192), MAX_SEQS (1), PREFIX_CACHE_N (1), MIN_TOK (64),
#                EXPERT_PROFILE (optional), PROMOTE_MAX (1), PROMOTE_MIN_HITS (4),
#                SPIN_US (20000), CPU_THREADS (5).
set -uo pipefail
cd "$(dirname "$0")/../.."

PORT=${1:-19981}
CACHE_GB=${2:-auto}
if [ $# -ge 2 ]; then shift 2; elif [ $# -eq 1 ]; then shift 1; fi

MODEL=${MODEL:-$HOME/Models/qwen4-35b-a3b}
BIN=${BIN:-$HOME/code/naiwa-rs/target/release/naiwa-rs}

export MISTRALRS_MOE_DET_COMBINE=1
export NAIWA_CPU_BEFORE_DMA=1
export NAIWA_SINGLE_GPU_SAMPLE=1
export NAIWA_CPU_SPIN_US=${SPIN_US:-20000}
export NAIWA_CPU_MOE_THREADS=${CPU_THREADS:-5}
export NAIWA_CPU_PHYSICAL_LAYOUT=1
export NAIWA_PROMOTE_MAX=${PROMOTE_MAX:-1}
export NAIWA_PROMOTE_MIN_HITS=${PROMOTE_MIN_HITS:-4}

ARGS=(
  serve -m "$MODEL"
  --cpu-moe --expert-cache-gb "$CACHE_GB"
  --pcie-frac "${FRAC:-0.4}"
  --prefill-stream --prefill-stream-min-tokens "${MIN_TOK:-64}"
  --max-num-batched-tokens 8192 --max-prefill-chunk-tokens 8192
  --max-seqs "${MAX_SEQS:-1}"
  --no-lookahead
  --pa-context-len "${CONTEXT:-8192}" --prefix-cache-n "${PREFIX_CACHE_N:-1}"
  --host 127.0.0.1 --port "$PORT" --disable-access-log
)

if [ -n "${FILES:-}" ]; then
  ARGS+=(-f "$FILES")
fi
if [ -n "${EXPERT_PROFILE:-}" ]; then
  ARGS+=(--expert-profile "$EXPERT_PROFILE")
fi
if [ "${MTP:-1}" != "0" ]; then
  ARGS+=(--mtp --mtp-n-predict "${MTP_N:-2}" --mtp-draft-sampling "${SAMPLING:-greedy}")
fi

exec "$BIN" "${ARGS[@]}" "$@"
