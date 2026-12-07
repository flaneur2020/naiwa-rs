#!/usr/bin/env bash
# Tuned local RTX 4070 12 GB inference script for Qwen4-35B-A3B (Unsloth 2-shard GGUF, direct load).
#
#   harness/serve/serve-qwen4-35b.sh [PORT] [CACHE_GB|auto] [extra serve flags...]
#
# Examples:
#   # Default: DFlash2 block-diffusion speculative drafter (auto-detected at
#   # $HOME/Models/qwen4-35b-a3b-dflash2; ~4.16 ms warm / 241 tok/s on Rust refactoring
#   # [2.16x Strata], ~4.91 ms warm / 204 tok/s on from-scratch Python codegen [1.86x Strata]):
#   harness/serve/serve-qwen4-35b.sh
#
#   # Default DFlash2 + interactive live metrics TUI:
#   TUI=1 harness/serve/serve-qwen4-35b.sh
#
#   # Built-in blk.40 MTP-2 instead of DFlash2 (~5.75-6.1 ms warm / 163-174 tok/s on 4K context):
#   DFLASH=0 harness/serve/serve-qwen4-35b.sh
#
#   # Non-speculative baseline (~9.1-9.4 ms warm / 106-110 tok/s):
#   DFLASH=0 MTP=0 harness/serve/serve-qwen4-35b.sh
#
#   # With an offline expert-frequency profile (recommended for fast cold-start warmup):
#   EXPERT_PROFILE=/path/to/expert-profile.bin harness/serve/serve-qwen4-35b.sh
#
#   # MTP-1 speculative drafting:
#   DFLASH=0 MTP_N=1 harness/serve/serve-qwen4-35b.sh
#
# Works directly with Unsloth's published 2-shard GGUF (41-block in-file MTP + merged tensors +
# shard 2 PLE) OR a converted trunk40 GGUF — no external split conversion required.
#
# Expected default directory ($HOME/Models/qwen4-35b-a3b):
#   Download from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (e.g. UD-IQ4_XS, UD-IQ3_XXS,
#   or UD-Q4_K_XL shard 1 + shared shard 2 PLE table).
#
# Tuned defaults & env overrides:
#   BIN               Path to naiwa-rs binary (default: ./target/release/naiwa-rs)
#   MODEL             Model dir or GGUF path (default: $HOME/Models/qwen4-35b-a3b)
#   FILES             Optional explicit GGUF shard list (-f)
#   DFLASH            1 = enable DFlash2 drafter by default when DFLASH_MODEL exists (default: 1; set 0 for MTP/nospec)
#   DFLASH_MODEL      DFlash2 drafter dir (default: $HOME/Models/qwen4-35b-a3b-dflash2;
#                     mutually exclusive with MTP — automatically disables --mtp and skips blk.40)
#   DFLASH_BLOCK_SIZE DFlash2 draft block size including anchor token (default: 6)
#   DFLASH_QUANT      DFlash2 weight quant on CUDA: q4_k (default, ~160 MiB VRAM), q8_0, or bf16
#   MTP               1 = enable in-file blk.40 MTP fallback when DFLASH=0 (default: 1; set 0 for nospec)
#   MTP_N             Draft tokens per verify step when using MTP (default: 2 with adaptive top-2 tree)
#   SAMPLING          MTP draft sampling mode (default: greedy)
#   FRAC              PCIe staging fraction of MoE misses (default: 0.25 with DFlash2, 0.35 otherwise)
#   CONTEXT           PagedAttention KV context length (default: 32768 for coding agents like pi;
#                     set 4096 for max expert-cache size on short benchmarks)
#   KV_OFFLOAD        Host-RAM sparse KV offloading with GPU resident pool (default: auto — enabled
#                     when CONTEXT >= 16384 to free ~600+ MiB VRAM for the MoE expert cache while
#                     keeping up to 13K-16K tokens 100% GPU-resident; set 0 to disable or 1 to force)
#   GPU_KV_MB         GPU resident KV pool size in MiB when KV_OFFLOAD=1 (default: 256 -> 13,104
#                     resident tokens/layer; set 320 for 16,384 resident tokens/layer)
#   MAX_SEQS          Max concurrent sequences (default: 1)
#   PREFIX_CACHE_N    Prefix-cache slots in host RAM (default: 2 so turn 2+ skips re-prefilling)
#   MIN_TOK           Minimum prefill tokens for GPU expert streaming (default: 64)
#   EXPERT_PROFILE    Optional expert-profile.bin (auto-detected at $MODEL/expert-profile.bin if present)
#   PROMOTE_MAX       Max promoted experts/layer/step (default: 1; pairs with LFU-guarded eviction)
#   PROMOTE_MIN_HITS  Minimum observed hits before evicting a warm resident (default: 4)
#   SPIN_US           CPU MoE spin-pool busy-wait budget in us (default: 20000)
#   CPU_THREADS       CPU MoE worker threads (default: 5 — leave 1 physical core for host doorbell spin!)
#   AUTO_RESERVE_MIB  VRAM reserve left free for prefill scratch (default: 700 with KV_OFFLOAD=1
#                     for 1024-token chunks + ~7.23 GiB MoE cache, 768 otherwise)
#   CHUNK_PER_ROW_KIB Prefill scratch estimate per token (default: 200 — covers GDN F32 q/k/v/out
#                     + MoE top-k without OOM while keeping 4096-token chunks vs binary default 354)
#   PREFILL_REFILL    1 = refill loaned expert slots synchronously after prefill (default: 1;
#                     set 0 to shave ~0.8-1.5s off TTFT and re-warm lazily during decode)
#   DECODE_GRAPH      1 = enable per-layer CUDA graphs (default: 1; set 0 to disable)
#   TUI               1 = launch interactive live metrics TUI (`--tui`, default: 0)
set -uo pipefail
cd "$(dirname "$0")/../.."

PORT=${1:-19981}
CACHE_GB=${2:-auto}
if [ $# -ge 2 ]; then shift 2; elif [ $# -eq 1 ]; then shift 1; fi

MODEL=${MODEL:-$HOME/Models/qwen4-35b-a3b}
BIN=${BIN:-$PWD/target/release/naiwa-rs}

# Keep CPU worker count <= (physical cores - 1) so the host TopkDoorbell spin thread is never starved.
export MISTRALRS_MOE_DET_COMBINE=1
export NAIWA_CPU_BEFORE_DMA=1
export NAIWA_SINGLE_GPU_SAMPLE=1
export NAIWA_CPU_SPIN_US=${SPIN_US:-20000}
export NAIWA_CPU_MOE_THREADS=${CPU_THREADS:-5}
export NAIWA_CPU_PHYSICAL_LAYOUT=1
export NAIWA_PROMOTE_MAX=${PROMOTE_MAX:-1}
export NAIWA_PROMOTE_MIN_HITS=${PROMOTE_MIN_HITS:-4}
CONTEXT_LEN=${CONTEXT:-32768}
USE_KV_OFFLOAD=0
case "${KV_OFFLOAD:-auto}" in
  auto)
    if [ "$CONTEXT_LEN" -ge 16384 ] 2>/dev/null; then
      USE_KV_OFFLOAD=1
    fi
    ;;
  0|false|no|off)
    USE_KV_OFFLOAD=0
    ;;
  *)
    USE_KV_OFFLOAD=1
    ;;
esac

DEFAULT_RESERVE_MIB=768
if [ "$USE_KV_OFFLOAD" = "1" ]; then
  DEFAULT_RESERVE_MIB=700
elif [ "$CONTEXT_LEN" -le 4096 ] 2>/dev/null; then
  DEFAULT_RESERVE_MIB=720
fi
export NAIWA_AUTO_CACHE_RESERVE_MIB=${AUTO_RESERVE_MIB:-$DEFAULT_RESERVE_MIB}
export NAIWA_CHUNK_PER_ROW_KIB=${CHUNK_PER_ROW_KIB:-200}
if [ "${PREFILL_REFILL:-1}" = "0" ]; then
  export NAIWA_REFILL=0
fi
if [ "${DECODE_GRAPH:-1}" = "0" ]; then
  export NAIWA_NO_DECODE_GRAPH=1
fi
DFLASH_DIR=""
if [ "${DFLASH:-1}" != "0" ]; then
  if [ -n "${DFLASH_MODEL:-}" ]; then
    DFLASH_DIR="$DFLASH_MODEL"
  elif [ -d "$HOME/Models/qwen4-35b-a3b-dflash2" ]; then
    DFLASH_DIR="$HOME/Models/qwen4-35b-a3b-dflash2"
  fi
fi

if [ -n "$DFLASH_DIR" ] && [ -n "${DFLASH_QUANT:-}" ]; then
  export NAIWA_DFLASH_QUANT="$DFLASH_QUANT"
fi

DEFAULT_FRAC=0.35
if [ -n "$DFLASH_DIR" ]; then
  DEFAULT_FRAC=0.25
fi

ARGS=(
  serve -m "$MODEL"
  --cpu-moe --expert-cache-gb "$CACHE_GB"
  --pcie-frac "${FRAC:-$DEFAULT_FRAC}"
  --prefill-stream --prefill-stream-min-tokens "${MIN_TOK:-64}"
  --max-num-batched-tokens 8192 --max-prefill-chunk-tokens 8192
  --max-seqs "${MAX_SEQS:-1}"
  --no-lookahead
  --pa-context-len "$CONTEXT_LEN" --prefix-cache-n "${PREFIX_CACHE_N:-2}"
  --host 127.0.0.1 --port "$PORT" --disable-access-log
)

if [ "$USE_KV_OFFLOAD" = "1" ]; then
  ARGS+=(--kv-offload --gpu-kv-mb "${GPU_KV_MB:-256}")
fi

if [ -n "${FILES:-}" ]; then
  ARGS+=(-f "$FILES")
fi

PROFILE_PATH=${EXPERT_PROFILE:-}
if [ -z "$PROFILE_PATH" ] && [ -f "$MODEL/expert-profile.bin" ]; then
  PROFILE_PATH="$MODEL/expert-profile.bin"
fi
if [ -n "$PROFILE_PATH" ]; then
  ARGS+=(--expert-profile "$PROFILE_PATH")
fi

if [ -n "$DFLASH_DIR" ]; then
  ARGS+=(--dflash-model "$DFLASH_DIR" --dflash-block-size "${DFLASH_BLOCK_SIZE:-6}")
elif [ "${MTP:-1}" != "0" ]; then
  ARGS+=(--mtp --mtp-n-predict "${MTP_N:-2}" --mtp-draft-sampling "${SAMPLING:-greedy}")
fi

if [ "${TUI:-0}" != "0" ]; then
  ARGS+=(--tui)
fi

exec "$BIN" "${ARGS[@]}" "$@"
