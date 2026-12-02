#!/bin/bash
# ============================================================================
# 08 - merge a LoRA adapter into the base model (no training)
#
# Usage:
#   bash 08_merge.sh DS_10K_fix          # find the adapter, write models/DS_10K_fix
#   bash 08_merge.sh DS_10K_fix out=/x   # custom output directory
#   bash 08_merge.sh                     # list the adapters that can be merged
#
# Environment variables / arguments you can override:
#   BASE_MODEL   base model directory (default: <root>/models/Meta-Llama-3.1-8B-Instruct)
#   adapter=...  adapter path (default: auto-detected)
#   out=...      output directory (default <ROOT>/models/<TAG>)
#   dtype=...    bf16 (default) | fp16 | fp32
#   device=...   auto (default) | cuda | cpu
#
# 05_train.sh trains with --output_dir "MBioLLM/<SUB>" while running inside
# scripts/, so the adapter ends up in scripts/MBioLLM/<SUB>/best. This script looks
# in every location that produces one.
# ============================================================================
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
PY=${PY:-python}

BASE_MODEL=${BASE_MODEL:-$ROOT/models/Meta-Llama-3.1-8B-Instruct}
ADAPTER_OVERRIDE=""
OUT_OVERRIDE=""
DTYPE=${DTYPE:-bf16}
DEVICE=${DEVICE:-auto}
TAG=""

for kv in "$@"; do
  case "$kv" in
    adapter=*) ADAPTER_OVERRIDE="${kv#*=}" ;;
    out=*)     OUT_OVERRIDE="${kv#*=}" ;;
    dtype=*)   DTYPE="${kv#*=}" ;;
    device=*)  DEVICE="${kv#*=}" ;;
    -*)        echo "unrecognised argument: $kv"; exit 1 ;;
    *)         TAG="$kv" ;;
  esac
done

# List the available adapters
find_adapters () {
  local d
  for d in "$HERE"/MBioLLM/*/best "$ROOT"/models/*_lora/best "$ROOT"/models/*/best; do
    [ -f "$d/adapter_config.json" ] && echo "$d"
  done | sort -u
}

if [ -z "$TAG" ] && [ -z "$ADAPTER_OVERRIDE" ]; then
  echo "No TAG given. Adapters available for merging:"
  if ! find_adapters | grep -q .; then
    echo "  (none; run 05_train.sh first)"
    exit 1
  fi
  find_adapters | sed 's|^|  |'
  echo ""
  echo "Usage: bash 08_merge.sh <TAG>, e.g. bash 08_merge.sh DS_10K_fix"
  exit 0
fi

# Locate the adapter
ADAPTER="$ADAPTER_OVERRIDE"
if [ -z "$ADAPTER" ]; then
  for cand in "$HERE/MBioLLM/$TAG/best" "$ROOT/models/${TAG}_lora/best" "$ROOT/models/$TAG/best"; do
    if [ -f "$cand/adapter_config.json" ]; then ADAPTER="$cand"; break; fi
  done
fi
[ -n "$ADAPTER" ] || { echo "!! no adapter found for $TAG (looked in scripts/MBioLLM/$TAG/best and others)"; echo "   run bash 08_merge.sh to list the candidates"; exit 1; }
[ -f "$ADAPTER/adapter_config.json" ] || { echo "!! $ADAPTER is not an adapter directory"; exit 1; }

# Output directory
if [ -n "$OUT_OVERRIDE" ]; then
  OUT="$OUT_OVERRIDE"
else
  OUT="$ROOT/models/$TAG"
fi

[ -f "$BASE_MODEL/config.json" ] || { echo "!! base model not found: $BASE_MODEL (override with BASE_MODEL=...)"; exit 1; }

echo "==== merging $TAG ===="
echo "  base    : $BASE_MODEL"
echo "  adapter : $ADAPTER"
echo "  out     : $OUT"
echo "  dtype   : $DTYPE / device $DEVICE"

"$PY" "$HERE/08_merge.py" \
  --base "$BASE_MODEL" \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --dtype "$DTYPE" \
  --device "$DEVICE"

echo ""
echo "next:"
echo "  bash $HERE/06_run_eval.sh model=$OUT test=sci209"
echo "  bash $HERE/06_run_eval.sh model=$OUT test=test4800"
