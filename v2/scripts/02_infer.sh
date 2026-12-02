#!/bin/bash
# =============================================================================
# Serve a merged model with vLLM and dump predictions on a test file.
#
#   bash scripts/02_infer.sh ds10k_v1match data/test/v2_test_mixed9_4800.json preds/ds10k_v1match
#   bash scripts/02_infer.sh plain         data/test/v2_test_mixed9_4800.json preds/plain
#
# Leaf names of the three shipped models:
#   plain         -> models/Meta-Llama-3.1-8B-Instruct_v2_full_plain
#   p3            -> models/Meta-Llama-3.1-8B-Instruct_v2_full_p3
#   ds10k_v1match -> models/Meta-Llama-3.1-8B-Instruct_v2_p3_ds10k_v1match
#
# Decoding: greedy (T=0), max_tokens=4096, max_model_len=32768.
#
# Why max_tokens is 4096 and not 1024:
#   The gold answers of EE / RE repeat the same relation dozens of times (~32 per
#   document in BC5CDR-RE). Models learn to copy that and emit up to 4,000
#   characters. At 1024 the JSON is cut mid-way, only the first object can be
#   recovered, and the record is scored as if it predicted a single entity --
#   recall drops 10-14 points with no error, since finish_reason=length is silent.
#   In our 4,800-item run 500 records (10.4%) hit this.
# =============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PKG=$(dirname "$HERE")
REPO=${REPO:-$(cd "$PKG/.." && pwd)}
BASENAME=Meta-Llama-3.1-8B-Instruct

LEAF=${1:?usage: 02_infer.sh <leaf> <test.json> <outdir>}
TEST=${2:?usage: 02_infer.sh <leaf> <test.json> <outdir>}
OUT=${3:-$PKG/preds/$LEAF}

MODEL=$REPO/models/${BASENAME}_${LEAF}
PORT=${PORT:-8000}
SERVED=${SERVED:-v2}
MAXLEN=${MAXLEN:-32768}
MAXTOK=${MAXTOK:-4096}
CONC=${CONC:-32}
TIMEOUT=${TIMEOUT:-900}   # up to 4096 generated tokens; 300s times out near the end and drops records
LOG=${LOG:-$PKG/preds/${LEAF}_vllm.log}

[ -f "$MODEL/config.json" ] || { echo "!! model not found: $MODEL"; exit 1; }
mkdir -p "$OUT" "$(dirname "$LOG")"

# Template pre-check: gen_predictions.py must read the same alpaca.json that training
# used, otherwise the prompt prefix drifts. A missing template makes it exit at once,
# after a full model load has already been paid for, so check here and pass it in.
TPL=""
for c in "$REPO/templates/alpaca.json" "$PKG/work/templates/alpaca.json" \
         "$PKG/scripts/train/templates/alpaca.json" "$PKG/scripts/templates/alpaca.json"; do
  [ -f "$c" ] && { TPL=$c; break; }
done
[ -n "$TPL" ] || { echo "!! templates/alpaca.json not found (run run_v2_retrain.sh prep in code_v2 first)"; exit 1; }
export TEMPLATE_JSON="$TPL"
echo ">>> prompt template: $TPL"

pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 5

# Older vLLM used --disable-log-requests; v0.2x renamed it to --no-enable-log-requests
# and dropped the alias, so the old name exits at once with unrecognized arguments.
# Read --help once and decide.
LOGREQ=()
_VLLM_HELP=$(python -m vllm.entrypoints.openai.api_server --help 2>&1 || true)
case "$_VLLM_HELP" in
  *--no-enable-log-requests*) LOGREQ=(--no-enable-log-requests) ;;
  *--disable-log-requests*)   LOGREQ=(--disable-log-requests) ;;
  *)                          LOGREQ=() ;;
esac
echo ">>> log-requests switch: ${LOGREQ[*]:-(default)}"

echo ">>> serving $MODEL on :$PORT (log $LOG)"
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$SERVED" \
  --max-model-len "$MAXLEN" --port "$PORT" \
  --gpu-memory-utilization 0.9 "${LOGREQ[@]}" > "$LOG" 2>&1 &
PID=$!

ok=0
for _ in $(seq 1 180); do
  kill -0 "$PID" 2>/dev/null || { echo "!! server exited"; tail -n 30 "$LOG"; exit 1; }
  if curl -s "http://localhost:$PORT/v1/models" | grep -q "\"$SERVED\""; then ok=1; break; fi
  sleep 5
done
[ "$ok" = 1 ] || { echo "!! server not ready"; tail -n 30 "$LOG"; exit 1; }

echo ">>> generating ($(basename "$TEST"), max_tokens=$MAXTOK, concurrency=$CONC, timeout=${TIMEOUT}s)"
python "$HERE/lib/gen_predictions.py" \
  --test-json "$TEST" --out "$OUT/preds.json" \
  --model "$SERVED" --base_url "http://localhost:$PORT/v1" --key EMPTY \
  --max-tokens "$MAXTOK" --concurrency "$CONC" --timeout "$TIMEOUT" || { pkill -f "vllm.entrypoints" ; exit 1; }

pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
echo ">>> predictions: $OUT/preds.json"
