#!/bin/bash
# ============================================================================
# 06 - inference + evaluation
#
# Usage:
#   bash 06_run_eval.sh model=/path/to/model              # the 20-task test set
#   bash 06_run_eval.sh model=/path/to/model test=sci209  # SciFact 209
#   bash 06_run_eval.sh model=/path/to/model shot=2       # 2-shot (Table 7 methods 10-12)
#   bash 06_run_eval.sh all                               # every model under models/
#
# Arguments (key=value, any order):
#   model    model directory (required, or "all")
#   test     test4800 (default) | sci209 | a path to a .json file
#   shot     0 (default, Table 7 methods 1-9) | 2 (methods 10-12)
#   tag      output subdirectory name (default: the model directory name)
#   max_tok  generation length (default 1024; sci209 uses 128)
#   port     vLLM port (default 8000)
#   attn     force the attention backend (default auto; FLASHINFER / TRITON_ATTN / FLASH_ATTN)
#   extract  metric: unique (default, lenient as used in the paper) | off (old strict rule)
#
# Output: results/<tag>/<test>/preds.json + metrics.json (metrics.json records metric_mode)
# ============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")

MODEL=""; TEST="test4800"; SHOT=0; TAG=""; MAXTOK=""; PORT=8000; ATTN=""; EXTRACT="unique"
for kv in "$@"; do
  case "$kv" in
    model=*)   MODEL="${kv#*=}" ;;
    test=*)    TEST="${kv#*=}" ;;
    shot=*)    SHOT="${kv#*=}" ;;
    tag=*)     TAG="${kv#*=}" ;;
    max_tok=*) MAXTOK="${kv#*=}" ;;
    port=*)    PORT="${kv#*=}" ;;
    attn=*)    ATTN="${kv#*=}" ;;
    extract=*) EXTRACT="${kv#*=}" ;;
    all)       MODEL="all" ;;
    *) echo "unrecognised argument: $kv"; exit 1 ;;
  esac
done

# Escape hatch for the attention backend: let vLLM pick by default, or force one when
# backend initialisation fails.
if [ -n "$ATTN" ]; then
  export VLLM_ATTENTION_BACKEND="$ATTN"
  echo "forcing attention backend: $VLLM_ATTENTION_BACKEND"
fi

case "$TEST" in
  *.json)   TEST_FILE="$TEST"; [ -n "$MAXTOK" ] || MAXTOK=1024 ;;
  test4800)
    # The released files carry a _fix suffix, the development repository does not:
    # take the first one that exists.
    for c in "$ROOT/data/test/v1_test_4800_fix.json" "$ROOT/data/test/v1_test_4800.json"; do
      [ -f "$c" ] && { TEST_FILE="$c"; break; }
    done
    TEST_FILE=${TEST_FILE:-$ROOT/data/test/v1_test_4800_fix.json}
    [ -n "$MAXTOK" ] || MAXTOK=1024 ;;
  sci209)
    TEST_FILE="$ROOT/data/test/test_scifact_209.json"
    [ -n "$MAXTOK" ] || MAXTOK=128 ;;
  *) echo "unknown test: $TEST (test4800 / sci209, or a .json path)"; exit 1 ;;
esac
[ -f "$TEST_FILE" ] || { echo "!! test set not found: $TEST_FILE"; exit 1; }

# Table 7 methods 1-9 are 0-shot, methods 10-12 are 2-shot; 0-shot is the default.
if [ "$SHOT" = "2" ]; then
  PLINE="2-shot in-context (--use-history)"
else
  PLINE="0-shot (the protocol for Table 7 methods 1-9)"
fi
echo "protocol: $PLINE"

PY=${PY:-python}

# ---- detect the "disable request logging" flag ----
# Older vLLM used --disable-log-requests; v0.2x renamed it to --no-enable-log-requests
# and removed the alias, so the old name exits at once with "unrecognized arguments".
# Read --help once instead of pinning a version.
LOGREQ=()
_VLLM_HELP=$("$PY" -m vllm.entrypoints.openai.api_server --help 2>&1 || true)
case "$_VLLM_HELP" in
  *--no-enable-log-requests*) LOGREQ=(--no-enable-log-requests) ;;
  *--disable-log-requests*)   LOGREQ=(--disable-log-requests) ;;
  *)                          LOGREQ=() ;;
esac
echo "vLLM request logging: ${LOGREQ[*]:-(default)}"

run_one () {
  local mpath="$1" tag="$2"
  local out="$ROOT/results/$tag/$TEST"
  local mout="$out/metrics.json"

  # "Already done" depends on the metric: an old strict run (no metric_mode, or
  # strict) must be re-scored, so upgrading to the lenient metric costs no inference.
  if [ -f "$mout" ] && "$PY" - "$mout" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("metric_mode") == "lenient" else 1)
PY
  then
    echo "  [$tag] already done ($TEST, lenient), skipping"; return 0
  fi
  mkdir -p "$out"

  # If predictions already exist, re-score only: changing the metric should not cost
  # another inference pass.
  if [ -f "$out/preds.json" ]; then
    echo "==== $tag . $TEST . reusing preds.json, re-scoring only (extract=$EXTRACT) ===="
    "$PY" "$HERE/04_eval.py" --input "$out/preds.json" --out "$mout" --answer-extract "$EXTRACT"
    return $?
  fi

  echo ""
  echo "==== $tag . $TEST . ${SHOT}-shot . MAXTOK=$MAXTOK . extract=$EXTRACT ===="
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 8

  local LOG="$ROOT/results/vllm_$tag.log"
  "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$mpath" --served-model-name v2 \
    --max-model-len 8192 --port "$PORT" --gpu-memory-utilization 0.85 \
    "${LOGREQ[@]}" > "$LOG" 2>&1 &
  local vpid=$!

  # Watch two things during start-up: the HTTP endpoint becoming ready, and the
  # process staying alive. With curl alone, a server that exits on a bad argument
  # still burns all 180*5s = 15 minutes before anything is reported.
  local ready=0 dead=0
  for _ in $(seq 1 180); do
    if ! kill -0 "$vpid" 2>/dev/null; then dead=1; break; fi
    if curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    sleep 5
  done

  if [ "$ready" != "1" ]; then
    if [ "$dead" = "1" ]; then
      echo "!! vLLM exited right after start-up (not a timeout)"
    else
      echo "!! still not ready after 15 minutes"
    fi
    # Tailing the last few lines gets buried in vLLM's exception chain; the real cause
    # is often 40 lines earlier (a ModuleNotFoundError, say), so pull error lines out.
    echo "---- error lines from the log (last 12) ----"
    grep -nE "No module named|ModuleNotFoundError|ImportError|CUDA out of memory|OutOfMemory|AssertionError|ValueError|RuntimeError|unrecognized arguments|error:" "$LOG" 2>/dev/null \
      | tail -n 12 | cut -c1-240 | sed 's/^/   /'
    echo "---- last 12 lines of the log ----"
    tail -n 12 "$LOG" 2>/dev/null | cut -c1-240 | sed 's/^/   /'
    echo "   full log: $LOG"
    kill -9 "$vpid" 2>/dev/null
    pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
    return 1
  fi

  local hist=(); [ "$SHOT" = "2" ] && hist=(--use-history)
  "$PY" "$HERE/03_infer.py" --test-json "$TEST_FILE" --out "$out/preds.json" \
     --model v2 --base_url "http://localhost:$PORT/v1" --key EMPTY \
     --max-tokens "$MAXTOK" --concurrency 32 "${hist[@]}"
  "$PY" "$HERE/04_eval.py" --input "$out/preds.json" --out "$mout" --answer-extract "$EXTRACT"
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 8

  "$PY" - "$mout" "$tag" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
sf = m.get("per_source", {}).get("SciFact", {})
print("  [%s] macro %.2f | SciFact %.2f (n=%s)" % (
    sys.argv[2], m.get("macro", 0), sf.get("f1", 0), sf.get("n", "-")))
PY
}

if [ "$MODEL" = "all" ]; then
  RC=0
  shopt -s nullglob
  for d in "$ROOT"/models/*/; do
    [ -f "$d/config.json" ] || continue
    run_one "${d%/}" "$(basename "${d%/}")" || RC=1
  done
else
  [ -n "$MODEL" ] || { echo "pass model=<path> or all"; exit 1; }
  [ -f "$MODEL/config.json" ] || { echo "!! not a loadable HF model: $MODEL"; exit 1; }
  [ -n "$TAG" ] || TAG=$(basename "$MODEL")
  run_one "$MODEL" "$TAG"
  RC=$?
fi

echo ""
if [ "${RC:-0}" = "0" ]; then
  echo "next: python scripts/07_summarize.py"
else
  echo "!! some evaluation did not finish (see the log above), exit code $RC"
fi
# The failure has to be propagated; otherwise an outer `|| exit 1` never fires and a
# half-finished run looks like success.
exit "${RC:-0}"
