#!/bin/bash
# ============================================================================
# Re-run inference and evaluation for DS_10K_fix (the DS_10K column of Table 7)
#
# The package already ships this column's predictions and scores under
# results/DS_10K_fix/, so you do not need to run this. It rebuilds them from scratch,
# for checking or for reproducing on another machine.
#
# A re-run does not reproduce the archive byte for byte. vLLM's continuous batching
# changes the numerics, so greedy decoding still flips near-ties: an independent re-run
# on 2026-12-02 changed 273 of 4,800 predictions (5.7 %) and moved the macro from 73.05
# to 72.99. Treat 73.0 as an estimate with roughly +-0.1.
#
# Output:
#     results/DS_10K_fix/test4800/{preds.json,metrics.json}
#     results/DS_10K_fix/sci209/{preds.json,metrics.json}
#
# Usage:
#     bash scripts/run_ds10k_fix.sh                    # default models/DS_10K_fix
#     bash scripts/run_ds10k_fix.sh /path/to/model     # a merged HF checkpoint
#
# Environment: one GPU with at least 24 GB, a working vLLM; about 16 minutes
# (12 minutes of inference plus evaluation).
# ============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")

TAG=${TAG:-DS_10K_fix}
MODEL=${1:-${MODEL:-"$ROOT/models/$TAG"}}
PY=${PY:-python}

[ -d "$MODEL" ] || {
  echo "!! model directory not found: $MODEL"
  echo ""
  echo "   The package does not ship weights (15 GB). Two options:"
  echo "     1) pass an absolute path:"
  echo "          bash scripts/run_ds10k_fix.sh /path/to/DS_10K_fix"
  echo "     2) symlink the weights in once, then call the script with no argument:"
  echo "          ln -s /path/to/DS_10K_fix models/DS_10K_fix"
  echo "          bash scripts/run_ds10k_fix.sh"
  exit 1
}
[ -f "$MODEL/config.json" ] || {
  echo "!! $MODEL is not a loadable HF model directory."
  echo "   a LoRA adapter has to be merged first with scripts/08_merge.sh"
  exit 1
}

echo "model : $MODEL"
echo "tag   : $TAG"
echo "output: $ROOT/results/$TAG/{test4800,sci209}"
echo

# 20-task test set (the 0-shot protocol behind Table 7)
bash "$HERE/06_run_eval.sh" model="$MODEL" tag="$TAG" test=test4800 || exit 1

# The 209 SciFact items (only used for the 209 view)
bash "$HERE/06_run_eval.sh" model="$MODEL" tag="$TAG" test=sci209 || exit 1

echo
echo "done. check:"
"$PY" - "$ROOT/results/$TAG" <<'PY'
import json, os, sys
base = sys.argv[1]
ms = {}
for t in ("test4800", "sci209"):
    p = os.path.join(base, t, "metrics.json")
    if not os.path.exists(p):
        print("  missing %s" % p); continue
    m = json.load(open(p, encoding="utf-8"))
    ms[t] = m
    sf = m.get("per_source", {}).get("SciFact", {})
    print("  %-9s macro %6.2f  mode=%-8s SciFact %s (n=%s)"
          % (t, m.get("macro", 0), m.get("metric_mode", "-"),
             sf.get("f1", "-"), sf.get("n", "-")))

# 209 view = the 19 other tasks unchanged + SciFact from the 209-item run
if len(ms) == 2:
    ps = dict(ms["test4800"]["per_source"])
    ps["SciFact"] = ms["sci209"]["per_source"]["SciFact"]
    print("  -> 209 view average %.2f (paper: 72.85)"
          % (sum(v["f1"] for v in ps.values()) / len(ps)))

print("\n  Table 7, DS_10K column: 73.05 on the 319 view, 72.85 on the 209 view")
print("  A fresh run will not match the shipped predictions record for record (about")
print("  5.7 % flip); landing in 72.9-73.1 is expected. Only a deviation beyond 0.3 means")
print("  the data, the model or the metric changed.")
PY
