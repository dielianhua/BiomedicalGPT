#!/bin/bash
# ============================================================================
# 05 - LoRA fine-tuning (Llama-3.1-8B-Instruct)
#
# Usage:
#   bash 05_train.sh 10k        # DS-10K
#   bash 05_train.sh 20k        # DS-20K
#   bash 05_train.sh all        # DS-All (27,673)
#
# Environment variables you can override:
#   BASE_MODEL  base model directory (default: <root>/models/Meta-Llama-3.1-8B-Instruct)
#   EPOCHS      number of epochs (default 3)
#   LR          learning rate (default 1e-4)
#   LORA_R      LoRA rank (default 8)
#   DATA_FILE   override the training data path
#   SUB_TAG     override the output directory name (default DS_10K/DS_20K/DS_All)
#
# Output:
#   MBioLLM/<SUB>/best/             LoRA adapter
#   models/<SUB>/                   merged full weights
#   models/<SUB>_lora/              adapter (symlinked/copied for convenience)
# ============================================================================
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT/scripts" || exit 1        # must run inside scripts/ (it imports ./utils)

TAG=${1:-10k}

# The released files carry a _fix suffix; the development repository uses the plain
# name. Take the first one that exists.
pick () { for f in "$@"; do [ -f "$f" ] && { printf '%s' "$f"; return 0; }; done; printf '%s' "$1"; }

case "$TAG" in
  10k) DATA="${DATA_FILE:-$(pick "$ROOT/data/train/v1_DS_10k_fix.json" "$ROOT/data/train/v1_DS_10k.json")}"; SUB="${SUB_TAG:-DS_10K}" ;;
  20k) DATA="${DATA_FILE:-$(pick "$ROOT/data/train/v1_DS_20k_fix.json" "$ROOT/data/train/v1_DS_20k.json")}"; SUB="${SUB_TAG:-DS_20K}" ;;
  all) DATA="${DATA_FILE:-$(pick "$ROOT/data/train/v1_DS_27k_fix.json" "$ROOT/data/train/v1_DS_27k.json")}"; SUB="${SUB_TAG:-DS_All}" ;;
  *) echo "unknown tag: $TAG (10k / 20k / all)"; exit 1 ;;
esac
[ -f "$DATA" ] || { echo "!! training data not found: $DATA"; exit 1; }

BASE_MODEL=${BASE_MODEL:-$ROOT/models/Meta-Llama-3.1-8B-Instruct}
[ -f "$BASE_MODEL/config.json" ] || {
  echo "!! base model not found: $BASE_MODEL"
  echo "   download Meta-Llama-3.1-8B-Instruct there, or set BASE_MODEL=/path/to/model"
  exit 1
}
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
LORA_R=${LORA_R:-8}
OUT_LORA="$ROOT/models/${SUB}_lora"
OUT_MERGED="$ROOT/models/$SUB"

mkdir -p "$ROOT/models"

echo "==== training $SUB ===="
echo "  data        : $DATA"
echo "  base model  : $BASE_MODEL"
echo "  LoRA output : $OUT_LORA"
echo "  merged      : $OUT_MERGED"
python -c "import json;d=json.load(open('$DATA',encoding='utf-8'));print('  records     :',len(d))"

python finetune_newmed.py \
  --base_model "$BASE_MODEL" \
  --data_path "$DATA" \
  --filename "$DATA" \
  --output_dir "MBioLLM/$SUB" \
  --batch_size 4 \
  --micro_batch_size 1 \
  --num_epochs "$EPOCHS" \
  --cutoff_len 2048 \
  --val_set_size 0 \
  --learning_rate "$LR" \
  --lora_r "$LORA_R" \
  --lora_alpha 8 \
  --lora_dropout 0.05 \
  --lora_target_modules '["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]' \
  --train_on_inputs False \
  --add_eos_token False \
  --group_by_length False \
  --prompt_template_name alpaca \
  --lr_scheduler cosine \
  --optim adamw_torch \
  --warmup_ratio 0.1 \
  --task_single "TXTCLASS,RE,EE,NER" \
  --setting "IND_Diverse_Instruction"

echo "==== merging the LoRA adapter ===="
# Uses 08_merge.sh rather than merge_model.py: the latter does not pass
# attn_implementation, so it probes flash_attn's dist-info (PackageNotFoundError on a
# machine without it) and does not pass a dtype either, loading the 8B model in fp32
# (about 32 GB). The output goes straight to models/<SUB>/ so the naming matches the
# baseline runs.
bash "$HERE/08_merge.sh" "$SUB" adapter="$(pwd)/MBioLLM/$SUB/best" out="$ROOT/models/$SUB"
OUT_MERGED="$ROOT/models/$SUB"
echo "done: $OUT_MERGED"
