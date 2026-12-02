#!/usr/bin/env python
# coding=utf-8
"""
08_merge.py - merge a LoRA adapter into the base model and write full weights that
vLLM can load directly.

Why a separate script instead of reusing merge_model.py:
  1. merge_model.py calls from_pretrained() without attn_implementation, so
     transformers probes flash_attn's package metadata. When flash_attn imports but
     has no dist-info it raises PackageNotFoundError -- we hit this during training.
  2. merge_model.py passes no dtype, so it loads the 8B model in fp32 (about 32 GB)
     and tends to OOM.
  3. merge_model.py derives the output directory from the adapter path, which breaks
     as soon as the script is called from a different directory.

Usage:
  python 08_merge.py \
      --base    /path/to/Meta-Llama-3.1-8B-Instruct \
      --adapter MBioLLM/DS_10K_fix/best \
      --out     ../models/DS_10K_fix

Merging only, no training. It needs the adapter produced by training and takes
seconds to minutes.
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Expected size of the merged weights (bf16, 8B is about 16 GB); below this it failed
MIN_EXPECT_GB = 10.0


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return "%.1f %s" % (n, unit)
        n /= 1024.0
    return "%.1f PB" % n


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def load_base(path, dtype, device):
    """Load the base model with an explicit attn_implementation, bypassing flash_attn."""
    kwargs = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
    }
    # transformers 4.56+ uses dtype=, older versions use torch_dtype=; try both
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kwargs)
    if device == "cuda":
        model = model.to("cuda")
    model.eval()
    return model


def pick_device(requested):
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        print("  [device] no CUDA, merging on CPU (slower but works)")
        return "cpu"
    free, total = torch.cuda.mem_get_info()
    print("  [device] GPU %.1f GB free of %.1f GB" % (free / 2**30, total / 2**30))
    if free >= 18 * 2**30:
        return "cuda"
    print("  [device] less than 18 GB free, falling back to CPU")
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model directory")
    ap.add_argument("--adapter", required=True, help="LoRA adapter directory (with adapter_config.json)")
    ap.add_argument("--out", required=True, help="output directory (emptied first)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max_shard", default="5GB", help="maximum size per safetensors shard")
    args = ap.parse_args()

    base_dir = os.path.abspath(args.base)
    adapter_dir = os.path.abspath(args.adapter)
    out_dir = os.path.abspath(args.out)

    # ---- pre-flight checks ----
    if not os.path.isfile(os.path.join(base_dir, "config.json")):
        sys.exit("!! wrong base directory (no config.json): %s" % base_dir)
    if not os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
        sys.exit("!! wrong adapter directory (no adapter_config.json): %s" % adapter_dir)
    if os.path.abspath(adapter_dir) == os.path.abspath(out_dir) or out_dir in adapter_dir:
        sys.exit("!! the output directory must not be the adapter or its parent; that would delete the training output: %s" % out_dir)

    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    print("=" * 70)
    print("base    :", base_dir)
    print("adapter:", adapter_dir)
    print("output  :", out_dir)
    print("dtype :", args.dtype)
    print("=" * 70)

    t0 = time.time()
    print("[1/5] loading the base model ...")
    device = pick_device(args.device)
    model = load_base(base_dir, dt, device)
    nparam = sum(p.numel() for p in model.parameters())
    print("      parameters %.2f B" % (nparam / 1e9))

    print("[2/5] attaching the LoRA adapter ...")
    try:
        from peft import PeftModel
    except ImportError:
        sys.exit("!! peft is not installed; run pip install peft")
    model = PeftModel.from_pretrained(model, adapter_dir)
    n_train = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    print("      LoRA parameters %.2f M" % (n_train / 1e6))

    print("[3/5] merging ...")
    model = model.merge_and_unload()
    if hasattr(model, "config"):
        model.config.use_cache = True

    print("[4/5] saving to %s ..." % out_dir)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size=args.max_shard)

    print("[5/5] saving the tokenizer ...")
    tok_src = base_dir
    # If the adapter ships tokenizer_config / chat_template, training changed them; prefer those
    if os.path.isfile(os.path.join(adapter_dir, "tokenizer_config.json")):
        tok_src = adapter_dir
        for name in ("tokenizer.json", "special_tokens_map.json", "tokenizer_config.json",
                     "chat_template.jinja"):
            src = os.path.join(adapter_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out_dir, name))
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
    tokenizer.save_pretrained(out_dir)

    # generation_config drives vLLM's default sampling; without it vLLM uses its own defaults
    gen = os.path.join(base_dir, "generation_config.json")
    if os.path.isfile(gen) and not os.path.isfile(os.path.join(out_dir, "generation_config.json")):
        shutil.copy2(gen, os.path.join(out_dir, "generation_config.json"))

    # ---- self-check ----
    print("-" * 70)
    have_cfg = os.path.isfile(os.path.join(out_dir, "config.json"))
    shards = [f for f in os.listdir(out_dir) if f.endswith(".safetensors")]
    size = dir_size(out_dir)
    print("config.json   :", "OK" if have_cfg else "MISSING")
    print("safetensors   : %d shards" % len(shards))
    print("total size    : %s" % human(size))
    print("elapsed       : %.1f s" % (time.time() - t0))

    ok = have_cfg and shards and size / 2**30 >= MIN_EXPECT_GB
    if not ok:
        print("\n!! self-check failed: the output is too small or incomplete, do not run inference on it")
        sys.exit(2)

    print("\ndone. next:")
    print("  bash 06_run_eval.sh model=%s test=sci209" % out_dir)
    print("  bash 06_run_eval.sh model=%s test=test4800" % out_dir)


if __name__ == "__main__":
    main()
