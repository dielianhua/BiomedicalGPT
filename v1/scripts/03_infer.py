# -*- coding: utf-8 -*-
"""
Generate predictions the way the original evaluation script
(evaluation_medinst32.py, predict()) does:
  messages = [{"role":"user","content": instruction + "\\n" + input}]   # chat API, not an alpaca template
  max_tokens=1024, temperature=0

Usage (from the v1 directory, with a vLLM server already running):
  python scripts/03_infer.py --test-json data/test/v1_test_4800_fix.json \
      --out results/my_model/test4800/preds.json --model v2 \
      --base_url http://localhost:8000/v1 --key EMPTY
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def build_messages(x, use_history):
    """Build messages the way the paper evaluates.

    The `history` field of v1_test_4800_fix.json holds two in-context examples per
    task: [[q1, a1], [q2, a2]]. Feeding only instruction+input (0-shot) systematically
    underestimates models -- around 30 points for a zero-shot model in our runs.
    """
    cur = (x.get("instruction") or "") + "\n" + (x.get("input") or "")
    if not use_history:
        return [{"role": "user", "content": cur}]
    msgs = []
    for pair in (x.get("history") or []):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        msgs.append({"role": "user", "content": str(pair[0])})
        msgs.append({"role": "assistant", "content": str(pair[1])})
    msgs.append({"role": "user", "content": cur})
    return msgs


def call(base_url, key, model, messages, max_tokens, timeout):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="v2")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--key", default="EMPTY")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--use-history", action="store_true",
                    help="use the test set's history field as 2-shot in-context examples (the paper protocol)")
    args = ap.parse_args()

    rows = json.load(open(args.test_json, encoding="utf-8"))
    msgs = [build_messages(x, args.use_history) for x in rows]
    n_shot = len(msgs[0]) // 2 if args.use_history else 0
    print("%d test items (%s)" % (len(rows), os.path.basename(args.test_json)))
    if args.use_history:
        print("prompt: %d-shot in-context (history field) + instruction/input" % n_shot)
    else:
        print("prompt: instruction + '\\n' + input (0-shot)")
    n_hist = sum(1 for x in rows if x.get("history"))
    print("  items carrying history: %d / %d" % (n_hist, len(rows)))

    out = [None] * len(rows)
    fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(call, args.base_url, args.key, args.model, m,
                          args.max_tokens, args.timeout): i
                for i, m in enumerate(msgs)}
        for k, fu in enumerate(as_completed(futs), 1):
            i = futs[fu]
            try:
                out[i] = fu.result()
            except Exception:
                out[i] = ""
                fail += 1
            if k % 200 == 0 or k == len(rows):
                print("  %d/%d  failed %d  elapsed %.0fs" % (k, len(rows), fail, time.time() - t0),
                      flush=True)

    res = []
    for x, p in zip(rows, out):
                # two shapes of test file: one with a source field, one with only original_file
        src = x.get("source") or re.sub(
            r"_(train|test|dev)\.json$", "", str(x.get("original_file") or ""))
        res.append({
            "source": src,
            "task": x.get("task"),
            "template_id": x.get("template_id"),
            "instruction_style": x.get("instruction_style"),
            "instruction": x.get("instruction"),
            "input": x.get("input"),
            "prediction": p,
            "gold": x.get("output"),
            "gold_legacy": x.get("output_legacy") or x.get("output"),
        })
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("done: %d items, %d failed requests -> %s" % (len(res), fail, args.out))


if __name__ == "__main__":
    main()
