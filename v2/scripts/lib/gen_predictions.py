# -*- coding: utf-8 -*-
"""v2 dataset: generate predictions on the unseen-template test set through the vLLM
OpenAI API.

Key point: training used the LLaMA-Factory style alpaca template (the
prompt_no_options entry of templates/alpaca.json, which **always includes a ### Input:
section**). So here we must:
  1. build the prompt from the same template file (never hard-code it, to avoid drift)
  2. call /v1/completions (raw text continuation), not /v1/chat/completions -- the model
     saw bare text during training, and applying a chat template shifts the distribution

Usage:
  python gen_predictions.py --test-json data/test/v2_test_mixed9_4800_fix.json \
      --out predictions/p3_v2fix/preds.json --model v2 --base_url http://localhost:8000/v1
  python gen_predictions.py --test-json ... --dry-run      # print the first 2 prompts only
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))


def find_template():
    """Locate the alpaca.json that training used.

    **It must be the same file training read**, otherwise the prompt prefix drifts and
    the predictions are no longer comparable.
    Priority: $TEMPLATE_JSON > $REPO/templates (the training workspace built by
    prepare_workspace)
            > code_v2/work/templates > scripts/templates > scripts/train/templates
    """
    cands = []
    if os.environ.get("TEMPLATE_JSON"):
        cands.append(os.environ["TEMPLATE_JSON"])
    if os.environ.get("REPO"):
        cands.append(os.path.join(os.environ["REPO"], "templates", "alpaca.json"))
    cands += [
        os.path.join(HERE, "..", "..", "work", "templates", "alpaca.json"),
        os.path.join(HERE, "..", "templates", "alpaca.json"),
        os.path.join(HERE, "..", "train", "templates", "alpaca.json"),
    ]
    for c in cands:
        if os.path.exists(c):
            return os.path.abspath(c)
    raise SystemExit(
        "alpaca template not found, tried://n  " + "\n  ".join(os.path.abspath(c) for c in cands)
        + "\nrun run_v2_retrain.sh prep in code_v2 to build the training workspace first.")


def load_template(path):
    if not os.path.exists(path):
        raise SystemExit("template file not found: %s" % os.path.abspath(path))
    t = json.load(open(path, encoding="utf-8"))
    return t["prompt_no_options"], t.get("response_split", "### Response:")


def build_prompt(tpl, instruction, inp):
    # identical to the no_options branch of Prompter.generate_prompt
    return tpl.format(instruction=instruction, input=inp or "")


def list_models(base_url, key):
    """List the model names the server exposes. A mismatch only yields a 404 from vLLM."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": "Bearer %s" % key})
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.loads(r.read().decode("utf-8"))
    return [m.get("id") for m in payload.get("data", [])]


def call(base_url, key, model, prompt, max_tokens, timeout, stop):
    """Standard-library urllib only, so a missing requests package cannot break it."""
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0.0, "top_p": 1.0, "stop": stop}).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions", data=body,
        headers={"Authorization": "Bearer %s" % key,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    ch = payload["choices"][0]
    # finish_reason == "length" means max_tokens was hit. For long-list tasks (EE / RE)
    # the truncated JSON does not close, only the first object can be recovered, and the
    # record is scored as one entity.
    return ch.get("text") or "", ch.get("finish_reason") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--key", default="EMPTY")
    ap.add_argument("--model", required=False, default="")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (debugging)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tpl_path = find_template()
    print("prompt template: %s" % tpl_path)
    tpl, resp_split = load_template(tpl_path)
    items = json.load(open(args.test_json, encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    print("%d test items (%s)" % (len(items), os.path.basename(args.test_json)))

    prompts = [build_prompt(tpl, it["instruction"], it.get("input")) for it in items]

    if args.dry_run:
        for i in range(min(2, len(prompts))):
            print("\n----- PROMPT %d -----\n%s" % (i, prompts[i][:900]))
            print("----- GOLD -----\n%s" % str(items[i]["output"])[:200])
        raise SystemExit(0)

    if not args.model:
        raise SystemExit("--model is required unless --dry-run is used")

    # Pre-check that the server really exposes this model name; a mismatch only returns
    # 404, which used to be discovered after thousands of requests had already gone out.
    try:
        avail = list_models(args.base_url, args.key)
    except Exception as e:
        raise SystemExit("cannot reach %s/models: %r" % (args.base_url, e))
    print("models available on the server: %s" % avail)
    if args.model not in avail:
        raise SystemExit(
            "the requested model name %r is not in the server list.\n"
            "  either start the server with --served-model-name or pass one of the names above." % args.model)

    stop = ["\n\n###", resp_split]
    preds = [None] * len(items)
    reasons = [""] * len(items)
    fails = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(call, args.base_url, args.key, args.model, p,
                          args.max_tokens, args.timeout, stop): i
                for i, p in enumerate(prompts)}
        for n, fu in enumerate(as_completed(futs), 1):
            i = futs[fu]
            try:
                txt, why = fu.result()
                preds[i] = txt
                reasons[i] = why
            except Exception as e:
                preds[i] = ""
                fails += 1
                if fails <= 3:
                    print("  item %d failed: %r" % (i, e))
            if n % 200 == 0:
                print("  %d/%d" % (n, len(items)))

    # Every request failing is a configuration problem (model name, port, max_len); stop
    # instead of writing junk
    if fails == len(items) and len(items) > 0:
        raise SystemExit("all %d requests failed, nothing written. Check the server log." % fails)

    # Truncation must be reported explicitly: truncated JSON does not close, the list
    # cannot be recovered downstream, the record is scored as one entity, recall
    # collapses -- and nothing raises.
    per_src = {}
    for it, why in zip(items, reasons):
        s = it.get("source") or "?"
        a = per_src.setdefault(s, [0, 0])
        a[1] += 1
        if why == "length":
            a[0] += 1
    n_trunc = sum(v[0] for v in per_src.values())
    if n_trunc:
        print("\n!! %d/%d hit max_tokens=%d and were truncated (finish_reason=length):"
              % (n_trunc, len(items), args.max_tokens))
        for s, (k, t) in sorted(per_src.items(), key=lambda x: -x[1][0]):
            if k:
                print("   %-22s %3d/%3d = %3.0f%%" % (s, k, t, 100.0 * k / t))
        print("   the output does not close; scoring cuts back to the last complete entry and"
              " closes the brackets (the record is not dropped) but the list stays short."
              " Repetition loops in EE / RE are model behaviour that more --max-tokens may"
              " not stop; use the per-source share to tell a long list from a loop.")
    else:
        print("\nno truncation (no finish_reason=length).")

    rows = []
    for it, p, why in zip(items, preds, reasons):
        rows.append({
            "source": it.get("source"),
            "task": it.get("task"),
            "template_id": it.get("template_id"),
            "prediction": p,
            "finish_reason": why,
            "gold": it["output"],
            "gold_legacy": it.get("output_legacy", ""),
            "input": it.get("input", ""),
        })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print("\ndone: %d items, %d failed requests -> %s" % (len(rows), fails, args.out))
    if fails:
        print("(failed items were set to an empty string and will count as JSON parse failures; check whether the server is overloaded)")


if __name__ == "__main__":
    main()
