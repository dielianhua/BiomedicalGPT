# -*- coding: utf-8 -*-
"""
Convert predictions in schema v2.0 (typed JSON) back to the paper's original string
format so that eval_original.py can score them.

Why this is needed:
  eval_typed.py computes micro P/R/F1 inside the schema (entities / relations /
  mentions / label / answer), while Table 6 and the sweep experiments use the
  original_metrics.py family:
    bio    -> word-level BIO tag macro-F1
    cls    -> macro-F1 over the normalised label
    em     → exact match
    entity -> set-level F1 over bracketed entities
  The two are not numerically comparable (the same predictions can differ by 5-10
  points). This script restores typed predictions to the original strings so they can
  be fed to eval_original.py and match the published numbers.

Self-check:
  It first runs the typed *gold* answers through the same converter and compares them
  record by record against the gold_legacy already in the data, printing the match rate
  per source; any source below 100 % is flagged in the report.

Usage:
  python convert_typed_to_legacy.py --input out/v2_full_plain_json1024/preds.json \
      --out out/legacy_from_typed/exp6/preds_legacy.json
"""

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "code", "src")))

from eval_typed import extract_json  # noqa: E402  reuse the same JSON extraction


# --------------------------------------------------------------------------- #
# typed → legacy
# --------------------------------------------------------------------------- #
def bio_tags(tokens, entities):
    """Restore a list of entity strings to a word-level BIO string: 'VHL [O] ... RCC [B] ...'.

    Entities are located greedily in the token stream in list order; an entity that
    cannot be found is skipped, matching the original constructor, where the gold tags
    only mark positions that actually occur.
    """
    tags = ["[O]"] * len(tokens)
    pos = 0
    for ent in entities:
        parts = str(ent).split()
        if not parts:
            continue
        k = len(parts)
        for i in range(pos, len(tokens) - k + 1):
            if tokens[i:i + k] == parts:
                tags[i] = "[B]"
                for j in range(1, k):
                    tags[i + j] = "[I]"
                pos = i + k
                break
    return " ".join("%s %s" % (t, g) for t, g in zip(tokens, tags))


def to_legacy(rec, fmt, tokens=None):
    """Typed record -> original-format string. Returns "" when rec is None (unparsable)."""
    if not isinstance(rec, dict):
        return ""
    if fmt == "mention":
        return " ".join("[%s]" % m for m in (rec.get("mentions") or []))
    if fmt in ("span", "entities"):
        out = []
        for e in rec.get("entities") or []:
            text = e.get("text")
            if text is None:
                continue
            lab = e.get("label")
            out.append("[%s <%s>]" % (text, lab) if lab else "[%s]" % text)
        return " ".join(out)
    if fmt in ("rel", "relations"):
        out = []
        for r in rec.get("relations") or []:
            rel = r.get("relation") or r.get("type") or ""
            out.append("[<%s> <%s> <%s>]" % (r.get("head", ""), rel, r.get("tail", "")))
        return " ".join(out)
    if fmt in ("events", "event"):
        out = []
        for e in rec.get("events") or []:
            args = e.get("arguments")
            if isinstance(args, list) and args:
                parts = [e.get("type", ""), e.get("trigger", "")] + [str(x) for x in args]
            else:
                # minimal-change schema: theme / theme2 / theme3 ... hold the arguments
                parts = [e.get("type", ""), e.get("trigger", "")]
                if e.get("theme"):
                    parts.append(str(e["theme"]))
                k = 2
                while e.get("theme%d" % k):
                    parts.append(str(e["theme%d" % k]))
                    k += 1
            out.append("[" + " ".join("<%s>" % p for p in parts) + "]")
        return " ".join(out)
    if fmt == "label":
        lab = rec.get("label")
        return "" if lab is None else str(lab)
    if fmt in ("text", "answer"):
        return str(rec.get("answer") or "")
    if fmt == "bio":
        ents = [e.get("text") for e in (rec.get("entities") or []) if e.get("text")]
        return bio_tags(tokens or [], ents)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="typed preds.json")
    ap.add_argument("--out", required=True, help="legacy preds.json to write")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    rows = json.load(open(args.input, encoding="utf-8"))

    out_rows = []
    ok = collections.Counter()
    tot = collections.Counter()
    parse_fail = collections.Counter()

    for x in rows:
        src = x.get("source", "?")
        gold = extract_json(x.get("gold")) or {}
        fmt = gold.get("format")
        tokens = (x.get("input") or "").split() if fmt == "bio" else None

        # self-check: typed gold -> legacy text must equal the existing gold_legacy
        if x.get("gold_legacy") is not None:
            tot[src] += 1
            if to_legacy(gold, fmt, tokens) == x["gold_legacy"]:
                ok[src] += 1

        pred = extract_json(x.get("prediction"))
        if pred is None:
            parse_fail[src] += 1

        y = {k: x.get(k) for k in ("source", "task", "template_id") if k in x}
        y["prediction"] = to_legacy(pred, fmt, tokens)
        y["gold_legacy"] = x.get("gold_legacy")
        out_rows.append(y)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out_rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)

    if not args.quiet:
        bad = [(s, ok[s], tot[s]) for s in tot if ok[s] != tot[s]]
        print("converted %d records -> %s" % (len(out_rows), args.out))
        print("self-check (typed gold -> legacy vs existing gold_legacy): %d/%d match" %
              (sum(ok.values()), sum(tot.values())))
        if bad:
            print("  !! sources that do not match:")
            for s, a, b in sorted(bad, key=lambda z: z[1] / z[2]):
                print("    %-22s %d/%d (%.1f%%)" % (s, a, b, 100 * a / b))
        if parse_fail:
            print("  JSON parse failures:", dict(parse_fail))


if __name__ == "__main__":
    main()
