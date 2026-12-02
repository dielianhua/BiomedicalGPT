#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the published v1 `_fix` data files.

Background (reviewer point R1-1)
--------------------------------
The old `v1_DS_10k.json` / `v1_DS_20k.json` had 739 / 4,857 records whose
`mean_diff` was NaN, plus 7,503 records carrying a 0.0 placeholder (never actually
scored). The selection script put NaN into the sort key: Timsort does not raise on
NaN but returns an unsorted sequence, so `[-K:]` missed the real maxima -- exactly
the reviewer's observation that "BC5CDR 5.3519 is excluded while 0.0292 is kept".

What this script does
---------------------
1. **Backfill**: records marked as unscored in 10K/20K get their score from the full
   pool (27,673) when it exists there. They were always in the pool and always
   scored; the exported subset copy simply dropped the value.
2. **Fill the rest**: a record with no score even after backfilling gets
   `mean_diff = 0.0` and `score_status = unavailable`, so NaN, null and missing keys
   all disappear. Downstream code that sorts by score must filter on `score_status`.
3. **Separate the truncation zeros**: a record whose `mean_diff` is exactly 0.0 is
   marked `outside_window`, not measured. The scorer truncates prompt+answer at 512
   tokens, so for long records (long abstracts, multi-entity BIO strings) the standard
   answer falls outside the window, the answer span is empty, and upstream left a 0.
   That is 1,851 records (8.8 % of the scored ones), and the zero rate rises
   monotonically with length (0.0 % below 500 characters, 84.2 % above 3,000), so a
   0.0 means "outside the window, score undefined", never "easiest sample".
   `mean_diff` keeps the 0.0 to preserve an all-numeric schema; `score_status`
   carries the meaning.
4. **One schema**: 9 fields, identical across the pool, in the order of Table 3.

The three values of `score_status`
---------------------------------
| value | meaning | `mean_diff` |
|---|---|---|
| `measured` | a real score, usable for ranking and statistics | > 0.0 |
| `outside_window` | answer falls outside the 512-token scoring window, undefined | 0.0 (placeholder) |
| `unavailable` | never scored (kept in full by the per-source quota) | 0.0 (placeholder) |

Usage
-----
    python 11_make_release_fix.py                 # backfill, then 0.0 for the rest
    python 11_make_release_fix.py --no-backfill   # clear NaNs only
"""

import argparse
import json
import math
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data", "train"))

FIELDS = ["instruction", "input", "output", "original_file",
          "task", "split", "mean_diff", "source_url", "score_status"]

POOL = "v1_DS_27k.json"
JOBS = [
    ("v1_DS_10k_audited.json", "v1_DS_10k_fix.json"),
    ("v1_DS_20k_audited.json", "v1_DS_20k_fix.json"),
    ("v1_DS_27k.json",         "v1_DS_27k_fix.json"),
]


def clean_value(v):
    """Return (value or None, whether it was really measured)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None, False
    return float(v), True


def key(r):
    return (r["original_file"], r["input"], r["output"])


def load_pool_index(path, backfill):
    """Pool key -> score. When a record appears more than once, prefer the scored one."""
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    idx, dup = {}, 0
    for r in rows:
        v, ok = clean_value(r.get("mean_diff"))
        if not ok:
            continue
        k = key(r)
        if k in idx:
            dup += 1
            continue
        idx[k] = v
    return idx, len(rows), dup


def build(src_path, dst_path, pool_idx, fill_zero):
    with open(src_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    out = []
    n_meas = n_fill = n_zero = n_missing = n_outside = 0
    for r in rows:
        v, ok = clean_value(r.get("mean_diff"))

        if not ok and pool_idx is not None:
            k = key(r)
            if k in pool_idx:
                v, ok = pool_idx[k], True
                n_fill += 1

        if ok:
            if v == 0.0:
                # a truncation zero from outside the 512-token window: keep the value,
                # the status carries the meaning
                status = "outside_window"
                n_outside += 1
            else:
                status = "measured"
                n_meas += 1
        else:
            n_missing += 1
            if fill_zero:
                v, status = 0.0, "unavailable"
                n_zero += 1
            else:
                v, status = None, "unavailable"

        rec = {k2: r.get(k2) for k2 in FIELDS[:-1]}
        rec["mean_diff"] = v
        rec["score_status"] = status
        out.append(rec)

    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    comp = Counter(
        x["original_file"].replace("_train.json", "").replace(".json", "")
        for x in out)
    return dict(n=len(out), measured=n_meas, backfilled=n_fill,
                zero=n_zero, missing=n_missing, outside=n_outside, comp=comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DATA)
    ap.add_argument("--no-backfill", action="store_true")
    ap.add_argument("--keep-null", action="store_true",
                    help="write null instead of 0.0 for unscored records (default: 0.0)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    missing = [s for s, _ in JOBS if not os.path.exists(os.path.join(DATA, s))]
    if missing:
        print("This script turns the upstream intermediates into the published *_fix files and needs:")
        for s in missing:
            print("  missing %s" % os.path.join(DATA, s))
        print("\nThese upstream files are intermediates of the development repository and are"
              "\nnot part of the dataset release. The *_fix files shipped in the package are"
              "\nthe final result; you do not need to regenerate this script's output.")
        raise SystemExit(1)

    pool_idx = None
    if not args.no_backfill:
        pool_idx, n_pool, dup = load_pool_index(os.path.join(DATA, POOL), True)
        print("pool index: %d records, %d with a score (%d duplicate keys)\n" % (n_pool, len(pool_idx), dup))

    for src, dst in JOBS:
        r = build(os.path.join(DATA, src), os.path.join(args.out_dir, dst),
                  pool_idx, fill_zero=not args.keep_null)
        print("== %-24s n=%-6d measured=%-6d outside=%-5d backfilled=%-5d zeroed=%-5d"
              % (dst, r["n"], r["measured"], r["outside"], r["backfilled"], r["zero"]))
        top = sorted(r["comp"].items(), key=lambda z: -z[1])[:6]
        print("   " + ", ".join("%s:%d" % kv for kv in top) + " ...")


if __name__ == "__main__":
    main()
