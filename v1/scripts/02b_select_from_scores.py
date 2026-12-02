#!/usr/bin/env python3
"""Rebuild a subset from an external score table (no GPU, no torch, no .pt file).

Use it when scores_all.pt is unavailable, or when you want to check what the
subset *should* be given a set of scores. It applies the same quota rule as
02_select_subset.py:

    threshold_small = N/10   (sources smaller than this are kept in full)
    floor           = N/20   (minimum for every other source)
    top up when short of N, trim when over N, and never trim below the floor

How it differs from 02_select_subset.py (and why this is the safer path):

  1. Scores are read, not re-derived from token_loss -- no re-tokenisation and no
     re-slicing, so a change in --prompt / --max_length / record order cannot
     produce an empty span.
  2. Records are aligned by uid; a mismatch raises instead of silently attaching a
     score to the wrong record.
  3. Non-finite scores never enter the sort key. sorted() does not raise on NaN but
     returns an unsorted sequence, and [-k:] then degenerates into "take the tail of
     the source block".
  4. Unscored records get null plus a score_status, never a 0.0 placeholder.
  5. Output is written with allow_nan=False, so invalid JSON cannot be produced.

Usage (from the v1 directory):
    python scripts/02b_select_from_scores.py \\
        --pool   data/train/v1_DS_27k_fix.json \\
        --scores data/scores_table_fix.json \\
        --n 10000 \\
        --out    data/train/v1_DS_10k_fix.json \\
        --compare data/train/v1_DS_10k_fix.json     # optional, read-only check
"""

import argparse
import collections
import hashlib
import json
import math
import os


def uid(rec):
    blob = "\x1f".join([rec.get("original_file", ""), rec.get("instruction", ""),
                        rec.get("input", ""), rec.get("output", "")])
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def make_uids(pool):
    """The pool contains records with identical content (62 of them in this project),
    so a pure content hash collides. Append an occurrence index to keep the
    alignment 1:1."""
    seen = collections.Counter()
    out = []
    for r in pool:
        h = uid(r)
        k = seen[h]
        seen[h] += 1
        out.append(f"{h}#{k}")
    return out


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--scores", required=True, help='[{"uid":..,"score":..}] or {uid: score}')
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None, help="compare against a published file (read-only)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting an existing output file")
    args = ap.parse_args()

    pool = json.load(open(args.pool, encoding="utf-8"))
    raw = json.load(open(args.scores, encoding="utf-8"))
    if isinstance(raw, dict):
        table, status_map = raw, {}
    else:
        table = {r["uid"]: r.get("score") for r in raw}
        # If the score table carries score_status, inherit it verbatim: a 0.0 may be
        # an outside_window or unavailable placeholder, not a measured score.
        status_map = {r["uid"]: r["score_status"] for r in raw if r.get("score_status")}

    uids = make_uids(pool)
    missing = [u for u in uids if u not in table]
    if missing:
        raise SystemExit(f"{len(missing)} records are missing from the score table; "
                         f"refusing to guess the alignment")

    pool_counts = collections.Counter(r["original_file"] for r in pool)
    small_n = args.n / 10
    floor = int(args.n / 20)
    small = {s for s, c in pool_counts.items() if c < small_n}
    large = {s for s in pool_counts if s not in small}

    ranked = collections.defaultdict(list)
    nonfinite = collections.Counter()
    for i, r in enumerate(pool):
        s = table[uids[i]]
        if finite(s):
            ranked[r["original_file"]].append((float(s), i))
        else:
            nonfinite[r["original_file"]] += 1
    for s in ranked:
        ranked[s].sort(key=lambda t: (-t[0], t[1]))   # descending: keep the highest losses

    picked = []
    for i, r in enumerate(pool):
        if r["original_file"] in small:
            picked.append(i)                          # small sources kept in full

    for s in sorted(large):
        picked.extend(i for _, i in ranked[s][:floor])

    need = args.n - len(picked)
    if need > 0:
        rest = []
        for s in sorted(large):
            rest.extend(ranked[s][floor:])
        rest.sort(key=lambda t: (-t[0], t[1]))
        picked.extend(i for _, i in rest[:need])
    elif need < 0:
        excess = -need
        while excess > 0:
            cnt = collections.Counter(pool[i]["original_file"] for i in picked)
            donors = [s for s in large if cnt[s] > floor]
            if not donors:
                break
            d = max(donors, key=lambda s: cnt[s])
            victims = sorted((i for i in picked if pool[i]["original_file"] == d),
                             key=lambda i: (table[uids[i]], i))[:min(excess, cnt[d] - floor)]
            vs = set(victims)
            picked = [i for i in picked if i not in vs]
            excess -= len(victims)

    if len(picked) != args.n:
        print(f"!! note: final size {len(picked)} != target {args.n} (not enough candidates)")

    picked.sort()
    out = []
    for i in picked:
        r = pool[i]
        s = table[uids[i]]
        item = dict(r)
        item["uid"] = uids[i]
        item["mean_diff"] = float(s) if finite(s) else None
        st = status_map.get(uids[i])
        if st is None:
            st = "measured" if finite(s) else ("not_scored" if r["original_file"] in small else "non_finite")
        item["score_status"] = st
        out.append(item)

    print(f"subset size: {len(out)} / target {args.n}")
    print(f"{len(small)} small sources kept in full, floor for large sources = {floor}")
    print("per source:")
    for s, c in sorted(collections.Counter(r["original_file"] for r in out).items()):
        print(f"  {s:<30} {c:>6}   (pool {pool_counts[s]})")
    nf = sum(nonfinite.values())
    if nf:
        print(f"non-finite scores (excluded from ranking): {nf}")

    if args.compare:
        old = json.load(open(args.compare, encoding="utf-8"))

        def _ck(r):
            return (r.get("original_file", ""), r.get("instruction", ""),
                    r.get("input", ""), r.get("output", ""))

        # Compare as a multiset of content, not by uid: uids are numbered per file,
        # and the pool holds 62 records with identical content, so the subset indexes
        # differ from the pool's and a uid comparison would report phantom differences.
        ca = collections.Counter(_ck(r) for r in old)
        cb = collections.Counter(_ck(r) for r in out)
        inter = sum((ca & cb).values())
        only_a = sum((ca - cb).values())
        only_b = sum((cb - ca).values())
        print(f"\nvs {os.path.basename(args.compare)}: {inter} shared, "
              f"{only_a} only in the old file, {only_b} only in the new one")
        for r, n in (ca - cb).most_common(5):
            print(f"  only in old: {r[0]} x {n}")
        for r, n in (cb - ca).most_common(5):
            print(f"  only in new: {r[0]} x {n}")
        exact = ca == cb
        print("  verdict: %s" % ("identical record for record" if exact else "differences above"))

    if args.dry_run:
        print("\n[dry run] nothing written")
        return
    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(f"{args.out} already exists: pick another path, add --overwrite, "
                         f"or move the existing file away")
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1, allow_nan=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
