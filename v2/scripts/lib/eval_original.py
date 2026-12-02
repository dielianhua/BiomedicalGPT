# -*- coding: utf-8 -*-
"""
Score a predictions file with the original evaluation code.

It imports original_metrics.py (the scoring primitives of the project's
evaluation_medinst32.py) and reuses its
post_entity / entity_level_f1 / label_level_f1 / word_level_f1 / exact_match_score / post_bio，
task -> metric mapping, following its cls / em / bio / entity lists.

Usage:
  python eval_with_orig.py --input out/mix3_v4full/preds.json --out out/mix3_v4full/metrics.json
"""

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import original_metrics as O  # noqa: E402


def metric_of(src):
    if src in O.bio:
        return "bio"
    if src in O.cls:
        return "cls"
    if src in O.em:
        return "em"
    return "entity"


TOKTAG = re.compile(r"(\S+)\s*\[(B|I|O)\]")


def parse_toktag(s):
    """Split 'word [B] word [O]' into (tokens, tags), matching O.post_bio's tag set."""
    toks, tags = [], []
    for m in TOKTAG.finditer(s or ""):
        toks.append(m.group(1))
        tags.append("[%s]" % m.group(2))
    return toks, tags


def align_bio_tags(gold, pred):
    """Align by word before comparing tags.

    The original script truncates by length, so if the model drops the first words
    every following tag is shifted. Here the prediction's start is located in the gold
    word sequence and the tags are moved to that offset; words missing from the head
    keep '[N]' (not scored, and no free '[O]' credit).
    """
    gt, gtg = parse_toktag(gold)
    pt, ptg = parse_toktag(pred)
    if not gt:
        return gtg, []
    k = None
    for i in range(min(len(gt), 15)):
        if pt and gt[i:i + 3] == pt[:3]:
            k = i
            break
    if k is None:                          # no match: fall back to the original behaviour
        q = (ptg[:len(gt)] + ["[N]"] * len(gt))[:len(gt)]
        return gtg, q
    q = ["[N]"] * len(gt)
    for j, t in enumerate(ptg):
        if k + j < len(gt):
            q[k + j] = t
    return gtg, q


def extract_unique_label(pred, cands):
    """Return the candidate label that appears **exactly once**, else None (no guessing).

    cls tasks are whole-string label-F1, so a model answering "This utterance is from a
    doctor." scores 0 despite being right; this adds the answer-extraction step, the same
    rule as 04_eval.py in the v1 pipeline.
    """
    low = (pred or "").lower()
    hit = []
    for c in cands:
        if not c:
            continue
        if re.search(r"(?<![0-9a-z_])%s(?![0-9a-z_])" % re.escape(c), low):
            hit.append(c)
    return hit[0] if len(hit) == 1 else None


_LEAD = re.compile(
    r"^(?:(?:the|my|final|correct)\s+)*(?:answer|option|choice)"
    r"(?:\s+(?:is|would\s+be|should\s+be))?\s*"
)
_LEAD_STRIP = "\u2191\u2193\u2190\u2192\u2022\u00b7\u2013\u2014*_ "


def leading_answer_match(gold, pred):
    """Count the gold answer as correct when it opens the response (answer first, then why).

    No substring containment: a distractor mentioned in the explanation would count as
    correct (see 04_eval.py in the v1 pipeline).
    """
    g = O.normalize_answer(gold or "")
    if not g:
        return False
    q = O.normalize_answer(pred or "")
    if q == g:
        return True
    q2 = _LEAD.sub("", q).lstrip(_LEAD_STRIP)
    for cand in (q, q2):
        if cand == g:
            return True
        if cand.startswith(g):
            rest = cand[len(g):]
            if rest == "" or not (rest[0].isalnum() or rest[0] == "_"):
                return True
    return False


def score_rows(rows, bio_align="word", answer_extract="unique"):
    """Score (source, prediction, gold_legacy) records and return a per_source dict."""
    by = collections.defaultdict(list)
    for x in rows:
        by[x["source"]].append(x)

    per = {}
    for src, items in sorted(by.items()):
        k = metric_of(src)
        preds = [x.get("prediction") or "" for x in items]
        golds = [x.get("gold_legacy") or "" for x in items]
        n_ext = None

        if k == "bio":
            ts, ps = [], []
            for g, p in zip(golds, preds):
                if bio_align == "word":
                    t, q = align_bio_tags(g, p)
                else:                      # naive: the original script's blind truncation by length
                    t, q = O.post_bio(g, p)
                    if len(t) > len(q):
                        q = q + ["[N]"] * (len(t) - len(q))
                    q = q[:len(t)]
                ts.extend(t)
                ps.extend(q)
            val = O.label_level_f1(ts, ps)
        elif k == "cls":
            ts = [O.normalize_answer(g) for g in golds]
            ps = [O.normalize_answer(p) for p in preds]
            n_ext = 0
            if answer_extract == "unique":
                # candidates are the split's gold label set -- the task label inventory, not a leak
                cands = sorted(set(t for t in ts if t))
                new_ps = []
                for raw, np_ in zip(preds, ps):
                    lab = extract_unique_label(raw, cands)
                    if lab is not None:
                        new_ps.append(lab)
                        n_ext += 1
                    else:
                        new_ps.append(np_)
                ps = new_ps
            val = O.label_level_f1(ts, ps)
        elif k == "em":
            if answer_extract == "off":
                val = 100 * sum(O.exact_match_score(p, g) for g, p in zip(golds, preds)) / len(preds)
            else:
                ok = [leading_answer_match(g, p) for g, p in zip(golds, preds)]
                val = 100 * sum(1 for x in ok if x) / len(ok)
        else:
            sc = []
            for g, p in zip(golds, preds):
                t, q = O.post_entity(g, p)
                if not t and not q:
                    sc.append(100.0 * O.exact_match_score(p, g))
                else:
                    sc.append(O.entity_level_f1(t, q))
            val = sum(sc) / len(sc)

        per[src] = {"f1": round(val, 2), "n": len(items), "metric": k}
        if n_ext is not None:
            per[src]["extracted"] = n_ext       # cls: items rewritten by answer extraction
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bio-align", choices=["word", "naive"], default="word",
                    help="BIO tag alignment: word = align by word (default), naive = the original blind truncation")
    ap.add_argument("--answer-extract", choices=["unique", "off"], default="unique",
                    help="unique = lenient (default, same as the main table): cls unique-label "
                         "extraction + em leading-answer match; off = the old strict "
                         "whole-string rule, for reproducing historical numbers only")
    args = ap.parse_args()

    rows = json.load(open(args.input, encoding="utf-8"))
    per = score_rows(rows, args.bio_align, args.answer_extract)

    macro = sum(v["f1"] for v in per.values()) / max(1, len(per))
    out = {"macro": round(macro, 2), "n_tasks": len(per),
           "metric_mode": "lenient" if args.answer_extract != "off" else "strict",
           "per_source": per}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("macro %.2f over %d tasks -> %s" % (out["macro"], len(per), args.out))


if __name__ == "__main__":
    main()
