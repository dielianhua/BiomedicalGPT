"""
Score a predictions file with the original evaluation code.

It imports original_metrics.py (the scoring primitives of the project's
evaluation_medinst32.py) and reuses its post_entity / entity_level_f1 /
label_level_f1 / word_level_f1 / exact_match_score / post_bio functions together
with its task -> metric mapping (cls / em / bio / entity lists).

Metric (lenient by default, the one used in the paper)
------------------------------------------------------
16 of the 20 tasks are entity-level P/R/F1, where the length of the predicted text
does not matter. Only 4 require the whole string to match:

  cls : PubMedQA-labeled / SciFact / MedDialog
  em  : MedQA

The original rule required normalize_answer(pred) == normalize_answer(gold), so a
model answering "This utterance is from a doctor." / "Neutral (Evidence is missing)"
/ "yes. The 30-day data ..." scored 0 despite being semantically correct.

The lenient rule (this file's default):
  cls  unique-label extraction -- search the raw prediction for the split's gold
       label set on word boundaries and use the hit only when exactly one label
       matches; 0 or >=2 hits fall back to whole-string equality. It does not guess.
  em   leading-answer match -- the gold answer must open the response (allowing
       lead-ins such as "answer:" / "the answer is" and leading symbols) and be
       followed by a word boundary or end of text. Deliberately no substring
       containment: that would credit distractors mentioned in the explanation
       (MMEDL3 opens with Albinism and mentions the gold label Vitiligo later).

Pass --answer-extract off to reproduce the old strict rule; it is for auditing only.

Usage (from the v1 directory):
  python scripts/04_eval.py --input results/my_model/test4800/preds.json \
                            --out   results/my_model/test4800/metrics.json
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
    every following tag is shifted. Here the prediction's start is located in the
    gold word sequence and the tags are moved to that offset; words missing from the
    head keep '[N]' (not scored, and no free '[O]' credit).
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
    """Return the candidate label that appears **exactly once** in the prediction.

    Background: cls tasks are scored with sklearn's f1_score(labels=gold set, macro),
    which is whole-string equality in disguise. A model answering "This utterance is
    from a patient." (right meaning, wrong format) scores 0. This function adds the
    answer-extraction step that SQuAD-style QA evaluation takes for granted.

    Conservative: when two candidate labels appear ("from a doctor, not a patient")
    it returns None and the prediction is scored as-is, i.e. wrong, so no points come
    from guessing.
    """
    low = (pred or "").lower()
    hit = []
    for c in cands:
        if not c:
            continue
        if re.search(r"(?<![0-9a-z_])%s(?![0-9a-z_])" % re.escape(c), low):
            hit.append(c)
    return hit[0] if len(hit) == 1 else None


# lead-in prefix for em tasks (MedQA); after normalisation only letters and spaces remain
_LEAD = re.compile(
    r"^(?:(?:the|my|final|correct)\s+)*(?:answer|option|choice)"
    r"(?:\s+(?:is|would\s+be|should\s+be))?\s*"
)
_LEAD_STRIP = "\u2191\u2193\u2190\u2192\u2022\u00b7\u2013\u2014*_ "


def leading_answer_match(gold, pred):
    """Count the gold answer as correct when it opens the response.

    Models often answer first and justify afterwards; this accepts that habit.
    Deliberately no substring containment (`gold in pred`): MMEDL3 opens with
    Albinism and mentions the gold label Vitiligo in the explanation, and containment
    inflates MedQA from 0.24 to 76.59. Leading-answer matching gives 49.25, which
    matches its actual level.

    The gold answer must be followed by a word boundary or the end of the text, so
    gold="X" does not match pred="XIIa".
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bio-align", choices=["word", "naive"], default="word",
                    help="BIO tag alignment: word = align by word (default), naive = the original blind truncation")
    ap.add_argument("--answer-extract", choices=["unique", "off"], default="unique",
                    help="unique = lenient (default, used in the paper): cls unique-label "
                         "extraction + em leading-answer match; off = the old strict rule "
                         "(whole-string equality), for reproducing historical numbers only")
    args = ap.parse_args()

    rows = json.load(open(args.input, encoding="utf-8"))
    by = collections.defaultdict(list)
    for x in rows:
        by[x["source"]].append(x)

    per = {}
    for src, items in sorted(by.items()):
        k = metric_of(src)
        preds = [x.get("prediction") or "" for x in items]
        golds = [x.get("gold_legacy") or "" for x in items]
        n_ext = None
        n_relaxed = None

        if k == "bio":
            ts, ps = [], []
            for g, p in zip(golds, preds):
                if args.bio_align == "word":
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
            if args.answer_extract == "unique":
                # Candidates are the split's gold label set -- the task label inventory, not a leak
                cands = sorted(set(t for t in ts if t))
                new_ps = []
                for raw, norm in zip(preds, ps):
                    lab = extract_unique_label(raw, cands)
                    if lab is not None:
                        new_ps.append(lab)
                        n_ext += 1
                    else:
                        new_ps.append(norm)
                ps = new_ps
            val = O.label_level_f1(ts, ps)
        elif k == "em":
            if args.answer_extract == "off":
                val = 100 * sum(O.exact_match_score(p, g) for g, p in zip(golds, preds)) / len(preds)
            else:
                ok = [leading_answer_match(g, p) for g, p in zip(golds, preds)]
                val = 100 * sum(1 for x in ok if x) / len(ok)
                # how many items scored via leading-answer match rather than whole-string equality
                n_relaxed = sum(1 for x, g, p in zip(ok, golds, preds)
                                if x and not O.exact_match_score(p, g))
        else:
            sc = []
            for g, p in zip(golds, preds):
                t, q = O.post_entity(g, p)
                if not t and not q:
                    sc.append(100.0 * O.exact_match_score(p, g))
                else:
                    sc.append(O.entity_level_f1(t, q))
            val = sum(sc) / len(sc)

        entry = {"f1": round(val, 2), "n": len(items), "metric": k}
        if n_ext is not None:
            entry["extracted"] = n_ext        # cls: items rewritten by answer extraction
        if n_relaxed is not None:
            entry["relaxed"] = n_relaxed      # em: items scored by leading-answer, not equality
        per[src] = entry

    macro = sum(v["f1"] for v in per.values()) / max(1, len(per))
    out = {"macro": round(macro, 2), "n_tasks": len(per),
           "metric_mode": "lenient" if args.answer_extract != "off" else "strict",
           "per_source": per}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("macro %.2f over %d tasks -> %s" % (out["macro"], len(per), args.out))


if __name__ == "__main__":
    main()
