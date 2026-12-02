# -*- coding: utf-8 -*-
"""
v2 dataset: evaluator for the typed schema.

The output format changed from five legacy string formats to v2.0 JSON, so the old
evaluator no longer applies. This one scores inside the schema space, which is
well-defined and comparable across tasks:

  entities  : micro P/R/F1, matching on (normalised text, label); bio tasks have a null
              label, so only the text is compared
  relations : micro P/R/F1, matching on (normalised head, relation, normalised tail)
  mentions  : micro P/R/F1, matching on the normalised string
  label     : accuracy
  answer    : exact match after normalisation

Input: a json list of {source, task, prediction, gold}, gold being a v2.0 JSON string
Output: per-source metrics plus a summary

Usage:
  python eval_typed.py --input out/preds.json
"""

import argparse
import collections
import json
import math
import re

TASK_METRIC = {
    "NER": "entities", "RE": "relations", "EE": "relations",
    "COREF": "mentions", "QA": "answer", "TE": "label", "TXTCLASS": "label",
}

# Pick the metric from the record's format field, never from the task alone: PubMedQA
# and MedQA are both QA, but the first outputs {"label":...} and the second
# {"answer":...}. Mapping by task reads PubMedQA's gold as empty, which pins it at a
# perfect score and corrupts the macro average.
FORMAT_METRIC = {
    "bio": "entities", "span": "entities", "rel": "relations", "event": "events",
    "mention": "mentions", "label": "label", "text": "answer",
}


def norm(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _close_truncated(s, start):
    """Make a max_tokens-truncated JSON valid: cut back to the last complete object, close it.

    Worth repairing rather than failing because the gold answers of these tasks are
    repetitive by nature (the same relation appears dozens of times in one BC5CDR-RE
    document) and entity_level_f1 compares Counters, so a repeated list still scores.
    Failing the record zeroes it entirely; repairing keeps what the model did say.
    """
    j = s.rfind("}")
    while j > start:
        head = s[:j + 1]
        curly = square = 0
        in_str = False
        esc = False
        for ch in head[start:]:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                curly += 1
            elif ch == "}":
                curly -= 1
            elif ch == "[":
                square += 1
            elif ch == "]":
                square -= 1
        if curly >= 0 and square >= 0 and not in_str:
            try:
                return json.loads(head + "]" * square + "}" * curly)
            except Exception:
                pass
        j = s.rfind("}", start, j)
    return None


def extract_json(text):
    """Extract the first complete JSON object, tolerating ```json fences and surrounding text.

    Well-formed output goes through bracket balancing; output **truncated by max_tokens**
    falls back to `_close_truncated`, which cuts to the last complete entry and closes the
    brackets, recovering the list the model actually produced. Only when both fail does
    it return None, which counts as bad_json.

    Never fall back to a nested second-level object: that degrades a record to a single
    predicted entity, silently collapsing recall without being reported as a failure.
    """
    if isinstance(text, dict):
        return text
    s = str(text or "")
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i = s.find("{")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[i:j + 1])
                except Exception:
                    break
    return _close_truncated(s, i)


def gold_record(x):
    g = x.get("gold")
    return extract_json(g) if isinstance(g, str) else g


def key_entities(rec):
    if not isinstance(rec, dict):
        return set()
    return {(norm(e.get("text")), norm(e.get("label"))) for e in rec.get("entities") or []
            if e.get("text")}


def key_relations(rec):
    if not isinstance(rec, dict):
        return set()
    return {(norm(r.get("head")), norm(r.get("relation")), norm(r.get("tail")))
            for r in rec.get("relations") or [] if r.get("head")}


def key_mentions(rec):
    if not isinstance(rec, dict):
        return set()
    return {norm(m) for m in rec.get("mentions") or [] if m}


def key_events(rec):
    if not isinstance(rec, dict):
        return set()
    return {(norm(e.get("type")), norm(e.get("trigger")), norm(e.get("theme")))
            for e in rec.get("events") or [] if e.get("type")}


def prf(tp, npred, ngold):
    if npred == 0 and ngold == 0:
        return 1.0, 1.0, 1.0
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = json.load(open(args.input, encoding="utf-8"))
    acc = collections.defaultdict(lambda: collections.Counter())
    bad_json = collections.Counter()

    for x in rows:
        src = x.get("source", "?")
        task = x.get("task", "NER")
        pred = extract_json(x.get("prediction"))
        gold = gold_record(x)
        if pred is None:
            bad_json[src] += 1
            pred = {}
        # prefer the format field; fall back to the task mapping when absent
        fmt = (gold or {}).get("format") or (pred or {}).get("format")
        m = FORMAT_METRIC.get(fmt) or TASK_METRIC.get(task, "label")

        if m == "entities":
            P, G = key_entities(pred), key_entities(gold)
            a = acc[src]
            a["tp"] += len(P & G); a["npred"] += len(P); a["ngold"] += len(G); a["n"] += 1
        elif m == "relations":
            P, G = key_relations(pred), key_relations(gold)
            a = acc[src]
            a["tp"] += len(P & G); a["npred"] += len(P); a["ngold"] += len(G); a["n"] += 1
        elif m == "events":
            P, G = key_events(pred), key_events(gold)
            a = acc[src]
            a["tp"] += len(P & G); a["npred"] += len(P); a["ngold"] += len(G); a["n"] += 1
        elif m == "mentions":
            P, G = key_mentions(pred), key_mentions(gold)
            a = acc[src]
            a["tp"] += len(P & G); a["npred"] += len(P); a["ngold"] += len(G); a["n"] += 1
        elif m == "label":
            a = acc[src]
            a["n"] += 1
            a["correct"] += int(norm((pred or {}).get("label")) == norm((gold or {}).get("label")))
        else:
            a = acc[src]
            a["n"] += 1
            a["correct"] += int(norm((pred or {}).get("answer")) == norm((gold or {}).get("answer")))

    print("%-28s %-8s %6s %8s %8s %8s" % ("source", "metric", "n", "P", "R", "F1/Acc"))
    vals, detail = [], {}
    mtype = {}
    for src in sorted(acc):
        a = acc[src]
        if a["npred"] or a["ngold"]:
            p, r, f = prf(a["tp"], a["npred"], a["ngold"])
            met = "micro-F1"
        else:
            p = r = f = a["correct"] / max(1, a["n"])
            met = "acc/EM"
        vals.append(f)
        mtype[src] = met
        detail[src] = {"metric": met, "n": a["n"], "p": 100 * p, "r": 100 * r,
                       "f1": 100 * f, "tp": a["tp"], "npred": a["npred"], "ngold": a["ngold"]}
        print("%-28s %-8s %6d %8.2f %8.2f %8.2f" % (src, met, a["n"], 100 * p, 100 * r, 100 * f))

    print("\n%-28s %-8s %6s %8s %8s %8s" % ("MACRO", "", "", "", "", ""))
    macro = 100 * sum(vals) / max(1, len(vals))
    print("%d-task macro average: %.2f  (mixed metrics, for internal comparison only; do not report as average F1)"
          % (len(vals), macro))

    # Grouped means: extraction micro-F1 and classification/QA acc-EM must not be
    # averaged into one number (reviewer point R1.4)
    print("\ngrouped by metric (report them separately, not as one mixed macro average):")
    groups = {"extraction micro-F1": [s for s in detail if mtype[s] == "micro-F1"],
              "classification/QA acc-EM": [s for s in detail if mtype[s] != "micro-F1"]}
    group_out = {}
    for g, ss in groups.items():
        if not ss:
            continue
        gm = sum(detail[s]["f1"] for s in ss) / len(ss)
        group_out[g] = {"n_tasks": len(ss), "mean": gm}
        print("  %-24s n=%-2d mean %6.2f" % (g, len(ss), gm))

    if bad_json:
        print("\nJSON parse failures by source:", dict(bad_json))
        print("  this is itself a metric: JSON output success rate = %.2f%%"
              % (100 * (1 - sum(bad_json.values()) / max(1, len(rows)))))

    if args.out:
        json.dump({"per_source": detail, "macro": macro, "macro_definition": "mixed-metric",
                   "grouped": group_out,
                   "json_ok_rate": 100 * (1 - sum(bad_json.values()) / max(1, len(rows))),
                   "bad_json": dict(bad_json)},
                  open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("->", args.out)


if __name__ == "__main__":
    main()
