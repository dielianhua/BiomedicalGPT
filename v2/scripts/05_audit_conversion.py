#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""05 - audit the information lost by the legacy -> typed conversion (full, not sampled)

Method: convert each record's typed answer back to legacy with the rules in this
repository and compare against the original output_legacy. The difference is what the
conversion dropped. The four formats round-trip differently:

    span / entities   [text <Label>]            -> multiset of entities
    rel  / relations  [<head> <rel> <tail>]     -> multiset of triples
    event/ events     [<Type> <trigger> <arg>*] -> multiset of (type, argument tuple)
    bio               'word [B] word [O] ...'   -> tags rebuilt with bio_tags(tokens, entities)

Note: the typed event schema has only type / trigger / theme, so it cannot hold a
second argument. That is the main loss this audit quantifies.

Usage:
    python scripts/05_audit_conversion.py                 # all three training files
    python scripts/05_audit_conversion.py --show 3        # attach examples per category
    python scripts/05_audit_conversion.py --file data/train/v2_p3_27k_fix.json
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
from convert_typed_to_legacy import bio_tags, to_legacy  # noqa: E402

DEFAULT_FILES = [
    "data/train/v2_p3_27k.json",
    "data/train/v2_plain_27k.json",
    "data/train/v2_ds10k_v1match_10k.json",
]

TASK_FMT = {
    "NER": "span", "RE": "rel", "EE": "event", "COREF": "mention",
    "QA": "text", "TE": "label", "TXTCLASS": "label",
}

RE_ANGLE = re.compile(r"<([^<>]*)>")
RE_TOKEN_TAG = re.compile(r"(\S+)\s*\[(B|I|O)\]")


def _n(s):
    """Normalisation for comparison: lowercase and collapse whitespace. No content change."""
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


# --------------------------------------------------------------------------- #
# legacy parsing: split on bracket depth, so names like '[1,2-(13)C(2)]-glucose' work
# --------------------------------------------------------------------------- #
def split_brackets(s):
    out, i, n = [], 0, len(s or "")
    while i < n:
        if s[i] != "[":
            i += 1
            continue
        d, j = 1, i + 1
        while j < n and d > 0:
            if s[j] == "[":
                d += 1
            elif s[j] == "]":
                d -= 1
            j += 1
        if d == 0:
            out.append(s[i + 1:j - 1])
        i = j
    return out


def _split_label(content):
    """'text <Label>' -> (text, label); the label is empty when there is no <>."""
    m = re.search(r"\s*<([^<>]*)>\s*$", content)
    if m:
        return content[:m.start()].strip(), m.group(1).strip()
    return content.strip(), ""


def _fields(content):
    """'<A> <B> <C>' -> ['A','B','C'], tolerating '<' inside a field (e.g. 'P < 0.001').

    Strip the outer brackets, then split on '> <': the separator only occurs between
    fields, so a '<' inside a field is never mistaken for one.
    """
    s = content.strip()
    if s.startswith("<"):
        s = s[1:]
    if s.endswith(">"):
        s = s[:-1]
    return [x.strip() for x in re.split(r">\s*<", s)]


def parse_legacy(s, fmt):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    c = collections.Counter()
    if not s:
        return c
    if fmt in ("span", "entities"):
        for body in split_brackets(s):
            t, lab = _split_label(body)
            if t:
                c[(_n(t), _n(lab))] += 1
        return c
    if fmt in ("rel", "relations"):
        for body in split_brackets(s):
            p = _fields(body)
            if len(p) >= 3:
                c[(_n(p[0]), _n(p[1]), _n(p[2]))] += 1
        return c
    if fmt in ("event", "events"):
        for body in split_brackets(s):
            p = _fields(body)
            if len(p) >= 2:
                c[(_n(p[0]), tuple(_n(x) for x in p[1:]))] += 1
        return c
    if fmt in ("mention", "mentions"):
        for body in split_brackets(s):
            t, _ = _split_label(body)
            if t:
                c[_n(t)] += 1
        return c
    c[("__raw__", s.lower())] += 1
    return c


def typed_counter(rec, fmt):
    c = collections.Counter()
    if fmt in ("span", "entities"):
        for e in rec.get("entities") or []:
            t = str(e.get("text") or "").strip()
            if t:
                c[(_n(t), _n(e.get("label")))] += 1
    elif fmt in ("rel", "relations"):
        for r in rec.get("relations") or []:
            c[(_n(r.get("head")), _n(r.get("relation") or r.get("type")), _n(r.get("tail")))] += 1
    elif fmt in ("event", "events"):
        for e in rec.get("events") or []:
            typ = _n(e.get("type"))
            if not typ:
                continue
            args = e.get("arguments")
            if isinstance(args, list) and args:
                a = [_n(e.get("trigger"))] + [_n(x) for x in args]
            else:
                # minimal-change schema: theme / theme2 / theme3 ... hold the arguments
                a = [_n(e.get("trigger"))]
                if e.get("theme"):
                    a.append(_n(e["theme"]))
                    k = 2
                    while e.get("theme%d" % k):
                        a.append(_n(e["theme%d" % k]))
                        k += 1
            c[(typ, tuple(a))] += 1
    elif fmt in ("mention", "mentions"):
        for m in rec.get("mentions") or []:
            if str(m).strip():
                c[_n(m)] += 1
    return c


def audit_bio(legacy, rec):
    """BIO tasks: rebuild the tags on the original token stream from the typed entities."""
    toks = [m.group(1) for m in RE_TOKEN_TAG.finditer(legacy or "")]
    tags = [m.group(2) for m in RE_TOKEN_TAG.finditer(legacy or "")]
    if not toks:
        return 0, 0
    ents = [e.get("text") for e in (rec.get("entities") or []) if e.get("text")]
    rebuilt = [m.group(2) for m in RE_TOKEN_TAG.finditer(bio_tags(toks, ents))]
    lost = sum(1 for t, g in zip(tags, rebuilt) if g in ("B", "I") and t == "O")
    extra = sum(1 for t, g in zip(tags, rebuilt) if t in ("B", "I") and g == "O")
    return lost, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", action="append", default=None)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    report = {}
    for rel in (a.file or DEFAULT_FILES):
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            print("skipped (missing): %s" % path)
            continue
        rows = json.load(open(path, encoding="utf-8"))
        print("\n" + "=" * 92)
        print("%s  |  %d records (all checked, not sampled)" % (rel, len(rows)))
        print("=" * 92)
        print("%-22s %7s %9s %9s %11s %11s %9s" %
              ("source", "records", "lossy", "exact", "lost_anchors", "multi_arg", "extra"))

        st = collections.defaultdict(collections.Counter)
        samples = collections.defaultdict(list)

        for r in rows:
            src = r.get("source", "?")
            task = r.get("task", "NER")
            rec = r.get("output")
            if isinstance(rec, str):
                try:
                    rec = json.loads(rec)
                except Exception:
                    rec = None
            legacy = r.get("output_legacy") or ""
            if not isinstance(rec, dict):
                st[src]["records"] += 1
                st[src]["typed_unparsable"] += 1
                continue
            fmt = rec.get("format") or TASK_FMT.get(task, "label")
            st[src]["records"] += 1

            if fmt == "bio":
                lost, extra = audit_bio(legacy, rec)
                if lost or extra:
                    st[src]["lossy"] += 1
                    st[src]["lost_anchors"] += lost
                    st[src]["extra"] += extra
                else:
                    st[src]["exact"] += 1
                continue
            if fmt in ("label", "text"):
                st[src]["exact"] += 1
                continue

            old = parse_legacy(legacy, fmt)
            new = typed_counter(rec, fmt)
            if old == new:
                st[src]["exact"] += 1
                continue
            st[src]["lossy"] += 1
            loss = old - new
            gain = new - old
            st[src]["lost_anchors"] += sum(loss.values())
            st[src]["extra"] += sum(gain.values())
            for key, k in loss.items():
                if fmt in ("event", "events") and len(key[1]) > 2:
                    st[src]["multi_arg"] += k
                    tag = "event_multiarg"
                elif fmt in ("span", "entities") and re.search(r"[\[\]<>]", key[0]):
                    st[src]["bracket_entity"] += k
                    tag = "span_bracket"
                else:
                    st[src]["other"] += k
                    tag = "other_%s" % fmt
                if len(samples[tag]) < 8:
                    samples[tag].append({"source": src, "key": str(key),
                                         "legacy": legacy[:180]})

        tot = collections.Counter()
        for src in sorted(st):
            c = st[src]
            tot.update(c)
            print("%-22s %7d %9d %9d %11d %11d %9d" %
                  (src, c["records"], c["lossy"], c["exact"], c["lost_anchors"], c["multi_arg"], c["extra"]))
        print("-" * 92)
        print("%-22s %7d %9d %9d %11d %11d %9d" %
              ("total", tot["records"], tot["lossy"], tot["exact"], tot["lost_anchors"],
               tot["multi_arg"], tot["extra"]))
        if tot["bracket_entity"]:
            print("  of which bracketed entities: %d" % tot["bracket_entity"])
        if tot["other"]:
            print("  other: %d" % tot["other"])
        if tot["typed_unparsable"]:
            print("  typed unparsable: %d" % tot["typed_unparsable"])

        if a.show:
            for tag, ss in samples.items():
                print("\n  -- examples: %s --" % tag)
                for x in ss[:a.show]:
                    print("    [%s] %s" % (x["source"], x["key"]))
                    print("      %s" % x["legacy"])

        report[rel] = {"per_source": {s: dict(c) for s, c in st.items()},
                       "total": dict(tot), "n_records": len(rows)}

    if a.json:
        out = a.json if os.path.isabs(a.json) else os.path.join(ROOT, a.json)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("\nreport written to %s" % out)


if __name__ == "__main__":
    main()
