# -*- coding: utf-8 -*-
"""legacy (original answer string) -> typed (schema v2.1), losslessly

The two things this fixes (the two loss classes of reviewer point R1-2):

1. Second and third event arguments. The old schema had only type/trigger/theme, so a
   multi-argument event such as `[<Binding> <binds> <1B3> <PDGFRbeta>]` either lost the
   event or lost arguments. v2.1 carries the participants in **theme / theme2 /
   theme3**: a single-argument event is written exactly as before (1,648 of 1,711 =
   96.3 % unchanged), and only 61 two-argument and 2 three-argument events gain a field.

   (An `arguments` list on every event was tried and abandoned: it writes each
   participant twice, growing the target from ~60 to ~93 characters per event, which we
   measured to make models degenerate into repetition loops and cost 12 points of EE.)

2. Delimiters colliding with the text. The old converter matched fields with
   `[^<>]*` / `[^\\[\\]]*`, so a body containing `>` (`G.3318-6T>A`) or `[`
   (`[3H]ryanodine`, `PDGF[B]`) made the whole record fail to parse. It now splits on
   bracket depth, takes the trailing <Label> as the label, and splits fields on `> <`,
   so the body may contain either character.

Every loss was in *parsing*; the schema itself is sufficient, so the round trip
should be exact record for record.
"""
import re

RE_LABEL_TAIL = re.compile(r"\s*<([^<>]*)>\s*$")
RE_TOKEN_TAG = re.compile(r"(\S+)\s*\[(B|I|O)\]")


def split_brackets(s):
    """Split out the contents of every top-level [...]; brackets inside the text are safe."""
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


def split_fields(content):
    """'<A> <B> <C>' -> ['A','B','C'], tolerating '<' inside a field (e.g. 'P < 0.001')."""
    s = content.strip()
    if s.startswith("<"):
        s = s[1:]
    if s.endswith(">"):
        s = s[:-1]
    return [x.strip() for x in re.split(r">\s*<", s)]


def _split_label(content):
    m = RE_LABEL_TAIL.search(content)
    if m:
        return content[:m.start()].strip(), m.group(1).strip()
    return content.strip(), None


def legacy_to_typed(legacy, fmt):
    """Return the typed dict (without format/task/v, added by the caller), or None."""
    s = re.sub(r"\s+", " ", str(legacy or "")).strip()
    if not s:
        return {"entities": []} if fmt in ("span", "entities") else {}

    if fmt in ("span", "entities"):
        ents = []
        for body in split_brackets(s):
            t, lab = _split_label(body)
            if t:
                ents.append({"label": lab or None, "text": t})
        return {"entities": ents}

    if fmt in ("rel", "relations"):
        rels = []
        for body in split_brackets(s):
            p = split_fields(body)
            if len(p) >= 3:
                rels.append({"head": p[0], "relation": p[1], "tail": ">".join(p[2:])})
        return {"relations": rels}

    if fmt in ("event", "events"):
        # Minimal-change policy: a single-argument event writes only
        # {"type","trigger","theme"}, identical to the old schema (1,648/1,711 = 96.3 %);
        # the 61 Binding events with two arguments add "theme2", and only 2 events have a
        # third participant, written as "theme3".
        #
        # Do not add "arguments": [theme, ...] to every event: that writes each
        # participant twice, growing the target from ~60 to ~93 characters per event and
        # making models degenerate into repetition loops (42 events covering 3 distinct
        # ones, one repeated 40 times), costing 12 points of EE.
        evs = []
        for body in split_brackets(s):
            p = split_fields(body)
            if len(p) >= 2:
                ev = {"type": p[0], "trigger": p[1]}
                for i, arg in enumerate(p[2:]):
                    ev["theme" if i == 0 else "theme%d" % (i + 1)] = arg
                evs.append(ev)
        return {"events": evs}

    if fmt in ("mention", "mentions"):
        return {"mentions": [b.strip() for b in split_brackets(s) if b.strip()]}

    if fmt in ("label",):
        return {"label": s}

    if fmt in ("text", "answer"):
        return {"answer": s}

    if fmt == "bio":
        toks = [m.group(1) for m in RE_TOKEN_TAG.finditer(s)]
        tags = [m.group(2) for m in RE_TOKEN_TAG.finditer(s)]
        ents, cur = [], []
        for t, g in zip(toks, tags):
            if g == "B":
                if cur:
                    ents.append(" ".join(cur))
                cur = [t]
            elif g == "I" and cur:
                cur.append(t)
            else:
                if cur:
                    ents.append(" ".join(cur))
                cur = []
        if cur:
            ents.append(" ".join(cur))
        return {"entities": [{"label": None, "text": e} for e in ents]}

    return None
