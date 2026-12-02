#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_figures_3to6.py - figures 3 to 6 of the paper.

| Figure | Content                                                        | Output                          |
|---|---|---|
| Fig. 3 | task-category composition of each released variant, stacked    | fig3_stacked_composition.png    |
| Fig. 4 | samples per task category, DS-10K vs Random-10K                | fig4_task_distribution.png      |
| Fig. 5 | (a) DS score distribution of the pool; (b) by selection size   | fig5_ds_score_distribution.png  |
| Fig. 6 | source-dataset composition, DS-10K vs Random-10K (20 sources)  | fig6_source_composition.png     |

Data
----
The three DS variants are read only from the released files, never from older
intermediates:

    v1_DS_27k_fix.json     27,673  full pool
    v1_DS_20k_fix.json     20,000  DS-20K subset
    v1_DS_10k_fix.json     10,000  DS-10K subset

`mean_diff` is numeric everywhere, so a value must be read together with
`score_status`: "measured" is a real score, "outside_window" and "unavailable" are
placeholder 0.0. The plotting code keeps only "measured" records and imputes nothing.

Random-10K
----------
Random-10K is a uniform 10,000-record draw from a 100k pool that is not part of this
release, so `v1_random_10k_fix.json` is absent. Uniform sampling is independent of the
DS score revision and its composition is unchanged, so the task-category counts are
built in (RANDOM_10K_TASK, the numbers Table 5 and Fig. 4 report). If the file does
exist under --data-dir it is read instead, which is also what Figure 6 needs: the
per-source counts can only come from that file.

Usage
-----
    python make_figures_3to6.py                     # reads ../data/train
    python make_figures_3to6.py --only 3,5          # redraw Fig. 3 and Fig. 5 only
    python make_figures_3to6.py --out-dir ../figures
"""

import argparse
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DEF_DATA = os.path.abspath(os.path.join(HERE, "..", "data", "train"))
DEF_OUT = os.path.abspath(os.path.join(HERE, "..", "..", "outputs", "figures"))

FILES = {
    "all":    "v1_DS_27k_fix.json",
    "ds20k":  "v1_DS_20k_fix.json",
    "ds10k":  "v1_DS_10k_fix.json",
    "random": "v1_random_10k_fix.json",
}

LABELS = {
    "all":    "DS-All (27,673)",
    "ds20k":  "DS-20K (20,000)",
    "ds10k":  "DS-10K (10,000)",
    "random": "Random-10K",
}

COLORS = {
    "all":    "#4C72B0",
    "ds20k":  "#55A868",
    "ds10k":  "#C44E52",
    "random": "#8172B2",
}

TASK_ORDER = ["NER", "QA", "TE", "TXTCLASS", "RE", "COREF", "EE"]

# Task-category composition of the uniform random control (10,000 records in total).
# These are the counts the paper reports for Figure 4; uniform sampling is independent
# of the DS score revision, so they are unchanged.
RANDOM_10K_TASK = {
    "NER": 4923, "QA": 3816, "RE": 439, "TXTCLASS": 364,
    "TE": 333, "COREF": 76, "EE": 49,
}

plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


# ----------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------
def load_ds(data_dir, key):
    path = os.path.join(data_dir, FILES[key])
    if not os.path.exists(path):
        raise SystemExit("data file not found: %s\nrun the release build first." % path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_random(data_dir):
    """Return v1_random_10k_fix.json when it exists, else None (callers use the built-in counts)."""
    path = os.path.join(data_dir, FILES["random"])
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def task_counts(records):
    return Counter(r["task"] for r in records)


def source_counts(records):
    return Counter(
        r["original_file"].replace("_train.json", "").replace(".json", "")
        for r in records
    )


def random_task_counts(random_records):
    if random_records is None:
        return Counter(RANDOM_10K_TASK)
    return task_counts(random_records)


def measured_scores(records):
    """Keep only records that were really scored; drop placeholder 0.0 and impute nothing."""
    out = []
    for r in records:
        if r.get("score_status", "measured") != "measured":
            continue
        v = r.get("mean_diff")
        if v is None:
            continue
        out.append(float(v))
    return out


# ----------------------------------------------------------------------
# Figure 3 - stacked task-category composition
# ----------------------------------------------------------------------
def fig3(data, rnd, out_dir):
    variants = ["all", "ds20k", "ds10k", "random"]
    names = [LABELS[v] for v in variants]
    counts = {v: task_counts(data[v]) for v in variants[:3]}
    counts["random"] = random_task_counts(rnd)

    fig, ax = plt.subplots(figsize=(10, 5))
    bottoms = np.zeros(len(variants))
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(TASK_ORDER):
        vals = np.array([counts[v].get(t, 0) for v in variants])
        ax.bar(names, vals, bottom=bottoms, label=t, color=cmap(i),
               edgecolor="white", linewidth=0.5)
        bottoms += vals
    ax.set_ylabel("# samples")
    ax.set_ylim(0, bottoms.max() * 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, title="Task")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig3_stacked_composition.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig.3 ->", p)
    for v in variants:
        print("        %-20s total=%d  %s"
              % (LABELS[v], sum(counts[v].values()), dict(counts[v])))


# ----------------------------------------------------------------------
# Figure 4 - samples per task category, DS-10K vs Random-10K
# ----------------------------------------------------------------------
def fig4(data, rnd, out_dir):
    ds = task_counts(data["ds10k"])
    rd = random_task_counts(rnd)
    tasks = sorted(set(TASK_ORDER), key=lambda t: -rd.get(t, 0))

    x = np.arange(len(tasks))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - w / 2, [ds.get(t, 0) for t in tasks], w,
           label=LABELS["ds10k"], color=COLORS["ds10k"], edgecolor="white")
    ax.bar(x + w / 2, [rd.get(t, 0) for t in tasks], w,
           label=LABELS["random"], color=COLORS["random"], edgecolor="white")

    for i, t in enumerate(tasks):
        ax.text(i - w / 2, ds.get(t, 0), "{:,}".format(ds.get(t, 0)),
                ha="center", va="bottom", fontsize=7, rotation=90)
        ax.text(i + w / 2, rd.get(t, 0), "{:,}".format(rd.get(t, 0)),
                ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=20, ha="right")
    ax.set_ylabel("# samples")
    ax.set_ylim(0, max(max(ds.values()), max(rd.values())) * 1.22)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig4_task_distribution.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig.4 ->", p)


# ----------------------------------------------------------------------
# Figure 5 - DS score distribution
# ----------------------------------------------------------------------
def fig5(data, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (a) the full pool
    vals = measured_scores(data["all"])
    axes[0].hist(vals, bins=50, color=COLORS["all"], edgecolor="white", alpha=0.85)
    axes[0].axvline(np.mean(vals), color="red", linestyle="--", linewidth=1,
                    label="mean = %.2f" % np.mean(vals))
    axes[0].axvline(np.median(vals), color="orange", linestyle="--", linewidth=1,
                    label="median = %.2f" % np.median(vals))
    axes[0].set_xlabel("DS score (instruction-conditioned loss)")
    axes[0].set_ylabel("# samples")
    axes[0].set_title("(a) Full dataset (n = {:,} scored)".format(len(vals)))
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # (b) by selection size: density rather than counts, the record counts differ
    for key in ("all", "ds20k", "ds10k"):
        v = measured_scores(data[key])
        axes[1].hist(v, bins=40, density=True, histtype="step", linewidth=1.4,
                     label="%s, n=%s" % (LABELS[key], "{:,}".format(len(v))),
                     color=COLORS[key])
    axes[1].set_xlabel("DS score (instruction-conditioned loss)")
    axes[1].set_ylabel("density")
    axes[1].set_title("(b) Comparison across selection scales")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(out_dir, "fig5_ds_score_distribution.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig.5 ->", p)
    for key in ("all", "ds20k", "ds10k"):
        v = measured_scores(data[key])
        print("        %-20s scored=%-6d mean=%.3f median=%.3f p95=%.3f"
              % (LABELS[key], len(v), np.mean(v), np.median(v), np.percentile(v, 95)))


# ----------------------------------------------------------------------
# Figure 6 - source composition (needs the per-source counts of Random-10K)
# ----------------------------------------------------------------------
def fig6(data, rnd, out_dir):
    if rnd is None:
        print("  Fig.6 skipped: the per-source counts need %s, which is not in this data directory.\n"
              "        The random control's source composition is unchanged; keep the published figure."
              % FILES["random"])
        return
    ds = source_counts(data["ds10k"])
    rd = source_counts(rnd)
    rows = sorted(set(ds) | set(rd), key=lambda k: -rd.get(k, 0))

    y = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.barh(y + h / 2, [ds.get(k, 0) for k in rows], h, label=LABELS["ds10k"],
            color=COLORS["ds10k"], edgecolor="white", linewidth=0.5, zorder=3)
    ax.barh(y - h / 2, [rd.get(k, 0) for k in rows], h, label=LABELS["random"],
            color=COLORS["random"], edgecolor="white", linewidth=0.5, zorder=3)

    xmax = max([ds.get(k, 0) for k in rows] + [rd.get(k, 0) for k in rows])
    for i, k in enumerate(rows):
        for off, val in ((h / 2, ds.get(k, 0)), (-h / 2, rd.get(k, 0))):
            if val:
                ax.text(val + xmax * 0.008, i + off, "{:,}".format(val),
                        va="center", ha="left", fontsize=7, color="#444444")

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Number of samples")
    ax.set_xlim(0, xmax * 1.12)
    ax.xaxis.grid(True, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig6_source_composition.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.replace(".png", ".svg"), format="svg", bbox_inches="tight")
    plt.close(fig)
    print("  Fig.6 ->", p)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEF_DATA)
    ap.add_argument("--out-dir", default=DEF_OUT)
    ap.add_argument("--only", default="3,4,5,6", help="comma-separated, e.g. 3,5")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    want = {s.strip() for s in args.only.split(",")}

    data = {k: load_ds(args.data_dir, k) for k in ("all", "ds20k", "ds10k")}
    rnd = load_random(args.data_dir)
    print("loaded:")
    for k, v in data.items():
        print("  %-24s %6d records  (%s)" % (FILES[k], len(v), LABELS[k]))
    print("  %-24s %6d records  (%s)" % (FILES["random"], len(rnd), LABELS["random"])
          if rnd is not None else
          "  %-24s missing, using the built-in Random-10K counts" % FILES["random"])

    if "3" in want:
        fig3(data, rnd, args.out_dir)
    if "4" in want:
        fig4(data, rnd, args.out_dir)
    if "5" in want:
        fig5(data, args.out_dir)
    if "6" in want:
        fig6(data, rnd, args.out_dir)


if __name__ == "__main__":
    main()
