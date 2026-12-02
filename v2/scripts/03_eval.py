# -*- coding: utf-8 -*-
"""Score one predictions file with both metrics.

    python scripts/03_eval.py --preds preds/ds10k_v1match/preds.json --outdir preds/ds10k_v1match

Produces, next to the predictions:
    metrics_typed.json    micro-F1 per task (eval_typed.py)
    preds_legacy.json     predictions converted back to the legacy answer format
    metrics_legacy.json   paper metric: entity-F1 / label-F1 / acc-EM, macro over 20 tasks

Requires: numpy, scikit-learn, tqdm.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, 'lib')


def run(args):
    print('  $', ' '.join(os.path.basename(a) if a.endswith('.py') else a for a in args))
    subprocess.run(args, check=True)


def report_truncation(preds):
    """Records with finish_reason == "length" must be reported.

    Their output is not closed, so `extract_json` cuts back to the last complete entry
    and re-balances the brackets: the record survives but its list is shortened. This
    used to fall back to a second-level object, silently degrading to a single entity,
    which was the hardest failure to notice.
    """
    import collections
    import json
    rows = json.load(open(preds, encoding='utf-8'))
    per = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        a = per[r.get('source') or '?']
        a[1] += 1
        if r.get('finish_reason') == 'length':
            a[0] += 1
    n = sum(v[0] for v in per.values())
    if not n:
        print('\n  truncation check: no record hit finish_reason=length')
        return 0
    print('\n  truncation check: %d/%d hit max_tokens (parsed up to the last complete entry)' % (n, len(rows)))
    for s, (k, t) in sorted(per.items(), key=lambda x: -x[1][0]):
        if k:
            print('     %-22s %3d/%3d = %3.0f%%' % (s, k, t, 100.0 * k / t))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True, help='typed preds.json produced by 02_infer.sh')
    ap.add_argument('--outdir', default='')
    args = ap.parse_args()

    preds = os.path.abspath(args.preds)
    outdir = os.path.abspath(args.outdir or os.path.dirname(preds))
    os.makedirs(outdir, exist_ok=True)

    typed = os.path.join(outdir, 'metrics_typed.json')
    legacy_preds = os.path.join(outdir, 'preds_legacy.json')
    legacy = os.path.join(outdir, 'metrics_legacy.json')

    run([sys.executable, os.path.join(LIB, 'eval_typed.py'), '--input', preds, '--out', typed])
    run([sys.executable, os.path.join(LIB, 'convert_typed_to_legacy.py'),
         '--input', preds, '--out', legacy_preds])
    run([sys.executable, os.path.join(LIB, 'eval_original.py'),
         '--input', legacy_preds, '--out', legacy])

    n_trunc = report_truncation(preds)

    print('\n  typed  :', typed)
    print('  legacy :', legacy)
    if n_trunc:
        print('  note: %d outputs were cut by max_tokens and parsed up to the last complete entry; raise --max-tokens if this is still frequent' % n_trunc)


if __name__ == '__main__':
    main()
