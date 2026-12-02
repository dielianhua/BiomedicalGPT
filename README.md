# BiomedicalGPT: a quality-filtered biomedical instruction dataset

Data and code behind *"A quality-filtered biomedical instruction dataset for efficient
large language model fine-tuning"* (Scientific Data). The dataset is a 27,673-record
biomedical instruction pool scored by distribution shift (DS), from which three subsets
are released, plus a structured-answer variant and every script that produces the numbers
and figures in the paper.

```
v1/                 original (legacy string) answer format
  data/train/       v1_DS_27k_fix.json (full pool), v1_DS_20k_fix.json, v1_DS_10k_fix.json
  data/test/        v1_test_4800_fix.json (20 tasks), test_scifact_209.json
  data/scores_table_fix.json      DS score of every record, for rebuilding the subsets
  scripts/          scoring, selection, training, inference, evaluation, figures
  results/          per-model metrics behind Table 7
v2/                 structured (typed JSON) answer format
  data/             pool, 10K subset, test set, SciFact index
  scripts/          conversion, training, inference, evaluation, audit
  results/          per-model metrics behind Table 8
  predictions/      predictions needed to rebuild Table 8
figures/            Figures 3 and 5 as regenerated; 4 and 6 as published
docs/SOURCES.md     source corpora and their licences
```

The GitHub repository holds all of the above. The Zenodo deposit holds the ten JSON
files under `v1/data` and `v2/data`, plus this README and `docs/SOURCES.md`; the
scripts, the figures and the per-model `metrics.json` files live only in the
repository, and their numbers are repeated in section 7 so that the deposit can be
read on its own.

## 1. Setup

Python 3.10+. Everything except training and inference runs on CPU.

```bash
pip install numpy matplotlib              # figures, evaluation, subset rebuilding
pip install torch transformers peft vllm  # only for training and inference
```

## 2. Rebuild the subsets from the released scores

`scores_table_fix.json` holds the DS score of every pool record. This regenerates the 10K
subset from the pool and checks it against the released file:

```bash
cd v1
python scripts/02b_select_from_scores.py \
    --pool   data/train/v1_DS_27k_fix.json \
    --scores data/scores_table_fix.json \
    --n 10000 \
    --out    /tmp/v1_DS_10k.json \
    --compare data/train/v1_DS_10k_fix.json
```

The last line prints `verdict: identical record for record`. Use `--n 20000` for DS-20K and
`--n 27673` for the full pool. The rule is the one the paper describes: sources smaller
than N/10 are kept in full, every other source contributes at least N/20, and the rest is
filled by descending DS score.

## 3. Recompute the tables

```bash
cd v1
python scripts/07_summarize.py
```

It reads `results/*/test4800/metrics.json` (20 tasks) and `results/*/sci209/metrics.json`
(SciFact over the 209 evidence-bearing items) and writes `results/table_319.md` and
`results/table_209.md`. The second Average row is the one printed in Table 7.

To re-score a predictions file, or to derive the shipped DS_10K numbers without a GPU:

```bash
python scripts/04_eval.py --input results/DS_10K_fix/test4800/preds.json \
                          --out   results/DS_10K_fix/test4800/metrics.json
```

`04_eval.py` writes `metric_mode: lenient`, the rule used in the paper: for the three
`cls` tasks the gold label is extracted from the prediction when exactly one candidate
appears, and for MedQA the gold answer is accepted when it opens the response. Pass
`--answer-extract off` for the older strict rule (whole-string equality).

The v2 tables work the same way:

```bash
cd v2
python scripts/04_make_table.py --models p3_v2fix ds10k_v1match_v2fix --out /tmp/table8.md
python scripts/05_audit_conversion.py            # round-trip audit of the typed answers
```

## 4. Train, merge, evaluate

Training and inference need one GPU. Weights are not shipped: download
`Meta-Llama-3.1-8B-Instruct` and point `BASE_MODEL` at it.

```bash
cd v1
export BASE_MODEL=/path/to/Meta-Llama-3.1-8B-Instruct

bash scripts/05_train.sh 10k                 # DS-10K; also 20k, all
bash scripts/08_merge.sh DS_10K              # LoRA -> full weights in models/DS_10K

bash scripts/06_run_eval.sh model=models/DS_10K test=test4800   # 20 tasks, 0-shot
bash scripts/06_run_eval.sh model=models/DS_10K test=sci209     # SciFact 209

python scripts/07_summarize.py
```

`06_run_eval.sh` starts a vLLM server, runs the test set and scores it. It skips a run
whose `metrics.json` is already `lenient` and re-scores an existing `preds.json` instead
of inferring again, so changing the metric costs seconds. `shot=2` adds the in-context
examples used by Table 7 methods 10-12.

The v2 pipeline is `cd v2 && bash scripts/01_train.sh && bash scripts/02_infer.sh &&
python scripts/03_eval.py`, with the same output layout.

The DS_10K column of Table 7 is already shipped. `bash scripts/run_ds10k_fix.sh
/path/to/DS_10K_fix` regenerates it in about 16 minutes. A fresh run does not match the
shipped predictions record for record, because vLLM batching perturbs greedy decoding, so
expect 73.0 +- 0.1 rather than exactly 73.05.

## 5. Figures

```bash
cd v1
python scripts/make_figures_3to6.py --out-dir ../figures
python scripts/make_figures_3to6.py --only 3,5          # a subset
```

Figures 3 and 5 are regenerated from the released files; Figure 5 uses the 19,157 records
that carry a measured score (mean 1.09, median 0.68). Figures 4 and 6 are shipped as
published, because the Random-10K control was drawn from a 100k pool that is not part of
this release and its per-source composition cannot be rebuilt.

## 6. Data format

A v1 training record has 9 fields:

| Field | Meaning |
|---|---|
| `instruction`, `input`, `output` | the prompt and the answer |
| `original_file` | source corpus and split, e.g. `BC5CDR_train.json` |
| `task` | `NER`, `QA`, `TE`, `TXTCLASS`, `RE`, `COREF`, `EE` |
| `split` | `train` |
| `mean_diff` | DS score, or a placeholder `0.0` (see below) |
| `source_url` | provenance of the source corpus |
| `score_status` | whether `mean_diff` is a real score |

**`mean_diff` must be read together with `score_status`.** On its own, `0.0` is
ambiguous, because it is also the score of the easiest sample:

| `score_status` | Meaning | `mean_diff` |
|---|---|---|
| `measured` | a real measured score, usable for ranking and statistics | > 0.0 |
| `outside_window` | the answer falls outside the 512-token scoring window, so no score is defined | `0.0` placeholder |
| `unavailable` | never scored, kept in full by the per-source quota | `0.0` placeholder |

Of the 27,673 pool records, 19,157 are `measured`, 1,851 are `outside_window` and 6,665
are `unavailable`. Sorting by `mean_diff` without filtering on `score_status` puts the
placeholders first. Every figure and statistic in the paper uses `measured` records only.

A test record has 8 fields: the same minus `mean_diff` and `score_status`, plus `history`
(two in-context examples per task, used when `shot=2`). A v2 training record adds
`output_legacy` (the same answer in the original string format), `template_id`,
`label_split` and `in_test_split`.

## 7. What the results contain

`results/<model>/{test4800,sci209}/metrics.json` holds `macro`, `n_tasks`, `metric_mode`
and a `per_source` block with the metric used per task. The averages behind Table 7:

| Directory | 319 view | 209 view |
|---|---:|---:|
| `DS_10K_fix` | 73.05 | 72.85 |
| `DS_20K_fix` | 74.49 | 74.44 |
| `DS_All` | 72.29 | 73.22 |
| `LLaMA3-MI` | 74.21 | 74.01 |
| `Random-matched-10K` | 70.75 | 71.37 |
| `Random-10K` | 66.46 | 67.59 |
| `AL-Entropy-10K` | 63.42 | 63.44 |
| `Core-set-10K` | 51.74 | 53.40 |
| `LLaMA3` | 41.46 | 42.77 |
| `BioMistral` | 27.82 | 27.02 |
| `MMEDL3-EnIns` | 21.95 | 21.88 |

`v1/results/DS_10K_fix/` also ships `preds.json` so that column can be recomputed without
a GPU. The other directories ship metrics only.

## 8. Licences

The source corpora keep their original licences, including the non-commercial restriction
of the MLEE corpora; see `docs/SOURCES.md` for each one. Code in this package is released
under the MIT licence.
