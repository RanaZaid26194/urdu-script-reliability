# Same Question, Different Script

**Per-item reliability of Urdu LLM evaluation across Perso-Arabic and Roman orthography**

> Work in progress (last updated 2026-12-23). All 5 model configurations are evaluated
> (28,500 predictions) on the audited item set, plus 750 predictions on a 150-item subset with
> Roman Urdu written by hand.

## What this is

Urdu can be written in Perso-Arabic script (the standard) or in Roman Urdu (Latin letters, the way
people type on phones). Benchmarks normally report one aggregate score per script. We ask whether
the **same item** gets the **same answer** when only its orthography changes.

Content and instruction are held fixed; only the script of the Urdu content varies:

| Condition | Content | Instruction |
|---|---|---|
| EN | English | English |
| UR | Urdu (Perso-Arabic) | English |
| RM | Roman Urdu | English |

- **NLI**: 1,000 stratified items from XNLI-Ur (row-aligned with English), 3-way labels. 18 items with a
  broken Urdu field were replaced before the final runs, see [data/audit_report.md](data/audit_report.md).
- **Math**: all 250 test items from MGSM-Urdu (grade-school word problems).
- **Prompt styles**: direct (one-word / one-number answer) and chain-of-thought, plus a
  temperature-0.7 replicate on a fixed 200-item subset. Greedy decoding (T=0) otherwise.
- **Metrics**: accuracy with Wilson 95% CI; per-item answer flips between scripts; exact McNemar
  test; Cohen's κ; prediction agreement; output-script drift; mean token log-probability
  (confidence); tokenizer fertility.

Pre-registered hypotheses H1–H6 and the full design: [PLAN.md](PLAN.md).

## Results so far (greedy, % accuracy)

Direct prompt, all 1,000 NLI / 250 math items per script:

| Model (precision) | NLI EN | NLI UR | NLI RM | Math EN | Math UR | Math RM |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct (4-bit) | 65.5 | 39.3 | 36.5 | 29.6 | 12.8 | 9.2 |
| Llama-3.1-8B-Instruct (4-bit) | 54.9 | 51.4 | 42.7 | 80.0 | 45.2 | 21.2 |
| Qwen2.5-3B-Instruct (4-bit) | 84.5 | 56.1 | 49.4 | 56.8 | 16.4 | 13.2 |
| Qwen2.5-3B-Instruct (16-bit) | 83.2 | 50.0 | 43.7 | 65.6 | 33.6 | 16.4 |
| Llama-3.2-3B-Instruct (16-bit) | 62.1 | 36.4 | 39.5 | 75.2 | 30.8 | 14.8 |


Chain-of-thought, fixed subset (300 NLI / 150 math per script):

| Model (precision) | NLI EN | NLI UR | NLI RM | Math EN | Math UR | Math RM |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct (4-bit) | 75.7 | 57.7 | 54.0 | 94.0 | 66.0 | 34.0 |
| Llama-3.1-8B-Instruct (4-bit) | 70.0 | 13.3* | 34.0 | 86.7 | 42.0 | 18.7 |
| Qwen2.5-3B-Instruct (4-bit) | 74.7 | 49.3 | 40.7 | 84.7 | 34.7 | 13.3 |
| Qwen2.5-3B-Instruct (16-bit) | 78.0 | 47.0 | 45.7 | 85.3 | 44.0 | 18.0 |
| Llama-3.2-3B-Instruct (16-bit) | 60.3 | 42.7 | 43.3 | 81.3 | 31.3 | 16.0 |


\* 77% of Llama-3.1-8B's NLI-UR-CoT rows hit the 384-token cap without ever emitting an answer
(degenerate Urdu-script repetition); counted as incorrect.

Preview takeaways (greedy):

- English is higher than both Urdu conditions in every model × task × prompt cell, and the
  gap is significant (McNemar p < 0.01) in 39 of 40 cells; the exception is Llama-3.1-8B on
  NLI direct (UR 51.4 vs. EN 54.9, p = 0.06).
- UR vs RM: aggregate NLI accuracy is close in some models but per-item flips are real
  (5.2–40.9% direct; chance-corrected κ_lab 0.16–0.45); no model has κ > 0.5 on NLI direct UR vs RM.
- On math, Roman Urdu is below Urdu script on all five configs, both direct and CoT
  (CoT UR vs RM exact McNemar p < 1e-3 on every model; e.g. Qwen2.5-7B 57-vs-9, Llama-3.1-8B
  44-vs-9, Qwen2.5-3B 4-bit 38-vs-6, Qwen2.5-3B 16-bit 50-vs-11, Llama-3.2-3B 32-vs-9 UR→RM flips).
  The math gap is not CoT-specific: both Llama models also show it under direct prompting
  (Llama-3.1-8B 24.0 vs. 23.3 pp, Llama-3.2-3B 16.0 vs. 15.3 pp).
- fp16 vs 4-bit at 3B: same qualitative pattern (the Roman-Urdu math gap persists at 16-bit:
  Qwen2.5-3B 16-bit math CoT 18.0 vs. 44.0 UR accuracy, p = 4.6e-7).
- Under CoT, both Qwen models answer Urdu-script prompts in Latin/mixed script 100% of the time;
  Llama-3.2-3B does so on NLI (97.3%) but not math (0%); Llama-3.1-8B stays in script.

Full statistics for every model × task × prompt × script combination (Wilson CIs, McNemar p,
κ, drift, confidence, flip examples): [`outputs/summary.json`](outputs/summary.json).

**Hand-written Roman Urdu (150 items, direct prompting)**: written by a native speaker (the first author), following the
Urdu as displayed. UR vs hand-written RM flip rate is 24.0% on NLI and 29.6% on math (automatic RM: 21.2% and 27.2%
on the same items); the two Roman Urdu versions of the same content disagree on 19.6% (NLI) and 19.2% (math) of
items. Results: [`outputs_human/`](outputs_human/), text: [`data/items_human.jsonl`](data/items_human.jsonl), analysis:
`scripts/human_analysis.py`. A native speaker also flagged translation errors in the source data:
[`data/translation_errors_native.json`](data/translation_errors_native.json).
A paper draft (LaTeX + Word) is in [`paper/`](paper/).

## Layout

```
code/
  build_dataset.py     stratified XNLI-Ur + MGSM-Urdu sample -> data/items.jsonl
  prompts.py           prompts, answer parsers, script detector
  romanize.py          Google dt=rm romanizer (rate-limited; kept only as cross-check)
  romanize_offline.py  Qwen3.5-0.8B romanizer, batched, cached, resumable
  eval_romanizer*.py   CER/WER of generated Roman Urdu against human references (PURUTT)
  run_eval.py          transformers + bitsandbytes inference harness, JSONL checkpoints
  analyze.py           accuracy + Wilson CI, McNemar, kappa, drift, confidence, flip examples
  tokenizer_stats.py   tokens/word and tokens/char per script per tokenizer
  make_subsets.py      builds the fixed CoT (450) and temperature (200) subsets
  make_tables.py       paper tables from summary.json
  build_annotator.py   builds tools/annotate.html for the 150-item human subset
  apply_human.py       merges the annotator export into data/items_human.jsonl
  test_prompts.py      unit tests for parsers and script detection
scripts/
  verify_paper_numbers.py  recomputes every number in the paper from outputs/summary.json and raw JSONL
  review2_analysis.py      recomputes the second-review investigations (A2 numeral check, A3 parser
                           audit, A4 noise floor, A5 same-subset direct, A6 bootstrap CIs + Holm)
  review2_stats.json       saved output of review2_analysis.py
data/
  items.jsonl          1,250 items with en / ur / roman fields
  pilot_ids.json (50), cot_ids.json (450), temp_ids.json (200)
  purutt_eval.json     150 PURUTT human Urdu-Roman pairs (romanizer validation)
  human_sample.json    150-item annotation template (100 NLI + 50 math)
tools/
  annotate.html        mobile annotator for hand-written Roman Urdu
  kaggle_grid.ipynb    single-commit Kaggle notebook running the whole grid
  kaggle_pilot.ipynb   earlier pilot notebook
  make_*.py            generators for the notebooks above
outputs/
  <model_slug>/<task>__<script>__<prompt>.jsonl   per-row generations
  summary.json         all groups and pairwise contrasts
  tokenizer_stats.json fertility per tokenizer per script
outputs_pilot/
  outputs/romanizer_purutt.jsonl   romanizer predictions on the 150 PURUTT pairs (CER/WER check)
paper/
  main.tex             ACL-format paper source (draft)
  main.pdf             compiled draft
  Same_Question_Different_Script.docx   Word version, rebuilt from main.tex by build_docx.py
  build_docx.py        main.tex + refs.bib -> docx (standard library only)
  refs.bib, acl.sty, acl_natbib.bst     bibliography and ACL style
```

## Reproducing

```bash
pip install -r requirements.txt
python code/test_prompts.py                                  # parser/script-detector tests

# Romanize Urdu -> Roman Urdu (GPU; or omit --device for CPU)
python code/romanize_offline.py --device cuda --dtype float16 --batch-size 32

# Run a model (4/8/16-bit) over the grid; resumes from JSONL checkpoints
python code/run_eval.py --model Qwen/Qwen2.5-3B-Instruct --bits 4 --out-dir outputs

# Aggregate everything into outputs/summary.json
python code/analyze.py --out-dir outputs --json-out outputs/summary.json

# Tokenizer fertility
python code/tokenizer_stats.py

# Recompute every number reported in paper/main.tex from the released outputs
python -X utf8 scripts/verify_paper_numbers.py               # must end: 0 mismatches

# Recompute the second-review investigations (A2-A6)
python -X utf8 scripts/review2_analysis.py
```

The full grid (5 model configs, 5,700 generations each) was run on free Kaggle T4
notebooks; `tools/kaggle_grid.ipynb` is the self-contained Run-All notebook.

## Data, models, attribution

| Source | Use | License |
|---|---|---|
| XNLI-Ur test (`facebook/xnli`, config `ur`) | NLI items | CC BY-NC 4.0 |
| MGSM-Urdu (`nassimjp/mgsm_urdu_final`, test) | math items | Apache-2.0 |
| PURUTT | human Urdu–Roman reference pairs | CC-BY-4.0 |
| `zaltahir/qwen3.5-0.8b-urdu-romanizer` | Urdu→Roman Urdu generation | Apache-2.0 |

`data/items.jsonl` contains text derived from XNLI and MGSM and is redistributed for research
reproducibility. Third-party datasets retain the terms of their original releases; check the
upstream dataset cards for the authoritative license of each source. Roman Urdu in `items.jsonl`
is automatically generated (Qwen3.5-0.8B romanizer; CER 0.175 / WER 0.443 vs. 150 human PURUTT
references); a 150-item subset with Roman Urdu written by hand by one native speaker checks this (see the paper), but
claims about RM still apply to a small number of romanization conventions.

Author: Muhammad Zaid Mehmood (GitHub: [RanaZaid26194](https://github.com/RanaZaid26194))
