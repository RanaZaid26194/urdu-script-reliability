# Same Question, Different Script

**Per-item reliability of Urdu LLM evaluation across Perso-Arabic and Roman orthography**

> Work in progress (last updated 2026-12-15). All 5 model configurations are evaluated
> (28,500 predictions); the human-written Roman Urdu subset is still pending.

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

- **NLI**: 1,000 stratified items from XNLI-Ur (row-aligned with English), 3-way labels.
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
| Qwen2.5-7B-Instruct (4-bit) | 65.5 | 39.2 | 36.5 | 29.6 | 12.8 | 9.2 |
| Llama-3.1-8B-Instruct (4-bit) | 54.6 | 51.1 | 42.7 | 80.0 | 45.2 | 21.2 |
| Qwen2.5-3B-Instruct (4-bit) | 84.8 | 56.3 | 49.0 | 56.8 | 16.4 | 13.2 |
| Qwen2.5-3B-Instruct (16-bit) | 83.3 | 49.6 | 43.7 | 65.6 | 33.6 | 16.4 |
| Llama-3.2-3B-Instruct (16-bit) | 62.0 | 36.1 | 39.3 | 75.6 | 31.6 | 13.2 |

Chain-of-thought, fixed subset (300 NLI / 150 math per script):

| Model (precision) | NLI EN | NLI UR | NLI RM | Math EN | Math UR | Math RM |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct (4-bit) | 77.0 | 57.7 | 52.7 | 94.0 | 66.0 | 34.0 |
| Llama-3.1-8B-Instruct (4-bit) | 69.3 | 13.0* | 33.7 | 86.7 | 42.0 | 18.7 |
| Qwen2.5-3B-Instruct (4-bit) | 73.7 | 48.7 | 41.0 | 84.7 | 34.7 | 13.3 |
| Qwen2.5-3B-Instruct (16-bit) | 77.3 | 47.3 | 44.7 | 85.3 | 44.0 | 18.0 |
| Llama-3.2-3B-Instruct (16-bit) | 61.7 | 43.3 | 46.0 | 81.3 | 32.7 | 17.3 |

\* 77% of Llama-3.1-8B's NLI-UR-CoT rows hit the 384-token cap without ever emitting an answer
(degenerate Urdu-script repetition); counted as incorrect.

Preview takeaways (greedy):

- English beats both Urdu conditions on every task and model.
- UR vs RM: aggregate NLI accuracy is close in some models but per-item flips are real
  (κ 0.06–0.44); no model has κ > 0.5 on NLI direct UR vs RM.
- On math, Roman Urdu is below Urdu script on all five configs, both direct and CoT
  (CoT UR vs RM exact McNemar p < 1e-3 on every model; e.g. Qwen2.5-7B 57-vs-9, Llama-3.1-8B
  44-vs-9, Qwen2.5-3B 4-bit 38-vs-6, Qwen2.5-3B 16-bit 50-vs-11, Llama-3.2-3B 33-vs-10 flips).
- fp16 vs 4-bit at 3B: same qualitative pattern (Roman-Urdu math collapse persists at 16-bit).
- Under CoT, both Qwen models answer Urdu-script prompts in Latin/mixed script 100% of the time;
  Llama-3.2-3B does so on NLI (98%) but not math (0%); Llama-3.1-8B stays in script.

Full statistics for every model × task × prompt × script combination (Wilson CIs, McNemar p,
κ, drift, confidence, flip examples): [`outputs/summary.json`](outputs/summary.json).

**Still to come**: human-written Roman Urdu subset (150 items) to test romanizer robustness.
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
python scripts/verify_paper_numbers.py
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

`data/items.jsonl` contains text derived from XNLI (non-commercial) and MGSM; it is redistributed
here for research reproducibility with the same terms. XNLI's Urdu split is machine-translated
(2018) and noisy; we treat English as the reference ceiling, not 100%. Automatic Roman Urdu is
model-generated (CER 0.175 / WER 0.443 vs. 150 human PURUTT references); the human-written
subset is still pending.

Author: Muhammad Zaid Mehmood (GitHub: [RanaZaid26194](https://github.com/RanaZaid26194))
