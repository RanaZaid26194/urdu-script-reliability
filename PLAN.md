# PLAN — Same Question, Different Script

**Working title:** Same Question, Different Script: Per-Item Reliability of Urdu LLM Evaluation Across Perso-Arabic and Roman Orthography

**One-line claim:** Average accuracy hides large per-item instability when the *same* content is written in Urdu script vs. Roman Urdu; the size and direction of the effect depend on task, model size, and quantization.

**Status:** design locked 2026-12-12. Primary target: ACL 2027 Student Research Workshop (deadline ~mid-March 2027, estimate from ACL 2026), arXiv first. **Stretch target:** NAACL 2027 SRW, confirmed direct-submission deadline **2027-01-11** (pre-submission mentorship 2026-11-16 already passed; https://naacl27-srw.github.io/). Only attempt it if the main grid and human subset are done by early January. Fallback: ACL 2027 GEM or C3NLP workshop (Aug 18–19, 2027).

---

## 1. Gap

1. **Aggregate-only Urdu evaluation.** U-MIRAGE (AbjadNLP 2026) compares English / Urdu / Roman Urdu medical QA but reports only mean accuracy. It cannot answer whether the *same items* flip.
2. **A confound in the closest prior work.** U-MIRAGE's public export has 10,755 rows for 7,663 items and the translation loop iterated option **dict keys** instead of values (`for opt in options_en[i]`), so the released "Urdu" variant has Urdu stems but no Urdu option texts. Its Urdu condition therefore mixes scripts; the reported Urdu-vs-Roman gap confounds stem script with option script.
3. **Script is underexplored as a reliability variable.** Urdu benchmarks (UrduBench, RUAB, UrduFactCheck, Qalb, Missed-in-Urdu, UrBLiMP) measure correctness, not within-item stability across orthographies. LLM-evaluator work shows aggregate metrics hide language disparities; we test the same idea *within one language*.
4. **Model-size / quantization evidence is thin.** Prior open-model evidence stops at ~2B parameters and does not isolate quantization. The 3–9B range is what students and low-resource practitioners actually deploy.

**Our controlled manipulation:** hold the item and the instruction fixed; change only the orthography of the *content*. Urdu script vs. Roman Urdu is the clean comparison (same language). English is a reference condition (different language), never used to claim a "script-only" effect.

---

## 2. Research questions

- **RQ1 (instability).** How often does a model's answer change between Urdu script and Roman Urdu on the same item? Does the flip rate exceed what aggregate-accuracy gaps suggest?
- **RQ2 (scale).** Does the flip rate fall with model size (3B → 7–9B)?
- **RQ3 (quantization).** Does 4-bit quantization increase script instability relative to bf16/8-bit at fixed model size?
- **RQ4 (mechanism).** Are flips predicted by (a) tokenizer fertility of the Roman form, (b) lower confidence (NLL) in one script, (c) output-language drift, (d) CoT prompting?
- **RQ5 (task generality).** Does the pattern hold for math word problems (MGSM) and NLI (XNLI)?

---

## 3. Data

| Task | Source | Items used | Gold | Parallel |
|---|---|---|---|---|
| Math | MGSM-Urdu (`nassimjp/mgsm_urdu_final`, test) | 250 (all) | `answer_number` | English + Urdu (native-reviewed) |
| NLI | XNLI (`facebook/xnli`, config `ur`, test) | 1,000 stratified (334/333/333) of 5,010 | 3-way label | English + Urdu, row-aligned (verified: 100% label match, content aligned) |

- XNLI's Urdu is 2018 machine translation and contains spelling noise; treat it as "natural but noisy Urdu," and note it.
- The 1,000-item NLI sample is seeded and released; full 5,010 can be added later if reviewers ask.
- **Not used:** U-MIRAGE's public CSV (lossy, mixed-script, unlabeled). It stays as related work and as the motivating confound.

### Conditions

| Code | Content | Instruction |
|---|---|---|
| EN | English premise/question | English |
| UR | Urdu script (Nastaliq) | English |
| RM | Roman Urdu (transliterated from UR) | English |

Instruction held in English in the main grid to isolate *content* script. A secondary 200-item check uses target-language instructions.

### Roman Urdu generation and validation

- **Full set:** `zaltahir/qwen3.5-0.8b-urdu-romanizer` (Qwen3.5-0.8B + LoRA, trained on 50k Urdu→Roman pairs from Roman-Urdu-Parl; Apache-2.0), greedy decoding, one fixed prompt, cached and resumable (`romanize_offline.py`, `data/roman_cache_qwen35.jsonl`). Google Translate `dt=rm` was the first choice but its public endpoint returned HTTP 429 after ~130 requests; the 132 cached Google texts are kept only as a cross-check, not used in the main grid.
- **Romanizer quality (quantitative):** score generated Roman against **human-written** references on held-out PURUTT pairs (72,771 Urdu↔Roman pairs, CC-BY-4.0, social-media register) with CER/WER after lowercasing and punctuation stripping; report by length bucket. Optional second reference: Dakshina Urdu (4,844 native-romanized sentences, CC-BY-SA-4.0, test-only). Roman Urdu has no standard spelling, so absolute CER is not the target — stability across buckets and comparison to the human subset are.
- **Validation subset:** 150 items (100 NLI + 50 math) hand-written in natural Roman Urdu by the author (native speaker), stored alongside the automatic version.
- **Robustness check:** run the primary analysis on both the automatic and human-written subsets. If the direction/magnitude agree, the result is not an artifact of the romanizer.

---

## 4. Models (free T4, inference only)

| Model (HF id) | Precision | Why |
|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | strong mid-size multilingual |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 4-bit NF4 | different family; ungated mirror of the gated Meta repo |
| `Qwen/Qwen2.5-3B-Instruct` | bf16 **and** 4-bit | size + quantization pair |
| `unsloth/Llama-3.2-3B-Instruct` | bf16 | second small model; ungated mirror |

All four repos are ungated, so the grid needs no HF access approval. Optional fifth: Gemma-2-9B-it (4-bit) if time permits.
Exclude any model used to generate stimuli (none are).

---

## 5. Prompts

- **NLI (direct):** fixed English instruction; "Answer with exactly one word: entailment, contradiction, or neutral."
- **NLI (CoT):** "Think step by step, then end with 'Answer: <label>'."
- **Math (direct):** "Solve the problem. End with 'Answer: <number>'."
- **Math (CoT):** "Show your reasoning, then end with 'Answer: <number>'."
- Greedy decoding (temperature 0) for the main grid; one temperature-0.7 replicate on a 200-item subset to check stochasticity.

---

## 6. Metrics

Per (task, model, prompt, script):

1. **Accuracy** (exact match; NLI label / math number).
2. **Per-item correctness vector** → **flip rate** between UR and RM (and vs. EN); **McNemar exact test**.
3. **Prediction consistency:** fraction of items whose *predicted label* is identical across all three scripts; **Cohen's κ** for each script pair.
4. **Tokenizer fertility:** tokens per word and per character, per model tokenizer, per script; correlate item-level fertility with flips.
5. **Confidence (NLI):** NLL / probability of the correct label token; compare UR vs RM on the same items.
6. **Output-language drift:** Unicode-script detection + lexicon; fraction of outputs in the "wrong" script/language.
7. **CoT effect:** Δaccuracy and Δflip rate (CoT − direct), per model.
8. **Quantization effect:** Δaccuracy and Δflip rate (4-bit − bf16) on Qwen2.5-3B; optionally 7B 8-bit vs 4-bit.

Primary estimand: **UR-vs-RM flip rate** with 95% CI; secondary: accuracy gap. Report both, always.

---

## 7. Hypotheses (pre-registered in this file)

- **H1:** UR-vs-RM aggregate accuracy gap is small (<3 pp), but per-item flip rate is substantial (≥8%).
- **H2:** Flip rate decreases from 3B to 7–9B.
- **H3:** 4-bit quantization increases flip rate relative to bf16 at 3B.
- **H4:** Higher Roman fertility and lower UR confidence predict flips.
- **H5:** CoT reduces flips more than it improves accuracy (or: it does not reduce flips).
- **H6:** The UR-vs-RM pattern is qualitatively similar on math and NLI.

A hypothesis may fail; the paper reports the measured direction, not a predetermined "Roman is worse" story.

---

## 8. Compute and reproducibility

- Kaggle/Colab T4, one GPU per run, `transformers` + `bitsandbytes` (fallback) or `vLLM` (preferred if AWQ kernels work on SM75).
- **Checkpoint every batch** to JSONL keyed by `(model, prompt, script, item_id)`; resume by skipping existing keys. Free sessions and local power cuts must not lose work.
- **Grid budget** (fits free T4): direct prompting on all items (1,000 NLI + 250 math); CoT on a fixed stratified subset of 450 (`data/cot_ids.json`); temperature-0.7 direct replicate on 200 (`data/temp_ids.json`). Per model: 3 scripts × (1,250 direct + 450 CoT) = 5,100 generations; ~1–2 h per model on one T4 in 4-bit, split across sessions by the JSONL checkpoints. The pilot (`data/pilot_ids.json`, 50 items) validates the harness first.
- Pilot and full runs: `tools/kaggle_pilot.ipynb` (dataset upload steps in `KAGGLE.md`); identical scripts run locally on CPU only for mechanical smoke tests.
- All prompts, romanization cache, and raw outputs released; seeds fixed.

---

## 9. Timeline (2026-12-12 → 2027-03)

| Window | Work |
|---|---|
| Dec 12–20 | Data build, romanizer validation, human-validation tool, 50-item pilot on Kaggle |
| Dec 20–Jan 10 | Full grid on Kaggle (checkpointed), automatic metrics |
| Jan 10–Jan 31 | Human-written subset (150 items), re-run, robustness analysis |
| Feb 1–Feb 20 | Mechanism analysis (fertility/NLL/drift), figures, Method → Results |
| Feb 20–Mar 5 | Intro → Abstract, internal review, formatting |
| Mar 5–deadline | Submit to ACL 2027 SRW; post arXiv |
| Fallback | GEM / C3NLP workshop (ACL 2027, Aug 18–19) |

ACL 2027 SRW deadline is not yet posted; ~mid-March is an estimate from the ACL 2026 cycle (2026: March 18).
NAACL 2027 SRW: January 11, 2027 — verified 2026-12-12. Verify the ACL page weekly.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Romanizer quality drives the effect | Human-written 150-item subset; report both; frame as "spelling variance," not "the Roman Urdu language" |
| XNLI Urdu is noisy MT | Primary math set is native-reviewed; report task-wise; note XNLI noise |
| Small effects / null result | The paper is about *instability*, not direction; a null accuracy gap with high flip rate is still a publishable finding |
| T4/vLLM incompatibility | Fallback to transformers + bitsandbytes; test in week 1 |
| Solo author, no advisor | SRW is designed for this; use the SRW mentor program; keep scope tight |
| Reviewer: "reanalysis of U-MIRAGE" | We do not use its data; we cite its confound as motivation and use independent, labeled, parallel data |
| Compute quota | 1,000 NLI items (not 5,010); short outputs; checkpoint/resume |

---

## 11. Non-claims

- We do **not** claim Roman Urdu is inherently harder; the direction is an empirical result.
- We do **not** claim our automatic romanization is the canonical Roman Urdu; it is one fixed operationalization, validated on a human subset.
- We do **not** claim SOTA or a new model; this is a measurement/reliability study.
- We do **not** claim causality from script alone for the EN-vs-UR/RM comparison (language and script co-vary there).

---

## 12. Deliverables

1. Code: data build, romanizer, eval harness, analysis notebooks.
2. Data: 1,250-item parallel EN/UR/RM evaluation set + 150 human-written RM items (license permitting).
3. Paper: 4–8 pages (SRW), Method → Results → Intro → Abstract.
4. arXiv preprint; blog-style summary for the videos' audience.
