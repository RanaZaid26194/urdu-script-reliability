# Item audit v2 (1,250 items: 1,000 NLI + 250 math)

Script: `scripts/audit_items.py` (writes `data/audit_flags.json`). Confirmed list: `data/audit_confirmed.json`.

## What was done

1. Automatic checks on all 2,250 fields (2,000 NLI fields and 250 math questions): non Urdu letters, Pashto function words, Arabic heh, other scripts, repeated words, length outliers, numbers missing in Urdu, Roman Urdu sanity checks, same English with different Urdu.
2. Alignment check: IBM Model 1 trained on the data itself, both directions, scored on held out folds. To test it, 200 random fields were given the Urdu of a different field. It caught 99% of them (alignment rank at least 0.05 or a length outlier). Real fields flagged by it: 124.
3. Reading: every field flagged by the alignment check, every field with a severity 3 signal, and the 5 math questions flagged for missing numbers.
4. Random sample: 100 NLI fields drawn from the 1,835 unflagged ones and read in full.

## Gross defects: 18 NLI items (1.8% of 1,000)

| type | n | ids |
|---|---|---|
| Urdu unrelated to the English | 5 | nli-1393, 1506, 1932, 2459, 4867 |
| Urdu field is Pashto | 12 | nli-1355, 1397, 2320, 2592, 2618, 2667, 3489, 3546, 4418, 4442, 4448, 4936 |
| Urdu truncated to a fragment | 1 | nli-3793 |

Labels: 8 contradiction, 5 entailment, 5 neutral. Subsets: 5 in CoT, 4 in temperature, 2 in the human 150 (nli-2459, nli-3546).

This replaces the earlier count of 15. The new ones are nli-4867 (misaligned), nli-1355 (Pashto, missed by the first letter check) and nli-3793 (truncated).

## Residual risk

- In the random sample of 100 unflagged NLI fields: 0 gross defects. Upper 95% bound for the unflagged fields is about 3.6% (exact binomial), which is a ceiling, not an estimate.
- Pashto and other scripts are checked on all 2,250 fields by rule, not by sample.
- By my reading, about 18 of the 100 sampled fields have a translation that changes the meaning or is garbled (95% interval about 12% to 27%). That is ordinary machine translation noise in XNLI-Ur, not a defect we can remove by replacing a few items. The paper already calls XNLI-Ur noisy. A sentence about this rate would strengthen it.
- The alignment test used random swaps. Real misalignments that happen to be topically close could be harder to catch.
- I read Urdu well but not perfectly. Treat "read and fine" as "no problem I could see".

## Aligned but meaning altered (15 fields, not replaced)

nli-0022 p, 0012 p, 0600 h (sibling became child), 1072 h (expensive became priceless), 1082 h (truncated word), 1143 h (fifteenth became fifth), 1342 p (garbled spelling), 1487 h (23rd became 22nd), 2270 p (garbled), 2510 p (between 8 and 12 sessions garbled), 2908 h, 3816 p (parts dropped), 4233 p, 4411 h (street sweeper became sweat), 4586 h.

## Romanization (automatic romanizer)

- Arabic script left inside the Roman text: nli-0957, nli-1215, nli-1216, nli-2441.
- nli-0147 hypothesis: "U2s" became "users".
- math-147, math-183, math-210: already in the paper (numeral preservation 247/250).

## Math (250 questions)

All numbers are preserved. The 5 questions flagged for missing numbers (math-023, 089, 093, 095, 106) were read: times written as "1 بجے", "all 3 boxes" written as "تینوں", and decimals. No quantity is changed. I did not read the other math questions line by line.
