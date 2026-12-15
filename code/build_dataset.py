import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 20261212
LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
MIN_URDU_FRAC = 0.9


def arabic_frac(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "\u0600" <= c <= "\u06FF") / len(letters)


def load_xnli():
    ur = pq.read_table(DATA / "xnli_ur_test.parquet")
    en = pq.read_table(DATA / "xnli_en_test.parquet")
    assert ur.num_rows == en.num_rows == 5010
    assert all(ur["label"][i].as_py() == en["label"][i].as_py() for i in range(ur.num_rows))
    return ur, en


def stratified_indices(labels, counts, rng):
    buckets = {k: [] for k in counts}
    for i, y in enumerate(labels):
        buckets[y].append(i)
    chosen = []
    for k, n in counts.items():
        pool = buckets[k][:]
        rng.shuffle(pool)
        assert len(pool) >= n, (k, len(pool), n)
        chosen.extend(pool[:n])
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", type=int, default=1000)
    ap.add_argument("--math", type=int, default=250)
    args = ap.parse_args()

    ur, en = load_xnli()
    # XNLI's Urdu translation left ~10% of fields in Roman script; drop them.
    cand = [i for i in range(ur.num_rows)
            if arabic_frac(ur["premise"][i].as_py()) >= MIN_URDU_FRAC
            and arabic_frac(ur["hypothesis"][i].as_py()) >= MIN_URDU_FRAC]
    labels = [ur["label"][i].as_py() for i in range(ur.num_rows)]
    base = args.nli // 3
    counts = {0: base + (args.nli - 3 * base if args.nli % 3 > 0 else 0), 1: base, 2: base}
    rng = random.Random(SEED)
    pos = stratified_indices([labels[i] for i in cand], counts, rng)
    nli_idx = [cand[p] for p in pos]

    items = []
    for i in nli_idx:
        items.append({
            "id": f"nli-{i:04d}",
            "task": "nli",
            "source": "xnli",
            "gold": labels[i],
            "en": {"premise": en["premise"][i].as_py(), "hypothesis": en["hypothesis"][i].as_py()},
            "ur": {"premise": ur["premise"][i].as_py(), "hypothesis": ur["hypothesis"][i].as_py()},
            "roman": {"premise": "", "hypothesis": ""},
            "meta": {"orig_index": i, "label_name": LABELS[labels[i]],
                     "script_purity": round(min(arabic_frac(ur["premise"][i].as_py()),
                                                arabic_frac(ur["hypothesis"][i].as_py())), 3)},
        })

    mg = pq.read_table(DATA / "mgsm_urdu_test.parquet")
    assert mg.num_rows == 250
    for i in range(min(args.math, mg.num_rows)):
        gold = mg["answer_number"][i].as_py()
        if isinstance(gold, float) and gold.is_integer():
            gold = int(gold)
        items.append({
            "id": f"math-{i:03d}",
            "task": "math",
            "source": "mgsm",
            "gold": gold,
            "en": {"question": mg["question"][i].as_py()},
            "ur": {"question": mg["urdu_question"][i].as_py()},
            "roman": {"question": ""},
            "meta": {"orig_index": i},
        })

    # human-written Roman Urdu validation subset: 100 NLI + 50 math
    hrng = random.Random(SEED + 1)
    nli_items = [x for x in items if x["task"] == "nli"]
    math_items = [x for x in items if x["task"] == "math"]
    h_nli = stratified_indices([x["gold"] for x in nli_items], {0: 34, 1: 33, 2: 33}, hrng)
    human_ids = {nli_items[i]["id"] for i in h_nli}
    human_ids |= {x["id"] for x in hrng.sample(math_items, 50)}
    for x in items:
        if x["id"] in human_ids:
            x["meta"]["human_validation"] = True

    # pilot: 30 NLI + 20 math
    prng = random.Random(SEED + 2)
    pilot_ids = [x["id"] for x in prng.sample(nli_items, 30)] + [x["id"] for x in prng.sample(math_items, 20)]

    with open(DATA / "items.jsonl", "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    human = [{k: x[k] for k in ("id", "task", "en", "ur", "meta")} | {"roman_human": dict.fromkeys(x["ur"], "")}
             for x in items if x["id"] in human_ids]
    with open(DATA / "human_sample.json", "w", encoding="utf-8") as f:
        json.dump(human, f, ensure_ascii=False, indent=2)

    with open(DATA / "pilot_ids.json", "w", encoding="utf-8") as f:
        json.dump(pilot_ids, f)

    print(f"wrote {len(items)} items: {len(nli_items)} NLI, {len(math_items)} math")
    print(f"human subset: {len(human)} | pilot: {len(pilot_ids)}")


if __name__ == "__main__":
    main()
