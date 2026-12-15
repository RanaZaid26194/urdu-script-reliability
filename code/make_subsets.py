import json
import random
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 20261212


def stratified(items, n_by_task_gold, rng):
    buckets = defaultdict(list)
    for x in items:
        key = (x["task"], x["gold"] if x["task"] == "math" else None)
        buckets[(x["task"],) if x["task"] == "math" else ("nli", x["gold"])].append(x["id"])
    chosen = []
    for key, n in n_by_task_gold.items():
        pool = buckets[key][:]
        rng.shuffle(pool)
        assert len(pool) >= n, (key, len(pool), n)
        chosen.extend(pool[:n])
    return sorted(chosen)


def main():
    items = [json.loads(l) for l in open(DATA / "items.jsonl", encoding="utf-8") if l.strip()]
    rng = random.Random(SEED + 10)
    cot = stratified(items, {("nli", 0): 100, ("nli", 1): 100, ("nli", 2): 100, ("math",): 150}, rng)
    temp = stratified(items, {("nli", 0): 50, ("nli", 1): 50, ("nli", 2): 50, ("math",): 50}, random.Random(SEED + 11))
    json.dump(cot, open(DATA / "cot_ids.json", "w", encoding="utf-8"))
    json.dump(temp, open(DATA / "temp_ids.json", "w", encoding="utf-8"))
    print(f"cot subset {len(cot)} | temp subset {len(temp)}")


if __name__ == "__main__":
    main()
