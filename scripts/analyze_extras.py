# nli only: 1 word answers so the old length caps never touched these
# python scripts/analyze_extras.py <noise outputs folder>
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOISE = Path(sys.argv[1])


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else None


def acc(d):
    return 100 * sum(bool(r["correct"]) for r in d.values()) / len(d)


def flip(a, b):
    ids = a.keys() & b.keys()
    return 100 * sum(bool(a[i]["correct"]) != bool(b[i]["correct"]) for i in ids) / len(ids)


models = sorted({p.name.split("_t07")[0].split("_urinstr")[0] for p in NOISE.iterdir()})
print("## Sampling noise, NLI, T=0.7, 3 seeds (flip %)\n\n|model|within UR|within RM|UR vs RM|\n|-|-|-|-|")
for m in models:
    runs = {s: [load(NOISE / f"{m}_t07_s{k}" / f"nli__{s}__direct.jsonl") for k in (1, 2, 3)] for s in ("ur", "roman")}
    if not all(all(v) for v in runs.values()):
        continue
    w = {s: sum(flip(a, b) for a, b in itertools.combinations(v, 2)) / 3 for s, v in runs.items()}
    cross = sum(flip(a, b) for a, b in zip(runs["ur"], runs["roman"])) / 3
    print(f"|{m}|{w['ur']:.1f}|{w['roman']:.1f}|{cross:.1f}|")

print("\n## English vs native instructions, NLI, greedy\n")
print("|model|UR en-instr|UR native|RM en-instr|RM native|flip en-instr|flip native|\n|-|-|-|-|-|-|-|")
for m in models:
    a = [load(ROOT / "outputs" / m / f"nli__{s}__direct.jsonl") for s in ("ur", "roman")]
    b = [load(NOISE / f"{m}_urinstr" / f"nli__{s}__direct.jsonl") for s in ("ur", "roman")]
    if not all(a + b) or any(len(x) < 1000 for x in b):
        print(f"|{m}|not finished||||||")
        continue
    print(f"|{m}|{acc(a[0]):.1f}|{acc(b[0]):.1f}|{acc(a[1]):.1f}|{acc(b[1]):.1f}|{flip(*a):.1f}|{flip(*b):.1f}|")
