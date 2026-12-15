import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)


def norm(s):
    s = s.lower()
    s = s.replace("۔", " ").replace("،", " ")
    s = PUNCT.sub(" ", s)
    return " ".join(s.split())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    ref_n = ref.replace(" ", "")
    hyp_n = hyp.replace(" ", "")
    return edit_distance(ref_n, hyp_n) / max(1, len(ref_n))


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h) / max(1, len(r))


def load_refs(path):
    t = pq.read_table(path)
    refs = defaultdict(list)
    for ur, rom in zip(t["Urdu"].to_pylist(), t["Roman_Urdu"].to_pylist()):
        if ur and rom:
            refs[norm(ur)].append(norm(rom))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="jsonl with {ur, pred}")
    ap.add_argument("--refs", default=str(ROOT / "data" / "purutt.parquet"))
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    refs = load_refs(args.refs)
    rows, missed = [], 0
    for line in open(args.pred, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        cand = refs.get(norm(r["ur"]))
        if not cand:
            missed += 1
            continue
        p = norm(r["pred"])
        scores = [(cer(c, p), wer(c, p)) for c in cand]
        rows.append({"ur": r["ur"], "pred": r["pred"], "refs": len(cand),
                     "cer_min": min(x[0] for x in scores), "wer_min": min(x[1] for x in scores),
                     "cer_mean": statistics.mean(x[0] for x in scores),
                     "wer_mean": statistics.mean(x[1] for x in scores),
                     "words": len(r["ur"].split())})

    if not rows:
        print(f"no overlapping pairs (missed={missed})")
        return
    buckets = {"1-8w": [], "9-20w": [], "21+w": []}
    for r in rows:
        buckets["1-8w" if r["words"] <= 8 else "9-20w" if r["words"] <= 20 else "21+w"].append(r)

    def agg(rs):
        return {"n": len(rs),
                "cer_min": statistics.mean(x["cer_min"] for x in rs),
                "cer_mean": statistics.mean(x["cer_mean"] for x in rs),
                "wer_min": statistics.mean(x["wer_min"] for x in rs),
                "wer_mean": statistics.mean(x["wer_mean"] for x in rs)}

    out = {"overall": agg(rows), **{k: agg(v) for k, v in buckets.items() if v}, "missed": missed}
    print(f"scored {len(rows)} pairs (missed {missed})")
    for k, v in out.items():
        if k == "missed":
            continue
        print(f"  {k:8} n={v['n']:5} CERmin={v['cer_min']:.3f} CERmean={v['cer_mean']:.3f} WERmin={v['wer_min']:.3f} WERmean={v['wer_mean']:.3f}")
    worst = sorted(rows, key=lambda x: -x["cer_min"])[:5]
    print("\nworst 5:")
    for w in worst:
        print(f"  {w['cer_min']:.2f} | {w['ur'][:70]} -> {w['pred'][:70]}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
