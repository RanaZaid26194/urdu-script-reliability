import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1) if math.comb(n, i) / 2 ** n <= pk + 1e-12))


def mcnemar(b01, b10):
    n = b01 + b10
    return {"b01": b01, "b10": b10, "p": binom_two_sided(min(b01, b10), n)}


def cohen_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    labels = set(a for a, _ in pairs) | set(b for _, b in pairs)
    pe = sum((sum(1 for a, _ in pairs if a == l) / n) * (sum(1 for _, b in pairs if b == l) / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def load_rows(out_dir):
    rows = []
    for p in sorted(Path(out_dir).glob("**/*.jsonl")):
        if p.parent.name == "tokenizer":
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if {"model", "task", "script", "prompt", "id"} <= row.keys():
                    rows.append(row)
    return rows


def key(r):
    return (r.get("model"), r.get("bits"), r.get("run", "greedy"), r["task"], r["prompt"], r["script"], r["id"])


def summarize(rows, items, human_ids):
    by = defaultdict(dict)
    for r in rows:
        by[key(r)[:6]][r["id"]] = r

    groups = {}
    for k, d in sorted(by.items()):
        model, bits, run, task, prompt, script = k
        n = len(d)
        k_correct = sum(v["correct"] for v in d.values())
        lo, hi = wilson(k_correct, n)
        drift = sum(1 for v in d.values() if v.get("out_script") not in ("none", None) and v.get("out_script") != ("arabic" if script == "ur" else "latin" if script == "en" else "latin"))
        lps = [v["logprob_mean"] for v in d.values() if v.get("logprob_mean") is not None]
        h = [v for i, v in d.items() if i in human_ids]
        groups[f"{model}|{bits}|{run}|{task}|{prompt}|{script}"] = {
            "model": model, "bits": bits, "run": run, "task": task, "prompt": prompt, "script": script,
            "n": n, "acc": k_correct / n if n else None, "ci": [lo, hi],
            "out_script_drift": (drift / n if n else None) if prompt != "direct" else None,
            "conf_mean": sum(lps) / len(lps) if lps else None,
            "parse_fail": sum(1 for v in d.values() if v.get("pred") is None) / n if n else None,
            "human_n": len(h), "human_acc": (sum(v["correct"] for v in h) / len(h)) if h else None,
        }

    contrasts = {}
    seen = defaultdict(set)
    for model, bits, run, task, prompt, script in by:
        seen[(model, bits, run, task, prompt)].add(script)
    for (model, bits, run, task, prompt), scripts in sorted(seen.items()):
        for a, b in combinations(sorted(scripts), 2):
            da, db = by[(model, bits, run, task, prompt, a)], by[(model, bits, run, task, prompt, b)]
            ids = sorted(set(da) & set(db))
            if not ids:
                continue
            b01 = sum(1 for i in ids if db[i]["correct"] and not da[i]["correct"])
            b10 = sum(1 for i in ids if da[i]["correct"] and not db[i]["correct"])
            kappa = cohen_kappa([(da[i]["pred"], db[i]["pred"]) for i in ids if da[i]["pred"] is not None and db[i]["pred"] is not None])
            examples = [{"id": i, "gold": da[i]["gold"], "pred_a": da[i]["pred"], "pred_b": db[i]["pred"],
                         "out_a": da[i]["output"][:300], "out_b": db[i]["output"][:300]}
                        for i in ids if da[i]["pred"] != db[i]["pred"]][:10]
            lp_pairs = [(da[i]["logprob_mean"], db[i]["logprob_mean"]) for i in ids
                        if da[i].get("logprob_mean") is not None and db[i].get("logprob_mean") is not None]
            contrasts[f"{model}|{bits}|{run}|{task}|{prompt}|{a}-vs-{b}"] = {
                "model": model, "bits": bits, "run": run, "task": task, "prompt": prompt, "a": a, "b": b, "n": len(ids),
                "acc_a": sum(da[i]["correct"] for i in ids) / len(ids),
                "acc_b": sum(db[i]["correct"] for i in ids) / len(ids),
                "flips_a_right_b_wrong": b10, "flips_a_wrong_b_right": b01,
                "flip_rate": (b01 + b10) / len(ids),
                "pred_agreement": sum(1 for i in ids if da[i]["pred"] == db[i]["pred"]) / len(ids),
                "conf_a": sum(x for x, _ in lp_pairs) / len(lp_pairs) if lp_pairs else None,
                "conf_b": sum(y for _, y in lp_pairs) / len(lp_pairs) if lp_pairs else None,
                "conf_diff": sum(y - x for x, y in lp_pairs) / len(lp_pairs) if lp_pairs else None,
                "mcnemar": mcnemar(b01, b10), "pred_kappa": kappa, "examples": examples,
            }
    return groups, contrasts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--items", default=str(DATA / "items.jsonl"))
    ap.add_argument("--json-out", default=str(ROOT / "outputs" / "summary.json"))
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    task_of = {x["id"]: x["task"] for x in items}
    human_ids = {x["id"] for x in items if x.get("meta", {}).get("human_validation")}
    rows = load_rows(args.out_dir)
    rows = [r for r in rows if r.get("id") in task_of]

    groups, contrasts = summarize(rows, items, human_ids)
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"groups": groups, "contrasts": contrasts}, f, ensure_ascii=False, indent=2)

    print(f"{len(rows)} predictions, {len(groups)} combos, {len(contrasts)} contrasts -> {args.json_out}\n")
    print(f"{'model':22} {'bit':>3} {'run':6} {'task':5} {'prompt':6} {'script':6} {'n':>5} {'acc':>6} {'95% CI':>15} {'drift':>6} {'conf':>6} {'human':>6}")
    for g in groups.values():
        ci = f"[{g['ci'][0]:.2f},{g['ci'][1]:.2f}]" if g["n"] else ""
        acc = f"{g['acc']:.3f}" if g["acc"] is not None else "-"
        hum = f"{g['human_n']}:{g['human_acc']:.2f}" if g["human_n"] and g["human_acc"] is not None else "-"
        drift = f"{g['out_script_drift']:.2f}" if g["out_script_drift"] is not None else "-"
        conf = f"{g['conf_mean']:.2f}" if g["conf_mean"] is not None else "-"
        print(f"{g['model'][:22]:22} {g['bits']:>3} {g['run']:6} {g['task']:5} {g['prompt']:6} {g['script']:6} {g['n']:>5} {acc:>6} {ci:>15} {drift:>6} {conf:>6} {hum:>6}")

    if contrasts:
        print(f"\n{'contrast':62} {'n':>5} {'acc_a':>6} {'acc_b':>6} {'a>b':>4} {'b>a':>4} {'p':>8} {'kappa':>6}")
        for c in contrasts.values():
            kappa = f"{c['pred_kappa']:.2f}" if c["pred_kappa"] is not None else "-"
            name = f"{c['model'][:16]} {c['bits']}b {c['run']} {c['task']} {c['prompt']} {c['a']}/{c['b']}"
            print(f"{name:62} {c['n']:>5} {c['acc_a']:.3f} {c['acc_b']:.3f} {c['flips_a_right_b_wrong']:>4} {c['flips_a_wrong_b_right']:>4} {c['mcnemar']['p']:>8.4f} {kappa:>6}")


if __name__ == "__main__":
    main()
