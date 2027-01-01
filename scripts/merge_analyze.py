"""Merge the still-valid old rows with the rerun, then rebuild the tables.

python scripts/merge_analyze.py --v2 outputs_v2 --old outputs outputs_human outputs_new_models
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from analyze import cohen_kappa, mcnemar, wilson

FULL = {("greedy", "nli", "direct"): 1000, ("greedy", "math", "direct"): 250, ("greedy", "nli", "cot"): 300,
        ("greedy", "math", "cot"): 150, ("t07", "nli", "direct"): 150, ("t07", "math", "direct"): 50,
        ("human", "nli", "direct"): 100, ("human", "math", "direct"): 50}
CAPS = {("nli", "cot"): 1024, ("math", "direct"): 1024, ("math", "cot"): 1024}


def read(folder, old):
    folder = Path(folder)
    for p in sorted(folder.rglob("*.jsonl")):
        if "smoke" in p.parts:
            continue
        d = p.parent.name
        run = "t07" if d.endswith("_t07") else "human" if d.endswith("_human") or "outputs_human" in p.parts else "greedy"
        if d.endswith(("_urinstr", "_s1", "_s2", "_s3")):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            # old rows only count for 1 word nli, everything else got cut off or has the old roman text
            if old:
                ok = r["task"] == "nli" and r["prompt"] == "direct"
                ok = ok and (r["script"] in ("en", "ur") or run == "human")
                if not ok:
                    continue
            yield (r["model"], r["bits"], run, r["task"], r["prompt"], r["script"]), r


def holm(ps):
    order, adj, top = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = top
    return adj


def boot(flags, n_boot=10000):
    rng, n = random.Random(1), len(flags)
    p = sum(flags) / n
    s = sorted(sum(rng.random() < p for _ in range(n)) / n for _ in range(n_boot))
    return s[int(.025 * n_boot)], s[int(.975 * n_boot)]


def pair(a, b):
    ids = sorted(a.keys() & b.keys())
    ab = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    ba = sum(b[i]["correct"] and not a[i]["correct"] for i in ids)
    flags = [bool(a[i]["correct"]) != bool(b[i]["correct"]) for i in ids]
    if a[ids[0]]["task"] == "nli":
        k = cohen_kappa([(a[i]["pred"], b[i]["pred"]) for i in ids])
    else:
        k = cohen_kappa([(bool(a[i]["correct"]), bool(b[i]["correct"])) for i in ids])
    return {"n": len(ids), "a_only": ab, "b_only": ba, "flip": sum(flags) / len(ids), "ci": boot(flags),
            "kappa": k, "p": mcnemar(ab, ba)["p"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default=str(ROOT / "outputs_v2"))
    ap.add_argument("--old", nargs="*", default=[str(ROOT / "outputs"), str(ROOT / "outputs_human")])
    ap.add_argument("--out", default=str(ROOT / "results_v2"))
    args = ap.parse_args()

    cells = {}
    for folder, old in [(f, True) for f in args.old] + [(args.v2, False)]:
        for key, r in read(folder, old):
            cells.setdefault(key, {})[r["id"]] = r
    models = sorted({k[:2] for k in cells})

    missing, capped, acc, tests = [], [], [], []
    for m, b in models:
        name = f"{m.split('/')[-1]} {b}bit"
        for (run, task, prompt), full in FULL.items():
            scripts = ("roman",) if run == "human" else ("en", "ur", "roman")
            got = {s: cells.get((m, b, run, task, prompt, s), {}) for s in scripts}
            for s, d in got.items():
                if len(d) < full:
                    missing.append(f"{name} {run} {task} {prompt} {s}: {len(d)}/{full}")
                if not d:
                    continue
                k = sum(bool(r["correct"]) for r in d.values())
                acc.append((name, run, task, prompt, s, len(d), 100 * k / len(d), *[100 * x for x in wilson(k, len(d))]))
                if (task, prompt) in CAPS:
                    c = sum(r.get("hit_cap", (r.get("n_gen_tokens") or 0) >= CAPS[task, prompt]) for r in d.values())
                    if c:
                        capped.append(f"{name} {run} {task} {prompt} {s}: {100 * c / len(d):.1f}%")
            ur = cells.get((m, b, "greedy" if run == "human" else run, task, prompt, "ur"), {})
            rm = got.get("roman", {})
            if run in ("greedy", "human") and ur.keys() & rm.keys():
                tests.append({"model": name, "run": run, "task": task, "prompt": prompt, **pair(ur, rm)})

    for run in ("greedy", "human"):  # holm inside each family
        sub = [t for t in tests if t["run"] == run]
        for t, p in zip(sub, holm([t["p"] for t in sub])):
            t["p_holm"] = p

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["## Accuracy (%)", "", "|model|run|task|prompt|script|n|acc|95% CI|", "|-|-|-|-|-|-|-|-|"]
    md += [f"|{a[0]}|{a[1]}|{a[2]}|{a[3]}|{a[4]}|{a[5]}|{a[6]:.1f}|{a[7]:.1f} to {a[8]:.1f}|" for a in acc]
    md += ["", "## UR vs Roman", "", "|model|run|task|prompt|n|UR only|RM only|flip %|95% CI|kappa|p|p Holm|", "|-" * 12 + "|"]
    for t in tests:
        k = "-" if t["kappa"] is None or math.isnan(t["kappa"]) else f"{t['kappa']:.2f}"
        md.append(f"|{t['model']}|{t['run']}|{t['task']}|{t['prompt']}|{t['n']}|{t['a_only']}|{t['b_only']}|"
                  f"{100 * t['flip']:.1f}|{100 * t['ci'][0]:.1f} to {100 * t['ci'][1]:.1f}|{k}|{t['p']:.2g}|{t['p_holm']:.2g}|")
    md += ["", "## Answers still cut off", ""] + (capped or ["none"]) + ["", "## Missing rows", ""] + (missing or ["none"])
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out / "summary_v2.json").write_text(json.dumps({"tests": tests, "accuracy": acc}, indent=1), encoding="utf-8")
    print(f"{len(models)} models, {len(acc)} accuracy cells, {len(tests)} tests, {len(missing)} incomplete, {len(capped)} with cut offs")


if __name__ == "__main__":
    main()
