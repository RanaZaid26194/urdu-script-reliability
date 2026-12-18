"""Second-review investigation checks (A2-A6) plus math correctness kappa.

All numbers are recomputed from data/items.jsonl and outputs/*/*.jsonl.
Run: python -X utf8 scripts/review2_analysis.py
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 20261215
B = 10000

MODELS = [
    ("Q3B-4bit", "Qwen2-5-3B-Instruct__4bit"),
    ("Q3B-16bit", "Qwen2-5-3B-Instruct__16bit"),
    ("Q7B-4bit", "Qwen2-5-7B-Instruct__4bit"),
    ("L3.2-3B-16bit", "Llama-3-2-3B-Instruct__16bit"),
    ("L3.1-8B-4bit", "Meta-Llama-3-1-8B-Instruct__4bit"),
]
TASKS = ("nli", "math")
PROMPTS = ("direct", "cot")
_CACHE = {}


def load_items():
    with open(DATA / "items.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_ids(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def rows(slug, task, script, prompt, run="greedy"):
    key = (slug, task, script, prompt, run)
    if key not in _CACHE:
        d = OUT / (slug + ("_t07" if run == "t07" else "")) / f"{task}__{script}__{prompt}.jsonl"
        with open(d, encoding="utf-8") as f:
            _CACHE[key] = {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}
    return _CACHE[key]


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1)
                        if math.comb(n, i) / 2 ** n <= pk + 1e-12))


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        run_max = max(run_max, val)
        adj[i] = run_max
    return adj


def pred_agreement(ra, rb, ids):
    return sum(1 for i in ids if ra[i]["pred"] == rb[i]["pred"]) / len(ids)


def correct_kappa(ra, rb, ids):
    n = len(ids)
    n11 = sum(1 for i in ids if ra[i]["correct"] == 1 and rb[i]["correct"] == 1)
    n10 = sum(1 for i in ids if ra[i]["correct"] == 1 and rb[i]["correct"] == 0)
    n01 = sum(1 for i in ids if ra[i]["correct"] == 0 and rb[i]["correct"] == 1)
    n00 = n - n11 - n10 - n01
    po = (n11 + n00) / n
    pa = (n11 + n10) / n
    pb = (n11 + n01) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)


def bootstrap_ci(flags, seed):
    """Bootstrap 95% CI for a flip rate: a resample of n binary items has
    S ~ Binomial(n, ones/n); draw S by inverse CDF so results do not depend
    on the Python version (random.random is stable across versions)."""
    n = len(flags)
    ones = sum(flags)
    if ones == 0 or ones == n:
        return ones / n, ones / n
    rng = random.Random(seed)
    p = ones / n
    lp, lq = math.log(p), math.log(1 - p)
    lc = math.lgamma(n + 1)
    logs = [lc - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
            for k in range(n + 1)]
    m = max(logs)
    cdf = []
    acc = 0.0
    for x in logs:
        acc += math.exp(x - m)
        cdf.append(acc)
    cdf[-1] = acc
    rates = []
    for _ in range(B):
        u = rng.random() * acc
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        rates.append(lo / n)
    rates.sort()
    return rates[int(0.025 * B)], rates[int(0.975 * B) - 1]


# ---------- A2 ----------
DIGIT_RE = re.compile(r"\d+")


def digit_tokens(text):
    return [int(t) for t in DIGIT_RE.findall(text)]


def a2_numeral_check(items=None):
    items = items or load_items()
    math_items = [x for x in items if x["task"] == "math"]
    diffs = []
    for x in math_items:
        du = digit_tokens(x["ur"]["question"])
        dr = digit_tokens(x["roman"]["question"])
        if du != dr:
            diffs.append({"id": x["id"], "ur_digits": du, "roman_digits": dr})
    return math_items, diffs


# ---------- A3 ----------
def has_standalone_number(gold, text):
    g = str(gold)
    return re.search(r"(?<![\d.])" + re.escape(g) + r"(?![\d.])", text) is not None


def a3_parser_audit(cot_ids=None):
    cot_ids = cot_ids or load_ids("cot_ids.json")
    ids = [i for i in cot_ids if i.startswith("math-")]
    res = {}
    for short, slug in MODELS:
        ur = rows(slug, "math", "ur", "cot")
        rm = rows(slug, "math", "roman", "cot")
        flip_ids = [i for i in ids if ur[i]["correct"] == 1 and rm[i]["correct"] == 0]
        hits = [i for i in flip_ids if has_standalone_number(ur[i]["gold"], rm[i]["output"])]
        res[short] = {
            "ur_right_rm_wrong": len(flip_ids),
            "gold_standalone_in_rm_output": len(hits),
            "example_ids": hits[:3],
        }
    return res


# ---------- A4 ----------
def a4_noise_floor(temp_ids=None):
    temp_ids = temp_ids or load_ids("temp_ids.json")
    res = {}
    for short, slug in MODELS:
        res[short] = {}
        for task in TASKS:
            ids = [i for i in temp_ids if i.startswith("nli-" if task == "nli" else "math-")]
            n = len(ids)
            d = {"n": n}
            for script in ("en", "ur", "roman"):
                g = rows(slug, task, script, "direct", "greedy")
                s = rows(slug, task, script, "direct", "t07")
                missing = [i for i in ids if i not in g or i not in s]
                flips = sum(1 for i in ids if (g[i]["correct"] == 1) != (s[i]["correct"] == 1))
                d[f"within_{script}"] = {"flips": flips, "rate": flips / n, "missing": len(missing)}
            gu, gr = rows(slug, task, "ur", "direct"), rows(slug, task, "roman", "direct")
            su, sr = (rows(slug, task, "ur", "direct", "t07"), rows(slug, task, "roman", "direct", "t07"))
            fl = sum(1 for i in ids if (gu[i]["correct"] == 1) != (gr[i]["correct"] == 1))
            fs = sum(1 for i in ids if (su[i]["correct"] == 1) != (sr[i]["correct"] == 1))
            d["between_ur_rm_greedy"] = {"flips": fl, "rate": fl / n}
            d["between_ur_rm_t07"] = {"flips": fs, "rate": fs / n}
            res[short][task] = d
    return res


# ---------- A5 ----------
def a5_same_subset_direct(cot_ids=None):
    cot_ids = cot_ids or load_ids("cot_ids.json")
    res = {}
    for short, slug in MODELS:
        res[short] = {}
        for task in TASKS:
            ids = [i for i in cot_ids if i.startswith("nli-" if task == "nli" else "math-")]
            n = len(ids)
            u, r = rows(slug, task, "ur", "direct"), rows(slug, task, "roman", "direct")
            a = sum(1 for i in ids if u[i]["correct"] == 1 and r[i]["correct"] == 0)
            b = sum(1 for i in ids if u[i]["correct"] == 0 and r[i]["correct"] == 1)
            res[short][task] = {
                "n": n,
                "acc_ur": sum(u[i]["correct"] for i in ids) / n,
                "acc_rm": sum(r[i]["correct"] for i in ids) / n,
                "flips_ur_rm": a,
                "flips_rm_ur": b,
                "flip_rate": (a + b) / n,
                "p": binom_two_sided(min(a, b), a + b),
            }
    return res


# ---------- A6 + B8 kappa + tables data ----------
def a6_cells(cot_ids=None, temp_ids=None):
    cot_ids = cot_ids or load_ids("cot_ids.json")
    cells = []
    idx = 0
    pvals = []
    for short, slug in MODELS:
        for task in TASKS:
            for prompt in PROMPTS:
                ids = [i for i in (cot_ids if prompt == "cot" else load_items_ids(task))
                       if i.startswith("nli-" if task == "nli" else "math-")]
                n = len(ids)
                u, r = rows(slug, task, "ur", prompt), rows(slug, task, "roman", prompt)
                flags = [1 if (u[i]["correct"] == 1) != (r[i]["correct"] == 1) else 0 for i in ids]
                a = sum(1 for i in ids if u[i]["correct"] == 1 and r[i]["correct"] == 0)
                b = sum(1 for i in ids if u[i]["correct"] == 0 and r[i]["correct"] == 1)
                p = binom_two_sided(min(a, b), a + b)
                lo, hi = bootstrap_ci(flags, SEED + idx)
                cells.append({
                    "model": short, "task": task, "prompt": prompt, "n": n,
                    "acc_ur": sum(u[i]["correct"] for i in ids) / n,
                    "acc_rm": sum(r[i]["correct"] for i in ids) / n,
                    "ur_rm": a, "rm_ur": b,
                    "flip_rate": (a + b) / n, "ci": [lo, hi], "p": p,
                    "pred_agreement": pred_agreement(u, r, ids),
                    "kappa_correct": correct_kappa(u, r, ids),
                })
                pvals.append(p)
                idx += 1
    adj = holm(pvals)
    for c, q in zip(cells, adj):
        c["p_holm"] = q
        c["sig_raw"] = c["p"] < 0.05
        c["sig_holm"] = q < 0.05
    return cells


def load_items_ids(task):
    return [x["id"] for x in load_items() if x["task"] == task]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    items = load_items()
    cot_ids, temp_ids = load_ids("cot_ids.json"), load_ids("temp_ids.json")

    math_items, a2_diffs = a2_numeral_check(items)
    results = {
        "a2_math_items": len(math_items),
        "a2_numeral_differing": len(a2_diffs),
        "a2_diff_examples": a2_diffs[:6],
        "a3_parser_audit": a3_parser_audit(cot_ids),
        "a4_noise_floor": a4_noise_floor(temp_ids),
        "a5_same_subset_direct": a5_same_subset_direct(cot_ids),
        "a6_cells": a6_cells(cot_ids, temp_ids),
    }
    txt = json.dumps(results, ensure_ascii=False, indent=1)
    print(txt)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
