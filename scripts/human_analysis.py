# compares the hand written roman urdu (150 items, direct prompting) with urdu script and the automatic roman urdu
# run from the research folder: python scripts/human_analysis.py   (prints a summary, writes scripts/human_stats.json)
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from analyze import binom_two_sided, cohen_kappa, mcnemar, wilson  # noqa: E402

MODELS = [("Qwen2-5-3B-Instruct__4bit", "Q3B-4bit"), ("Qwen2-5-3B-Instruct__16bit", "Q3B-16bit"),
          ("Qwen2-5-7B-Instruct__4bit", "Q7B-4bit"), ("Llama-3-2-3B-Instruct__16bit", "L3.2-3B-16bit"),
          ("Meta-Llama-3-1-8B-Instruct__4bit", "L3.1-8B-4bit")]


def rd(p):
    return json.load(open(p, encoding="utf-8"))


def rows(base, slug, task, script):
    p = base / slug / f"{task}__{script}__direct.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()


def compute(root=ROOT):
    root = Path(root)
    out_main, out_hum, data = root / "outputs", root / "outputs_human", root / "data"
    hid = rd(data / "human_ids.json")
    cells = {}
    for slug, short in MODELS:
        for task in ("nli", "math"):
            ids = [i for i in hid if i.startswith(task)]
            en, ur = rows(out_main, slug, task, "en"), rows(out_main, slug, task, "ur")
            ra, rh = rows(out_main, slug, task, "roman"), rows(out_hum, slug, task, "roman")
            n = len(ids)
            c = lambda d: [int(d[i]["correct"]) for i in ids]
            cu, ca, ch, ce = c(ur), c(ra), c(rh), c(en)
            u2h = sum(1 for a, b in zip(cu, ch) if a and not b)
            h2u = sum(1 for a, b in zip(cu, ch) if b and not a)
            a2h = sum(1 for a, b in zip(ca, ch) if a and not b)
            h2a = sum(1 for a, b in zip(ca, ch) if b and not a)
            ua = sum(1 for a, b in zip(cu, ca) if a != b)
            kap = cohen_kappa([(ur[i]["pred"], rh[i]["pred"]) for i in ids]) if task == "nli" else cohen_kappa(list(zip(cu, ch)))
            cells[f"{short}|{task}"] = dict(
                n=n, acc_en=100 * sum(ce) / n, acc_ur=100 * sum(cu) / n, acc_rma=100 * sum(ca) / n, acc_rmh=100 * sum(ch) / n,
                u2h=u2h, h2u=h2u, flip_h=100 * (u2h + h2u) / n, flip_a=100 * ua / n, kappa=kap,
                p_ur_rmh=mcnemar(u2h, h2u)["p"], a2h=a2h, h2a=h2a, flip_ah=100 * (a2h + h2a) / n,
                p_a_h=mcnemar(a2h, h2a)["p"], ci_ur=wilson(sum(cu), n), ci_rma=wilson(sum(ca), n), ci_rmh=wilson(sum(ch), n))
    # holm across the 10 ur vs human tests
    keys = sorted(cells, key=lambda k: cells[k]["p_ur_rmh"])
    run = 0.0
    for r, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - r) * cells[k]["p_ur_rmh"]))
        cells[k]["p_holm"] = run
    pooled = {}
    for task in ("nli", "math"):
        cs = [v for k, v in cells.items() if k.endswith("|" + task)]
        n = sum(v["n"] for v in cs)
        pooled[task] = {k: sum(v[k] * v["n"] for v in cs) / n for k in ("acc_en", "acc_ur", "acc_rma", "acc_rmh", "flip_h", "flip_a", "flip_ah")}
        pooled[task]["n_cells"] = len(cs)
        pooled[task]["ur_gt_rmh"] = sum(1 for v in cs if v["acc_ur"] > v["acc_rmh"])
        pooled[task]["sig_raw"] = sum(1 for v in cs if v["p_ur_rmh"] < 0.05)
    # how far the hand written text is from the automatic text
    auto = {json.loads(l)["id"]: json.loads(l) for l in open(data / "items.jsonl", encoding="utf-8") if l.strip()}
    hum = {json.loads(l)["id"]: json.loads(l) for l in open(data / "items_human.jsonl", encoding="utf-8") if l.strip()}
    cer, wer, same = [], [], 0
    for i in hid:
        for f in hum[i]["roman"]:
            a, h = norm(auto[i]["roman"][f]), norm(hum[i]["roman"][f])
            same += a == h
            cer.append(lev(a, h) / max(1, len(h)))
            wer.append(lev(a.split(), h.split()) / max(1, len(h.split())))
    text = dict(fields=len(cer), identical=same, cer_mean=statistics.mean(cer), cer_median=statistics.median(cer),
                wer_mean=statistics.mean(wer), wer_median=statistics.median(wer))
    # items a native speaker flagged as mistranslated, versus the rest (needs translation_errors_native.json)
    flagged = None
    fp = data / "translation_errors_native.json"
    if fp.exists():
        fl = rd(fp)
        fl_ids = {r["id"] for r in fl["rows"]}
        flagged = dict(items=len(fl_ids), nli_items=sum(1 for i in fl_ids if i.startswith("nli")), math_items=sum(1 for i in fl_ids if i.startswith("math")),
                       fields=len(fl["rows"]), nli_fields=sum(1 for r in fl["rows"] if r["id"].startswith("nli")), types=fl["types"])
        for task in ("nli", "math"):
            for name, sel in (("flagged", lambda i: i in fl_ids), ("clean", lambda i: i not in fl_ids)):
                ids = [i for i in hid if i.startswith(task) and sel(i)]
                tot = fl_n = fl_h = 0
                acc = {"en": 0, "ur": 0, "rma": 0}
                for slug, _ in MODELS:
                    en, ur = rows(out_main, slug, task, "en"), rows(out_main, slug, task, "ur")
                    ra, rh = rows(out_main, slug, task, "roman"), rows(out_hum, slug, task, "roman")
                    for i in ids:
                        tot += 1
                        fl_n += ur[i]["correct"] != ra[i]["correct"]
                        fl_h += ur[i]["correct"] != rh[i]["correct"]
                        acc["en"] += en[i]["correct"]; acc["ur"] += ur[i]["correct"]; acc["rma"] += ra[i]["correct"]
                flagged[f"{task}_{name}"] = dict(items=len(ids), cells=tot, flip_auto=100 * fl_n / tot, flip_human=100 * fl_h / tot,
                                                 acc_en=100 * acc["en"] / tot, acc_ur=100 * acc["ur"] / tot, acc_rma=100 * acc["rma"] / tot)
    return dict(cells=cells, pooled=pooled, text=text, flagged=flagged)


def fmt_p(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table_rows(res):
    """tex rows of the appendix table, one per model and task"""
    out = []
    for slug, short in MODELS:
        for task, name in (("nli", "NLI"), ("math", "Math")):
            v = res["cells"][f"{short}|{task}"]
            out.append(f"{short} & {name} & {v['acc_ur']:.1f} & {v['acc_rma']:.1f} & {v['acc_rmh']:.1f} & {v['u2h']} & {v['h2u']} & "
                       f"{v['flip_h']:.1f} & {v['flip_ah']:.1f} & {fmt_p(v['p_ur_rmh'])} \\\\")
    return out


if __name__ == "__main__":
    res = compute()
    json.dump(res, open(ROOT / "scripts" / "human_stats.json", "w", encoding="utf-8"), indent=1, default=float)
    for k, v in res["cells"].items():
        print(f"{k:22s} UR {v['acc_ur']:.1f} RMauto {v['acc_rma']:.1f} RMhuman {v['acc_rmh']:.1f} | flip UR-RMh {v['flip_h']:.1f} (p={v['p_ur_rmh']:.3g}, holm {v['p_holm']:.3g}) | auto vs human {v['flip_ah']:.1f}")
    print(res["pooled"])
    print(res["text"])
    print(res["flagged"])
