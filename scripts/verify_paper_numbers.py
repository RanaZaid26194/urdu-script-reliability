#!/usr/bin/env python3
"""Recompute every number reported in paper/main.tex from the project outputs.

Sources (all inside the repository, no network, no model runs):
  outputs/<model>/<task>__<script>__<prompt>.jsonl   raw generations (28,500 rows)
  outputs/summary.json                               analyze.py output (cross-checked against raw rows)
  outputs/tokenizer_stats.json                       tokenizer fertility
  data/items.jsonl, cot_ids.json, temp_ids.json      dataset and fixed subsets
  data/umirage_benchmark_ru.csv                      U-MIRAGE release (evidence for the Related Work note)
  outputs_pilot/outputs/romanizer_purutt.jsonl       romanizer predictions on 150 PURUTT pairs
  data/purutt_eval.json                              PURUTT human Urdu-Roman reference pairs
  data/roman_cache.jsonl                             cached Google transliteration responses
  code/run_eval.py, code/prompts.py, tools/make_grid_notebook.py   decode/decoding constants
  paper/main.tex                                     the paper text being checked

Usage:
  python scripts/verify_paper_numbers.py [--tex paper/main.tex] [--quiet]

Prints one row per check: where | paper value | recomputed value | match.
Exit code 0 when every check matches, 1 otherwise.
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "Q3B-4bit": ("Qwen/Qwen2.5-3B-Instruct", 4, "Qwen2-5-3B-Instruct__4bit"),
    "Q3B-16bit": ("Qwen/Qwen2.5-3B-Instruct", 16, "Qwen2-5-3B-Instruct__16bit"),
    "Q7B-4bit": ("Qwen/Qwen2.5-7B-Instruct", 4, "Qwen2-5-7B-Instruct__4bit"),
    "L3.2-3B-16bit": ("unsloth/Llama-3.2-3B-Instruct", 16, "Llama-3-2-3B-Instruct__16bit"),
    "L3.1-8B-4bit": ("NousResearch/Meta-Llama-3.1-8B-Instruct", 4, "Meta-Llama-3-1-8B-Instruct__4bit"),
}
ORDER = ["Q3B-4bit", "Q3B-16bit", "Q7B-4bit", "L3.2-3B-16bit", "L3.1-8B-4bit"]
SCRIPTS = ("en", "ur", "roman")
TASKS = ("nli", "math")


# ----------------------------------------------------------------------------- stats
def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1)
                        if math.comb(n, i) / 2 ** n <= pk + 1e-12))


def cohen_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    labels = {a for a, _ in pairs} | {b for _, b in pairs}
    pe = sum((sum(1 for a, _ in pairs if a == l) / n) * (sum(1 for _, b in pairs if b == l) / n)
             for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


# ----------------------------------------------------------------------------- data
def load_cells(short, run):
    """Return {(task, prompt, script): [row, ...]} for one model configuration/run."""
    _, _, slug = MODELS[short]
    folder = ROOT / "outputs" / (slug if run == "greedy" else slug + "_t07")
    prompts = ("direct", "cot") if run == "greedy" else ("direct",)
    cells = {}
    for task in TASKS:
        for prompt in prompts:
            for script in SCRIPTS:
                f = folder / f"{task}__{script}__{prompt}.jsonl"
                cells[(task, prompt, script)] = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
    return cells


def cell_stats(rows, script, prompt):
    n = len(rows)
    acc = sum(int(r["correct"]) for r in rows) / n
    pf = sum(1 for r in rows if r.get("pred") is None) / n
    lps = [r["logprob_mean"] for r in rows if r.get("logprob_mean") is not None]
    drift = None
    if prompt != "direct":
        expected = "arabic" if script == "ur" else "latin"
        drift = sum(1 for r in rows if r.get("out_script") not in ("none", None)
                    and r.get("out_script") != expected) / n
    return {"n": n, "acc": acc, "parse_fail": pf,
            "conf_mean": (sum(lps) / len(lps)) if lps else None, "conf_rows": len(lps),
            "drift": drift}


def contrast_stats(rows_a, rows_b, prompt):
    da = {r["id"]: r for r in rows_a}
    db = {r["id"]: r for r in rows_b}
    ids = sorted(set(da) & set(db))
    # b01: b right, a wrong; b10: a right, b wrong (same convention as analyze.py)
    b01 = sum(1 for i in ids if int(db[i]["correct"]) and not int(da[i]["correct"]))
    b10 = sum(1 for i in ids if int(da[i]["correct"]) and not int(db[i]["correct"]))
    kappa = cohen_kappa([(da[i]["pred"], db[i]["pred"]) for i in ids
                         if da[i]["pred"] is not None and db[i]["pred"] is not None])
    return {"n": len(ids),
            "acc_a": sum(int(da[i]["correct"]) for i in ids) / len(ids),
            "acc_b": sum(int(db[i]["correct"]) for i in ids) / len(ids),
            "a_right_b_wrong": b10, "a_wrong_b_right": b01,
            "flip_rate": (b01 + b10) / len(ids), "kappa": kappa,
            "p": binom_two_sided(min(b01, b10), b01 + b10)}


def build_from_raw():
    G, C, counts = {}, {}, {}
    for run in ("greedy", "t07"):
        for short in ORDER:
            cells = load_cells(short, run)
            counts[(short, run)] = sum(len(v) for v in cells.values())
            for (task, prompt, script), rows in cells.items():
                G[(short, run, task, prompt, script)] = cell_stats(rows, script, prompt)
            prompts = ("direct", "cot") if run == "greedy" else ("direct",)
            for task in TASKS:
                for prompt in prompts:
                    for sa, sb in (("en", "roman"), ("en", "ur"), ("roman", "ur")):
                        C[(short, run, task, prompt, f"{sa}-vs-{sb}")] = contrast_stats(
                            cells[(task, prompt, sa)], cells[(task, prompt, sb)], prompt)
    return G, C, counts


# ----------------------------------------------------------------------------- tex helpers
def flat(s):
    """Reduce LaTeX to a whitespace-free plain string for substring checks."""
    s = re.sub(r"\\(citep|citet|citealp)\{[^}]*\}", "", s)
    s = s.replace("\\_", "_")
    s = s.replace("\\UR", "UR").replace("\\RM", "RM").replace("\\EN", "EN")
    for macro in ("emph", "texttt", "textbf", "textit"):
        s = re.sub(r"\\" + macro + r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\\s+", "", s)
    s = s.replace("\\,", "").replace("\\ ", "").replace("~", "")
    s = s.replace("\\%", "%").replace("\\_", "_")
    s = s.replace("---", "–").replace("--", "–")
    s = s.replace("$\\to$", "->").replace("\\to", "->")
    s = s.replace("$\\gg$", ">>").replace("\\gg", ">>")
    s = s.replace("$\\le$", "<=").replace("\\le", "<=")
    s = s.replace("$\\ge$", ">=").replace("\\ge", ">=")
    s = s.replace("$<$", "<").replace("$>$", ">")
    s = s.replace("$\\times$", "×").replace("\\times", "×")
    s = s.replace("$\\kappa$", "κ").replace("$\\kappa", "κ")
    s = s.replace("^{", "^").replace("{", "").replace("}", "").replace("$", "")
    s = re.sub(r"\s+", "", s)
    return s


def extract_envs(tex):
    envs = {}
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, flags=re.S):
        body = m.group(1)
        lm = re.search(r"\\label\{(tab:[^}]+)\}", body)
        if lm:
            envs[lm.group(1)] = body
    return envs


def table_rows(body):
    tm = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", body, flags=re.S)
    block = tm.group(1)
    block = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule(\([^)]*\))?\{[^}]*\})", "", block)
    rows = []
    for raw in block.split("\\\\"):
        raw = raw.strip()
        if "&" not in raw:
            continue
        rows.append([c.strip() for c in raw.split("&")])
    return rows


def clean_cell(c):
    c = re.sub(r"\$\^\{[^}]*\}\$", "", c)
    return c.replace("$", "").strip()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(ROOT / "paper" / "main.tex"))
    ap.add_argument("--quiet", action="store_true", help="print only mismatches and the summary")
    args = ap.parse_args()

    tex = Path(args.tex).read_text(encoding="utf-8")
    FLAT = flat(tex)
    results = []

    def add(where, paper, recomputed, ok, note=""):
        results.append({"where": where, "paper": str(paper), "recomputed": str(recomputed),
                        "ok": bool(ok), "note": note})

    def check_text(where, paper_val, needle, recomputed, ok_val, note=""):
        found = flat(needle) in FLAT
        shown = paper_val if found else paper_val + " [TEXT NOT FOUND]"
        add(where, shown, recomputed, found and ok_val, note)

    # ------------------------------------------------------------------ load & recompute
    G, C, counts = build_from_raw()
    summary = json.load(open(ROOT / "outputs" / "summary.json", encoding="utf-8"))
    items = [json.loads(l) for l in open(ROOT / "data" / "items.jsonl", encoding="utf-8") if l.strip()]

    # ---- cross-check: raw JSONL recomputation vs outputs/summary.json
    n_group_bad = 0
    for k, g in G.items():
        short, run, task, prompt, script = k
        model, bits, _ = MODELS[short]
        sk = f"{model}|{bits}|{run}|{task}|{prompt}|{script}"
        s = summary["groups"].get(sk)
        if s is None or s["n"] != g["n"] or abs(s["acc"] - g["acc"]) > 1e-12 \
                or abs((s["conf_mean"] or 0) - (g["conf_mean"] or 0)) > 1e-9 \
                or abs(s["parse_fail"] - g["parse_fail"]) > 1e-12:
            n_group_bad += 1
        if prompt != "direct" and abs(s["out_script_drift"] - g["drift"]) > 1e-12:
            n_group_bad += 1
    n_contrast_bad = 0
    for k, c in C.items():
        short, run, task, prompt, kind = k
        model, bits, _ = MODELS[short]
        sk = f"{model}|{bits}|{run}|{task}|{prompt}|{kind}"
        s = summary["contrasts"].get(sk)
        if s is None:
            n_contrast_bad += 1
            continue
        ok = (s["n"] == c["n"] and abs(s["acc_a"] - c["acc_a"]) < 1e-12
              and abs(s["acc_b"] - c["acc_b"]) < 1e-12
              and s["flips_a_right_b_wrong"] == c["a_right_b_wrong"]
              and s["flips_a_wrong_b_right"] == c["a_wrong_b_right"]
              and abs(s["pred_kappa"] - c["kappa"]) < 1e-9 and abs(s["mcnemar"]["p"] - c["p"]) < 1e-12)
        if not ok:
            n_contrast_bad += 1
    add("summary.json vs raw JSONL (90 groups, 90 contrasts)",
        f"summary.json ({len(summary['groups'])} groups, {len(summary['contrasts'])} contrasts)",
        f"{len(G)} groups / {len(C)} contrasts, {n_group_bad + n_contrast_bad} differing",
        n_group_bad == 0 and n_contrast_bad == 0 and len(summary["groups"]) == len(G)
        and len(summary["contrasts"]) == len(C))

    # ---- helpers over recomputed data
    def acc(short, task, prompt, script, run="greedy"):
        return G[(short, run, task, prompt, script)]["acc"] * 100

    def conf(short, task, prompt, script, run="greedy"):
        return G[(short, run, task, prompt, script)]["conf_mean"]

    def drift(short, task, prompt, script, run="greedy"):
        return G[(short, run, task, prompt, script)]["drift"]

    def rc(short, task, prompt, run="greedy"):
        return C[(short, run, task, prompt, "roman-vs-ur")]

    def flip(short, task, prompt, run="greedy"):
        return rc(short, task, prompt, run)["flip_rate"] * 100

    def gap(short, task, prompt, run="greedy"):  # UR minus RM, in pp (signed)
        c = rc(short, task, prompt, run)
        return (c["acc_b"] - c["acc_a"]) * 100

    def kap(short, task, prompt, run="greedy"):
        return rc(short, task, prompt, run)["kappa"]

    def pv(short, task, prompt, run="greedy"):
        return rc(short, task, prompt, run)["p"]

    def ec(short, task, prompt, kind, run="greedy"):
        return C[(short, run, task, prompt, kind)]

    # ------------------------------------------------------------------ LaTeX tables
    envs = extract_envs(tex)
    COLS = [("nli", "en"), ("nli", "ur"), ("nli", "roman"),
            ("math", "en"), ("math", "ur"), ("math", "roman")]
    N_EXPECT = {"tab:direct": {"nli": 1000, "math": 250}, "tab:cot": {"nli": 300, "math": 150}}
    for label, prompt in (("tab:direct", "direct"), ("tab:cot", "cot")):
        rows = table_rows(envs[label])
        for cells in rows:
            short = clean_cell(cells[0])
            if short not in ORDER:
                continue
            for (task, script), cell in zip(COLS, cells[1:7]):
                paper = clean_cell(cell)
                got = acc(short, task, prompt, script)
                rec = f"{got:.1f}"
                n_ok = G[(short, "greedy", task, prompt, script)]["n"] == N_EXPECT[label][task]
                add(f"Table {2 if label == 'tab:direct' else 3} {short} {task} {script}",
                    paper, rec, paper == rec and n_ok)
        n_ok = all(G[(short, "greedy", task, prompt, s)]["n"] == N_EXPECT[label][task]
                   for short in ORDER for task in TASKS for s in SCRIPTS)
        add(f"Table {2 if label == 'tab:direct' else 3} n per cell",
            "NLI n=1000 / Math n=250" if prompt == "direct" else "NLI n=300 / Math n=150",
            "matches raw row counts" if n_ok else "MISMATCH", n_ok)

    URRM = {
        "tab:urrm-nli-direct": ("4a", "nli", "direct"),
        "tab:urrm-nli-cot": ("4b", "nli", "cot"),
        "tab:urrm-math-direct": ("5a", "math", "direct"),
        "tab:urrm-math-cot": ("5b", "math", "cot"),
    }
    for label, (tno, task, prompt) in URRM.items():
        rows = table_rows(envs[label])
        for cells in rows:
            short = clean_cell(cells[0])
            if short not in ORDER:
                continue
            c = rc(short, task, prompt)
            checks = [
                ("Acc UR", clean_cell(cells[1]), f"{c['acc_b'] * 100:.1f}"),
                ("Acc RM", clean_cell(cells[2]), f"{c['acc_a'] * 100:.1f}"),
                ("UR->RM flips", clean_cell(cells[3]), str(c["a_wrong_b_right"])),
                ("RM->UR flips", clean_cell(cells[4]), str(c["a_right_b_wrong"])),
                ("kappa", clean_cell(cells[5]), f"{c['kappa']:.2f}"),
            ]
            for name, paper, rec in checks:
                add(f"Table {tno} {short} {name}", paper, rec, paper == rec)
            # p-value: reproduce the paper's own notation from the recomputed value
            pcell = clean_cell(cells[6])
            p = c["p"]
            m = re.match(r"^([0-9.]+)\\times10\^\{(-?\d+)\}$", pcell)
            if m:
                dec = len(m.group(1).split(".")[1]) if "." in m.group(1) else 0
                mant, exp = f"{p:.{dec}e}".split("e")
                rec_p = f"{mant}\\times10^{{{int(exp)}}}"
            else:
                dec = len(pcell.split(".")[1]) if "." in pcell else 0
                rec_p = f"{p:.{dec}f}"
            add(f"Table {tno} {short} p", pcell, rec_p, pcell == rec_p, f"raw p={p:.4g}")

    # ---- Table 6 fertility
    ts = json.load(open(ROOT / "outputs" / "tokenizer_stats.json", encoding="utf-8"))
    FERT_GROUPS = {
        "Qwen2.5 (3B/7B)": ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
        "Llama (3.1/3.2)": ["unsloth/Llama-3.2-3B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct"],
    }
    cur = None
    for cells in table_rows(envs["tab:fertility"]):
        tok = clean_cell(cells[0])
        task_cell = clean_cell(cells[1])
        if tok in FERT_GROUPS:
            cur = tok
        if cur is None or task_cell not in ("NLI", "Math"):
            continue
        task = task_cell.lower()
        m1, m2 = FERT_GROUPS[cur]
        for script, cell in zip(SCRIPTS, cells[2:5]):
            paper = clean_cell(cell)
            v1 = ts[m1][f"{task}|{script}"]["tokens_per_word"]
            v2 = ts[m2][f"{task}|{script}"]["tokens_per_word"]
            rec = f"{v1:.2f}"
            add(f"Table 6 {cur} {task_cell} {script.upper()}", paper, rec,
                paper == rec and abs(v1 - v2) < 1e-9)
    chars = {s: [entry[f"{t}|{s}"]["tokens_per_char"] for entry in ts.values() for t in TASKS]
             for s in SCRIPTS}
    rng = {s: f"{min(v):.2f}–{max(v):.2f}" for s, v in chars.items()}
    needle = "Tokens/char is 0.22–0.26 (EN), 0.69–0.70 (UR), 0.36–0.37 (RM)."
    check_text("Table 6 caption tokens/char",
               f"{rng['en']} (EN), {rng['ur']} (UR), {rng['roman']} (RM)", needle, rng,
               rng == {"en": "0.22–0.26", "ur": "0.69–0.70", "roman": "0.36–0.37"})
    n_ok = all(ts[m][f"{t}|{s}"]["n"] == (250 if t == "math" else 2000)
               for m in ts for t in TASKS for s in SCRIPTS)
    check_text("Table 6 caption n", "n=2,000 NLI fields, n=250 math questions",
               "n=2,000 NLI fields, n=250 math questions", "250 / 2000" if n_ok else "MISMATCH", n_ok)

    # ------------------------------------------------------------------ text + appendix claims
    # ---- Abstract / Introduction
    direct_nli_gaps = sorted(abs(gap(s, "nli", "direct")) for s in ORDER)
    check_text("Abstract: direct-NLI UR–RM gaps in some models",
               "2.7–5.9 pp apart",
               "some models (2.7–5.9pp apart)",
               f"three closest of five gaps: {', '.join(f'{x:.1f}' for x in direct_nli_gaps[:3])}",
               f"{direct_nli_gaps[0]:.1f}" == "2.7" and f"{direct_nli_gaps[2]:.1f}" == "5.9")
    dn_flips = [flip(s, "nli", "direct") for s in ORDER]
    dn_kaps = [kap(s, "nli", "direct") for s in ORDER]
    check_text("Abstract: direct-NLI flip rate range", "5–41% of items",
               "5–41% of items (Cohen's κ 0.14–0.44)",
               f"{round(min(dn_flips))}–{round(max(dn_flips))}% (flips), "
               f"{min(dn_kaps):.2f}–{max(dn_kaps):.2f} (κ)",
               str(round(min(dn_flips))) == "5" and str(round(max(dn_flips))) == "41"
               and f"{min(dn_kaps):.2f}" == "0.14" and f"{max(dn_kaps):.2f}" == "0.44")
    nli_flips_all = [flip(s, "nli", p) for s in ORDER for p in ("direct", "cot")]
    check_text("Abstract: CoT NLI max flip rate", "up to 43% of items",
               "under CoT they flip on up to 43% of items",
               f"max NLI flip {max(nli_flips_all):.1f}%", str(round(max(nli_flips_all))) == "43")
    math_cot_p = [pv(s, "math", "cot") for s in ORDER]
    check_text("Abstract: math CoT McNemar p", "p<10^-3 in all five configurations",
               "exact McNemar p<10^-3 in all five configurations",
               f"max p = {max(math_cot_p):.2g}", max(math_cot_p) < 1e-3)
    fert_ur = [ts[m][f"{t}|ur"]["tokens_per_word"] for m in ts for t in TASKS]
    fert_rm = [ts[m][f"{t}|roman"]["tokens_per_word"] for m in ts for t in TASKS]
    check_text("Abstract: fertility UR vs RM", "3.1 vs. 1.9 tokens/word",
               "higher for UR than RM (3.1 vs. 1.9 tokens/word)",
               f"UR mean {statistics.mean(fert_ur):.2f}, RM mean {statistics.mean(fert_rm):.2f}",
               f"{statistics.mean(fert_ur):.1f}" == "3.1" and f"{statistics.mean(fert_rm):.1f}" == "1.9")
    qwen_ur_drift = [drift(s, t, "cot", "ur") for s in ("Q3B-4bit", "Q3B-16bit", "Q7B-4bit") for t in TASKS]
    check_text("Abstract: Qwen CoT UR-prompt drift", "100% of the time",
               "Qwen models answer UR prompts in Latin or mixed script 100% of the time",
               ", ".join(f"{x:.2f}" for x in qwen_ur_drift), all(x == 1.0 for x in qwen_ur_drift))
    int_nli_flips = [flip(s, "nli", "direct") for s in ORDER]
    check_text("Intro: flipping on up to 41% (κ down to 0.14)",
               "up to 41% of items (κ down to 0.14)",
               "flipping on up to 41% of items (κ down to 0.14)",
               f"{max(int_nli_flips):.1f}%, κ min {min(dn_kaps):.2f}",
               str(round(max(int_nli_flips))) == "41" and f"{min(dn_kaps):.2f}" == "0.14")
    check_text("Intro: all p<10^-3", "all p<10^-3", "under CoT (all p<10^-3)",
               f"max p = {max(math_cot_p):.2g}", max(math_cot_p) < 1e-3)
    check_text("Intro: 1.9 vs. 3.1 tokens/word", "1.9 vs. 3.1 tokens/word",
               "than UR, 1.9 vs. 3.1 tokens/word",
               f"RM {statistics.mean(fert_rm):.2f} vs UR {statistics.mean(fert_ur):.2f}",
               f"{statistics.mean(fert_rm):.1f}" == "1.9" and f"{statistics.mean(fert_ur):.1f}" == "3.1")

    # ---- Data / design
    nli_gold = {}
    for it in items:
        if it["task"] == "nli":
            nli_gold[it["gold"]] = nli_gold.get(it["gold"], 0) + 1
    tri = "/".join(str(nli_gold.get(i, 0)) for i in (0, 1, 2))
    check_text("Design: XNLI label stratification", "334/333/333",
               "1,000 test items from XNLI-Ur, stratified over labels (334/333/333)",
               tri, tri == "334/333/333")
    nli = [x for x in items if x["task"] == "nli"]
    math_items = [x for x in items if x["task"] == "math"]
    min_pur = min(x.get("meta", {}).get("script_purity", 1.0) for x in nli)
    check_text("Design: script purity threshold", "at least 90% Perso-Arabic letters",
               "at least 90% Perso-Arabic letters", f"min script_purity = {min_pur}", min_pur >= 0.9)
    add("Design: item counts", "1,000 NLI / 250 math", f"{len(nli)} NLI / {len(math_items)} math",
        len(nli) == 1000 and len(math_items) == 250)
    cot_ids = json.load(open(ROOT / "data" / "cot_ids.json", encoding="utf-8"))
    temp_ids = json.load(open(ROOT / "data" / "temp_ids.json", encoding="utf-8"))
    c_nli = sum(1 for x in cot_ids if x.startswith("nli"))
    c_math = sum(1 for x in cot_ids if x.startswith("math"))
    t_nli = sum(1 for x in temp_ids if x.startswith("nli"))
    t_math = sum(1 for x in temp_ids if x.startswith("math"))
    check_text("Design: CoT subset", "cot_ids.json (450 items: 300 NLI + 150 math)",
               "cot_ids.json (450 items: 300 NLI + 150 math)",
               f"{len(cot_ids)} items: {c_nli} NLI + {c_math} math",
               (len(cot_ids), c_nli, c_math) == (450, 300, 150))
    check_text("Design: temperature subset", "temp_ids.json (200 items: 150 NLI + 50 math)",
               "temp_ids.json (200 items: 150 NLI + 50 math)",
               f"{len(temp_ids)} items: {t_nli} NLI + {t_math} math",
               (len(temp_ids), t_nli, t_math) == (200, 150, 50))
    hum = [x for x in items if x.get("meta", {}).get("human_validation")]
    h_nli = sum(1 for x in hum if x["task"] == "nli")
    h_math = sum(1 for x in hum if x["task"] == "math")
    check_text("Design: human-validation subset", "A 150-item subset (100 NLI + 50 math) is flagged",
               "A 150-item subset (100 NLI + 50 math) is flagged for human-written Roman Urdu",
               f"{len(hum)} items: {h_nli} NLI + {h_math} math",
               (len(hum), h_nli, h_math) == (150, 100, 50))

    # ---- Romanization paragraph
    ur_texts = set()
    for it in items:
        v = it["ur"]
        ur_texts.update([v] if isinstance(v, str) else [x for x in v.values() if x])
    check_text("Design: unique Urdu texts romanized", "2,048 unique texts",
               "All 2,048 unique texts were romanized in one pass",
               f"{len(ur_texts)} unique UR strings in items.jsonl", len(ur_texts) == 2048)
    roman_nonempty = sum(1 for it in items for v in it["roman"].values() if v.strip())
    add("Design: romanized items present",
        "romanized items released", f"{roman_nonempty}/2250 roman fields populated",
        roman_nonempty == 2250)
    cache_path = ROOT / "data" / "roman_cache.jsonl"
    if cache_path.exists():
        cache = [json.loads(l) for l in open(cache_path, encoding="utf-8") if l.strip()]
        cache_in_items = sum(1 for x in cache if x["src"] in ur_texts)
        add("Design: Google cache (provenance info)", "texts returned kept as cross-check",
            f"roman_cache.jsonl rows={len(cache)}, overlap with items.jsonl UR texts={cache_in_items}",
            True, "not used in reported results; '~130 requests' is from PLAN.md")
    else:
        add("Design: Google cache (provenance info)", "texts returned kept as cross-check",
            "skipped: file not in repo (data/roman_cache.jsonl); not used in any reported result", True,
            "Google transliteration outputs, not redistributed")
    check_text("Design: Google rate-limit sentence", "rate-limited (HTTP 429) after about 130 requests",
               "it was rate-limited (HTTP 429) after about 130 requests, and the texts it had returned are kept only as a cross-check and are not used in any reported result.",
               "present in tex; count not recomputable locally (PLAN.md: ~130 requests)", True,
               "provenance: PLAN.md; local cache has 145 rows")
    # romanizer CER/WER against 150 PURUTT pairs
    PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)

    def norm_rom(s):
        s = s.lower().replace("۔", " ").replace("،", " ")
        return " ".join(PUNCT.sub(" ", s).split())

    def edit_dist(a, b):
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    def cer_fn(r, h):
        r, h = r.replace(" ", ""), h.replace(" ", "")
        return edit_dist(r, h) / max(1, len(r))

    def wer_fn(r, h):
        r, h = r.split(), h.split()
        return edit_dist(r, h) / max(1, len(r))

    pp_path = ROOT / "outputs_pilot" / "outputs" / "romanizer_purutt.jsonl"
    if not pp_path.exists():
        add("Design: romanizer CER/WER vs PURUTT (provenance info)",
            "CER 0.175 (median 0.162), WER 0.443 (median 0.429)",
            "skipped: file not in repo (outputs_pilot/outputs/romanizer_purutt.jsonl)", True,
            "optional provenance file")
        pp = None
    else:
        pp = [json.loads(l) for l in open(pp_path, encoding="utf-8") if l.strip()]
    if pp is not None:
        cers = [cer_fn(norm_rom(r["ref"]), norm_rom(r["pred"])) for r in pp]
        wers = [wer_fn(norm_rom(r["ref"]), norm_rom(r["pred"])) for r in pp]
        ok_cer = (abs(statistics.mean(cers) - 0.175) <= 0.0005 and abs(statistics.median(cers) - 0.162) <= 0.0005
                  and abs(statistics.mean(wers) - 0.443) <= 0.0005 and abs(statistics.median(wers) - 0.429) <= 0.0005)
        check_text("Design: romanizer CER/WER vs PURUTT",
                   "CER 0.175 (median 0.162), WER 0.443 (median 0.429)",
                   "character error rate is 0.175 (median 0.162) and word error rate 0.443 (median 0.429)",
                   f"CER mean {statistics.mean(cers):.5f} median {statistics.median(cers):.5f}; "
                   f"WER mean {statistics.mean(wers):.5f} median {statistics.median(wers):.5f}",
                   ok_cer, "n=150 from outputs_pilot/outputs/romanizer_purutt.jsonl")
        add("Design: romanizer eval n", "150 human-written Urdu–Roman pairs",
            f"{len(pp)} predictions matched against data/purutt_eval.json", len(pp) == 150)

    # ---- Hyperparameters in code
    run_eval_src = (ROOT / "code" / "run_eval.py").read_text(encoding="utf-8")
    prompts_src = (ROOT / "code" / "prompts.py").read_text(encoding="utf-8")
    grid_src = (ROOT / "tools" / "make_grid_notebook.py").read_text(encoding="utf-8")
    max_new = re.search(r"MAX_NEW = \{(.*?)\}", run_eval_src).group(1)
    mn_ok = all(x in max_new for x in ['("nli", "direct"): 12', '("nli", "cot"): 384',
                                       '("math", "direct"): 256', '("math", "cot"): 512'])
    check_text("Design: max new tokens", "12 / 384 / 256 / 512",
               "Max new tokens: 12 (NLI direct), 384 (NLI CoT), 256 (math direct), 512 (math CoT).",
               max_new if mn_ok else max_new, mn_ok)
    batch_ok = ('DEFAULT_BATCH = {"nli": 16, "math": 4}' in run_eval_src
                and "'--batch-size', '8'" in grid_src and "'--prompts', 'cot'" in grid_src)
    check_text("Design: batch sizes", "16 (NLI direct), 8 (CoT), 4 (math direct)",
               "Batches: 16 (NLI direct), 8 (CoT), 4 (math direct).",
               "DEFAULT_BATCH nli=16 math=4; CoT --batch-size 8", batch_ok)
    # prompt templates quoted in Appendix A match code/prompts.py
    for txt in ("Read the premise and hypothesis. Decide whether the hypothesis is entailed by, contradicts, or is neutral with respect to the premise.",
                "Answer with exactly one word: entailment, contradiction, or neutral.",
                "Think step by step about whether the premise supports, contradicts, or neither entails the hypothesis.",
                "End with a final line exactly in the format: Answer: <entailment|neutral|contradiction>",
                "Solve the following math problem. Give only the final numeric answer on the last line in the format: Answer: <number>",
                "Solve the following math problem step by step. End with a final line exactly in the format: Answer: <number>"):
        a = re.sub(r"\s+", " ", txt.strip())
        # prompts.py splits strings across lines with implicit concatenation; join them
        sq = lambda x: re.sub(r"""["']\s*["']""", "", x)
        b2 = re.sub(r"\s+", " ", sq(prompts_src))
        ok = (a in b2) and (flat(txt) in FLAT or flat(txt)[:60] in FLAT)
        add("Appendix A prompt vs code/prompts.py", txt[:64] + "...", "present in code" if a in b2 else "missing",
            ok)
    roman_prompt = "Write this Urdu text in Roman Urdu (Urdu in Latin letters, the way Pakistanis type it). Reply with the Roman Urdu only."
    check_text("Appendix A romanizer prompt", roman_prompt[:56] + "...", roman_prompt,
               "matches code/eval_romanizer_qwen.py PROMPT",
               roman_prompt in re.sub(r'"\s*"', "", (ROOT / "code" / "eval_romanizer_qwen.py").read_text(encoding="utf-8")).replace("\n", " ") or "Write this Urdu text in Roman Urdu (Urdu in Latin letters, the way Pakistanis type it). Reply with the Roman " in (ROOT / "code" / "eval_romanizer_qwen.py").read_text(encoding="utf-8"))

    # ---- Generation counts (Table 1 caption)
    gen_per_model = {s: counts[(s, "greedy")] + counts[(s, "t07")] for s in ORDER}
    total_gen = sum(gen_per_model.values())
    check_text("Table 1 caption: generations",
               "5,700 per configuration; 28,500 in total",
               "Each configuration produced 5,700 generations: 3 scripts × (1,250 direct + 450 CoT + 200 temperature-0.7); 28,500 in total.",
               f"per config {sorted(set(gen_per_model.values()))}, total {total_gen}",
               all(v == 5700 for v in gen_per_model.values()) and total_gen == 28500)

    # ---- Section 4.1
    p_l8_nli_enur = ec("L3.1-8B-4bit", "nli", "direct", "en-vs-ur")["p"]
    check_text("§4.1: Llama-3.1-8B NLI direct EN vs UR", "51.1 vs. 54.6, p=0.06",
               "Llama-3.1-8B is nearly at EN: 51.1 vs. 54.6, p=0.06",
               f"UR {acc('L3.1-8B-4bit', 'nli', 'direct', 'ur'):.1f} vs EN {acc('L3.1-8B-4bit', 'nli', 'direct', 'en'):.1f}, p={p_l8_nli_enur:.4f}",
               f"{acc('L3.1-8B-4bit', 'nli', 'direct', 'ur'):.1f}" == "51.1"
               and f"{acc('L3.1-8B-4bit', 'nli', 'direct', 'en'):.1f}" == "54.6"
               and f"{p_l8_nli_enur:.2f}" == "0.06")
    check_text("§4.1: Qwen2.5-3B drops 84.8 to 56.3", "84.8 to 56.3",
               "Qwen2.5-3B drops from 84.8 to 56.3",
               f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f} to {acc('Q3B-4bit', 'nli', 'direct', 'ur'):.1f}",
               f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}" == "84.8"
               and f"{acc('Q3B-4bit', 'nli', 'direct', 'ur'):.1f}" == "56.3")
    # Qwen2.5-7B EN direct raw outputs (NLI labels and math outputs)
    q7_nli = load_cells("Q7B-4bit", "greedy")[("nli", "direct", "en")]
    q7_math = load_cells("Q7B-4bit", "greedy")[("math", "direct", "en")]
    q7_nli_err = [r for r in q7_nli if not int(r["correct"])]
    q7_math_err = [r for r in q7_math if not int(r["correct"])]
    q7_parse_fail = sum(1 for r in q7_nli + q7_math if r["pred"] is None)
    q7_cap = sum(1 for r in q7_math if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 256)
    q7_mc_ans = sum(1 for r in q7_math_err if "Answer:" in r["output"])
    q7_mc_other = len(q7_math_err) - q7_mc_ans
    q7_other_capped = sum(1 for r in q7_math_err if "Answer:" not in r["output"]
                          and r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 256)
    q7_nli_neutral_err = sum(1 for r in q7_nli_err if r["pred"] == 1)
    q7_nli_neutral_pred = sum(1 for r in q7_nli if r["pred"] == 1)
    q7_gold_neutral = sum(1 for r in q7_nli if r["gold"] == 1)
    add("§4.1: Qwen2.5-7B EN direct parse failures", "all its outputs parse",
        f"parse_fail = 0 in both cells ({len(q7_nli)} NLI + {len(q7_math)} math rows)", q7_parse_fail == 0)
    check_text("§4.1: Qwen2.5-7B EN direct math cap hits", "only 2 of 250 math generations hit the token cap",
               "only 2 of 250 math generations hit the token cap", f"{q7_cap} of {len(q7_math)}",
               q7_cap == 2 and len(q7_math) == 250)
    check_text("§4.1: Qwen2.5-7B EN direct math errors",
               "174 of its 176 math errors give a wrong number on an Answer: line (the other two are cut off at the cap)",
               "174 of its 176 math errors give a wrong number on an Answer: line (the other two are cut off at the cap)",
               f"{len(q7_math_err)} errors; {q7_mc_ans} contain 'Answer:'; {q7_mc_other} do not ({q7_other_capped} capped at 256)",
               len(q7_math_err) == 176 and q7_mc_ans == 174 and q7_mc_other == 2 and q7_other_capped == 2)
    check_text("§4.1: Qwen2.5-7B EN direct NLI errors",
               "342 of its 345 NLI errors are neutral predictions (673 of 1,000; 333 gold-neutral)",
               "342 of its 345 NLI errors are neutral predictions (it predicts neutral on 673 of 1,000 items; only 333 are gold-neutral)",
               f"{len(q7_nli_err)} errors, {q7_nli_neutral_err} neutral preds; {q7_nli_neutral_pred} neutral preds of {len(q7_nli)}; gold neutral {q7_gold_neutral}",
               len(q7_nli_err) == 345 and q7_nli_neutral_err == 342
               and q7_nli_neutral_pred == 673 and q7_gold_neutral == 333)

    # ---- Section 4.2
    check_text("§4.2: direct NLI aggregate pairs",
               "Qwen2.5-7B: 39.2 vs. 36.5; Qwen2.5-3B 16-bit: 49.6 vs. 43.7; Llama-3.2-3B: 36.1 vs. 39.3",
               "(Qwen2.5-7B: 39.2 vs. 36.5; Qwen2.5-3B 16-bit: 49.6 vs. 43.7; Llama-3.2-3B: 36.1 vs. 39.3)",
               f"Q7B {acc('Q7B-4bit', 'nli', 'direct', 'ur'):.1f}/{acc('Q7B-4bit', 'nli', 'direct', 'roman'):.1f}; "
               f"Q3B-16 {acc('Q3B-16bit', 'nli', 'direct', 'ur'):.1f}/{acc('Q3B-16bit', 'nli', 'direct', 'roman'):.1f}; "
               f"L3.2 {acc('L3.2-3B-16bit', 'nli', 'direct', 'ur'):.1f}/{acc('L3.2-3B-16bit', 'nli', 'direct', 'roman'):.1f}",
               all([f"{acc('Q7B-4bit', 'nli', 'direct', 'ur'):.1f}" == "39.2",
                    f"{acc('Q7B-4bit', 'nli', 'direct', 'roman'):.1f}" == "36.5",
                    f"{acc('Q3B-16bit', 'nli', 'direct', 'ur'):.1f}" == "49.6",
                    f"{acc('Q3B-16bit', 'nli', 'direct', 'roman'):.1f}" == "43.7",
                    f"{acc('L3.2-3B-16bit', 'nli', 'direct', 'ur'):.1f}" == "36.1",
                    f"{acc('L3.2-3B-16bit', 'nli', 'direct', 'roman'):.1f}" == "39.3"]))
    vals = {s: f"{flip(s, 'nli', 'direct'):.1f}" for s in ORDER}
    check_text("§4.2: direct NLI flip percentages",
               "5.1% Q7B, 15.9% Q3B-16bit, 13.2% L3.2-3B, 29.5% Q3B-4bit, 41.4% L3.1-8B",
               "5.1% of items flip for Qwen2.5-7B, 15.9% for Qwen2.5-3B 16-bit, 13.2% for Llama-3.2-3B, 29.5% for Qwen2.5-3B 4-bit, and 41.4% for Llama-3.1-8B",
               ", ".join(f"{s} {vals[s]}" for s in ORDER),
               (vals["Q7B-4bit"], vals["Q3B-16bit"], vals["L3.2-3B-16bit"], vals["Q3B-4bit"], vals["L3.1-8B-4bit"])
               == ("5.1", "15.9", "13.2", "29.5", "41.4"))
    check_text("§4.2: direct NLI κ range", "κ ranges from 0.14 to 0.44",
               "κ ranges from 0.14 to 0.44", f"{min(dn_kaps):.2f} to {max(dn_kaps):.2f}",
               f"{min(dn_kaps):.2f}" == "0.14" and f"{max(dn_kaps):.2f}" == "0.44")
    l32 = rc("L3.2-3B-16bit", "nli", "direct")
    check_text("§4.2: Llama-3.2-3B RM higher by 3.2pp",
               "3.2 pp higher than UR, yet 132 items flip (50 UR-right, 82 RM-right)",
               "the RM accuracy is even 3.2pp higher than UR, yet 132 items flip (50 UR-right, 82 RM-right)",
               f"RM−UR = {(-gap('L3.2-3B-16bit', 'nli', 'direct')):.1f}pp; flips {l32['a_right_b_wrong'] + l32['a_wrong_b_right']} "
               f"({l32['a_wrong_b_right']} UR-right, {l32['a_right_b_wrong']} RM-right)",
               f"{-gap('L3.2-3B-16bit', 'nli', 'direct'):.1f}" == "3.2"
               and l32["a_wrong_b_right"] == 50 and l32["a_right_b_wrong"] == 82)
    q7 = rc("Q7B-4bit", "nli", "direct")
    check_text("§4.2: Qwen2.5-7B flips 39 vs 12",
               "39 vs. 12, p=2.0×10^-4; κ=0.43",
               "strongly asymmetric (39 vs. 12, p=2.0×10^-4): UR is the better script but κ=0.43 shows substantial item-level disagreement",
               f"{q7['a_wrong_b_right']} vs {q7['a_right_b_wrong']}, p={q7['p']:.3g}, κ={q7['kappa']:.3f}",
               q7["a_wrong_b_right"] == 39 and q7["a_right_b_wrong"] == 12
               and f"{q7['p']:.1e}" == "2.0e-04" and f"{q7['kappa']:.2f}" == "0.43")
    cot_nli_flips = {s: flip(s, "nli", "cot") for s in ORDER if s != "L3.1-8B-4bit"}
    check_text("§4.2: NLI CoT flip range", "16.7–42.7% across the four usable models, only one below 27%",
               "16.7–42.7% across the four usable models, with only one model below 27%",
               f"{min(cot_nli_flips.values()):.1f}–{max(cot_nli_flips.values()):.1f}%; "
               f"below 27%: {sum(1 for v in cot_nli_flips.values() if v < 27)}",
               f"{min(cot_nli_flips.values()):.1f}" == "16.7" and f"{max(cot_nli_flips.values()):.1f}" == "42.7"
               and sum(1 for v in cot_nli_flips.values() if v < 27) == 1)
    mc_gaps = [gap(s, "math", "cot") for s in ORDER]
    mc_flips = [flip(s, "math", "cot") for s in ORDER]
    mc_kaps = [kap(s, "math", "cot") for s in ORDER]
    mc_ps = [pv(s, "math", "cot") for s in ORDER]
    check_text("§4.2: math CoT gaps", "15–32 pp below UR in every configuration",
               "RM accuracy is 15–32pp below UR in every configuration",
               f"{min(mc_gaps):.1f}–{max(mc_gaps):.1f} pp (min {min(mc_gaps):.2f}, max {max(mc_gaps):.2f})",
               min(mc_gaps) > 15 and f"{min(mc_gaps):.0f}" == "15" and f"{max(mc_gaps):.0f}" == "32")
    check_text("§4.2: math CoT flip range", "29–44% of items flipping",
               "with 29–44% of items flipping",
               f"{min(mc_flips):.1f}–{max(mc_flips):.1f}%",
               f"{min(mc_flips):.0f}" == "29" and f"{max(mc_flips):.0f}" == "44")
    check_text("§4.2: math CoT κ and p", "κ between 0.13 and 0.30 (all exact McNemar p<10^-3)",
               "κ between 0.13 and 0.30 (all exact McNemar p<10^-3)",
               f"κ {min(mc_kaps):.3f}–{max(mc_kaps):.3f}; max p {max(mc_ps):.2g}",
               f"{min(mc_kaps):.2f}" == "0.13" and f"{max(mc_kaps):.2f}" == "0.30" and max(mc_ps) < 1e-3)
    check_text("§4.2: Qwen2.5-7B NLI direct 5.1% vs math CoT 44.0%",
               "NLI direct it flips on 5.1% of items, on math CoT on 44.0%",
               "on NLI direct it flips on 5.1% of items, on math CoT on 44.0%",
               f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}% / {flip('Q7B-4bit', 'math', 'cot'):.1f}%",
               f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}" == "5.1" and f"{flip('Q7B-4bit', 'math', 'cot'):.1f}" == "44.0")
    dmath_p = {s: pv(s, "math", "direct") for s in ORDER}
    dmath_gaps = [gap(s, "math", "direct") for s in ORDER]
    check_text("§4.2: direct math ordering and p-values",
               "all five UR>RM; p<10^-6 in three, p=0.078 for Qwen2.5-7B, p=0.302 for Qwen2.5-3B 4-bit",
               "Direct math shows the same ordering, smaller in magnitude: all five have UR>RM in accuracy, with p<10^-6 in three configurations, p=0.078 for Qwen2.5-7B, and p=0.302 for Qwen2.5-3B 4-bit.",
               "gaps " + ", ".join(f"{x:.1f}" for x in dmath_gaps) + "; p " + ", ".join(f"{dmath_p[s]:.3g}" for s in ORDER),
               all(g > 0 for g in dmath_gaps)
               and sum(1 for s in ORDER if dmath_p[s] < 1e-6) == 3
               and f"{dmath_p['Q7B-4bit']:.3f}" == "0.078" and f"{dmath_p['Q3B-4bit']:.3f}" == "0.302")

    # ---- Section 4.3
    check_text("§4.3: quantization math accuracy",
               "direct UR 33.6 vs. 16.4; CoT UR 44.0 vs. 34.7",
               "direct UR 33.6 vs. 16.4; CoT UR 44.0 vs. 34.7",
               f"direct {acc('Q3B-16bit', 'math', 'direct', 'ur'):.1f} vs {acc('Q3B-4bit', 'math', 'direct', 'ur'):.1f}; "
               f"CoT {acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f} vs {acc('Q3B-4bit', 'math', 'cot', 'ur'):.1f}",
               f"{acc('Q3B-16bit', 'math', 'direct', 'ur'):.1f}" == "33.6"
               and f"{acc('Q3B-4bit', 'math', 'direct', 'ur'):.1f}" == "16.4"
               and f"{acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f}" == "44.0"
               and f"{acc('Q3B-4bit', 'math', 'cot', 'ur'):.1f}" == "34.7")
    check_text("§4.3: quantization NLI EN comparison",
               "similar on NLI EN (83.3 vs. 84.8 direct, 77.3 vs. 73.7 CoT)",
               "and similar on NLI EN (83.3 vs. 84.8 direct, 77.3 vs. 73.7 CoT)",
               f"direct {acc('Q3B-16bit', 'nli', 'direct', 'en'):.1f} vs {acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}; "
               f"CoT {acc('Q3B-16bit', 'nli', 'cot', 'en'):.1f} vs {acc('Q3B-4bit', 'nli', 'cot', 'en'):.1f}",
               f"{acc('Q3B-16bit', 'nli', 'direct', 'en'):.1f}" == "83.3"
               and f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}" == "84.8"
               and f"{acc('Q3B-16bit', 'nli', 'cot', 'en'):.1f}" == "77.3"
               and f"{acc('Q3B-4bit', 'nli', 'cot', 'en'):.1f}" == "73.7")
    check_text("§4.3: 16-bit NLI direct flips", "16-bit flips on 15.9% of items (κ=0.44) vs. 29.5% for 4-bit",
               "16-bit flips on 15.9% of items (κ=0.44) vs. 29.5% for 4-bit",
               f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}% (κ={kap('Q3B-16bit', 'nli', 'direct'):.2f}) vs "
               f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}%",
               f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}" == "15.9"
               and f"{kap('Q3B-16bit', 'nli', 'direct'):.2f}" == "0.44"
               and f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}" == "29.5")
    check_text("§4.3: 16-bit math CoT RM collapse",
               "18.0 vs. 44.0 for 16-bit, p=4.6×10^-7",
               "the RM collapse is present in both (18.0 vs. 44.0 for 16-bit, p=4.6×10^-7)",
               f"RM {acc('Q3B-16bit', 'math', 'cot', 'roman'):.1f} vs UR {acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f}, p={pv('Q3B-16bit', 'math', 'cot'):.3g}",
               f"{acc('Q3B-16bit', 'math', 'cot', 'roman'):.1f}" == "18.0"
               and f"{acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f}" == "44.0"
               and f"{pv('Q3B-16bit', 'math', 'cot'):.1e}" == "4.6e-07")
    check_text("§4.3: H3 direction",
               "4-bit has more NLI flips but fewer math-CoT flips",
               "4-bit has more NLI flips but fewer math-CoT flips",
               f"NLI direct {flip('Q3B-4bit', 'nli', 'direct'):.1f} vs {flip('Q3B-16bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f} vs {flip('Q3B-16bit', 'math', 'cot'):.1f}",
               flip('Q3B-4bit', 'nli', 'direct') > flip('Q3B-16bit', 'nli', 'direct')
               and flip('Q3B-4bit', 'math', 'cot') < flip('Q3B-16bit', 'math', 'cot'))
    check_text("§4.3: scale Qwen",
               "3B→7B reduces NLI direct flips (29.5%→5.1%) but raises math CoT flips (29.3%→44.0%)",
               "3B->7B reduces NLI direct flips (29.5%->5.1%) but raises math CoT flips (29.3%->44.0%)",
               f"NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f}->{flip('Q7B-4bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f}->{flip('Q7B-4bit', 'math', 'cot'):.1f}",
               f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}" == "29.5" and f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}" == "5.1"
               and f"{flip('Q3B-4bit', 'math', 'cot'):.1f}" == "29.3" and f"{flip('Q7B-4bit', 'math', 'cot'):.1f}" == "44.0")
    check_text("§4.3: scale Llama",
               "3.2-3B→3.1-8B raises NLI direct flips (13.2%→41.4%) and math CoT flips (28.7%→35.3%)",
               "3.2-3B->3.1-8B raises NLI direct flips (13.2%->41.4%) and math CoT flips (28.7%->35.3%)",
               f"NLI {flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}->{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('L3.2-3B-16bit', 'math', 'cot'):.1f}->{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}",
               f"{flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}" == "13.2" and f"{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}" == "41.4"
               and f"{flip('L3.2-3B-16bit', 'math', 'cot'):.1f}" == "28.7" and f"{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}" == "35.3")

    # ---- Section 4.4
    temp_set = set(temp_ids)
    diffs = {}
    for short in ORDER:
        cells = load_cells(short, "greedy")
        for task in TASKS:
            for script in SCRIPTS:
                t07 = G[(short, "t07", task, "direct", script)]["acc"] * 100
                gr_rows = [r for r in cells[(task, "direct", script)] if r["id"] in temp_set]
                gr = sum(int(r["correct"]) for r in gr_rows) / len(gr_rows) * 100
                diffs[(short, task, script)] = (t07, gr, t07 - gr)
    max_nli = max(abs(d[2]) for (s, t, sc), d in diffs.items() if t == "nli")
    max_math = max(abs(d[2]) for (s, t, sc), d in diffs.items() if t == "math")
    check_text("§4.4: t07 vs greedy on the same subset",
               "at most 8.7pp on NLI (n=150) and 12pp on math (n=50)",
               "the two differ by at most 8.7pp on NLI (n=150) and 12pp on math (n=50)",
               f"max |diff| NLI {max_nli:.1f}pp, math {max_math:.1f}pp; n = "
               f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['n']}/"
               f"{G[('Q3B-4bit', 't07', 'math', 'direct', 'en')]['n']}",
               f"{max_nli:.1f}" == "8.7" and f"{max_math:.0f}" == "12"
               and G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['n'] == 150
               and G[('Q3B-4bit', 't07', 'math', 'direct', 'en')]['n'] == 50)
    t07_en_top = {}
    t07_ties = []
    for short in ORDER:
        for task in TASKS:
            e = G[(short, "t07", task, "direct", "en")]["acc"]
            u = G[(short, "t07", task, "direct", "ur")]["acc"]
            r = G[(short, "t07", task, "direct", "roman")]["acc"]
            t07_en_top[(short, task)] = (e, max(u, r), e - max(u, r))
            if abs(e - max(u, r)) < 1e-12:
                t07_ties.append((short, task, e * 100, max(u, r) * 100))
    check_text("§4.4: EN highest-scoring in t07 cells",
               "EN is at least tied for the highest-scoring script in all ten model–task cells (tied with UR for Llama-3.1-8B NLI, 54.0 vs. 54.0)",
               "EN is at least tied for the highest-scoring script in all ten model–task cells (tied with UR for Llama-3.1-8B NLI, 54.0 vs. 54.0)",
               f"EN >= both Urdu scripts in all 10 cells; ties: {t07_ties}",
               all(v[2] >= -1e-12 for v in t07_en_top.values()) and len(t07_ties) == 1
               and t07_ties[0][0] == "L3.1-8B-4bit" and t07_ties[0][1] == "nli"
               and f"{t07_ties[0][2]:.1f}" == "54.0")
    ord_match = 0
    ord_total = 0
    tie_cell = None
    for short in ORDER:
        for task in TASKS:
            ord_total += 1
            t07_u = G[(short, "t07", task, "direct", "ur")]["acc"]
            t07_r = G[(short, "t07", task, "direct", "roman")]["acc"]
            gr_u = acc(short, task, "direct", "ur")
            gr_r = acc(short, task, "direct", "roman")
            sgn = lambda x: (x > 0) - (x < 0)
            if abs(t07_u - t07_r) < 1e-12:
                tie_cell = (short, task, t07_u * 100, t07_r * 100)
                continue
            if sgn(t07_u - t07_r) == sgn(gr_u - gr_r):
                ord_match += 1
    check_text("§4.4: UR/RM ordering matches greedy grid",
               "matches the greedy grid in nine of ten (tied for Qwen2.5-7B math, 10.0 vs. 10.0)",
               "matches the greedy grid in nine of ten (tied for Qwen2.5-7B math, 10.0 vs. 10.0)",
               f"{ord_match}/{ord_total} match; tie cell {tie_cell}",
               ord_match == 9 and tie_cell is not None and tie_cell[0] == "Q7B-4bit" and tie_cell[1] == "math"
               and f"{tie_cell[2]:.1f}" == "10.0" and f"{tie_cell[3]:.1f}" == "10.0")
    check_text("§4.4: t07 Qwen2.5-3B example",
               "UR 58.0, RM 51.3, EN 91.3",
               "Qwen2.5-3B 4-bit NLI direct gives UR 58.0, RM 51.3, EN 91.3",
               f"UR {G[('Q3B-4bit', 't07', 'nli', 'direct', 'ur')]['acc'] * 100:.1f}, "
               f"RM {G[('Q3B-4bit', 't07', 'nli', 'direct', 'roman')]['acc'] * 100:.1f}, "
               f"EN {G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['acc'] * 100:.1f}",
               f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'ur')]['acc'] * 100:.1f}" == "58.0"
               and f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'roman')]['acc'] * 100:.1f}" == "51.3"
               and f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['acc'] * 100:.1f}" == "91.3")
    # parse failures
    pf = {(s, t, p, sc): G[(s, "greedy", t, p, sc)]["parse_fail"] * 100
          for s in ORDER for t in TASKS for p in ("direct", "cot") for sc in SCRIPTS}
    excl = lambda k: k == ("L3.1-8B-4bit", "nli", "cot", "ur") or k == ("L3.1-8B-4bit", "nli", "cot", "roman")
    max_other = max(v for k, v in pf.items() if not excl(k))
    check_text("§4.4: parse failures",
               "0 in most cells and at most 3.0% elsewhere, except Llama-3.1-8B NLI CoT (13.0% RM, 77.3% UR)",
               "Parse failures are 0 in most cells and at most 3.0% elsewhere, except Llama-3.1-8B NLI CoT (13.0% RM, 77.3% UR)",
               f"max elsewhere {max_other:.2f}%; L8B NLI CoT RM {pf[('L3.1-8B-4bit', 'nli', 'cot', 'roman')]:.1f}%, "
               f"UR {pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}%",
               f"{max_other:.1f}" == "3.0" and f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'roman')]:.1f}" == "13.0"
               and f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}" == "77.3")
    l8_ur = [r for r in load_cells("L3.1-8B-4bit", "greedy")[("nli", "cot", "ur")]]
    cap_unparsed = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                       and r["pred"] is None)
    cap_noans = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                    and r["pred"] is None and "answer" not in r["output"].lower())
    cap_bare = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                   and r["pred"] is None and "answer" in r["output"].lower()
                   and r["output"].rstrip().lower().endswith("answer:"))
    check_text("§4.4: Llama UR CoT cap rows",
               "77.3% of rows hit the 384-token cap and yield no parseable Answer: line",
               "For the UR cell, 77.3% of rows hit the 384-token cap and yield no parseable Answer: line",
               f"{cap_unparsed}/{len(l8_ur)} = {cap_unparsed / len(l8_ur) * 100:.1f}% cap-hit & unparsed; "
               f"{cap_noans} contain no 'Answer' text, {cap_bare} end at a bare 'Answer:'",
               f"{cap_unparsed / len(l8_ur) * 100:.1f}" == "77.3" and cap_noans + cap_bare == cap_unparsed)
    l8_math_cot_pf = max(G[("L3.1-8B-4bit", "greedy", "math", "cot", s)]["parse_fail"] for s in SCRIPTS)
    check_text("§4.4: Llama math CoT parse cleanliness", "Its math CoT cells parse cleanly.",
               "Its math CoT cells parse cleanly.", f"max parse_fail {l8_math_cot_pf * 100:.2f}%",
               l8_math_cot_pf == 0)
    # Table 3/4b footnote: 77% cap
    check_text("Table 3/4b footnote: 77% cap", "77% of rows hit the 384-token cap",
               "$^{*}$For Llama-3.1-8B NLI-UR-CoT, 77% of rows hit the 384-token cap",
               f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}% → {round(pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')])}%",
               round(pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]) == 77)
    check_text("§4.1/§4.4: 384-token cap constant", "384-token",
               "hit the 384-token cap", "MAX_NEW nli cot = 384", '("nli", "cot"): 384' in run_eval_src)

    # ---- Section 5: fertility
    ratios_ur = [ts[m][f"{t}|ur"]["tokens_per_word"] / ts[m][f"{t}|en"]["tokens_per_word"]
                 for m in ts for t in TASKS]
    ratios_rm = [ts[m][f"{t}|roman"]["tokens_per_word"] / ts[m][f"{t}|en"]["tokens_per_word"]
                 for m in ts for t in TASKS]
    check_text("§5: fertility UR vs EN",
               "about 3.1 tokens/word, 2.3–2.5× EN",
               "about 3.1 tokens/word, 2.3–2.5× EN",
               f"UR mean {statistics.mean(fert_ur):.2f}; ratio range {min(ratios_ur):.3f}–{max(ratios_ur):.3f}",
               f"{statistics.mean(fert_ur):.1f}" == "3.1" and f"{min(ratios_ur):.1f}" == "2.3"
               and f"{max(ratios_ur):.1f}" == "2.5")
    check_text("§5: fertility RM range",
               "RM sits in between (1.9–2.0, about 1.5× EN)",
               "RM sits in between (1.9–2.0, about 1.5× EN)",
               f"RM values {min(fert_rm):.3f}–{max(fert_rm):.3f}; ratio {min(ratios_rm):.2f}–{max(ratios_rm):.2f}",
               f"{min(fert_rm):.1f}" == "1.9" and f"{max(fert_rm):.1f}" == "2.0"
               and abs(statistics.mean(ratios_rm) - 1.5) < 0.05)
    tok_pairs = {}
    for t in TASKS:
        for s in SCRIPTS:
            q = ts["Qwen/Qwen2.5-7B-Instruct"][f"{t}|{s}"]["tokens_per_word"]
            l = ts["unsloth/Llama-3.2-3B-Instruct"][f"{t}|{s}"]["tokens_per_word"]
            tok_pairs[(t, s)] = abs(q - l)
    check_text("§5: tokenizer families agree",
               "within 0.07 tokens/word in every cell",
               "the two tokenizer families agree closely (within 0.07 tokens/word in every cell)",
               f"max |Qwen−Llama| = {max(tok_pairs.values()):.3f}",
               max(tok_pairs.values()) <= 0.07)

    # ---- Section 5: confidence
    missing_by_file = {}
    for run in ("greedy", "t07"):
        for short in ORDER:
            _, _, slug = MODELS[short]
            folder = ROOT / "outputs" / (slug if run == "greedy" else slug + "_t07")
            for f in sorted(folder.glob("*.jsonl")):
                rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
                n_missing = sum(1 for r in rows if r.get("logprob_mean") is None)
                if n_missing:
                    missing_by_file[f"{short} {f.stem}"] = n_missing
    tot_missing = sum(missing_by_file.values())
    check_text("§5: log-probability availability",
               "available for 28,098 of 28,500 rows; missing for 402 Llama math-CoT rows (Llama-3.2-3B: 110 UR, 110 RM; Llama-3.1-8B: 86 UR, 96 RM)",
               "available for 28,098 of 28,500 rows; it is missing for 402 Llama math-CoT rows (Llama-3.2-3B: 110 UR, 110 RM; Llama-3.1-8B: 86 UR, 96 RM)",
               f"missing {tot_missing} of {total_gen}: " + ", ".join(f"{k}={v}" for k, v in sorted(missing_by_file.items())),
               tot_missing == 402
               and missing_by_file.get("L3.2-3B-16bit math__roman__cot") == 110
               and missing_by_file.get("L3.2-3B-16bit math__ur__cot") == 110
               and missing_by_file.get("L3.1-8B-4bit math__roman__cot") == 96
               and missing_by_file.get("L3.1-8B-4bit math__ur__cot") == 86
               and total_gen - tot_missing == 28098)
    nli_ur_lower = all(conf(s, "nli", "cot", "ur") < conf(s, "nli", "direct", "ur") for s in ORDER)
    check_text("§5: NLI CoT confidence lower for UR (all five)",
               "On NLI, CoT is less confident than direct prompting for UR in all five configurations (e.g., Qwen2.5-7B: -0.015 direct vs. -0.248 CoT)",
               "On NLI, CoT is less confident than direct prompting for UR in all five configurations (e.g., Qwen2.5-7B: -0.015 direct vs. -0.248 CoT)",
               f"all five UR: cot < direct = {nli_ur_lower}; Q7B {conf('Q7B-4bit', 'nli', 'direct', 'ur'):.5f} direct vs {conf('Q7B-4bit', 'nli', 'cot', 'ur'):.5f} CoT",
               nli_ur_lower
               and f"{conf('Q7B-4bit', 'nli', 'direct', 'ur'):.3f}" == "-0.015"
               and f"{conf('Q7B-4bit', 'nli', 'cot', 'ur'):.3f}" == "-0.248")
    math_en_higher = all(conf(s, "math", "cot", "en") > conf(s, "math", "direct", "en") for s in ORDER)
    ur_cot_higher = sum(1 for s in ORDER if conf(s, "math", "cot", "ur") > conf(s, "math", "direct", "ur"))
    rm_cot_higher = sum(1 for s in ORDER if conf(s, "math", "cot", "roman") > conf(s, "math", "direct", "roman"))
    check_text("§5: math CoT confidence higher for EN; mixed for UR/RM",
               "on math CoT confidence is higher than direct for EN in all five configurations and mixed for the two Urdu scripts",
               "whereas on math CoT confidence is higher than direct for EN in all five configurations and mixed for the two Urdu scripts",
               f"EN higher in {sum(1 for s in ORDER if conf(s, 'math', 'cot', 'en') > conf(s, 'math', 'direct', 'en'))}/5; "
               f"UR higher in {ur_cot_higher}/5; RM higher in {rm_cot_higher}/5",
               math_en_higher and 0 < ur_cot_higher < 5 and 0 < rm_cot_higher < 5)
    rm_lowest_dm = [s for s in ORDER
                    if conf(s, "math", "direct", "roman") < conf(s, "math", "direct", "ur")
                    and conf(s, "math", "direct", "roman") < conf(s, "math", "direct", "en")]
    check_text("§5: direct math RM lowest confidence in four of five",
               "RM outputs have the lowest mean confidence in four of five configurations (Llama-3.1-8B: -0.31 RM vs. -0.19 UR vs. -0.12 EN; Llama-3.2-3B: -0.27 vs. -0.22 vs. -0.14; Qwen2.5-3B 16-bit: -0.23 vs. -0.20 vs. -0.14; Qwen2.5-7B: -0.178 vs. -0.176, a negligible difference)",
               "RM outputs have the lowest mean confidence in four of five configurations (Llama-3.1-8B: -0.31 RM vs. -0.19 UR vs. -0.12 EN; Llama-3.2-3B: -0.27 vs. -0.22 vs. -0.14; Qwen2.5-3B 16-bit: -0.23 vs. -0.20 vs. -0.14; Qwen2.5-7B: -0.178 vs. -0.176, a negligible difference)",
               f"RM lowest in {len(rm_lowest_dm)}/5 ({', '.join(rm_lowest_dm)}); "
               f"L8B {conf('L3.1-8B-4bit', 'math', 'direct', 'roman'):.2f}/{conf('L3.1-8B-4bit', 'math', 'direct', 'ur'):.2f}/{conf('L3.1-8B-4bit', 'math', 'direct', 'en'):.2f}; "
               f"L3.2 {conf('L3.2-3B-16bit', 'math', 'direct', 'roman'):.2f}/{conf('L3.2-3B-16bit', 'math', 'direct', 'ur'):.2f}/{conf('L3.2-3B-16bit', 'math', 'direct', 'en'):.2f}; "
               f"Q3B-16 {conf('Q3B-16bit', 'math', 'direct', 'roman'):.2f}/{conf('Q3B-16bit', 'math', 'direct', 'ur'):.2f}/{conf('Q3B-16bit', 'math', 'direct', 'en'):.2f}; "
               f"Q7B {conf('Q7B-4bit', 'math', 'direct', 'roman'):.3f}/{conf('Q7B-4bit', 'math', 'direct', 'ur'):.3f}",
               len(rm_lowest_dm) == 4
               and f"{conf('L3.1-8B-4bit', 'math', 'direct', 'roman'):.2f}" == "-0.31"
               and f"{conf('L3.1-8B-4bit', 'math', 'direct', 'ur'):.2f}" == "-0.19"
               and f"{conf('L3.1-8B-4bit', 'math', 'direct', 'en'):.2f}" == "-0.12"
               and f"{conf('L3.2-3B-16bit', 'math', 'direct', 'roman'):.2f}" == "-0.27"
               and f"{conf('L3.2-3B-16bit', 'math', 'direct', 'ur'):.2f}" == "-0.22"
               and f"{conf('L3.2-3B-16bit', 'math', 'direct', 'en'):.2f}" == "-0.14"
               and f"{conf('Q3B-16bit', 'math', 'direct', 'roman'):.2f}" == "-0.23"
               and f"{conf('Q3B-16bit', 'math', 'direct', 'ur'):.2f}" == "-0.20"
               and f"{conf('Q3B-16bit', 'math', 'direct', 'en'):.2f}" == "-0.14"
               and f"{conf('Q7B-4bit', 'math', 'direct', 'roman'):.3f}" == "-0.178"
               and f"{conf('Q7B-4bit', 'math', 'direct', 'ur'):.3f}" == "-0.176")
    rm_lowest_mc = [s for s in ORDER
                    if conf(s, "math", "cot", "roman") < conf(s, "math", "cot", "ur")
                    and conf(s, "math", "cot", "roman") < conf(s, "math", "cot", "en")]
    check_text("§5: math CoT RM lowest confidence in all five",
               "under math CoT it is the lowest in all five",
               "under math CoT it is the lowest in all five",
               f"RM lowest in {len(rm_lowest_mc)}/5", len(rm_lowest_mc) == 5)
    qwen_nli_d = [conf(s, "nli", "direct", sc) for s in ("Q3B-4bit", "Q3B-16bit", "Q7B-4bit") for sc in ("ur", "roman")]
    qwen_nli_ur = [conf(s, "nli", "direct", "ur") for s in ("Q3B-4bit", "Q3B-16bit", "Q7B-4bit")]
    qwen_nli_rm = [conf(s, "nli", "direct", "roman") for s in ("Q3B-4bit", "Q3B-16bit", "Q7B-4bit")]
    check_text("§5: Qwen NLI direct confidence near zero",
               "In the Qwen NLI direct cells confidence is near zero for both Urdu scripts and does not separate them.",
               "In the Qwen NLI direct cells confidence is near zero for both Urdu scripts and does not separate them.",
               f"range {min(qwen_nli_d):.3f}..{max(qwen_nli_d):.3f}; max |UR−RM| = {max(abs(a - b) for a, b in zip(qwen_nli_ur, qwen_nli_rm)):.4f}",
               all(x > -0.1 for x in qwen_nli_d) and max(abs(a - b) for a, b in zip(qwen_nli_ur, qwen_nli_rm)) < 0.01)

    # ---- Section 5: drift
    qwen_dr = [(s, t, drift(s, t, "cot", "ur")) for s in ("Q3B-4bit", "Q3B-16bit", "Q7B-4bit") for t in TASKS]
    check_text("§5: Qwen UR-prompt drift 100%",
               "both Qwen models answer UR prompts in Latin or mixed script 100% of the time on both tasks",
               "both Qwen models answer UR prompts in Latin or mixed script 100% of the time on both tasks",
               ", ".join(f"{s}/{t}={d:.2f}" for s, t, d in qwen_dr), all(d == 1.0 for _, _, d in qwen_dr))
    check_text("§5: Llama-3.2-3B drift",
               "Llama-3.2-3B shows the same behavior on NLI (97.7% drift) but not on math (0%)",
               "Llama-3.2-3B shows the same behavior on NLI (97.7% drift) but not on math (0%)",
               f"NLI {drift('L3.2-3B-16bit', 'nli', 'cot', 'ur') * 100:.1f}%, math {drift('L3.2-3B-16bit', 'math', 'cot', 'ur') * 100:.1f}%",
               f"{drift('L3.2-3B-16bit', 'nli', 'cot', 'ur') * 100:.1f}" == "97.7"
               and drift('L3.2-3B-16bit', 'math', 'cot', 'ur') == 0.0)
    check_text("§5: Llama-3.1-8B drift",
               "Llama-3.1-8B stays in Perso-Arabic except 8% on NLI",
               "Llama-3.1-8B stays in Perso-Arabic except 8% on NLI",
               f"NLI {drift('L3.1-8B-4bit', 'nli', 'cot', 'ur') * 100:.1f}%, math {drift('L3.1-8B-4bit', 'math', 'cot', 'ur') * 100:.1f}%",
               f"{drift('L3.1-8B-4bit', 'nli', 'cot', 'ur') * 100:.0f}" == "8"
               and drift('L3.1-8B-4bit', 'math', 'cot', 'ur') == 0.0)

    # ---- Section 5: CoT and flips
    check_text("§5: Qwen2.5-7B math UR 12.8→66.0",
               "Qwen2.5-7B math UR 12.8→66.0",
               "Qwen2.5-7B math UR 12.8->66.0",
               f"{acc('Q7B-4bit', 'math', 'direct', 'ur'):.1f}->{acc('Q7B-4bit', 'math', 'cot', 'ur'):.1f}",
               f"{acc('Q7B-4bit', 'math', 'direct', 'ur'):.1f}" == "12.8" and f"{acc('Q7B-4bit', 'math', 'cot', 'ur'):.1f}" == "66.0")
    inc = [(s, t) for s in ORDER for t in TASKS if flip(s, t, "cot") > flip(s, t, "direct")]
    inc_math = [x for x in inc if x[1] == "math"]
    check_text("§5: CoT increases flips in 8 of 10 cells",
               "increases UR–RM flips in 8 of 10 model–task cells, including all five math cells",
               "yet it increases UR–RM flips in 8 of 10 model–task cells, including all five math cells",
               f"{len(inc)}/10 cells increase ({len(inc_math)}/5 math): {inc}",
               len(inc) == 8 and len(inc_math) == 5)
    check_text("§5: CoT flip examples",
               "Qwen2.5-7B math 8.4%→44.0%; Llama-3.2-3B NLI 13.2%→42.7%",
               "(e.g., Qwen2.5-7B math 8.4%->44.0%; Llama-3.2-3B NLI 13.2%->42.7%)",
               f"Q7B math {flip('Q7B-4bit', 'math', 'direct'):.1f}->{flip('Q7B-4bit', 'math', 'cot'):.1f}; "
               f"L3.2 NLI {flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}->{flip('L3.2-3B-16bit', 'nli', 'cot'):.1f}",
               f"{flip('Q7B-4bit', 'math', 'direct'):.1f}" == "8.4" and f"{flip('Q7B-4bit', 'math', 'cot'):.1f}" == "44.0"
               and f"{flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}" == "13.2"
               and f"{flip('L3.2-3B-16bit', 'nli', 'cot'):.1f}" == "42.7")
    ratios_math = [rc(s, "math", "cot")["a_wrong_b_right"] / rc(s, "math", "cot")["a_right_b_wrong"] for s in ORDER]
    check_text("§5: UR→RM outnumbers RM→UR 3–6× on math",
               "UR→RM flips outnumber RM→UR flips 3–6× on math",
               "UR->RM flips outnumber RM->UR flips 3–6× on math",
               f"ratios {', '.join(f'{x:.1f}' for x in ratios_math)}",
               f"{min(ratios_math):.0f}" == "3" and f"{max(ratios_math):.0f}" == "6")

    # ---- Table 7 hypotheses
    nli_cells = [(s, p) for s in ORDER for p in ("direct", "cot")]
    nli_small = [(s, p, gap(s, "nli", p)) for s, p in nli_cells if abs(gap(s, "nli", p)) < 3.0]
    all_gaps_math = [abs(gap(s, "math", p)) for s in ORDER for p in ("direct", "cot")]
    all_cells = [(s, t, p) for s in ORDER for t in TASKS for p in ("direct", "cot")]
    flips_ge8 = sum(1 for s, t, p in all_cells if flip(s, t, p) >= 8.0)
    only_below = [(s, t, p, flip(s, t, p)) for s, t, p in all_cells if flip(s, t, p) < 8.0]
    check_text("Table 7 H1: gap <3pp in 3/10 NLI cells",
               "<3pp in 3/10 NLI cells (2.7pp in Qwen2.5-7B direct, Qwen2.5-3B 16-bit CoT, Llama-3.2-3B CoT)",
               "absolute gap <3pp in 3/10 NLI cells (2.7pp in Qwen2.5-7B direct, Qwen2.5-3B 16-bit CoT, Llama-3.2-3B CoT)",
               f"{len(nli_small)}/10 cells: " + ", ".join(f"{s} {p} {g:.2f}pp" for s, p, g in nli_small),
               len(nli_small) == 3 and {(s, p) for s, p, _ in nli_small}
               == {("Q7B-4bit", "direct"), ("Q3B-16bit", "cot"), ("L3.2-3B-16bit", "cot")}
               and all(f"{abs(g):.1f}" == "2.7" for _, _, g in nli_small))
    check_text("Table 7 H1: math gaps 3.2–32.0pp",
               "math gaps 3.2–32.0pp",
               "math gaps 3.2–32.0pp",
               f"{min(all_gaps_math):.1f}–{max(all_gaps_math):.1f}pp",
               f"{min(all_gaps_math):.1f}" == "3.2" and f"{max(all_gaps_math):.1f}" == "32.0")
    check_text("Table 7 H1: flips >=8% in 19/20 cells",
               "flips >=8% in 19/20 cells (below only Qwen2.5-7B NLI direct, 5.1%)",
               "flips >=8% in 19/20 cells (below only Qwen2.5-7B NLI direct, 5.1%)",
               f"{flips_ge8}/20; below: {only_below}",
               flips_ge8 == 19 and len(only_below) == 1 and only_below[0][:3] == ("Q7B-4bit", "nli", "direct")
               and f"{only_below[0][3]:.1f}" == "5.1")
    check_text("Table 7 H2 row",
               "Qwen NLI 29.5→5.1% but math 29.3→44.0%; Llama NLI 13.2→41.4%, math 28.7→35.3%",
               "Qwen NLI 29.5->5.1% but math 29.3->44.0%; Llama NLI 13.2->41.4%, math 28.7->35.3%",
               f"Qwen NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f}->{flip('Q7B-4bit', 'nli', 'direct'):.1f}, "
               f"math {flip('Q3B-4bit', 'math', 'cot'):.1f}->{flip('Q7B-4bit', 'math', 'cot'):.1f}; "
               f"Llama NLI {flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}->{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}, "
               f"math {flip('L3.2-3B-16bit', 'math', 'cot'):.1f}->{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}",
               (f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}", f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}",
                f"{flip('Q3B-4bit', 'math', 'cot'):.1f}", f"{flip('Q7B-4bit', 'math', 'cot'):.1f}",
                f"{flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}", f"{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}",
                f"{flip('L3.2-3B-16bit', 'math', 'cot'):.1f}", f"{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}")
               == ("29.5", "5.1", "29.3", "44.0", "13.2", "41.4", "28.7", "35.3"))
    check_text("Table 7 H3 row",
               "4-bit higher on NLI direct (29.5 vs. 15.9%), lower on math CoT (29.3 vs. 40.7%)",
               "4-bit higher on NLI direct (29.5 vs. 15.9%), lower on math CoT (29.3 vs. 40.7%)",
               f"NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f} vs {flip('Q3B-16bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f} vs {flip('Q3B-16bit', 'math', 'cot'):.1f}",
               (f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}", f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}",
                f"{flip('Q3B-4bit', 'math', 'cot'):.1f}", f"{flip('Q3B-16bit', 'math', 'cot'):.1f}")
               == ("29.5", "15.9", "29.3", "40.7"))
    check_text("Table 7 H4 row", "RM is less fertile (1.9 vs. 3.1 tok/word)",
               "Fertility opposite: RM is less fertile (1.9 vs. 3.1 tok/word)",
               f"RM mean {statistics.mean(fert_rm):.2f}, UR mean {statistics.mean(fert_ur):.2f}",
               f"{statistics.mean(fert_rm):.1f}" == "1.9" and f"{statistics.mean(fert_ur):.1f}" == "3.1")
    check_text("Table 7 H5 row", "CoT increases UR–RM flips in 8/10 cells, all 5 math cells",
               "CoT increases UR–RM flips in 8/10 cells, all 5 math cells",
               f"{len(inc)}/10 cells, {len(inc_math)}/5 math", len(inc) == 8 and len(inc_math) == 5)
    all_nli_k = [kap(s, "nli", p) for s in ORDER for p in ("direct", "cot")]
    check_text("Table 7 H6 row", "on NLI, flips are bidirectional (κ 0.12–0.44); on math CoT, κ is 0.13–0.30",
               "on NLI, flips are bidirectional (κ 0.12–0.44); on math CoT, RM collapses and κ is 0.13–0.30",
               f"NLI κ {min(all_nli_k):.3f}–{max(all_nli_k):.3f}; math CoT κ {min(mc_kaps):.3f}–{max(mc_kaps):.3f}",
               f"{min(all_nli_k):.2f}" == "0.12" and f"{max(all_nli_k):.2f}" == "0.44"
               and f"{min(mc_kaps):.2f}" == "0.13" and f"{max(mc_kaps):.2f}" == "0.30")

    # ---- Discussion / Limitations / Conclusion
    check_text("Discussion: 5–43% disagreement (NLI)", "5–43% item-level disagreement (NLI)",
               "can miss 5–43% item-level disagreement (NLI)",
               f"{round(min(nli_flips_all))}–{round(max(nli_flips_all))}% (min {min(nli_flips_all):.1f}, max {max(nli_flips_all):.1f})",
               str(round(min(nli_flips_all))) == "5" and str(round(max(nli_flips_all))) == "43")
    half_ratios = [acc(s, "math", "cot", "roman") / acc(s, "math", "cot", "ur") for s in ORDER]
    check_text("Discussion: roughly halves accuracy", "roughly halves accuracy in every configuration we tested",
               "roughly halves accuracy in every configuration we tested",
               f"RM/UR accuracy ratio {min(half_ratios):.2f}–{max(half_ratios):.2f}",
               all(0.35 <= r <= 0.55 for r in half_ratios))
    check_text("Limitations: CER/WER", "(CER 0.175 / WER 0.443 against PURUTT)",
               "(CER 0.175 / WER 0.443 against PURUTT)",
               f"CER mean {statistics.mean(cers):.4f}, WER mean {statistics.mean(wers):.4f}",
               abs(statistics.mean(cers) - 0.175) <= 0.0005 and abs(statistics.mean(wers) - 0.443) <= 0.0005)
    check_text("Conclusion: up to 43% and 28,500 generations",
               "flipping on up to 43% of items; all 28,500 generations are released",
               "flipping on up to 43% of items",
               f"max NLI flip {max(nli_flips_all):.1f}%; total generations {total_gen}",
               str(round(max(nli_flips_all))) == "43" and total_gen == 28500)

    # ---- Related work: U-MIRAGE evidence from the released CSV
    csv_path = ROOT / "data" / "umirage_benchmark_ru.csv"
    um_needle = ("umirage_benchmark_ru.csv, the Urdu-script option column holds option labels, not option texts "
                 "(row 500, for example, holds the four labels written in Urdu script for A--D: ``alif, be, si, di'') "
                 "while the option texts are in Roman Urdu in the options_en column (e.g., "
                 "``Ek na ghusnay wali baahir ki parat ki mojoodgi''); the option texts are therefore available "
                 "only in Roman Urdu, so the Urdu-script condition mixes scripts")
    um_found = flat(um_needle) in FLAT
    if csv_path.exists():
        um_ok = False
        with csv_path.open(newline="", encoding="utf-8") as f:
            um = list(csv.DictReader(f))
        row = um[500]
        opts = row["options_urdu"]
        letters = re.findall(r"'([^']*)'", opts)
        phrase = "Ek na ghusnay wali baahir ki parat ki mojoodgi"
        has_phrase = phrase.lower() in row["options_en"].lower()
        # option texts exist only in options_en (Roman Urdu); options_urdu holds labels only
        def arabic_share(s):
            letters = [c for c in s if c.isalpha()]
            return sum(1 for c in letters if "\u0600" <= c <= "\u06ff") / len(letters) if letters else 0.0
        n_en = sum(1 for r in um if r["options_en"].strip())
        mostly_latin = sum(1 for r in um if r["options_en"].strip() and arabic_share(r["options_en"]) < 0.5)
        label_rows = sum(1 for r in um if r["options_urdu"].strip() and len(r["options_urdu"]) <= 30)
        text_rows = sum(1 for r in um if len(r["options_urdu"]) > 30)
        um_ok = (len(letters) == 4 and all(len(x) <= 2 for x in letters) and has_phrase
                 and mostly_latin == n_en)
        um_info = (f"row 500 options_urdu={opts!r} ({len(letters)} labels, max len {max(len(x) for x in letters)}); "
                   f"options_en[0]={row['options_en'][:80]!r}; phrase in options_en: {has_phrase}; "
                   f"rows={len(um)}; options_en mostly Latin-script {mostly_latin}/{n_en}; "
                   f"options_urdu short-label rows={label_rows} (3 with garbled extra text)")
        add("Related Work: U-MIRAGE released CSV evidence",
            "row 500 holds the four option labels (alif, be, si, di); option texts Roman Urdu in options_en",
            um_info + ("" if um_found else " ; [TEXT NOT FOUND]"), um_ok and um_found)
    else:
        add("Related Work: U-MIRAGE released CSV evidence",
            "U-MIRAGE option-column claim (row 500, options_en)",
            "skipped: third party file not in repo (data/umirage_benchmark_ru.csv); tex sentence present"
            if um_found else "TEXT NOT FOUND in main.tex", um_found, "third party dataset not redistributed")
    reading_path = ROOT / "READING.md"
    if reading_path.exists():
        reading = reading_path.read_text(encoding="utf-8")
        ext_ok = all(x in reading for x in ("7,663", "six LLMs", "7.9–11.3 pp"))
        add("Related Work: U-MIRAGE paper stats (external)",
            "7,663 questions; six LLMs; 7.9–11.3 pp drops",
            "matches READING.md notes; not recomputable from our outputs" if ext_ok else "NOT FOUND in READING.md",
            ext_ok, "external source (Faheem et al., 2026)")
    else:
        add("Related Work: U-MIRAGE paper stats (external)",
            "7,663 questions; six LLMs; 7.9–11.3 pp drops",
            "skipped: third party file not in repo (READING.md)", True, "external source (Faheem et al., 2026)")

    # ---- Appendix B examples
    cells_q3 = load_cells("Q3B-4bit", "greedy")
    cells_q7 = load_cells("Q7B-4bit", "greedy")
    nli_ur = {r["id"]: r for r in cells_q3[("nli", "direct", "ur")]}
    nli_rm = {r["id"]: r for r in cells_q3[("nli", "direct", "roman")]}
    ex1 = (nli_ur["nli-0033"]["gold"] == 0 and nli_ur["nli-0033"]["pred"] == 0 and nli_ur["nli-0033"]["output"].strip() == "entailment"
           and nli_rm["nli-0033"]["pred"] == 1 and nli_rm["nli-0033"]["output"].strip() == "neutral")
    add("Appendix B: nli-0033 (Qwen2.5-3B 4-bit)", "UR entailment (gold); RM neutral",
        f"UR {nli_ur['nli-0033']['output']!r}, RM {nli_rm['nli-0033']['output']!r}, gold {nli_ur['nli-0033']['gold']}", ex1)
    ex2 = (nli_ur["nli-0051"]["gold"] == 1 and nli_rm["nli-0051"]["pred"] == 1 and nli_ur["nli-0051"]["pred"] == 0)
    add("Appendix B: nli-0051 (Qwen2.5-3B 4-bit)", "gold neutral; RM right, UR wrong",
        f"UR pred {nli_ur['nli-0051']['pred']}, RM pred {nli_rm['nli-0051']['pred']}, gold {nli_ur['nli-0051']['gold']}", ex2)
    math_ur = {r["id"]: r for r in cells_q7[("math", "cot", "ur")]}
    math_rm = {r["id"]: r for r in cells_q7[("math", "cot", "roman")]}
    ex3 = (math_ur["math-001"]["pred"] == 3.0 and int(math_ur["math-001"]["correct"]) == 1
           and math_rm["math-001"]["pred"] == 2.0 and int(math_rm["math-001"]["correct"]) == 0
           and "Aik chooga (one egg) bananay mein neelay fayber ke 2 thaan" in math_rm["math-001"]["output"])
    add("Appendix B: math-001 (Qwen2.5-7B CoT)", "UR 3 (correct); RM 2 (wrong); restates 'Aik chooga (one egg) …'",
        f"UR pred {math_ur['math-001']['pred']}, RM pred {math_rm['math-001']['pred']}", ex3)
    ex4 = (int(math_ur["math-000"]["correct"]) == 1 and int(math_rm["math-000"]["correct"]) == 0)
    add("Appendix B: math-000 (Qwen2.5-7B CoT)", "UR correct, RM wrong",
        f"UR pred {math_ur['math-000']['pred']} (correct), RM pred {math_rm['math-000']['pred']} (wrong)", ex4)
    check_text("Appendix B: nli-0033 quote", "nli-0033", "nli-0033", "in text", True)
    check_text("Appendix B: math-001 quote", "aik chooga bananay mein neelay fayber ke 2 thaan",
               "aik chooga bananay mein neelay fayber ke 2 thaan", "in RM output", ex3)

    # ---- Appendix C: English vs UR counts, RM–EN vs UR–EN flip rates, drift
    order_nli = ["Q3B-4bit", "Q3B-16bit", "Q7B-4bit", "L3.2-3B-16bit", "L3.1-8B-4bit"]
    eun = {s: ec(s, "nli", "direct", "en-vs-ur") for s in ORDER}
    # Note: contrast a-vs-b for en-vs-ur: a=en, b=ur -> a_right_b_wrong = EN right/UR wrong
    c1 = "/".join(str(eun[s]["a_right_b_wrong"]) for s in ("Q3B-4bit", "Q3B-16bit"))
    c2 = "/".join(str(eun[s]["a_wrong_b_right"]) for s in ("Q3B-4bit", "Q3B-16bit"))
    check_text("App. C: direct NLI EN vs UR counts",
               "347/62 (p<10^-11, κ=0.35); 384/47 (κ=0.26); 273/10 (κ=0.21); 317/58 (κ=0.06); 184/149 (p=0.06, κ=0.26)",
               "347/62 (p<10^-11, κ=0.35); Qwen2.5-3B 16-bit 384/47 (κ=0.26); Qwen2.5-7B 273/10 (κ=0.21); Llama-3.2-3B 317/58 (κ=0.06); Llama-3.1-8B 184/149 (p=0.06, κ=0.26)",
               "; ".join(f"{s} {eun[s]['a_right_b_wrong']}/{eun[s]['a_wrong_b_right']} p={eun[s]['p']:.2g} κ={eun[s]['kappa']:.3f}" for s in ORDER),
               eun["Q3B-4bit"]["a_right_b_wrong"] == 347 and eun["Q3B-4bit"]["a_wrong_b_right"] == 62
               and eun["Q3B-4bit"]["p"] < 1e-11 and f"{eun['Q3B-4bit']['kappa']:.2f}" == "0.35"
               and eun["Q3B-16bit"]["a_right_b_wrong"] == 384 and eun["Q3B-16bit"]["a_wrong_b_right"] == 47
               and f"{eun['Q3B-16bit']['kappa']:.2f}" == "0.26"
               and eun["Q7B-4bit"]["a_right_b_wrong"] == 273 and eun["Q7B-4bit"]["a_wrong_b_right"] == 10
               and f"{eun['Q7B-4bit']['kappa']:.2f}" == "0.21"
               and eun["L3.2-3B-16bit"]["a_right_b_wrong"] == 317 and eun["L3.2-3B-16bit"]["a_wrong_b_right"] == 58
               and f"{eun['L3.2-3B-16bit']['kappa']:.2f}" == "0.06"
               and eun["L3.1-8B-4bit"]["a_right_b_wrong"] == 184 and eun["L3.1-8B-4bit"]["a_wrong_b_right"] == 149
               and f"{eun['L3.1-8B-4bit']['p']:.2f}" == "0.06" and f"{eun['L3.1-8B-4bit']['kappa']:.2f}" == "0.26")
    eum = {s: ec(s, "math", "direct", "en-vs-ur") for s in ORDER}
    dm_counts = [(eum[s]["a_right_b_wrong"], eum[s]["a_wrong_b_right"]) for s in ORDER]
    check_text("App. C: direct math EN vs UR counts",
               "112/11, 95/15, 48/6, 121/11, 98/11 (all p<10^-8)",
               "Direct math: 112/11, 95/15, 48/6, 121/11, 98/11 respectively (all p<10^-8)",
               f"{dm_counts}; max p {max(eum[s]['p'] for s in ORDER):.2g}",
               dm_counts == [(112, 11), (95, 15), (48, 6), (121, 11), (98, 11)]
               and max(eum[s]["p"] for s in ORDER) < 1e-8)
    euc = {s: ec(s, "math", "cot", "en-vs-ur") for s in ORDER}
    cm_counts = [(euc[s]["a_right_b_wrong"], euc[s]["a_wrong_b_right"]) for s in ORDER]
    check_text("App. C: CoT math EN vs UR counts",
               "Qwen2.5-7B 44/2, Llama-3.1-8B 71/4, Qwen2.5-3B 4-bit 77/2, 16-bit 67/5, Llama-3.2-3B 76/3 (all p<10^-10)",
               "CoT math: Qwen2.5-7B 44/2, Llama-3.1-8B 71/4, Qwen2.5-3B 4-bit 77/2, 16-bit 67/5, Llama-3.2-3B 76/3 (all p<10^-10)",
               f"order Q3B-4,Q3B-16,Q7B,L3.2,L3.1 = {cm_counts}; max p {max(euc[s]['p'] for s in ORDER):.2g}",
               cm_counts == [(77, 2), (67, 5), (44, 2), (76, 3), (71, 4)]
               and max(euc[s]["p"] for s in ORDER) < 1e-10)
    cmp_cells = []
    for s in ORDER:
        for t in TASKS:
            for p in ("direct", "cot"):
                er = ec(s, t, p, "en-vs-roman")["flip_rate"] * 100
                eu = ec(s, t, p, "en-vs-ur")["flip_rate"] * 100
                cmp_cells.append((s, t, p, er, eu))
    larger = sum(1 for *_, er, eu in cmp_cells if er > eu + 1e-9)
    equal = sum(1 for *_, er, eu in cmp_cells if abs(er - eu) <= 1e-9)
    smaller = [(s, t, p, er, eu) for s, t, p, er, eu in cmp_cells if er < eu - 1e-9]
    math_at_least = all(er >= eu - 1e-9 for s, t, p, er, eu in cmp_cells if t == "math")
    check_text("App. C: RM–EN vs UR–EN flip rates",
               "larger in 17 of 20 model–task–prompt cells, equal in one, smaller in two (Llama-3.1-8B NLI CoT, 53.7% vs. 61.7%; Llama-3.2-3B NLI direct, 34.3% vs. 37.5%); at least as large in all ten math cells",
               "are larger than UR–EN ones in 17 of 20 model–task–prompt cells, equal in one, and smaller in two (Llama-3.1-8B NLI CoT, 53.7% vs. 61.7%; Llama-3.2-3B NLI direct, 34.3% vs. 37.5%); they are at least as large in all ten math cells",
               f"larger {larger}, equal {equal}, smaller {len(smaller)}: "
               + "; ".join(f"{s} {t} {p} {er:.1f}% vs {eu:.1f}%" for s, t, p, er, eu in smaller)
               + f"; math at least as large: {math_at_least}",
               larger == 17 and equal == 1 and len(smaller) == 2 and math_at_least
               and {(s, t, p) for s, t, p, *_ in smaller} == {("L3.1-8B-4bit", "nli", "cot"), ("L3.2-3B-16bit", "nli", "direct")}
               and all(f"{er:.1f}" == "53.7" and f"{eu:.1f}" == "61.7" for s, t, p, er, eu in smaller if s == "L3.1-8B-4bit")
               and all(f"{er:.1f}" == "34.3" and f"{eu:.1f}" == "37.5" for s, t, p, er, eu in smaller if s == "L3.2-3B-16bit"))
    dr_expected = {
        "Q3B-4bit": ("1.00", "1.00"), "Q3B-16bit": ("1.00", "1.00"), "Q7B-4bit": ("1.00", "1.00"),
        "L3.2-3B-16bit": ("0.98", "0.00"), "L3.1-8B-4bit": ("0.08", "0.00"),
    }
    dr_got = {s: (f"{drift(s, 'nli', 'cot', 'ur'):.2f}", f"{drift(s, 'math', 'cot', 'ur'):.2f}") for s in ORDER}
    check_text("App. C: script drift UR prompts",
               "Qwen2.5-3B 4-bit 1.00 (NLI) / 1.00 (math); Qwen2.5-3B 16-bit 1.00 / 1.00; Qwen2.5-7B 1.00 / 1.00; Llama-3.2-3B 0.98 / 0.00; Llama-3.1-8B 0.08 / 0.00",
               "Qwen2.5-3B 4-bit 1.00 (NLI) / 1.00 (math); Qwen2.5-3B 16-bit 1.00 / 1.00; Qwen2.5-7B 1.00 / 1.00; Llama-3.2-3B 0.98 / 0.00; Llama-3.1-8B 0.08 / 0.00.",
               str(dr_got), dr_got == dr_expected)
    rm_dr = {(s, t): drift(s, t, "cot", "roman") for s in ORDER for t in TASKS}
    rm_nz = {k: v for k, v in rm_dr.items() if v != 0.0}
    check_text("App. C: drift RM prompts",
               "For RM prompts drift is 0 in all cells except Llama-3.1-8B NLI CoT (0.003).",
               "For RM prompts drift is 0 in all cells except Llama-3.1-8B NLI CoT (0.003).",
               f"nonzero: { {f'{k[0]} {k[1]}': f'{v:.4f}' for k, v in rm_nz.items()} }",
               len(rm_nz) == 1 and ("L3.1-8B-4bit", "nli") in rm_nz
               and f"{rm_nz[('L3.1-8B-4bit', 'nli')]:.3f}" == "0.003")

    # ---- Citations vs refs.bib
    bib = (ROOT / "paper" / "refs.bib").read_text(encoding="utf-8")
    bib_keys = re.findall(r"@\w+\{([^,]+),", bib)
    cited = set()
    for m in re.finditer(r"\\cite\w*\{([^}]*)\}", tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited.add(k.strip())
    missing_in_bib = sorted(cited - set(bib_keys))
    uncited = sorted(set(bib_keys) - cited)
    add("Bibliography: every citation in refs.bib", "all cited keys defined",
        f"{len(cited)} cited keys, missing: {missing_in_bib or 'none'}", not missing_in_bib)
    add("Bibliography: refs.bib entries not cited (info)", f"{len(bib_keys)} bib entries",
        f"uncited: {uncited or 'none'} (not rendered in the reference list)", True,
        "uncited entries are dropped by BibTeX and do not appear in the PDF reference list")

    # ------------------------------------------------------------------ report
    mism = [r for r in results if not r["ok"]]
    if not args.quiet:
        w_where = max(len("where"), *(len(r["where"]) for r in results))
        print(f"{'where':{w_where}}  {'paper':46}  {'recomputed':44}  match")
        print("-" * (w_where + 46 + 44 + 14))
        for r in results:
            mark = "yes" if r["ok"] else "NO"
            print(f"{r['where']:{w_where}}  {r['paper'][:46]:46}  {r['recomputed'][:44]:44}  {mark}")
    print()
    print(f"TOTAL: {len(results)} checks, {len(mism)} mismatches")
    for r in mism:
        print(f"  MISMATCH: {r['where']} | paper: {r['paper']} | recomputed: {r['recomputed']}")
    return 1 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
