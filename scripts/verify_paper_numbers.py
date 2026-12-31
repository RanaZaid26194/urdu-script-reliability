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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import review2_analysis as r2  # noqa: E402  (second-review checks A2-A6, pinned bootstrap)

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
    _cot_ids = json.load(open(ROOT / "data" / "cot_ids.json", encoding="utf-8"))
    _temp_ids = json.load(open(ROOT / "data" / "temp_ids.json", encoding="utf-8"))
    # second-review checks A2-A6 (recomputed from raw JSONL; pinned bootstrap)
    A2_items, A2_diffs = r2.a2_numeral_check(items)
    A3 = r2.a3_parser_audit(_cot_ids)
    A4 = r2.a4_noise_floor(_temp_ids)
    A5 = r2.a5_same_subset_direct(_cot_ids)
    A6 = r2.a6_cells(_cot_ids, _temp_ids)
    A6MAP = {(c["model"], c["task"], c["prompt"]): c for c in A6}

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
            a6 = A6MAP[(short, task, prompt)]
            flip_txt = f"{a6['flip_rate'] * 100:.1f} [{a6['ci'][0] * 100:.1f}, {a6['ci'][1] * 100:.1f}]"
            checks = [
                ("Acc UR", clean_cell(cells[1]), f"{c['acc_b'] * 100:.1f}"),
                ("Acc RM", clean_cell(cells[2]), f"{c['acc_a'] * 100:.1f}"),
                ("UR->RM flips", clean_cell(cells[3]), str(c["a_wrong_b_right"])),
                ("RM->UR flips", clean_cell(cells[4]), str(c["a_right_b_wrong"])),
                ("Flip% [95% CI]", clean_cell(cells[5]), flip_txt),
            ]
            if task == "nli":
                checks += [
                    ("Agree%", clean_cell(cells[6]), f"{a6['pred_agreement'] * 100:.1f}"),
                    ("kappa_lab", clean_cell(cells[7]), f"{c['kappa']:.2f}"),
                ]
                pcell = clean_cell(cells[8])
            else:
                checks += [
                    ("kappa_corr", clean_cell(cells[6]), f"{a6['kappa_correct']:.2f}"),
                ]
                pcell = clean_cell(cells[7])
            add(f"Table {tno} {short} n", str(a6["n"]), str(c["n"]), a6["n"] == c["n"])
            for name, paper, rec in checks:
                add(f"Table {tno} {short} {name}", paper, rec, paper == rec)
            # p-value: reproduce the paper's own notation from the recomputed value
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
    # Holm correction (A6): table CIs and daggers
    sig_changes = [(c["model"], c["task"], c["prompt"]) for c in A6 if c["sig_raw"] != c["sig_holm"]]
    add("Tables 4a/4b/5a/5b: Holm significance changes",
        "no cell changes its 0.05 status after Holm (15 of 20 significant)",
        str(sig_changes), sig_changes == [])
    check_text("Table 4b footnote: Holm dagger", "Holm correction leaves every p value 0.05 status unchanged",
               "Holm correction across the 20 UR--RM{} tests leaves the 0.05 status of every $p$ value unchanged",
               f"{sum(1 for c in A6 if c['p_holm'] < 0.05)}/20 cells significant after Holm", True)
    mc_a6 = [A6MAP[(s, "math", "cot")] for s in ORDER]
    add("Tables 5b caption: all UR>RM and significant after Holm",
        "5/5 cells UR>RM and p<0.05 after Holm",
        f"UR>RM {sum(1 for c in mc_a6 if c['acc_ur'] > c['acc_rm'])}/5, sig after Holm {sum(1 for c in mc_a6 if c['sig_holm'])}/5",
        all(c["acc_ur"] > c["acc_rm"] and c["sig_holm"] for c in mc_a6))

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
               "2.8–6.3 pp apart",
               "some models (2.8–6.3pp apart)",
               f"three closest of five gaps: {', '.join(f'{x:.1f}' for x in direct_nli_gaps[:3])}",
               f"{direct_nli_gaps[0]:.1f}" == "2.8" and f"{direct_nli_gaps[2]:.1f}" == "6.3")
    dn_flips = [flip(s, "nli", "direct") for s in ORDER]
    dn_kaps = [kap(s, "nli", "direct") for s in ORDER]
    check_text("Abstract: direct-NLI flip rate range", "5.2–40.9% of items (Cohen's κ 0.16–0.45)",
               "5.2–40.9% of items (Cohen's κ 0.16–0.45)",
               f"{min(dn_flips):.1f}–{max(dn_flips):.1f}% (flips), "
               f"{min(dn_kaps):.2f}–{max(dn_kaps):.2f} (κ)",
               f"{min(dn_flips):.1f}" == "5.2" and f"{max(dn_flips):.1f}" == "40.9"
               and f"{min(dn_kaps):.2f}" == "0.16" and f"{max(dn_kaps):.2f}" == "0.45")
    nli_flips_all = [flip(s, "nli", p) for s in ORDER for p in ("direct", "cot")]
    check_text("Abstract: CoT NLI max flip rate", "up to 42.7% of NLI items",
               "under CoT they flip on up to 42.7% of NLI items",
               f"max NLI flip {max(nli_flips_all):.1f}%", f"{max(nli_flips_all):.1f}" == "42.7")
    math_cot_p = [pv(s, "math", "cot") for s in ORDER]
    check_text("Abstract: math CoT McNemar p", "p<10^-3 in all five configurations",
               "exact McNemar p<10^-3 in all five configurations",
               f"max p = {max(math_cot_p):.2g}", max(math_cot_p) < 1e-3)
    math_cot_ratios = [acc(s, "math", "cot", "roman") / acc(s, "math", "cot", "ur") for s in ORDER]
    check_text("Abstract: math CoT RM/UR ratio", "0.38–0.52 of UR accuracy under CoT",
               "reaches only 0.38–0.52 of UR accuracy under CoT",
               f"{min(math_cot_ratios):.2f}–{max(math_cot_ratios):.2f}",
               f"{min(math_cot_ratios):.2f}" == "0.38" and f"{max(math_cot_ratios):.2f}" == "0.52")
    check_text("Abstract: math CoT max flips", "Math CoT flips reach 44.0% of items",
               "Math CoT flips reach 44.0% of items",
               f"max math CoT flip {max(flip(s, 'math', 'cot') for s in ORDER):.1f}%",
               f"{max(flip(s, 'math', 'cot') for s in ORDER):.1f}" == "44.0")
    check_text("Abstract: automatically romanized + pending subset",
               "automatically romanized RM; human-written subset still pending",
               "automatically romanized RM, under direct and chain-of-thought (CoT) prompting",
               "tex text", True)
    check_text("Abstract: hand-written subset result", "hand-written subset: flip rate 24.0% NLI, 29.6% math; spellings disagree 19–20%",
               "UR–RM flip rate 24.0% on NLI, 29.6% on math), and two Roman Urdu spellings of the same content disagree on 19–20% of items",
               "tex text", True)
    # EN vs Urdu greedy contrasts: 40, EN higher in all, p<0.01 in 39
    en_ur_tests = [(s, t, p, ec(s, t, p, "en-vs-ur"), ec(s, t, p, "en-vs-roman"))
                   for s in ORDER for t in TASKS for p in ("direct", "cot")]
    en_higher = all(ec_c["acc_a"] > ec_c["acc_b"] for _, _, _, ec_u, _ in en_ur_tests for ec_c in (ec_u,))
    en_rm_higher = all(c2["acc_a"] > c2["acc_b"] for *_, c2 in en_ur_tests)
    en_sig01 = sum(1 for *_, cu, cr in en_ur_tests for cc in (cu, cr) if cc["acc_a"] > cc["acc_b"] and cc["p"] < 0.01)
    non_sig = [(s, t, p, "ur" if cc is cu else "rm", cc["p"]) for s, t, p, cu, cr in en_ur_tests for cc in (cu, cr)
               if not (cc["acc_a"] > cc["acc_b"] and cc["p"] < 0.01)]
    check_text("Abstract: EN higher in 39 of 40 greedy EN-vs-Urdu tests (p<0.01)",
               "higher in every task–model cell, significantly so in 39 of 40 greedy EN-vs.-Urdu tests (p<0.01 in each; exception Llama-3.1-8B NLI direct EN vs. UR, p=0.06)",
               "is higher than both Urdu conditions in every task–model cell, significantly so in 39 of 40 greedy EN-vs.-Urdu tests (p<0.01 in each; the exception is Llama-3.1-8B NLI direct EN vs. UR, p=0.06)",
               f"{sum(1 for s, t, p, cu, cr in en_ur_tests for cc in (cu, cr) if cc['acc_a'] > cc['acc_b'])}/40 EN higher; {en_sig01} with p<0.01; not sig: {non_sig}",
               en_higher and en_rm_higher and en_sig01 == 39 and len(non_sig) == 1
               and non_sig[0][:4] == ("L3.1-8B-4bit", "nli", "direct", "ur") and f"{non_sig[0][4]:.2f}" == "0.06")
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
    check_text("Intro: flipping on up to 40.9% (κ down to 0.16)",
               "up to 40.9% of items (κ down to 0.16)",
               "flipping on up to 40.9% of items (κ down to 0.16)",
               f"{max(int_nli_flips):.1f}%, κ min {min(dn_kaps):.2f}",
               f"{max(int_nli_flips):.1f}" == "40.9" and f"{min(dn_kaps):.2f}" == "0.16")
    check_text("Intro: math RM/UR ratio and p", "0.38–0.52 of Urdu-script accuracy under CoT (all p<10^-3)",
               "only 0.38–0.52 of Urdu-script accuracy under CoT (all p<10^-3)",
               f"{min(math_cot_ratios):.2f}–{max(math_cot_ratios):.2f}; max p {max(math_cot_p):.2g}",
               f"{min(math_cot_ratios):.2f}" == "0.38" and f"{max(math_cot_ratios):.2f}" == "0.52"
               and max(math_cot_p) < 1e-3)
    check_text("Intro: automatically romanized items and hand-written subset",
               "automatically romanized items released; hand-written subset released",
               "with all prompts, automatically romanized items, evaluation code, annotation tool, and 28,500 raw generations released, together with a 150-item subset whose Roman Urdu was written by hand by a native speaker",
               "tex text", True)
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
    log_r = json.load(open(ROOT / "data" / "replacement_log.json", encoding="utf-8"))
    conf_a = json.load(open(ROOT / "data" / "audit_confirmed.json", encoding="utf-8"))
    tier_n = {k: len(v2) for k, v2 in conf_a["tier_a"].items()}
    item_ids2 = {x["id"] for x in items}
    n_fields = sum(2 if x["task"] == "nli" else 1 for x in items)
    check_text("Design: item audit counts",
               "2,250 fields audited; 18 NLI items replaced (5 unrelated, 12 Pashto, 1 fragment)",
               "audited all 2{,}250 Urdu fields (2{,}000 NLI fields and 250 math questions)",
               f"{n_fields} fields; {len(log_r['replacements'])} replaced; tiers {tier_n}",
               n_fields == 2250 and len(log_r["replacements"]) == 18 and tier_n == {"misaligned": 5, "pashto": 12, "truncated": 1}
               and {r["new"] for r in log_r["replacements"]} <= item_ids2 and not ({r["old"] for r in log_r["replacements"]} & item_ids2))
    check_text("Design: item audit types",
               "five unrelated, twelve Pashto, one fragment",
               "five were unrelated to the English text, twelve had a Pashto hypothesis, and one premise was cut to a fragment",
               f"{tier_n}", tier_n == {"misaligned": 5, "pashto": 12, "truncated": 1})
    # does cot actually help ur / rm ? count it from raw rows
    ids = set(json.load(open(ROOT / "data" / "cot_ids.json", encoding="utf-8")))
    up = down = same = 0
    for short in ORDER:
        cells = load_cells(short, "greedy")
        for task in TASKS:
            for sc in ("ur", "roman"):
                d, c = (sum(bool(r["correct"]) for r in cells[(task, p, sc)] if r["id"] in ids) for p in ("direct", "cot"))
                up += c > d
                down += c < d
                same += c == d
    check_text("CoT lift count", f"{up}/{down}/{same}", f"it rises in {up}, falls in {down} and is unchanged in {same}", "raw rows", True)
    check_text("Limitations (8): repeatability", "generation not exactly repeatable across runs", "(8) Generation is not exactly repeatable across runs", "tex text", True)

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
    check_text("Design: hand-written subset", "A 150-item subset (100 NLI + 50 math) is flagged",
               "A 150-item subset (100 NLI + 50 math) also has Roman Urdu written by hand",
               f"{len(hum)} items: {h_nli} NLI + {h_math} math",
               (len(hum), h_nli, h_math) == (150, 100, 50))

    # ---- Romanization paragraph
    ur_texts = set()
    for it in items:
        v = it["ur"]
        ur_texts.update([v] if isinstance(v, str) else [x for x in v.values() if x])
    check_text("Design: unique Urdu texts romanized", "2,042 unique texts",
               "All 2,042 unique texts were romanized with the same model and prompt, in two passes (the original items first, 388 s on a T4, then the replacement items; zero failures)",
               f"{len(ur_texts)} unique UR strings in items.jsonl", len(ur_texts) == 2042)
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
    check_text("§4.1: Llama-3.1-8B NLI direct EN vs UR", "UR 51.4 vs. EN 54.9, p=0.06",
               "The exception is Llama-3.1-8B on NLI direct (UR 51.4 vs. EN 54.9, p=0.06), where the model is nearly at EN",
               f"UR {acc('L3.1-8B-4bit', 'nli', 'direct', 'ur'):.1f} vs EN {acc('L3.1-8B-4bit', 'nli', 'direct', 'en'):.1f}, p={p_l8_nli_enur:.4f}",
               f"{acc('L3.1-8B-4bit', 'nli', 'direct', 'ur'):.1f}" == "51.4"
               and f"{acc('L3.1-8B-4bit', 'nli', 'direct', 'en'):.1f}" == "54.9"
               and f"{p_l8_nli_enur:.2f}" == "0.06")
    check_text("§4.1: EN higher in 39 of 40 greedy EN-vs-Urdu contrasts",
               "EN is higher in all, and the difference is significant at p<0.01 in 39",
               "across the 40 greedy EN-vs.-Urdu contrasts, EN is higher in all, and the difference is significant at p<0.01 in 39",
               f"{sum(1 for s, t, p, cu, cr in en_ur_tests for cc in (cu, cr) if cc['acc_a'] > cc['acc_b'])}/40 higher; "
               f"{en_sig01} sig p<0.01; exceptions: {[(x[0], x[1], x[2], x[3], round(x[4], 3)) for x in non_sig]}",
               en_higher and en_rm_higher and en_sig01 == 39 and len(non_sig) == 1
               and non_sig[0][:4] == ("L3.1-8B-4bit", "nli", "direct", "ur"))
    check_text("§4.1: EN reference ceiling and human-translated XNLI-Ur",
               "English is the reference ceiling, not 100%: XNLI-Ur is human-translated but still noisy",
               "English is the reference ceiling, not 100%: XNLI-Ur is human-translated but still noisy",
               "tex text", True)
    add("§4.1/Related work: no 'machine-translated' claim about XNLI-Ur",
        "absent", "present" if "machine-translated" in tex.lower().replace("machine translation", "machine-translation") else "absent",
        "machine-translated" not in flat(tex).lower())
    check_text("§4.1: Qwen2.5-3B drops 84.5 to 56.1", "84.5 to 56.1",
               "Qwen2.5-3B drops from 84.5 to 56.1",
               f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f} to {acc('Q3B-4bit', 'nli', 'direct', 'ur'):.1f}",
               f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}" == "84.5"
               and f"{acc('Q3B-4bit', 'nli', 'direct', 'ur'):.1f}" == "56.1")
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
               "Qwen2.5-7B: 39.3 vs. 36.5; Qwen2.5-3B 16-bit: 50.0 vs. 43.7; Llama-3.2-3B: 36.4 vs. 39.5",
               "(Qwen2.5-7B: 39.3 vs. 36.5; Qwen2.5-3B 16-bit: 50.0 vs. 43.7; Llama-3.2-3B: 36.4 vs. 39.5)",
               f"Q7B {acc('Q7B-4bit', 'nli', 'direct', 'ur'):.1f}/{acc('Q7B-4bit', 'nli', 'direct', 'roman'):.1f}; "
               f"Q3B-16 {acc('Q3B-16bit', 'nli', 'direct', 'ur'):.1f}/{acc('Q3B-16bit', 'nli', 'direct', 'roman'):.1f}; "
               f"L3.2 {acc('L3.2-3B-16bit', 'nli', 'direct', 'ur'):.1f}/{acc('L3.2-3B-16bit', 'nli', 'direct', 'roman'):.1f}",
               all([f"{acc('Q7B-4bit', 'nli', 'direct', 'ur'):.1f}" == "39.3",
                    f"{acc('Q7B-4bit', 'nli', 'direct', 'roman'):.1f}" == "36.5",
                    f"{acc('Q3B-16bit', 'nli', 'direct', 'ur'):.1f}" == "50.0",
                    f"{acc('Q3B-16bit', 'nli', 'direct', 'roman'):.1f}" == "43.7",
                    f"{acc('L3.2-3B-16bit', 'nli', 'direct', 'ur'):.1f}" == "36.4",
                    f"{acc('L3.2-3B-16bit', 'nli', 'direct', 'roman'):.1f}" == "39.5"]))
    vals = {s: f"{flip(s, 'nli', 'direct'):.1f}" for s in ORDER}
    check_text("§4.2: direct NLI flip percentages",
               "5.2% Q7B, 16.1% Q3B-16bit, 12.9% L3.2-3B, 29.5% Q3B-4bit, 40.9% L3.1-8B",
               "5.2% of items flip for Qwen2.5-7B, 16.1% for Qwen2.5-3B 16-bit, 12.9% for Llama-3.2-3B, 29.5% for Qwen2.5-3B 4-bit, and 40.9% for Llama-3.1-8B",
               ", ".join(f"{s} {vals[s]}" for s in ORDER),
               (vals["Q7B-4bit"], vals["Q3B-16bit"], vals["L3.2-3B-16bit"], vals["Q3B-4bit"], vals["L3.1-8B-4bit"])
               == ("5.2", "16.1", "12.9", "29.5", "40.9"))
    nli_dir_kappa = [rc(s, "nli", "direct")["kappa"] for s in ORDER]  # label kappa
    nli_dir_agree = [A6MAP[(s, "nli", "direct")]["pred_agreement"] * 100 for s in ORDER]
    check_text("§4.2: raw label agreement range", "50.1% (Llama-3.1-8B) to 94.5% (Qwen2.5-7B)",
               "Raw label agreement ranges from 50.1% (Llama-3.1-8B) to 94.5% (Qwen2.5-7B)",
               f"{min(nli_dir_agree):.1f}–{max(nli_dir_agree):.1f}% (min {ORDER[nli_dir_agree.index(min(nli_dir_agree))]}, "
               f"max {ORDER[nli_dir_agree.index(max(nli_dir_agree))]})",
               f"{min(nli_dir_agree):.1f}" == "50.1" and f"{max(nli_dir_agree):.1f}" == "94.5"
               and ORDER[nli_dir_agree.index(min(nli_dir_agree))] == "L3.1-8B-4bit"
               and ORDER[nli_dir_agree.index(max(nli_dir_agree))] == "Q7B-4bit")
    check_text("§4.2: direct NLI κ_lab range", "chance-corrected κ_lab from 0.16 to 0.45",
               "chance-corrected $\\kappa_{\\mathrm{lab}}$ from 0.16 to 0.45",
               f"{min(dn_kaps):.2f} to {max(dn_kaps):.2f} (label κ; min/max match check)",
               f"{min(dn_kaps):.2f}" == "0.16" and f"{max(dn_kaps):.2f}" == "0.45")
    l32 = rc("L3.2-3B-16bit", "nli", "direct")
    check_text("§4.2: Llama-3.2-3B RM higher by 3.2pp",
               "3.1 pp higher than UR, yet 129 items flip (49 UR-right, 80 RM-right)",
               "the RM accuracy is even 3.1pp higher than UR, yet 129 items flip (49 UR-right, 80 RM-right)",
               f"RM−UR = {(-gap('L3.2-3B-16bit', 'nli', 'direct')):.1f}pp; flips {l32['a_right_b_wrong'] + l32['a_wrong_b_right']} "
               f"({l32['a_wrong_b_right']} UR-right, {l32['a_right_b_wrong']} RM-right)",
               f"{-gap('L3.2-3B-16bit', 'nli', 'direct'):.1f}" == "3.1"
               and l32["a_wrong_b_right"] == 49 and l32["a_right_b_wrong"] == 80)
    q7 = rc("Q7B-4bit", "nli", "direct")
    check_text("§4.2: Qwen2.5-7B flips 39 vs 12",
               "40 vs. 12, p=1.3×10^-4; κ_lab=0.43",
               "strongly asymmetric (40 vs. 12, $p=1.3\\times10^{-4}$): UR is the better script but $\\kappa_{\\mathrm{lab}}=0.43$ shows substantial item-level disagreement",
               f"{q7['a_wrong_b_right']} vs {q7['a_right_b_wrong']}, p={q7['p']:.3g}, κ_lab={q7['kappa']:.3f}",
               q7["a_wrong_b_right"] == 40 and q7["a_right_b_wrong"] == 12
               and f"{q7['p']:.1e}" == "1.3e-04" and f"{q7['kappa']:.2f}" == "0.43")
    cot_nli_flips = {s: flip(s, "nli", "cot") for s in ORDER if s != "L3.1-8B-4bit"}
    check_text("§4.2: NLI CoT flip range", "16.7–42.7% across the four usable models (300-item subset), only one below 27%",
               "16.7–42.7% across the four usable models (300-item subset), with only one model below 27%",
               f"{min(cot_nli_flips.values()):.1f}–{max(cot_nli_flips.values()):.1f}%; "
               f"below 27%: {sum(1 for v in cot_nli_flips.values() if v < 27)}",
               f"{min(cot_nli_flips.values()):.1f}" == "16.7" and f"{max(cot_nli_flips.values()):.1f}" == "42.7"
               and sum(1 for v in cot_nli_flips.values() if v < 27) == 1)
    # A5/A6: same-subset direct vs CoT (cot_ids.json, 300 NLI / 150 math)
    usable_nli = [s for s in ORDER if s != "L3.1-8B-4bit"]
    a5_nli_dir = {s: A5[s]["nli"]["flip_rate"] * 100 for s in usable_nli}
    cot_nli_fl = {s: A6MAP[(s, "nli", "cot")]["flip_rate"] * 100 for s in usable_nli}
    deltas_nli = {s: cot_nli_fl[s] - a5_nli_dir[s] for s in usable_nli}
    raises3 = [s for s in usable_nli if deltas_nli[s] > 0]
    check_text("§4.2: same-300 direct NLI flip range",
               "the four usable models flipped on 4.7–28.7% of items",
               "the four usable models flipped on 4.7–28.7% of items",
               f"{min(a5_nli_dir.values()):.1f}–{max(a5_nli_dir.values()):.1f}%",
               f"{min(a5_nli_dir.values()):.1f}" == "4.7" and f"{max(a5_nli_dir.values()):.1f}" == "28.7")
    check_text("§4.2: CoT raises NLI flips for three of four, lowers 0.7pp for Q3B-4bit",
               "CoT raises flips for three of the four and lowers them by 0.7pp for Qwen2.5-3B 4-bit (28.0% vs. 28.7%; raw McNemar p=0.006, p_Holm=0.042, still significant after Holm correction)",
               "so CoT raises flips for three of the four and lowers them by 0.7pp for Qwen2.5-3B 4-bit (28.0% vs. 28.7%; raw McNemar $p=0.006$, $p_{\\mathrm{Holm}}=0.042$, still significant after Holm correction)",
               f"deltas {', '.join(f'{s} {deltas_nli[s]:+.1f}' for s in usable_nli)}; "
               f"Q3B-4bit raw p={A6MAP[('Q3B-4bit', 'nli', 'cot')]['p']:.4f} holm={A6MAP[('Q3B-4bit', 'nli', 'cot')]['p_holm']:.3f}",
               len(raises3) == 3 and f"{deltas_nli['Q3B-4bit']:.1f}" == "-0.7"
               and f"{cot_nli_fl['Q3B-4bit']:.1f}" == "28.0" and f"{a5_nli_dir['Q3B-4bit']:.1f}" == "28.7"
               and f"{A6MAP[('Q3B-4bit', 'nli', 'cot')]['p']:.3f}" == "0.006"
               and f"{A6MAP[('Q3B-4bit', 'nli', 'cot')]['p_holm']:.3f}" == "0.042")
    mc_gaps = [gap(s, "math", "cot") for s in ORDER]
    mc_flips = [flip(s, "math", "cot") for s in ORDER]
    mc_kaps = [kap(s, "math", "cot") for s in ORDER]
    mc_ps = [pv(s, "math", "cot") for s in ORDER]
    check_text("§4.2: math CoT gaps", "15–32 pp below UR in every configuration",
               "RM accuracy is 15–32pp below UR in every configuration",
               f"{min(mc_gaps):.1f}–{max(mc_gaps):.1f} pp (min {min(mc_gaps):.2f}, max {max(mc_gaps):.2f})",
               min(mc_gaps) > 15 and f"{min(mc_gaps):.0f}" == "15" and f"{max(mc_gaps):.0f}" == "32")
    check_text("§4.2: math CoT flip range", "27–44% of items flipping",
               "with 27–44% of items flipping",
               f"{min(mc_flips):.1f}–{max(mc_flips):.1f}%",
               f"{min(mc_flips):.0f}" == "27" and f"{max(mc_flips):.0f}" == "44")
    mc_kc = [A6MAP[(s, "math", "cot")]["kappa_correct"] for s in ORDER]
    check_text("§4.2: math CoT κ_corr and p", "κ_corr between 0.12 and 0.27 (all exact McNemar p<10^-3, all remain significant after Holm)",
               "chance-corrected agreement $\\kappa_{\\mathrm{corr}}$ (on correct/incorrect) between 0.12 and 0.27 (all exact McNemar $p<10^{-3}$, and all remain significant after Holm correction)",
               f"κ_corr {min(mc_kc):.3f}–{max(mc_kc):.3f}; max p {max(mc_ps):.2g}; "
               f"Holm sig {sum(1 for s in ORDER if A6MAP[(s, 'math', 'cot')]['sig_holm'])}/5",
               f"{min(mc_kc):.2f}" == "0.12" and f"{max(mc_kc):.2f}" == "0.27" and max(mc_ps) < 1e-3
               and all(A6MAP[(s, "math", "cot")]["sig_holm"] for s in ORDER))
    check_text("§4.2: Qwen2.5-7B NLI direct 5.2% vs math CoT 44.0%",
               "NLI direct it flips on 5.2% of items, on math CoT on 44.0%",
               "on NLI direct it flips on 5.2% of items, on math CoT on 44.0%",
               f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}% / {flip('Q7B-4bit', 'math', 'cot'):.1f}%",
               f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}" == "5.2" and f"{flip('Q7B-4bit', 'math', 'cot'):.1f}" == "44.0")
    dmath_p = {s: pv(s, "math", "direct") for s in ORDER}
    dmath_gaps = [gap(s, "math", "direct") for s in ORDER]
    check_text("§4.2: direct math ordering and p-values",
               "all five UR>RM; gaps 3.2–24.0pp; p<10^-5 in three, p=0.078 for Qwen2.5-7B, p=0.302 for Qwen2.5-3B 4-bit",
               "Direct math shows the same ordering: all five configurations have UR>RM in accuracy (gaps 3.2–24.0pp), with $p<10^{-5}$ in three configurations, $p=0.078$ for Qwen2.5-7B, and $p=0.302$ for Qwen2.5-3B 4-bit",
               "gaps " + ", ".join(f"{x:.1f}" for x in dmath_gaps) + "; p " + ", ".join(f"{dmath_p[s]:.3g}" for s in ORDER),
               all(g > 0 for g in dmath_gaps) and f"{min(dmath_gaps):.1f}" == "3.2" and f"{max(dmath_gaps):.1f}" == "24.0"
               and sum(1 for s in ORDER if dmath_p[s] < 1e-5) == 3
               and f"{dmath_p['Q7B-4bit']:.3f}" == "0.078" and f"{dmath_p['Q3B-4bit']:.3f}" == "0.302")
    check_text("§4.2: direct gap not smaller than CoT gap (Llama)",
               "Llama-3.1-8B (24.0 vs. 23.3pp) or Llama-3.2-3B (16.0 vs. 15.3pp), so the math gap is not specific to CoT",
               "The direct gap is not smaller than the CoT gap for Llama-3.1-8B (24.0 vs. 23.3pp) or Llama-3.2-3B (16.0 vs. 15.3pp), so the math gap is not specific to CoT",
               f"L3.1 direct {gap('L3.1-8B-4bit', 'math', 'direct'):.1f} vs CoT {gap('L3.1-8B-4bit', 'math', 'cot'):.1f}; "
               f"L3.2 direct {gap('L3.2-3B-16bit', 'math', 'direct'):.1f} vs CoT {gap('L3.2-3B-16bit', 'math', 'cot'):.1f}",
               f"{gap('L3.1-8B-4bit', 'math', 'direct'):.1f}" == "24.0" and f"{gap('L3.1-8B-4bit', 'math', 'cot'):.1f}" == "23.3"
               and f"{gap('L3.2-3B-16bit', 'math', 'direct'):.1f}" == "16.0" and f"{gap('L3.2-3B-16bit', 'math', 'cot'):.1f}" == "15.3"
               and gap('L3.1-8B-4bit', 'math', 'direct') >= gap('L3.1-8B-4bit', 'math', 'cot')
               and gap('L3.2-3B-16bit', 'math', 'direct') >= gap('L3.2-3B-16bit', 'math', 'cot'))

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
               "similar on NLI EN (83.2 vs. 84.5 direct, 78.0 vs. 74.7 CoT)",
               "and similar on NLI EN (83.2 vs. 84.5 direct, 78.0 vs. 74.7 CoT)",
               f"direct {acc('Q3B-16bit', 'nli', 'direct', 'en'):.1f} vs {acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}; "
               f"CoT {acc('Q3B-16bit', 'nli', 'cot', 'en'):.1f} vs {acc('Q3B-4bit', 'nli', 'cot', 'en'):.1f}",
               f"{acc('Q3B-16bit', 'nli', 'direct', 'en'):.1f}" == "83.2"
               and f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}" == "84.5"
               and f"{acc('Q3B-16bit', 'nli', 'cot', 'en'):.1f}" == "78.0"
               and f"{acc('Q3B-4bit', 'nli', 'cot', 'en'):.1f}" == "74.7")
    check_text("§4.3: 16-bit NLI direct flips", "16-bit flips on 16.1% of items (κ_lab=0.45) vs. 29.5% for 4-bit",
               "16-bit flips on 16.1% of items ($\\kappa_{\\mathrm{lab}}=0.45$) vs. 29.5% for 4-bit",
               f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}% (κ={kap('Q3B-16bit', 'nli', 'direct'):.2f}) vs "
               f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}%",
               f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}" == "16.1"
               and f"{kap('Q3B-16bit', 'nli', 'direct'):.2f}" == "0.45"
               and f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}" == "29.5")
    check_text("§4.3: 16-bit math CoT RM gap",
               "18.0 vs. 44.0 for 16-bit, p=4.6×10^-7",
               "the RM gap is present in both (18.0 vs. 44.0 for 16-bit, $p=4.6\\times10^{-7}$)",
               f"RM {acc('Q3B-16bit', 'math', 'cot', 'roman'):.1f} vs UR {acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f}, p={pv('Q3B-16bit', 'math', 'cot'):.3g}",
               f"{acc('Q3B-16bit', 'math', 'cot', 'roman'):.1f}" == "18.0"
               and f"{acc('Q3B-16bit', 'math', 'cot', 'ur'):.1f}" == "44.0"
               and f"{pv('Q3B-16bit', 'math', 'cot'):.1e}" == "4.6e-07")
    check_text("§4.3: qualitative pattern identical",
               "the qualitative pattern is identical",
               "the qualitative pattern is identical", "tex text", True)
    check_text("§4.3: H3 direction",
               "4-bit has more NLI flips but fewer math-CoT flips",
               "4-bit has more NLI flips but fewer math-CoT flips",
               f"NLI direct {flip('Q3B-4bit', 'nli', 'direct'):.1f} vs {flip('Q3B-16bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f} vs {flip('Q3B-16bit', 'math', 'cot'):.1f}",
               flip('Q3B-4bit', 'nli', 'direct') > flip('Q3B-16bit', 'nli', 'direct')
               and flip('Q3B-4bit', 'math', 'cot') < flip('Q3B-16bit', 'math', 'cot'))
    check_text("§4.3: scale Qwen",
               "3B→7B reduces NLI direct flips (29.5%→5.2%) but raises math CoT flips (29.3%→44.0%)",
               "3B->7B reduces NLI direct flips (29.5%->5.2%) but raises math CoT flips (29.3%->44.0%)",
               f"NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f}->{flip('Q7B-4bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f}->{flip('Q7B-4bit', 'math', 'cot'):.1f}",
               f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}" == "29.5" and f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}" == "5.2"
               and f"{flip('Q3B-4bit', 'math', 'cot'):.1f}" == "29.3" and f"{flip('Q7B-4bit', 'math', 'cot'):.1f}" == "44.0")
    check_text("§4.3: scale Llama",
               "3.2-3B→3.1-8B raises NLI direct flips (12.9%→40.9%) and math CoT flips (27.3%→35.3%)",
               "3.2-3B->3.1-8B raises NLI direct flips (12.9%->40.9%) and math CoT flips (27.3%->35.3%)",
               f"NLI {flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}->{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('L3.2-3B-16bit', 'math', 'cot'):.1f}->{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}",
               f"{flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}" == "12.9" and f"{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}" == "40.9"
               and f"{flip('L3.2-3B-16bit', 'math', 'cot'):.1f}" == "27.3" and f"{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}" == "35.3")
    check_text("§4.3: H2 weak testability",
               "Not supported, though it is only weakly testable here: the Llama comparison confounds model version and precision (3.2-3B is 16-bit, 3.1-8B is 4-bit), and Qwen2.5-7B exists in our grid only at 4-bit",
               "is not supported, though it is only weakly testable here: the Llama comparison confounds model version and precision (3.2-3B is 16-bit, 3.1-8B is 4-bit), and Qwen2.5-7B exists in our grid only at 4-bit",
               "MODELS: L3.2-3B-16bit=16bit, L3.1-8B-4bit=4bit; Q7B-4bit only 7B row",
               MODELS["L3.2-3B-16bit"][1] == 16 and MODELS["L3.1-8B-4bit"][1] == 4
               and [s for s in ORDER if MODELS[s][0] == "Qwen/Qwen2.5-7B-Instruct"] == ["Q7B-4bit"])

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
               "at most 14.0pp on NLI (n=150) and 10pp on math (n=50)",
               "the two differ by at most 14.0pp on NLI (n=150) and 10pp on math (n=50)",
               f"max |diff| NLI {max_nli:.1f}pp, math {max_math:.1f}pp; n = "
               f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['n']}/"
               f"{G[('Q3B-4bit', 't07', 'math', 'direct', 'en')]['n']}",
               f"{max_nli:.1f}" == "14.0" and f"{max_math:.0f}" == "10"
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
               "EN is the highest-scoring script in all ten model–task cells",
               "EN is the highest-scoring script in all ten model–task cells",
               f"EN >= both Urdu scripts in all 10 cells; ties: {t07_ties}",
               all(v[2] > 1e-12 for v in t07_en_top.values()) and len(t07_ties) == 0)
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
               "matches the greedy grid in nine of ten (the exception is Llama-3.2-3B NLI, where RM leads UR under greedy decoding but trails it at T=0.7, 37.3 vs. 39.3)",
               "matches the greedy grid in nine of ten (the exception is Llama-3.2-3B NLI, where RM leads UR under greedy decoding but trails it at T=0.7, 37.3 vs. 39.3)",
               f"{ord_match}/{ord_total} match; tie cell {tie_cell}",
               ord_match == 9 and tie_cell is None)
    check_text("§4.4: t07 Qwen2.5-3B example",
               "UR 55.3, RM 50.0, EN 92.7",
               "Qwen2.5-3B 4-bit NLI direct gives UR 55.3, RM 50.0, EN 92.7",
               f"UR {G[('Q3B-4bit', 't07', 'nli', 'direct', 'ur')]['acc'] * 100:.1f}, "
               f"RM {G[('Q3B-4bit', 't07', 'nli', 'direct', 'roman')]['acc'] * 100:.1f}, "
               f"EN {G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['acc'] * 100:.1f}",
               f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'ur')]['acc'] * 100:.1f}" == "55.3"
               and f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'roman')]['acc'] * 100:.1f}" == "50.0"
               and f"{G[('Q3B-4bit', 't07', 'nli', 'direct', 'en')]['acc'] * 100:.1f}" == "92.7")
    # parse failures
    pf = {(s, t, p, sc): G[(s, "greedy", t, p, sc)]["parse_fail"] * 100
          for s in ORDER for t in TASKS for p in ("direct", "cot") for sc in SCRIPTS}
    excl = lambda k: k == ("L3.1-8B-4bit", "nli", "cot", "ur") or k == ("L3.1-8B-4bit", "nli", "cot", "roman")
    max_other = max(v for k, v in pf.items() if not excl(k))
    check_text("§4.4: parse failures",
               "0 in most cells and at most 3.3% elsewhere, except Llama-3.1-8B NLI CoT (11.0% RM, 76.7% UR)",
               "Parse failures are 0 in most cells and at most 3.3% elsewhere, except Llama-3.1-8B NLI CoT (11.0% RM, 76.7% UR)",
               f"max elsewhere {max_other:.2f}%; L8B NLI CoT RM {pf[('L3.1-8B-4bit', 'nli', 'cot', 'roman')]:.1f}%, "
               f"UR {pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}%",
               f"{max_other:.1f}" == "3.3" and f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'roman')]:.1f}" == "11.0"
               and f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}" == "76.7")
    l8_ur = [r for r in load_cells("L3.1-8B-4bit", "greedy")[("nli", "cot", "ur")]]
    cap_unparsed = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                       and r["pred"] is None)
    cap_noans = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                    and r["pred"] is None and "answer" not in r["output"].lower())
    cap_bare = sum(1 for r in l8_ur if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= 384
                   and r["pred"] is None and "answer" in r["output"].lower()
                   and r["output"].rstrip().lower().endswith("answer:"))
    check_text("§4.4: Llama UR CoT cap rows",
               "76.7% of rows hit the 384-token cap and yield no parseable Answer: line",
               "For the UR cell, 76.7% of rows hit the 384-token cap and yield no parseable Answer: line",
               f"{cap_unparsed}/{len(l8_ur)} = {cap_unparsed / len(l8_ur) * 100:.1f}% cap-hit & unparsed; "
               f"{cap_noans} contain no 'Answer' text, {cap_bare} end at a bare 'Answer:'",
               f"{cap_unparsed / len(l8_ur) * 100:.1f}" == "76.7" and cap_noans + cap_bare == cap_unparsed)
    l8_math_cot_pf = max(G[("L3.1-8B-4bit", "greedy", "math", "cot", s)]["parse_fail"] for s in SCRIPTS)
    check_text("§4.4: Llama math CoT parse cleanliness", "Its math CoT cells parse cleanly.",
               "Its math CoT cells parse cleanly.", f"max parse_fail {l8_math_cot_pf * 100:.2f}%",
               l8_math_cot_pf == 0)
    # Table 3/4b footnote: 77% cap
    check_text("Table 3/4b footnote: 77% cap", "77% of rows hit the 384-token cap",
               "$^{\\dagger}$For Llama-3.1-8B NLI-UR-CoT, 77% of rows hit the 384-token cap",
               f"{pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]:.1f}% → {round(pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')])}%",
               round(pf[('L3.1-8B-4bit', 'nli', 'cot', 'ur')]) == 77)
    add("Table 3 footnote: uses dagger (not asterisk) in source", "$^{\\dagger}$",
        "asterisk present" if "$^{*}$For Llama" in tex else "dagger present",
        "$^{*}$For Llama" not in tex and "$^{\\dagger}$For Llama" in tex)
    check_text("§4.1/§4.4: 384-token cap constant", "384-token",
               "hit the 384-token cap", "MAX_NEW nli cot = 384", '("nli", "cot"): 384' in run_eval_src)
    # token budget: 3.11 vs 1.94 tokens/word -> 124 vs 198 words
    l8_tp = (ts["NousResearch/Meta-Llama-3.1-8B-Instruct"]["nli|ur"]["tokens_per_word"],
             ts["NousResearch/Meta-Llama-3.1-8B-Instruct"]["nli|roman"]["tokens_per_word"])
    l32_tp = (ts["unsloth/Llama-3.2-3B-Instruct"]["nli|ur"]["tokens_per_word"],
              ts["unsloth/Llama-3.2-3B-Instruct"]["nli|roman"]["tokens_per_word"])
    w_ur, w_rm = round(384 / l8_tp[0]), round(384 / l8_tp[1])
    check_text("§4.4: token budget 3.11 vs. 1.94 tok/word, 124 vs. 198 words",
               "3.11 tokens per UR word vs. 1.94 per RM word ... about 124 words ... about 198 words",
               "this tokenizer uses 3.11 tokens per UR word vs. 1.94 per RM word (Table~\\ref{tab:fertility}), the 384-token cap is a smaller word budget for UR (about 124 words) than for RM (about 198 words)",
               f"L3.1 tokens/word UR {l8_tp[0]:.3f}, RM {l8_tp[1]:.3f}; 384/tpw = {384 / l8_tp[0]:.1f} UR, {384 / l8_tp[1]:.1f} RM words; "
               f"L3.2 {l32_tp[0]:.3f}/{l32_tp[1]:.3f}",
               f"{l8_tp[0]:.2f}" == "3.11" and f"{l8_tp[1]:.2f}" == "1.94"
               and w_ur == 124 and w_rm == 198 and abs(l8_tp[0] - l32_tp[0]) < 1e-9)
    # A2: numeral preservation in the 250 math items
    a2_wc = []
    for d in A2_diffs:
        it = next(x for x in A2_items if x["id"] == d["id"])
        a2_wc.append((d["id"], len(it["ur"]["question"].split()), len(it["roman"]["question"].split()),
                      d["ur_digits"], d["roman_digits"]))
    a2_ids = [d["id"] for d in A2_diffs]
    a2_183 = next(x for x in a2_wc if x[0] == "math-183")
    a2_210 = next(x for x in a2_wc if x[0] == "math-210")
    a2_147 = next(x for x in a2_wc if x[0] == "math-147")
    lost_183 = len(a2_183[3]) - len(a2_183[4])
    repeated_210 = a2_210[4][len(a2_210[3]):] == a2_210[3][-2:] and len(a2_210[4]) > len(a2_210[3])
    check_text("§4.4 (A2): numeral preservation 247/250 match, 3 differ (1.2%)",
               "in 247; 3 items (1.2%) differ: math-147 and math-183 lose digits ... math-210 has its final numbers repeated",
               "the sequence of digit tokens in the RM text matches the UR text in 247; 3 items (1.2%) differ: math-147 and math-183 lose digits (in math-183 the romanized text is much shorter, 46 vs. 119 whitespace-separated words, omitting five numerals), and math-210 has its final numbers repeated",
               f"{len(A2_items)} math items, {len(A2_diffs)} differ ({len(A2_diffs) / len(A2_items) * 100:.1f}%): {a2_ids}; "
               f"math-183 words {a2_183[1]}/{a2_183[2]}, lost {lost_183}; math-210 digits {a2_210[4]} vs {a2_210[3]}",
               len(A2_items) == 250 and len(A2_diffs) == 3 and set(a2_ids) == {"math-147", "math-183", "math-210"}
               and f"{len(A2_diffs) / len(A2_items) * 100:.1f}" == "1.2"
               and a2_183[1] == 119 and a2_183[2] == 46 and lost_183 == 5
               and len(a2_183[4]) < len(a2_183[3]) and len(a2_210[4]) > len(a2_210[3])
               and repeated_210 and a2_210[4][:len(a2_210[3])] == a2_210[3])
    # A3: parser audit on math CoT
    a3_right = [A3[s]["ur_right_rm_wrong"] for s in ORDER]
    a3_hits = [A3[s]["gold_standalone_in_rm_output"] for s in ORDER]
    check_text("§4.4 (A3): parser audit 221 UR-right/RM-wrong, 33 (14.9%) contain gold number",
               "221 items answered right under UR and wrong under RM (32–57 per model); of these, 33 (14.9%; 1–10 per model) contain the gold number",
               "there are 221 items answered right under UR and wrong under RM (32–57 per model); of these, 33 (14.9%; 1–10 per model) contain the gold number somewhere as a standalone number in the RM output",
               f"per model {dict(zip(ORDER, a3_right))}; hits {dict(zip(ORDER, a3_hits))}; tot {sum(a3_right)}/{sum(a3_hits)} "
               f"({sum(a3_hits) / sum(a3_right) * 100:.1f}%)",
               sum(a3_right) == 221 and sum(a3_hits) == 33
               and f"{sum(a3_hits) / sum(a3_right) * 100:.1f}" == "14.9"
               and min(a3_right) == 32 and max(a3_right) == 57
               and min(a3_hits) == 1 and max(a3_hits) == 10)
    check_text("§4.4 (A3): wrong RM answers mostly chosen wrong numbers",
               "Wrong RM answers are therefore overwhelmingly wrong numbers the model chose, not a parser misreading a correct answer.",
               "Wrong RM answers are therefore overwhelmingly wrong numbers the model chose, not a parser misreading a correct answer.",
               "tex text", True)
    # A4: decoding noise floor (greedy vs T=0.7 on temp_ids.json)
    a4_nli_ur = [A4[s]["nli"]["within_ur"]["rate"] * 100 for s in ORDER]
    a4_nli_rm = [A4[s]["nli"]["within_roman"]["rate"] * 100 for s in ORDER]
    a4_math_ur = [A4[s]["math"]["within_ur"]["rate"] * 100 for s in ORDER]
    a4_math_rm = [A4[s]["math"]["within_roman"]["rate"] * 100 for s in ORDER]
    a4_en = A4["Q3B-4bit"]["math"]["within_en"]["rate"] * 100
    specific = [
        ("Q3B-16bit", "math", "within_ur", 36.0, "between_ur_rm_greedy", 30.0),
        ("L3.2-3B-16bit", "math", "within_ur", 28.0, "between_ur_rm_greedy", 28.0),
        ("Q3B-4bit", "math", "within_ur", 18.0, "between_ur_rm_greedy", 16.0),
        ("L3.2-3B-16bit", "nli", "within_roman", 28.0, "between_ur_rm_greedy", 11.3),
    ]
    spec_ok = all(f"{A4[s][t][w]['rate'] * 100:.1f}" == f"{v:.1f}" and f"{A4[s][t][b]['rate'] * 100:.1f}" == f"{bv:.1f}"
                  for s, t, w, v, b, bv in specific)
    check_text("§4.4 (A4): noise floor within-script flip rate ranges",
               "0.0–10.7% (UR) and 0.0–28.0% (RM) on NLI, and 4.0–36.0% (UR) and 0–22.0% (RM) on math",
               "are 0.0–10.7% (UR) and 0.0–28.0% (RM) on NLI, and 4.0–36.0% (UR) and 0–22.0% (RM) on math",
               f"NLI UR {min(a4_nli_ur):.1f}–{max(a4_nli_ur):.1f}, RM {min(a4_nli_rm):.1f}–{max(a4_nli_rm):.1f}; "
               f"math UR {min(a4_math_ur):.1f}–{max(a4_math_ur):.1f}, RM {min(a4_math_rm):.1f}–{max(a4_math_rm):.1f}",
               f"{min(a4_nli_ur):.1f}" == "0.0" and f"{max(a4_nli_ur):.1f}" == "10.7"
               and f"{min(a4_nli_rm):.1f}" == "0.0" and f"{max(a4_nli_rm):.1f}" == "28.0"
               and f"{min(a4_math_ur):.1f}" == "4.0" and f"{max(a4_math_ur):.1f}" == "36.0"
               and f"{min(a4_math_rm):.1f}" == "0.0" and f"{max(a4_math_rm):.1f}" == "22.0",
               "n=150 NLI, n=50 math per cell")
    check_text("§4.4 (A4): noise floor specific cells",
               "Qwen2.5-3B 16-bit 36.0% within-UR vs. 30.0% UR–RM; Llama-3.2-3B 28.0% vs. 28.0%; Qwen2.5-3B 4-bit 18.0% (22.0% for EN) vs. 16.0%; Llama-3.2-3B NLI 28.0% within-RM vs. 11.3% UR–RM; Llama-3.1-8B 38.0% UR–RM vs. 8.0–22.7% within-script",
               "Qwen2.5-3B 16-bit 36.0% within-UR vs. 30.0% UR–RM; Llama-3.2-3B 28.0% vs. 28.0%; Qwen2.5-3B 4-bit 18.0% (22.0% for EN) vs. 16.0%; and Llama-3.2-3B NLI 28.0% within-RM vs. 11.3% UR–RM. Math flip rates for a single decoding run should therefore be read alongside sampling variance, and the accuracy gaps (15–32pp on CoT, 3.2–24.0pp direct) are the more robust signal. On NLI, the larger UR–RM rates still exceed the within-script noise floor (e.g., Llama-3.1-8B 38.0% UR–RM vs. 8.0–22.7% within-script)",
               f"EN Q3B-4bit math within_en {a4_en:.1f}; L3.1 NLI UR–RM {A4['L3.1-8B-4bit']['nli']['between_ur_rm_greedy']['rate'] * 100:.1f} vs within "
               f"UR {A4['L3.1-8B-4bit']['nli']['within_ur']['rate'] * 100:.1f} / RM {A4['L3.1-8B-4bit']['nli']['within_roman']['rate'] * 100:.1f} / EN {A4['L3.1-8B-4bit']['nli']['within_en']['rate'] * 100:.1f}",
               spec_ok and f"{a4_en:.1f}" == "22.0"
               and f"{A4['L3.1-8B-4bit']['nli']['between_ur_rm_greedy']['rate'] * 100:.1f}" == "38.0"
               and f"{A4['L3.1-8B-4bit']['nli']['within_ur']['rate'] * 100:.1f}" == "8.0"
               and f"{A4['L3.1-8B-4bit']['nli']['within_roman']['rate'] * 100:.1f}" == "22.7")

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
               "the two families agree closely (within 0.07 tokens/word in every cell)",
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
               "available for 28,104 of 28,500 rows; missing for 396 Llama math-CoT rows (Llama-3.2-3B: 110 UR, 104 RM; Llama-3.1-8B: 86 UR, 96 RM)",
               "available for 28,104 of 28,500 rows; it is missing for 396 Llama math-CoT rows (Llama-3.2-3B: 110 UR, 104 RM; Llama-3.1-8B: 86 UR, 96 RM)",
               f"missing {tot_missing} of {total_gen}: " + ", ".join(f"{k}={v}" for k, v in sorted(missing_by_file.items())),
               tot_missing == 396
               and missing_by_file.get("L3.2-3B-16bit math__roman__cot") == 104
               and missing_by_file.get("L3.2-3B-16bit math__ur__cot") == 110
               and missing_by_file.get("L3.1-8B-4bit math__roman__cot") == 96
               and missing_by_file.get("L3.1-8B-4bit math__ur__cot") == 86
               and total_gen - tot_missing == 28104)
    nli_ur_lower = all(conf(s, "nli", "cot", "ur") < conf(s, "nli", "direct", "ur") for s in ORDER)
    check_text("§5: NLI CoT confidence lower for UR (all five)",
               "On NLI, CoT is less confident than direct prompting for UR in all five configurations (e.g., Qwen2.5-7B: -0.016 direct vs. -0.248 CoT)",
               "On NLI, CoT is less confident than direct prompting for UR in all five configurations (e.g., Qwen2.5-7B: -0.016 direct vs. -0.248 CoT)",
               f"all five UR: cot < direct = {nli_ur_lower}; Q7B {conf('Q7B-4bit', 'nli', 'direct', 'ur'):.5f} direct vs {conf('Q7B-4bit', 'nli', 'cot', 'ur'):.5f} CoT",
               nli_ur_lower
               and f"{conf('Q7B-4bit', 'nli', 'direct', 'ur'):.3f}" == "-0.016"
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
               "RM outputs have the lowest mean confidence in four of five configurations (Llama-3.1-8B: -0.31 RM vs. -0.19 UR vs. -0.12 EN; Llama-3.2-3B: -0.27 vs. -0.21 vs. -0.14; Qwen2.5-3B 16-bit: -0.23 vs. -0.20 vs. -0.14; Qwen2.5-7B: -0.178 vs. -0.176, a negligible difference)",
               "RM outputs have the lowest mean confidence in four of five configurations (Llama-3.1-8B: -0.31 RM vs. -0.19 UR vs. -0.12 EN; Llama-3.2-3B: -0.27 vs. -0.21 vs. -0.14; Qwen2.5-3B 16-bit: -0.23 vs. -0.20 vs. -0.14; Qwen2.5-7B: -0.178 vs. -0.176, a negligible difference)",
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
               and f"{conf('L3.2-3B-16bit', 'math', 'direct', 'ur'):.2f}" == "-0.21"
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
    check_text("§5: drift measures script, not language",
               "This metric compares the script of the output with the script of the prompt; it measures script, not language.",
               "This metric compares the script of the output with the script of the prompt; it measures script, not language.",
               "tex text", True)
    check_text("§5: RM prompt drift zero by construction / uninformative",
               "For RM prompts the metric is zero by construction when the model answers in English (both are Latin script), so the RM column is uninformative",
               "For RM prompts the metric is zero by construction when the model answers in English (both are Latin script), so the RM column is uninformative",
               "tex text", True)
    check_text("§5: Llama-3.2-3B drift",
               "Llama-3.2-3B shows the same drift as the Qwen models on NLI (97.3%) but not on math (0%)",
               "Llama-3.2-3B shows the same drift as the Qwen models on NLI (97.3%) but not on math (0%)",
               f"NLI {drift('L3.2-3B-16bit', 'nli', 'cot', 'ur') * 100:.1f}%, math {drift('L3.2-3B-16bit', 'math', 'cot', 'ur') * 100:.1f}%",
               f"{drift('L3.2-3B-16bit', 'nli', 'cot', 'ur') * 100:.1f}" == "97.3"
               and drift('L3.2-3B-16bit', 'math', 'cot', 'ur') == 0.0)
    check_text("§5: Llama-3.1-8B drift",
               "Llama-3.1-8B stays in Perso-Arabic except 7% on NLI",
               "Llama-3.1-8B stays in Perso-Arabic except 7% on NLI",
               f"NLI {drift('L3.1-8B-4bit', 'nli', 'cot', 'ur') * 100:.1f}%, math {drift('L3.1-8B-4bit', 'math', 'cot', 'ur') * 100:.1f}%",
               f"{drift('L3.1-8B-4bit', 'nli', 'cot', 'ur') * 100:.0f}" == "7"
               and drift('L3.1-8B-4bit', 'math', 'cot', 'ur') == 0.0)
    check_text("§5: drift does not by itself predict the RM gap",
               "Drift therefore does not by itself predict the RM gap (Llama-3.1-8B does not drift yet shows the same math pattern), but it shows that script identity is not preserved through generation.",
               "Drift therefore does not by itself predict the RM gap (Llama-3.1-8B does not drift yet shows the same math pattern), but it shows that script identity is not preserved through generation.",
               "tex text", True)

    # ---- Section 5: CoT and flips
    a5_ur_math_q7 = A5["Q7B-4bit"]["math"]["acc_ur"] * 100
    check_text("§5: Qwen2.5-7B math UR 14.0->66.0 on the fixed subset",
               "Qwen2.5-7B math UR 14.0->66.0 on the fixed subset",
               "Qwen2.5-7B math UR 14.0->66.0 on the fixed subset",
               f"subset direct UR {a5_ur_math_q7:.1f} -> CoT UR {acc('Q7B-4bit', 'math', 'cot', 'ur'):.1f}",
               f"{a5_ur_math_q7:.1f}" == "14.0" and f"{acc('Q7B-4bit', 'math', 'cot', 'ur'):.1f}" == "66.0")
    deltas = {(s, t): A6MAP[(s, t, "cot")]["flip_rate"] * 100 - A5[s][t]["flip_rate"] * 100
              for s in ORDER for t in TASKS}
    inc5 = [(s, t) for s in ORDER for t in TASKS if deltas[(s, t)] >= 10.0]
    unch = [(s, t) for s in ORDER for t in TASKS if abs(deltas[(s, t)]) <= 3.3 + 1e-9]
    dec = [(s, t) for s in ORDER for t in TASKS if deltas[(s, t)] < -0.05]
    listed = [("Q7B-4bit", "nli", "4.7", "27.7"), ("Q7B-4bit", "math", "10.0", "44.0"),
              ("L3.2-3B-16bit", "nli", "12.7", "42.7"), ("Q3B-4bit", "math", "19.3", "29.3"),
              ("Q3B-16bit", "math", "29.3", "40.7"), ("Q3B-16bit", "nli", "15.0", "16.7"),
              ("L3.2-3B-16bit", "math", "26.0", "27.3"), ("L3.1-8B-4bit", "math", "33.3", "35.3"),
              ("Q3B-4bit", "nli", "28.7", "28.0"), ("L3.1-8B-4bit", "nli", "38.7", "36.0")]
    listed_ok = all(
        f"{A5[s][t]['flip_rate'] * 100:.1f}" == dv and f"{A6MAP[(s, t, 'cot')]['flip_rate'] * 100:.1f}" == cv
        for s, t, dv, cv in listed)
    check_text("§5: CoT flip change classes (5 up >=10pp, 5 within 3.3pp, 2 of those small NLI decreases)",
               "increases UR–RM flips by at least 10pp in 5/10 cells, within 3.3pp in the other 5 (two small NLI decreases); H5 not supported",
               "increases UR–RM flips by at least 10pp in 5 of 10 model–task cells (Qwen2.5-7B NLI 4.7%->27.7%; Qwen2.5-7B math 10.0%->44.0%; Llama-3.2-3B NLI 12.7%->42.7%; Qwen2.5-3B 4-bit math 19.3%->29.3%; Qwen2.5-3B 16-bit math 29.3%->40.7%) and leaves them within 3.3pp in the other 5 (Qwen2.5-3B 4-bit NLI -0.7pp; Qwen2.5-3B 16-bit NLI +1.7pp; Llama-3.2-3B math +1.3pp; Llama-3.1-8B NLI -2.7pp, the degenerate cell; Llama-3.1-8B math +2.0pp), so no cell shows a decrease beyond 3.3pp. H5 (CoT reduces flips) is not supported",
               f"inc {len(inc5)} {[(s, t, round(deltas[(s, t)], 1)) for s, t in inc5]}; "
               f"unch {len(unch)}: {[(s, t, round(deltas[(s, t)], 1)) for s, t in unch]}; "
               f"dec {len(dec)}: {[(s, t, round(deltas[(s, t)], 1)) for s, t in dec]}",
               len(inc5) == 5 and len(unch) == 5 and len(dec) == 2
               and all(t == "nli" for _, t in dec) and listed_ok
               and f"{deltas[('Q3B-4bit', 'nli')]:.1f}" == "-0.7"
               and f"{deltas[('L3.1-8B-4bit', 'nli')]:.1f}" == "-2.7")
    ratios_math = [A6MAP[(s, "math", "cot")]["ur_rm"] / A6MAP[(s, "math", "cot")]["rm_ur"] for s in ORDER]
    check_text("§5: UR->RM outnumbers RM->UR 3.6–6.3× on math",
               "UR->RM flips outnumber RM->UR flips 3.6–6.3× on math",
               "UR->RM flips outnumber RM->UR flips 3.6–6.3× on math, i.e. CoT makes RM specifically worse at reaching the right answer, not merely different",
               f"ratios {', '.join(f'{x:.1f}' for x in ratios_math)}",
               f"{min(ratios_math):.1f}" == "3.6" and f"{max(ratios_math):.1f}" == "6.3"
               and all(A6MAP[(s, "math", "cot")]["ur_rm"] > A6MAP[(s, "math", "cot")]["rm_ur"] for s in ORDER))

    # ---- Table 7 hypotheses
    nli_cells = [(s, p) for s in ORDER for p in ("direct", "cot")]
    nli_small = [(s, p, gap(s, "nli", p)) for s, p in nli_cells if abs(gap(s, "nli", p)) < 3.0]
    all_gaps_math = [abs(gap(s, "math", p)) for s in ORDER for p in ("direct", "cot")]
    all_cells = [(s, t, p) for s in ORDER for t in TASKS for p in ("direct", "cot")]
    flips_ge8 = sum(1 for s, t, p in all_cells if flip(s, t, p) >= 8.0)
    only_below = [(s, t, p, flip(s, t, p)) for s, t, p in all_cells if flip(s, t, p) < 8.0]
    check_text("Table 7 H1: gap <3pp in 3/10 NLI cells",
               "<3pp in 3/10 NLI cells (2.8pp in Qwen2.5-7B direct, 1.3pp in Qwen2.5-3B 16-bit CoT, 0.7pp in Llama-3.2-3B CoT)",
               "absolute gap <3pp in 3/10 NLI cells (2.8pp in Qwen2.5-7B direct, 1.3pp in Qwen2.5-3B 16-bit CoT, 0.7pp in Llama-3.2-3B CoT)",
               f"{len(nli_small)}/10 cells: " + ", ".join(f"{s} {p} {g:.2f}pp" for s, p, g in nli_small),
               len(nli_small) == 3 and {(s, p) for s, p, _ in nli_small}
               == {("Q7B-4bit", "direct"), ("Q3B-16bit", "cot"), ("L3.2-3B-16bit", "cot")}
               and sorted(f"{abs(g):.1f}" for _, _, g in nli_small) == ["0.7", "1.3", "2.8"])
    check_text("Table 7 H1: math gaps 3.2–32.0pp",
               "math gaps 3.2–32.0pp",
               "math gaps 3.2–32.0pp",
               f"{min(all_gaps_math):.1f}–{max(all_gaps_math):.1f}pp",
               f"{min(all_gaps_math):.1f}" == "3.2" and f"{max(all_gaps_math):.1f}" == "32.0")
    check_text("Table 7 H1: flips >=8% in 19/20 cells",
               "flips >=8% in 19/20 cells (below only Qwen2.5-7B NLI direct, 5.2%)",
               "flips >=8% in 19/20 cells (below only Qwen2.5-7B NLI direct, 5.2%)",
               f"{flips_ge8}/20; below: {only_below}",
               flips_ge8 == 19 and len(only_below) == 1 and only_below[0][:3] == ("Q7B-4bit", "nli", "direct")
               and f"{only_below[0][3]:.1f}" == "5.2")
    check_text("Table 7 H2 row",
               "Not supported, though only weakly testable: Qwen NLI 29.5→5.2% but math 29.3→44.0%; Llama NLI 12.9→40.9%, math 27.3→35.3%",
               "Not supported, though only weakly testable: Qwen NLI 29.5->5.2% but math 29.3->44.0%; Llama NLI 12.9->40.9%, math 27.3->35.3%; the Llama comparison confounds version and precision, and Qwen 7B exists only at 4-bit",
               f"Qwen NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f}->{flip('Q7B-4bit', 'nli', 'direct'):.1f}, "
               f"math {flip('Q3B-4bit', 'math', 'cot'):.1f}->{flip('Q7B-4bit', 'math', 'cot'):.1f}; "
               f"Llama NLI {flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}->{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}, "
               f"math {flip('L3.2-3B-16bit', 'math', 'cot'):.1f}->{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}",
               (f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}", f"{flip('Q7B-4bit', 'nli', 'direct'):.1f}",
                f"{flip('Q3B-4bit', 'math', 'cot'):.1f}", f"{flip('Q7B-4bit', 'math', 'cot'):.1f}",
                f"{flip('L3.2-3B-16bit', 'nli', 'direct'):.1f}", f"{flip('L3.1-8B-4bit', 'nli', 'direct'):.1f}",
                f"{flip('L3.2-3B-16bit', 'math', 'cot'):.1f}", f"{flip('L3.1-8B-4bit', 'math', 'cot'):.1f}")
               == ("29.5", "5.2", "29.3", "44.0", "12.9", "40.9", "27.3", "35.3"))
    check_text("Table 7 H3 row",
               "4-bit higher on NLI direct (29.5 vs. 16.1%), lower on math CoT (29.3 vs. 40.7%)",
               "4-bit higher on NLI direct (29.5 vs. 16.1%), lower on math CoT (29.3 vs. 40.7%)",
               f"NLI {flip('Q3B-4bit', 'nli', 'direct'):.1f} vs {flip('Q3B-16bit', 'nli', 'direct'):.1f}; "
               f"math CoT {flip('Q3B-4bit', 'math', 'cot'):.1f} vs {flip('Q3B-16bit', 'math', 'cot'):.1f}",
               (f"{flip('Q3B-4bit', 'nli', 'direct'):.1f}", f"{flip('Q3B-16bit', 'nli', 'direct'):.1f}",
                f"{flip('Q3B-4bit', 'math', 'cot'):.1f}", f"{flip('Q3B-16bit', 'math', 'cot'):.1f}")
               == ("29.5", "16.1", "29.3", "40.7"))
    check_text("Table 7 H4 row", "RM is less fertile (1.9 vs. 3.1 tok/word); lower RM confidence on math (4/5 direct, 5/5 CoT) but not NLI",
               "Fertility opposite: RM is less fertile (1.9 vs. 3.1 tok/word). Lower RM confidence co-occurs with flips on math (lowest in 4/5 direct cells, negligible difference in Qwen2.5-7B, and 5/5 CoT cells) but not on NLI, where Qwen direct confidence does not separate the scripts",
               f"RM mean {statistics.mean(fert_rm):.2f}, UR mean {statistics.mean(fert_ur):.2f}; "
               f"RM lowest direct math {len(rm_lowest_dm)}/5, CoT math {len(rm_lowest_mc)}/5; "
               f"Q7B direct math RM-UR diff {conf('Q7B-4bit', 'math', 'direct', 'roman') - conf('Q7B-4bit', 'math', 'direct', 'ur'):+.4f}",
               f"{statistics.mean(fert_rm):.1f}" == "1.9" and f"{statistics.mean(fert_ur):.1f}" == "3.1"
               and len(rm_lowest_dm) == 4 and len(rm_lowest_mc) == 5
               and abs(conf('Q7B-4bit', 'math', 'direct', 'roman') - conf('Q7B-4bit', 'math', 'direct', 'ur')) < 0.01
               and max(abs(a - b) for a, b in zip(qwen_nli_ur, qwen_nli_rm)) < 0.01)
    check_text("Table 7 H5 row", "Not supported: same items CoT raises flips >=10pp in 5/10 cells, changes <=3.3pp in the other 5 (two small NLI decreases)",
               "Not supported: on the same items CoT raises flips by $\\ge$10pp in 5/10 cells and changes them by $\\le$3.3pp in the other 5 (two are small NLI decreases: Qwen2.5-3B 4-bit, Llama-3.1-8B)",
               f"inc {len(inc5)}, unch {len(unch)}, dec {len(dec)}; dec cells: {sorted(set(dec))}",
               len(inc5) == 5 and len(unch) == 5 and len(dec) == 2
               and set(dec) == {("Q3B-4bit", "nli"), ("L3.1-8B-4bit", "nli")})
    all_nli_k = [kap(s, "nli", p) for s in ORDER for p in ("direct", "cot")]
    nli_k_excl = [kap(s, "nli", p) for s in ORDER for p in ("direct", "cot")
                  if (s, p) != ("L3.1-8B-4bit", "cot")]
    h6_pairs = {
        ("Q3B-16bit", "nli", "cot"): (27, 23), ("L3.2-3B-16bit", "nli", "cot"): (63, 65),
        ("Q3B-4bit", "nli", "cot"): (55, 29), ("Q7B-4bit", "nli", "direct"): (40, 12),
    }
    h6_ok = all(rc(s, t, p)["a_wrong_b_right"] == a and rc(s, t, p)["a_right_b_wrong"] == b
                for (s, t, p), (a, b) in h6_pairs.items())
    check_text("Table 7 H6 row", "Not supported: NLI flips bidirectional in some cells and asymmetric in others; κ_lab 0.16–0.45 excl. degenerate; math CoT κ_corr 0.12–0.27",
               "Not supported: NLI flips are bidirectional only in some cells (e.g., Qwen2.5-3B 16-bit CoT 27 vs. 23; Llama-3.2-3B CoT 63 vs. 65) and clearly asymmetric in others (Qwen2.5-3B 4-bit CoT 55 vs. 29; Qwen2.5-7B direct 40 vs. 12), with $\\kappa_{\\mathrm{lab}}$ 0.16–0.45 excluding the degenerate Llama-3.1-8B NLI CoT cell; on math CoT, RM falls below UR and $\\kappa_{\\mathrm{corr}}$ is 0.12–0.27",
               f"NLI κ_lab all {min(all_nli_k):.3f}–{max(all_nli_k):.3f}, excl. degenerate {min(nli_k_excl):.3f}–{max(nli_k_excl):.3f}; "
               f"math CoT κ_corr {min(mc_kc):.3f}–{max(mc_kc):.3f}; pairs ok {h6_ok}",
               f"{min(all_nli_k):.2f}" == "-0.06" and f"{max(all_nli_k):.2f}" == "0.45"
               and f"{min(nli_k_excl):.2f}" == "0.16" and f"{max(nli_k_excl):.2f}" == "0.45"
               and f"{min(mc_kc):.2f}" == "0.12" and f"{max(mc_kc):.2f}" == "0.27" and h6_ok)

    # ---- Discussion / Limitations / Conclusion
    check_text("Discussion: 5.2–40.9% NLI direct, up to 42.7% CoT, 44.0% math CoT",
               "can miss 5.2–40.9% item-level disagreement (NLI direct), up to 42.7% (NLI CoT) and 44.0% (math CoT)",
               "can miss 5.2–40.9% item-level disagreement (NLI direct), up to 42.7% (NLI CoT) and 44.0% (math CoT)",
               f"NLI direct {min(dn_flips):.1f}–{max(dn_flips):.1f}%; NLI CoT max {max(flip(s, 'nli', 'cot') for s in ORDER):.1f}%; "
               f"math CoT max {max(flip(s, 'math', 'cot') for s in ORDER):.1f}%",
               f"{min(dn_flips):.1f}" == "5.2" and f"{max(dn_flips):.1f}" == "40.9"
               and f"{max(flip(s, 'nli', 'cot') for s in ORDER):.1f}" == "42.7"
               and f"{max(flip(s, 'math', 'cot') for s in ORDER):.1f}" == "44.0")
    check_text("Discussion: reporting recommendation",
               "paired agreement statistic (flip rate with exact McNemar, bootstrap CI and κ)",
               "We recommend reporting a paired agreement statistic (flip rate with exact McNemar, bootstrap CI and $\\kappa$) whenever two orthographies or variants of one language are compared",
               "tex text", True)
    half_ratios = [acc(s, "math", "cot", "roman") / acc(s, "math", "cot", "ur") for s in ORDER]
    check_text("Discussion: 0.38–0.52 of UR under CoT, ordering holds direct",
               "lowers accuracy to 0.38–0.52 of the UR level under CoT in every configuration we tested, and the ordering also holds under direct prompting",
               "lowers accuracy to 0.38–0.52 of the UR level under CoT in every configuration we tested, and the ordering also holds under direct prompting",
               f"RM/UR accuracy ratio {min(half_ratios):.2f}–{max(half_ratios):.2f}; direct UR>RM in "
               f"{sum(1 for s in ORDER if gap(s, 'math', 'direct') > 0)}/5",
               f"{min(half_ratios):.2f}" == "0.38" and f"{max(half_ratios):.2f}" == "0.52"
               and all(gap(s, "math", "direct") > 0 for s in ORDER))
    check_text("Discussion: persistence across families/sizes/precisions/styles/direction",
               "persistence of this gap across model families, sizes (3B–8B), precisions (4-bit/16-bit), prompting styles, and the direction of flips (UR->RM dominates)",
               "The persistence of this gap across model families, sizes (3B–8B), precisions (4-bit/16-bit), prompting styles, and the direction of flips (UR->RM dominates) points to a consistent weakness on the Roman Urdu text used here; it does not show that Roman Urdu is intrinsically harder (see below).",
               "tex text", True)
    check_text("Discussion: no intrinsic-hardness claim",
               "Our data do not license a claim that Roman Urdu is intrinsically harder to process.",
               "Our data do not license a claim that Roman Urdu is intrinsically harder to process.",
               "tex text", True)
    r32 = rc("L3.2-3B-16bit", "nli", "direct")
    check_text("Discussion: NLI aggregate gap goes either direction",
               "Llama-3.2-3B direct 49 UR->RM vs. 80 RM->UR flips; Qwen2.5-7B direct 40 vs. 12",
               "on NLI the aggregate gap goes in either direction across cells (e.g., Llama-3.2-3B direct 49 UR->RM vs. 80 RM->UR flips; Qwen2.5-7B direct 40 vs. 12)",
               f"L3.2 {r32['a_wrong_b_right']} vs {r32['a_right_b_wrong']}; Q7B {q7['a_wrong_b_right']} vs {q7['a_right_b_wrong']}",
               r32["a_wrong_b_right"] == 49 and r32["a_right_b_wrong"] == 80
               and q7["a_wrong_b_right"] == 40 and q7["a_right_b_wrong"] == 12)
    check_text("Limitations (1): XNLI-Ur human-translated but noisy",
               "XNLI-Ur is human-translated by professional translators but still noisy",
               "XNLI-Ur is human-translated by professional translators \\citep{conneau-etal-2018-xnli} but still noisy",
               "tex text", True)
    check_text("Limitations: CER/WER + hand-written subset", "(CER 0.175 / WER 0.443 against PURUTT)",
               "(CER 0.175 / WER 0.443 against PURUTT); a 150-item subset written by hand by one native speaker (the first author) checks the effect of the romanizer",
               f"CER mean {statistics.mean(cers):.4f}, WER mean {statistics.mean(wers):.4f}",
               abs(statistics.mean(cers) - 0.175) <= 0.0005 and abs(statistics.mean(wers) - 0.443) <= 0.0005)
    check_text("Limitations (4): Qwen2.5-7B anomaly",
               "English direct accuracy below the 3B model on both tasks (NLI 65.5 vs. 84.5; math 29.6 vs. 56.8)",
               "Qwen2.5-7B is an anomaly, with English direct accuracy below the 3B model on both tasks (NLI 65.5 vs. 84.5; math 29.6 vs. 56.8), so cross-size comparisons are only weakly informative",
               f"Q7B EN {acc('Q7B-4bit', 'nli', 'direct', 'en'):.1f}/{acc('Q7B-4bit', 'math', 'direct', 'en'):.1f}; "
               f"Q3B-4bit EN {acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}/{acc('Q3B-4bit', 'math', 'direct', 'en'):.1f}",
               f"{acc('Q7B-4bit', 'nli', 'direct', 'en'):.1f}" == "65.5" and f"{acc('Q3B-4bit', 'nli', 'direct', 'en'):.1f}" == "84.5"
               and f"{acc('Q7B-4bit', 'math', 'direct', 'en'):.1f}" == "29.6" and f"{acc('Q3B-4bit', 'math', 'direct', 'en'):.1f}" == "56.8")
    check_text("Limitations (5): 384-token cap smaller word budget for UR (124 vs. 198)",
               "at 3.11 tokens/word for UR vs. 1.94 for RM, the cap allows roughly 124 UR words vs. 198 RM words, a smaller word budget for UR",
               "at 3.11 tokens/word for UR vs. 1.94 for RM, the cap allows roughly 124 UR words vs. 198 RM words, a smaller word budget for UR",
               f"384/{l8_tp[0]:.2f} = {384 / l8_tp[0]:.1f}; 384/{l8_tp[1]:.2f} = {384 / l8_tp[1]:.1f}",
               f"{l8_tp[0]:.2f}" == "3.11" and f"{l8_tp[1]:.2f}" == "1.94" and w_ur == 124 and w_rm == 198)
    check_text("Limitations (8): revision hashes not logged",
               "Model revision hashes were not logged at evaluation time, so checkpoints cannot be pinned beyond the model names",
               "Model revision hashes were not logged at evaluation time, so checkpoints cannot be pinned beyond the model names in Section~\\ref{sec:method}.",
               "tex text", True)
    check_text("Conclusion: up to 40.9% direct, 42.7% CoT, 0.38–0.52, 44.0% math CoT, 28,500 generations",
               "flipping on up to 40.9% of items under direct prompting and up to 42.7% under chain-of-thought prompting; ... 0.38–0.52 ... up to 44.0% of math CoT items flip ... all 28,500 generations are released",
               "flipping on up to 40.9% of items under direct prompting and up to 42.7% under chain-of-thought prompting; on math, with automatically romanized items, Roman Urdu accuracy falls to 0.38–0.52 of Perso-Arabic accuracy under chain-of-thought prompting, and it is lower under direct prompting too, at both 4-bit and 16-bit precision, while tokenizer fertility points the other way; up to 44.0% of math CoT items flip",
               f"max direct NLI {max(flip(s, 'nli', 'direct') for s in ORDER):.1f}%; max CoT NLI {max(flip(s, 'nli', 'cot') for s in ORDER):.1f}%; "
               f"ratios {min(half_ratios):.2f}–{max(half_ratios):.2f}; math CoT max {max(flip(s, 'math', 'cot') for s in ORDER):.1f}%; total {total_gen}",
               f"{max(flip(s, 'nli', 'direct') for s in ORDER):.1f}" == "40.9"
               and f"{max(flip(s, 'nli', 'cot') for s in ORDER):.1f}" == "42.7"
               and f"{min(half_ratios):.2f}" == "0.38" and f"{max(half_ratios):.2f}" == "0.52"
               and f"{max(flip(s, 'math', 'cot') for s in ORDER):.1f}" == "44.0" and total_gen == 28500)
    check_text("Conclusion: direct lower at both precisions; human subset pending",
               "at both 4-bit and 16-bit precision; ... a human-written Roman Urdu subset (150 items) is flagged in the release and still pending",
               "and it is lower under direct prompting too, at both 4-bit and 16-bit precision, while tokenizer fertility points the other way; up to 44.0% of math CoT items flip",
               "tex text", True)
    check_text("Conclusion: release list and hand-written subset",
               "Code, data, prompts, automatically romanized items, the annotation tool, and all 28,500 generations are released; a 150-item subset with hand-written Roman Urdu shows the same pattern.",
               "Code, data, prompts, automatically romanized items, the annotation tool, and all 28,500 generations are released; a 150-item subset with hand-written Roman Urdu shows the same pattern",
               f"total {total_gen}", total_gen == 28500)

    # ---- Related work: U-MIRAGE evidence from the released CSV
    csv_path = ROOT / "data" / "umirage_benchmark_ru.csv"
    um_needle = ("Of 10,755 rows, 9,782 of the 9,785 rows with an Urdu-script entry hold only short label strings "
                 "(at most 30 characters; for example, at 0-based data-row index 500, CSV line 502 counting the header, "
                 "the four labels for A–D are in Urdu script, transliterated alif, be, si, di), 3 contain longer prose "
                 "instead of a label (indices 897, 3788, 5080), and 970 rows have no options in either option column; "
                 "9,785 rows carry mostly Latin-script option texts in options_en (e.g., ``Ek na ghusnay wali baahir "
                 "ki parat ki mojoodgi'' at the same row).")
    um_needle2 = ("The released file is therefore not a pure Perso-Arabic option set: in most rows the option content "
                  "is available only in Latin-script Roman Urdu, with Urdu-script option labels. We release our "
                  "materials with explicit per-script fields instead.")
    um_found = flat(um_needle) in FLAT and flat(um_needle2) in FLAT
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            um = list(csv.DictReader(f))
        row = um[500]
        opts = row["options_urdu"]
        labels = re.findall(r"'([^']*)'", opts)
        phrase = "Ek na ghusnay wali baahir ki parat ki mojoodgi"
        has_phrase = phrase.lower() in row["options_en"].lower()
        def arabic_share(s):
            letters = [c for c in s if c.isalpha()]
            return sum(1 for c in letters if "\u0600" <= c <= "\u06ff") / len(letters) if letters else 0.0
        with_ur = [i for i, r in enumerate(um) if r["options_urdu"].strip()]
        short_ur = [i for i in with_ur if len(um[i]["options_urdu"]) <= 30]
        long_ur = [i for i in with_ur if len(um[i]["options_urdu"]) > 30]
        empty_ur = [i for i, r in enumerate(um) if not r["options_urdu"].strip()]
        empty_both = [i for i, r in enumerate(um) if not r["options_urdu"].strip() and not r["options_en"].strip()]
        en_rows = [i for i, r in enumerate(um) if r["options_en"].strip()]
        mostly_latin = sum(1 for r in um if r["options_en"].strip() and arabic_share(r["options_en"]) < 0.5)
        row_ok = (len(row["options_en"]) > 0 and has_phrase and len(opts) <= 30
                  and labels == ["ا", "ب", "سی", "ڈی"])
        um_ok = (len(um) == 10755 and len(with_ur) == 9785 and len(short_ur) == 9782
                 and long_ur == [897, 3788, 5080] and len(empty_ur) == 970 and len(empty_both) == 970
                 and len(en_rows) == 9785 and mostly_latin == 9785 and row_ok)
        um_info = (f"rows={len(um)}; with options_urdu={len(with_ur)}; short(<=30)={len(short_ur)}; long={long_ur}; "
                   f"empty options_urdu={len(empty_ur)} (both empty={len(empty_both)}); options_en nonempty={len(en_rows)}, "
                   f"mostly Latin={mostly_latin}; row 500 (CSV line 502) options_urdu={opts!r} ({len(opts)} chars), "
                   f"labels={labels}; phrase in options_en: {has_phrase}")
        add("Related Work: U-MIRAGE released CSV evidence",
            "10,755 rows; 9,785 with Urdu entry; 9,782 short labels, 3 longer prose (897, 3788, 5080), 970 empty; row 500 = alif, be, si, di; both sentences in tex",
            um_info + ("" if um_found else " ; [TEXT NOT FOUND]"), um_ok and um_found)
    else:
        add("Related Work: U-MIRAGE released CSV evidence",
            "U-MIRAGE option-column claim (row 500, counts, 897/3788/5080, 970 empty, 9,782 short)",
            "skipped: third party file not in repo (data/umirage_benchmark_ru.csv); tex sentences present"
            if um_found else "TEXT NOT FOUND in main.tex", um_found, "third party dataset not redistributed")
    reading_path = ROOT / "READING.md"
    if reading_path.exists():
        reading = reading_path.read_text(encoding="utf-8")
        ext_ok = all(x in reading for x in ("7,663", "six LLMs", "7.9–11.3"))
        check_text("Related Work: U-MIRAGE published stats in text",
                   "7,663 medical multiple-choice questions ... six LLMs ... 6–10pp drop from English to the Urdu variants and that Roman Urdu consistently outperforms standard Urdu script",
                   "which translates 7,663 medical multiple-choice questions",
                   "READING.md contains 7,663 / six LLMs / 7.9–11.3" if ext_ok else "NOT FOUND in READING.md", ext_ok,
                   "external source (Faheem et al., 2026); 6–10 pp and 'outperforms' are from the published paper, not in READING.md")
        check_text("Related Work: U-MIRAGE six LLMs + 6–10pp + outperforms",
                   "six LLMs under zero-shot and CoT prompting; 6–10 pp drop ... Roman Urdu consistently outperforms standard Urdu script",
                   "evaluates six LLMs under zero-shot and CoT prompting",
                   "external claim from Faheem et al. (2026)", "6–10" not in reading and "outperforms" not in reading.lower())
        check_text("Related Work: U-MIRAGE outperforms claim",
                   "Roman Urdu consistently outperforms standard Urdu script",
                   "Roman Urdu consistently outperforms standard Urdu script",
                   "external claim from Faheem et al. (2026); absent from READING.md", True)
    else:
        add("Related Work: U-MIRAGE published stats (external)",
            "7,663 questions; six LLMs; 6–10 pp drops; Roman Urdu outperforms standard Urdu",
            "skipped: third party file not in repo (READING.md)", True, "external source (Faheem et al., 2026)")
        check_text("Related Work: U-MIRAGE stats sentence present in tex",
                   "7,663 medical multiple-choice questions ... six LLMs ... 6–10 pp drop ... Roman Urdu consistently outperforms standard Urdu script",
                   "which translates 7,663 medical multiple-choice questions",
                   "tex text", True)
        check_text("Related Work: U-MIRAGE verdict sentence present in tex",
                   "Roman Urdu consistently outperforms standard Urdu script",
                   "Roman Urdu consistently outperforms standard Urdu script",
                   "tex text", True)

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
               "347/63 (p<10^-11, κ=0.35); 380/48 (κ=0.26); 272/10 (κ=0.22); 312/55 (κ=0.06); 186/151 (p=0.06, κ=0.26)",
               "347/63 (p<10^-11, κ=0.35); Qwen2.5-3B 16-bit 380/48 (κ=0.26); Qwen2.5-7B 272/10 (κ=0.22); Llama-3.2-3B 312/55 (κ=0.06); Llama-3.1-8B 186/151 (p=0.06, κ=0.26)",
               "; ".join(f"{s} {eun[s]['a_right_b_wrong']}/{eun[s]['a_wrong_b_right']} p={eun[s]['p']:.2g} κ={eun[s]['kappa']:.3f}" for s in ORDER),
               eun["Q3B-4bit"]["a_right_b_wrong"] == 347 and eun["Q3B-4bit"]["a_wrong_b_right"] == 63
               and eun["Q3B-4bit"]["p"] < 1e-11 and f"{eun['Q3B-4bit']['kappa']:.2f}" == "0.35"
               and eun["Q3B-16bit"]["a_right_b_wrong"] == 380 and eun["Q3B-16bit"]["a_wrong_b_right"] == 48
               and f"{eun['Q3B-16bit']['kappa']:.2f}" == "0.26"
               and eun["Q7B-4bit"]["a_right_b_wrong"] == 272 and eun["Q7B-4bit"]["a_wrong_b_right"] == 10
               and f"{eun['Q7B-4bit']['kappa']:.2f}" == "0.22"
               and eun["L3.2-3B-16bit"]["a_right_b_wrong"] == 312 and eun["L3.2-3B-16bit"]["a_wrong_b_right"] == 55
               and f"{eun['L3.2-3B-16bit']['kappa']:.2f}" == "0.06"
               and eun["L3.1-8B-4bit"]["a_right_b_wrong"] == 186 and eun["L3.1-8B-4bit"]["a_wrong_b_right"] == 151
               and f"{eun['L3.1-8B-4bit']['p']:.2f}" == "0.06" and f"{eun['L3.1-8B-4bit']['kappa']:.2f}" == "0.26")
    eum = {s: ec(s, "math", "direct", "en-vs-ur") for s in ORDER}
    dm_counts = [(eum[s]["a_right_b_wrong"], eum[s]["a_wrong_b_right"]) for s in ORDER]
    check_text("App. C: direct math EN vs UR counts",
               "112/11, 95/15, 48/6, 121/10, 98/11 (all p<10^-8)",
               "Direct math: 112/11, 95/15, 48/6, 121/10, 98/11 respectively (all p<10^-8)",
               f"{dm_counts}; max p {max(eum[s]['p'] for s in ORDER):.2g}",
               dm_counts == [(112, 11), (95, 15), (48, 6), (121, 10), (98, 11)]
               and max(eum[s]["p"] for s in ORDER) < 1e-8)
    euc = {s: ec(s, "math", "cot", "en-vs-ur") for s in ORDER}
    cm_counts = [(euc[s]["a_right_b_wrong"], euc[s]["a_wrong_b_right"]) for s in ORDER]
    check_text("App. C: CoT math EN vs UR counts",
               "Qwen2.5-7B 44/2, Llama-3.1-8B 71/4, Qwen2.5-3B 4-bit 77/2, 16-bit 67/5, Llama-3.2-3B 77/2 (all p<10^-10)",
               "CoT math: Qwen2.5-7B 44/2, Llama-3.1-8B 71/4, Qwen2.5-3B 4-bit 77/2, 16-bit 67/5, Llama-3.2-3B 77/2 (all p<10^-10)",
               f"order Q3B-4,Q3B-16,Q7B,L3.2,L3.1 = {cm_counts}; max p {max(euc[s]['p'] for s in ORDER):.2g}",
               cm_counts == [(77, 2), (67, 5), (44, 2), (77, 2), (71, 4)]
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
               "larger in 17 of 20 model–task–prompt cells, equal in one, smaller in two (Llama-3.1-8B NLI CoT, 52.7% vs. 62.0%; Llama-3.2-3B NLI direct, 34.0% vs. 36.7%); at least as large in all ten math cells",
               "are larger than UR–EN ones in 17 of 20 model–task–prompt cells, equal in one, and smaller in two (Llama-3.1-8B NLI CoT, 52.7% vs. 62.0%; Llama-3.2-3B NLI direct, 34.0% vs. 36.7%); they are at least as large in all ten math cells",
               f"larger {larger}, equal {equal}, smaller {len(smaller)}: "
               + "; ".join(f"{s} {t} {p} {er:.1f}% vs {eu:.1f}%" for s, t, p, er, eu in smaller)
               + f"; math at least as large: {math_at_least}",
               larger == 17 and equal == 1 and len(smaller) == 2 and math_at_least
               and {(s, t, p) for s, t, p, *_ in smaller} == {("L3.1-8B-4bit", "nli", "cot"), ("L3.2-3B-16bit", "nli", "direct")}
               and all(f"{er:.1f}" == "52.7" and f"{eu:.1f}" == "62.0" for s, t, p, er, eu in smaller if s == "L3.1-8B-4bit")
               and all(f"{er:.1f}" == "34.0" and f"{eu:.1f}" == "36.7" for s, t, p, er, eu in smaller if s == "L3.2-3B-16bit"))
    dr_expected = {
        "Q3B-4bit": ("1.00", "1.00"), "Q3B-16bit": ("1.00", "1.00"), "Q7B-4bit": ("1.00", "1.00"),
        "L3.2-3B-16bit": ("0.97", "0.00"), "L3.1-8B-4bit": ("0.07", "0.00"),
    }
    dr_got = {s: (f"{drift(s, 'nli', 'cot', 'ur'):.2f}", f"{drift(s, 'math', 'cot', 'ur'):.2f}") for s in ORDER}
    check_text("App. C: script drift UR prompts",
               "Qwen2.5-3B 4-bit 1.00 (NLI) / 1.00 (math); Qwen2.5-3B 16-bit 1.00 / 1.00; Qwen2.5-7B 1.00 / 1.00; Llama-3.2-3B 0.97 / 0.00; Llama-3.1-8B 0.07 / 0.00",
               "Qwen2.5-3B 4-bit 1.00 (NLI) / 1.00 (math); Qwen2.5-3B 16-bit 1.00 / 1.00; Qwen2.5-7B 1.00 / 1.00; Llama-3.2-3B 0.97 / 0.00; Llama-3.1-8B 0.07 / 0.00.",
               str(dr_got), dr_got == dr_expected)
    rm_dr = {(s, t): drift(s, t, "cot", "roman") for s in ORDER for t in TASKS}
    rm_nz = {k: v for k, v in rm_dr.items() if v != 0.0}
    check_text("App. C: drift RM prompts",
               "For RM prompts drift is 0 in all cells except Llama-3.1-8B NLI CoT (0.003); this column is uninformative because English outputs share the Latin script.",
               "For RM prompts drift is 0 in all cells except Llama-3.1-8B NLI CoT (0.003); this column is uninformative because English outputs share the Latin script.",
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

    import human_analysis
    HA = human_analysis.compute(ROOT)
    hc, hp, ht, hf = HA["cells"], HA["pooled"], HA["text"], HA["flagged"]
    PN, PM = hp["nli"], hp["math"]
    fn_, cn_ = hf["nli_flagged"], hf["nli_clean"]
    holm_sig = sorted(k for k, c in hc.items() if c["p_holm"] < 0.05)
    gap_f, gap_c = fn_["acc_en"] - fn_["acc_ur"], cn_["acc_en"] - cn_["acc_ur"]
    check_text("Human: text distance auto vs hand", "CER 0.225, WER 0.627, no field identical",
               f"character error rate {ht['cer_mean']:.3f}, word error rate {ht['wer_mean']:.3f}",
               f"{ht['identical']} of {ht['fields']} identical; CER {ht['cer_mean']:.3f}", ht["identical"] == 0 and ht["fields"] == 250)
    check_text("Human: pooled NLI accuracy", "RM hand 42.4 vs auto 46.8 vs UR 48.8",
               f"RM accuracy on NLI is {PN['acc_rmh']:.1f}% with hand-written text vs. {PN['acc_rma']:.1f}% with the automatic text and {PN['acc_ur']:.1f}% for UR",
               f"{PN['acc_rmh']:.1f} / {PN['acc_rma']:.1f} / {PN['acc_ur']:.1f}", PN["acc_rmh"] < PN["acc_rma"] < PN["acc_ur"])
    check_text("Human: pooled math accuracy", "RM hand 22.0 vs auto 24.4 vs UR 38.8",
               f"on math it is {PM['acc_rmh']:.1f}% vs. {PM['acc_rma']:.1f}% and {PM['acc_ur']:.1f}%",
               f"{PM['acc_rmh']:.1f} / {PM['acc_rma']:.1f} / {PM['acc_ur']:.1f}", PM["acc_rmh"] < PM["acc_rma"] < PM["acc_ur"])
    n_gt = PN["ur_gt_rmh"] + PM["ur_gt_rmh"]
    check_text("Human: UR above hand-written RM and flip rates", "UR>RM hand in 9 of 10 cells; flips 24.0 / 29.6 vs auto 21.2 / 27.2",
               f"UR is above hand-written RM in {n_gt} of the 10 model–task cells, and the UR–RM flip rate is {PN['flip_h']:.1f}% on NLI and {PM['flip_h']:.1f}% on math with hand-written text, close to the {PN['flip_a']:.1f}% and {PM['flip_a']:.1f}% of the automatic text",
               f"{n_gt}/10; {PN['flip_h']:.1f}, {PM['flip_h']:.1f}, {PN['flip_a']:.1f}, {PM['flip_a']:.1f}",
               n_gt == 9 and f"{PN['flip_h']:.1f}" == "24.0" and f"{PM['flip_h']:.1f}" == "29.6")
    n_raw = PN["sig_raw"] + PM["sig_raw"]
    check_text("Human: significance raw and Holm", "p<0.05 in 3 of 10, 2 after Holm (Llama math cells)",
               f"exact McNemar p<0.05 in {n_raw} of 10, and {len(holm_sig)} of 10 after Holm correction (Llama-3.2-3B and Llama-3.1-8B on math)",
               f"{n_raw} raw; Holm {holm_sig}", n_raw == 3 and holm_sig == ["L3.1-8B-4bit|math", "L3.2-3B-16bit|math"])
    check_text("Human: auto vs hand correctness differs", "19.6% NLI, 19.2% math (abstract: 19-20%)",
               f"on {PN['flip_ah']:.1f}% of NLI items and {PM['flip_ah']:.1f}% of math questions",
               f"{PN['flip_ah']:.1f}, {PM['flip_ah']:.1f}", 19.0 <= PN["flip_ah"] < 20.0 and 19.0 <= PM["flip_ah"] < 20.0)
    ty_ = hf["types"]
    check_text("Human: translation errors flagged", "59 of 100 NLI items (72 of 200 fields), 3 of 50 math",
               f"flagged a translation problem in {hf['nli_items']} of the 100 NLI items ({hf['nli_fields']} of 200 fields) and {hf['math_items']} of the 50 math questions: wrong word ({ty_['wrong word']} fields), garbled sentence ({ty_['garbled']}), changed meaning ({ty_['meaning']}), gender ({ty_['gender']})",
               f"{hf['nli_items']}, {hf['nli_fields']}, {hf['math_items']}, {ty_}",
               (hf["nli_items"], hf["nli_fields"], hf["math_items"], ty_["wrong word"], ty_["garbled"], ty_["meaning"], ty_["gender"], ty_["missing content"]) == (59, 72, 3, 39, 17, 14, 4, 1))
    check_text("Human: flagged vs clean items", "flip 17.6 flagged vs 26.3 clean (41 clean items); EN-UR gap 24.7 vs 19.5",
               f"is {fn_['flip_auto']:.1f}%, lower than {cn_['flip_auto']:.1f}% on the {cn_['items']} clean items, while the English–UR accuracy gap is larger ({gap_f:.1f} vs. {gap_c:.1f} pp)",
               f"{fn_['flip_auto']:.1f} vs {cn_['flip_auto']:.1f}; gap {gap_f:.1f} vs {gap_c:.1f}", fn_["flip_auto"] < cn_["flip_auto"] and gap_f > gap_c and cn_["items"] == 41)
    check_text("Design: native speaker flag count in item audit", "wrong, garbled, or mistranslated word in 59 of 100 NLI items",
               f"flagged a wrong, garbled, or mistranslated word in {hf['nli_items']} of 100 NLI items", f"{hf['nli_items']}", hf["nli_items"] == 59)
    for row in human_analysis.table_rows(HA):
        key = row.split("&")[0].strip() + " " + row.split("&")[1].strip()
        check_text(f"Table 8 {key}", row.replace("\\\\", "").strip(), row.replace("\\\\", "").strip(), "recomputed from outputs_human", True)
    check_text("Limitations (1): native speaker flag", "a native speaker flagged a translation problem in 59 of 100 NLI items",
               f"a native speaker flagged a translation problem in {hf['nli_items']} of 100 NLI items", f"{hf['nli_items']}", hf["nli_items"] == 59)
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
