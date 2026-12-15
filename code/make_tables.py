import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "tables"


def esc(s):
    return s.replace("_", r"\_")


def fmt(x, n=3):
    return "--" if x is None else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "outputs" / "summary.json"))
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()

    s = json.load(open(args.summary, encoding="utf-8"))
    groups = list(s.get("groups", {}).values())
    contrasts = list(s.get("contrasts", {}).values())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = defaultdict(dict)
    ns = {}
    for g in groups:
        k = (g["model"], g["bits"], g["run"], g["task"], g["prompt"])
        rows[k][g["script"]] = g["acc"]
        ns[(k, g["script"])] = g["n"]

    lines = [r"\begin{tabular}{llllccc}", r"\toprule",
             r"Model & Prec & Prompt & Script & $n$ & Acc & 95\% CI \\", r"\midrule"]
    for k in sorted(rows):
        model, bits, run, task, prompt = k
        for script in ("en", "ur", "roman"):
            if script not in rows[k]:
                continue
            g = next(x for x in groups if x["model"] == model and x["bits"] == bits and x["run"] == run
                     and x["task"] == task and x["prompt"] == prompt and x["script"] == script)
            lo, hi = g["ci"]
            lines.append(f"{esc(model.split('/')[-1])} & {bits} & {prompt} & {script} & {g['n']} & "
                         f"{fmt(g['acc'])} & [{fmt(lo, 2)}, {fmt(hi, 2)}] \\\\")
        lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "accuracy.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{tabular}{llllcccccc}", r"\toprule",
             r"Model & Task & Prompt & Acc UR & Acc RM & $\Delta$ & UR$\to$RM & RM$\to$UR & $p$ & $\kappa$ \\",
             r"\midrule"]
    for c in sorted(contrasts, key=lambda x: (x["model"], x["task"], x["prompt"])):
        pair = {c["a"], c["b"]}
        if pair != {"ur", "roman"}:
            continue
        ur_first = c["a"] == "ur"
        acc_ur, acc_rm = (c["acc_a"], c["acc_b"]) if ur_first else (c["acc_b"], c["acc_a"])
        u2r = c["flips_a_right_b_wrong"] if ur_first else c["flips_a_wrong_b_right"]
        r2u = c["flips_a_wrong_b_right"] if ur_first else c["flips_a_right_b_wrong"]
        delta = acc_rm - acc_ur if acc_ur is not None else None
        lines.append(f"{esc(c['model'].split('/')[-1])} & {c['task']} & {c['prompt']} & {fmt(acc_ur)} & "
                     f"{fmt(acc_rm)} & {fmt(delta)} & {u2r} & {r2u} & {c['mcnemar']['p']:.4f} & "
                     f"{fmt(c['pred_kappa'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "contrasts.tex").write_text("\n".join(lines), encoding="utf-8")

    ts_path = Path(ROOT / "outputs" / "tokenizer_stats.json")
    if ts_path.exists():
        ts = json.load(open(ts_path, encoding="utf-8"))
        lines = [r"\begin{tabular}{llccc}", r"\toprule",
                 r"Tokenizer & Task & EN & UR & RM \\", r"\midrule"]
        for model, agg in ts.items():
            for task in ("nli", "math"):
                if f"{task}|ur" not in agg:
                    continue
                cells = [fmt(agg.get(f"{task}|{sc}", {}).get("tokens_per_word"), 2) for sc in ("en", "ur", "roman")]
                lines.append(f"{esc(model.split('/')[-1])} & {task} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "fertility.tex").write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote tables to {out_dir}")


if __name__ == "__main__":
    main()
