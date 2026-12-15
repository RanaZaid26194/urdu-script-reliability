import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUN_EVAL = r'''import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt, check, detect_script, parse_nli, parse_number

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MAX_NEW = {("nli", "direct"): 12, ("nli", "cot"): 384, ("math", "direct"): 256, ("math", "cot"): 512}
DEFAULT_BATCH = {"nli": 16, "math": 4}


def model_slug(name, bits):
    return name.split("/")[-1].replace(".", "-") + f"__{bits}bit"


def load_model(name, bits):
    kw = {"trust_remote_code": True, "token": os.environ.get("HF_TOKEN")}
    if bits in (4, 8):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=bits == 4,
            load_in_8bit=bits == 8,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = torch.float16
        kw["device_map"] = {"": 0}
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, token=kw["token"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return tok, model


def format_chat(tok, prompt):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt


def transition_scores(model, seqs, scores, tok, chunk=4):
    outs = []
    try:
        for i in range(0, seqs.shape[0], chunk):
            args = (seqs[i:i + chunk], [s[i:i + chunk] for s in scores])
            try:
                outs.append(model.compute_transition_scores(
                    *args, normalize_logits=True, pad_token_id=tok.pad_token_id))
            except TypeError:
                outs.append(model.compute_transition_scores(*args, normalize_logits=True))
    except Exception as e:
        print(f"  transition scores failed: {type(e).__name__}: {e}", flush=True)
        return None
    return torch.cat(outs) if outs else None


def run_combo(tok, model, items, script, prompt_type, args, out_path):
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [x for x in items if x["id"] not in done and all(x[script].values())]
    print(f"{out_path.name}: {len(done)} done, {len(todo)} todo", flush=True)
    bs = args.batch_size or DEFAULT_BATCH[items[0]["task"]]
    max_new = MAX_NEW[(items[0]["task"], prompt_type)]
    t0 = time.time()

    with open(out_path, "a", encoding="utf-8") as f, torch.inference_mode():
        for start in range(0, len(todo), bs):
            batch = todo[start:start + bs]
            prompts = [format_chat(tok, build_prompt(x, script, prompt_type)) for x in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input).to(model.device)
            gen_kwargs = {"do_sample": args.temperature > 0, "pad_token_id": tok.pad_token_id,
                          "output_scores": True, "return_dict_in_generate": True}
            if args.temperature > 0:
                gen_kwargs.update(temperature=args.temperature, top_p=args.top_p)
            gen_out = model.generate(**enc, max_new_tokens=max_new, **gen_kwargs)
            seqs = gen_out.sequences
            new_tokens = seqs[:, enc["input_ids"].shape[1]:]
            gen = tok.batch_decode(new_tokens, skip_special_tokens=True)
            trans = transition_scores(model, seqs, gen_out.scores, tok)
            for j, (item, text) in enumerate(zip(batch, gen)):
                lp = lpm = ngen = None
                if trans is not None:
                    vals = []
                    for val, tid in zip(trans[j].tolist(), new_tokens[j].tolist()):
                        if tid == tok.eos_token_id:
                            break
                        vals.append(val)
                    if vals:
                        lp, lpm, ngen = sum(vals), sum(vals) / len(vals), len(vals)
                pred = parse_nli(text) if item["task"] == "nli" else parse_number(text)
                row = {
                    "id": item["id"], "model": args.model, "bits": args.bits,
                    "task": item["task"], "script": script, "prompt": prompt_type,
                    "gold": item["gold"], "output": text, "pred": pred,
                    "correct": check(pred, item["gold"], item["task"]),
                    "out_script": detect_script(text),
                    "logprob": lp, "logprob_mean": lpm, "n_gen_tokens": ngen,
                    "temperature": args.temperature, "run": args.out_suffix.strip("_") or "greedy",
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            torch.cuda.empty_cache()
            n = min(start + bs, len(todo))
            rate = (time.time() - t0) / max(n, 1)
            print(f"  {n}/{len(todo)} {rate:.2f}s/item", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--tasks", default="nli,math")
    ap.add_argument("--scripts", default="en,ur,roman")
    ap.add_argument("--prompts", default="direct,cot")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--max-input", type=int, default=1024)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--limit", type=int, default=0, help="use only first N items per task")
    ap.add_argument("--ids-file", default="", help="JSON list of item ids to run")
    ap.add_argument("--items", default=str(DATA / "items.jsonl"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    if args.ids_file:
        keep = set(json.load(open(args.ids_file, encoding="utf-8")))
        items = [x for x in items if x["id"] in keep]
    tasks = args.tasks.split(",")
    items = [x for x in items if x["task"] in tasks]
    if args.limit:
        kept, seen = [], {}
        for x in items:
            seen[x["task"]] = seen.get(x["task"], 0) + 1
            if seen[x["task"]] <= args.limit:
                kept.append(x)
        items = kept

    out_dir = Path(args.out_dir) / (model_slug(args.model, args.bits) + args.out_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = load_model(args.model, args.bits)
    print(f"loaded {args.model} ({args.bits}-bit)", flush=True)

    for script in args.scripts.split(","):
        for prompt_type in args.prompts.split(","):
            for task in tasks:
                sub = [x for x in items if x["task"] == task]
                if not sub:
                    continue
                out_path = out_dir / f"{task}__{script}__{prompt_type}.jsonl"
                run_combo(tok, model, sub, script, prompt_type, args, out_path)


if __name__ == "__main__":
    main()
'''

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.splitlines(keepends=True)})


md("""# Full evaluation grid: all remaining models in one commit

One committed run processes every model in `RUNS` (config below), back to back.
Your phone pings after each model with the count remaining, and a final
**ALL FINISHED** ping at the end. No browser needed while it runs.

**Setup (once, ~1 minute)**
1. Settings -> Accelerator = **GPU T4 x2**; Internet = **ON**.
2. Add Input -> your `urdu-script-reliability` dataset.
3. Top-right **Save Version** -> **Save & Run All (Commit)** -> Save.
4. Turn the PC off.

**Then**
- Pings arrive on topic set in CONFIG (e.g. `[1/4] ... done, 3 model(s) left`).
- Final ping: `ALL FINISHED: <rows> rows, 4/4 models` (or names failures / time-guard skips).
- Results live in this notebook version's **Output** tab: download `grid_outputs.zip`
  and `outputs/summary.json` whenever you like - nothing expires.

If a skipped/failed model is reported, remove the completed entries from `RUNS`
and commit again.
""")

code("""RUNS = [
    ('NousResearch/Meta-Llama-3.1-8B-Instruct', 4),
    ('Qwen/Qwen2.5-3B-Instruct', 4),
    ('Qwen/Qwen2.5-3B-Instruct', 16),
    ('unsloth/Llama-3.2-3B-Instruct', 16),
]
TOPIC = 'haalimRZ'   # ntfy.sh topic subscribed on the phone
BUDGET_H = 7         # stop starting new models after this many hours (commit cap ~9h)
""")

code("""!pip -q install -U "transformers>=5.0" accelerate bitsandbytes
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2"
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB")
""")

code("""import pathlib, shutil
INP = pathlib.Path('/kaggle/input')
hits = [p for p in INP.rglob('code') if p.is_dir()
        and (p.parent / 'data').is_dir() and (p.parent / 'tools').is_dir()]
assert hits, f"dataset not attached (mounted: {[p.name for p in INP.iterdir()]})"
SRC = hits[0].parent
print('dataset root:', SRC)
WORK = pathlib.Path('/kaggle/working/urdu')
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK)
print(sorted(p.name for p in WORK.iterdir()))
""")

code("""# Fixed run_eval.py: chunked confidence scoring (no OOM), v5 dtype arg.
RUN_EVAL = r'''""" + RUN_EVAL + r"""'''
from pathlib import Path
Path('/kaggle/working/urdu/code/run_eval.py').write_text(RUN_EVAL, encoding='utf-8')
print('wrote run_eval.py:', len(RUN_EVAL.splitlines()), 'lines')
""")

code("""import subprocess, sys
subprocess.run([sys.executable, str(WORK / 'code' / 'romanize_offline.py'),
                '--device', 'cuda', '--dtype', 'float16', '--batch-size', '32'],
               cwd=WORK / 'code', check=True)
""")

code("""import os, shutil, subprocess, sys, time
from pathlib import Path
import urllib.request

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
code = WORK / 'code'
OUT = '/kaggle/working/outputs'
t0 = time.time()


def ping(msg, tags):
    print(msg, flush=True)
    try:
        req = urllib.request.Request('https://ntfy.sh/' + TOPIC, data=msg.encode(),
                                     headers={'Title': 'Kaggle grid', 'Tags': tags}, method='POST')
        urllib.request.urlopen(req, timeout=15)
    except Exception as e:
        print('ping failed:', e, flush=True)


steps = [
    ['--prompts', 'direct'],
    ['--prompts', 'cot', '--ids-file', str(WORK / 'data' / 'cot_ids.json'), '--batch-size', '8'],
    ['--prompts', 'direct', '--ids-file', str(WORK / 'data' / 'temp_ids.json'),
     '--temperature', '0.7', '--out-suffix', '_t07'],
]

done, failed, skipped = [], [], []
for i, (model, bits) in enumerate(RUNS, start=1):
    left = len(RUNS) - i
    used = (time.time() - t0) / 3600
    if used > BUDGET_H:
        skipped = [f'{m} {b}bit' for m, b in RUNS[i - 1:]]
        ping(f'time guard at {used:.1f}h: skipping {len(skipped)} model(s)', 'warning')
        break
    print(f'=== [{i}/{len(RUNS)}] {model} ({bits}-bit), {left} after this ===', flush=True)
    ok = True
    for extra in steps:
        cmd = [sys.executable, str(code / 'run_eval.py'), '--model', model, '--bits', str(bits),
               '--out-dir', OUT, *extra]
        print(' '.join(cmd), flush=True)
        if subprocess.run(cmd, cwd=code).returncode != 0:
            ok = False
            break
    name = f'{model} ({bits}-bit)'
    if ok:
        done.append(name)
        ping(f'[{i}/{len(RUNS)}] {name} done, {left} model(s) left', 'white_check_mark')
    else:
        failed.append(name)
        ping(f'[{i}/{len(RUNS)}] {name} FAILED, {left} model(s) left', 'rotating_light')

subprocess.run([sys.executable, str(code / 'analyze.py'), '--out-dir', OUT,
                '--json-out', OUT + '/summary.json'], cwd=code)
n = sum(1 for p in Path(OUT).rglob('*.jsonl') for _ in open(p))
shutil.make_archive('/kaggle/working/grid_outputs', 'zip', '/kaggle/working', 'outputs')
shutil.copy('/kaggle/working/urdu/data/items.jsonl', '/kaggle/working/items_roman.jsonl')
final = f'ALL FINISHED: {n} rows, {len(done)}/{len(RUNS)} models'
if failed:
    final += ' | failed: ' + ', '.join(failed)
if skipped:
    final += ' | skipped (commit again): ' + ', '.join(skipped)
ping(final, 'tada')
""")

md("""**Expected timing:** ~7-7.5 h total on T4 (~2.5-3 h for Llama-3.1-8B, ~1.5-2 h per 3B run).

**When the final ping arrives:** open the notebook -> right-side **Output** tab (in the
version that just committed) -> download `grid_outputs.zip` (and optionally
`outputs/summary.json`). Send both, plus the earlier 7B `grid_outputs.zip`.
""")


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = ROOT / "tools" / "kaggle_grid.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells)")
