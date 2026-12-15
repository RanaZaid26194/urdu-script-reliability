import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.splitlines(keepends=True)})


md("""# Pilot: romanize + script reliability (T4)

1. Romanizes all 2,064 unique Urdu texts to Roman Urdu with the Qwen3.5-0.8B romanizer (GPU, resumable).
2. Scores that romanizer against 150 human-written PURUTT references (CER/WER).
3. Runs the 50 pilot items (30 NLI + 20 math) through `Qwen2.5-3B-Instruct` 4-bit across EN / UR / RM and both
   prompt styles, then prints the accuracy/contrast table.

**Before running**
1. Settings → Accelerator = **GPU T4 x2**; Internet = **ON**.
2. Upload the `urdu-script-reliability` dataset (contents of the `research/` folder: `code/`,
   `data/*.json*`, `tools/`).
3. Run all cells top to bottom.
""")

code("""!pip -q install -U "transformers>=5.0" accelerate bitsandbytes
import torch
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB")
""")

code("""import pathlib, shutil
INP = pathlib.Path('/kaggle/input')
hits = [p for p in INP.rglob('code') if p.is_dir()
        and (p.parent / 'data').is_dir() and (p.parent / 'tools').is_dir()]
assert hits, f"dataset not found under /kaggle/input (mounted: {[p.name for p in INP.iterdir()]})"
SRC = hits[0].parent
print('dataset root:', SRC)
WORK = pathlib.Path('/kaggle/working/urdu')
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK)
print(sorted(p.name for p in WORK.iterdir()))
""")

code("""import subprocess, sys
code = WORK / 'code'
# 1) Urdu -> Roman Urdu for all 2,064 unique texts (GPU, ~10-20 min; resumable)
cmd = [sys.executable, str(code / 'romanize_offline.py'),
       '--device', 'cuda', '--dtype', 'float16', '--batch-size', '32']
print(' '.join(cmd))
subprocess.run(cmd, cwd=code, check=True)
""")

code("""import subprocess, sys
code = WORK / 'code'
# 2) Romanizer quality against 150 human-written PURUTT references
cmd = [sys.executable, str(code / 'eval_romanizer_qwen.py'),
       '--data', str(WORK / 'data' / 'purutt_eval.json'),
       '--out', '/kaggle/working/outputs/romanizer_purutt.jsonl',
       '--device', 'cuda', '--dtype', 'float16', '--batch-size', '16']
subprocess.run(cmd, cwd=code, check=True)
""")

code("""import subprocess, sys
code = WORK / 'code'
cmd = [sys.executable, str(code / 'run_eval.py'),
       '--model', 'Qwen/Qwen2.5-3B-Instruct', '--bits', '4',
       '--tasks', 'nli,math', '--scripts', 'en,ur,roman', '--prompts', 'direct,cot',
       '--ids-file', str(WORK / 'data' / 'pilot_ids.json'),
       '--out-dir', '/kaggle/working/outputs']
print(' '.join(cmd))
subprocess.run(cmd, cwd=code, check=True)
""")

code("""import subprocess, sys
code = WORK / 'code'
subprocess.run([sys.executable, str(code / 'analyze.py'),
                '--out-dir', '/kaggle/working/outputs',
                '--json-out', '/kaggle/working/outputs/summary.json'], cwd=code, check=True)
""")

code("""import shutil
shutil.make_archive('/kaggle/working/pilot_outputs', 'zip', '/kaggle/working', 'outputs')
shutil.copy('/kaggle/working/urdu/data/items.jsonl', '/kaggle/working/items_roman.jsonl')
print('wrote pilot_outputs.zip and items_roman.jsonl')
""")

md("""**Next: full grid.** If the pilot looks sane, run per model (direct on all items, CoT on the fixed subset,
temperature replicate on 200). Each command resumes from its own JSONL checkpoint:

```
python run_eval.py --model Qwen/Qwen2.5-7B-Instruct --bits 4 --prompts direct
python run_eval.py --model Qwen/Qwen2.5-7B-Instruct --bits 4 --prompts cot --ids-file data/cot_ids.json
python run_eval.py --model Qwen/Qwen2.5-7B-Instruct --bits 4 --prompts direct --ids-file data/temp_ids.json --temperature 0.7 --out-suffix _t07
```

Repeat for `NousResearch/Meta-Llama-3.1-8B-Instruct` (4-bit), `Qwen/Qwen2.5-3B-Instruct` (4-bit and 16-bit),
`unsloth/Llama-3.2-3B-Instruct` (16-bit). Then run `analyze.py` and `make_tables.py`, zip `outputs/`.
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

out = ROOT / "tools" / "kaggle_pilot.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells)")
