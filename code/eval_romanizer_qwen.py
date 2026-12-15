import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_romanizer import cer, norm, wer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROMPT = ("Write this Urdu text in Roman Urdu (Urdu in Latin letters, the way Pakistanis type it). "
          "Reply with the Roman Urdu only.\n\n{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="zaltahir/qwen3.5-0.8b-urdu-romanizer")
    ap.add_argument("--data", default=str(DATA / "purutt_eval.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "romanizer_purutt.jsonl"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = json.load(open(args.data, encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    print(f"loaded {args.model}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(r["ur"])}],
                                                tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(args.device)
            budget = max(64, max(len(r["ur"]) for r in batch) // 2 + 64)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=budget, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, gen):
                pred = " ".join(text.strip().strip('"').split())
                rec = {"ur": r["ur"], "pred": pred, "ref": r["ref"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n = min(start + args.batch_size, len(rows))
            print(f"{n}/{len(rows)} {(time.time()-t0)/n:.2f}s/item", flush=True)

    cers = [cer(norm(r["ref"]), norm(json.loads(l)["pred"])) for r, l in
            zip(rows, open(args.out, encoding="utf-8"))]
    wers = [wer(norm(r["ref"]), norm(json.loads(l)["pred"])) for r, l in
            zip(rows, open(args.out, encoding="utf-8"))]
    print(f"\nCER mean={statistics.mean(cers):.3f} median={statistics.median(cers):.3f}")
    print(f"WER mean={statistics.mean(wers):.3f} median={statistics.median(wers):.3f}")
    for r, c, l in list(zip(rows, cers, open(args.out, encoding="utf-8")))[:5]:
        p = json.loads(l)["pred"]
        print(f"\nUR : {r['ur'][:90]}\nREF: {r['ref'][:90]}\nGEN: {p[:90]}  (CER {c:.2f})")


if __name__ == "__main__":
    main()
