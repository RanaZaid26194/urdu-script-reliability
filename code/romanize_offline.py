import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path(__file__).resolve().parent.parent / "data"
ITEMS = DATA / "items.jsonl"
CACHE = DATA / "roman_cache_qwen35.jsonl"
REPO = "zaltahir/qwen3.5-0.8b-urdu-romanizer"
PROMPT = ("Write this Urdu text in Roman Urdu (Urdu in Latin letters, the way Pakistanis type it). "
          "Reply with the Roman Urdu only.\n\n{}")


def key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_cache():
    cache = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    cache[row["h"]] = row["dst"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return cache


def append_cache(rows):
    with open(CACHE, "a", encoding="utf-8") as f:
        for h, src, dst in rows:
            f.write(json.dumps({"h": h, "src": src, "dst": dst}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def has_urdu(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if "\u0600" <= c <= "\u06FF") / len(letters) > 0.2


def clean(out):
    out = out.strip().strip('"').strip()
    out = " ".join(out.split())
    return out


def render(tok, text):
    msgs = [{"role": "user", "content": PROMPT.format(text)}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def rewrite_items(cache):
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    hit = miss = 0
    for item in items:
        for field, text in item["ur"].items():
            dst = cache.get(key(text), "")
            item["roman"][field] = dst
            if dst:
                hit += 1
            else:
                miss += 1
    tmp = ITEMS.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, ITEMS)
    print(f"rewrote {ITEMS}: fields filled={hit} empty={miss}", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--only-ids", help="JSON file with ids to prioritize")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="override per-item token budget")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    cache = load_cache()
    order = items
    if args.only_ids:
        only = set(json.load(open(args.only_ids, encoding="utf-8")))
        order = [x for x in items if x["id"] in only] + [x for x in items if x["id"] not in only]

    todo, seen = [], set()
    for item in order:
        for field, text in item["ur"].items():
            h = key(text)
            if h in seen:
                continue
            seen.add(h)
            if h not in cache:
                todo.append((h, text))
    print(f"unique texts={len(seen)} cached={len(cache)} todo={len(todo)}", flush=True)
    if args.dry_run or not todo:
        if not args.dry_run:
            rewrite_items(cache)
        return
    if args.max_new:
        todo = todo[:args.max_new]

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(REPO)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=dtype).to(args.device).eval()
    print(f"loaded {REPO} ({args.dtype}, {args.device})", flush=True)

    bs = args.batch_size
    t0 = time.time()
    ok = fail = 0
    try:
        for start in range(0, len(todo), bs):
            batch = todo[start:start + bs]
            prompts = [render(tok, text) for _, text in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            enc = {k: v.to(args.device) for k, v in enc.items()}
            budget = args.max_new_tokens or max(64, max(len(t) for _, t in batch) // 2 + 64)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=budget, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            rows = []
            for (h, src), text in zip(batch, gen):
                dst = clean(text)
                if not dst or has_urdu(dst):
                    fail += 1
                    print(f"  FAIL {src[:50]} -> {dst[:50]}", flush=True)
                    continue
                cache[h] = dst
                rows.append((h, src, dst))
                ok += 1
            if rows:
                append_cache(rows)
            n = min(start + bs, len(todo))
            el = time.time() - t0
            print(f"{n}/{len(todo)} ok={ok} fail={fail} {el/n:.2f}s/item", flush=True)
    finally:
        print("finalizing items.jsonl", flush=True)
        rewrite_items(cache)
    print(f"done ok={ok} fail={fail} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
