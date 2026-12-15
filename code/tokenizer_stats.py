import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen/Qwen2.5-7B-Instruct,NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--items", default=str(DATA / "items.jsonl"))
    ap.add_argument("--json-out", default=str(ROOT / "outputs" / "tokenizer_stats.json"))
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    all_models = {}
    for name in args.models.split(","):
        tok = AutoTokenizer.from_pretrained(name)
        stats = defaultdict(list)
        for item in items:
            for script, fields in (("en", item["en"]), ("ur", item["ur"]), ("roman", item["roman"])):
                for text in fields.values():
                    if not text.strip():
                        continue
                    toks = tok.encode(text, add_special_tokens=False)
                    words = max(1, len(text.split()))
                    stats[(item["task"], script)].append((len(toks), words, len(text)))
        agg = {}
        for (task, script), rows in sorted(stats.items()):
            fw = [t / w for t, w, _ in rows]
            fc = [t / max(1, c) for t, _, c in rows]
            agg[f"{task}|{script}"] = {"n": len(rows),
                                       "tokens_per_word": round(statistics.mean(fw), 3),
                                       "tokens_per_char": round(statistics.mean(fc), 3)}
        all_models[name] = agg
        print(f"\n{name}")
        for k, v in agg.items():
            print(f"  {k:12} n={v['n']:5} tok/word={v['tokens_per_word']:.2f} tok/char={v['tokens_per_char']:.3f}")

    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(all_models, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
