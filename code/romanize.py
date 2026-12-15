import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "roman_cache.jsonl"
ITEMS = DATA / "items.jsonl"
UA = {"User-Agent": "Mozilla/5.0"}


def key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_cache():
    cache = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    cache[row["h"]] = row["dst"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return cache


def append_cache(h, src, dst):
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"h": h, "src": src, "dst": dst}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def romanize(text, retries=5):
    url = ("https://translate.googleapis.com/translate_a/single"
           "?client=gtx&sl=auto&tl=en&dt=t&dt=rm&q=" + urllib.parse.quote(text))
    delay = 2.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.load(r)
            parts = [p[3] for p in data[0] if p and len(p) > 3 and p[3]]
            return "".join(parts).strip()
        except Exception as exc:
            if attempt == retries - 1:
                print(f"FAIL after {retries}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return ""
            time.sleep(delay)
            delay *= 2
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-ids", help="JSON file with item ids to prioritize")
    ap.add_argument("--max-new", type=int, default=0, help="stop after N new requests (0 = all)")
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    cache = load_cache()
    print(f"items={len(items)} cached_texts={len(cache)}")

    only = None
    if args.only_ids:
        only = set(json.load(open(args.only_ids, encoding="utf-8")))
        order = [x for x in items if x["id"] in only] + [x for x in items if x["id"] not in only]
    else:
        order = items

    todo = []
    seen = set()
    for item in order:
        for field, text in item["ur"].items():
            h = key(text)
            if h in seen:
                continue
            seen.add(h)
            if h not in cache:
                todo.append((h, text, item["id"], field))

    print(f"new requests needed: {len(todo)}")
    if args.dry_run:
        return
    if args.max_new:
        todo = todo[:args.max_new]

    start = time.time()
    ok = fail = 0
    for n, (h, text, item_id, field) in enumerate(todo, 1):
        dst = romanize(text)
        if dst:
            cache[h] = dst
            append_cache(h, text, dst)
            ok += 1
        else:
            fail += 1
        if n % 10 == 0:
            el = time.time() - start
            print(f"{n}/{len(todo)} ok={ok} fail={fail} {el/n:.2f}s/req", flush=True)
        time.sleep(args.sleep)

    for item in items:
        for field, text in item["ur"].items():
            item["roman"][field] = cache.get(key(text), "")
    tmp = ITEMS.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, ITEMS)
    print(f"done ok={ok} fail={fail}; rewrote {ITEMS}")


if __name__ == "__main__":
    main()
