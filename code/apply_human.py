import argparse
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="human_roman.json downloaded from the annotator")
    ap.add_argument("--items", default=str(DATA / "items.jsonl"))
    ap.add_argument("--out", default=str(DATA / "items_human.jsonl"))
    ap.add_argument("--ids", default=str(DATA / "human_ids.json"), help="the 150 ids that should be typed")
    ap.add_argument("--strict", action="store_true", help="stop if any of those ids is missing a typed field")
    args = ap.parse_args()

    human = {}
    for row in json.load(open(args.export, encoding="utf-8")):
        vals = {k: (v or "").strip() for k, v in row.get("roman_human", {}).items()}
        if any(vals.values()):
            human[row["id"]] = {k: v for k, v in vals.items() if v}

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    byid = {x["id"]: x for x in items}
    full = partial = 0
    for item in items:
        vals = human.get(item["id"])
        if not vals:
            continue
        for f, text in vals.items():
            if f in item["roman"]:
                item["roman"][f] = text
        if all(f in vals for f in item["ur"]):  # both fields typed by hand, not just one
            full += 1
        else:
            partial += 1

    unknown = sorted(set(human) - set(byid))
    print(f"annotated ids={len(human)} fully typed={full} partial={partial} unknown={len(unknown)}")
    if unknown:
        print("unknown ids:", unknown[:10])

    if args.strict:
        want = json.load(open(args.ids, encoding="utf-8"))
        bad = [i for i in want if i not in human or any(f not in human[i] for f in byid[i]["ur"])]
        print(f"strict check: {len(want) - len(bad)} of {len(want)} ids fully typed")
        if bad or unknown:
            print("missing or partial:", bad[:20])
            sys.exit(1)

    with open(args.out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
