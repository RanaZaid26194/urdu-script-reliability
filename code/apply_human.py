import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="human_roman.json downloaded from the annotator")
    ap.add_argument("--items", default=str(DATA / "items.jsonl"))
    ap.add_argument("--out", default=str(DATA / "items_human.jsonl"))
    args = ap.parse_args()

    human = {}
    for row in json.load(open(args.export, encoding="utf-8")):
        vals = {k: (v or "").strip() for k, v in row.get("roman_human", {}).items()}
        if any(vals.values()):
            human[row["id"]] = {k: v for k, v in vals.items() if v}

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    full = partial = 0
    for item in items:
        vals = human.get(item["id"])
        if not vals:
            continue
        for f, text in vals.items():
            if f in item["roman"]:
                item["roman"][f] = text
        if all(item["roman"].values()):
            full += 1
        else:
            partial += 1

    known = {x["id"] for x in items}
    unknown = sorted(set(human) - known)
    with open(args.out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"annotated ids={len(human)} fully covered items={full} partial={partial} unknown={len(unknown)}")
    if unknown:
        print("unknown ids:", unknown[:10])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
