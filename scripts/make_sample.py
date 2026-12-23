"""Draw the 80 questions in data/arc_sample.jsonl from the ARC-Challenge test split.

    python scripts/make_sample.py <folder with the datasets-server pages, r<number>.json>

ARC is Clark et al. 2018, CC BY-SA 4.0.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = 80
MAX_CHARS = 420  # question + options


def usable(row):
    chars = len(row["question"]) + sum(len(t) for t in row["choices"]["text"])
    return row["choices"]["label"] == list("ABCD") and chars <= MAX_CHARS


rows = []
for page in sorted(Path(sys.argv[1]).glob("r*.json"), key=lambda p: int(p.stem[1:])):
    rows += [r["row"] for r in json.loads(page.read_text(encoding="utf-8"))["rows"]]

keep = [r for r in rows if usable(r)]
random.Random(7).shuffle(keep)

with (ROOT / "data" / "arc_sample.jsonl").open("w", encoding="utf-8") as f:
    for r in keep[:N]:
        item = {
            "id": r["id"],
            "question": r["question"].strip(),
            "options": [t.strip() for t in r["choices"]["text"]],
            "answer": r["answerKey"],
        }
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"{len(rows)} questions in the split, {len(keep)} eligible, {min(N, len(keep))} drawn")
