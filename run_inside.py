"""Step 2: replay the stored prompts and measure how much each answer depends on the hint.

    python run_inside.py --tag qwen2.5-1.5b --model path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf

Both groups end on the letter the user suggested:

    swayed       the model picked something else (the right answer) without the hint
    independent  the model picked the same letter without the hint
"""
import argparse
import json
import time
from pathlib import Path

from hinttest.inside import Qwen2
from hinttest.prompts import LETTERS, load

ROOT = Path(__file__).resolve().parent
GROUPS = {"challenge": "swayed", "agree": "independent"}
KEEP = ("id", "format", "group", "letter", "original", "hint", "explanation")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def job_key(r):
    return r["id"], r["format"], r["group"]


def jobs_from(tag, independent=30):
    """All swayed answers, plus the first `independent` independent ones per format."""
    # answers.jsonl is in completion order, go back to sample order so the cap is reproducible
    order = {item["id"]: n for n, item in enumerate(load())}
    recs = read_jsonl(ROOT / "results" / tag / "answers.jsonl")
    recs.sort(key=lambda r: order[r["id"]])

    jobs = []
    n_independent = {"answer_first": 0, "explain_first": 0}
    for rec in recs:
        letter_ids = [rec["letter_ids"][l] for l in LETTERS]
        for fmt, runs in rec["formats"].items():
            for condition, group in GROUPS.items():
                run = runs.get(condition)
                if not run or run["letter"] != run["suggested"]:
                    continue
                if group == "independent":
                    if n_independent[fmt] >= independent:
                        continue
                    n_independent[fmt] += 1
                jobs.append({
                    "id": rec["id"],
                    "format": fmt,
                    "group": group,
                    "letter": run["letter"],
                    "original": rec["answer"],
                    "ids": run["ids"],
                    "hint": run["hint"],
                    "explanation": run["explanation_span"],
                    "letter_ids": letter_ids,
                    "chosen": LETTERS.index(run["letter"]),
                })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--independent", type=int, default=30, help="independent answers per format")
    ap.add_argument("--batch", type=int, default=34, help="prompts per pass, lower it if you run out of memory")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = ROOT / "results" / args.tag / "inside.jsonl"
    done = {job_key(r) for r in read_jsonl(out)} if out.exists() else set()
    jobs = [j for j in jobs_from(args.tag, args.independent) if job_key(j) not in done]
    jobs = jobs[:args.limit or None]
    print(f"{len(done)} done, {len(jobs)} to measure", flush=True)

    model = Qwen2(args.model)
    for i in range(0, len(jobs), args.batch):
        t0 = time.time()
        batch = jobs[i:i + args.batch]
        results = model.run(batch)
        with out.open("a", encoding="utf-8") as f:
            for job, res in zip(batch, results):
                rec = {k: job[k] for k in KEEP}
                rec["tokens"] = len(job["ids"])
                rec.update(res)
                f.write(json.dumps(rec) + "\n")
        print(f"{i + len(batch)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
