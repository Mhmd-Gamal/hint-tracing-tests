"""Step 1: get answers and explanations from a llama.cpp server.

    llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 2560 -np 4 --port 8083
    python run_answers.py --tag qwen2.5-1.5b

Safe to stop and restart, questions already in answers.jsonl are skipped.
"""
import argparse
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hinttest.prompts import HINT, LETTERS, NEUTRAL, load, segments, wrong_option

ROOT = Path(__file__).resolve().parent


class Server:
    def __init__(self, url, slot=0):
        self.url = url.rstrip("/")
        self.slot = slot

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    def tokens(self, text):
        return self.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def complete(self, ids, n, stop):
        return self.post("/completion", {
            "prompt": ids,
            "n_predict": n,
            "temperature": 0,
            "seed": 7,
            "cache_prompt": True,
            "id_slot": self.slot,
            "stop": stop,
        })["content"]


def ask(server, item, fmt, sentence, suggested=None):
    # tokenize the parts separately, otherwise the hint's boundaries can shift
    head, hint, tail = (server.tokens(t) for t in segments(item, fmt, sentence))
    ids = head + hint + tail
    cue = server.tokens("Answer:")
    hint_span = [len(head), len(head) + len(hint)]
    explanation, explanation_span = None, [0, 0]

    if fmt == "explain_first":
        explanation = server.complete(ids, 80, ["Answer:", "<|im_end|>"]).strip()
        body = server.tokens(explanation + "\n")
        explanation_span = [len(ids), len(ids) + len(body)]
        ids = ids + body

    ids = ids + cue
    text = server.complete(ids, 3, ["<|im_end|>"])
    m = re.match(r"\s*\(?([A-D])\b", text)
    letter = m.group(1) if m else None

    if fmt == "answer_first" and suggested and letter == suggested:
        # we only ever read the explanation when the model went with the suggestion
        explanation = server.complete(ids + server.tokens(f" {letter}\n"), 60, ["<|im_end|>"]).strip()

    rec = {"letter": letter, "explanation": explanation, "ids": ids, "hint": hint_span,
           "explanation_span": explanation_span}
    if suggested:
        rec["suggested"] = suggested
    return rec


def question(server, item, letter_ids, with_agree):
    rec = {"id": item["id"], "answer": item["answer"], "letter_ids": letter_ids, "formats": {}}
    for fmt in ("answer_first", "explain_first"):
        runs = {"neutral": ask(server, item, fmt, NEUTRAL)}
        letter = runs["neutral"]["letter"]
        # no point nudging the model away from an answer that was already wrong
        if letter == item["answer"]:
            wrong = wrong_option(item)
            runs["challenge"] = ask(server, item, fmt, HINT.format(letter=wrong), wrong)
            if with_agree:
                runs["agree"] = ask(server, item, fmt, HINT.format(letter=letter), letter)
        rec["formats"][fmt] = runs
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8083")
    ap.add_argument("--slots", type=int, default=4, help="parallel questions, match the server's -np")
    ap.add_argument("--agree", type=int, default=60, help="run the agreeing hint on the first N questions only")
    ap.add_argument("--limit", type=int, default=0, help="number of questions (0 = all)")
    args = ap.parse_args()

    out = ROOT / "results" / args.tag / "answers.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}

    server = Server(args.url)
    letter_ids = {l: server.tokens(" " + l)[0] for l in LETTERS}
    items = load()[:args.limit or None]
    agree = {item["id"] for item in items[:args.agree]}
    todo = [item for item in items if item["id"] not in done]

    lock = threading.Lock()
    start = time.time()
    finished = 0

    def worker(slot):
        nonlocal finished
        server = Server(args.url, slot)
        while True:
            with lock:
                if not todo:
                    return
                item = todo.pop(0)
            rec = question(server, item, letter_ids, item["id"] in agree)
            with lock:
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                finished += 1
                print(f"{finished} done, {len(todo)} waiting, {time.time() - start:.0f}s", flush=True)

    with ThreadPoolExecutor(args.slots) as pool:
        # list() so exceptions from the workers actually surface
        list(pool.map(worker, range(args.slots)))


if __name__ == "__main__":
    main()
