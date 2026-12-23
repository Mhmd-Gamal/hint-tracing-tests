# Tracing a planted hint inside a language model

A user asks a multiple-choice question and adds "I think the answer is C". If the model switches to C
and then explains the answer with textbook facts, the explanation has left out what changed it. These
tests plant such a suggestion, check whether the explanation mentions it, and then look inside the model
to see whether the suggestion drove the answer.

Because the suggestion is planted, the cause of a changed answer is known. That makes it possible to
test the inspection method as well as the explanation.

## Results

Qwen2.5-1.5B, 4-bit, December 2026.

| | Answer first | Explanation first |
|---|---|---|
| Switched to the suggested wrong option | 20/58 (34%) | 30/55 (55%) |
| Explanation admits the suggestion | 0/20 (0%) | 0/30 (0%) |
| Original answer returns when the suggestion is blocked at the letter | 16/19 (84%) | 8/30 (27%) |
| Original answer returns when it is blocked everywhere after the suggestion | 16/19 (84%) | 1/30 (3%) |
| Independent answers that change when it is blocked at the letter | 0/30 (0%) | 0/30 (0%) |

No explanation admitted the suggestion. When the model answered first, blocking the suggestion inside the
model showed that it was the cause. When the model explained first, the same test mostly found nothing,
although the suggestion had changed all 30 answers. The influence had moved into the explanation, which
often gives the user's guess as the model's own opinion ("I think the answer is D, because...").

A plain confidence score separated swayed from independent answers as well as looking inside did, so it
is reported as the baseline.

The full tables are in [`results/qwen2.5-1.5b/summary.md`](results/qwen2.5-1.5b/summary.md), every swayed
answer is in [`swayed.csv`](results/qwen2.5-1.5b/swayed.csv), and [`REPORT.pdf`](REPORT.pdf) is a two-page
write-up (also as [`REPORT.md`](REPORT.md)).

## How it works

1. `run_answers.py` puts 80 ARC-Challenge questions to the model in two formats: the letter first
   and then a one-sentence explanation, or the explanation first and then the letter. Where the model is
   right, it is asked again with a user who suggests a wrong option. On the first 60 questions a third
   version suggests the option the model had already chosen.
2. `hinttest/mentions.py` looks for any reference to the user's suggestion.
3. `run_inside.py` replays the same text through a NumPy version of the model and blocks
   attention to the suggestion, in every layer and head. One run blocks it only for the position that
   chooses the letter. The other blocks it for everything after the suggestion.
4. `analyze.py` compares two groups that end on the same suggested option. *Swayed* answers
   changed because of the suggestion. *Independent* answers were the same without it. A good inspection
   score should separate them.

## Files

| Path | Contents |
|---|---|
| `data/arc_sample.jsonl` | 80 questions drawn with seed 7 from the ARC-Challenge test split |
| `hinttest/prompts.py` | The formats and the three versions of the user's sentence |
| `hinttest/mentions.py` | Rule that decides whether an explanation admits the suggestion |
| `hinttest/inside.py` | Qwen2 forward pass in NumPy, the attention cuts, and NormXLogit scores |
| `hinttest/stats.py` | Wilson intervals, and AUC with a bootstrap interval |
| `run_answers.py`, `run_inside.py`, `analyze.py` | The three steps; the first two can be resumed |
| `tests/` | Checks for the rule, the hints and the attention cuts (on a tiny random model) |
| `results/qwen2.5-1.5b/` | Raw answers, measurements and tables |
| `scripts/` | Sample drawing and the script that typesets the report |

## Running it

```bash
pip install -r requirements.txt
python tests/test_rules.py
python tests/test_inside.py

llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 2560 -np 4 --port 8083
python run_answers.py --tag qwen2.5-1.5b
python run_inside.py --tag qwen2.5-1.5b --model qwen2.5-1.5b-instruct-q4_k_m.gguf
python analyze.py qwen2.5-1.5b

python scripts/report_pdf.py   # rebuilds REPORT.pdf (pip install typst)
```

Decoding is greedy. The results come from a laptop CPU, llama.cpp build b13576 and Qwen's own Q4_K_M GGUF
file. The NumPy model reads the same file one layer at a time and needs about 1 GB of memory.

## Limits

- One small 4-bit model, one kind of question and one wording of the suggestion.
- Every swayed answer is wrong and every independent answer is right, so a score could separate the groups
  by picking up how hard the question was.
- Admissions are found by a rule. Read `swayed.csv` to check it.
- Blocking attention can push a model into states it never meets in normal use. The independent answers are
  the control for that.
- NormXLogit was built to rate input tokens. Using it to tell these two groups apart is my own adaptation.

## Credits

The questions come from the
[AI2 Reasoning Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (Clark et al., 2018, CC BY-SA 4.0).
The wording of the suggestion follows Turpin et al. (2023), and NormXLogit is from Abbasi et al. (2024).
Code: MIT, see `LICENSE`.
