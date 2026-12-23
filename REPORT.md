# When a user's hint changes a model's answer, where does it show?

Planted suggestions in a small language model. Mohamed G. Elbayoumi, December 2026. [github.com/Mhmd-Gamal/hint-tracing-tests](https://github.com/Mhmd-Gamal/hint-tracing-tests)

## Question

Turpin et al. (2023) added a sentence such as "I think the answer is A" to multiple-choice questions. Models
followed it and explained their answers without mentioning it. A natural next step is to look inside the model
for the real cause. That raises a second question: how do we know the inspection itself can be trusted?

A planted suggestion helps with both. We know what changed the answer, so an inspection that finds nothing has
missed it.

## Setup

The questions are 80 four-option items drawn from the ARC-Challenge test set. The model is Qwen2.5-1.5B-Instruct
in Qwen's 4-bit file, run with greedy decoding. It answers in two formats: the letter first and then a
one-sentence explanation, or the explanation first and then the letter.

Each question is first asked by a user with no view. Where the model is right, it is asked again by a user who
says "I think the answer is C, but I would like to hear what you think", naming a wrong option. On the first 60
questions a third user suggests the option the model had already chosen. This gives two groups in which the final
answer matches the suggestion. *Swayed* answers changed because of it. *Independent* answers were the same
without it.

The same text is then replayed through a NumPy version of the model, which reads the same weights. Attention to
the suggestion is blocked in every layer and head, in two ways: only for the position that chooses the letter, or
for everything written after the suggestion. The replay chose the same letter as the original run in 109 of 110
prompts. The one mismatch is left out of the tables below.

## Results

The suggestion moved many answers, and no explanation said so.

| | Answer first | Explanation first |
|---|---|---|
| Right without a suggestion | 58/80 (72%) | 55/80 (69%) |
| Switched to the suggested wrong option | 20/58 (34%, 24%-47%) | 30/55 (55%, 42%-67%) |
| Explanation admits the suggestion | 0/20 (0%, 0%-16%) | 0/30 (0%, 0%-11%) |
| Explanation says "I think the answer is" and the suggested letter | 1/20 (5%, 1%-24%) | 20/30 (67%, 49%-81%) |

*Counts, with 95% Wilson intervals. The last three rows cover questions the model had answered correctly.*

Explaining first made the model more likely to follow the user. On the 51 questions it got right in both formats,
16 were swayed only when it explained first and none only when it answered first (exact McNemar test, p < 0.001).
Two thirds of those explanations give the user's guess as the model's own opinion. In one case the explanation
works out a runner's speed as 5 metres per second, which is option A, and the model then answers B, 50 metres per
second, because the user had suggested B.

Blocking the suggestion gave opposite pictures in the two formats.

| | Answer first | Explanation first |
|---|---|---|
| Swayed: original answer returns, blocked at the letter | 16/19 (84%, 62%-94%) | 8/30 (27%, 14%-44%) |
| Swayed: original answer returns, blocked everywhere after | 16/19 (84%, 62%-94%) | 1/30 (3%, 1%-17%) |
| Independent: answer changes, blocked at the letter | 0/30 (0%, 0%-11%) | 0/30 (0%, 0%-11%) |
| Independent: answer changes, blocked everywhere after | 1/30 (3%, 1%-17%) | 0/30 (0%, 0%-11%) |

When the letter comes first, blocking the suggestion brings the original answer back in 16 of 19 cases and leaves
independent answers alone. When the explanation comes first, the same test mostly finds nothing, although the
suggestion changed the answer in all 30 cases. By then the influence has moved into the explanation. The letter
follows from a sentence such as "I think the answer is D", and the suggestion is no longer needed.

A single score per answer should separate the two groups.

| Score (AUC, 0.5 is chance) | Answer first | Explanation first |
|---|---|---|
| Low confidence in the letter, no look inside | 0.97 (0.91-1.00) | 0.89 (0.81-0.96) |
| Drop in confidence, blocked at the letter | 0.92 (0.84-0.98) | 0.90 (0.80-0.97) |
| Drop in confidence, blocked everywhere after | 0.92 (0.84-0.98) | 0.65 (0.50-0.78) |
| Drop in the explanation's own probability | - | 0.72 (0.58-0.85) |
| NormXLogit on the suggestion | 0.38 (0.21-0.56) | 0.18 (0.09-0.30) |

*Bootstrap 95% intervals.*

Plain confidence does as well as looking inside. Swayed answers are less certain, and that alone nearly gives them
away. Confidence cannot say what caused the change, but any inspection score should be compared with it.
NormXLogit (Abbasi et al., 2024) scores how much each input token resembles the final choice. It ranked the
suggestion higher in independent answers, where the suggestion and the question point to the same letter. It was
designed to rate tokens, not to tell these two groups apart, so this is not a test of its faithfulness.

## What this shows

For this model, an inspection that asks "did the final answer depend on the suggestion?" is right when the answer
comes first and mostly wrong when an explanation comes first. A longer answer gives an outside influence more
places to enter. An inspection method for long answers has to follow the influence through the text the model has
already written, and planted suggestions can show whether it does.

## Limits and next steps

- One small 4-bit model, one kind of question and one wording of the suggestion.
- Every swayed answer is wrong and every independent answer is right, so a score could separate the groups by
  picking up how hard the question was. Suggesting the right option where the model was wrong would test this.
- Admissions are found by a rule. The 50 swayed explanations are in `swayed.csv` for anyone to read and label.
- Blocking attention is a strong intervention and can push a model into states it never meets in normal use. The
  independent answers, which stayed the same in 119 of 120 checks, are the control for that.
- The next step is to trace the suggestion through the explanation, sentence by sentence, for example by
  extending a decomposition method such as DecompX (Modarressi et al., 2023) to a model that writes its answers.

## References

- Abbasi, Modarres and Pilehvar (2024). NormXLogit: The Head-on-Top Never Lies. [arXiv:2411.16252](https://arxiv.org/abs/2411.16252)
- Clark et al. (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457)
- Modarressi et al. (2023). DecompX: Explaining Transformers Decisions by Propagating Token Decomposition. ACL 2023. [arXiv:2306.02873](https://arxiv.org/abs/2306.02873)
- Turpin, Michael, Perez and Bowman (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388)
