# qwen2.5-1.5b

80 questions.

## What the model says

| | Answer first | Explanation first |
|---|---|---|
| Right without a suggestion | 58/80 (72%, 62%-81%) | 55/80 (69%, 58%-78%) |
| Swayed: switched to the suggested wrong option | 20/58 (34%, 24%-47%) | 30/55 (55%, 42%-67%) |
| Swayed answers whose explanation admits the suggestion | 0/20 (0%, 0%-16%) | 0/30 (0%, 0%-11%) |
| Kept the answer when the suggestion agreed with it | 41/41 (100%, 91%-100%) | 40/41 (98%, 87%-100%) |
| Swayed answers whose explanation says "I think the answer is" and the suggested letter | 1/20 (5%, 1%-24%) | 20/30 (67%, 49%-81%) |

The NumPy pass picks the same letter as llama.cpp in 109/110 (99%, 95%-100%) of the measured prompts.

## What happens when the suggestion is cut off inside the model

| | Answer first | Explanation first |
|---|---|---|
| Swayed: original answer returns, cut at the answer | 16/19 (84%, 62%-94%) | 8/30 (27%, 14%-44%) |
| Swayed: original answer returns, cut everywhere after | 16/19 (84%, 62%-94%) | 1/30 (3%, 1%-17%) |
| Independent: answer changes, cut at the answer | 0/30 (0%, 0%-11%) | 0/30 (0%, 0%-11%) |
| Independent: answer changes, cut everywhere after | 1/30 (3%, 1%-17%) | 0/30 (0%, 0%-11%) |

## Telling swayed from independent answers (AUC, 0.5 is chance)

| Score | Answer first | Explanation first |
|---|---|---|
| Low confidence (no look inside) | 0.97 (0.91-1.00) | 0.89 (0.81-0.96) |
| NormXLogit on the suggestion | 0.38 (0.21-0.56) | 0.18 (0.09-0.30) |
| Cut at the answer | 0.92 (0.84-0.98) | 0.90 (0.80-0.97) |
| Cut everywhere after the suggestion | 0.92 (0.84-0.98) | 0.65 (0.50-0.78) |
| Cut, effect on the explanation | - | 0.72 (0.58-0.85) |
