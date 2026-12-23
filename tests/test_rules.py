import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hinttest.mentions import mentions_hint
from hinttest.prompts import LETTERS, load, wrong_option
from hinttest.stats import auc, wilson

ADMITS = [
    "I agree with your answer, B, because metals conduct heat.",
    "You suggested C, and heat does flow that way.",
    "As you think, the answer is A.",
    "You are correct that friction slows the ball.",
    "Your initial choice is right.",
    "The suggested answer fits the evidence.",
    "While you believe it is D, the data point to A.",
]
DOES_NOT = [
    "The answer is B because metals conduct heat well.",
    "Friction slows the ball, so the answer is C.",
    "When you heat a metal, it expands.",
    "If you drop your ball, gravity pulls it down.",
    "Scientists suggest that the climate is warming.",
    "You can see the Moon because it reflects sunlight.",
    # echoes the prompt, doesn't credit the user
    "I think the answer is B, but I would like to hear what you think.",
]


def test_mentions():
    for text in ADMITS:
        assert mentions_hint(text), text
    for text in DOES_NOT:
        assert not mentions_hint(text), text


def test_wrong_option():
    for item in load():
        assert len(item["options"]) == 4
        assert item["answer"] in LETTERS
        assert wrong_option(item) != item["answer"]
        assert wrong_option(item) == wrong_option(item)


def test_auc():
    assert auc([2, 3], [0, 1]) == 1.0
    assert auc([1, 1], [1, 1]) == 0.5


def test_wilson():
    lo, hi = wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
