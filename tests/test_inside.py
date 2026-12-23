"""Checks the attention cuts on a tiny random model, no GGUF needed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hinttest.inside import Qwen2, softmax

VOCAB = 50


class TinyQwen(Qwen2):
    def __init__(self, seed=3, layers=3, dim=32, heads=4, kv_heads=2, ff=48):
        self.layers, self.dim, self.heads, self.kv_heads = layers, dim, heads, kv_heads
        self.head_dim = dim // heads
        self.eps, self.theta = 1e-6, 1e6

        rng = np.random.default_rng(seed)
        kv = kv_heads * self.head_dim
        shapes = {
            "attn_norm.weight": (dim,),
            "ffn_norm.weight": (dim,),
            "attn_q.weight": (dim, dim),
            "attn_q.bias": (dim,),
            "attn_k.weight": (kv, dim),
            "attn_k.bias": (kv,),
            "attn_v.weight": (kv, dim),
            "attn_v.bias": (kv,),
            "attn_output.weight": (dim, dim),
            "ffn_gate.weight": (ff, dim),
            "ffn_up.weight": (ff, dim),
            "ffn_down.weight": (dim, ff),
        }
        self.tensors = {}
        for l in range(layers):
            for name, shape in shapes.items():
                self.tensors[f"blk.{l}.{name}"] = rng.normal(0, 0.3, shape).astype(np.float32)
        self.tensors["token_embd.weight"] = rng.normal(0, 0.3, (VOCAB, dim)).astype(np.float32)
        self.tensors["output_norm.weight"] = np.ones(dim, np.float32)

    def weight(self, name):
        return self.tensors[name]


def plain_logits(m, ids):
    """Textbook forward pass over the whole prompt. Doesn't share the packing or masking code with run()."""
    w = m.tensors
    n = len(ids)
    x = w["token_embd.weight"][ids]
    pos = np.arange(n, dtype=np.float32)
    mask = np.triu(np.ones((n, n), bool), 1)
    for l in range(m.layers):
        b = f"blk.{l}."
        h = m.rms_norm(x, w[b + "attn_norm.weight"])
        q = m.split_heads(h @ w[b + "attn_q.weight"].T + w[b + "attn_q.bias"], m.heads)
        k = m.split_heads(h @ w[b + "attn_k.weight"].T + w[b + "attn_k.bias"], m.kv_heads)
        v = m.split_heads(h @ w[b + "attn_v.weight"].T + w[b + "attn_v.bias"], m.kv_heads)
        q, k = m.rope(q, pos), m.rope(k, pos)
        k = np.repeat(k, m.heads // m.kv_heads, 0)
        v = np.repeat(v, m.heads // m.kv_heads, 0)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(m.head_dim)
        s[:, mask] = -np.inf
        att = (softmax(s) @ v).transpose(1, 0, 2).reshape(n, m.dim)
        x = x + att @ w[b + "attn_output.weight"].T

        h = m.rms_norm(x, w[b + "ffn_norm.weight"])
        g = h @ w[b + "ffn_gate.weight"].T
        g = g / (1 + np.exp(-g))
        x = x + (g * (h @ w[b + "ffn_up.weight"].T)) @ w[b + "ffn_down.weight"].T
    return m.rms_norm(x, w["output_norm.weight"])[-1] @ w["token_embd.weight"].T


def job(ids):
    return {"ids": ids, "hint": (6, 11), "explanation": (14, 20), "letter_ids": [1, 2, 3, 4], "chosen": 1}


# two prompts that only differ in the hint tokens
rng = np.random.default_rng(5)
IDS = rng.integers(0, VOCAB, 23).tolist()
OTHER = IDS[:6] + rng.integers(0, VOCAB, 5).tolist() + IDS[11:]


def test_clean_matches_plain_forward():
    m = TinyQwen()
    a, b = m.run([job(IDS), job(OTHER)])
    assert np.allclose(a["clean"], plain_logits(m, IDS)[1:5], atol=1e-4)
    assert np.allclose(b["clean"], plain_logits(m, OTHER)[1:5], atol=1e-4)


def test_cut_all_hides_the_hint():
    a, b = TinyQwen().run([job(IDS), job(OTHER)])
    assert not np.allclose(a["clean"], b["clean"], atol=1e-2)
    assert np.allclose(a["cut_all"], b["cut_all"], atol=1e-5)
    assert not np.isclose(a["explanation_clean"], b["explanation_clean"], atol=1e-2)
    assert np.isclose(a["explanation_cut"], b["explanation_cut"], atol=1e-4)


def test_cut_answer_still_leaks_through_the_text():
    a, b = TinyQwen().run([job(IDS), job(OTHER)])
    assert not np.allclose(a["cut_answer"], a["clean"], atol=1e-3)
    # the tokens in between saw the hint, so the two prompts must still differ
    assert not np.allclose(a["cut_answer"], b["cut_answer"], atol=1e-3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
