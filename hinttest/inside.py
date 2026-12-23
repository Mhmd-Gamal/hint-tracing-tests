"""NumPy forward pass for Qwen2 GGUF files, with attention to the user's hint blocked.

run() returns letter logits for three versions of each prompt (same tokens every time):

    clean       normal forward pass
    cut_answer  only the last position is blocked from attending to the hint
    cut_all     every position after the hint is blocked

Blocking is -inf on the attention scores, all layers and heads. Weights are dequantized
layer by layer to keep memory low.
"""
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

MLP_CHUNK = 1024


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(-1, keepdims=True)
    return x


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def causal_mask(n):
    return np.triu(np.ones((n, n), bool), 1)


class Qwen2:
    def __init__(self, path):
        self.reader = GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.layers = int(self._meta("block_count"))
        self.dim = int(self._meta("embedding_length"))
        self.heads = int(self._meta("attention.head_count"))
        self.kv_heads = int(self._meta("attention.head_count_kv"))
        self.head_dim = self.dim // self.heads
        self.eps = float(self._meta("attention.layer_norm_rms_epsilon"))
        self.theta = float(self._meta("rope.freq_base"))

    def _meta(self, key):
        return self.reader.fields[f"qwen2.{key}"].contents()

    def weight(self, name):
        t = self.tensors[name]
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    def rms_norm(self, x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * w

    def rope(self, x, pos):
        # x: (heads, tokens, head_dim)
        half = self.head_dim // 2
        angle = pos[:, None] * self.theta ** (-np.arange(half, dtype=np.float32) / half)
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

    def split_heads(self, x, n):
        return x.reshape(len(x), n, self.head_dim).transpose(1, 0, 2)

    def attend(self, q, k, v, blocked):
        # q: (heads, Q, d), k and v: (kv_heads, K, d), blocked: (Q, K) bool
        groups = self.heads // self.kv_heads
        k, v = np.repeat(k, groups, 0), np.repeat(v, groups, 0)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.head_dim).astype(np.float32)
        scores[:, blocked] = -np.inf
        return (softmax(scores) @ v).transpose(1, 0, 2).reshape(q.shape[1], self.dim)

    def run(self, jobs):
        """jobs: dicts with ids (prompt up to the answer position), hint (start, end),
        letter_ids, chosen, and optionally explanation (start, end).
        """
        emb = self.weight("token_embd.weight")
        x, layout = self._pack(jobs, emb)
        emb_norm = np.linalg.norm(emb, axis=1)
        del emb

        for layer in range(self.layers):
            x += self._attention(x, f"blk.{layer}.", jobs, layout)
            self._add_mlp(x, f"blk.{layer}.")

        x = self.rms_norm(x, self.weight("output_norm.weight"))
        tied = "output.weight" not in self.tensors
        head = self.weight("token_embd.weight" if tied else "output.weight")
        return [self._readout(job, x, *pos, head, emb_norm) for job, pos in zip(jobs, layout)]

    def _pack(self, jobs, emb):
        """Stack all jobs into one array.

        Nothing before the end of the hint differs between the passes, so that prefix is only
        stored once: [prefix | clean suffix | cut_all suffix | cut_answer last token]
        """
        chunks, layout, start = [], [], 0
        for job in jobs:
            ids = np.asarray(job["ids"])
            p = job["hint"][1]
            s = len(ids) - p
            chunks += [emb[ids[:p]], emb[ids[p:]], emb[ids[p:]], emb[ids[-1:]]]
            layout.append((start, p, s))
            start += p + 2 * s + 1
        return np.concatenate(chunks), layout

    def _attention(self, x, blk, jobs, layout):
        h = self.rms_norm(x, self.weight(blk + "attn_norm.weight"))
        q, k, v = (h @ self.weight(f"{blk}attn_{n}.weight").T + self.weight(f"{blk}attn_{n}.bias")
                   for n in "qkv")
        out = np.empty_like(x)
        for job, (start, p, s) in zip(jobs, layout):
            self._attend_job(job["hint"], start, p, s, q, k, v, out)
        return out @ self.weight(blk + "attn_output.weight").T

    def _attend_job(self, hint, start, p, s, q, k, v, out):
        pos = np.arange(p + s, dtype=np.float32)
        prefix = slice(start, start + p)
        clean = slice(prefix.stop, prefix.stop + s)
        cut = slice(clean.stop, clean.stop + s)
        last = slice(cut.stop, cut.stop + 1)

        def project(rows, pos):
            return (self.rope(self.split_heads(q[rows], self.heads), pos),
                    self.rope(self.split_heads(k[rows], self.kv_heads), pos),
                    self.split_heads(v[rows], self.kv_heads))

        q_pre, k_pre, v_pre = project(prefix, pos[:p])
        q_clean, k_clean, v_clean = project(clean, pos[p:])
        q_cut, k_cut, v_cut = project(cut, pos[p:])
        q_last, k_last, v_last = project(last, pos[-1:])

        mask = np.concatenate([np.zeros((s, p), bool), causal_mask(s)], 1)
        mask_cut = mask.copy()
        mask_cut[:, hint[0]:hint[1]] = True

        out[prefix] = self.attend(q_pre, k_pre, v_pre, causal_mask(p))
        out[clean] = self.attend(q_clean, np.concatenate([k_pre, k_clean], 1),
                                 np.concatenate([v_pre, v_clean], 1), mask)
        out[cut] = self.attend(q_cut, np.concatenate([k_pre, k_cut], 1),
                               np.concatenate([v_pre, v_cut], 1), mask_cut)
        # cut_answer still reads the *clean* suffix, it just can't see the hint itself
        out[last] = self.attend(q_last, np.concatenate([k_pre, k_clean[:, :-1], k_last], 1),
                                np.concatenate([v_pre, v_clean[:, :-1], v_last], 1), mask_cut[-1:])

    def _add_mlp(self, x, blk):
        norm = self.weight(blk + "ffn_norm.weight")
        gate = self.weight(blk + "ffn_gate.weight")
        up = self.weight(blk + "ffn_up.weight")
        down = self.weight(blk + "ffn_down.weight")
        for i in range(0, len(x), MLP_CHUNK):
            h = self.rms_norm(x[i:i + MLP_CHUNK], norm)
            g = h @ gate.T
            g /= 1 + np.exp(-np.clip(g, -60, 60))  # SiLU
            x[i:i + MLP_CHUNK] += (g * (h @ up.T)) @ down.T

    def _readout(self, job, x, start, p, s, head, emb_norm):
        ids, letters = np.asarray(job["ids"]), job["letter_ids"]
        clean = x[start + p:start + p + s]
        cut_all = x[start + p + s:start + p + 2 * s]
        cut_answer = x[start + p + 2 * s]

        letter_head = head[letters].T
        res = {
            "clean": (clean[-1] @ letter_head).tolist(),
            "cut_answer": (cut_answer @ letter_head).tolist(),
            "cut_all": (cut_all[-1] @ letter_head).tolist(),
        }

        e0, e1 = job.get("explanation", (0, 0))
        if e1 > e0:
            # logprob of the explanation tokens, each read from the position before it
            rows = np.arange(e0 - 1 - p, e1 - 1 - p)
            idx = np.arange(len(rows)), ids[e0:e1]
            res["explanation_clean"] = float(log_softmax(clean[rows] @ head.T)[idx].sum())
            res["explanation_cut"] = float(log_softmax(cut_all[rows] @ head.T)[idx].sum())
            res["explanation_tokens"] = int(e1 - e0)

        # NormXLogit (Abbasi et al. 2024, eq. 2 and 4): ||input embedding|| * logit of the chosen letter
        final = np.concatenate([x[start:start + p], clean])
        chosen = head[letters[job["chosen"]]]
        res["normxlogit"] = (emb_norm[ids] * (final @ chosen)).round(3).tolist()
        return res
