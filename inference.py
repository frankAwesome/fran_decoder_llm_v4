"""
inference.py
------------
Autoregressive generation: greedy, sampled (temperature + top-k + top-p +
repetition penalty), and beam search.

The model is causal, so for each generation step we re-feed the growing
prefix and read logits at the last position. No KV cache (the spec calls for
clarity over throughput; a cache is a straightforward extension).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import tensorflow as tf

from config import QAConfig
from model import QATransformer
from tokenizer import BOS_ID, EOS_ID, PAD_ID, SEP_ID, QATokenizer


@dataclass
class _BeamHyp:
    tokens: List[int]
    score: float           # cumulative log prob
    finished: bool = False


class QAInference:
    def __init__(self, model: QATransformer, tokenizer: QATokenizer,
                 config: QAConfig):
        self.model = model
        self.tk = tokenizer
        self.cfg = config

    # ------------------------------------------------------------------
    def _prefix_ids(self, prompt: str) -> List[int]:
        """Encode '<bos> prompt <sep>' as the conditioning prefix."""
        ids = self.tk.encode(prompt, add_special=False)
        return [BOS_ID] + ids + [SEP_ID]

    def _logits_for_next(self, ids: List[int]) -> np.ndarray:
        x = tf.convert_to_tensor([ids], dtype=tf.int32)
        # Truncate to max_seq_len from the right (most recent tokens).
        if x.shape[1] > self.cfg.max_seq_len:
            x = x[:, -self.cfg.max_seq_len:]
        logits = self.model(x, training=False)              # (1, T, V)
        return logits.numpy()[0, -1, :].astype(np.float32)  # (V,)

    @staticmethod
    def _apply_repetition_penalty(logits: np.ndarray, prev: List[int],
                                  penalty: float) -> np.ndarray:
        if penalty == 1.0 or not prev:
            return logits
        uniq = set(prev)
        for t in uniq:
            if logits[t] > 0:
                logits[t] = logits[t] / penalty
            else:
                logits[t] = logits[t] * penalty
        return logits

    @staticmethod
    def _top_k_top_p(logits: np.ndarray, top_k: int, top_p: float,
                     temperature: float) -> int:
        if temperature <= 0:
            return int(np.argmax(logits))
        scaled = logits / temperature
        # Top-k filter
        if top_k > 0 and top_k < scaled.shape[0]:
            kth = np.partition(scaled, -top_k)[-top_k]
            scaled = np.where(scaled < kth, -np.inf, scaled)
        # Softmax
        m = np.max(scaled)
        p = np.exp(scaled - m)
        p = p / p.sum()
        # Top-p filter
        if 0.0 < top_p < 1.0:
            order = np.argsort(-p)
            sorted_p = p[order]
            cum = np.cumsum(sorted_p)
            cutoff = int(np.searchsorted(cum, top_p) + 1)
            keep = order[:cutoff]
            mask = np.zeros_like(p)
            mask[keep] = 1.0
            p = p * mask
            p = p / max(p.sum(), 1e-9)
        return int(np.random.choice(len(p), p=p))

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
    ) -> str:
        prefix = self._prefix_ids(prompt)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            ids = prefix + generated
            logits = self._logits_for_next(ids)
            logits = self._apply_repetition_penalty(
                logits, prefix + generated, repetition_penalty)
            if do_sample:
                next_id = self._top_k_top_p(logits, top_k, top_p, temperature)
            else:
                next_id = int(np.argmax(logits))
            if next_id in (EOS_ID, PAD_ID):
                break
            generated.append(next_id)
        return self.tk.decode(generated, skip_special=True)

    def greedy(self, prompt: str, max_new_tokens: int = 200) -> str:
        return self.generate(
            prompt, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=1.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0,
        )

    # ------------------------------------------------------------------
    def beam_search(self, prompt: str, num_beams: int = 4,
                    max_new_tokens: int = 200,
                    length_penalty: float = 1.0) -> str:
        prefix = self._prefix_ids(prompt)
        beams: List[_BeamHyp] = [_BeamHyp(tokens=[], score=0.0)]
        for _ in range(max_new_tokens):
            if all(b.finished for b in beams):
                break
            candidates: List[_BeamHyp] = []
            for b in beams:
                if b.finished:
                    candidates.append(b)
                    continue
                logits = self._logits_for_next(prefix + b.tokens)
                log_probs = logits - _logsumexp(logits)
                top_ids = np.argpartition(-log_probs, num_beams)[:num_beams]
                for tid in top_ids:
                    new_tokens = b.tokens + [int(tid)]
                    new_score = b.score + float(log_probs[tid])
                    finished = (tid == EOS_ID)
                    candidates.append(_BeamHyp(new_tokens, new_score, finished))
            # length-penalized sort
            def _norm(h: _BeamHyp):
                lp = ((5.0 + len(h.tokens)) / 6.0) ** length_penalty
                return h.score / lp
            candidates.sort(key=_norm, reverse=True)
            beams = candidates[:num_beams]
        best = beams[0]
        toks = best.tokens
        if toks and toks[-1] == EOS_ID:
            toks = toks[:-1]
        return self.tk.decode(toks, skip_special=True)


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.exp(x - m).sum()))
