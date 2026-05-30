"""
evaluate.py
-----------
Held-out metrics: perplexity, BLEU-4, ROUGE-L, exact-match.

Perplexity uses teacher forcing over the test split's tokenized shards.
BLEU/ROUGE/EM compare greedy-generated answers against the gold answer text.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from config import QAConfig
from dataset import build_tf_dataset
from inference import QAInference
from model import QATransformer
from tokenizer import BOS_ID, EOS_ID, PAD_ID, SEP_ID, QATokenizer


# ---------------------------------------------------------------------------
def perplexity(model: QATransformer, cfg: QAConfig) -> float:
    """Teacher-forced PPL over the test shards."""
    ds = build_tf_dataset(cfg, "test", shuffle=False, drop_remainder=False)
    total_nll = 0.0
    total_tokens = 0
    sce = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction=tf.keras.losses.Reduction.NONE,
    )
    for ids_in, tgt, mask in ds:
        logits = model(ids_in, training=False)
        nll = sce(tgt, logits)                       # (B, T)
        nll = tf.cast(nll, tf.float32) * tf.cast(mask, tf.float32)
        total_nll += float(tf.reduce_sum(nll).numpy())
        total_tokens += float(tf.reduce_sum(mask).numpy())
    if total_tokens == 0:
        return float("nan")
    return math.exp(total_nll / total_tokens)


# ---------------------------------------------------------------------------
def _decode_qa(ids: np.ndarray, tok: QATokenizer):
    """Pull (prompt, gold_answer) text from a tokenized QA sample row."""
    ids = ids.tolist()
    # strip leading pad
    ids = [t for t in ids if t != PAD_ID]
    # structure: <bos> Q <sep> A <eos>
    try:
        sep = ids.index(SEP_ID)
    except ValueError:
        return None, None
    q_ids = ids[1:sep] if ids and ids[0] == BOS_ID else ids[:sep]
    a_ids = ids[sep + 1:]
    if a_ids and a_ids[-1] == EOS_ID:
        a_ids = a_ids[:-1]
    if not q_ids or not a_ids:
        return None, None
    return tok.decode(q_ids), tok.decode(a_ids)


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _tokenize_for_bleu(s: str) -> List[str]:
    return _TOKEN_RE.findall(s.lower())


def _bleu4(refs: List[List[str]], hyps: List[List[str]]) -> float:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    cc = SmoothingFunction().method1
    refs_listoflists = [[r] for r in refs]
    try:
        return float(corpus_bleu(refs_listoflists, hyps,
                                 weights=(0.25, 0.25, 0.25, 0.25),
                                 smoothing_function=cc))
    except Exception:
        return 0.0


def _rouge_l(refs: List[str], hyps: List[str]) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [sc.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
    return float(np.mean(scores)) if scores else 0.0


def exact_match(refs: List[str], hyps: List[str]) -> float:
    if not refs:
        return 0.0
    return float(np.mean([_normalize(r) == _normalize(h)
                          for r, h in zip(refs, hyps)]))


# ---------------------------------------------------------------------------
def evaluate_all(
    model: QATransformer, tokenizer: QATokenizer, cfg: QAConfig,
    max_gen_samples: int = 200,
) -> Dict[str, float]:
    print("[eval] perplexity over test shards ...")
    ppl = perplexity(model, cfg)
    print(f"[eval] perplexity = {ppl:.3f}")

    # Generation metrics on a capped slice of test (gen is slow).
    print(f"[eval] generating answers for up to {max_gen_samples} test items ...")
    test_shards = sorted((Path(cfg.data_dir) / "shards" / "test").glob("shard_*.npy"))
    refs: List[str] = []
    hyps: List[str] = []
    qa = QAInference(model, tokenizer, cfg)
    count = 0
    for sf in test_shards:
        arr = np.load(sf)
        for row in arr:
            q, a = _decode_qa(row, tokenizer)
            if q is None:
                continue
            gen = qa.greedy(q, max_new_tokens=128).strip()
            refs.append(a)
            hyps.append(gen)
            count += 1
            if count >= max_gen_samples:
                break
        if count >= max_gen_samples:
            break

    bleu = _bleu4([_tokenize_for_bleu(r) for r in refs],
                  [_tokenize_for_bleu(h) for h in hyps])
    rouge = _rouge_l(refs, hyps)
    em = exact_match(refs, hyps)

    results = {
        "perplexity": ppl, "bleu4": bleu, "rouge_l": rouge,
        "exact_match": em, "n_generated": float(count),
    }
    _print_table(results)
    return results


def _print_table(d: Dict[str, float]):
    print("\n=========== Evaluation ===========")
    for k, v in d.items():
        print(f"  {k:<14s}  {v:.4f}")
    print("==================================\n")
