"""
dataset.py
----------
Download → normalize → tokenize → shard → tf.data.

Each source dataset is mapped into the unified schema {"input": str, "output": str}
by a small adapter function. Sources are subsampled per
`config.max_samples_per_dataset` (configurable) so the merged corpus stays under
the 3-6 hr training budget on a single 16GB GPU. Raw downloads are cached by
HuggingFace under `data_dir/hf_cache/`. Tokenized arrays are saved as numpy
shards under `data_dir/shards/{train,val,test}/`.
"""
from __future__ import annotations

import html
import os
import random
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Tuple

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from config import QAConfig
from tokenizer import PAD_ID, QATokenizer

_WS_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# Adapters: each returns an iterator of (input, output) string pairs.
# ---------------------------------------------------------------------------
def _clean(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _take(stream, n: int) -> Iterator:
    """Take first n items from a (possibly streaming) iterable."""
    for i, x in enumerate(stream):
        if i >= n:
            break
        yield x


def _load_natural_questions(cache_dir: str, n: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    # NQ is huge; use streaming and grab `n` examples.
    ds = load_dataset(
        "google-research-datasets/natural_questions",
        "default", split="train", streaming=True, cache_dir=cache_dir,
    )
    for ex in _take(ds, n * 3):  # over-fetch; many have no short answer
        q = _clean(ex.get("question", {}).get("text", ""))
        ann = ex.get("annotations", {})
        # short answers are spans into the document's tokens
        short_answers = ann.get("short_answers", [])
        doc_tokens = ex.get("document", {}).get("tokens", {}).get("token", [])
        answer = ""
        if short_answers and short_answers[0].get("text"):
            answer = _clean(short_answers[0]["text"][0])
        elif short_answers and doc_tokens:
            sa = short_answers[0]
            if sa.get("start_token") and sa.get("end_token"):
                start = sa["start_token"][0]
                end = sa["end_token"][0]
                answer = _clean(" ".join(doc_tokens[start:end]))
        if q and answer:
            yield q, answer


def _load_trivia_qa(cache_dir: str, n: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset(
        "mandarjoshi/trivia_qa", "rc",
        split="train", streaming=True, cache_dir=cache_dir,
    )
    for ex in _take(ds, n):
        q = _clean(ex.get("question", ""))
        a = ex.get("answer", {}).get("value", "")
        a = _clean(a)
        if q and a:
            yield q, a


def _load_eli5(cache_dir: str, n: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset(
        "eli5_category", split="train",
        streaming=True, cache_dir=cache_dir,
        trust_remote_code=True,
    )
    for ex in _take(ds, n):
        q = _clean(ex.get("title", ""))
        answers = ex.get("answers", {}).get("text", [])
        if not answers:
            continue
        a = _clean(answers[0])
        if q and a:
            yield q, a


def _load_dolly(cache_dir: str, n: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset(
        "databricks/databricks-dolly-15k", split="train",
        cache_dir=cache_dir,
    )
    for ex in _take(ds, n):
        instr = _clean(ex.get("instruction", ""))
        ctx = _clean(ex.get("context", ""))
        inp = f"{instr}\n\nContext: {ctx}" if ctx else instr
        out = _clean(ex.get("response", ""))
        if inp and out:
            yield inp, out


def _load_oasst(cache_dir: str, n: int) -> Iterator[Tuple[str, str]]:
    """Flatten oasst2 conversation tree into (parent_prompter, child_assistant) pairs."""
    from datasets import load_dataset
    ds = load_dataset(
        "OpenAssistant/oasst2", split="train", cache_dir=cache_dir,
        trust_remote_code=True,
    )
    # build id -> example map for parent lookup
    by_id: Dict[str, dict] = {ex["message_id"]: ex for ex in ds}
    count = 0
    for ex in ds:
        if ex.get("role") != "assistant":
            continue
        parent_id = ex.get("parent_id")
        parent = by_id.get(parent_id) if parent_id else None
        if not parent or parent.get("role") != "prompter":
            continue
        q = _clean(parent.get("text", ""))
        a = _clean(ex.get("text", ""))
        if q and a:
            yield q, a
            count += 1
            if count >= n:
                break


ADAPTERS: Dict[str, Callable[[str, int], Iterator[Tuple[str, str]]]] = {
    "natural_questions": _load_natural_questions,
    "trivia_qa": _load_trivia_qa,
    "eli5_category": _load_eli5,
    "dolly_15k": _load_dolly,
    "oasst2": _load_oasst,
}

# Per-source cap override. Natural Questions is enormous and streaming through
# it for 20k+ usable pairs takes hours, so we cap it well below the global
# max_samples_per_dataset. Override here, or set max_samples_per_dataset lower
# globally.
PER_SOURCE_CAP_OVERRIDE: Dict[str, int] = {
    "natural_questions": 1000,
}


# ---------------------------------------------------------------------------
# Merge + split + tokenize
# ---------------------------------------------------------------------------
def collect_pairs(cfg: QAConfig) -> List[Tuple[str, str]]:
    """Pull from every configured source and return a shuffled merged list."""
    cache_dir = str(Path(cfg.data_dir) / "hf_cache")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    pairs: List[Tuple[str, str]] = []
    rng = random.Random(cfg.seed)
    for name in cfg.datasets:
        adapter = ADAPTERS.get(name)
        if adapter is None:
            print(f"[dataset] skipping unknown source: {name}")
            continue
        cap = min(
            cfg.max_samples_per_dataset,
            PER_SOURCE_CAP_OVERRIDE.get(name, cfg.max_samples_per_dataset),
        )
        print(f"[dataset] loading {name} (cap={cap}) ...")
        try:
            taken = list(adapter(cache_dir, cap))
        except Exception as e:
            print(f"[dataset] WARNING: {name} failed: {e!r}")
            taken = []
        print(f"[dataset]   -> {len(taken)} usable pairs")
        pairs.extend(taken)
    rng.shuffle(pairs)
    return pairs


def split_pairs(
    pairs: List[Tuple[str, str]], cfg: QAConfig,
) -> Tuple[List, List, List]:
    n = len(pairs)
    n_train = int(n * cfg.train_frac)
    n_val = int(n * cfg.val_frac)
    train = pairs[:n_train]
    val = pairs[n_train:n_train + n_val]
    test = pairs[n_train + n_val:]
    return train, val, test


def tokenize_to_shards(
    pairs: List[Tuple[str, str]],
    tok: QATokenizer,
    out_dir: str | Path,
    split: str,
    cfg: QAConfig,
) -> int:
    """Tokenize and save .npy shards. Returns total samples written."""
    out = Path(out_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    seq_len = cfg.max_seq_len
    shard_size = cfg.shard_size
    total = 0
    buf = np.zeros((shard_size, seq_len), dtype=np.int32)
    shard_idx = 0
    in_shard = 0
    for q, a in tqdm(pairs, desc=f"tokenize:{split}"):
        ids = tok.encode_qa_pair(q, a, max_length=seq_len)
        ids = tok.pad(ids, seq_len)
        buf[in_shard] = ids
        in_shard += 1
        total += 1
        if in_shard == shard_size:
            np.save(out / f"shard_{shard_idx:05d}.npy", buf[:in_shard])
            shard_idx += 1
            in_shard = 0
            buf = np.zeros((shard_size, seq_len), dtype=np.int32)
    if in_shard > 0:
        np.save(out / f"shard_{shard_idx:05d}.npy", buf[:in_shard])
    return total


def prepare_all(cfg: QAConfig) -> QATokenizer:
    """End-to-end: download, train tokenizer, tokenize, shard."""
    pairs = collect_pairs(cfg)
    if not pairs:
        raise RuntimeError("No QA pairs collected from any source.")
    print(f"[dataset] merged corpus: {len(pairs)} pairs")

    train_pairs, val_pairs, test_pairs = split_pairs(pairs, cfg)
    print(f"[dataset] split: train={len(train_pairs)} val={len(val_pairs)} "
          f"test={len(test_pairs)}")

    # Train tokenizer on the train split text.
    def _text_iter():
        for q, a in train_pairs:
            yield q
            yield a

    tok_path = Path(cfg.tokenizer_dir)
    if (tok_path / "tokenizer.json").exists():
        print(f"[dataset] loading existing tokenizer from {tok_path}")
        tok = QATokenizer.load(tok_path)
    else:
        print(f"[dataset] training BPE tokenizer (vocab={cfg.vocab_size}) ...")
        tok = QATokenizer.train(_text_iter(), vocab_size=cfg.vocab_size)
        tok.save(tok_path)
        print(f"[dataset]   saved tokenizer to {tok_path}")

    shard_root = Path(cfg.data_dir) / "shards"
    for split, items in [("train", train_pairs), ("val", val_pairs),
                         ("test", test_pairs)]:
        n = tokenize_to_shards(items, tok, shard_root, split, cfg)
        print(f"[dataset] wrote {n} samples to {shard_root / split}")

    return tok


# ---------------------------------------------------------------------------
# tf.data pipelines
# ---------------------------------------------------------------------------
def _shard_files(shard_root: Path, split: str) -> List[str]:
    files = sorted((shard_root / split).glob("shard_*.npy"))
    return [str(f) for f in files]


def _gen_from_shards(files: List[str]) -> Iterator[np.ndarray]:
    for f in files:
        arr = np.load(f)
        for row in arr:
            yield row


def build_tf_dataset(
    cfg: QAConfig,
    split: str,
    shuffle: bool,
    drop_remainder: bool,
) -> tf.data.Dataset:
    """Build a (input_ids, target_ids, loss_mask) tf.data.Dataset.

    For next-token LM: input = tokens[:-1], target = tokens[1:], mask out PAD.
    """
    shard_root = Path(cfg.data_dir) / "shards"
    files = _shard_files(shard_root, split)
    if not files:
        raise FileNotFoundError(
            f"No shards under {shard_root / split}. Run --mode prepare first."
        )

    seq_len = cfg.max_seq_len

    def gen():
        for row in _gen_from_shards(files):
            yield row.astype(np.int32)

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
    )

    if shuffle:
        ds = ds.shuffle(buffer_size=8192, seed=cfg.seed,
                        reshuffle_each_iteration=True)

    def split_io(seq):
        inp = seq[:-1]
        tgt = seq[1:]
        mask = tf.cast(tf.not_equal(tgt, PAD_ID), tf.float32)
        return inp, tgt, mask

    ds = ds.map(split_io, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.per_device_batch_size, drop_remainder=drop_remainder)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def token_length_histogram(cfg: QAConfig, split: str = "train") -> np.ndarray:
    """Length of each tokenized example (counting non-PAD tokens). Used by viz."""
    shard_root = Path(cfg.data_dir) / "shards"
    lengths = []
    for f in _shard_files(shard_root, split):
        arr = np.load(f)
        lengths.append((arr != PAD_ID).sum(axis=1))
    if not lengths:
        return np.zeros(0, dtype=np.int32)
    return np.concatenate(lengths)
