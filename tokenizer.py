"""
tokenizer.py
------------
Train a 32k-vocab byte-level BPE tokenizer on the merged QA corpus using the
HuggingFace `tokenizers` library, then expose a thin wrapper for encode/decode
with the special tokens our model needs (<pad>, <bos>, <eos>, <unk>, <sep>).

Why HF tokenizers and not SentencePiece? Both work; HF's Rust BPE trains in
minutes on the subsampled corpus and integrates cleanly with tf.data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<sep>"]
PAD_ID, BOS_ID, EOS_ID, UNK_ID, SEP_ID = 0, 1, 2, 3, 4


class QATokenizer:
    """Thin facade over a HF Tokenizer with fixed special-token IDs."""

    def __init__(self, tokenizer: Tokenizer):
        self.tk = tokenizer

    # ---------- training / persistence --------------------------------------
    @classmethod
    def train(
        cls,
        text_iter: Iterable[str],
        vocab_size: int = 32_000,
        min_frequency: int = 2,
    ) -> "QATokenizer":
        tk = Tokenizer(BPE(unk_token="<unk>"))
        tk.pre_tokenizer = ByteLevelPre(add_prefix_space=False)
        tk.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=ByteLevelPre.alphabet(),
            show_progress=True,
        )
        tk.train_from_iterator(text_iter, trainer=trainer)
        tk.post_processor = TemplateProcessing(
            single="<bos> $A <eos>",
            pair="<bos> $A <sep> $B <eos>",
            special_tokens=[
                ("<bos>", BOS_ID), ("<eos>", EOS_ID), ("<sep>", SEP_ID),
            ],
        )
        return cls(tk)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.tk.save(str(d / "tokenizer.json"))
        (d / "special_tokens.json").write_text(json.dumps({
            "pad_id": PAD_ID, "bos_id": BOS_ID, "eos_id": EOS_ID,
            "unk_id": UNK_ID, "sep_id": SEP_ID,
        }, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "QATokenizer":
        tk = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        return cls(tk)

    # ---------- usage --------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def encode(
        self,
        text: str,
        pair: Optional[str] = None,
        max_length: Optional[int] = None,
        add_special: bool = True,
    ) -> List[int]:
        enc = self.tk.encode(text, pair=pair, add_special_tokens=add_special)
        ids = enc.ids
        if max_length is not None and len(ids) > max_length:
            ids = ids[: max_length - 1] + [EOS_ID]
        return ids

    def encode_qa_pair(
        self,
        question: str,
        answer: str,
        max_length: int,
    ) -> List[int]:
        """Encode `<bos> question <sep> answer <eos>`, truncated to max_length."""
        ids = self.encode(question, pair=answer, add_special=True)
        if len(ids) > max_length:
            # keep the bos and the answer tail; drop from question middle
            ids = ids[:max_length - 1] + [EOS_ID]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        return self.tk.decode(ids, skip_special_tokens=skip_special)

    def pad(self, ids: List[int], length: int) -> List[int]:
        if len(ids) >= length:
            return ids[:length]
        return ids + [PAD_ID] * (length - len(ids))
