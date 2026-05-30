"""
config.py
---------
Single source of truth for every hyperparameter and runtime knob.

`QAConfig` is a frozen-ish dataclass with JSON load/save helpers so a run can be
reproduced from a saved config.json alongside the weights.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class QAConfig:
    # ---- Model architecture -------------------------------------------------
    vocab_size: int = 32_000
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4              # GQA: must divide n_heads
    n_layers: int = 12
    ffn_dim: int = 2048              # SwiGLU effective; ~ 4*d_model * 2/3
    max_seq_len: int = 512
    dropout: float = 0.1
    attn_dropout: float = 0.0
    drop_path: float = 0.05          # stochastic depth max rate
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True
    attention_kind: str = "gqa"      # "mha" | "gqa" | "flash"
    flash_chunk: int = 128           # chunk size for chunked attention path

    # ---- Mixture of Experts (optional) -------------------------------------
    use_moe: bool = False
    num_experts: int = 8
    top_k_experts: int = 2
    moe_aux_loss_weight: float = 0.01
    moe_every_n_layers: int = 2      # only replace FFN with MoE every Nth block

    # ---- Training ----------------------------------------------------------
    per_device_batch_size: int = 16
    grad_accum_steps: int = 4
    epochs: int = 3
    peak_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 2_000
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    grad_clip_norm: float = 1.0
    mixed_precision: bool = True
    seed: int = 42

    # ---- Data --------------------------------------------------------------
    datasets: List[str] = field(default_factory=lambda: [
        "natural_questions", "trivia_qa", "eli5_category",
        "dolly_15k", "oasst2",
    ])
    max_samples_per_dataset: int = 20_000   # default => ~100k merged pairs
    train_frac: float = 0.95
    val_frac: float = 0.03                  # test_frac is the remainder
    data_dir: str = "data"
    shard_size: int = 50_000                # samples per tfrecord shard

    # ---- I/O ---------------------------------------------------------------
    output_dir: str = "outputs"
    checkpoint_dir: str = "outputs/checkpoints"
    log_dir: str = "outputs/logs"
    plot_dir: str = "plots"
    tokenizer_dir: str = "outputs/tokenizer"

    # ---- Inference defaults ------------------------------------------------
    gen_max_new_tokens: int = 200
    gen_temperature: float = 0.7
    gen_top_p: float = 0.9
    gen_top_k: int = 50
    gen_rep_penalty: float = 1.1
    beam_size: int = 4

    # ------------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------------
    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "QAConfig":
        data = json.loads(Path(path).read_text())
        return cls(**data)

    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must divide n_heads"
        return self.d_model // self.n_heads

    def validate(self) -> None:
        assert self.n_heads % self.n_kv_heads == 0, \
            "n_heads must be a multiple of n_kv_heads (GQA)"
        assert self.attention_kind in ("mha", "gqa", "flash")
        assert 0.0 <= self.train_frac < 1.0
        assert 0.0 <= self.val_frac < 1.0
        assert self.train_frac + self.val_frac < 1.0
        if self.use_moe:
            assert self.top_k_experts <= self.num_experts


DEFAULT_CONFIG = QAConfig()
