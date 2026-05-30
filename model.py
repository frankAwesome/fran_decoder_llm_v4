"""
model.py
--------
The full GPT-style decoder.

Architecture per block (Pre-Norm):
    x = x + DropPath(Attention(RMSNorm(x)))
    x = x + DropPath(FFN_or_MoE(RMSNorm(x)))

Embedding weight is tied to the LM head (output logits projection).
"""
from __future__ import annotations

from typing import Optional

import tensorflow as tf

from config import QAConfig
from layers import (
    MoEFeedForward,
    RMSNorm,
    SwiGLUFeedForward,
    build_attention,
)


class DropPath(tf.keras.layers.Layer):
    """Per-sample stochastic depth. Drops the residual branch with prob `rate`."""

    def __init__(self, rate: float, **kwargs):
        super().__init__(**kwargs)
        self.rate = rate

    def call(self, x, training=False):
        if not training or self.rate == 0.0:
            return x
        keep = 1.0 - self.rate
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        mask = tf.cast(tf.random.uniform(shape, dtype=tf.float32) < keep,
                       x.dtype)
        return x * mask / tf.cast(keep, x.dtype)


class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, cfg: QAConfig, layer_idx: int, drop_path_rate: float,
                 use_moe_here: bool, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.use_moe_here = use_moe_here

        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = build_attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        if use_moe_here:
            self.ffn = MoEFeedForward(
                cfg.d_model, cfg.ffn_dim, num_experts=cfg.num_experts,
                top_k=cfg.top_k_experts, dropout=cfg.dropout,
                aux_loss_weight=cfg.moe_aux_loss_weight,
            )
        else:
            self.ffn = SwiGLUFeedForward(cfg.d_model, cfg.ffn_dim,
                                         dropout=cfg.dropout)
        self.dp1 = DropPath(drop_path_rate)
        self.dp2 = DropPath(drop_path_rate)

    def call(self, x, training=False, store_attn: bool = False):
        h = self.norm1(x)
        a = self.attn(h, training=training, store_attn=store_attn)
        x = x + self.dp1(a, training=training)
        h = self.norm2(x)
        f = self.ffn(h, training=training)
        x = x + self.dp2(f, training=training)
        return x


class _TiedLMHead(tf.keras.layers.Layer):
    """Output projection that shares weights with the embedding matrix."""

    def __init__(self, embedding: tf.keras.layers.Embedding, **kwargs):
        super().__init__(**kwargs)
        self.embedding = embedding

    def call(self, x):
        # x: (B, T, D); embedding kernel: (V, D)
        # logits = x @ W^T  -- compute in float32 for loss numerical stability
        w = tf.cast(self.embedding.embeddings, tf.float32)
        return tf.matmul(tf.cast(x, tf.float32), w, transpose_b=True)


class QATransformer(tf.keras.Model):
    """GPT-style decoder. Inputs: int32 token ids (B, T). Outputs: float32 logits."""

    def __init__(self, cfg: QAConfig, **kwargs):
        super().__init__(**kwargs)
        cfg.validate()
        self.cfg = cfg
        self.embedding = tf.keras.layers.Embedding(
            input_dim=cfg.vocab_size, output_dim=cfg.d_model, name="tok_emb",
        )
        self.emb_dropout = tf.keras.layers.Dropout(cfg.dropout)

        # Linearly scale drop_path from 0 -> cfg.drop_path across layers.
        dp_rates = [cfg.drop_path * i / max(1, cfg.n_layers - 1)
                    for i in range(cfg.n_layers)]

        self.blocks = []
        for i in range(cfg.n_layers):
            use_moe = cfg.use_moe and (i % cfg.moe_every_n_layers == 0)
            self.blocks.append(TransformerBlock(
                cfg, layer_idx=i, drop_path_rate=dp_rates[i],
                use_moe_here=use_moe, name=f"block_{i}",
            ))
        self.final_norm = RMSNorm(cfg.d_model)

        if cfg.tie_embeddings:
            self.lm_head = _TiedLMHead(self.embedding)
        else:
            self.lm_head = tf.keras.layers.Dense(cfg.vocab_size, use_bias=False,
                                                  name="lm_head", dtype=tf.float32)

    def call(self, ids, training=False, store_attn: bool = False):
        x = self.embedding(ids)                            # (B, T, D)
        x = self.emb_dropout(x, training=training)
        for blk in self.blocks:
            x = blk(x, training=training, store_attn=store_attn)
        x = self.final_norm(x)
        logits = self.lm_head(x)                           # (B, T, V) float32
        return logits

    # ----------- helpers --------------------------------------------------
    def num_parameters(self) -> int:
        return int(sum(tf.size(v).numpy() for v in self.trainable_variables))

    def attention_weights_from_layers(self, layer_indices):
        out = []
        for i in layer_indices:
            attn = getattr(self.blocks[i].attn, "last_attn", None)
            if attn is not None:
                out.append((i, attn))
        return out
