"""Top-k routed Mixture of Experts FFN.

Each expert is a SwiGLU FFN. The router is a single Dense -> softmax. Each
token picks its top-k experts and combines their outputs weighted by router
probability (re-normalized over the selected k). We add a Switch-Transformer
style load-balancing auxiliary loss via `self.add_loss(...)` so it flows into
`model.losses` automatically.

For training-throughput simplicity we evaluate ALL experts on ALL tokens and
gate by a sparse mask. This is wasteful in raw FLOPs (the point of MoE is to
skip experts) but is the cleanest TF-on-single-GPU approach; on the 4070 Ti's
fixed batch we still gain capacity-per-active-param. Real MoE wins need
distributed dispatch which TF doesn't provide ergonomically without Mesh.
"""
from __future__ import annotations

import tensorflow as tf

from .feedforward import SwiGLUFeedForward


class MoEFeedForward(tf.keras.layers.Layer):
    def __init__(
        self,
        d_model: int,
        ffn_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.0,
        aux_loss_weight: float = 0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.ffn_dim = ffn_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.dropout_rate = dropout
        self.aux_loss_weight = aux_loss_weight
        # Exposed for the visualizer (routing distribution).
        self.last_expert_counts: tf.Tensor | None = None

    def build(self, input_shape):
        self.router = tf.keras.layers.Dense(
            self.num_experts, use_bias=False, name="router"
        )
        self.experts = [
            SwiGLUFeedForward(self.d_model, self.ffn_dim,
                              dropout=self.dropout_rate, name=f"expert_{i}")
            for i in range(self.num_experts)
        ]
        super().build(input_shape)

    def call(self, x, training=False):
        # x: (B, T, D)
        B = tf.shape(x)[0]
        T = tf.shape(x)[1]
        flat = tf.reshape(x, (B * T, self.d_model))                # (N, D)

        # Router logits in float32 for numerical stability.
        logits = tf.cast(self.router(flat), tf.float32)             # (N, E)
        probs = tf.nn.softmax(logits, axis=-1)                      # (N, E)
        topk_vals, topk_idx = tf.math.top_k(probs, k=self.top_k)    # (N, k)
        # Renormalize selected gates so they sum to 1.
        topk_vals = topk_vals / (tf.reduce_sum(topk_vals, axis=-1, keepdims=True)
                                 + 1e-9)

        # Load-balancing aux loss (Switch Transformer eq. 4):
        #   L_aux = E * sum_i (f_i * P_i)
        # where f_i is the fraction of tokens routed to expert i, and P_i is the
        # mean router probability for expert i over the batch.
        # Build f_i from the top-1 assignment.
        top1 = topk_idx[:, 0]                                       # (N,)
        one_hot_top1 = tf.one_hot(top1, depth=self.num_experts,
                                  dtype=tf.float32)                 # (N, E)
        f_i = tf.reduce_mean(one_hot_top1, axis=0)                  # (E,)
        P_i = tf.reduce_mean(probs, axis=0)                         # (E,)
        aux = tf.cast(self.num_experts, tf.float32) * tf.reduce_sum(f_i * P_i)
        self.add_loss(self.aux_loss_weight * aux)
        # Count tokens per expert for visualization.
        self.last_expert_counts = tf.reduce_sum(one_hot_top1, axis=0)

        # Compute every expert on every token then mask by routing.
        # Shape goal: out = sum over selected experts of gate * expert_out.
        # Dense path: stack expert outputs to (E, N, D), then gather + sum.
        expert_outs = tf.stack(
            [e(flat, training=training) for e in self.experts], axis=0
        )                                                          # (E, N, D)

        # For each token, gather the top-k expert outputs.
        # topk_idx: (N, k) -> need to index into expert_outs.
        # Build per-token gather: for k-th choice, take expert_outs[topk_idx[n, k], n].
        n_range = tf.range(tf.shape(flat)[0])
        gathered = []
        for k in range(self.top_k):
            idx = tf.stack([topk_idx[:, k], n_range], axis=1)       # (N, 2)
            gathered.append(tf.gather_nd(expert_outs, idx))         # (N, D)
        stacked = tf.stack(gathered, axis=1)                        # (N, k, D)
        gates = tf.cast(topk_vals[:, :, None], stacked.dtype)       # (N, k, 1)
        combined = tf.reduce_sum(gates * stacked, axis=1)           # (N, D)

        out = tf.reshape(combined, (B, T, self.d_model))
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "d_model": self.d_model, "ffn_dim": self.ffn_dim,
            "num_experts": self.num_experts, "top_k": self.top_k,
            "dropout": self.dropout_rate,
            "aux_loss_weight": self.aux_loss_weight,
        })
        return cfg
