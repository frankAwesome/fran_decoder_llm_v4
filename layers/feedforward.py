"""SwiGLU feed-forward block.

FFN(x) = (SiLU(W1 x) ⊙ W3 x) W2

Used by PaLM, Llama, Mistral. The gate (W1) and value (W3) projections expand
to `ffn_dim`; the down projection (W2) returns to `d_model`. No bias terms.
"""
from __future__ import annotations

import tensorflow as tf


class SwiGLUFeedForward(tf.keras.layers.Layer):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.ffn_dim = ffn_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.w_gate = tf.keras.layers.Dense(self.ffn_dim, use_bias=False,
                                            name="w_gate")
        self.w_up = tf.keras.layers.Dense(self.ffn_dim, use_bias=False,
                                          name="w_up")
        self.w_down = tf.keras.layers.Dense(self.d_model, use_bias=False,
                                            name="w_down")
        self.drop = tf.keras.layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=False):
        gate = tf.nn.silu(self.w_gate(x))
        up = self.w_up(x)
        h = gate * up
        h = self.w_down(h)
        return self.drop(h, training=training)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"d_model": self.d_model, "ffn_dim": self.ffn_dim,
                    "dropout": self.dropout_rate})
        return cfg
