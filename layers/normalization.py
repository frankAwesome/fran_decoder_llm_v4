"""RMSNorm — root-mean-square layer normalization (no mean centering, no bias).

Used by Llama, PaLM, etc. as a Pre-Norm. Mathematically:
    y = x / sqrt(mean(x^2) + eps) * gamma
"""
from __future__ import annotations

import tensorflow as tf


class RMSNorm(tf.keras.layers.Layer):
    def __init__(self, dim: int, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.eps = eps

    def build(self, input_shape):
        self.gamma = self.add_weight(
            name="gamma",
            shape=(self.dim,),
            initializer="ones",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        # Compute in float32 for numerical stability under mixed precision.
        orig_dtype = x.dtype
        x32 = tf.cast(x, tf.float32)
        var = tf.reduce_mean(tf.square(x32), axis=-1, keepdims=True)
        x32 = x32 * tf.math.rsqrt(var + self.eps)
        out = x32 * tf.cast(self.gamma, tf.float32)
        return tf.cast(out, orig_dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"dim": self.dim, "eps": self.eps})
        return cfg
