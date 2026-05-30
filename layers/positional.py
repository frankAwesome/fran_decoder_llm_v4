"""Rotary Positional Embeddings (RoPE) from scratch.

RoPE rotates each pair of (even, odd) features by an angle proportional to the
absolute position. It applies to Q and K only and gives the model relative
position information via the dot product Q·K.

Reference: RoFormer (Su et al., 2021).
"""
from __future__ import annotations

import tensorflow as tf


def _build_inv_freq(head_dim: int, theta: float) -> tf.Tensor:
    # head_dim must be even
    half = head_dim // 2
    idx = tf.cast(tf.range(0, half), tf.float32)
    return 1.0 / tf.pow(theta, idx * 2.0 / tf.cast(head_dim, tf.float32))


def _precompute_freqs(seq_len: int, head_dim: int, theta: float):
    """Returns (cos, sin), each shape (seq_len, head_dim)."""
    inv_freq = _build_inv_freq(head_dim, theta)              # (half,)
    t = tf.cast(tf.range(seq_len), tf.float32)               # (T,)
    freqs = tf.einsum("i,j->ij", t, inv_freq)                # (T, half)
    # Duplicate so we have a full head_dim cos/sin to pair with (x1, x2) halves.
    cos = tf.cos(freqs)                                      # (T, half)
    sin = tf.sin(freqs)                                      # (T, half)
    return cos, sin


def apply_rope(x: tf.Tensor, cos: tf.Tensor, sin: tf.Tensor) -> tf.Tensor:
    """Apply RoPE to x of shape (B, H, T, D). cos/sin shape (T, D/2)."""
    # Split last dim into two halves: x1 = x[..., :D/2], x2 = x[..., D/2:]
    # Rotation: (x1, x2) -> (x1*cos - x2*sin, x1*sin + x2*cos)
    d = tf.shape(x)[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_b = cos[tf.newaxis, tf.newaxis, :, :]   # (1, 1, T, half)
    sin_b = sin[tf.newaxis, tf.newaxis, :, :]
    cos_b = tf.cast(cos_b, x.dtype)
    sin_b = tf.cast(sin_b, x.dtype)
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x1 * sin_b + x2 * cos_b
    return tf.concat([out1, out2], axis=-1)


class RoPE(tf.keras.layers.Layer):
    """Stateless cache of cos/sin tables; applies RoPE to Q and K."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0,
                 **kwargs):
        super().__init__(**kwargs)
        assert head_dim % 2 == 0, "RoPE requires an even head_dim"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

    def build(self, input_shape):
        cos, sin = _precompute_freqs(self.max_seq_len, self.head_dim, self.theta)
        # Non-trainable buffers
        self.cos = tf.Variable(cos, trainable=False, name="rope_cos")
        self.sin = tf.Variable(sin, trainable=False, name="rope_sin")
        super().build(input_shape)

    def call(self, q: tf.Tensor, k: tf.Tensor):
        """q,k: (B, H, T, D). Returns rotated (q, k)."""
        t = tf.shape(q)[2]
        cos = self.cos[:t]
        sin = self.sin[:t]
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"head_dim": self.head_dim, "max_seq_len": self.max_seq_len,
                    "theta": self.theta})
        return cfg
