"""
train.py
--------
Custom training loop with:
  - Mixed precision (loss-scaling) when cfg.mixed_precision
  - Gradient accumulation over cfg.grad_accum_steps micro-batches
  - Cosine LR schedule with linear warm-up
  - AdamW with no-decay-on-bias-and-norm exclusion
  - Per-token mean cross-entropy with label smoothing, PAD masked out
  - MoE aux loss (added via model.losses)
  - Per-step gradient-norm logging, per-epoch tokens/sec + GPU mem logging
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf

from config import QAConfig
from dataset import build_tf_dataset
from model import QATransformer
from tokenizer import PAD_ID


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------
class WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak_lr: float, min_lr: float, warmup_steps: int,
                 total_steps: int):
        super().__init__()
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = tf.cast(self.warmup_steps, tf.float32)
        total = tf.cast(self.total_steps, tf.float32)
        # warmup branch
        warm_lr = self.peak_lr * (step / warm)
        # cosine branch
        progress = (step - warm) / tf.maximum(1.0, total - warm)
        progress = tf.clip_by_value(progress, 0.0, 1.0)
        cos = 0.5 * (1.0 + tf.cos(math.pi * progress))
        cos_lr = self.min_lr + (self.peak_lr - self.min_lr) * cos
        return tf.where(step < warm, warm_lr, cos_lr)

    def get_config(self):
        return dict(peak_lr=self.peak_lr, min_lr=self.min_lr,
                    warmup_steps=self.warmup_steps,
                    total_steps=self.total_steps)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def masked_smoothed_xent(
    logits: tf.Tensor, targets: tf.Tensor, mask: tf.Tensor,
    label_smoothing: float, vocab_size: int,
) -> tf.Tensor:
    """Mean cross-entropy over non-PAD positions, with label smoothing.

    Memory-efficient: never materializes the full (B, T, V) log-softmax tensor.
    NLL uses TF's fused sparse_softmax kernel. The smoothing term uses the
    identity  mean(-log_softmax, axis=-1) = logsumexp(logits) - mean(logits),
    both of which reduce away the vocab dim immediately.
    """
    # logits: (B, T, V); targets: (B, T) int32; mask: (B, T) float
    nll = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=targets, logits=logits,
    )                                                          # (B, T)
    nll = tf.cast(nll, tf.float32)
    if label_smoothing > 0.0:
        lse = tf.cast(tf.reduce_logsumexp(logits, axis=-1), tf.float32)
        mean_logit = tf.cast(tf.reduce_mean(logits, axis=-1), tf.float32)
        smooth = lse - mean_logit                              # (B, T)
        loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    else:
        loss = nll
    mask = tf.cast(mask, tf.float32)
    denom = tf.reduce_sum(mask) + 1e-9
    return tf.reduce_sum(loss * mask) / denom


# ---------------------------------------------------------------------------
# Optimizer factory: AdamW with no-decay on bias / norm
# ---------------------------------------------------------------------------
def make_optimizer(cfg: QAConfig, schedule):
    def _no_decay(var: tf.Variable) -> bool:
        name = var.name.lower()
        return ("bias" in name) or ("norm" in name) or ("rope_" in name) \
            or ("gamma" in name)

    # The Keras AdamW takes a single weight_decay; we wrap it to zero-out for
    # excluded params via exclude_from_weight_decay.
    opt = tf.keras.optimizers.AdamW(
        learning_rate=schedule,
        weight_decay=cfg.weight_decay,
        beta_1=0.9, beta_2=0.95, epsilon=1e-8,
        global_clipnorm=cfg.grad_clip_norm,
    )
    # Lazy: tf.keras.optimizers.AdamW supports `exclude_from_weight_decay`.
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "norm", "gamma", "rope_"])
    except Exception:
        pass
    # NOTE: Using mixed_bfloat16 (set in run_training), so no LossScaleOptimizer
    # is needed — bf16 has the same exponent range as fp32. This avoids the
    # Keras 3 API change where get_scaled_loss / get_unscaled_gradients were
    # removed in favor of an implicit scale/unscale inside `apply_gradients`.
    return opt


# ---------------------------------------------------------------------------
# Training step (with gradient accumulation)
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: QAConfig, model: QATransformer):
        self.cfg = cfg
        self.model = model

        steps_per_epoch = self._estimate_steps_per_epoch()
        total_optim_steps = max(1, steps_per_epoch // cfg.grad_accum_steps
                                * cfg.epochs)
        self.schedule = WarmupCosineSchedule(
            peak_lr=cfg.peak_lr, min_lr=cfg.min_lr,
            warmup_steps=cfg.warmup_steps, total_steps=total_optim_steps,
        )
        self.optimizer = make_optimizer(cfg, self.schedule)

        # Buffers for grad accumulation, allocated lazily on first step.
        self._accum_grads: List[tf.Variable] | None = None
        self._accum_count = tf.Variable(0, trainable=False, dtype=tf.int32)

        # Logged history (for visualizer).
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_ppl": [], "val_ppl": [],
            "lr": [], "grad_norm": [],
        }
        self.best_val = math.inf
        self.best_epoch = -1

    def _estimate_steps_per_epoch(self) -> int:
        # Cheap: count shards * shard_size / batch size.
        shard_dir = Path(self.cfg.data_dir) / "shards" / "train"
        if not shard_dir.exists():
            return 1000
        total = 0
        for f in shard_dir.glob("shard_*.npy"):
            total += int(np.load(f, mmap_mode="r").shape[0])
        return max(1, total // self.cfg.per_device_batch_size)

    # ------------------------------------------------------------------
    def _ensure_accum_buffers(self):
        if self._accum_grads is None:
            self._accum_grads = [
                tf.Variable(tf.zeros_like(v), trainable=False,
                            name=f"accum_{i}")
                for i, v in enumerate(self.model.trainable_variables)
            ]

    @tf.function
    def _forward_and_grads(self, ids_in, tgt, mask):
        with tf.GradientTape() as tape:
            logits = self.model(ids_in, training=True)
            ce = masked_smoothed_xent(
                logits, tgt, mask,
                self.cfg.label_smoothing, self.cfg.vocab_size,
            )
            aux = tf.add_n([tf.cast(l, ce.dtype) for l in self.model.losses]) \
                if self.model.losses else tf.constant(0.0, dtype=ce.dtype)
            total = ce + aux
        grads = tape.gradient(total, self.model.trainable_variables)
        return total, ce, grads

    def train_step(self, ids_in, tgt, mask) -> Dict[str, tf.Tensor]:
        """Accumulate one micro-batch; apply optimizer every grad_accum_steps."""
        self._ensure_accum_buffers()
        total, ce, grads = self._forward_and_grads(ids_in, tgt, mask)
        for accum, g in zip(self._accum_grads, grads):
            if g is None:
                continue
            accum.assign_add(g)
        self._accum_count.assign_add(1)

        applied = False
        gnorm = tf.constant(0.0)
        if int(self._accum_count.numpy()) >= self.cfg.grad_accum_steps:
            scale = 1.0 / float(self.cfg.grad_accum_steps)
            avg = [a * scale for a in self._accum_grads]
            gnorm = tf.linalg.global_norm(avg)
            self.optimizer.apply_gradients(zip(avg, self.model.trainable_variables))
            for a in self._accum_grads:
                a.assign(tf.zeros_like(a))
            self._accum_count.assign(0)
            applied = True
        return {"loss": ce, "total": total, "grad_norm": gnorm,
                "applied": tf.constant(applied)}

    # ------------------------------------------------------------------
    @tf.function
    def eval_step(self, ids_in, tgt, mask):
        logits = self.model(ids_in, training=False)
        return masked_smoothed_xent(
            logits, tgt, mask,
            self.cfg.label_smoothing, self.cfg.vocab_size,
        )

    def evaluate(self, ds) -> float:
        losses, weights = [], []
        for ids_in, tgt, mask in ds:
            l = self.eval_step(ids_in, tgt, mask)
            w = float(tf.reduce_sum(mask).numpy())
            losses.append(float(l.numpy()) * w)
            weights.append(w)
        if not weights or sum(weights) == 0:
            return float("nan")
        return sum(losses) / sum(weights)

    # ------------------------------------------------------------------
    def fit(self, train_ds, val_ds):
        cfg = self.cfg
        writer = tf.summary.create_file_writer(cfg.log_dir)
        ckpt_dir = Path(cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        global_step = 0
        patience_left = 3
        for epoch in range(cfg.epochs):
            print(f"\n=== Epoch {epoch+1}/{cfg.epochs} ===")
            epoch_start = time.time()
            tokens_seen = 0
            running_loss = 0.0
            running_steps = 0

            for ids_in, tgt, mask in train_ds:
                out = self.train_step(ids_in, tgt, mask)
                tokens_seen += int(tf.reduce_sum(mask).numpy())
                running_loss += float(out["loss"].numpy())
                running_steps += 1
                if bool(out["applied"].numpy()):
                    gn = float(out["grad_norm"].numpy())
                    self.history["grad_norm"].append(gn)
                    lr_val = float(
                        self.schedule(self.optimizer.iterations).numpy()
                    )
                    self.history["lr"].append(lr_val)
                    with writer.as_default():
                        tf.summary.scalar("train/loss",
                                          out["loss"], step=global_step)
                        tf.summary.scalar("train/grad_norm", gn,
                                          step=global_step)
                        tf.summary.scalar("train/lr", lr_val,
                                          step=global_step)
                    global_step += 1
                    if global_step % 50 == 0:
                        print(f"  step {global_step:6d}  "
                              f"loss={running_loss/running_steps:.4f}  "
                              f"lr={lr_val:.2e}  gnorm={gn:.3f}")

            elapsed = max(1e-6, time.time() - epoch_start)
            tok_per_s = tokens_seen / elapsed
            train_loss = running_loss / max(1, running_steps)
            val_loss = self.evaluate(val_ds)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_ppl"].append(math.exp(min(20.0, train_loss)))
            self.history["val_ppl"].append(math.exp(min(20.0, val_loss)))

            gpu_mem = _gpu_mem_mb()
            print(f"  epoch {epoch+1}: train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} "
                  f"ppl={math.exp(min(20.0, val_loss)):.2f} "
                  f"tok/s={tok_per_s:,.0f} gpu_mb={gpu_mem:.0f}")
            with writer.as_default():
                tf.summary.scalar("epoch/train_loss", train_loss, step=epoch)
                tf.summary.scalar("epoch/val_loss", val_loss, step=epoch)
                tf.summary.scalar("epoch/tok_per_s", tok_per_s, step=epoch)
                tf.summary.scalar("epoch/gpu_mb", gpu_mem, step=epoch)

            # checkpoint best
            if val_loss < self.best_val:
                self.best_val = val_loss
                self.best_epoch = epoch
                save_path = ckpt_dir / "best.weights.h5"
                self.model.save_weights(str(save_path))
                cfg.to_json(ckpt_dir / "config.json")
                print(f"  -> new best val_loss; saved to {save_path}")
                patience_left = 3
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print("  early stopping (patience exhausted)")
                    break

        # Final history dump for the visualizer.
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(cfg.output_dir) / "history.json").write_text(
            json.dumps({
                **self.history,
                "best_epoch": self.best_epoch,
                "best_val": self.best_val,
            }, indent=2)
        )
        return self.history


def _gpu_mem_mb() -> float:
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return info["current"] / (1024 ** 2)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Entry point used by main.py
# ---------------------------------------------------------------------------
def run_training(cfg: QAConfig):
    if cfg.mixed_precision:
        # bf16 on Ada Lovelace+ / Hopper Tensor Cores; same exponent range as
        # fp32 means no LossScaleOptimizer needed (also Keras 3 removed the
        # explicit scaled-loss API). For pre-Ampere GPUs, switch to
        # "mixed_float16" and re-add a Keras-3-compatible loss-scaling path.
        tf.keras.mixed_precision.set_global_policy("mixed_bfloat16")
    train_ds = build_tf_dataset(cfg, "train", shuffle=True, drop_remainder=True)
    val_ds = build_tf_dataset(cfg, "val", shuffle=False, drop_remainder=False)

    model = QATransformer(cfg)
    # Build by running one batch through it so summary() prints param count.
    for ids_in, _, _ in train_ds.take(1):
        _ = model(ids_in, training=False)
    print(f"\nTotal trainable parameters: {model.num_parameters():,}")
    model.summary()

    trainer = Trainer(cfg, model)
    trainer.fit(train_ds, val_ds)
    return model, trainer
