"""
visualize.py
------------
Generate every plot listed in the spec:

  plots/loss_curves.png
  plots/lr_schedule.png
  plots/attention_heatmap.png
  plots/token_distribution.png
  plots/gradient_norms.png
  plots/moe_routing.png   (only if MoE enabled)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from config import QAConfig
from dataset import token_length_histogram
from model import QATransformer
from tokenizer import QATokenizer
from train import WarmupCosineSchedule

sns.set_theme(style="whitegrid")
_FIGSIZE = (12, 6)


# ---------------------------------------------------------------------------
def _outpath(cfg: QAConfig, name: str) -> Path:
    p = Path(cfg.plot_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def plot_loss_curves(cfg: QAConfig, history: Dict):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.plot(epochs, history["train_loss"], label="train loss",
            marker="o", color="C0")
    ax.plot(epochs, history["val_loss"], label="val loss",
            marker="o", color="C1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax2 = ax.twinx()
    ax2.plot(epochs, history["val_ppl"], label="val ppl",
             linestyle="--", color="C2")
    ax2.set_ylabel("Perplexity")
    best = history.get("best_epoch", -1)
    if isinstance(best, int) and best >= 0:
        ax.axvline(best + 1, linestyle=":", color="k",
                   label=f"best epoch ({best+1})")
    ax.set_title("Training and Validation Loss")
    ax.legend(loc="upper right")
    ax2.legend(loc="lower right")
    plt.tight_layout()
    p = _outpath(cfg, "loss_curves.png")
    plt.savefig(p, dpi=130)
    plt.close()
    print(f"[viz] wrote {p}")


def plot_lr_schedule(cfg: QAConfig, total_steps: Optional[int] = None):
    if total_steps is None:
        total_steps = max(2000, cfg.warmup_steps * 5)
    sched = WarmupCosineSchedule(
        peak_lr=cfg.peak_lr, min_lr=cfg.min_lr,
        warmup_steps=cfg.warmup_steps, total_steps=total_steps,
    )
    steps = np.arange(total_steps)
    lrs = [float(sched(tf.constant(s, dtype=tf.int32)).numpy()) for s in steps]
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.plot(steps, lrs, color="C3")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Learning rate")
    ax.set_title("Warm-up + Cosine LR Schedule")
    ax.legend(["lr"])
    plt.tight_layout()
    p = _outpath(cfg, "lr_schedule.png")
    plt.savefig(p, dpi=130)
    plt.close()
    print(f"[viz] wrote {p}")


def plot_token_distribution(cfg: QAConfig):
    lens = token_length_histogram(cfg, "train")
    if lens.size == 0:
        print("[viz] no shards yet; skipping token_distribution")
        return
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.hist(lens, bins=60, color="C4")
    ax.set_xlabel("Token length (non-PAD)")
    ax.set_ylabel("Number of samples")
    ax.set_title("Token Length Distribution (train split)")
    ax.legend(["counts"])
    plt.tight_layout()
    p = _outpath(cfg, "token_distribution.png")
    plt.savefig(p, dpi=130)
    plt.close()
    print(f"[viz] wrote {p}")


def plot_gradient_norms(cfg: QAConfig, history: Dict):
    g = history.get("grad_norm", [])
    if not g:
        print("[viz] no gradient norms recorded; skipping")
        return
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.plot(np.arange(len(g)), g, color="C5", linewidth=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Global gradient L2 norm (log)")
    ax.set_title("Gradient Norm per Step")
    ax.legend(["||g||"])
    plt.tight_layout()
    p = _outpath(cfg, "gradient_norms.png")
    plt.savefig(p, dpi=130)
    plt.close()
    print(f"[viz] wrote {p}")


def plot_attention_heatmaps(
    cfg: QAConfig, model: QATransformer, tokenizer: QATokenizer,
    sample_prompt: str = "What is the capital of France?",
):
    # Build a short input and run one forward pass with store_attn=True.
    ids = tokenizer.encode(sample_prompt, add_special=True)
    ids = ids[: min(64, cfg.max_seq_len)]
    x = tf.convert_to_tensor([ids], dtype=tf.int32)
    _ = model(x, training=False, store_attn=True)

    layer_idxs = [0, cfg.n_layers // 2, cfg.n_layers - 1]
    attn_per_layer = model.attention_weights_from_layers(layer_idxs)
    if not attn_per_layer:
        print("[viz] no attention captured; skipping heatmap")
        return

    tok_labels = [tokenizer.decode([t], skip_special=False) for t in ids]
    for li, attn in attn_per_layer:
        attn = attn.numpy()[0]   # (H, T, T)
        h = attn.shape[0]
        cols = min(4, h)
        rows = math.ceil(h / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
        axes = np.atleast_2d(axes).ravel()
        for i in range(h):
            ax = axes[i]
            ax.imshow(attn[i], aspect="auto", cmap="viridis")
            ax.set_title(f"L{li} H{i}", fontsize=9)
            if i % cols == 0:
                ax.set_yticks(range(len(tok_labels)))
                ax.set_yticklabels(tok_labels, fontsize=6)
            else:
                ax.set_yticks([])
            ax.set_xticks(range(len(tok_labels)))
            ax.set_xticklabels(tok_labels, rotation=90, fontsize=6)
        for j in range(h, len(axes)):
            axes[j].axis("off")
        fig.suptitle(f"Attention Heatmaps (layer {li})")
        plt.tight_layout()
        p = _outpath(cfg, f"attention_heatmap_L{li}.png")
        plt.savefig(p, dpi=120)
        plt.close()
        print(f"[viz] wrote {p}")


def plot_moe_routing(cfg: QAConfig, model: QATransformer):
    if not cfg.use_moe:
        return
    counts_per_layer = []
    for i, blk in enumerate(model.blocks):
        ffn = blk.ffn
        c = getattr(ffn, "last_expert_counts", None)
        if c is not None:
            counts_per_layer.append((i, c.numpy()))
    if not counts_per_layer:
        print("[viz] no MoE counts captured; run a forward pass first")
        return
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    width = 0.8 / max(1, len(counts_per_layer))
    for j, (li, counts) in enumerate(counts_per_layer):
        xs = np.arange(len(counts)) + j * width
        ax.bar(xs, counts, width=width, label=f"layer {li}")
    ax.set_xlabel("Expert index")
    ax.set_ylabel("Tokens routed (top-1)")
    ax.set_title("MoE Routing Distribution")
    ax.legend()
    plt.tight_layout()
    p = _outpath(cfg, "moe_routing.png")
    plt.savefig(p, dpi=130)
    plt.close()
    print(f"[viz] wrote {p}")


# ---------------------------------------------------------------------------
def run_visualize(cfg: QAConfig, model: Optional[QATransformer] = None,
                  tokenizer: Optional[QATokenizer] = None):
    hist_path = Path(cfg.output_dir) / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else {
        "train_loss": [], "val_loss": [], "val_ppl": [], "grad_norm": [],
        "best_epoch": -1,
    }
    plot_loss_curves(cfg, history)
    plot_lr_schedule(cfg)
    plot_token_distribution(cfg)
    plot_gradient_norms(cfg, history)
    if model is not None and tokenizer is not None:
        plot_attention_heatmaps(cfg, model, tokenizer)
        plot_moe_routing(cfg, model)
