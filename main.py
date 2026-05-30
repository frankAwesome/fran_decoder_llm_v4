"""
main.py
-------
Entry point. Examples:

    # one-shot end-to-end
    python main.py --mode prepare
    python main.py --mode train
    python main.py --mode evaluate --checkpoint outputs/checkpoints/best.weights.h5
    python main.py --mode inference --checkpoint outputs/checkpoints/best.weights.h5
    python main.py --mode visualize --checkpoint outputs/checkpoints/best.weights.h5
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Quieter TF logs unless caller wants them.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import tensorflow as tf

from config import QAConfig
from tokenizer import QATokenizer

SEED = 42

TEST_PROMPTS = [
    "What is the capital of France and why is it historically significant?",
    "Explain how neural networks learn in simple terms.",
    "What causes lightning during a thunderstorm?",
    "How does the immune system fight a virus?",
    "What is the difference between RAM and storage?",
]


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _assert_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[WARN] No GPU visible to TensorFlow. Running on CPU will be "
              "orders of magnitude slower. On native Windows, TF >= 2.11 has "
              "no GPU support — use WSL2 (see README.md).", file=sys.stderr)
        return
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    details = tf.config.experimental.get_device_details(gpus[0])
    print(f"[GPU] {details.get('device_name', 'unknown')}; "
          f"{len(gpus)} device(s) available")


def _load_cfg(args) -> QAConfig:
    if args.config and Path(args.config).exists():
        cfg = QAConfig.from_json(args.config)
    else:
        cfg = QAConfig()
    # CLI overrides
    if args.batch_size is not None:
        cfg.per_device_batch_size = args.batch_size
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_samples is not None:
        cfg.max_samples_per_dataset = args.max_samples
    if args.use_moe:
        cfg.use_moe = True
    if args.attention is not None:
        cfg.attention_kind = args.attention
    cfg.validate()
    return cfg


def _build_model(cfg: QAConfig, checkpoint: Optional[str]):
    from model import QATransformer
    model = QATransformer(cfg)
    # Build with a dummy forward pass so weights exist before loading.
    dummy = tf.zeros((1, min(16, cfg.max_seq_len - 1)), dtype=tf.int32)
    _ = model(dummy, training=False)
    if checkpoint and Path(checkpoint).exists():
        print(f"[main] loading weights from {checkpoint}")
        model.load_weights(checkpoint)
    return model


# ---------------------------------------------------------------------------
def run_inference_tests(cfg: QAConfig, checkpoint: Optional[str]):
    from inference import QAInference

    tok = QATokenizer.load(cfg.tokenizer_dir)
    model = _build_model(cfg, checkpoint)
    qa = QAInference(model, tok, cfg)

    out_path = Path(cfg.output_dir) / "inference_results.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print(f"\n----- Prompt {i}: {prompt}")
        greedy = qa.greedy(prompt, max_new_tokens=cfg.gen_max_new_tokens)
        sampled = qa.generate(
            prompt, max_new_tokens=cfg.gen_max_new_tokens,
            temperature=cfg.gen_temperature, top_p=cfg.gen_top_p,
            top_k=cfg.gen_top_k, repetition_penalty=cfg.gen_rep_penalty,
            do_sample=True,
        )
        beam = qa.beam_search(prompt, num_beams=cfg.beam_size,
                              max_new_tokens=cfg.gen_max_new_tokens)
        for name, out in (("greedy", greedy), ("top-p", sampled),
                          ("beam", beam)):
            block = f"\n[{name}] {out}"
            print(block)
            lines.append(block)
        lines.append("\n" + "=" * 80)
    out_path.write_text(f"PROMPTS AND OUTPUTS\n{'=' * 80}\n" +
                        "\n".join(f"\nPrompt: {p}" for p in TEST_PROMPTS) +
                        "\n" + "=" * 80 + "\n".join(lines))
    print(f"\n[main] wrote {out_path}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["prepare", "train", "inference",
                             "evaluate", "visualize", "all"])
    ap.add_argument("--config", default=None,
                    help="Path to a config.json (else uses defaults).")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/best.weights.h5")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="Override max_samples_per_dataset.")
    ap.add_argument("--use-moe", action="store_true")
    ap.add_argument("--attention", choices=["mha", "gqa", "flash"], default=None)
    args = ap.parse_args()

    _seed_everything(SEED)
    _assert_gpu()
    cfg = _load_cfg(args)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    cfg.to_json(Path(cfg.output_dir) / "active_config.json")

    if args.mode in ("prepare", "all"):
        from dataset import prepare_all
        prepare_all(cfg)
        if args.mode == "prepare":
            return

    if args.mode in ("train", "all"):
        from train import run_training
        model, trainer = run_training(cfg)
        # auto-run visualization after training
        from visualize import run_visualize
        tok = QATokenizer.load(cfg.tokenizer_dir)
        run_visualize(cfg, model=model, tokenizer=tok)
        if args.mode == "train":
            return

    if args.mode in ("evaluate", "all"):
        from evaluate import evaluate_all
        tok = QATokenizer.load(cfg.tokenizer_dir)
        model = _build_model(cfg, args.checkpoint)
        evaluate_all(model, tok, cfg)
        if args.mode == "evaluate":
            return

    if args.mode == "inference":
        run_inference_tests(cfg, args.checkpoint)
        return

    if args.mode == "visualize":
        from visualize import run_visualize
        tok = QATokenizer.load(cfg.tokenizer_dir) \
            if Path(cfg.tokenizer_dir, "tokenizer.json").exists() else None
        model = _build_model(cfg, args.checkpoint) if tok else None
        run_visualize(cfg, model=model, tokenizer=tok)
        return

    if args.mode == "all":
        run_inference_tests(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
