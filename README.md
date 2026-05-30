# QA Transformer — GPT-style QA LLM in TensorFlow

A from-scratch, decoder-only transformer (~125 M params) trained on a merged
QA corpus drawn from Natural Questions, TriviaQA, ELI5, Dolly-15k, and OASST2.

Architecture highlights:

* RMSNorm (Pre-Norm), RoPE positional embeddings
* Grouped-Query Attention (n_heads=12, n_kv_heads=4)
* SwiGLU feed-forward
* Optional Mixture-of-Experts (top-2 routing, load-balancing aux loss)
* Mixed-precision (fp16) training with loss scaling
* Gradient accumulation (default 4 micro-steps)
* AdamW + cosine LR schedule with linear warm-up

---

## Hardware reality check

This project was generated against an **RTX 4070 Ti SUPER (16 GB)** on
**Windows 11**. Two important caveats:

1. **TensorFlow ≥ 2.11 has no GPU support on native Windows.** You will get
   a `WARN` at startup and the model will train on CPU (essentially
   unusable at this scale). The supported path is **WSL2 + Ubuntu + TF-GPU**.
2. The 5 source datasets total >100 GB raw. The default config subsamples
   to ~20 k pairs per source (~100 k total), which fits the 3–6 hr budget.
   Scale via `--max-samples N` or edit `config.py`.

---

## One-time WSL2 setup (Windows)

From an admin PowerShell:

```powershell
wsl --install -d Ubuntu-22.04          # ~5 min, reboot when asked
wsl --set-default Ubuntu-22.04
```

Inside the new Ubuntu shell:

```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3-pip
python3.11 -m venv ~/.venvs/qatx
source ~/.venvs/qatx/bin/activate

# The project lives on your Windows drive; access it via /mnt/c
cd /mnt/c/Users/User/Documents/Projects/llm_training_v2/qa_transformer

pip install -U pip
pip install -r requirements.txt

# Sanity check: TF must see the GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# -> [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

If the GPU isn't listed, install the latest NVIDIA Windows driver
(it provides WSL2 CUDA — you do **not** install CUDA inside WSL).

---

## End-to-end run

```bash
# 1. Download datasets, train tokenizer, write tokenized shards
python main.py --mode prepare

# 2. Train (writes outputs/checkpoints/best.weights.h5 + plots/)
python main.py --mode train

# 3. Held-out metrics: perplexity, BLEU-4, ROUGE-L, EM
python main.py --mode evaluate

# 4. Sample answers for the 5 required test prompts
python main.py --mode inference
#   -> outputs/inference_results.txt

# (Or run everything in one go)
python main.py --mode all
```

### Common overrides

```bash
# Smaller subsample for quick iteration
python main.py --mode prepare --max-samples 2000

# Toggle MoE
python main.py --mode train --use-moe

# Try Flash-style chunked attention
python main.py --mode train --attention flash

# Smaller batch on tighter VRAM
python main.py --mode train --batch-size 8
```

### Config

`config.py::QAConfig` is the single source of truth. Override on the CLI for
quick edits or save a `config.json` and pass `--config path/to/config.json`.

---

## Project layout

```
qa_transformer/
├── config.py              # QAConfig dataclass (JSON load/save)
├── tokenizer.py           # 32k BPE via HuggingFace `tokenizers`
├── dataset.py             # 5-source download → unify → tokenize → shard
├── layers/
│   ├── attention.py       # MHA / GQA / chunked "Flash" attention + RoPE
│   ├── feedforward.py     # SwiGLU FFN
│   ├── moe.py             # Top-k MoE with load-balancing aux loss
│   ├── normalization.py   # RMSNorm
│   └── positional.py      # RoPE
├── model.py               # TransformerBlock + QATransformer (tied LM head)
├── train.py               # Custom loop, grad accum, mixed precision, callbacks
├── inference.py           # Greedy / top-k+top-p / beam search
├── evaluate.py            # Perplexity, BLEU-4, ROUGE-L, EM
├── visualize.py           # All required plots
├── main.py                # argparse entrypoint
├── requirements.txt
└── README.md
```

---

## Outputs

After a full run you get:

```
outputs/
├── active_config.json
├── history.json                 # per-epoch loss/ppl/grad-norm
├── inference_results.txt        # 3 decodings × 5 prompts
├── checkpoints/best.weights.h5
├── tokenizer/{tokenizer.json, special_tokens.json}
└── logs/                        # TensorBoard
plots/
├── loss_curves.png
├── lr_schedule.png
├── token_distribution.png
├── gradient_norms.png
├── attention_heatmap_L*.png
└── moe_routing.png              # only with --use-moe
```

---

## Known limitations / honest caveats

* The chunked "Flash Attention" is a memory-efficient TF einsum implementation,
  not the CUDA kernel. It has the same numerics but does not match
  CUDA Flash-Attn speed.
* MoE evaluates every expert on every token (TF on a single GPU has no good
  sparse dispatch). Use it for capacity ablations, not throughput wins.
* No KV cache during inference. Generation scales with prompt length each
  step; that's deliberate for code clarity and is a straightforward extension.
* Natural Questions is loaded via HF streaming and capped — the raw dataset
  is impractical to fully ingest on a single 16 GB box.
