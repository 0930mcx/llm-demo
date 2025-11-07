# Transformer From Scratch (Encoder-only LM + Encoder-Decoder Seq2Seq)

This repository implements a minimal-yet-complete Transformer from scratch in PyTorch, covering:
- Scaled dot-product attention
- Multi-head attention
- Position-wise FFN
- Residual connections + LayerNorm (Pre-LN)
- Sinusoidal positional encoding and RoPE
- Causal masking (decoder) and padding masks
- Training pipeline with AdamW, warmup-cosine scheduler, gradient clipping
- Reproducible scripts, checkpoints, and learning curve plots

## Quickstart

```bash
conda create -n llm python==3.8.0
conda activate llm
pip install -U pip
pip install -r requirements.txt

python src/train.py --config configs/base.yaml --task lm --dataset tiny_shakespeare

```

See `scripts/run.sh` for more commands.
