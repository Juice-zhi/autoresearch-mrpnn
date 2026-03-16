# autoresearch-mrpnn

An adaptation of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) for optimizing **MRPNN** (Multi-feature Radiance-Predicting Neural Network) — a lightweight neural network for real-time volumetric rendering.

## What is MRPNN?

MRPNN predicts scattered radiance in participating media (clouds, smoke, fog) using a three-stream SE-attention architecture with ~49K parameters. Originally from [SIGGRAPH 2023](https://www.cad.zju.edu.cn/home/jin/sig20231/SigMRPNN2023.htm).

## How it works

The same autoresearch philosophy: an AI agent autonomously modifies `train.py` to improve the model, runs 5-minute experiments, evaluates results, keeps improvements, discards regressions — in an infinite loop.

| File | Role | Who edits |
|------|------|-----------|
| `program.md` | Agent instructions | Human |
| `train.py` | Model + training loop | AI Agent |
| `prepare.py` | Data loading + evaluation | Nobody (fixed) |

## Key differences from original autoresearch

| | Original | MRPNN version |
|--|----------|---------------|
| **Task** | Language modeling (GPT) | Radiance prediction (regression) |
| **Metric** | val_bpb (bits per byte) | val_mse (mean squared error) |
| **Data** | Text tokens from climbmix | Binary feature files (192-dim x 3 streams) |
| **Model** | ~50M param Transformer | ~49K param SE-MLP |
| **Input** | Token IDs [B, 2048] | 3 x [B, 192] float features |
| **Output** | Logits [B, 2048, V] | Radiance [B, 1] |

## Quick Start

```bash
# 1. Clone
git clone <this-repo>
cd autoresearch-mrpnn

# 2. Verify data is accessible
python prepare.py

# 3. Run baseline training (5 min)
python train.py

# 4. Start AI agent
# In your IDE, start Claude/Codex and say:
# "Please read program.md and begin the experiment loop."
```

## Requirements

- Python 3.10+
- PyTorch 2.1+
- NVIDIA GPU (recommended) or CPU
- MRPNN training data (binary feature files)

## License

MIT (following the original autoresearch)
