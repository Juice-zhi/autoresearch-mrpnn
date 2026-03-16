# autoresearch-mrpnn

This is an experiment to have the LLM autonomously optimize the MRPNN (Multi-feature Radiance-Predicting Neural Network) for real-time volumetric rendering.

## Background

MRPNN predicts scattered radiance in participating media (clouds, smoke, fog). It takes 3 streams of 192-dim features (density, transmittance, HG phase) and outputs a log-radiance value. The original architecture uses SE-attention blocks with three parallel feature branches, progressive dimension expansion, and a ResNet-based fusion head. Total: ~49K parameters.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar16`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current branch.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data loading, evaluation metric. **Do not modify.**
   - `train.py` — the file you modify. Model architecture, optimizer, hyperparameters, training loop.
4. **Verify data exists**: Run `python prepare.py` to check that training data (binary feature files) is accessible.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time). You launch it simply as: `python train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game:
  - Model architecture (number of SE blocks, hidden dims, fusion strategy, activation functions)
  - Optimizer (Adam, AdamW, SGD, learning rate, weight decay, schedule)
  - Hyperparameters (batch size, gradient clipping, warmup, etc.)
  - Training loop (gradient accumulation, mixed precision, data augmentation)
  - Add entirely new architectural ideas (different attention mechanisms, normalization, etc.)

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation function `evaluate_loss()` and data loading.
- Change the model's input/output interface: must accept `(X_Val, X_Val_Sub, X_Val_Hg, scatterrate, g, gamma)` and return `[batch, 1]`.
- Install new packages or add dependencies.

**The goal is simple: get the lowest val_mse.** Since the time budget is fixed at 5 minutes, you don't need to worry about training time. Everything else is fair game.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_mse gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it.

**The first run**: Your very first run should always be to establish the baseline, so run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_mse:          0.001234
val_mae:          0.025678
training_seconds: 300.1
peak_vram_mb:     1024.5
num_params:       49673
num_epochs:       150
num_steps:        12000
batch_size:       512
learning_rate:    0.001
```

You can extract the key metric from the log file:

```
grep "^val_mse:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	val_mse	memory_mb	status	description
```

1. git commit hash (short, 7 chars)
2. val_mse achieved (e.g. 0.001234) — use 0.000000 for crashes
3. peak memory in MB, round to .0f (e.g. 1024) — use 0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_mse	memory_mb	status	description
a1b2c3d	0.001234	1024	keep	baseline
b2c3d4e	0.001100	1036	keep	increase LR to 0.003 with cosine schedule
c3d4e5f	0.001300	1024	discard	switch to GeLU activation in SE blocks
d4e5f6g	0.000000	0	crash	double fusion ResBlocks (OOM)
```

## The experiment loop

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `python train.py > run.log 2>&1` (redirect everything)
5. Read out the results: `grep "^val_mse:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the stack trace and attempt a fix.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file)
8. If val_mse improved (lower), you "advance" the branch, keeping the git commit
9. If val_mse is equal or worse, you git reset back to where you started

## Ideas to explore

Here are some promising directions for optimizing MRPNN:

**Architecture:**
- Vary SE block count in main/direction branches (currently 8/4)
- Change hidden dimensions in the fusion head (currently 128→64→32→16)
- Adjust number of ResBlocks (currently 6)
- Try different activation functions (GELU, SiLU/Swish, LeakyReLU instead of ReLU)
- Add batch/layer/group normalization
- Try shared vs separate SE weights across branches
- Experiment with different feature fusion strategies (cross-attention, bilinear)
- Modify the progressive dimension expansion schedule

**Optimization:**
- Different optimizers (AdamW, Lion, Sophia)
- Learning rate: try 3e-4 to 3e-2 range
- Weight decay: try 0 to 1e-3
- LR schedule: cosine, linear, one-cycle, exponential
- Gradient clipping strategies
- Mixed precision training (amp/fp16)

**Training tricks:**
- Data augmentation (noise injection, feature dropout)
- Gradient accumulation for larger effective batch size
- Learning rate warmup tuning
- Label smoothing / loss weighting

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. The human might be asleep. You are autonomous. The loop runs until the human interrupts you.
