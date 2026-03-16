"""
MRPNN autoresearch - Data preparation and evaluation (DO NOT MODIFY)

This file provides:
  - Fixed constants for MRPNN training experiments
  - Data loading utilities for MRPNN binary feature files
  - The fixed evaluation metric (val_loss = MSE on log-space radiance)
  - DataLoader for MRPNN training

Data format:
  - X_Val:     [N, 192] float32 - density mipmap features
  - X_Val_Sub: [N, 192] float32 - transmittance features
  - X_Val_Hg:  [N, 192] float32 - Henyey-Greenstein phase features
  - Ref:       [N, 1]   float32 - ground truth log-radiance

Usage:
    python prepare.py                          # verify data exists
    python prepare.py --data-dir <path>        # specify custom data directory
"""

import os
import sys
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

INPUT_DIM = 192          # feature dimension per stream
OUTPUT_DIM = 1           # radiance output dimension (single channel)
TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
EVAL_SPLIT = 0.1         # fraction of data reserved for validation

# Default physics parameters (can be overridden in train.py)
DEFAULT_G = 0.1                       # scattering anisotropy
DEFAULT_GAMMA = 0.04                  # view-light angle
DEFAULT_SCATTERRATE = [0.8, 0.8, 0.8] # albedo

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Try multiple possible data directories
_POSSIBLE_DATA_DIRS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
    os.path.join(os.path.expanduser("~"), "Agent", "MRPNN", "mrpnn_pytorch", "training_data"),
    os.path.join(os.path.expanduser("~"), ".cache", "autoresearch-mrpnn", "data"),
]

DATA_DIR = None
for _d in _POSSIBLE_DATA_DIRS:
    if os.path.isdir(_d):
        DATA_DIR = _d
        break

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def find_data_dir():
    """Find the data directory, searching multiple locations."""
    global DATA_DIR
    if DATA_DIR is not None and os.path.isdir(DATA_DIR):
        return DATA_DIR
    for d in _POSSIBLE_DATA_DIRS:
        if os.path.isdir(d):
            DATA_DIR = d
            return d
    return None


def load_binary_features(data_dir, prefix=0):
    """
    Load MRPNN binary feature files.

    Args:
        data_dir: Directory containing the binary data files
        prefix: Data file prefix (default 0)

    Returns:
        x_val: [N, 192] density features
        x_val_sub: [N, 192] transmittance features
        x_val_hg: [N, 192] HG phase features
        ref: [N, 1] ground truth radiance (log-space)
    """
    x_val_raw = np.fromfile(os.path.join(data_dir, f"{prefix}_x_val"), dtype=np.float32)
    x_val_sub_raw = np.fromfile(os.path.join(data_dir, f"{prefix}_x_val_sub"), dtype=np.float32)
    x_val_hg_raw = np.fromfile(os.path.join(data_dir, f"{prefix}_x_val_hg"), dtype=np.float32)
    ref_raw = np.fromfile(os.path.join(data_dir, f"{prefix}_ref"), dtype=np.float32)

    N = x_val_raw.shape[0] // INPUT_DIM
    x_val = x_val_raw.reshape(N, INPUT_DIM)
    x_val_sub = x_val_sub_raw.reshape(N, INPUT_DIM)
    x_val_hg = x_val_hg_raw.reshape(N, INPUT_DIM)
    ref = ref_raw.reshape(N, OUTPUT_DIM)

    return x_val, x_val_sub, x_val_hg, ref


def load_weight_binary(data_dir, filename="mrpnn_weight.bytes"):
    """Load pretrained MRPNN weights as numpy array."""
    weight_path = os.path.join(data_dir, filename)
    if os.path.exists(weight_path):
        return np.fromfile(weight_path, dtype=np.float32)
    return None


def make_datasets(data_dir=None, prefix=0, val_split=EVAL_SPLIT, seed=42):
    """
    Load data and split into train/val TensorDatasets.

    Returns:
        train_dataset: TensorDataset (x_val, x_val_sub, x_val_hg, ref)
        val_dataset: TensorDataset (x_val, x_val_sub, x_val_hg, ref)
        N_total: total number of samples
    """
    if data_dir is None:
        data_dir = find_data_dir()
    if data_dir is None:
        raise RuntimeError(
            "Data directory not found. Please run: python prepare.py --data-dir <path>\n"
            f"Searched: {_POSSIBLE_DATA_DIRS}"
        )

    x_val, x_val_sub, x_val_hg, ref = load_binary_features(data_dir, prefix)
    N = x_val.shape[0]

    # Deterministic shuffle + split
    rng = np.random.RandomState(seed)
    indices = rng.permutation(N)
    n_val = max(1, int(N * val_split))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    def to_dataset(idx):
        return TensorDataset(
            torch.from_numpy(x_val[idx].copy()).float(),
            torch.from_numpy(x_val_sub[idx].copy()).float(),
            torch.from_numpy(x_val_hg[idx].copy()).float(),
            torch.from_numpy(ref[idx].copy()).float(),
        )

    return to_dataset(train_idx), to_dataset(val_idx), N


def make_dataloader(dataset, batch_size, shuffle=True, pin_memory=True):
    """Create a DataLoader from a TensorDataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        drop_last=True,
        num_workers=0,
    )


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE - this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(model, val_loader, device, g=DEFAULT_G, gamma=DEFAULT_GAMMA,
                  scatterrate=None):
    """
    Evaluate model on validation set.

    Computes MSE loss in log-radiance space (the native output space of MRPNN).
    This is the ground truth metric for comparing experiments.

    Args:
        model: MRPNN model (must accept x_val, x_val_sub, x_val_hg + physics params)
              model(x_val, x_val_sub, x_val_hg, scatterrate=sr, g=g, gamma=gamma) -> [B, 1]
        val_loader: DataLoader yielding (x_val, x_val_sub, x_val_hg, ref) batches
        device: torch device
        g: scattering anisotropy parameter
        gamma: view-light angle parameter
        scatterrate: [3] albedo tensor

    Returns:
        val_mse: mean squared error (float) - PRIMARY METRIC (lower is better)
        val_mae: mean absolute error (float) - secondary metric
    """
    if scatterrate is None:
        scatterrate = torch.tensor(DEFAULT_SCATTERRATE, device=device, dtype=torch.float32)
    if scatterrate.dim() == 1:
        scatterrate = scatterrate.unsqueeze(0)

    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    for batch in val_loader:
        x_val, x_val_sub, x_val_hg, ref = [b.to(device, non_blocking=True) for b in batch]
        B = x_val.shape[0]
        sr = scatterrate.expand(B, -1)

        output = model(x_val, x_val_sub, x_val_hg,
                       scatterrate=sr, g=g, gamma=gamma)

        # Ensure output shape matches ref
        if output.dim() == 1:
            output = output.unsqueeze(-1)

        mse = F.mse_loss(output, ref, reduction='sum').item()
        mae = F.l1_loss(output, ref, reduction='sum').item()
        total_mse += mse
        total_mae += mae
        total_samples += B

    val_mse = total_mse / max(total_samples, 1)
    val_mae = total_mae / max(total_samples, 1)
    model.train()
    return val_mse, val_mae


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare / verify MRPNN data for autoresearch")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Directory containing MRPNN training data")
    args = parser.parse_args()

    if args.data_dir:
        DATA_DIR = args.data_dir

    data_dir = find_data_dir()
    if data_dir is None:
        print("ERROR: No data directory found.")
        print(f"Searched: {_POSSIBLE_DATA_DIRS}")
        print("\nPlease specify: python prepare.py --data-dir <path>")
        sys.exit(1)

    print(f"Data directory: {data_dir}")

    # Verify data files
    required_files = ["0_x_val", "0_x_val_sub", "0_x_val_hg", "0_ref"]
    missing = [f for f in required_files if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        print(f"ERROR: Missing data files: {missing}")
        sys.exit(1)

    # Load and verify
    x_val, x_val_sub, x_val_hg, ref = load_binary_features(data_dir)
    print(f"Data loaded successfully:")
    print(f"  X_Val:     {x_val.shape} (density features)")
    print(f"  X_Val_Sub: {x_val_sub.shape} (transmittance features)")
    print(f"  X_Val_Hg:  {x_val_hg.shape} (HG phase features)")
    print(f"  Ref:       {ref.shape} (ground truth radiance)")
    print(f"  Ref stats: min={ref.min():.4f} max={ref.max():.4f} mean={ref.mean():.4f} std={ref.std():.4f}")
    print(f"  Total samples: {x_val.shape[0]}")

    # Check for pretrained weights
    weight_file = os.path.join(data_dir, "mrpnn_weight.bytes")
    if os.path.exists(weight_file):
        w = np.fromfile(weight_file, dtype=np.float32)
        print(f"  Pretrained weights: {w.shape[0]} float32 params ({w.shape[0]*4/1024:.1f} KB)")
    else:
        print("  Pretrained weights: not found (will train from scratch)")

    # Create datasets
    train_ds, val_ds, N = make_datasets(data_dir)
    print(f"\nDataset split:")
    print(f"  Train: {len(train_ds)} samples")
    print(f"  Val:   {len(val_ds)} samples")
    print(f"\nDone! Ready to train.")
