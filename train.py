"""
MRPNN autoresearch training script. Single-GPU, single-file.
This is the file AI agents modify to optimize MRPNN performance.

MRPNN = Multi-feature Radiance-Predicting Neural Network
Task: Predict log-radiance for volumetric scattering (regression)
Input: 3 streams x 192-dim features + physics params
Output: [batch, 1] log-radiance prediction
Metric: val_mse (lower is better)

Usage: python train.py
"""

import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from prepare import (
    INPUT_DIM, OUTPUT_DIM, TIME_BUDGET,
    DEFAULT_G, DEFAULT_GAMMA, DEFAULT_SCATTERRATE,
    make_datasets, make_dataloader, evaluate_loss,
)

# ---------------------------------------------------------------------------
# Hyperparameters (feel free to modify)
# ---------------------------------------------------------------------------

BATCH_SIZE = 512
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
LR_SCHEDULE = "cosine"       # "cosine", "step", "constant"
WARMUP_FRACTION = 0.05       # fraction of training for LR warmup
G = DEFAULT_G                # scattering anisotropy
GAMMA = DEFAULT_GAMMA        # view-light angle
SCATTERRATE = DEFAULT_SCATTERRATE

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class LinearReLU(nn.Module):
    """Linear layer followed by ReLU activation"""
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x):
        return F.relu(self.linear(x))


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block
    Computes attention weights for three feature streams
    """
    def __init__(self, se_dim=8, output_dim=3):
        super().__init__()
        self.se_layer1 = nn.Linear(8, se_dim, bias=False)
        self.se_layer2 = nn.Linear(se_dim, output_dim, bias=False)

    def forward(self, x_main, x_sub, x_hg, pool_features):
        avg_main = x_main.mean(dim=-1, keepdim=True)
        max_main = x_main.max(dim=-1, keepdim=True)[0]
        avg_sub = x_sub.mean(dim=-1, keepdim=True)
        max_sub = x_sub.max(dim=-1, keepdim=True)[0]
        avg_hg = x_hg.mean(dim=-1, keepdim=True)
        max_hg = x_hg.max(dim=-1, keepdim=True)[0]

        temp_pool = torch.cat([avg_main, max_main, avg_sub, max_sub, avg_hg, max_hg], dim=-1)
        pool_input = torch.cat([temp_pool, pool_features[:, -2:]], dim=-1)

        se_weight = F.relu(self.se_layer1(pool_input))
        se_weight = torch.sigmoid(self.se_layer2(se_weight))
        return se_weight


class SEBlockWithoutResidual(nn.Module):
    """SE Block without residual connection"""
    def __init__(self, from_dim, to_dim, size_x, se_dim=8):
        super().__init__()
        self.from_dim = from_dim
        self.to_dim = to_dim
        self.size_x = size_x
        self.se_block = SEBlock(se_dim=se_dim, output_dim=3)
        self.branch_main = LinearReLU(size_x, size_x)
        self.branch_sub = LinearReLU(size_x, size_x)
        self.branch_hg = LinearReLU(size_x, size_x)

    def forward(self, X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
                X_ValA2, X_ValB2, X_ValC2, pool_features):
        f, t, s = self.from_dim, self.to_dim, self.size_x
        xv = X_Val[:, f:f+s]
        xs = X_Val_Sub[:, f:f+s]
        xh = X_Val_Hg[:, f:f+s]

        se_w = self.se_block(xv, xs, xh, pool_features)

        # Apply SE attention + transform (cat-based for autograd safety)
        A_mid = xv * se_w[:, 0:1]
        B_mid = xs * se_w[:, 1:2]
        C_mid = xh * se_w[:, 2:3]

        A2_mid = self.branch_main(A_mid)
        B2_mid = self.branch_sub(B_mid)
        C2_mid = self.branch_hg(C_mid)

        X_ValA = torch.cat([X_ValA[:, :t], A_mid, X_ValA[:, t+s:]], dim=1)
        X_ValB = torch.cat([X_ValB[:, :t], B_mid, X_ValB[:, t+s:]], dim=1)
        X_ValC = torch.cat([X_ValC[:, :t], C_mid, X_ValC[:, t+s:]], dim=1)
        X_ValA2 = torch.cat([X_ValA2[:, :t], A2_mid, X_ValA2[:, t+s:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :t], B2_mid, X_ValB2[:, t+s:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :t], C2_mid, X_ValC2[:, t+s:]], dim=1)

        return X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2


class SEBlockWithResidual(nn.Module):
    """SE Block with residual connection"""
    def __init__(self, last, from_dim, to_dim, size_x, se_dim=8):
        super().__init__()
        self.last = last
        self.from_dim = from_dim
        self.to_dim = to_dim
        self.size_x = size_x
        self.se_block = SEBlock(se_dim=se_dim, output_dim=3)
        self.branch_main = LinearReLU(size_x, size_x)
        self.branch_sub = LinearReLU(size_x, size_x)
        self.branch_hg = LinearReLU(size_x, size_x)

    def forward(self, X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
                X_ValA2, X_ValB2, X_ValC2, pool_features):
        f, t, s, l = self.from_dim, self.to_dim, self.size_x, self.last
        xv = X_Val[:, f:f+s]
        xs = X_Val_Sub[:, f:f+s]
        xh = X_Val_Hg[:, f:f+s]

        se_w = self.se_block(xv, xs, xh, pool_features)

        # SE attention + residual from last block
        A_mid = xv * se_w[:, 0:1] + X_ValA2[:, l:l+s]
        B_mid = xs * se_w[:, 1:2] + X_ValB2[:, l:l+s]
        C_mid = xh * se_w[:, 2:3] + X_ValC2[:, l:l+s]

        A2_mid = self.branch_main(A_mid)
        B2_mid = self.branch_sub(B_mid)
        C2_mid = self.branch_hg(C_mid)

        X_ValA = torch.cat([X_ValA[:, :t], A_mid, X_ValA[:, t+s:]], dim=1)
        X_ValB = torch.cat([X_ValB[:, :t], B_mid, X_ValB[:, t+s:]], dim=1)
        X_ValC = torch.cat([X_ValC[:, :t], C_mid, X_ValC[:, t+s:]], dim=1)
        X_ValA2 = torch.cat([X_ValA2[:, :t], A2_mid, X_ValA2[:, t+s:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :t], B2_mid, X_ValB2[:, t+s:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :t], C2_mid, X_ValC2[:, t+s:]], dim=1)

        return X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2


def ComputeAvgPoolSlice(X_Val, X_Val_Sub, X_Val_Hg, from_dim, sizex, PID, AvgPool, POOL=36):
    """Compute avg/max pool statistics for one feature block."""
    xv = X_Val[:, from_dim:from_dim+sizex]
    xs = X_Val_Sub[:, from_dim:from_dim+sizex]
    xh = X_Val_Hg[:, from_dim:from_dim+sizex]
    AvgPool[:, PID] = xv.mean(dim=-1)
    AvgPool[:, PID+POOL] = xv.max(dim=-1)[0]
    AvgPool[:, PID+1] = xs.mean(dim=-1)
    AvgPool[:, PID+POOL+1] = xs.max(dim=-1)[0]
    AvgPool[:, PID+2] = xh.mean(dim=-1)
    AvgPool[:, PID+POOL+2] = xh.max(dim=-1)[0]
    return AvgPool


def ComputeAvgPool(X_Val, X_Val_Sub, X_Val_Hg, AvgPool):
    """Compute all avg/max pool statistics for SE attention."""
    blocks = [(0, 8, 0), (8, 8, 3), (16, 16, 6), (32, 16, 9), (48, 16, 12),
              (64, 32, 15), (96, 32, 18), (128, 32, 21),
              (160, 8, 24), (168, 8, 27), (176, 8, 30), (184, 8, 33)]
    for from_dim, sizex, pid in blocks:
        AvgPool = ComputeAvgPoolSlice(X_Val, X_Val_Sub, X_Val_Hg, from_dim, sizex, pid, AvgPool)
    return AvgPool


# ---------------------------------------------------------------------------
# Main Branch (8 SE/SE-Res blocks, 192 -> 96)
# ---------------------------------------------------------------------------

class MainBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.seres0 = SEBlockWithoutResidual(0, 0, 8)
        self.seres1 = SEBlockWithResidual(0, 8, 8, 8)
        self.seres2 = SEBlockWithResidual(0, 16, 16, 16)
        self.seres3 = SEBlockWithResidual(16, 32, 32, 16)
        self.seres4 = SEBlockWithResidual(32, 48, 48, 16)
        self.seres5 = SEBlockWithResidual(32, 64, 64, 32)
        self.seres6 = SEBlockWithResidual(64, 96, 96, 32)
        self.seres7 = SEBlockWithResidual(96, 128, 128, 32)
        self.final_main = LinearReLU(32, 32)
        self.final_sub = LinearReLU(32, 32)
        self.final_hg = LinearReLU(32, 32)

    def forward(self, X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
                X_ValA2, X_ValB2, X_ValC2, pool_features):
        # Block 0: SE + ADD3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres0(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, 0:8] + X_Val[:, 0:8], X_ValA2[:, 8:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, 0:8] + X_Val_Sub[:, 0:8], X_ValB2[:, 8:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, 0:8] + X_Val_Hg[:, 0:8], X_ValC2[:, 8:]], dim=1)

        # Block 1: SERES + REP3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres1(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, 8:16], X_ValA[:, 8:16], X_ValA2[:, 16:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, 8:16], X_ValB[:, 8:16], X_ValB2[:, 16:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, 8:16], X_ValC[:, 8:16], X_ValC2[:, 16:]], dim=1)

        # Block 2: SERES + ADD3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres2(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :16], X_ValA2[:, 16:32] + X_Val[:, 16:32], X_ValA2[:, 32:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :16], X_ValB2[:, 16:32] + X_Val_Sub[:, 16:32], X_ValB2[:, 32:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :16], X_ValC2[:, 16:32] + X_Val_Hg[:, 16:32], X_ValC2[:, 32:]], dim=1)

        # Block 3: SERES + ADD3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres3(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :32], X_ValA2[:, 32:48] + X_Val[:, 32:48], X_ValA2[:, 48:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :32], X_ValB2[:, 32:48] + X_Val_Sub[:, 32:48], X_ValB2[:, 48:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :32], X_ValC2[:, 32:48] + X_Val_Hg[:, 32:48], X_ValC2[:, 48:]], dim=1)

        # Block 4: SERES + REP3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres4(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :32], X_ValA2[:, 48:64], X_ValA[:, 48:64], X_ValA2[:, 64:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :32], X_ValB2[:, 48:64], X_ValB[:, 48:64], X_ValB2[:, 64:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :32], X_ValC2[:, 48:64], X_ValC[:, 48:64], X_ValC2[:, 64:]], dim=1)

        # Blocks 5-7: SERES + ADD3
        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres5(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :64], X_ValA2[:, 64:96] + X_Val[:, 64:96], X_ValA2[:, 96:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :64], X_ValB2[:, 64:96] + X_Val_Sub[:, 64:96], X_ValB2[:, 96:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :64], X_ValC2[:, 64:96] + X_Val_Hg[:, 64:96], X_ValC2[:, 96:]], dim=1)

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres6(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :96], X_ValA2[:, 96:128] + X_Val[:, 96:128], X_ValA2[:, 128:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :96], X_ValB2[:, 96:128] + X_Val_Sub[:, 96:128], X_ValB2[:, 128:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :96], X_ValC2[:, 96:128] + X_Val_Hg[:, 96:128], X_ValC2[:, 128:]], dim=1)

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres7(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :128], X_ValA2[:, 128:160] + X_Val[:, 128:160]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :128], X_ValB2[:, 128:160] + X_Val_Sub[:, 128:160]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :128], X_ValC2[:, 128:160] + X_Val_Hg[:, 128:160]], dim=1)

        # Final projection
        comb = torch.cat([
            self.final_main(X_ValA2[:, 128:]),
            self.final_sub(X_ValB2[:, 128:]),
            self.final_hg(X_ValC2[:, 128:]),
        ], dim=1)  # [batch, 96]

        return comb, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2


# ---------------------------------------------------------------------------
# Direction Branch (4 SE/SE-Res blocks, 192 -> 24)
# ---------------------------------------------------------------------------

class DirectionBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.seres0 = SEBlockWithoutResidual(160, 8, 8)
        self.seres1 = SEBlockWithResidual(0, 168, 8, 8)
        self.seres2 = SEBlockWithResidual(8, 176, 16, 8)
        self.seres3 = SEBlockWithResidual(16, 184, 24, 8)
        self.final_main = LinearReLU(8, 8)
        self.final_sub = LinearReLU(8, 8)
        self.final_hg = LinearReLU(8, 8)

    def forward(self, X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
                X_ValA2, X_ValB2, X_ValC2, pool_features):
        DI = 160

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres0(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, 0:8] + X_Val[:, DI:DI+8], X_ValA2[:, 8:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, 0:8] + X_Val_Sub[:, DI:DI+8], X_ValB2[:, 8:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, 0:8] + X_Val_Hg[:, DI:DI+8], X_ValC2[:, 8:]], dim=1)

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres1(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :8], X_ValA2[:, 8:16] + X_Val[:, DI+8:DI+16], X_ValA2[:, 16:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :8], X_ValB2[:, 8:16] + X_Val_Sub[:, DI+8:DI+16], X_ValB2[:, 16:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :8], X_ValC2[:, 8:16] + X_Val_Hg[:, DI+8:DI+16], X_ValC2[:, 16:]], dim=1)

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres2(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :16], X_ValA2[:, 16:24] + X_Val[:, DI+16:DI+24], X_ValA2[:, 24:]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :16], X_ValB2[:, 16:24] + X_Val_Sub[:, DI+16:DI+24], X_ValB2[:, 24:]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :16], X_ValC2[:, 16:24] + X_Val_Hg[:, DI+16:DI+24], X_ValC2[:, 24:]], dim=1)

        X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.seres3(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2, pool_features)
        X_ValA2 = torch.cat([X_ValA2[:, :24], X_ValA2[:, 24:32] + X_Val[:, DI+24:DI+32]], dim=1)
        X_ValB2 = torch.cat([X_ValB2[:, :24], X_ValB2[:, 24:32] + X_Val_Sub[:, DI+24:DI+32]], dim=1)
        X_ValC2 = torch.cat([X_ValC2[:, :24], X_ValC2[:, 24:32] + X_Val_Hg[:, DI+24:DI+32]], dim=1)

        comb = torch.cat([
            self.final_main(X_ValA2[:, 24:32]),
            self.final_sub(X_ValB2[:, 24:32]),
            self.final_hg(X_ValC2[:, 24:32]),
        ], dim=1)  # [batch, 24]

        return comb, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2


# ---------------------------------------------------------------------------
# Final Fusion (SE attention + ResNet -> output)
# ---------------------------------------------------------------------------

class FinalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gg_layer = LinearReLU(3, 8)
        self.se_final1 = nn.Linear(75, 16, bias=False)
        self.se_final2 = nn.Linear(16, 6, bias=False)

        self.fc1 = LinearReLU(128, 128)
        self.fc2 = LinearReLU(128, 128)
        self.fc3 = LinearReLU(128, 32)
        self.fc4 = LinearReLU(32, 32)

        # 6 ResBlocks (each = 2 x LinearReLU(32,32) + skip)
        self.res_blocks = nn.ModuleList()
        for _ in range(6):
            self.res_blocks.append(nn.ModuleList([
                LinearReLU(32, 32),
                LinearReLU(32, 32),
            ]))

        self.output_layer = nn.Linear(32, 1)

    def forward(self, comb_features, di_features, avg_pool, sc_base, g, gamma):
        batch_size = comb_features.shape[0]
        device = comb_features.device

        # Concatenate: 96 + 24 = 120
        comb = torch.cat([comb_features, di_features], dim=1)  # [batch, 120]

        # GG layer: process (g, gamma, sc_base) -> 8 dims
        g_e = g.unsqueeze(-1) if g.dim() == 1 else g
        gam_e = gamma.unsqueeze(-1) if gamma.dim() == 1 else gamma
        sc_e = sc_base.unsqueeze(-1) if sc_base.dim() == 1 else sc_base
        avg_pool = avg_pool.clone()
        avg_pool[:, 72] = g_e.squeeze()
        avg_pool[:, 73] = gam_e.squeeze()
        avg_pool[:, 74] = sc_e.squeeze()

        gg_out = self.gg_layer(avg_pool[:, 72:])  # [batch, 8]
        x = torch.cat([comb, gg_out], dim=1)       # [batch, 128]

        # Global SE attention
        se_w = torch.sigmoid(self.se_final2(F.relu(self.se_final1(avg_pool))))  # [batch, 6]
        x = torch.cat([
            x[:, 0:32] * se_w[:, 0:1],
            x[:, 32:64] * se_w[:, 1:2],
            x[:, 64:96] * se_w[:, 2:3],
            x[:, 96:104] * se_w[:, 3:4],
            x[:, 104:112] * se_w[:, 4:5],
            x[:, 112:120] * se_w[:, 5:6],
            x[:, 120:],
        ], dim=1)  # [batch, 128]

        # Downsampling
        x = self.fc1(x)    # 128 -> 128
        x = self.fc2(x)    # 128 -> 64
        x = self.fc3(x)    # 64 -> 32
        x = self.fc4(x)    # 32 -> 16

        # ResBlocks
        for block in self.res_blocks:
            residual = x
            x = block[0](x)
            x = block[1](x)
            x = residual + x

        return self.output_layer(x)  # [batch, 1]


# ---------------------------------------------------------------------------
# Complete MRPNN Model
# ---------------------------------------------------------------------------

class MRPNN(nn.Module):
    """
    Multi-feature Radiance-Predicting Neural Network
    ~49K parameters, designed for real-time volumetric rendering

    Input: 3 x [batch, 192] feature streams + physics params
    Output: [batch, 1] log-radiance prediction
    """
    def __init__(self):
        super().__init__()
        self.main_branch = MainBranch()
        self.direction_branch = DirectionBranch()
        self.final_fusion = FinalFusion()

    def forward(self, X_Val, X_Val_Sub, X_Val_Hg,
                scatterrate=None, g=0.0, gamma=None):
        batch_size = X_Val.shape[0]
        device = X_Val.device

        # Initialize buffers
        zeros160 = torch.zeros(batch_size, 160, device=device)
        X_ValA, X_ValB, X_ValC = zeros160.clone(), zeros160.clone(), zeros160.clone()
        X_ValA2, X_ValB2, X_ValC2 = zeros160.clone(), zeros160.clone(), zeros160.clone()

        # Compute global avg pool
        avg_pool = torch.zeros(batch_size, 75, device=device)
        avg_pool = ComputeAvgPool(X_Val, X_Val_Sub, X_Val_Hg, avg_pool)

        # Normalize scalar inputs
        if isinstance(g, (int, float)):
            g = torch.tensor(g, device=device, dtype=X_Val.dtype).expand(batch_size)
        elif g.dim() == 0:
            g = g.expand(batch_size)
        if gamma is None:
            gamma = torch.zeros(batch_size, device=device, dtype=X_Val.dtype)
        elif isinstance(gamma, (int, float)):
            gamma = torch.tensor(gamma, device=device, dtype=X_Val.dtype).expand(batch_size)
        elif gamma.dim() == 0:
            gamma = gamma.expand(batch_size)
        if scatterrate is None:
            scatterrate = torch.ones(3, device=device, dtype=X_Val.dtype)
        if scatterrate.dim() == 1:
            scatterrate = scatterrate.unsqueeze(0).expand(batch_size, -1)

        pool_features = torch.stack([g, gamma], dim=1)  # [batch, 2]
        srp = scatterrate ** 4.0

        # Main branch
        comb_main, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.main_branch(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
            X_ValA2, X_ValB2, X_ValC2, pool_features)

        # Direction branch
        comb_di, X_ValA, X_ValB, X_ValC, X_ValA2, X_ValB2, X_ValC2 = self.direction_branch(
            X_Val, X_Val_Sub, X_Val_Hg, X_ValA, X_ValB, X_ValC,
            X_ValA2, X_ValB2, X_ValC2, pool_features)

        # Final fusion
        output = self.final_fusion(comb_main, comb_di, avg_pool, srp[:, 0], g, gamma)

        return output


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_lr(step, total_steps, base_lr, warmup_frac=WARMUP_FRACTION, schedule=LR_SCHEDULE):
    """Learning rate schedule with warmup."""
    warmup_steps = int(total_steps * warmup_frac)
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if schedule == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    elif schedule == "step":
        if step > total_steps * 0.8:
            return base_lr * 0.01
        elif step > total_steps * 0.5:
            return base_lr * 0.1
        return base_lr
    return base_lr  # constant


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    train_ds, val_ds, N_total = make_datasets()
    train_loader = make_dataloader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader = make_dataloader(val_ds, BATCH_SIZE, shuffle=False)
    print(f"Data: {N_total} total, {len(train_ds)} train, {len(val_ds)} val")
    print(f"Batch size: {BATCH_SIZE}, train batches/epoch: {len(train_loader)}")

    # Build model
    model = MRPNN().to(device)
    num_params = count_parameters(model)
    print(f"Model params: {num_params:,} ({num_params/1000:.1f}K)")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Physics params
    scatterrate = torch.tensor(SCATTERRATE, device=device, dtype=torch.float32).unsqueeze(0)

    # Training
    print(f"\nTraining for {TIME_BUDGET}s time budget...")
    print("-" * 60)

    model.train()
    step = 0
    epoch = 0
    best_val_mse = float('inf')
    train_start = time.time()

    # Estimate total steps for LR schedule
    steps_per_epoch = len(train_loader)
    est_epochs = max(1, int(TIME_BUDGET / max(1, 1)))  # will be refined
    est_total_steps = steps_per_epoch * 100  # rough upper bound

    while True:
        epoch += 1
        epoch_loss = 0.0
        epoch_samples = 0

        for batch in train_loader:
            elapsed = time.time() - train_start
            if elapsed >= TIME_BUDGET:
                break

            x_val, x_val_sub, x_val_hg, ref = [b.to(device, non_blocking=True) for b in batch]
            B = x_val.shape[0]
            sr = scatterrate.expand(B, -1)

            # LR schedule
            lr = get_lr(step, est_total_steps, LEARNING_RATE)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            # Forward
            output = model(x_val, x_val_sub, x_val_hg, scatterrate=sr, g=G, gamma=GAMMA)
            if output.dim() == 1:
                output = output.unsqueeze(-1)
            loss = F.mse_loss(output, ref)

            # Backward
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item() * B
            epoch_samples += B
            step += 1

        elapsed = time.time() - train_start
        if elapsed >= TIME_BUDGET:
            break

        # End of epoch: evaluate
        avg_train_loss = epoch_loss / max(epoch_samples, 1)
        val_mse, val_mae = evaluate_loss(model, val_loader, device, g=G, gamma=GAMMA, scatterrate=scatterrate)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            marker = " *"
        else:
            marker = ""

        print(f"epoch {epoch:3d} | train_mse {avg_train_loss:.6f} | val_mse {val_mse:.6f} | "
              f"val_mae {val_mae:.6f} | lr {lr:.2e} | {elapsed:.0f}s{marker}")

        # Refine total steps estimate after first epoch
        if epoch == 1:
            time_per_epoch = elapsed
            est_total_epochs = max(1, int(TIME_BUDGET / time_per_epoch))
            est_total_steps = steps_per_epoch * est_total_epochs

    # Final evaluation
    total_time = time.time() - train_start
    val_mse, val_mae = evaluate_loss(model, val_loader, device, g=G, gamma=GAMMA, scatterrate=scatterrate)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0

    print("\n" + "=" * 60)
    print("---")
    print(f"val_mse:          {val_mse:.6f}")
    print(f"val_mae:          {val_mae:.6f}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"peak_vram_mb:     {peak_vram:.1f}")
    print(f"num_params:       {num_params}")
    print(f"num_epochs:       {epoch}")
    print(f"num_steps:        {step}")
    print(f"batch_size:       {BATCH_SIZE}")
    print(f"learning_rate:    {LEARNING_RATE}")


if __name__ == "__main__":
    main()
