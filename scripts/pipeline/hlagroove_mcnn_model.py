#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HLAGroove-MCNN (OuLab Multi-Window Peptide–Groove Convolutional Neural Network)
===============================================================================
Standalone PyTorch implementation for the manuscript:
  - Unaveraged L = 48 joint sequence representation:
      [0..11]  : 12 canonical peptide positions (P1, P2, P3, Core P4..P9, P_{Omega-2}, P_{Omega-1}, P_Omega)
      [12..13] : 2 structural boundary separator tokens
      [14..47] : All 34 individual IPD-IMGT/HLA polymorphic groove contact residues
                 (mature heavy-chain positions: 7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70,
                  73, 74, 76, 77, 80, 81, 84, 95, 97, 99, 114, 116, 118, 143, 147, 150,
                  152, 156, 158, 159, 163, 167, 171)
  - Recommended OuLab Multi-Window Kernels:
      * Kernels = (2, 6, 12, 24, 32)  [5-branch biological multi-scale preset; 441,513 params]
      * Kernels = (4, 8, 16, 24)      [4-branch compact multi-scale preset; 351,209 params]
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# 7 standardized residue physicochemical descriptors (Kyte-Doolittle hydropathy,
# residue volume, net charge, polarity, aromaticity, alpha-helix & beta-sheet propensity)
AA_PHYSICO = {
    "A": [ 1.8,  88.6,  0.0, 0.0, 0.0, 1.42, 0.83],
    "C": [ 2.5, 108.5,  0.0, 0.0, 0.0, 0.70, 1.19],
    "D": [-3.5, 111.1, -1.0, 1.0, 0.0, 1.01, 0.54],
    "E": [-3.5, 138.4, -1.0, 1.0, 0.0, 1.51, 0.37],
    "F": [ 2.8, 189.9,  0.0, 0.0, 1.0, 1.13, 1.38],
    "G": [-0.4,  60.1,  0.0, 0.0, 0.0, 0.57, 0.75],
    "H": [-3.2, 153.2,  0.5, 1.0, 1.0, 1.00, 0.87],
    "I": [ 4.5, 166.7,  0.0, 0.0, 0.0, 1.08, 1.60],
    "K": [-3.9, 168.6,  1.0, 1.0, 0.0, 1.16, 0.74],
    "L": [ 3.8, 166.7,  0.0, 0.0, 0.0, 1.21, 1.30],
    "M": [ 1.9, 162.9,  0.0, 0.0, 0.0, 1.45, 1.05],
    "N": [-3.5, 114.1,  0.0, 1.0, 0.0, 0.67, 0.89],
    "P": [-1.6, 112.7,  0.0, 0.0, 0.0, 0.57, 0.55],
    "Q": [-3.5, 143.8,  0.0, 1.0, 0.0, 1.11, 1.10],
    "R": [-4.5, 173.4,  1.0, 1.0, 0.0, 0.98, 0.93],
    "S": [-0.8,  89.0,  0.0, 1.0, 0.0, 0.77, 0.75],
    "T": [-0.7, 116.1,  0.0, 1.0, 0.0, 0.83, 1.19],
    "V": [ 4.2, 140.0,  0.0, 0.0, 0.0, 1.06, 1.70],
    "W": [-0.9, 227.8,  0.0, 0.0, 1.0, 1.08, 1.37],
    "Y": [-1.3, 193.6,  0.0, 1.0, 1.0, 0.69, 1.47],
}

PHYS_MAT = np.zeros((22, 7), dtype=np.float32)  # 20=padding, 21=separator
for _aa, _idx in AA_TO_IDX.items():
    PHYS_MAT[_idx] = np.array(AA_PHYSICO[_aa], dtype=np.float32)
PHYS_MAT[:20] = (PHYS_MAT[:20] - PHYS_MAT[:20].mean(axis=0, keepdims=True)) / (
    PHYS_MAT[:20].std(axis=0, keepdims=True) + 1e-6
)

EMBED_29 = np.zeros((22, 29), dtype=np.float32)
for _i in range(22):
    EMBED_29[_i, _i] = 1.0
EMBED_29[:, 22:] = PHYS_MAT


def encode_peptide_groove_seq48(df: pd.DataFrame, groove_map: dict, mhc_col: str = "mhc", pep_col: str = "pep"):
    """
    Encodes (peptide, 34-residue HLA groove) pairs into:
      - x_seq : float32 array of shape (N, 32, 48)
      - pf4   : float32 array of shape (N, 4) [mean hydropathy, mean charge, is_len9, is_len10]
    """
    n = len(df)
    tok48 = np.full((n, 48), 20, dtype=np.int32)
    tok48[:, 12:14] = 21  # boundary separator

    peps = df[pep_col].astype(str).str.strip().str.upper().tolist()
    mhcs = df[mhc_col].astype(str).str.replace("*", "", regex=False).str.strip().tolist()
    lengths = np.zeros(n, dtype=np.int32)

    for i, pep in enumerate(peps):
        L = len(pep)
        lengths[i] = L
        idxs = [AA_TO_IDX.get(c, 20) for c in pep]
        if L >= 6:
            tok48[i, 0], tok48[i, 1], tok48[i, 2] = idxs[0], idxs[1], idxs[2]
            tok48[i, 9], tok48[i, 10], tok48[i, 11] = idxs[-3], idxs[-2], idxs[-1]
            for j, mid_idx in enumerate(idxs[3:-3][:6]):
                tok48[i, 3 + j] = mid_idx

    g_cache = {}
    for m_key, seq34 in groove_map.items():
        clean_k = str(m_key).replace("*", "").strip()
        arr = [AA_TO_IDX.get(c, 20) for c in str(seq34).strip()[:34]]
        if len(arr) < 34:
            arr += [20] * (34 - len(arr))
        g_cache[clean_k] = np.array(arr, dtype=np.int32)

    by_mhc = {}
    for i, m in enumerate(mhcs):
        by_mhc.setdefault(m, []).append(i)
    for m, row_idxs in by_mhc.items():
        if m in g_cache:
            tok48[np.array(row_idxs, dtype=np.int32), 14:48] = g_cache[m]

    x48 = EMBED_29[tok48]  # (N, 48, 29)
    reg = np.zeros((1, 48, 3), dtype=np.float32)
    reg[:, 0:12, 0] = 1.0
    reg[:, 12:14, 1] = 1.0
    reg[:, 14:48, 2] = 1.0
    x48 = np.concatenate([x48, np.repeat(reg, n, axis=0)], axis=-1)  # (N, 48, 32)

    pep_phys = x48[:, :12, 22:29]
    pf4 = np.stack(
        [
            pep_phys[:, :, 0].mean(axis=1),
            pep_phys[:, :, 2].mean(axis=1),
            (lengths == 9).astype(np.float32),
            (lengths == 10).astype(np.float32),
        ],
        axis=1,
    )
    return x48.transpose(0, 2, 1).copy(), pf4


class SamePadConv1d(nn.Module):
    """Exact length-preserving 1D convolution supporting both odd and even window sizes."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = (kernel_size - 1) - self.pad_left
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


class HLAGrooveMCNN(nn.Module):
    """
    OuLab Multi-Window Convolutional Neural Network (HLAGroove-MCNN) on L = 48 Peptide–Groove Sequence.
    Default kernels = (2, 6, 12, 24, 32) or compact (4, 8, 16, 24), with 64 filters per branch.
    """

    def __init__(self, kernels=(2, 6, 12, 24, 32), filters_per_window: int = 64):
        super().__init__()
        self.kernels = tuple(kernels)
        self.branches = nn.ModuleList([SamePadConv1d(32, filters_per_window, k) for k in self.kernels])
        total_ch = filters_per_window * len(self.kernels)
        self.bn1 = nn.BatchNorm1d(total_ch)
        self.conv2 = SamePadConv1d(total_ch, 128, kernel_size=5)
        self.bn2 = nn.BatchNorm1d(128)
        self.se_fc1 = nn.Linear(128, 32)
        self.se_fc2 = nn.Linear(32, 128)

        head_in = 128 * 4 + 4
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, pep_feats4: torch.Tensor) -> torch.Tensor:
        h = torch.cat([F.gelu(branch(x_seq)) for branch in self.branches], dim=1)
        h = self.bn1(h)
        h = F.gelu(self.conv2(h))
        h = self.bn2(h)
        se_w = torch.sigmoid(self.se_fc2(F.gelu(self.se_fc1(h.mean(dim=-1))))).unsqueeze(-1)
        h = h * se_w

        feat = torch.cat(
            [
                h[:, :, :12].mean(dim=-1),
                h[:, :, :12].amax(dim=-1),
                h[:, :, 14:].mean(dim=-1),
                h.amax(dim=-1),
                pep_feats4,
            ],
            dim=-1,
        )
        return self.head(feat).squeeze(-1)
