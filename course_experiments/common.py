"""Shared window-preserving data access for the normal-pattern detectors."""
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'trustfusion_gnn' / 'collected_data'
OUT = HERE / 'results'


def load_windows():
    readings, healthy = {}, {}
    for split in ('train', 'val', 'test'):
        with np.load(DATA / f'{split}.npz') as f:
            readings[split] = torch.from_numpy(f['X'][..., 0]).transpose(1, 2).contiguous()
            if split != 'test':
                healthy[split] = torch.from_numpy(~f['fault_mask'].astype(bool).any(axis=(1, 2)))
    fit = readings['train'][healthy['train']]
    mean, sd = fit.mean((0, 1)), fit.std((0, 1), unbiased=False).clamp_min(1e-8)
    return {k: (v-mean)/sd for k,v in readings.items()}, healthy
