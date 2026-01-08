from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def build_ssp_loader(
    dataset,
    batch_size: int,
    num_batches: int,
    sampling_seed: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    collate_fn=None,
):
    """
    Build a DataLoader whose sampled subset truly depends on sampling_seed.
    We draw a subset of size batch_size * num_batches without replacement,
    then iterate it deterministically (shuffle=False).
    Returns (loader, indices).
    """
    n = len(dataset)
    need = batch_size * num_batches
    if need > n:
        raise ValueError(f"[SSP] need {need} samples (=batch_size*num_batches) but dataset has only {n}.")

    rng = np.random.default_rng(sampling_seed)
    idx = rng.choice(n, size=need, replace=False).tolist()

    subset = Subset(dataset, idx)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,  # randomness is in the index subset
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        collate_fn=collate_fn,
    )
    return loader, idx
