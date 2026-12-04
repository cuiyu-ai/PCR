"""Portable raw-BF16 NPZ; no checkpoint or model framework dependency."""

from pathlib import Path

import numpy as np


def load_raw_fixture(path):
    """Return independent, C-contiguous little-endian uint16 BF16 arrays."""
    with np.load(Path(path), allow_pickle=False) as data:
        missing = {"activation", "weight", "bias"} - set(data.files)
        if missing:
            raise ValueError("missing fixture arrays: " + ", ".join(sorted(missing)))
        result = {}
        for key in ("activation", "weight", "bias"):
            value = data[key]
            if value.dtype.str != "<u2" or not value.flags.c_contiguous:
                raise TypeError(f"{key} must be C-contiguous little-endian uint16 BF16 bits")
            result[key] = value.copy()
    x, w, b = (result[key] for key in ("activation", "weight", "bias"))
    if x.ndim not in (2, 3) or w.ndim != 2 or b.ndim != 1:
        raise ValueError("expected activation [m,k]/[B,L,k], weight [n,k], bias [n]")
    if min(*x.shape, *w.shape, *b.shape) < 1 or x.shape[-1] != w.shape[1] or b.shape[0] != w.shape[0]:
        raise ValueError("incompatible or empty fixture shapes")
    return result


def load_cuda_fixture(path, device="cuda:0"):
    import torch

    raw = load_raw_fixture(path)
    return tuple(torch.from_numpy(raw[key].view(np.int16)).view(torch.bfloat16).to(device)
                 for key in ("activation", "weight", "bias"))
