"""Compute raw-word equality and value errors from BF16 projection tensors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt

import numpy as np
import torch


def words(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def raw_bytes(bits: np.ndarray) -> bytes:
    return bits.astype("<u2", copy=False).tobytes()


def _float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


@dataclass
class Error:
    elements: int = 0
    different_words: int = 0
    nonfinite_words: int = 0
    max_abs: float = 0.0
    sum_squared: float = 0.0
    reference_squared: float = 0.0

    def add(self, other: Error) -> None:
        self.elements += other.elements
        self.different_words += other.different_words
        self.nonfinite_words += other.nonfinite_words
        self.max_abs = max(self.max_abs, other.max_abs)
        self.sum_squared += other.sum_squared
        self.reference_squared += other.reference_squared

    def record(self) -> dict:
        data = asdict(self)
        if self.nonfinite_words:
            data.update(max_abs=None, relative_l2=None, rmse=None)
        else:
            data.update(
                relative_l2=(sqrt(self.sum_squared / self.reference_squared)
                             if self.reference_squared else (0.0 if not self.sum_squared else None)),
                rmse=sqrt(self.sum_squared / self.elements) if self.elements else 0.0,
            )
        return data


def compare(reference: np.ndarray, actual: np.ndarray) -> Error:
    if reference.shape != actual.shape:
        raise ValueError("BF16 tensor shapes differ")
    first, second = _float(reference), _float(actual)
    valid = np.isfinite(first) & np.isfinite(second)
    invalid = reference.size - int(valid.sum())
    if invalid:
        first, second = first[valid], second[valid]
    delta = second.astype(np.float64) - first
    return Error(
        elements=reference.size,
        different_words=int(np.count_nonzero(reference != actual)),
        nonfinite_words=invalid,
        max_abs=float(np.abs(delta).max(initial=0.0)),
        sum_squared=float(np.sum(delta * delta)),
        reference_squared=float(np.sum(np.square(first, dtype=np.float64))),
    )


def projections(reference: np.ndarray, actual: np.ndarray, widths: tuple[int, int, int]) -> dict[str, Error]:
    boundaries = np.cumsum(widths)[:-1]
    parts = {
        kind: compare(a, b)
        for kind, a, b in zip("qkv", np.split(reference, boundaries, axis=-1),
                              np.split(actual, boundaries, axis=-1), strict=True)
    }
    total = Error()
    for value in parts.values():
        total.add(value)
    return {"all": total, **parts}


def logits_detail(reference: np.ndarray, actual: np.ndarray) -> dict:
    result = compare(reference, actual).record()
    a, b = _float(reference).reshape(-1), _float(actual).reshape(-1)
    if result["nonfinite_words"]:
        return dict(result, greedy_match=None, top5_overlap_count=None, kl_native_to_arm=None)
    # Stable ties follow ascending vocabulary position.
    top_a = np.argsort(-a, kind="stable")[:5]
    top_b = np.argsort(-b, kind="stable")[:5]
    a, b = a.astype(np.float64), b.astype(np.float64)
    a -= a.max()
    b -= b.max()
    a -= np.log(np.exp(a).sum())
    b -= np.log(np.exp(b).sum())
    return dict(result, greedy_match=bool(top_a[0] == top_b[0]),
                top5_overlap_count=len(set(top_a) & set(top_b)),
                kl_native_to_arm=max(0.0, float(np.sum(np.exp(a) * (a - b)))))
