"""Shared descriptive method IDs and names for benchmark JSON and displays."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType

from ._history import _historical_method_id


@dataclass(frozen=True, slots=True)
class Method:
    method_id: str
    name: str
    plot_name: str
    arithmetic_base_id: str
    committed: bool
    number: str


_METHODS = (
    Method('native_bf16', 'Native BF16', 'Native BF16',
           'native_bf16', False, '1'),
    Method('low_rank_corrected_bf16', 'Low-Rank Corrected BF16',
           'BF16 Encode–Correct', 'low_rank_corrected_bf16', False, '2'),
    Method('perturb_recompute_fp32', 'Perturb-and-Recompute FP32',
           'FP32 Perturb–Recompute', 'perturb_recompute_fp32', False, '3'),
    Method('pcr', 'PCR', 'PCR', 'native_bf16', True, '4'),
    Method('low_rank_corrected_bf16_commitment',
           'Low-Rank Corrected BF16 + commitment', 'BF16 Encode–Correct + commitment',
           'low_rank_corrected_bf16', True, '5'),
    Method('perturb_recompute_fp32_commitment',
           'Perturb-and-Recompute FP32 + commitment', 'FP32 Perturb–Recompute + commitment',
           'perturb_recompute_fp32', True, '6'),
    Method('pcr_batch1', 'PCR (batch size 1)', 'PCR (batch size 1)',
           'native_bf16', True, '4a'),
)

CANONICAL_METHOD_IDS = tuple(method.method_id for method in _METHODS)
METHODS = MappingProxyType({method.method_id: method for method in _METHODS})


def canonical_method_id(method_id: str) -> str:
    """Resolve a historical or canonical ID; unknown IDs fail explicitly."""
    if type(method_id) is not str:
        raise TypeError('method_id must be a string')
    resolved = _historical_method_id(method_id)
    if resolved not in METHODS:
        raise ValueError(f'unknown benchmark method ID: {method_id!r}')
    return resolved


def method_spec(method_id: str) -> Method:
    return METHODS[canonical_method_id(method_id)]


def method_name(method_id: str, *, plot: bool = False) -> str:
    """Exact long name for tables; compact allowed label for a figure legend."""
    if type(plot) is not bool:
        raise TypeError('plot must be bool')
    method = method_spec(method_id)
    return method.plot_name if plot else method.name


def ordered_method_ids(method_ids: Iterable[str]) -> list[str]:
    """Return unique canonical IDs in the fixed public comparison order."""
    selected = {canonical_method_id(method_id) for method_id in method_ids}
    return [method_id for method_id in CANONICAL_METHOD_IDS if method_id in selected]
