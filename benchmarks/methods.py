"""Shared descriptive method IDs and names for benchmark JSON and displays."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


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
COMPARISON_SCHEMA = 'pcr-comparison-v2'


def canonical_method_id(method_id: str) -> str:
    """Validate a benchmark method ID."""
    if type(method_id) is not str:
        raise TypeError('method_id must be a string')
    if method_id not in METHODS:
        raise ValueError(f'unknown benchmark method ID: {method_id!r}')
    return method_id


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


def _copy_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy_json(child) for child in value]
    return value


def normalize_comparison(data: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a comparison and fill its display labels from the method registry."""
    if not isinstance(data, Mapping):
        raise TypeError('comparison JSON must be an object')
    schema = data.get('schema')
    if schema != COMPARISON_SCHEMA:
        raise ValueError(f'expected {COMPARISON_SCHEMA}, got {schema!r}')
    result = _copy_json(data)
    design = result.get('design')
    if isinstance(design, dict) and 'arm_labels' in design:
        design['arm_labels'] = {key: method_name(key) for key in design['arm_labels']}
    return result
