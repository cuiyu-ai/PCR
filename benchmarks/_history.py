"""Private, in-memory normalization of historical comparison JSON.

Version 1 used implementation nicknames as method keys. Version 2 uses the
descriptive public IDs. This adapter does not rewrite source files or measured
values; opaque strings such as paths and source hashes are left unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CURRENT_SCHEMA = 'pcr-comparison-v2'
_HISTORICAL_SCHEMA = 'pcr-comparison-v1'
_METHOD_IDS = {
    'native': 'native_bf16',
    'p1': 'low_rank_corrected_bf16',
    'dual': 'perturb_recompute_fp32',
    'pcr': 'pcr',
    'p1_root': 'low_rank_corrected_bf16_commitment',
    'dual_root': 'perturb_recompute_fp32_commitment',
    'pcr_batch1': 'pcr_batch1',
}
_FIELD_IDS = {
    'wrong_native_accepted': 'native_receipt_matches',
    'p1_bf16_port': 'low_rank_corrected_bf16',
    'scheme2_dual_pass': 'perturb_recompute_fp32',
}


def _historical_method_id(value: str) -> str:
    """Resolve one historical method ID without modifying any other string."""
    return _METHOD_IDS.get(value, value)


def _normalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        result = {}
        for key, child in value.items():
            name = _FIELD_IDS.get(key, _METHOD_IDS.get(key, key))
            if name in result:
                raise ValueError(f'conflicting historical and current fields: {name!r}')
            result[name] = _normalize(child)
        return result
    if isinstance(value, (list, tuple)):
        return [_normalize(child) for child in value]
    if isinstance(value, str):
        return _historical_method_id(value)
    return value


def normalize_comparison(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return an independent current-schema view of a v1 or v2 comparison.

    The v1 mapping covers method dictionaries, execution-order lists, static
    arithmetic fields and the receipt-equality counter. A mixed-key collision
    is rejected rather than silently dropping a measurement.
    """
    if not isinstance(data, Mapping):
        raise TypeError('comparison JSON must be an object')
    schema = data.get('schema')
    if schema not in (_HISTORICAL_SCHEMA, CURRENT_SCHEMA):
        raise ValueError(f'unsupported comparison schema: {schema!r}')
    result = _normalize(data) if schema == _HISTORICAL_SCHEMA else _copy(data)
    result['schema'] = CURRENT_SCHEMA
    design = result.get('design')
    if isinstance(design, dict) and 'arm_labels' in design:
        from .methods import method_name

        design['arm_labels'] = {key: method_name(key) for key in design['arm_labels']}
    return result


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy(child) for child in value]
    return value
