"""Render PCR benchmark JSON as a Chinese Markdown report.

Measurements come from the supplied JSON; missing metrics remain unavailable.
Rendering uses only the Python standard library.

Expected records: one per (window,tokens,batch), with timings[scope][arm],
numerical[arm], verification[arm], resources[scope], and accounting[scope].
See the benchmark driver for the measurement procedure and numeric targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .methods import (
    CANONICAL_METHOD_IDS,
    canonical_method_id,
    method_name,
    method_spec,
    normalize_comparison,
)

ARM_ORDER = CANONICAL_METHOD_IDS[:6]
ARM_NUMBERS = {arm: method_spec(arm).number for arm in CANONICAL_METHOD_IDS}
ARM_LABELS = {arm: method_name(arm) for arm in CANONICAL_METHOD_IDS}
STAGE_ORDER = ('projection', 'prefill_layer0', 'prefill_all',
               'fresh_prefill_all', 'prefill_all_batch1')
STAGE_LABELS = {
    'projection': '单层 packed QKV 投影',
    'prefill_layer0': '仅首层接入的完整 prefill',
    'prefill_all': '全部层接入的完整 prefill（prepared）',
    'fresh_prefill_all': '全部层接入的完整 prefill（fresh）',
    'prefill_all_batch1': '全部层接入：提交批大小消融',
}
MISSING = '未测／未提供'


class ReportError(ValueError):
    """The input cannot support an unambiguous, finite measurement report."""


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _scalar(value: Any) -> float | None:
    direct = _number(value)
    if direct is not None:
        return direct
    for key in ('median', 'median_bytes', 'median_ms', 'value'):
        number = _number(_mapping(value).get(key))
        if number is not None:
            return number
    return None


def _fmt(value: Any, digits: int = 4) -> str:
    number = _scalar(value)
    if number is None:
        return MISSING
    if number == 0:
        return '0'
    if abs(number) < 10**(-digits):
        return f'{number:.3e}'
    return f'{number:,.{digits}f}'.rstrip('0').rstrip('.')


def _integer(value: Any) -> str:
    return f'{value:,}' if type(value) is int else MISSING


def _yes(value: Any) -> str:
    if type(value) is bool:
        return '是' if value else '否'
    return MISSING


def _accept_count(value: Any) -> str:
    return _integer(value) if type(value) is int else _yes(value)


def _resource_value(fields: Mapping[str, Any], key: str, scale: float = 1) -> str:
    if key not in fields:
        return MISSING
    value = _scalar(fields[key])
    return '不可用' if value is None else _fmt(value * scale)


def _text(value: Any) -> str:
    if value is None:
        return MISSING
    if type(value) is bool:
        return '是' if value else '否'
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_public_keys(value), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return str(value)


def _public_keys(value: Any) -> Any:
    if isinstance(value, Mapping):
        result = {}
        for key, child in value.items():
            try:
                name = canonical_method_id(key)
            except (TypeError, ValueError):
                name = key
            result[name] = _public_keys(child)
        return result
    if isinstance(value, (list, tuple)):
        return [_public_keys(child) for child in value]
    return value


def _cell(value: Any) -> str:
    return _text(value).replace('|', '\\|').replace('\r', '').replace('\n', '<br>')


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return MISSING + '。\n'
    result = ['| ' + ' | '.join(_cell(x) for x in headers) + ' |',
              '| ' + ' | '.join('---' for _ in headers) + ' |']
    for row in rows:
        if len(row) != len(headers):
            raise ReportError('table width differs from its header')
        result.append('| ' + ' | '.join(_cell(x) for x in row) + ' |')
    return '\n'.join(result) + '\n'


def _ordered(keys: Any, preferred: Sequence[str]) -> list[str]:
    available = set(keys)
    return [key for key in preferred if key in available] + sorted(available - set(preferred))


def _label(arm: str, design: Mapping[str, Any]) -> str:
    try:
        method = method_spec(arm)
    except (TypeError, ValueError):
        return str(_mapping(design.get('arm_labels')).get(arm, arm))
    # Use registry labels for recognized method IDs.
    return f'{method.number}．{method.name}'


def _stage(scope: str, design: Mapping[str, Any]) -> str:
    return str(_mapping(design.get('stage_labels')).get(scope, STAGE_LABELS.get(scope, scope)))


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _timing(record: Any) -> dict[str, Any] | None:
    record = _mapping(record)
    source = record.get('samples_ms')
    if source is not None:
        if not isinstance(source, list):
            raise ReportError('samples_ms must be a list')
        if not source:
            return None
        values = [_number(value) for value in source]
        if any(value is None or value <= 0 for value in values):
            raise ReportError('timing samples must be finite and strictly positive')
        median = statistics.median(values)
        reported = _number(record.get('median_ms'))
        if reported is not None and not math.isclose(reported, median, rel_tol=1e-6, abs_tol=5e-4):
            raise ReportError('reported timing median disagrees with samples_ms')
        return dict(median=median, p10=_quantile(values, .1), p90=_quantile(values, .9),
                    count=len(values), samples=values)
    median = _number(record.get('median_ms'))
    if median is None:
        return None
    if median <= 0:
        raise ReportError('timing median must be positive')
    return dict(median=median, p10=_number(record.get('p10_ms')),
                p90=_number(record.get('p90_ms')), count=None, samples=None)


def _minimum(values: Mapping[str, float], design: Mapping[str, Any]) -> str:
    if not values:
        return MISSING
    best = min(values.values())
    tied = [arm for arm, value in values.items()
            if math.isclose(value, best, rel_tol=1e-9, abs_tol=1e-12)]
    return '、'.join(_label(arm, design) for arm in tied)


def _committed(values: Mapping[str, float]) -> dict[str, float]:
    return {arm: value for arm, value in values.items()
            if arm in ('pcr', 'low_rank_corrected_bf16_commitment', 'perturb_recompute_fp32_commitment', 'pcr_batch1')}


def _metric_winners(values: Mapping[str, float], design: Mapping[str, Any],
                    higher: bool = False) -> tuple[str, str]:
    selected = {arm: -value if higher else value for arm, value in values.items()}
    return _minimum(selected, design), _minimum(_committed(selected), design)


def _flatten(value: Any, prefix: str = '') -> dict[str, Any]:
    if isinstance(value, Mapping):
        result = {}
        for key, nested in value.items():
            try:
                key = canonical_method_id(key)
            except (TypeError, ValueError):
                pass
            name = f'{prefix}.{key}' if prefix else str(key)
            result.update(_flatten(nested, name))
        return result
    return {prefix: value}


def _case_name(record: Mapping[str, Any], index: int) -> str:
    window = record.get('window', record.get('window_id', '?'))
    length = record.get('tokens', record.get('length', '?'))
    return f'窗口 {window}，输入 {length} tokens（案例 {index + 1}）'


def _tokens_per_call(record: Mapping[str, Any]) -> int | None:
    batch = record.get('batch', 1)
    tokens = record.get('tokens', record.get('length'))
    if type(batch) is int and batch > 0 and type(tokens) is int and tokens > 0:
        return batch * tokens
    return None


def _aggregate_overview(records: Sequence[Mapping[str, Any]], design: Mapping[str, Any]) -> list[str]:
    groups: dict[int, list[Mapping[str, Any]]] = {}
    for record in records:
        tokens = record.get('tokens')
        if type(tokens) is int and _mapping(record.get('timings')).get('prefill_all'):
            groups.setdefault(tokens, []).append(record)
    rows = []
    for tokens, cases in sorted(groups.items()):
        medians = {}
        for arm in ARM_ORDER:
            timings = [_timing(_mapping(_mapping(case['timings']).get('prefill_all')).get(arm))
                       for case in cases]
            if all(timings):
                medians[arm] = statistics.mean(timing['median'] for timing in timings)
        native, pcr = medians.get('native_bf16'), medians.get('pcr')
        change = None if native is None or pcr is None else (pcr / native - 1) * 100
        rows.append([tokens, len(cases), *(_fmt(medians.get(arm), 2) for arm in ARM_ORDER),
                     _fmt(change, 2), _minimum(_committed(medians), design)])
    if not rows:
        return []
    return ['## 完整 prefill 六组总表\n',
            '单位为毫秒。先对各窗口的重复计时取中位数，再对窗口等权平均。'
            '预生成扰动因子的结果列在此表，逐请求重新生成因子的结果见后文。\n',
            _table(['tokens', '窗口数', *(_label(arm, design) for arm in ARM_ORDER),
                    'PCR 比 Native BF16 增加 %', '同承诺组最低'], rows)]


def _comparison_overview(records: Sequence[Mapping[str, Any]], design: Mapping[str, Any]) -> list[str]:
    rows = []
    for record in records:
        scopes = _mapping(record.get('timings'))
        for scope in ('projection', 'prefill_all', 'fresh_prefill_all'):
            if scope not in scopes:
                continue
            measured = {arm: _timing(value) for arm, value in _mapping(scopes[scope]).items()}
            medians = {arm: value['median'] for arm, value in measured.items() if value is not None}
            if not medians:
                continue
            pcr = medians.get('pcr')
            rows.append([record.get('window', record.get('window_id', '?')),
                         record.get('tokens', record.get('length', '?')), _stage(scope, design),
                         _fmt(medians.get('native_bf16')), _fmt(pcr), _fmt(medians.get('low_rank_corrected_bf16_commitment')),
                         _fmt(medians.get('perturb_recompute_fp32_commitment')), _minimum(_committed(medians), design)])
    return ['## 各长度、各窗口的主要比较\n',
            _table(['窗口', '输入token', '范围', *(_label(arm, design) + ' ms'
                    for arm in ('native_bf16', 'pcr', 'low_rank_corrected_bf16_commitment', 'perturb_recompute_fp32_commitment')),
                    '同承诺组最低中位延迟'], rows),
            '每行都是该窗口独立重复的中位数，不跨窗口拼接成独立样本。'
            '附加承诺相同不意味着这些方法的数值输出或安全目标相同。\n']


def _timing_section(record: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    output = ['### 延迟与完成吞吐\n']
    timings = _mapping(record.get('timings'))
    if not timings:
        return output + [MISSING + '。\n']
    tokens = _tokens_per_call(record)
    for scope in _ordered(timings, STAGE_ORDER):
        output.append(f'#### {_stage(scope, design)}\n')
        rows, medians = [], {}
        for arm in _ordered(_mapping(timings[scope]), ARM_ORDER):
            measured = _timing(timings[scope][arm])
            if measured is None:
                rows.append([_label(arm, design), MISSING, MISSING, MISSING, MISSING, MISSING])
                continue
            median = measured['median']
            medians[arm] = median
            is_prefill = 'prefill' in scope
            throughput = tokens * 1000 / median if is_prefill and tokens is not None else None
            rows.append([_label(arm, design), _fmt(median),
                         f"{_fmt(measured['p10'])} / {_fmt(measured['p90'])}",
                         _integer(measured['count']), _fmt(1000 / median, 2),
                         _fmt(throughput, 2) if is_prefill else '不适用'])
        output.append(_table(['方法', '中位数 ms', 'P10 / P90 ms', '重复数',
                              '完成调用/s', 'prefill 输入 token/s'], rows))
        output.append(f'本组观测最低中位延迟：{_minimum(medians, design)}。\n')
        roots = _committed(medians)
        if len(roots) > 1:
            output.append(f'附加同类输出承诺的方法中，最低中位延迟：{_minimum(roots, design)}。'
                          '这只比较该项测量，不表示不同数值目标或安全保证相同。\n')
        baseline = medians.get('native_bf16')
        if baseline is not None and 'pcr' in medians:
            change = medians['pcr'] - baseline
            output.append(f'PCR 相对无承诺原生基线：中位数之差 {_fmt(change)} ms，'
                          f'变化 {_fmt(100 * change / baseline, 2)}%。'
                          '这是各臂中位数之差，不是配对差值的中位数或置信区间。\n')
    if 'prefill_all_batch1' in timings:
        batch4 = _timing(_mapping(timings['prefill_all_batch1']).get('pcr'))
        batch1 = _timing(_mapping(timings['prefill_all_batch1']).get('pcr_batch1'))
        if batch4 is not None and batch1 is not None:
            output.append('逐层提交与主配置的消融：主配置比 batch1 的中位数少 '
                          f"{_fmt(batch1['median'] - batch4['median'])} ms。"
                          '批大小与其他边界以本次 design 为准。\n')
    return output


def _stat_row(arm: str, branch: str, value: Any, design: Mapping[str, Any]) -> list[str]:
    stat = _mapping(value)
    elements, different = stat.get('elements'), stat.get('different_words')
    rate = (100 * different / elements if type(elements) is int and elements > 0
            and type(different) is int and 0 <= different <= elements else None)
    def metric(key: str) -> str:
        if stat.get(key) is None and stat.get('nonfinite_words', 0):
            return '不可定义（含非有限值）'
        if (key == 'relative_l2' and stat.get(key) is None
                and stat.get('reference_squared') == 0 and stat.get('sum_squared', 0) > 0):
            return '不可定义（参考范数为0）'
        return _fmt(stat.get(key), 6)
    return [_label(arm, design), branch, _integer(elements), _integer(different),
            _fmt(rate, 6), _integer(stat.get('nonfinite_words')),
            metric('max_abs'), metric('relative_l2'), metric('rmse')]


def _numerical_section(record: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    result = ['### 数值与完整模型行为\n',
              '“不同字数”计 BF16 元素的存储字不一致数，不是逐 bit Hamming 距离。'
              '误差参考和传播方式以本次 design 为准；全层传播后的位差不是独立算子的局部误差。\n']
    numerical = _mapping(record.get('numerical'))
    if not numerical:
        return result + [MISSING + '。\n']
    headers = ['方法', '分支', '元素数', '不同字数', '不一致 %', '非有限元素数',
               '最大绝对误差', '相对 L2', 'RMSE']
    for scope, label in (('layer0', '第0层 QKV'), ('all_layers', '全部接入层的 QKV')):
        rows = []
        for arm in _ordered(numerical, ARM_ORDER):
            stats = _mapping(_mapping(numerical[arm]).get(scope))
            if not stats:
                continue
            for branch in ('all', 'q', 'k', 'v'):
                if branch in stats:
                    rows.append(_stat_row(arm, branch.upper(), stats[branch], design))
        result.append(f'#### {label}\n')
        result.append(_table(headers, rows))
        winner_rows = []
        for key, title in (('different_words', 'ALL 不同字数'), ('max_abs', 'ALL 最大绝对误差'),
                           ('relative_l2', 'ALL 相对L2'), ('rmse', 'ALL RMSE')):
            measurements = {}
            for arm, values in numerical.items():
                stat = _mapping(_mapping(_mapping(values).get(scope)).get('all'))
                value = _number(stat.get(key))
                if value is not None:
                    measurements[arm] = value
            if measurements:
                winner_rows.append([title, *_metric_winners(measurements, design)])
        if winner_rows:
            result.append(_table(['指标（越低越好）', '全组观测最小／并列',
                                  '附加承诺方法中的观测最小／并列'], winner_rows))
    rows = []
    for arm in _ordered(numerical, ARM_ORDER):
        values = _mapping(numerical[arm])
        for scope, label in (('kv', 'KV cache'), ('logits', '末 token logits')):
            stat = _mapping(values.get(scope))
            # Accept either a direct statistic or an explicit all statistic.
            if 'all' in stat:
                stat = _mapping(stat['all'])
            if stat:
                rows.append(_stat_row(arm, label, stat, design))
    result.append('#### KV cache 与末 token logits\n')
    result.append(_table(headers, rows))
    result.append(_table(['方法', 'greedy 下一 token 一致', 'top-5 重合数',
                          'KL(native‖arm)，nats', '指定顺序FP32参考对照'], [
        [_label(arm, design), _yes(_mapping(numerical[arm]).get('greedy_match')),
         _integer(_mapping(numerical[arm]).get('top5_overlap_count')),
         _fmt(_mapping(_mapping(numerical[arm]).get('logits')).get('kl_native_to_arm'), 8),
         _yes(_mapping(numerical[arm]).get('ordered_reference_matches'))]
        for arm in _ordered(numerical, ARM_ORDER)]))
    result.append('下一 token 或 top-5 对照不是困惑度、任务准确率或生成质量评估。\n')
    layer_rows = []
    for arm in _ordered(numerical, ARM_ORDER):
        layers = _mapping(numerical[arm]).get('layers', [])
        if not isinstance(layers, list):
            continue
        for layer in layers:
            if not isinstance(layer, Mapping):
                continue
            for branch in ('all', 'q', 'k', 'v'):
                if branch in layer:
                    layer_rows.append([_integer(layer.get('layer'))] +
                                      _stat_row(arm, branch.upper(), layer[branch], design))
    if layer_rows:
        result.extend(['<details>\n<summary>逐层 Q/K/V 数值明细（本次全部已提供记录）</summary>\n',
                       _table(['层号'] + headers, layer_rows), '</details>\n'])
    return result


def _verification_section(record: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    result = ['### 承诺与验证者成本\n']
    verification = _mapping(record.get('verification'))
    rows = []
    for arm in _ordered(verification, ARM_ORDER):
        for scope, value in _mapping(verification[arm]).items():
            fields = _mapping(value)
            if not fields:
                continue
            rows.append([_label(arm, design), scope, _fmt(fields.get('reference_ms')),
                         _fmt(fields.get('cpu_output_copy_ms')), _fmt(fields.get('cpu_root_ms')),
                         _fmt(fields.get('total_ms')), _text(fields.get('checked')),
                         _accept_count(fields.get('valid')), _accept_count(fields.get('native_receipt_matches')),
                         _yes(fields.get('wrong_task_accepted')), _yes(fields.get('tampered_root_accepted'))])
    result.append(_table(['方法', '覆盖', '独立复算 ms', '输出拷贝 ms', 'CPU 核根 ms',
                          '总计 ms', '检查量', '匹配参考通过数', '与原生回执相同数',
                          '错误任务接受', '篡改根接受'], rows))
    result.append('各方法必须按自己的明确数值规格独立复算。PCR 与原生回执应相同；'
                  '确有数值偏差的移植臂可以与其自己的正确参考通过，同时与原生根不同。'
                  '“与原生回执相同数”统计根和标签相等的数量，与错误任务及篡改根的接受控制分列。'
                  '完整根核验、开片成员关系和抽样正确性是不同验证操作；独立参考的计算与搬运不免费。\n')
    result.append('验证延迟若没有重复样本，只是单次同步墙钟/proxy分解；不能与多次中位生产延迟混成稳定比值或置信结论。\n')
    receipts = record.get('commitment')
    if receipts is not None:
        result.append(_table(['本次承诺字段', '记录'], [[k, _text(v)] for k, v in _flatten(receipts).items()]))
    return result


def _resource_section(record: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    result = ['### 显存、持续吞吐、能量与硬件计数\n']
    resources = _mapping(record.get('resources'))
    if not resources:
        return result + [MISSING + '。本案例不复用其他长度或历史运行的资源值。\n']
    for scope in _ordered(resources, STAGE_ORDER):
        group = _mapping(resources[scope])
        result.append(f'#### {_stage(scope, design)}\n')
        resident = _mapping(group.get('attributed_resident_bytes'))
        memory = _mapping(group.get('memory'))
        memory_summary = _mapping(memory.get('summary'))
        arms = _ordered(set(resident) | set(memory_summary), ARM_ORDER)
        rows, costs = [], {}
        fields = ('torch_peak_allocated_bytes', 'torch_added_peak_allocated_bytes',
                  'torch_peak_reserved_bytes', 'cupy_sampled_peak_used_bytes',
                  'nvml_sampled_peak_device_used_bytes', 'nvml_sampled_peak_process_used_bytes')
        for arm in arms:
            values = _mapping(memory_summary.get(arm))
            peak = _scalar(values.get('torch_added_peak_allocated_bytes'))
            if peak is not None:
                costs[arm] = peak
            cells = [_label(arm, design), _resource_value(resident, arm, 1 / 2**20)]
            for name in fields:
                cells.append(_resource_value(values, name, 1 / 2**20))
            rows.append(cells)
        result.append(_table(['方法', '私有常驻 MiB', 'Torch allocated 峰值 MiB',
                              'allocated 峰值增量 MiB', 'Torch reserved 峰值 MiB',
                              'CuPy used 采样峰值 MiB', '板卡 used 采样峰值 MiB',
                              '进程 used 采样峰值 MiB'], rows))
        if costs:
            result.append(_table(['内存指标', '全组观测最小／并列', '附加承诺方法观测最小／并列'],
                                 [['Torch allocated峰值增量', *_metric_winners(costs, design)]]))
        sustained = _mapping(group.get('sustained'))
        summary = _mapping(sustained.get('summary'))
        rows, energies = [], {}
        for arm in _ordered(summary, ARM_ORDER):
            values = _mapping(summary[arm])
            energy = _scalar(values.get('energy_j_per_call'))
            if energy is not None:
                energies[arm] = energy
            rows.append([_label(arm, design), _resource_value(values, 'calls_per_second'),
                         _resource_value(values, 'units_per_second'),
                         _resource_value(values, 'energy_j_per_call'),
                         _resource_value(values, 'energy_j_per_unit'),
                         _resource_value(values, 'mean_board_power_w'),
                         _resource_value(values, 'max_temperature_c')])
        result.append(_table(['方法', '持续完成调用/s', '持续单位/s', 'J/调用', 'J/单位',
                              '平均板卡功率 W', '最高温度 °C'], rows))
        telemetry_fields = ('mean_gpu_utilization_pct', 'mean_memory_utilization_pct',
                            'mean_sm_clock_mhz', 'mean_memory_clock_mhz')
        if any(any(key in _mapping(values) for key in telemetry_fields) for values in summary.values()):
            result.append(_table(['方法', 'GPU利用率区间均值 %', '显存利用率区间均值 %',
                                  'SM时钟区间均值 MHz', '显存时钟区间均值 MHz'],
                                 [[_label(arm, design)] + [_resource_value(_mapping(summary[arm]), key)
                                  for key in telemetry_fields] for arm in _ordered(summary, ARM_ORDER)]))
            result.append('遥测均值是每个测量区间内轮询样本的算术均值，再对重复区间取中位数；'
                          '不是时间加权利用率、SM occupancy或已测带宽。\n')
        if summary:
            result.append(f"持续测试单位：{_text(sustained.get('unit'))}；"
                          f"每调用单位数：{_text(sustained.get('units_per_call'))}。\n")
        winner_rows = []
        if energies:
            winner_rows.append(['J/调用（低）', *_metric_winners(energies, design)])
        for key, title in (('calls_per_second', '持续完成调用/s（高）'),
                           ('units_per_second', '持续单位/s（高）')):
            values = {arm: number for arm, values in summary.items()
                      if (number := _scalar(_mapping(values).get(key))) is not None}
            if values:
                winner_rows.append([title, *_metric_winners(values, design, higher=True)])
        if winner_rows:
            result.append(_table(['资源指标', '全组观测最佳／并列',
                                  '附加承诺方法观测最佳／并列'], winner_rows))
        methods = sorted({str(row.get('energy_method')) for row in sustained.get('records', [])
                          if isinstance(row, Mapping) and row.get('energy_method')})
        if methods:
            result.append('能量来源：' + '、'.join(methods) + '。\n')
        utilization_rows = []
        raw_records = list(memory.get('records', [])) + list(sustained.get('records', []))
        for arm in _ordered({r['arm'] for r in raw_records if isinstance(r, Mapping) and 'arm' in r}, ARM_ORDER):
            samples = []
            for row in raw_records:
                if isinstance(row, Mapping) and row.get('arm') == arm:
                    samples.extend(s for s in row.get('samples', []) if isinstance(s, Mapping))
            fields = []
            for key in ('gpu_utilization_pct', 'memory_utilization_pct', 'temperature_c',
                        'sm_clock_mhz', 'memory_clock_mhz'):
                values = [number for sample in samples if (number := _number(sample.get(key))) is not None]
                fields.append(f'{_fmt(min(values), 2)}–{_fmt(max(values), 2)}' if values else '不可用')
            utilization_rows.append([_label(arm, design), *fields])
        if utilization_rows:
            result.append(_table(['方法', 'GPU利用率样本范围 %', '显存利用率样本范围 %',
                                  '温度样本范围 °C', 'SM时钟样本范围 MHz',
                                  '显存时钟样本范围 MHz'], utilization_rows))
            result.append('以上为轮询样本范围，非时间加权平均；没有对应记录的频率或P-state仍为未测。\n')
        counters = _mapping(memory.get('hardware_counters')) or _mapping(sustained.get('hardware_counters'))
        if counters:
            result.append(_table(['硬件计数项', '本次记录'], [[key, _text(value)]
                                 for key, value in _flatten(counters).items()]))
        else:
            result.append('真实 DRAM 读写、SM occupancy 与实际 kernel 启动硬件计数：未提供。\n')
    result.append('allocator allocated/reserved、CuPy 池和 NVML 设备/进程读数不能相加当作唯一峰值。'
                  'NVML/CuPy 轮询峰值可能漏掉短峰；利用率不是 occupancy 或已测带宽。'
                  '板卡能量包含背景与空闲，采样功率积分与硬件累计能量必须分清。\n')
    return result


def _accounting_section(record: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    result = ['### 静态工作量、逻辑 I/O 与实现开销\n']
    accounting = _mapping(record.get('accounting'))
    if not accounting:
        return result + [MISSING + '。未从耗时反推 FLOP、带宽或能耗。\n']
    for scope in _ordered(accounting, STAGE_ORDER):
        item = _mapping(accounting[scope])
        result.append(f'#### {_stage(scope, design)}\n')
        context = [[key, _text(value)] for key, value in item.items() if key not in ('arms', 'commitment')]
        if context:
            result.append(_table(['计数范围', '记录'], context))
        arms = _mapping(item.get('arms'))
        flattened = {arm: _flatten(value) for arm, value in arms.items()}
        keys = sorted({key for value in flattened.values() for key in value})
        order = _ordered(arms, ARM_ORDER)
        result.append(_table(['字段（单位以键名为准）'] + [_label(a, design) for a in order],
                             [[key] + [_text(flattened[arm].get(key)) for arm in order] for key in keys]))
        comparisons = []
        for key in ('large_products', 'nominal_fma', 'delta_fma', 'resident_bytes'):
            measurements = {arm: number for arm in order
                            if (number := _number(flattened[arm].get(key))) is not None}
            if measurements:
                comparisons.append([key, *_metric_winners(measurements, design)])
        if comparisons:
            result.append(_table(['逻辑指标（只比较计数）', '全组最低值／并列',
                                  '附加承诺方法最低值／并列'], comparisons))
        commitment = item.get('commitment')
        if commitment is not None:
            result.append(_table(['承诺逻辑计量项', '本次记录'],
                                 [[key, _text(value)] for key, value in _flatten(commitment).items()]))
    result.append('名义 FMA、每步统计、薄乘、norm 扫描、静态读写和启动次数只是逻辑计数。'
                  '它们既不等于不可规避工作下界，也不等于已测 DRAM、硬件指令数或能耗。\n')
    return result


def _qualitative_section(data: Mapping[str, Any]) -> list[str]:
    rows = [
        ('数值目标与参考', 'Native BF16 与指定顺序 FP32 clean 必须分开；Low-Rank Corrected BF16 是浮点编码/校正路径，不是原论文的有限域完整协议。'),
        ('存储、bias 与舍入', '逐字节读取 BF16 存储；packed/separate、bias epilogue、归约顺序和 dtype 都属于 profile。'),
        ('严格正确性', 'PCR 非干扰依赖固定后端重现、只读访问、正确 event 与生命周期；不是任意运行环境的无条件保证。'),
        ('认证通过率与 mask', '纯原生输出承诺不使用恢复认证 mask；不得把未提供的通过率填成100%。'),
        ('原 FP32 与量化损失', '本次原生目标为 BF16；若没有另行 FP32 原模型实验，相对原 FP32 损失仍未测。'),
        ('语言质量', 'greedy/top-5、KV 与 logits 对照不能替代困惑度、下游任务或多步生成质量。'),
        ('独立参考与覆盖', '完整 native replay、GPU/CPU 根对照和仅抽样检查需分别描述；仅报告本次数据实际覆盖。'),
        ('硬件确定性与移植', '跨 GPU、库版本、算法选择和并发场景需要重新验证，不由一次位串相同推出。'),
        ('主 GEMM 与真实复用', 'PCR 主路生产一次原生 QKV，主图与只读 consumer 共享其结果；额外哈希依然付费。'),
        ('低秩编码与薄乘', 'Low-Rank Corrected BF16 与 Perturb-and-Recompute FP32 的编码、薄乘或独立 clean 计算应在静态 accounting 中列出；不能只数一个主 GEMM。'),
        ('每 FMA 路径统计', '无本次计数则未提供；输出承诺本身不要求逐 FMA sumabs，也不证明其执行。'),
        ('norm/归约融合', 'consumer 只读输出不意味着任意统计免费；未实现/未测的统计融合不能计为收益。'),
        ('clean 重算与分块摘要', '本对照中的 Perturb-and-Recompute FP32 执行独立完整 clean；选择性回退和分段摘要未纳入本次测量。'),
        ('逻辑 I/O 与物化', '静态字节、避免物化和实测 DRAM 访问分开；现有工作区不代表峰值显存全部成本。'),
        ('临时存储与峰值 VRAM', '需计被借用张量保留、树/工作区、readback、allocator reserve 及动态峰值。'),
        ('prepared/fresh 边界', 'prepared 的因素/登记成本不得冒充 fresh；fresh 以本次驱动定义和计时为准。'),
        ('重复、不确定性与尾部', 'P10/P90 是当前重复样本描述；少量重复不支撑可靠 P99、SLA 或跨文本总体推断。'),
        ('吞吐与能量', 'prefill 输入token/s不等于decode输出token/s；能量只使用本次已提供的硬件计数/采样。'),
        ('承诺与证明大小', '32字节根、任务标签、Merkle opening、完整trace和执行证明不是同一种对象；根不是完整网络消息大小。'),
        ('公开验证者成本', 'membership 不证明正确值；独立参考的完整计算/缓存、搬运和核根应明确计费。'),
        ('任务与身份绑定', '公开哈希绑定声明，不认证身份；签名、payee、任务分配和去重须由外部协议实现。'),
        ('新鲜工作与缓存', '固定输入可缓存输出/树，换 nonce 仍可作答；未建立完整新鲜矩阵乘法下界。'),
        ('预处理、摊销与重启', '共享前缀、按token查表、低秩捷径及私有重启策略未纳入本次基准。'),
        ('对抗输入与伪造统计', '本次包含所列回执篡改对照；恶意worker、输入选择和统计伪造策略未评估。'),
        ('动态 KV/稀疏/MoE', '当前 packed QKV prefill 实例不等于已经验证 KV/专家缓存或Attention/MLP的通用复用。'),
        ('VDF与顺序性', 'GEMM可并行；本接口不提供VDF或顺序延迟保证。'),
        ('共识与分布式', 'BFT、多agent判断、难度校准与多GPU扩展未纳入本实现及基准。'),
        ('状态生命周期', '只读借用直到done；record_stream防回收，不自动禁止原地写；共享committer与observer状态必须隔离。'),
        ('训练与权重更新', '当前是固定权重推理，训练/反向传播/权重更新时的合同和收益未被此结果覆盖。'),
        ('测量适用范围', '结果仅对应本次模型、请求、运行配置与硬件；不自动推广至其他模型或平台。'),
    ]
    result = ['## 理论、协议与全部指标边界\n',
              _table(['维度', '可支持的结论／尚未覆盖项'], rows)]
    extra = data.get('qualitative')
    if extra is not None:
        result.extend(['### 本次驱动补充的定性记录\n',
                       _table(['字段', '记录'], [[key, _text(value)] for key, value in _flatten(extra).items()])])
    return result


def render_report(data: Mapping[str, Any], *, source_name: str | None = None,
                  source_sha256: str | None = None, allow_partial: bool = False) -> str:
    """Render the supplied benchmark measurements as Markdown."""
    if not isinstance(data, Mapping):
        raise ReportError('top-level JSON must be an object')
    if data.get('status') != 'complete' and not allow_partial:
        raise ReportError('report requires status=complete; use allow_partial explicitly for an incomplete report')
    data = normalize_comparison(data)
    records = data.get('records')
    if not isinstance(records, list) or not records or any(not isinstance(r, Mapping) for r in records):
        raise ReportError('records must be a nonempty list of case objects')
    design = _mapping(data.get('design'))
    environment = _mapping(data.get('environment', data.get('env')))
    result = ['# PCR 六组对照实验\n',
              '本报告汇总同一次 prefill 内的 packed QKV 结果共享实验，'
              '以输出承诺为案例。计时、数值和资源数据对应随附 JSON 中的同一组请求。\n']
    if data.get('status') != 'complete':
        result.append('> **未完成运行**：以下内容只能作为部分记录，不能当作完整对照或最终结论。\n')
    # Retain optional source parameters for API compatibility.
    overview = [('状态', data.get('status')), ('案例数量', len(records))]
    for key in ('started_utc', 'finished_utc', 'completed_utc'):
        if key in data:
            overview.append((key, data[key]))
    result.append(_table(['运行概况', '记录'], overview))
    result.extend(_aggregate_overview(records, design))
    display_design = dict(design)
    if 'arms' in display_design:
        display_design['arms'] = [method_name(arm) for arm in display_design['arms']]
    if 'arm_labels' in display_design:
        display_design['arm_labels'] = {canonical_method_id(arm): method_name(arm)
                                        for arm in _mapping(display_design['arm_labels'])}
    result.extend(['## 环境与实验设计\n',
                   _table(['环境字段', '本次记录'], [[key, _text(value)] for key, value in _flatten(environment).items()]),
                   _table(['设计字段', '本次记录'], [[key, _text(value)] for key, value in _flatten(display_design).items()]),
                   '### 如何阅读排名与吞吐\n',
                   '“最低”仅指该案例、该指标的观测值，不是全局最优或统计显著。'
                   '执行次/s定义为1000除以该scope的中位毫秒；prefill输入token/s定义为'
                   'batch×输入长度×1000除以中位毫秒。持续循环吞吐另按实际计数报告。'
                   '数值目标、是否附承诺、prepared/fresh与验证成本不同时，不能只按一列排名宣布整体优越。\n'])
    result.extend(_comparison_overview(records, design))
    seen = set()
    for index, record in enumerate(records):
        key = (record.get('window', record.get('window_id')),
               record.get('tokens', record.get('length')), record.get('batch', 1))
        if key in seen:
            raise ReportError(f'duplicate window/tokens/batch record: {key}')
        seen.add(key)
        result.append(f'## {_case_name(record, index)}\n')
        if record.get('factor_preparation') is not None:
            result.extend(['### 因素准备与冷启动记录\n',
                           _table(['字段', '本次记录'], [[name, _text(value)] for name, value in
                                  _flatten(record['factor_preparation']).items()]),
                           '本项只展示驱动记录的准备过程。prepared不重复收取已驻留因素；'
                           'fresh时重新生成的成本在fresh完整scope内计入，不能通过相减推导未测子阶段。\n'])
        result.extend(_timing_section(record, design))
        result.extend(_numerical_section(record, design))
        result.extend(_verification_section(record, design))
        result.extend(_resource_section(record, design))
        result.extend(_accounting_section(record, design))
    for key, title in (('commitment', '本次全局承诺记录'), ('verification', '本次全局验证记录')):
        if data.get(key) is not None:
            result.extend([f'## {title}\n', _table(['字段', '记录'],
                           [[name, _text(value)] for name, value in _flatten(data[key]).items()])])
    result.extend(_qualitative_section(data))
    result.append('所比较的浮点数值端口不代表原论文的有限域完整协议。'
                  '输出承诺、独立参考正确性、工作新鲜性与安全共识分别需要各自前提。\n')
    return '\n'.join(result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='本次实验JSON')
    parser.add_argument('--output', type=Path, help='中文Markdown；省略则写stdout')
    parser.add_argument('--allow-partial', action='store_true', help='显式生成带未完成标记的部分报告')
    parser.add_argument('--force', action='store_true', help='允许覆盖指定报告文件')
    args = parser.parse_args(argv)
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error('output must not replace the input JSON')
    if args.output is not None and args.output.exists() and not args.force:
        parser.error('output exists; select a new path or pass --force')
    try:
        raw = args.input.read_bytes()
        def invalid_constant(value: str) -> None:
            raise ReportError(f'nonfinite JSON constant: {value}')
        data = json.loads(raw, parse_constant=invalid_constant)
        report = render_report(data, source_name=args.input.name,
                               source_sha256=hashlib.sha256(raw).hexdigest(),
                               allow_partial=args.allow_partial)
        if args.output is None:
            sys.stdout.write(report)
        else:
            args.output.write_text(report, encoding='utf-8', newline='\n')
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'report: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
