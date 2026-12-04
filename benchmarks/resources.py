"""Resource measurements for caller-supplied benchmark operations.

operations is an insertion-ordered mapping {arm_name: zero_argument_callable}.
Callables must perform/enqueue the complete operation being compared and must
not accumulate returned objects across calls. The callable resolves CPU futures
and verifiers included in its timing scope. Device synchronization waits for
enqueued work on all streams; deferred Python work requires an explicit call.

All models, fixtures, allocators, callbacks and retained control buffers are
prepared by the caller. Probes retain allocator pools and precision/backend
settings. Arms share this setup, so measured allocation increments are relative
to the retained environment rather than isolated minimum footprints. Torch/CuPy
views may share storage and must be accounted for once.

memory_peaks: exact Torch caching-allocator high-water counters, plus sampled
CuPy default-pool and NVML device/current-process usage. Sampling can miss
short-lived peaks; unavailable process memory is represented by None.
sustained: randomized repeated serial saturation intervals, wall throughput and
NVML board energy. Counter energy is preferred; sampled-power integration is
an explicitly labeled fallback. No idle subtraction, CPU/whole-system energy,
service throughput, or whole-model token rate is inferred automatically.

GPU dependencies are loaded by measurement entry points. Unavailable metrics
remain None. static_commitment and projection_accounting describe logical
operations and array accesses, separately from physical performance counters.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import random
import threading
import time
from bisect import bisect_left
from collections.abc import Mapping
from statistics import mean, median


class _MemoryInfo(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong),
                ('used', ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class _ProcessV1(ctypes.Structure):
    _fields_ = [('pid', ctypes.c_uint), ('usedGpuMemory', ctypes.c_ulonglong)]


class _ProcessV2(ctypes.Structure):
    # CUDA 12.6 nvml.h: Get*RunningProcesses_v3 still takes nvmlProcessInfo_t,
    # which aliases this v2 struct. The protected-memory detail struct is NOT
    # its ABI and must not be substituted here.
    _fields_ = [('pid', ctypes.c_uint), ('usedGpuMemory', ctypes.c_ulonglong),
                ('gpuInstanceId', ctypes.c_uint), ('computeInstanceId', ctypes.c_uint)]


def _hardware_counters():
    return {'collected': False, 'backend': None, 'dram_read_bytes': None,
            'dram_write_bytes': None, 'sm_occupancy_pct': None,
            'measured_kernel_launches': None,
            'reason': 'No CUPTI/Nsight hardware-counter collection. NVML utilization is '
                      'not SM occupancy, bandwidth, or DRAM byte traffic.'}


class NVML:
    """Small optional NVML adapter; refuses ambiguous CUDA/NVML association."""

    def __init__(self, torch, device):
        self._initialized = False
        self.lib = (ctypes.WinDLL('nvml.dll') if os.name == 'nt'
                    else ctypes.CDLL('libnvidia-ml.so.1'))
        self.handle = ctypes.c_void_p()
        self._check(self._function('nvmlInit_v2', [])(), 'initialization')
        self._initialized = True
        try:
            count = ctypes.c_uint()
            self._check(self._function('nvmlDeviceGetCount_v2', [ctypes.POINTER(ctypes.c_uint)])(
                ctypes.byref(count)), 'device count')
            get_handle = self._function('nvmlDeviceGetHandleByIndex_v2',
                                        [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)])
            get_uuid = self._function('nvmlDeviceGetUUID',
                                      [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])
            requested_uuid = getattr(torch.cuda.get_device_properties(device), 'uuid', None)
            if requested_uuid is not None:
                requested_uuid = str(requested_uuid).lower().removeprefix('gpu-')
            found = []
            for index in range(count.value):
                handle = ctypes.c_void_p()
                self._check(get_handle(index, ctypes.byref(handle)), 'device handle')
                uuid = ctypes.create_string_buffer(96)
                self._check(get_uuid(handle, uuid, len(uuid)), 'device UUID')
                actual_uuid = uuid.value.decode('ascii').lower().removeprefix('gpu-')
                if ((requested_uuid is not None and actual_uuid == requested_uuid) or
                        (requested_uuid is None and count.value == 1 and
                         torch.cuda.device_count() == 1 and device.index == 0)):
                    found.append((handle, index, uuid.value.decode('ascii')))
            if len(found) != 1:
                raise RuntimeError('Cannot unambiguously associate CUDA device with NVML')
            self.handle, self.index, self.uuid = found[0]
            name = ctypes.create_string_buffer(128)
            status = self._function('nvmlDeviceGetName',
                                    [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])(
                                        self.handle, name, len(name))
            self.name = name.value.decode('utf-8', errors='replace') if status == 0 else None
            self.pid = os.getpid()
        except BaseException:
            self.close()
            raise

    def _function(self, name, arguments):
        function = getattr(self.lib, name)
        function.argtypes = arguments
        function.restype = ctypes.c_int
        return function

    @staticmethod
    def _check(status, operation):
        if status:
            raise RuntimeError(f'NVML {operation} failed with status {status}')

    def _unsigned(self, name, ctype=ctypes.c_uint, *extra):
        try:
            result = ctype()
            args = [ctypes.c_void_p] + [ctypes.c_uint] * len(extra) + [ctypes.POINTER(ctype)]
            status = self._function(name, args)(self.handle, *extra, ctypes.byref(result))
            return int(result.value) if status == 0 else None
        except (AttributeError, OSError):
            return None

    def energy_mj(self):
        return self._unsigned('nvmlDeviceGetTotalEnergyConsumption', ctypes.c_ulonglong)

    def _process_rows(self, base):
        errors = []
        for suffix, structure in (('_v3', _ProcessV2), ('_v2', _ProcessV2), ('', _ProcessV1)):
            name = base + suffix
            try:
                function = self._function(name, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                                                 ctypes.POINTER(structure)])
            except AttributeError:
                continue
            capacity = 16
            for _ in range(2):
                count = ctypes.c_uint(capacity)
                rows = (structure * capacity)()
                status = function(self.handle, ctypes.byref(count), rows)
                if status == 0:
                    if count.value > capacity:
                        return None, name + ':invalid_count'
                    return list(rows[:count.value]), name + ':ok'
                if status == 7 and capacity < count.value <= 4096:
                    capacity = count.value + 4
                    continue  # NVML_ERROR_INSUFFICIENT_SIZE; bounded retry.
                errors.append(f'{name}:status_{status}')
                break
        return None, ';'.join(errors) if errors else 'function_unavailable'

    def process_memory(self):
        values = {}
        states = {}
        matched = unavailable = False
        for kind in ('Compute', 'Graphics'):
            rows, status = self._process_rows('nvmlDeviceGet' + kind + 'RunningProcesses')
            states[kind.lower()] = status
            if rows is None:
                continue
            for row in rows:
                if int(row.pid) != self.pid:
                    continue
                matched = True
                value = int(row.usedGpuMemory)
                if value >= 2**63:
                    # NVML_VALUE_NOT_AVAILABLE is unsigned(-1), notably under
                    # Windows WDDM. Represent this missing reading as None.
                    unavailable = True
                    continue
                instance = (int(getattr(row, 'gpuInstanceId', 0xffffffff)),
                            int(getattr(row, 'computeInstanceId', 0xffffffff)))
                # Compute/graphics lists can report the same process/storage.
                # Deduplicate an instance rather than adding both list entries.
                values[instance] = max(values.get(instance, 0), value)
        if unavailable:
            return None, 'driver_reported_unavailable', states
        if values:
            return sum(values.values()), 'available_driver_reported', states
        return None, 'pid_not_reported' if not matched else 'unavailable', states

    def snapshot(self, *, include_process=True):
        power = self._unsigned('nvmlDeviceGetPowerUsage')
        result = {'power_w': None if power is None else power / 1000.0,
                  'temperature_c': self._unsigned('nvmlDeviceGetTemperature', ctypes.c_uint, 0),
                  'sm_clock_mhz': self._unsigned('nvmlDeviceGetClockInfo', ctypes.c_uint, 1),
                  'memory_clock_mhz': self._unsigned('nvmlDeviceGetClockInfo', ctypes.c_uint, 2),
                  'device_used_bytes': None, 'gpu_utilization_pct': None,
                  'memory_utilization_pct': None, 'process_used_bytes': None,
                  'process_memory_status': 'not_requested', 'process_api_status': None}
        try:
            memory = _MemoryInfo()
            if self._function('nvmlDeviceGetMemoryInfo',
                              [ctypes.c_void_p, ctypes.POINTER(_MemoryInfo)])(
                                  self.handle, ctypes.byref(memory)) == 0:
                result['device_used_bytes'] = int(memory.used)
            utilization = _Utilization()
            if self._function('nvmlDeviceGetUtilizationRates',
                              [ctypes.c_void_p, ctypes.POINTER(_Utilization)])(
                                  self.handle, ctypes.byref(utilization)) == 0:
                result['gpu_utilization_pct'] = int(utilization.gpu)
                result['memory_utilization_pct'] = int(utilization.memory)
        except (AttributeError, OSError):
            pass
        if include_process:
            (result['process_used_bytes'], result['process_memory_status'],
             result['process_api_status']) = self.process_memory()
        return result

    def metadata(self):
        limit = self._unsigned('nvmlDeviceGetPowerManagementLimit')
        return {'available': True, 'device_index': self.index, 'uuid': self.uuid,
                'name': self.name, 'power_limit_w': None if limit is None else limit / 1000.0,
                'energy_counter_available': self.energy_mj() is not None,
                'pid': self.pid, 'process_memory_scope': 'Driver-reported current PID; '
                'WDDM or unsupported values are None; compute/graphics instance entries deduplicated.'}

    def close(self):
        if self._initialized:
            self._function('nvmlShutdown', [])()
            self._initialized = False


def _environment(device):
    import torch
    try:
        import cupy as cp
    except ImportError:
        cp = None
    selected = torch.device(device)
    if selected.type != 'cuda':
        raise ValueError('This helper measures CUDA devices only')
    if selected.index is None:
        selected = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(selected)
    if cp is not None:
        cp.cuda.Device(selected.index).use()
    try:
        nvml = NVML(torch, selected)
        nvml_info = nvml.metadata()
    except (OSError, AttributeError, RuntimeError) as error:
        nvml, nvml_info = None, {'available': False, 'error': str(error)}
    return torch, cp, selected, nvml, nvml_info


def _validate(operations, warmup, repeats, interval):
    if (not isinstance(operations, Mapping) or not operations or
            any(not isinstance(name, str) or not name or not callable(operation)
                for name, operation in operations.items())):
        raise ValueError('operations must map nonempty arm names to callables')
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError('warmup/repeats must be nonnegative/positive integers')
    if not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError('sample_interval must be positive and finite')


def _snapshot(torch, cp, device, nvml, include_pool=True):
    result = {'time_ns': time.perf_counter_ns()}
    if include_pool:
        result.update(torch_allocated_bytes=int(torch.cuda.memory_allocated(device)),
                      torch_reserved_bytes=int(torch.cuda.memory_reserved(device)))
        if cp is not None:
            pool = cp.get_default_memory_pool()
            result.update(cupy_pool_used_bytes=int(pool.used_bytes()),
                          cupy_pool_total_bytes=int(pool.total_bytes()))
    if nvml is not None:
        result.update(nvml.snapshot(include_process=include_pool))
    return result


class _Sampler:
    def __init__(self, torch, cp, device, nvml, interval, include_pool):
        self.torch, self.cp, self.device, self.nvml = torch, cp, device, nvml
        self.interval, self.include_pool = interval, include_pool
        self.samples, self.errors = [], []
        self.stop_event, self.ready = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self.torch.cuda.set_device(self.device)
            if self.cp is not None:
                self.cp.cuda.Device(self.device.index).use()
            while not self.stop_event.is_set():
                self.samples.append(_snapshot(self.torch, self.cp, self.device, self.nvml, self.include_pool))
                self.ready.set()
                self.stop_event.wait(self.interval)
        except BaseException as error:
            self.errors.append(f'{type(error).__name__}: {error}')
            self.ready.set()

    def start(self):
        self.thread.start()
        if not self.ready.wait(timeout=5):
            self.stop_event.set()
            raise RuntimeError('Resource sampler did not start')

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            self.errors.append('Resource sampler did not stop within five seconds')


def _numbers(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def _maximum(rows, key):
    values = _numbers(rows, key)
    return max(values) if values else None


def _median(rows, key):
    values = _numbers(rows, key)
    return median(values) if values else None


def _mean(rows, key):
    values = _numbers(rows, key)
    return mean(values) if values else None


def _warm(operations, warmup, torch, device):
    for operation in operations.values():
        for _ in range(warmup):
            result = operation()
            del result
        torch.cuda.synchronize(device)


def memory_peaks(operations, *, device='cuda:0', warmup=1, repeats=3,
                 sample_interval=0.002, seed=71903):
    """Measure each arm serially; preserves all caller setup and allocator pools.

    Returned outputs are released before the end snapshot. Their allocations
    still contribute to Torch's exact high-water counters. CuPy peaks and NVML
    device-wide usage are sampled lower bounds, not exact allocator high water.
    Do not add independent per-allocator peak values as a simultaneous VRAM peak.
    """
    _validate(operations, warmup, repeats, sample_interval)
    torch, cp, selected, nvml, nvml_info = _environment(device)
    records, order = [], []
    try:
        _warm(operations, warmup, torch, selected)
        rng = random.Random(seed)
        for repeat in range(repeats):
            arms = list(operations)
            rng.shuffle(arms)
            order.append({'repeat': repeat, 'arms': arms})
            for arm in arms:
                gc.collect()
                torch.cuda.synchronize(selected)
                before = _snapshot(torch, cp, selected, nvml)
                torch.cuda.reset_peak_memory_stats(selected)
                sampler = _Sampler(torch, cp, selected, nvml, sample_interval, True)
                sampler.start()
                try:
                    result = operations[arm]()
                    del result
                    torch.cuda.synchronize(selected)
                    end = _snapshot(torch, cp, selected, nvml)
                    peak_allocated = int(torch.cuda.max_memory_allocated(selected))
                    peak_reserved = int(torch.cuda.max_memory_reserved(selected))
                finally:
                    sampler.stop()
                samples = [before] + sampler.samples + [end]
                record = {'repeat': repeat, 'arm': arm, 'start': before, 'end': end,
                          'torch_peak_allocated_bytes': peak_allocated,
                          'torch_peak_reserved_bytes': peak_reserved,
                          'torch_added_peak_allocated_bytes': max(0, peak_allocated - before['torch_allocated_bytes']),
                          'torch_added_peak_reserved_bytes': max(0, peak_reserved - before['torch_reserved_bytes']),
                          'cupy_sampled_peak_used_bytes': _maximum(samples, 'cupy_pool_used_bytes'),
                          'cupy_sampled_peak_total_bytes': _maximum(samples, 'cupy_pool_total_bytes'),
                          'nvml_sampled_peak_device_used_bytes': _maximum(samples, 'device_used_bytes'),
                          'nvml_sampled_peak_process_used_bytes': _maximum(samples, 'process_used_bytes'),
                          'samples': samples, 'sampling_errors': sampler.errors}
                records.append(record)
        fields = ('torch_peak_allocated_bytes', 'torch_peak_reserved_bytes',
                  'torch_added_peak_allocated_bytes', 'torch_added_peak_reserved_bytes',
                  'cupy_sampled_peak_used_bytes', 'cupy_sampled_peak_total_bytes',
                  'nvml_sampled_peak_device_used_bytes', 'nvml_sampled_peak_process_used_bytes')
        return {'schema': 'pcr-callback-memory-v1', 'status': 'complete',
                'device': str(selected), 'nvml': nvml_info, 'warmup': warmup,
                'repeats': repeats, 'sample_interval_seconds': sample_interval,
                'execution_order': order, 'records': records,
                'hardware_counters': _hardware_counters(),
                'summary': {arm: {field: _median([r for r in records if r['arm'] == arm], field)
                                  for field in fields} for arm in operations},
                'scope': 'Retained common setup; no pool/cache clearing. Torch allocator counters only are exact. '
                         'CuPy default-pool and device/current-PID NVML peaks are sampled lower bounds; custom allocators '
                         'may not be covered. No CPU/pinned-memory peak or isolated minimum arm footprint.'}
    finally:
        if nvml is not None:
            nvml.close()


def _integrated_power(samples, start_ns, end_ns):
    points = sorted((row['time_ns'], row['power_w']) for row in samples
                    if row.get('power_w') is not None)
    if len(points) < 2 or end_ns <= start_ns:
        return None
    times = [point[0] for point in points]

    def at(when):
        index = bisect_left(times, when)
        if index == 0:
            return points[0][1]
        if index == len(points):
            return points[-1][1]
        left, right = points[index - 1], points[index]
        weight = (when - left[0]) / (right[0] - left[0])
        return left[1] + weight * (right[1] - left[1])

    clipped = [(start_ns, at(start_ns))]
    clipped.extend(point for point in points if start_ns < point[0] < end_ns)
    clipped.append((end_ns, at(end_ns)))
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2e9 for a, b in zip(clipped, clipped[1:]))


def sustained(operations, *, device='cuda:0', warmup=2, repeats=3, seconds=2.0,
              batch_size=8, units_per_call=1.0, unit='qkv', sample_interval=0.02,
              seed=239071):
    """Saturation throughput and board-energy intervals, randomized by repeat.

    units_per_call is a positive scalar or {arm:scale}. The caller is responsible
    for labeling an operation as tokens/queries/QKV correctly. batch_size calls
    are followed by device synchronization; elapsed may exceed seconds by one
    batch. Use batch_size=1 for large whole-model operations. Wall time includes
    Python calls, batch synchronization and boundary energy reads. Samples and
    ambient before/after state are retained; idle power is not subtracted.
    """
    _validate(operations, warmup, repeats, sample_interval)
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('seconds must be positive and finite')
    if type(batch_size) is not int or batch_size < 1 or not isinstance(unit, str) or not unit:
        raise ValueError('batch_size/unit must be a positive integer/nonempty label')
    scales = {arm: units_per_call[arm] if isinstance(units_per_call, Mapping) else units_per_call
              for arm in operations}
    if any(isinstance(scale, bool) or not isinstance(scale, (int, float)) or
           not math.isfinite(scale) or scale <= 0 for scale in scales.values()):
        raise ValueError('units_per_call must be positive and finite for each arm')
    torch, cp, selected, nvml, nvml_info = _environment(device)
    records, order = [], []
    try:
        _warm(operations, warmup, torch, selected)
        rng = random.Random(seed)
        for repeat in range(repeats):
            arms = list(operations)
            rng.shuffle(arms)
            order.append({'repeat': repeat, 'arms': arms})
            for arm in arms:
                gc.collect()
                torch.cuda.synchronize(selected)
                before = _snapshot(torch, cp, selected, nvml, False)
                sampler = _Sampler(torch, cp, selected, nvml, sample_interval, False)
                sampler.start()
                calls = 0
                try:
                    start = time.perf_counter_ns()
                    energy_start = nvml.energy_mj() if nvml is not None else None
                    while calls == 0 or time.perf_counter_ns() - start < seconds * 1e9:
                        for _ in range(batch_size):
                            result = operations[arm]()
                            del result
                        torch.cuda.synchronize(selected)
                        calls += batch_size
                    energy_end = nvml.energy_mj() if nvml is not None else None
                    end = time.perf_counter_ns()
                    after = _snapshot(torch, cp, selected, nvml, False)
                finally:
                    sampler.stop()
                elapsed = (end - start) / 1e9
                samples = [before] + sampler.samples + [after]
                interval_samples = [row for row in samples if start <= row['time_ns'] <= end]
                estimated_joules = _integrated_power(samples, start, end)
                counter_valid = (energy_start is not None and energy_end is not None and
                                 energy_end >= energy_start)
                joules = ((energy_end - energy_start) / 1000.0 if counter_valid else estimated_joules)
                method = ('nvml_total_energy_counter' if counter_valid else
                          'sampled_power_trapezoid' if estimated_joules is not None else 'unavailable')
                units = calls * scales[arm]
                record = {'repeat': repeat, 'arm': arm, 'calls': calls,
                          'units': units, 'units_per_call': scales[arm], 'unit': unit,
                          'wall_seconds': elapsed, 'calls_per_second': calls / elapsed,
                          'units_per_second': units / elapsed, 'energy_method': method,
                          'energy_j': joules, 'energy_mj': None if joules is None else joules * 1000,
                          'energy_j_per_call': None if joules is None else joules / calls,
                          'energy_j_per_unit': None if joules is None else joules / units,
                          'mean_board_power_w': None if joules is None else joules / elapsed,
                          'nvml_start_energy_mj': energy_start, 'nvml_end_energy_mj': energy_end,
                          'sampled_power_integral_j': estimated_joules,
                          'power_sample_count': len(_numbers(samples, 'power_w')),
                          'start_state': before, 'end_state': after,
                          'max_temperature_c': _maximum(samples, 'temperature_c'),
                          'mean_gpu_utilization_pct': _mean(interval_samples, 'gpu_utilization_pct'),
                          'mean_memory_utilization_pct': _mean(interval_samples, 'memory_utilization_pct'),
                          'mean_sm_clock_mhz': _mean(interval_samples, 'sm_clock_mhz'),
                          'mean_memory_clock_mhz': _mean(interval_samples, 'memory_clock_mhz'),
                          'samples': samples, 'sampling_errors': sampler.errors}
                if unit in ('qkv', 'tokens'):
                    record[f'{unit}_per_second'] = record['units_per_second']
                records.append(record)
        fields = ('calls_per_second', 'units_per_second', 'energy_j_per_call',
                  'energy_j_per_unit', 'mean_board_power_w', 'max_temperature_c',
                  'mean_gpu_utilization_pct', 'mean_memory_utilization_pct',
                  'mean_sm_clock_mhz', 'mean_memory_clock_mhz')
        return {'schema': 'pcr-callback-sustained-v1', 'status': 'complete',
                'device': str(selected), 'nvml': nvml_info, 'unit': unit,
                'units_per_call': scales, 'warmup': warmup, 'repeats': repeats,
                'target_seconds': seconds, 'batch_size': batch_size,
                'sample_interval_seconds': sample_interval, 'execution_order': order,
                'hardware_counters': _hardware_counters(),
                'records': records,
                'summary': {arm: {field: _median([r for r in records if r['arm'] == arm], field)
                                  for field in fields} for arm in operations},
                'scope': 'Serial saturation in a common retained setup. GPU board energy includes idle/background '
                         'activity and excludes CPU/whole-system energy. Counter delta preferred; power-integration '
                         'fallback is sampled/estimated and can miss fast changes. No idle subtraction. '
                         'Utilization/clock interval means are arithmetic means of in-interval polls; '
                         'NVML utilization may be cached/averaged and is not SM occupancy. '
                         'Throughput unit scaling is caller supplied, not automatically whole-model service TPS.'}
    finally:
        if nvml is not None:
            nvml.close()


def static_commitment(nbytes, *, batch_size=4, jobs=1, fused_tail=True,
                      max_nbytes=None, asynchronous=True, task_metadata_nbytes=None):
    """Deterministic accounting for pcr.cuda.CudaCommitter, not a GPU measurement.

    jobs is the active submission size, batch_size is the reserved capacity.
    The native output already exists; this accounts for the additional read-only
    consumer. Logical bytes count useful array bytes requested by the algorithm,
    not cache-line/DRAM transactions. Pointer-table loads, spills, instruction
    fetch, native GEMM and runtime allocation bookkeeping are excluded from hash
    array traffic. Shared-memory tree accesses are accounted for separately.
    """
    from pcr.commitment import DIGEST_BYTES, LEAF_BYTES, leaf_count

    if type(nbytes) is not int or nbytes < 1:
        raise ValueError('nbytes must be a positive integer')
    if max_nbytes is None:
        max_nbytes = nbytes
    if type(max_nbytes) is not int or max_nbytes < nbytes:
        raise ValueError('max_nbytes must be an integer at least nbytes')
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError('batch_size must be in [1,32]')
    if type(jobs) is not int or not 1 <= jobs <= batch_size:
        raise ValueError('jobs must be in [1,batch_size]')
    if type(fused_tail) is not bool or type(asynchronous) is not bool:
        raise TypeError('fused_tail/asynchronous must be bool')
    if (task_metadata_nbytes is not None and
            (type(task_metadata_nbytes) is not int or task_metadata_nbytes < 0)):
        raise ValueError('task_metadata_nbytes must be None or a nonnegative integer')
    leaves, capacity = leaf_count(nbytes), leaf_count(max_nbytes)
    if capacity >= 2**32:
        raise ValueError('leaf capacity exceeds CudaCommitter index scope')
    levels = [leaves]
    while levels[-1] > 1:
        levels.append((levels[-1] + 1) // 2)
    parent_nodes = sum(levels[1:])
    count = leaves
    global_parent_levels = 0
    reads, writes = nbytes, leaves * DIGEST_BYTES
    stop = 256 if fused_tail else 1
    while count > stop:
        parents = (count + 1) // 2
        reads += count * DIGEST_BYTES
        writes += parents * DIGEST_BYTES
        count = parents
        global_parent_levels += 1
    tail_count = count if count > 1 else 0
    tail_levels = tail_nodes = shared_reads = shared_writes = 0
    if tail_count:
        reads += tail_count * DIGEST_BYTES
        writes += DIGEST_BYTES
        shared_writes = tail_count * DIGEST_BYTES
        while count > 1:
            parents = (count + 1) // 2
            shared_reads += count * DIGEST_BYTES
            shared_writes += parents * DIGEST_BYTES
            tail_nodes += parents
            tail_levels += 1
            count = parents
    root_pack = jobs > 1 and tail_count == 0
    scratch_tree = batch_size * DIGEST_BYTES * (capacity + (capacity + 1) // 2)
    scratch_tables = batch_size * (8 + DIGEST_BYTES) if batch_size > 1 else 0
    context_blocks = (None if task_metadata_nbytes is None else
                      jobs * ((48 + task_metadata_nbytes + 63) // 64))
    return {
        'schema': 'pcr-static-commitment-v1', 'measured': False,
        'nbytes_per_job': nbytes, 'max_nbytes': max_nbytes,
        'jobs_per_submission': jobs, 'reserved_batch_size': batch_size,
        'fused_tail': fused_tail, 'asynchronous': asynchronous,
        'leaf_bytes': LEAF_BYTES, 'digest_bytes': DIGEST_BYTES,
        'leaf_count_per_job': leaves, 'level_counts_per_job': levels,
        'parent_nodes_per_job': parent_nodes,
        'blake2s_compressions_per_job': 5 * leaves + 2 * parent_nodes,
        'blake2s_compressions_per_submission': jobs * (5 * leaves + 2 * parent_nodes),
        'canonical_message_bytes_per_submission': jobs * (288 * leaves + 96 * parent_nodes),
        'hash_kernel_launches_per_submission': 1 + global_parent_levels + bool(tail_count),
        'global_parent_kernel_launches': global_parent_levels,
        'tail_kernel_launches': int(bool(tail_count)),
        'tail_initial_children_per_job': tail_count,
        'tail_levels_per_job': tail_levels, 'tail_parent_nodes_per_job': tail_nodes,
        'tail_static_shared_bytes_per_cta': 12288 if tail_count else 0,
        'hash_logical_device_read_bytes': jobs * reads,
        'hash_logical_device_write_bytes': jobs * writes,
        'tail_logical_shared_read_bytes': jobs * shared_reads,
        'tail_logical_shared_write_bytes': jobs * shared_writes,
        'address_table_h2d_bytes': 8 * jobs if jobs > 1 else 0,
        'digest_d2h_bytes': DIGEST_BYTES * jobs,
        'address_h2d_operations': int(jobs > 1), 'digest_d2h_operations': 1,
        'device_root_pack_operations': int(root_pack),
        'device_root_pack_logical_read_bytes': jobs * DIGEST_BYTES if root_pack else 0,
        'device_root_pack_logical_write_bytes': jobs * DIGEST_BYTES if root_pack else 0,
        'root_pack_kernel_launches': None if root_pack else 0,
        'producer_ready_event_records': int(asynchronous),
        'producer_stream_wait_operations': int(asynchronous),
        'completion_event_records': 1,
        'scratch_tree_bytes': scratch_tree, 'scratch_table_root_bytes': scratch_tables,
        'scratch_bytes': scratch_tree + scratch_tables,
        'new_pinned_readback_bytes_per_submission': DIGEST_BYTES * jobs,
        'new_pinned_address_bytes_per_submission': 8 * jobs if jobs > 1 else 0,
        'shared_existing_input_bytes_retained_until_complete': jobs * nbytes,
        'full_tree_bytes_if_materialized_not_allocated_here': DIGEST_BYTES * sum(levels),
        'cpu_task_binding_compressions_if_metadata_length_supplied': context_blocks,
        'hardware_counters': _hardware_counters(),
        'scope': 'Source-level semantic accounting for the packaged PCR kernels/adapter. '
                 'Hash launches are exact API submissions; Torch root packing may be memcpy or a '
                 'copy kernel, so its kernel count is unknown without a trace. Native output '
                 'storage is shared, not copied for hashing. Scratch excludes caller inputs, '
                 'modules, allocator reserve and pinned host storage. Retained input bytes assume '
                 'distinct inputs and denote lifetime extension, not new allocation. Physical '
                 'DRAM traffic, instruction counts, occupancy and energy are not inferred.'}


def projection_accounting(m, k, n, *, rank=4):
    """Semantic arithmetic counts for the numerical baselines.

    Native BF16 uses one linear. Low-Rank Corrected BF16 uses two encoders, a
    perturbed full-size GEMM and four thin/correction GEMMs. Perturb-and-Recompute FP32
    uses two ordinary encoders followed by
    noisy and clean ordered projections. Vendor GEMM can use multiple kernels;
    logical GEMM calls are therefore not counted as measured kernel launches.
    """
    if any(type(value) is not int or value < 1 for value in (m, k, n, rank)):
        raise ValueError('m/k/n/rank must be positive integers')
    native = m * k * n
    encoding = rank * (m * k + k * n)
    factors = 4 * rank * (m + 2 * k + n)
    return {
        'schema': 'pcr-static-projection-v1', 'measured': False,
        'shape': [m, k, n], 'rank': rank, 'native_output_bf16_bytes': 2 * m * n,
        'prepared_fp32_factor_bytes': factors,
        'native_bf16': {'dot_fma_equivalents': native, 'dot_flop_equivalents': 2 * native,
                   'logical_gemm_calls': 1, 'additional_persistent_workspace_bytes': 0},
        'low_rank_corrected_bf16': {
            'dot_fma_equivalents': native + 2 * encoding + 2 * rank * m * n,
            'dot_flop_equivalents': 2 * (native + 2 * encoding + 2 * rank * m * n),
            'logical_gemm_calls': 7, 'additional_persistent_workspace_bytes': 0,
            'quantization_changes_operator': True},
        'perturb_recompute_fp32': {
            'dot_fma_equivalents': 2 * native + encoding,
            'dot_flop_equivalents': 2 * (2 * native + encoding),
            'logical_gemm_calls': 2, 'custom_kernel_launches_before_adapter_conversions': 4,
            'additional_persistent_workspace_bytes': 8 * k * (m + n) + 4 * m * n,
            'specified_ordered_reference_not_native_bf16': True},
        'scope': 'Dot-product FMA equivalents, counting a multiply-add as two FLOPs. '
                 'Excludes bias/encoding adds, conversions, hashing, factor derivation, '
                 'allocation/runtime work and all non-QKV model operators. Factors are listed '
                 'separately; do not count shared factors twice. No physical DRAM/kernel '
                 'instruction count, occupancy, native bit equality or throughput is inferred.'}
