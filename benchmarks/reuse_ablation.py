"""Measure reuse with the same BF16 projection and commitment in both arms."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cupy as cp
import torch
from torch.nn.functional import linear

from benchmarks.numerics import raw_bytes, words
from benchmarks.run import _driver_version, _measure, _save, _source_hashes, _timings, _tokens
from examples._qwen2 import QwenCuda
from examples.qwen_prefill import _assert_same_output, _checkpoint_digest, _identical
from pcr import CudaCommitter, PrefillObserver, Task, bind_task, raw_root, token_digest


@dataclass(frozen=True)
class Arm:
    name: str
    batch_size: int = 0
    side_stream: bool = False
    recompute: bool = False
    transport: str = "direct"


ARMS = (
    Arm("native_bf16"),
    Arm("recompute_side_stream_b4", 4, True, True),
    Arm("reuse_side_stream_b4", 4, True),
    Arm("reuse_side_stream_b1", 1, True),
    Arm("reuse_same_stream_b4", 4),
    Arm("reuse_same_stream_b1", 1),
    Arm("gpu_snapshot_side_stream_b4", 4, True, transport="gpu_snapshot"),
    Arm("host_snapshot_cpu_merkle_b4", 4, True, transport="host_snapshot"),
)


class GpuSnapshotCommitter(CudaCommitter):
    """Benchmark control that copies to a preallocated buffer on the hash stream."""

    def __init__(self, device, max_nbytes, batch_size):
        super().__init__(device, max_nbytes, batch_size=batch_size, asynchronous=True)
        try:
            with torch.cuda.stream(self._stream):
                self.snapshot = torch.empty((batch_size, max_nbytes), dtype=torch.uint8, device=device)
            self._snapshot_addresses = torch.empty(batch_size, dtype=torch.int64, pin_memory=True)
            self._snapshot_addresses.numpy()[:] = [row.data_ptr() for row in self.snapshot]
        except BaseException:
            self.close()
            raise

    def _copy(self, destination, source, size):
        cp.cuda.runtime.memcpyAsync(destination, source, size, cp.cuda.runtime.memcpyDeviceToDevice,
                                   self._stream.cuda_stream)

    def _launch_single(self, output, size, host):
        snapshot = self.snapshot[0, :size]
        self._copy(snapshot.data_ptr(), output.data_ptr(), size)
        super()._launch_single(snapshot, size, host)

    def _launch_batch(self, jobs, size, addresses, host):
        for destination, source in zip(self._snapshot_addresses.numpy()[:jobs], addresses.numpy(), strict=True):
            self._copy(int(destination), int(source), size)
        super()._launch_batch(jobs, size, self._snapshot_addresses[:jobs], host)


class HostSnapshotCommitter:
    """Asynchronous pinned D2H followed by the canonical CPU Merkle reference."""

    def __init__(self, device, tasks, batch_size, cpu_root):
        self.device = device
        self.batch_size = batch_size
        self.max_nbytes = max(task.nbytes for task in tasks)
        self.stream = torch.cuda.Stream(device=device)
        self.host = {task.layer: torch.empty(task.nbytes, dtype=torch.uint8, pin_memory=True)
                     for task in tasks}
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.cpu_root = cpu_root

    def _commit(self, task, snapshot, copied):
        copied.synchronize()
        return bind_task(task, self.cpu_root(snapshot))

    def enqueue_batch(self, pairs):
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        copied = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            for task, output in pairs:
                self.host[task.layer].copy_(output.view(torch.uint8).reshape(-1), non_blocking=True)
                output.record_stream(self.stream)
            copied.record(self.stream)
        return tuple(self.worker.submit(self._commit, task, self.host[task.layer], copied)
                     for task, _ in pairs)

    def close(self):
        self.stream.synchronize()
        self.worker.shutdown(wait=True)


def _cpu_merkle(path, dll_dir):
    if path is None:
        return lambda snapshot: raw_root(snapshot.numpy().tobytes()), {"name": "Python reference"}
    with ExitStack() as stack:
        if dll_dir is not None:
            stack.enter_context(os.add_dll_directory(str(dll_dir.resolve())))
        library = ctypes.CDLL(str(path.resolve()))
    native_root = library.pcr_cpu_root
    native_root.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    native_root.restype = ctypes.c_int

    def root(snapshot):
        digest = (ctypes.c_ubyte * 32)()
        if native_root(snapshot.data_ptr(), snapshot.numel(), digest) != 1:
            raise RuntimeError("native CPU Merkle construction failed")
        return bytes(digest)

    return root, {"name": "C++ with OpenSSL BLAKE2s", "library_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _run_arm(model, ids, tasks, arm, committer, *, audited=False, model_done=None):
    if not arm.batch_size:
        output = model(ids)
        if model_done is not None:
            model_done.record()
        return output, {}, 0

    calls = 0
    with PrefillObserver(committer, tasks) as observer:
        def project(layer, x, weight, bias):
            nonlocal calls
            output = linear(x, weight, bias)
            commitment_input = linear(x, weight, bias) if arm.recompute else output
            if audited:
                calls += 1 + arm.recompute
                if arm.recompute and not _identical(output, commitment_input):
                    raise RuntimeError(f"duplicate QKV changed bits at layer {layer}")
            observer.observe(layer, commitment_input)
            return output

        output = model(ids, qkv_override=project)
        if model_done is not None:
            model_done.record()
        return output, observer.finish(), calls


def _validate(model, ids, tasks, committers):
    receipts = {}

    def capture(layer, x, weight, bias):
        output = linear(x, weight, bias)
        receipts[layer] = bind_task(tasks[layer], raw_root(raw_bytes(words(output))))
        return output

    reference = model(ids, qkv_override=capture)
    _assert_same_output(model(ids), reference)
    results = {"native_bf16": {"projections": len(receipts), "receipts_checked": 0}}
    if len(receipts) != len(tasks):
        raise RuntimeError("incomplete CPU reference")
    for arm in ARMS[1:]:
        committer = committers[arm.batch_size, arm.side_stream, arm.transport]
        output, observed, calls = _run_arm(model, ids, tasks, arm, committer, audited=True)
        _assert_same_output(reference, output)
        if observed != receipts or calls != len(tasks) * (1 + arm.recompute):
            raise RuntimeError(f"{arm.name} produced unexpected receipts or projection counts")
        results[arm.name] = {"projections": calls, "receipts_checked": len(observed)}
    return results


def _case(model, tokens, window, checkpoint, profile, repeats, cpu_root):
    length = len(tokens)
    ids = torch.tensor([tokens], dtype=torch.long, device=model.device)
    token_hash = token_digest([tokens])
    tasks = tuple(Task(f"window-{window}-{length}", "reuse-ablation", checkpoint, token_hash,
                       profile, layer, (1, length, model.qkv_size))
                  for layer in range(model.num_layers))
    seed = 45190 + window * model.max_positions + length
    with ExitStack() as stack:
        committers = {}
        for arm in ARMS[1:]:
            config = (arm.batch_size, arm.side_stream, arm.transport)
            if config in committers:
                continue
            if arm.transport == "gpu_snapshot":
                committers[config] = stack.enter_context(GpuSnapshotCommitter(
                    model.device, tasks[0].nbytes, arm.batch_size,
                ))
            elif arm.transport == "host_snapshot":
                host = HostSnapshotCommitter(model.device, tasks, arm.batch_size, cpu_root)
                stack.callback(host.close)
                committers[config] = host
            else:
                committers[config] = stack.enter_context(CudaCommitter(
                    model.device, tasks[0].nbytes, batch_size=arm.batch_size,
                    asynchronous=arm.side_stream,
                ))
        validation = _validate(model, ids, tasks, committers)
        operations = {arm.name: lambda arm=arm: _run_arm(
            model, ids, tasks, arm, committers.get((arm.batch_size, arm.side_stream, arm.transport)),
        ) for arm in ARMS}
        timings, orders = _timings(operations, model.device, repeats, seed)
        for arm in ARMS:
            before = torch.cuda.memory_allocated(model.device)
            torch.cuda.reset_peak_memory_stats(model.device)
            start = torch.cuda.Event(enable_timing=True)
            model_done = torch.cuda.Event(enable_timing=True)
            def phase_probe():
                start.record()
                return _run_arm(model, ids, tasks, arm, committers.get((arm.batch_size, arm.side_stream,
                                                                      arm.transport)), model_done=model_done)
            _, completion = _measure(phase_probe, model.device)
            peak = torch.cuda.max_memory_allocated(model.device)
            timings[arm.name]["peak_torch_allocated_increment_bytes"] = peak - before
            timings[arm.name]["producer_stream_ms_probe"] = start.elapsed_time(model_done)
            timings[arm.name]["joint_wall_ms_probe"] = completion
            timings[arm.name]["retained_snapshot_bytes"] = {
                "direct": 0, "gpu_snapshot": arm.batch_size * tasks[0].nbytes,
                "host_snapshot": sum(task.nbytes for task in tasks),
            }[arm.transport]

    return {"window": window, "tokens": length, "token_ids_sha256": token_hash,
            "seed": seed, "orders": orders, "validation": validation, "timings": timings,
            "macs_per_model_qkv": model.num_layers * length * model.hidden_size * model.qkv_size}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens-json", type=Path, action="append", required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cpu-merkle-lib", type=Path, help="shared library built from benchmarks/cpu_merkle.cpp")
    parser.add_argument("--openssl-dll-dir", type=Path, help="Windows directory containing the OpenSSL DLL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths) or args.repeats < 2:
        parser.error("use distinct positive lengths and at least two repeats")
    if args.openssl_dll_dir is not None and (os.name != "nt" or args.cpu_merkle_lib is None):
        parser.error("--openssl-dll-dir requires Windows and --cpu-merkle-lib")
    if args.output.exists():
        parser.error("the output path already exists")
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        parser.error("use an explicit CUDA device such as cuda:0")

    torch.cuda.set_device(device)
    cp.cuda.Device(device.index).use()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = QwenCuda(args.checkpoint, device)
    cpu_root, cpu_backend = _cpu_merkle(args.cpu_merkle_lib, args.openssl_dll_dir)
    if max(args.lengths) > model.max_positions:
        parser.error("input length exceeds the model context size")
    checkpoint = _checkpoint_digest(args.checkpoint)
    environment = {"model": args.checkpoint.name, "checkpoint_sha256": checkpoint,
                   "layers": model.num_layers, "hidden_size": model.hidden_size,
                   "qkv_widths": model.qkv_sizes, "gpu": torch.cuda.get_device_name(device),
                   "device_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                   "torch": torch.__version__, "cupy": cp.__version__, "cuda": torch.version.cuda,
                   "driver": _driver_version(), "tf32": False, "bf16_reduced_precision_reduction": False}
    profile = json.dumps(environment, sort_keys=True)
    state = {"schema": "pcr-qkv-reuse-ablation-v2", "status": "running",
             "environment": environment, "source_sha256": _source_hashes(), "records": [],
             "design": {"repeats": args.repeats, "lengths": args.lengths,
                        "timing_end": "logits, full KV cache and all requested receipts ready",
                        "duplicate_projection_stream": "producer",
                        "gpu_snapshot": "preallocated B4 copies on the same GPU hash stream",
                        "host_snapshot": "pinned B4 D2H on a side stream, one CPU Merkle worker",
                        "cpu_merkle_backend": cpu_backend,
                        "validation": "bitwise logits and KV, independent CPU receipts, bitwise duplicate QKV",
                        "memory": "peak Torch allocated bytes above the warmed baseline; separate probe"}}
    for window, token_path in enumerate(args.tokens_json):
        tokens = _tokens(token_path, model, max(args.lengths))
        for length in args.lengths:
            state["records"].append(_case(model, tokens[:length], window, checkpoint, profile, args.repeats, cpu_root))
            _save(args.output, state)
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
            print(f"Window {window}, {length} tokens: validation and timings complete", flush=True)
    state["status"] = "complete"
    _save(args.output, state)


if __name__ == "__main__":
    main()
