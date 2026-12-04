"""Measure reuse with the same BF16 projection and commitment in both arms."""

from __future__ import annotations

import argparse
import json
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


ARMS = (
    Arm("native_bf16"),
    Arm("recompute_side_stream_b4", 4, True, True),
    Arm("reuse_side_stream_b4", 4, True),
    Arm("reuse_side_stream_b1", 1, True),
    Arm("reuse_same_stream_b4", 4),
    Arm("reuse_same_stream_b1", 1),
)


def _run_arm(model, ids, tasks, arm, committer, *, audited=False):
    if not arm.batch_size:
        return model(ids), {}, 0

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
        committer = committers[arm.batch_size, arm.side_stream]
        output, observed, calls = _run_arm(model, ids, tasks, arm, committer, audited=True)
        _assert_same_output(reference, output)
        if observed != receipts or calls != len(tasks) * (1 + arm.recompute):
            raise RuntimeError(f"{arm.name} produced unexpected receipts or projection counts")
        results[arm.name] = {"projections": calls, "receipts_checked": len(observed)}
    return results


def _case(model, tokens, window, checkpoint, profile, repeats):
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
            config = (arm.batch_size, arm.side_stream)
            if config not in committers:
                committers[config] = stack.enter_context(CudaCommitter(
                    model.device, tasks[0].nbytes, batch_size=arm.batch_size,
                    asynchronous=arm.side_stream,
                ))
        validation = _validate(model, ids, tasks, committers)
        operations = {arm.name: lambda arm=arm: _run_arm(
            model, ids, tasks, arm, committers.get((arm.batch_size, arm.side_stream)),
        ) for arm in ARMS}
        timings, orders = _timings(operations, model.device, repeats, seed)
        for arm in ARMS:
            before = torch.cuda.memory_allocated(model.device)
            torch.cuda.reset_peak_memory_stats(model.device)
            _measure(operations[arm.name], model.device)
            peak = torch.cuda.max_memory_allocated(model.device)
            timings[arm.name]["peak_torch_allocated_increment_bytes"] = peak - before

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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths) or args.repeats < 2:
        parser.error("use distinct positive lengths and at least two repeats")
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
    state = {"schema": "pcr-qkv-reuse-ablation-v1", "status": "running",
             "environment": environment, "source_sha256": _source_hashes(), "records": [],
             "design": {"repeats": args.repeats, "lengths": args.lengths,
                        "timing_end": "logits, full KV cache and all requested receipts ready",
                        "duplicate_projection_stream": "producer",
                        "validation": "bitwise logits and KV, independent CPU receipts, bitwise duplicate QKV",
                        "memory": "peak Torch allocated bytes above the warmed baseline; separate probe"}}
    for window, token_path in enumerate(args.tokens_json):
        tokens = _tokens(token_path, model, max(args.lengths))
        for length in args.lengths:
            state["records"].append(_case(model, tokens[:length], window, checkpoint, profile, args.repeats))
            _save(args.output, state)
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
            print(f"Window {window}, {length} tokens: validation and timings complete", flush=True)
    state["status"] = "complete"
    _save(args.output, state)


if __name__ == "__main__":
    main()
