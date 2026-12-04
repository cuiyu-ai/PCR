"""Collect diagnostic CUDA activities for otherwise identical warmed benchmark arms."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.run import ARMS, PrefillCase, _tokens
from examples._qwen2 import QwenCuda
from examples.qwen_prefill import _checkpoint_digest


def _profile(operations: dict, device: torch.device) -> dict:
    from torch.profiler import ProfilerActivity, profile

    records = {}
    for name, operation in operations.items():
        operation()
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            operation()
            torch.cuda.synchronize(device)
        events = [event for event in trace.events() if event.device_type.name == "CUDA"]
        transfers = [event for event in events if "memcpy" in event.name.lower()]
        sets = [event for event in events if "memset" in event.name.lower()]
        kernels = [event for event in events if event not in transfers and event not in sets]
        records[name] = {"device_events": len(events), "kernels": len(kernels),
                         "copy_events": len(transfers), "memset_events": len(sets),
                         "hash_kernels": sum("qc_blake2s" in event.name for event in kernels),
                         "kernel_duration_sum_us": sum(event.device_time_total for event in kernels),
                         "kernel_names": dict(Counter(event.name for event in kernels))}
    return {"status": "complete" if all(row["device_events"] for row in records.values()) else "unavailable",
            "backend": "torch.profiler Kineto/CUPTI", "arms": records}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens-json", type=Path, required=True)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--mode", choices=("activities", "ncu"), default="activities")
    parser.add_argument("--arm", choices=ARMS, default="pcr")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.length < 4 or (args.mode == "activities" and args.output is None):
        parser.error("use a length of at least four and provide --output for activities")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = QwenCuda(args.checkpoint, device)
    ids = _tokens(args.tokens_json, model, args.length)[:args.length]
    case = PrefillCase(model, ids, 0, _checkpoint_digest(args.checkpoint), "cuda-activities")
    try:
        case.prepare()
        if args.mode == "ncu":
            case.projection(args.arm)
            torch.cuda.synchronize(device)
            with torch.cuda.profiler.profile():
                case.projection(args.arm)
                torch.cuda.synchronize(device)
            return
        captures = {scope: _profile(case.operations(scope), device) for scope in ("projection", "prefill_all")}
        result = {"schema": "pcr-cuda-activities-v1", "tokens": case.tokens,
                  "token_sha256": case.input_digest, "captures": captures,
                  "timing_inference": "kernel duration sum may exceed elapsed time due to overlapping streams"}
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
    finally:
        case.close()


if __name__ == "__main__":
    main()
