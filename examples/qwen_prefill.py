"""Run a local Qwen2 prefill with native and PCR paths side by side."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns
from typing import TypeVar

import numpy as np
import torch
from torch.nn import functional as F

from examples._qwen2 import ModelOutput, QwenCuda
from pcr import Commitment, CudaCommitter, PrefillObserver, Task, token_digest, verify_output

_T = TypeVar("_T")


def _file_digest(path: Path) -> bytes:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.digest()


def _checkpoint_digest(checkpoint: Path) -> str:
    config = _file_digest(checkpoint / "config.json")
    weights = _file_digest(checkpoint / "model.safetensors")
    return hashlib.sha256(config + weights).hexdigest()


def _bits(tensor: torch.Tensor) -> np.ndarray:
    return (
        tensor.detach()
        .contiguous()
        .view(torch.int16)
        .cpu()
        .numpy()
        .view(np.uint16)
        .astype("<u2", copy=False)
    )


def _identical(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.contiguous().view(torch.int16), right.contiguous().view(torch.int16))


def _assert_same_output(reference: ModelOutput, observed: ModelOutput) -> None:
    reference_logits, reference_cache = reference
    observed_logits, observed_cache = observed
    if not _identical(reference_logits, observed_logits):
        raise RuntimeError("PCR prefill changed the native logits")
    for layer, (expected, actual) in enumerate(zip(reference_cache, observed_cache, strict=True)):
        if not all(_identical(a, b) for a, b in zip(expected, actual, strict=True)):
            raise RuntimeError(f"PCR prefill changed the native KV cache at layer {layer}")


def _measure(device: torch.device, call: Callable[[], _T]) -> tuple[_T, float]:
    torch.cuda.synchronize(device)
    start = perf_counter_ns()
    result = call()
    torch.cuda.synchronize(device)
    return result, (perf_counter_ns() - start) / 1e6


def _input_tokens(args: argparse.Namespace, vocab_size: int, max_positions: int) -> list[int]:
    if args.token_ids is not None:
        ids = json.loads(args.token_ids.read_text(encoding="utf-8"))
        if not isinstance(ids, list) or not ids or not all(type(token) is int for token in ids):
            raise ValueError("--token-ids must contain a nonempty JSON array of integer token IDs")
    else:
        count = args.tokens if args.tokens is not None else 128
        if count > max_positions:
            raise ValueError("--tokens exceeds the model context length")
        generator = torch.Generator(device="cpu").manual_seed(20261203)
        ids = torch.randint(vocab_size, (count,), generator=generator).tolist()
    if len(ids) > max_positions:
        raise ValueError("input exceeds the model context length")
    if any(not 0 <= token < vocab_size for token in ids):
        raise ValueError("token IDs must belong to the model vocabulary")
    return ids


def _layers(value: str, count: int) -> list[int]:
    if value == "all":
        return list(range(count))
    try:
        layers = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise ValueError("--layers must be 'all' or comma-separated integers") from error
    if len(layers) != len(set(layers)) or any(not 0 <= layer < count for layer in layers):
        raise ValueError("--layers must select distinct valid decoder layers")
    return sorted(layers)


def _capture_fixture(model: QwenCuda, ids: torch.Tensor, layer: int, output: Path) -> None:
    data: dict[str, np.ndarray] = {}

    def capture(
        index: int, activation: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> None:
        if index == layer:
            data.update(activation=_bits(activation), weight=_bits(weight), bias=_bits(bias))

    model(ids, qkv_override=capture)
    if not data:
        raise RuntimeError("the requested fixture layer was not captured")
    with output.open("xb") as stream:
        np.savez(stream, **data)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="local single-file BF16 checkpoint"
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--tokens", type=int, help="synthetic input length (default 128)")
    inputs.add_argument("--token-ids", type=Path, help="JSON array of real token IDs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--layers", default="all", help="'all' or comma-separated zero-based indices"
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="number of layer outputs per hash batch"
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument(
        "--verify-roots",
        action="store_true",
        help="verify all roots with an independent native replay",
    )
    parser.add_argument(
        "--capture-layer", type=int, default=0, help="layer to save with --fixture-out"
    )
    parser.add_argument("--fixture-out", type=Path, help="save an optional BF16 QKV baseline NPZ")
    args = parser.parse_args()
    if args.trials <= 0 or (args.tokens is not None and args.tokens <= 0):
        parser.error("token and trial counts must be positive")
    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be in [1, 32]")
    return args


@torch.inference_mode()
def main() -> None:
    args = _args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("use an explicit CUDA device, for example cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = QwenCuda(args.checkpoint, device=device)
    ids_list = _input_tokens(args, model.vocab_size, model.max_positions)
    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    selected = _layers(args.layers, model.num_layers)
    shape = (1, len(ids_list), model.qkv_size)
    profile = json.dumps(
        {
            "runner": "pcr-qwen2-bf16-v1",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "projection": "packed",
            "sdpa": "auto",
            "tf32": False,
            "bf16_reduced_precision_reduction": False,
        },
        sort_keys=True,
    )
    fingerprint = _checkpoint_digest(args.checkpoint)
    tokens = token_digest([ids_list])
    tasks = {
        layer: Task(
            "qwen2-prefill-example", "local-example", fingerprint, tokens, profile, layer, shape
        )
        for layer in selected
    }
    if args.fixture_out is not None:
        if not 0 <= args.capture_layer < model.num_layers:
            raise ValueError("invalid --capture-layer")
        _capture_fixture(model, ids, args.capture_layer, args.fixture_out)

    with CudaCommitter(device, tasks[selected[0]].nbytes, batch_size=args.batch_size) as committer:

        def run_pcr() -> tuple[ModelOutput, dict[int, Commitment], int]:
            with PrefillObserver(committer, tasks.values()) as observer:
                output = model(ids, qkv_override=observer)
                return output, observer.finish(), observer.native_linear_calls

        reference = model(ids)
        observed, receipts, calls = run_pcr()
        _assert_same_output(reference, observed)
        if calls != len(selected):
            raise RuntimeError("observed projection count differs from the selected layer count")
        del reference, observed

        times: dict[str, list[float]] = {"native_ms": [], "pcr_ms": []}
        arms = (("native_ms", lambda: model(ids)), ("pcr_ms", run_pcr))
        for trial in range(args.trials):
            order = arms if trial % 2 == 0 else tuple(reversed(arms))
            for name, run in order:
                result, elapsed = _measure(device, run)
                times[name].append(elapsed)
                del result

        if args.verify_roots:

            def replay(
                layer: int, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
            ) -> torch.Tensor | None:
                if layer not in tasks:
                    return None
                reference_qkv = F.linear(x, w, b)
                if not verify_output(tasks[layer], receipts[layer], _bits(reference_qkv).tobytes()):
                    raise RuntimeError(f"native replay did not verify the receipt at layer {layer}")
                return reference_qkv

            model(ids, qkv_override=replay)

        print(
            json.dumps(
                {
                    "tokens": len(ids_list),
                    "input": "provided token IDs" if args.token_ids else "synthetic token IDs",
                    "profile": json.loads(profile),
                    "layer_count": model.num_layers,
                    "observed_layers": selected,
                    "observed_native_linear_calls": calls,
                    "bitwise_logits_and_kv_match": True,
                    "independent_roots_verified": args.verify_roots,
                    "cuda_scratch_bytes": committer.scratch_bytes,
                    "median_wall_ms": {
                        name: statistics.median(value) for name, value in times.items()
                    },
                    "trials": times,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
