"""Compare installed PCR and the source-tree baselines on matched Qwen2 requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np
import torch

from baselines import LowRankCorrectedBF16, NativeBF16, PerturbRecomputeFP32, prepare_factors
from benchmarks.methods import CANONICAL_METHOD_IDS, method_name, method_spec
from benchmarks.numerics import Error, compare, logits_detail, projections, raw_bytes, words
from examples._qwen2 import ModelOutput, QwenCuda
from examples.qwen_prefill import _checkpoint_digest
from pcr import CudaCommitter, PrefillObserver, Task, token_digest, verify_output
from pcr.commitment import Commitment

ARMS = CANONICAL_METHOD_IDS[:6]
ARITHMETIC = {arm: method_spec(arm).arithmetic_base_id for arm in ARMS}
COMMITTED = ("pcr", "low_rank_corrected_bf16_commitment", "perturb_recompute_fp32_commitment")
SCOPES = ("projection", "prefill_layer0", "prefill_all")


def _ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def _measure(call: Callable, device: torch.device) -> tuple[object, float]:
    torch.cuda.synchronize(device)
    start = perf_counter_ns()
    result = call()
    torch.cuda.synchronize(device)
    return result, _ms(start)


def _timings(operations: dict, device: torch.device, repeats: int, seed: int) -> dict:
    for fn in operations.values():
        _measure(fn, device)
    samples = {name: [] for name in operations}
    rng = random.Random(seed)
    orders = []
    for _ in range(repeats):
        order = list(operations)
        rng.shuffle(order)
        for name in order:
            _, elapsed = _measure(operations[name], device)
            samples[name].append(elapsed)
        orders.append(order)
    return ({name: {"samples_ms": values, "median_ms": float(np.median(values)),
                    "p10_ms": float(np.percentile(values, 10)),
                    "p90_ms": float(np.percentile(values, 90))}
             for name, values in samples.items()}, orders)


def _size(tensors) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class PrefillCase:
    def __init__(self, model: QwenCuda, ids: list[int], window: int, checkpoint: str, profile: str):
        self.model, self.device = model, model.device
        self.tokens = len(ids)
        self.ids = torch.tensor([ids], device=self.device, dtype=torch.long)
        self.input_digest = token_digest([ids])
        self.tasks = [
            Task(f"wiki-{window}-{self.tokens}", "pcr-benchmark-v1", checkpoint,
                 self.input_digest, profile, layer, (1, self.tokens, model.qkv_size))
            for layer in range(model.num_layers)
        ]
        self.native = NativeBF16()
        self.corrected = LowRankCorrectedBF16()
        self.recompute = PerturbRecomputeFP32()
        self.factor_cache = {"low_rank_corrected_bf16": {}, "perturb_recompute_fp32": {}}
        self.factor_ms = {"low_rank_corrected_bf16": [], "perturb_recompute_fp32": []}
        self.committer = CudaCommitter(self.device, self.tasks[0].nbytes)
        self.single = CudaCommitter(self.device, self.tasks[0].nbytes, batch_size=1)
        self.layer0 = self._layer0_operands()

    def _layer0_operands(self):
        operands = None

        def capture(layer, activation, weight, bias):
            nonlocal operands
            if layer == 0:
                operands = (activation, weight, bias)
            return None

        self.model(self.ids, qkv_override=capture)
        if operands is None:
            raise RuntimeError("layer 0 was not captured")
        return operands

    def close(self) -> None:
        self.single.close()
        self.committer.close()
        self.recompute.close()
        self.corrected.close()

    def _projection(self, arithmetic: str, layer: int, inputs, *, fresh: bool, setup: bool):
        if arithmetic == "native_bf16":
            return self.native(*inputs)
        implementation = self.corrected if arithmetic == "low_rank_corrected_bf16" else self.recompute
        if fresh:
            start = perf_counter_ns() if setup else 0
            factors = prepare_factors(*inputs)
            if setup:
                self.factor_ms[arithmetic].append(_ms(start))
                self.factor_cache[arithmetic][layer] = factors
        else:
            factors = self.factor_cache[arithmetic][layer]
        return implementation(*inputs, factors)

    def prepare(self) -> dict:
        results = {}
        for arithmetic in ("low_rank_corrected_bf16", "perturb_recompute_fp32"):
            _, elapsed = _measure(
                lambda: self.prefill(arithmetic, self.model.num_layers, fresh=True, setup=True),
                self.device,
            )
            results[arithmetic] = {"first_prepared_prefill_ms": elapsed,
                                   "factor_stage_ms": self.factor_ms[arithmetic],
                                   "factor_stage_total_ms": sum(self.factor_ms[arithmetic]),
                                   "factor_bytes": sum(_size(f) for f in self.factor_cache[arithmetic].values())}
        return results

    def projection(self, arm: str) -> tuple[torch.Tensor, dict[int, Commitment]]:
        output = self._projection(ARITHMETIC[arm], 0, self.layer0, fresh=False, setup=False)
        if arm in COMMITTED:
            return output, {0: self.single.enqueue(self.tasks[0], output).result()}
        return output, {}

    def prefill(
        self, arm: str, count: int, *, capture: Callable | None = None,
        fresh: bool = False, setup: bool = False, batch_one: bool = False,
        check_ordered: bool = False,
    ) -> tuple[ModelOutput, dict[int, Commitment]]:
        if arm == "native_bf16" and capture is None:
            return self.model(self.ids), {}

        arithmetic = ARITHMETIC[arm]
        backend = self.single if batch_one or count == 1 else self.committer

        def forward(observer: PrefillObserver | None):
            if arm == "pcr" and capture is None:
                return self.model(self.ids, qkv_override=observer)

            def override(layer, activation, weight, bias):
                if layer >= count and capture is None:
                    return None
                inputs = (activation, weight, bias)
                if layer < count:
                    value = self._projection(arithmetic, layer, inputs, fresh=fresh, setup=setup)
                    if check_ordered and arithmetic == "perturb_recompute_fp32":
                        specified = self.recompute.reference(*inputs)
                        if not torch.equal(value.view(torch.int16), specified.view(torch.int16)):
                            raise AssertionError(f"Perturb-and-Recompute FP32 failed its ordered reference at layer {layer}")
                    if observer is not None:
                        observer.observe(layer, value)
                else:
                    value = self.native(*inputs)
                if capture is not None:
                    capture(layer, value)
                return value

            return self.model(self.ids, qkv_override=override)

        if arm in COMMITTED:
            with PrefillObserver(backend, self.tasks[:count]) as observer:
                output = forward(observer)
                if arm == "pcr" and capture is None and observer.native_linear_calls != count:
                    raise AssertionError("PCR must run one linear per observed layer")
                return output, observer.finish()
        return forward(None), {}

    def operations(self, scope: str, *, fresh: bool = False) -> dict:
        if scope == "projection":
            return {arm: lambda arm=arm: self.projection(arm) for arm in ARMS}
        limit = 1 if scope == "prefill_layer0" else self.model.num_layers
        return {arm: lambda arm=arm: self.prefill(arm, limit, fresh=fresh) for arm in ARMS}

    def _numerical_for(self, arm: str, expected: list, native_output: ModelOutput) -> tuple[dict, ModelOutput]:
        qkv = []
        output, _ = self.prefill(arm, self.model.num_layers, capture=lambda _, value: qkv.append(words(value)),
                                 check_ordered=arm == "perturb_recompute_fp32")
        totals = {key: Error() for key in ("all", "q", "k", "v")}
        per_layer = []
        for layer, (a, b) in enumerate(zip(expected, qkv, strict=True)):
            values = projections(a, b, self.model.qkv_sizes)
            for key, error in values.items():
                totals[key].add(error)
            per_layer.append({"layer": layer, **{key: error.record() for key, error in values.items()}})

        expected_logits, expected_cache = native_output
        logits, cache = output
        by_kv = {key: Error() for key in ("k", "v", "all")}
        for left, right in zip(expected_cache, cache, strict=True):
            for key, a, b in zip("kv", left, right, strict=True):
                error = compare(words(a), words(b))
                by_kv[key].add(error)
                by_kv["all"].add(error)
        local_projection = self.projection(arm)[0]
        single = projections(expected[0], words(local_projection), self.model.qkv_sizes)
        logits_metrics = logits_detail(words(expected_logits), words(logits))
        return ({"layer0": {key: error.record() for key, error in single.items()},
                 "layers": per_layer, "all_layers": {key: error.record() for key, error in totals.items()},
                 "kv": by_kv["all"].record(), "kv_by_kind": {key: error.record() for key, error in by_kv.items()},
                 "logits": logits_metrics, "greedy_match": logits_metrics["greedy_match"],
                 "top5_overlap_count": logits_metrics["top5_overlap_count"],
                 "ordered_reference_matches": True if arm == "perturb_recompute_fp32" else None}, output)

    def _verify(self, receipts: dict[int, Commitment], refs: dict, replay_ms: float,
                native_receipts: dict[int, Commitment]) -> dict:
        start = perf_counter_ns()
        references = {layer: raw_bytes(words(value)) for layer, value in refs.items()}
        copy_ms = _ms(start)
        start = perf_counter_ns()
        valid = sum(verify_output(self.tasks[layer], receipt, references[layer])
                    for layer, receipt in receipts.items())
        hash_ms = _ms(start)
        first = min(receipts)
        receipt, task = receipts[first], self.tasks[first]
        original = references[first]
        wrong_round = verify_output(replace(task, round_challenge="different-round"), receipt, original)
        modified = bytes([receipt.root[0] ^ 1]) + receipt.root[1:]
        tampered = verify_output(task, Commitment(modified, receipt.task_tag), original)
        if valid != len(receipts) or wrong_round or tampered:
            raise AssertionError("commitment verification failed")
        return {"checked": len(receipts), "valid": valid, "reference_ms": replay_ms,
                "cpu_output_copy_ms": copy_ms, "cpu_root_ms": hash_ms,
                "total_ms": replay_ms + copy_ms + hash_ms,
                "native_receipt_matches": sum(receipt == native_receipts[layer] for layer, receipt in receipts.items()),
                "negative_control_layer": first, "wrong_task_accepted": wrong_round,
                "tampered_root_accepted": tampered}

    def check(self) -> tuple[dict, dict]:
        count = self.model.num_layers
        expected = []
        native_output, _ = self.prefill("native_bf16", count, capture=lambda _, value: expected.append(words(value)))
        native_receipts = {}
        numerics, verification = {}, {}
        for arm in ("native_bf16", "low_rank_corrected_bf16", "perturb_recompute_fp32"):
            numerics[arm], output = self._numerical_for(arm, expected, native_output)
            del output
        for arm in COMMITTED:
            producer_output, full_receipts = self.prefill(arm, count)
            actual_projection, projection_receipts = self.projection(arm)
            base = ARITHMETIC[arm]
            local, local_ms = _measure(lambda: self.projection(base)[0], self.device)
            refs = {}
            (independent, _), replay_ms = _measure(
                lambda save=refs.__setitem__: self.prefill(base, count, capture=save), self.device,
            )
            if arm == "pcr":
                native_receipts = full_receipts
            if not torch.equal(actual_projection.view(torch.int16), local.view(torch.int16)):
                raise AssertionError(f"{arm} changed its projection")
            left, left_cache = producer_output
            right, right_cache = independent
            if not torch.equal(left.view(torch.int16), right.view(torch.int16)) or any(
                not torch.equal(a.view(torch.int16), b.view(torch.int16))
                for pair, other in zip(left_cache, right_cache, strict=True)
                for a, b in zip(pair, other, strict=True)
            ):
                raise AssertionError(f"{arm} altered logits or KV relative to its arithmetic base")
            verification[arm] = {
                "layer0": self._verify(projection_receipts, {0: local}, local_ms, native_receipts),
                "all_layers": self._verify(full_receipts, refs, replay_ms, native_receipts),
            }
            numerics[arm] = numerics[base]
            del refs, independent, producer_output, left_cache, right_cache
        # Equal-root results compare to the native receipt after PCR was independently verified.
        return numerics, verification

    def resident_bytes(self, scope: str) -> dict:
        single = scope != "prefill_all"
        root = self.single.scratch_bytes if single else self.committer.scratch_bytes
        factors = {kind: _size(cached[0]) if single else sum(_size(f) for f in cached.values())
                   for kind, cached in self.factor_cache.items()}
        return {"native_bf16": 0, "low_rank_corrected_bf16": factors["low_rank_corrected_bf16"], "low_rank_corrected_bf16_commitment": factors["low_rank_corrected_bf16"] + root,
                "perturb_recompute_fp32": factors["perturb_recompute_fp32"] + self.recompute.low_level.workspace_bytes,
                "perturb_recompute_fp32_commitment": factors["perturb_recompute_fp32"] + self.recompute.low_level.workspace_bytes + root, "pcr": root}


def _architecture(case: PrefillCase, scope: str) -> dict:
    m, k, n, r = case.tokens, case.model.hidden_size, case.model.qkv_size, min(4, case.tokens)
    count = case.model.num_layers if scope == "prefill_all" else 1
    fma = m * k * n
    low_rank = r * (m * k + k * n)
    peel = 2 * r * m * n
    terms = {"native_bf16": (1, 0, 0), "low_rank_corrected_bf16": (1, 2 * low_rank, peel), "perturb_recompute_fp32": (2, low_rank, 0)}
    rows = {}
    for arm in ARMS:
        products, thin, correction = terms[ARITHMETIC[arm]]
        committed = arm in COMMITTED
        rows[arm] = {"observed_layers": count, "large_products": count * products,
                     "main_fma": count * products * fma, "encoding_and_thin_fma": count * thin,
                     "output_correction_fma": count * correction,
                     "nominal_fma": count * (products * fma + thin + correction),
                     "delta_fma": count * ((products - 1) * fma + thin + correction),
                     "resident_bytes": case.resident_bytes(scope)[arm],
                     "receipt_count": count if committed else 0,
                     "qkv_hashed_bytes": 2 * m * n * count if committed else 0,
                     "gpu_root_d2h_bytes": 32 * count if committed else 0,
                     "receipt_payload_bytes": 64 * count if committed else 0}
    leaf = max(1, (2 * m * n + 255) // 256)
    remaining, parents = leaf, 0
    while remaining > 1:
        remaining = (remaining + 1) // 2
        parents += remaining
    return {"shape_mkn": [m, k, n], "rank": r, "arms": rows,
            "commitment": {"leaf_hashes": count * leaf, "parent_hashes": count * parents,
                           "compression_blocks": count * (5 * leaf + 2 * parents),
                           "producer_task_tags": count, "batch_size": 4 if count > 1 else 1,
                           "batches": (count + 3) // 4 if count > 1 else 1}}


def _resource_case(case: PrefillCase, args, row: dict) -> None:
    from benchmarks.resources import memory_peaks, static_commitment, sustained

    for scope in ("projection", "prefill_all"):
        operations = case.operations(scope)
        full = scope == "prefill_all"
        row["resources"][scope] = {
            "attributed_resident_bytes": case.resident_bytes(scope),
            "memory": memory_peaks(operations, device=str(case.device), repeats=args.resource_repeats),
            "sustained": sustained(operations, device=str(case.device), repeats=args.resource_repeats,
                                   seconds=args.resource_seconds, batch_size=1 if full else 8,
                                   units_per_call=case.tokens if full else 1,
                                   unit="prefill_tokens" if full else "qkv"),
        }
        row["accounting"].setdefault(scope, _architecture(case, scope))["commitment"]["one_launch_batch"] = (
            static_commitment(case.tasks[0].nbytes, batch_size=4 if full else 1, jobs=4 if full else 1)
        )
        print(f"window {row['window']}, {case.tokens} tokens: {scope} resources done", flush=True)


def _run_case(case: PrefillCase, args, index: int, with_resources: bool) -> dict:
    row = {"window": index, "tokens": case.tokens, "batch": 1, "token_sha256": case.input_digest,
           "timings": {}, "timing_orders": {}, "resources": {}, "accounting": {}}
    row["factor_preparation"] = case.prepare()
    print(f"window {index}, {case.tokens} tokens: warmed factors and backend", flush=True)
    if args.resources_only:
        _resource_case(case, args, row)
        return row
    seeds = {scope: 8729 + 100 * index + case.tokens + i for i, scope in enumerate(SCOPES)}
    for scope in SCOPES:
        operations = case.operations(scope)
        row["timings"][scope], row["timing_orders"][scope] = _timings(
            operations, case.device, args.repeats, seeds[scope],
        )
        row["accounting"][scope] = _architecture(case, scope)
        print(scope, {method_name(arm): round(x["median_ms"], 3)
                      for arm, x in row["timings"][scope].items()}, flush=True)
    control = {"pcr_batch1": lambda: case.prefill("pcr", case.model.num_layers, batch_one=True),
               "pcr": lambda: case.prefill("pcr", case.model.num_layers)}
    row["timings"]["prefill_all_batch1"], row["timing_orders"]["prefill_all_batch1"] = _timings(
        control, case.device, args.repeats, seeds["prefill_all"] + 804,
    )
    if args.fresh_repeats:
        row["timings"]["fresh_prefill_all"], row["timing_orders"]["fresh_prefill_all"] = _timings(
            case.operations("prefill_all", fresh=True), case.device, args.fresh_repeats,
            seeds["prefill_all"] + 215,
        )
        print("fresh_prefill_all", {method_name(arm): round(x["median_ms"], 3)
                                   for arm, x in row["timings"]["fresh_prefill_all"].items()}, flush=True)
    row["numerical"], row["verification"] = case.check()
    print(f"window {index}, {case.tokens} tokens: outputs and receipts checked", flush=True)
    if with_resources:
        _resource_case(case, args, row)
    return row


def _tokens(path: Path, model: QwenCuda, limit: int) -> list[int]:
    ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or len(ids) < limit:
        raise ValueError(f"{path.name} needs at least {limit} tokens")
    if any(type(value) is not int or not 0 <= value < model.vocab_size for value in ids[:limit]):
        raise ValueError(f"{path.name} contains an invalid token ID")
    return ids


def _driver_version() -> str | None:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       encoding="utf-8", timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _source_hashes() -> dict:
    checkout = Path(__file__).resolve().parents[1]
    files = [checkout / "pyproject.toml"]
    for relative in ("src/pcr", "baselines", "benchmarks", "examples"):
        files.extend(path for path in (checkout / relative).rglob("*")
                     if path.is_file() and path.suffix in (".py", ".cu", ".cuh"))
    return {path.relative_to(checkout).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}


def _save(output: Path, state: dict) -> None:
    staging = output.with_suffix(output.suffix + ".tmp")
    staging.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(output)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens-json", type=Path, required=True, action="append")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--fresh-repeats", type=int, default=3)
    parser.add_argument("--resource-repeats", type=int, default=3)
    parser.add_argument("--resource-seconds", type=float, default=1.2)
    parser.add_argument("--resource-lengths", type=int, nargs="*", default=[128, 512, 2048])
    parser.add_argument("--resources-only", action="store_true", help="capture memory/energy/throughput in a separate process")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.lengths) < 4 or len(set(args.lengths)) != len(args.lengths) or args.repeats < 2
            or args.fresh_repeats < 0 or args.resource_repeats < 1 or args.resource_seconds <= 0):
        parser.error("use unique lengths >=4, repeats >=2, and positive resource settings")
    if args.output.exists():
        parser.error("the output path already exists")
    if args.resources_only and (len(args.tokens_json) != 1 or set(args.lengths) != set(args.resource_lengths)):
        parser.error("--resources-only expects one window and matching --lengths and --resource-lengths")
    return args


@torch.inference_mode()
def main() -> None:
    args = _args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("use an explicit CUDA device such as cuda:0")
    torch.cuda.set_device(device)
    cp.cuda.Device(device.index).use()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = QwenCuda(args.checkpoint, device)
    if max(args.lengths) > model.max_positions:
        raise ValueError("input length exceeds checkpoint context size")
    checkpoint = _checkpoint_digest(args.checkpoint)
    properties = torch.cuda.get_device_properties(device)
    environment = {"model": args.checkpoint.name, "layer_count": model.num_layers,
                   "hidden_size": model.hidden_size, "qkv_widths": model.qkv_sizes,
                   "gpu": properties.name, "total_memory_bytes": properties.total_memory,
                   "compute_capability": list(torch.cuda.get_device_capability(device)),
                   "driver": _driver_version(), "torch": torch.__version__, "cupy": cp.__version__,
                   "cuda": torch.version.cuda, "checkpoint_sha256": checkpoint,
                   "tf32": False, "bf16_reduced_precision_reduction": False}
    profile = json.dumps(environment, sort_keys=True)
    state = {"schema": "pcr-comparison-v2", "status": "running", "environment": environment,
             "source_sha256": _source_hashes(),
             "design": {"repeats": args.repeats, "fresh_repeats": args.fresh_repeats,
                        "resource_repeats": args.resource_repeats, "resource_seconds": args.resource_seconds,
                        "lengths": args.lengths, "resource_lengths": args.resource_lengths,
                        "arms": ARMS, "arm_labels": {arm: method_name(arm) for arm in (*ARMS, "pcr_batch1")},
                        "timing_end": "last-token logits, full KV cache and all selected receipts ready",
                        "factor_setup": "fixed requests with resident arm-specific prepared factors; fresh scope regenerates at each layer",
                        "resource_windows": [0] if args.resource_lengths else [], "hash_batch": 4},
             "records": []}
    for index, token_path in enumerate(args.tokens_json):
        ids = _tokens(token_path, model, max(args.lengths))
        for length in args.lengths:
            case = PrefillCase(model, ids[:length], index, checkpoint, profile)
            try:
                state["records"].append(_run_case(case, args, index, index == 0 and length in args.resource_lengths))
                _save(args.output, state)
            finally:
                case.close()
                del case
                cp.get_default_memory_pool().free_all_blocks()
                torch.cuda.empty_cache()
    state["status"] = "complete"
    _save(args.output, state)


if __name__ == "__main__":
    main()
