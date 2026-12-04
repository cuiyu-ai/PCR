"""Run all three numerical baselines on a portable BF16 projection fixture."""

import hashlib
import json
import random
import time
from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path

import numpy as np

ARMS = ("native", "low_rank_corrected_bf16", "perturb_recompute_fp32")
ARM_LABELS = {"native": "Native BF16", "low_rank_corrected_bf16": "Low-Rank Corrected BF16",
              "perturb_recompute_fp32": "Perturb-and-Recompute FP32"}


def _canonical_arm(value):
    if value not in ARMS:
        raise ArgumentTypeError("choose one of: " + ", ".join(ARMS))
    return value


def main(argv=None):
    parser = ArgumentParser(description=__doc__,
                            epilog="Methods: Native BF16; Low-Rank Corrected BF16; Perturb-and-Recompute FP32.")
    parser.add_argument("--fixture", type=Path, required=True,
                        help="NPZ with raw-BF16 activation/weight/bias arrays; no pickle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arms", nargs="+", type=_canonical_arm, choices=ARMS,
                        default=list(ARMS), help="numerical methods to compare")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=17, help="timing interleave seed")
    parser.add_argument("--factor-seed", type=int, default=0)
    parser.add_argument("--model-id", default="Qwen2.5-0.5B-live-BF16",
                        help="factor compatibility seed label, not validation of a model")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup < 0 or len(set(args.arms)) != len(args.arms):
        parser.error("positive repeats, nonnegative warmup and distinct arms required")
    if args.output.exists() and not args.overwrite:
        parser.error("output already exists; use another path or --overwrite")

    import cupy as cp
    import torch

    from . import LowRankCorrectedBF16, NativeBF16, PerturbRecomputeFP32, prepare_factors
    from .fixture_io import load_cuda_fixture

    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("these measured paths require a CUDA device")
    torch.cuda.set_device(device)
    cp.cuda.Device(torch.cuda.current_device()).use()
    # Record precision settings explicitly for reproducible comparisons.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    x, w, b = load_cuda_fixture(args.fixture, str(device))
    operations = {"native": NativeBF16(), "low_rank_corrected_bf16": LowRankCorrectedBF16(),
                  "perturb_recompute_fp32": PerturbRecomputeFP32()}
    records = {}
    setup_start = time.perf_counter_ns()
    factors, factor_metadata = prepare_factors(
        x, w, b, rank=args.rank, alpha=args.alpha, model_id=args.model_id,
        seed_id=args.factor_seed, return_metadata=True)
    torch.cuda.synchronize(device)
    factor_preparation_ms = (time.perf_counter_ns() - setup_start) / 1e6
    with torch.inference_mode():
        native = operations["native"](x, w, b)
        specified = (operations["perturb_recompute_fp32"].reference(x, w, b)
                     if "perturb_recompute_fp32" in args.arms else None)
        for name in args.arms:
            y = operations[name](x, w, b, factors)
            delta = y.float().double() - native.float().double()
            denominator = float(torch.linalg.vector_norm(native.float().double()).item())
            numerical = {
                "mismatched_bf16_bits_vs_native": int(torch.count_nonzero(
                    y.view(torch.int16) != native.view(torch.int16)).item()),
                "relative_l2_vs_native": float(torch.linalg.vector_norm(delta).item()) / max(denominator, 1e-30),
                "nonfinite_outputs": int(torch.count_nonzero(~torch.isfinite(y)).item())}
            if name == "perturb_recompute_fp32":
                numerical["mismatched_bf16_bits_vs_specified_reference"] = int(torch.count_nonzero(
                    y.view(torch.int16) != specified.view(torch.int16)).item())
            records[name] = {"numerical": numerical, "samples_ms": []}
        for _ in range(args.warmup):
            for name in args.arms:
                operations[name](x, w, b, factors)
        torch.cuda.synchronize(device)
        rng = random.Random(args.seed)
        timing_orders = []
        for _ in range(args.repeats):
            order = list(args.arms)
            rng.shuffle(order)
            timing_orders.append(order)
            for name in order:
                torch.cuda.synchronize(device)
                start = time.perf_counter_ns()
                y = operations[name](x, w, b, factors)
                torch.cuda.synchronize(device)
                records[name]["samples_ms"].append((time.perf_counter_ns() - start) / 1e6)
                del y
    for record in records.values():
        for key, quantile in (("median_ms", 50), ("p10_ms", 10), ("p90_ms", 90)):
            record[key] = float(np.percentile(record["samples_ms"], quantile))
    passed = all(v["numerical"]["nonfinite_outputs"] == 0 for v in records.values())
    if "perturb_recompute_fp32" in records:
        passed &= records["perturb_recompute_fp32"]["numerical"]["mismatched_bf16_bits_vs_specified_reference"] == 0
    sources = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.rglob("*") if p.is_file() and p.suffix in (".py", ".cu")}
    result = {
        "schema": "pcr-standalone-baseline-benchmark-v1", "status": "complete" if passed else "failed",
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "activation_shape": list(x.shape), "weight_shape": list(w.shape), "dtype": "bfloat16",
        "warmup": args.warmup, "repeats": args.repeats, "arms": args.arms,
        "arm_labels": {name: ARM_LABELS[name] for name in args.arms},
        "timing_scope": "synchronized host wall time; includes conversions, launches, per-call outputs and prepared scratch use",
        "excluded": ["fixture load", "factor generation/transfers", "NVRTC compilation", "warmup"],
        "factor_preparation_ms": factor_preparation_ms, "factors": factor_metadata,
        "timing_orders": timing_orders, "records": records,
        "environment": {"torch": torch.__version__, "cupy": cp.__version__, "torch_cuda": torch.version.cuda,
                        "device": torch.cuda.get_device_name(device),
                        "tf32": torch.backends.cuda.matmul.allow_tf32,
                        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction},
        "source_sha256": sources,
        "kernels": (operations["perturb_recompute_fp32"].kernels.metadata()
                    if operations["perturb_recompute_fp32"].kernels else None),
        "scope": "one projection, no model-quality assessment, cryptographic proof, commitment or PoW"}
    for operation in operations.values():
        operation.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "median_ms": {key: value["median_ms"] for key, value in records.items()}}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
