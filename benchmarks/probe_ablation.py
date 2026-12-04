"""Compare delivery of the same trained read-only sentiment probe during prefill."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.numerics import words
from benchmarks.run import _driver_version, _measure, _save, _source_hashes, _timings, _tokens
from examples._qwen2 import QwenCuda
from examples.qwen_prefill import _assert_same_output, _checkpoint_digest
from pcr import token_digest


def _dataset(path, model):
    data = json.loads(path.read_text(encoding="utf-8"))
    for split in ("train", "eval"):
        for record in data[split]:
            ids = record["ids"]
            if (
                not ids
                or len(ids) > model.max_positions
                or any(type(i) is not int or not 0 <= i < model.vocab_size for i in ids)
                or record["label"] not in (0, 1)
            ):
                raise ValueError(f"invalid token IDs or label in {split}")
    return data


def _batches(records, device, size=16):
    for start in range(0, len(records), size):
        batch = records[start : start + size]
        lengths = [len(record["ids"]) for record in batch]
        width = max(lengths)
        ids = torch.tensor(
            [record["ids"] + [0] * (width - n) for record, n in zip(batch, lengths, strict=True)],
            dtype=torch.long,
            device=device,
        )
        token_positions = torch.tensor([n - 1 for n in lengths], device=device)
        labels = torch.tensor([record["label"] for record in batch], dtype=torch.float64)
        yield ids, token_positions, labels


def _features(model, records, target):
    features, labels = [], []
    for ids, positions, expected in _batches(records, model.device):

        def capture(layer, hidden):
            if layer == target:
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                features.append(hidden[rows, positions].to(dtype=torch.float64, device="cpu"))

        model(ids, post_mlp_observe=capture)
        labels.append(expected)
    return torch.cat(features), torch.cat(labels)


def _fit(features, labels):
    mean = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(1e-6)
    normalized = (features - mean) / scale
    weight = torch.zeros(features.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS((weight, bias), max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        logits = normalized @ weight + bias
        loss = F.binary_cross_entropy_with_logits(logits, labels) + 0.01 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        raw_weight = weight / scale
        return raw_weight.float().unsqueeze(0), (bias - mean @ raw_weight).float().reshape(1)


class ProbeCase:
    def __init__(self, model, target, weight, bias, scorers):
        self.model = model
        self.target = target
        self.weight = weight
        self.bias = bias
        self.scorers = scorers
        self.stream = torch.cuda.Stream(device=model.device)

    def inline(self, hidden):
        return F.linear(hidden.float(), self.weight, self.bias).sigmoid_()

    def run(self, ids, arm, *, qkv_override=None, model_done=None):
        score = None

        def observe(layer, hidden):
            nonlocal score
            if layer != self.target:
                return
            if arm == "pcr_side_stream":
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.model.device))
                with torch.cuda.stream(self.stream):
                    self.stream.wait_event(ready)
                    hidden.record_stream(self.stream)
                    score = self.inline(hidden)
            else:
                score = self.scorers[arm](hidden)

        output = self.model(
            ids,
            qkv_override=qkv_override,
            post_mlp_observe=None if arm == "native_bf16" else observe,
        )
        if model_done is not None:
            model_done.record()
        return output, score


ARMS = (
    "native_bf16",
    "pytorch_same_stream",
    "dmi_head_component",
    "xmix_linear_probe",
    "pcr_side_stream",
)


def _validate(case, ids):
    native, reference_scores = _measure(
        lambda: case.run(ids, "pytorch_same_stream"), case.model.device
    )[0]
    reference_scores = reference_scores.cpu().clone()
    native_qkv = []

    def capture(layer, x, weight, bias):
        output = F.linear(x, weight, bias)
        if layer != len(native_qkv):
            raise RuntimeError("unexpected reference layer order")
        native_qkv.append(words(output))
        return output

    _assert_same_output(native, case.model(ids, qkv_override=capture))

    def verify(layer, x, weight, bias):
        output = F.linear(x, weight, bias)
        if not np.array_equal(words(output), native_qkv[layer]):
            raise RuntimeError(f"the probe changed QKV bits at layer {layer}")
        return output

    results = {}
    for arm in ARMS:
        output, scores = _measure(
            lambda: case.run(ids, arm, qkv_override=verify), case.model.device
        )[0]
        _assert_same_output(native, output)
        result = {
            "qkv_words_checked": sum(data.size for data in native_qkv),
            "logits_kv_bitwise": True,
            "scores_checked": 0,
        }
        if arm != "native_bf16":
            scores = scores.cpu().reshape(reference_scores.shape)
            torch.testing.assert_close(scores, reference_scores, rtol=2e-5, atol=2e-6)
            result.update(
                scores_checked=scores.numel(),
                score_max_abs_error=float((scores - reference_scores).abs().max()),
            )
        results[arm] = result
    return results


def _heldout(case, records):
    predictions = {arm: [] for arm in ARMS[1:]}
    labels = []
    for ids, positions, expected in _batches(records, case.model.device):
        labels.append(expected)
        rows = torch.arange(ids.shape[0], device=ids.device)
        for arm in predictions:
            _, scores = _measure(lambda: case.run(ids, arm), case.model.device)[0]
            scores = scores.reshape(ids.shape)
            predictions[arm].append(scores[rows, positions].cpu())
    labels = torch.cat(labels).bool()
    reference = torch.cat(predictions["pytorch_same_stream"])
    results = {}
    for arm, batches in predictions.items():
        scores = torch.cat(batches)
        torch.testing.assert_close(scores, reference, rtol=2e-5, atol=2e-6)
        labels_match = torch.equal(scores >= 0.5, reference >= 0.5)
        wins = scores[labels][:, None] - scores[~labels]
        results[arm] = {
            "count": len(scores),
            "correct": int(((scores >= 0.5) == labels).sum()),
            "auc": float(((wins > 0).float() + (wins == 0) * 0.5).mean()),
            "labels_match_reference": labels_match,
            "score_max_abs_error": float((scores - reference).abs().max()),
        }
    return results


@torch.no_grad()
def _benchmark_case(case, ids, repeats, seed):
    validation = _validate(case, ids)
    operations = {arm: lambda arm=arm: case.run(ids, arm) for arm in ARMS}
    timings, orders = _timings(operations, case.model.device, repeats, seed)
    for arm in ARMS:
        before = torch.cuda.memory_allocated(case.model.device)
        torch.cuda.reset_peak_memory_stats(case.model.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def phase_probe():
            start.record()
            return case.run(ids, arm, model_done=end)

        _, joint = _measure(phase_probe, case.model.device)
        timings[arm].update(
            producer_stream_ms_probe=start.elapsed_time(end),
            joint_wall_ms_probe=joint,
            peak_torch_allocated_increment_bytes=torch.cuda.max_memory_allocated(case.model.device)
            - before,
        )
    return validation, timings, orders


def main():
    from benchmarks import dmi_probe, xmix_probe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="tokenized labeled train/eval JSON"
    )
    parser.add_argument("--tokens-json", type=Path, action="append", required=True)
    parser.add_argument("--xmix-source", type=Path, required=True)
    parser.add_argument("--dmi-source", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths) or args.repeats < 2:
        parser.error("use distinct positive lengths and at least two repeats")
    if args.output.exists():
        parser.error("the output path already exists")
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        parser.error("specify an explicit CUDA device")
    torch.cuda.set_device(device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = QwenCuda(args.checkpoint, device)
    if max(args.lengths) > model.max_positions:
        parser.error("input length exceeds the model context size")
    data = _dataset(args.dataset, model)
    target = model.num_layers // 2 - 1
    max_rows = max(max(args.lengths), 16 * max(len(row["ids"]) for row in data["eval"]))
    checkpoint = _checkpoint_digest(args.checkpoint)
    features, labels = _features(model, data["train"], target)
    weight_cpu, bias_cpu = _fit(features, labels)
    probe_hash = hashlib.sha256(
        weight_cpu.numpy().tobytes() + bias_cpu.numpy().tobytes()
    ).hexdigest()
    weight, bias = weight_cpu.to(device), bias_cpu.to(device)
    dmi = dmi_probe.prepare(weight, bias, device, max_rows, source_dir=args.dmi_source)
    xmix = xmix_probe.prepare(weight, bias, device, max_rows, args.xmix_source)
    dmi_metadata = {key: value for key, value in dmi.metadata.items() if key != "source_dir"}
    dmi_metadata["compile_options"] = [
        "-I<CUDA toolkit include directory>" if option.startswith("-I") else option
        for option in dmi_metadata["compile_options"]
    ]
    scorers = {
        "dmi_head_component": lambda hidden: dmi(hidden).sigmoid_(),
        "xmix_linear_probe": xmix,
    }
    case = ProbeCase(model, target, weight, bias, scorers)
    scorers["pytorch_same_stream"] = case.inline
    state = {
        "schema": "pcr-linear-probe-ablation-v1",
        "status": "running",
        "records": [],
        "environment": {
            "model": args.checkpoint.name,
            "checkpoint_sha256": checkpoint,
            "gpu": torch.cuda.get_device_name(device),
            "driver": _driver_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tf32": False,
        },
        "source_sha256": _source_hashes(),
        "dataset": data["metadata"],
        "dataset_token_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "probe": {
            "tap": "post-MLP output before residual",
            "layer_zero_based": target,
            "weight_and_bias_sha256": probe_hash,
            "fit_examples": len(features),
            "training": "CPU FP64 L2 logistic regression on last prompt token",
            "score": "FP32 dot and bias, sigmoid, one output per input token",
            "dmi_revision": "86e937b549315f473be500683eb15a88818d4abc",
            "xmix_revision": "a1292229e413e71affc6fb45da4886680b118624",
            "external_scope": "scoring components in a shared Qwen runner",
            "logistic_fit": {
                "l2_coefficient": 0.01,
                "lbfgs_max_iterations": 100,
                "cpu_threads": torch.get_num_threads(),
                "standardized_inputs": True,
            },
            "dmi_component": dmi_metadata,
            "xmix_component": {
                key: value for key, value in xmix.metadata.items() if key != "source_path"
            },
            "external_preallocated_workspace_bytes": {
                "dmi": dmi.scratch_bytes,
                "xmix": xmix.scratch_bytes,
            },
        },
        "design": {
            "lengths": args.lengths,
            "repeats": args.repeats,
            "timing_end": "logits, full KV cache and the full score vector ready on GPU",
            "score_tolerance": {"rtol": 2e-5, "atol": 2e-6},
        },
        "heldout": _heldout(case, data["eval"]),
    }
    print("Held-out scoring and validation complete", flush=True)
    for window, token_path in enumerate(args.tokens_json):
        tokens = _tokens(token_path, model, max(args.lengths))
        for length in args.lengths:
            prefix = tokens[:length]
            ids = torch.tensor([prefix], dtype=torch.long, device=device)
            seed = 7079 + window * model.max_positions + length
            validation, timings, orders = _benchmark_case(case, ids, args.repeats, seed)
            state["records"].append(
                {
                    "tokens": length,
                    "window": window,
                    "token_ids_sha256": token_digest([prefix]),
                    "seed": seed,
                    "validation": validation,
                    "orders": orders,
                    "timings": timings,
                }
            )
            _save(args.output, state)
            print(f"Window {window}, {length} tokens: validation and timings complete", flush=True)
    state["status"] = "complete"
    _save(args.output, state)


if __name__ == "__main__":
    main()
