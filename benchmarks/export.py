"""CPU-only CSV and latency-figure export for complete PCR comparison JSON.

Run ``python -m benchmarks.export INPUT_JSON OUT_DIR`` from the source tree.
Only Matplotlib is needed beyond the standard library; CUDA is never imported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from ._history import normalize_comparison
from .methods import (
    CANONICAL_METHOD_IDS,
    canonical_method_id,
    method_name,
    method_spec,
)

ARMS = CANONICAL_METHOD_IDS[:6]
ARITHMETIC = {arm: method_spec(arm).arithmetic_base_id for arm in ARMS}
LABELS = {arm: method_name(arm) for arm in CANONICAL_METHOD_IDS}


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _flatten(child, f"{prefix}.{key}" if prefix else key)
    elif not isinstance(value, (list, tuple)):
        yield prefix, value


def _unit(metric, throughput_unit="unit"):
    key = metric.rsplit(".", 1)[-1]
    if key.endswith("_bytes"):
        return "bytes"
    if key.endswith("_ms"):
        return "ms"
    if key.endswith("_seconds"):
        return "s"
    if key.endswith("_pct"):
        return "%"
    if key.endswith("_c"):
        return "degC"
    if key.endswith("_w"):
        return "W"
    if key.endswith("_mj"):
        return "mJ"
    if key.endswith("_j_per_call"):
        return "J/call"
    if key.endswith("_j_per_unit"):
        return f"J/{throughput_unit}"
    if key.endswith("_j"):
        return "J"
    if key == "calls_per_second":
        return "calls/s"
    if key.endswith("_per_second"):
        return f"{throughput_unit}/s"
    if key in ("relative_l2", "kl_native_to_arm"):
        return "ratio" if key == "relative_l2" else "nats"
    if key in ("max_abs", "rmse"):
        return "decoded BF16 value"
    if key in ("sum_squared", "reference_squared"):
        return "squared decoded BF16 value"
    if key.endswith("_fma"):
        return "nominal matrix multiply-add terms"
    if key == "compression_blocks":
        return "BLAKE2s 64-byte compression blocks"
    if key in ("leaf_hashes", "parent_hashes", "producer_task_tags"):
        return "hash calls"
    if key == "native_receipt_matches":
        return "count"
    if key.endswith("_match") or key.endswith("_matches") or key.endswith("_accepted"):
        return "boolean"
    return "count" if key in ("elements", "different_words", "nonfinite_words", "calls", "units") \
        or key.endswith("_count") or key in ("checked", "valid", "native_receipt_matches") else "see metric"


def _csv(path, rows, first):
    # Method columns and embedded accounting paths use descriptive IDs.
    public_rows = []
    for row in rows:
        public = dict(row)
        arm = row.get("arm")
        if arm is None:
            components = str(row.get("metric", "")).split(".")
            if len(components) > 1 and components[0] == "arms":
                arm = components[1]
        if arm is not None:
            public["method_id"] = canonical_method_id(arm)
            public["method_name"] = method_name(arm)
            if "label" in public:
                public["label"] = method_name(arm)
        if "arithmetic_base" in public:
            public["arithmetic_base_id"] = canonical_method_id(public["arithmetic_base"])
        public_rows.append(public)
    keys = list(first)
    for row in public_rows:
        keys.extend(key for key in row if key not in keys)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(public_rows)


def _resource_rows(case, base):
    rows = []
    for scope, groups in case.get("resources", {}).items():
        for arm, value in groups.get("attributed_resident_bytes", {}).items():
            rows.append({**base, "scope": scope, "arm": arm, "group": "ownership",
                         "metric": "attributed_resident_bytes", "value": value, "unit": "bytes",
                         "statistic": "source-accounted retained storage", "available": value is not None})
        for group, probe in groups.items():
            if not isinstance(probe, dict) or "summary" not in probe:
                continue
            unit = probe.get("unit", "unit")
            for arm, metrics in probe["summary"].items():
                records = [record for record in probe.get("records", []) if record.get("arm") == arm]
                common = {**base, "scope": scope, "arm": arm, "group": group,
                          "repetitions": len(records), "source_scope": probe.get("scope", "")}
                for metric, value in _flatten(metrics):
                    rows.append({**common, "metric": metric, "value": value,
                                 "unit": _unit(metric, unit),
                                 "statistic": "source median across resource repetitions",
                                 "available": value is not None})
                # Additional top-level resource statistics are already measured,
                # but absent from the source's abbreviated summary dictionary.
                selected = ("wall_seconds", "calls", "units", "energy_j", "energy_mj",
                            "sampled_power_integral_j", "power_sample_count")
                for metric in selected:
                    values = [record[metric] for record in records
                              if isinstance(record.get(metric), (int, float))
                              and not isinstance(record[metric], bool)
                              and math.isfinite(record[metric])]
                    if any(metric in record for record in records) and metric not in metrics:
                        rows.append({**common, "metric": metric,
                                     "value": median(values) if values else None,
                                     "unit": _unit(metric, unit),
                                     "statistic": "median across finite resource repetitions",
                                     "available": bool(values)})
                sample_keys = sorted({key for record in records for sample in record.get("samples", [])
                                      for key in sample if key != "time_ns"})
                for metric in sample_keys:
                    per_repeat = []
                    present = False
                    for record in records:
                        values = []
                        for sample in record.get("samples", []):
                            value = sample.get(metric)
                            present |= metric in sample
                            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                                values.append(value)
                        if values:
                            per_repeat.append(median(values))
                    if present and (per_repeat or all(
                        sample.get(metric) is None for record in records for sample in record.get("samples", [])
                    )):
                        rows.append({**common, "group": group + ".sampled",
                                     "metric": metric, "value": median(per_repeat) if per_repeat else None,
                                     "unit": _unit(metric, unit),
                                     "statistic": "median of within-repetition sample medians",
                                     "available": bool(per_repeat)})
    return rows


def _figure(data, directory):
    groups = defaultdict(dict)
    for case in data["records"]:
        values = case.get("timings", {}).get("prefill_all")
        if values:
            if case.get("batch") != 1:
                raise ValueError("the current latency figure expects measured batch size 1")
            if set(ARMS) - set(values):
                raise ValueError("whole-prefill figure requires all six measured arms")
            groups[case["tokens"]][case["window"]] = values
    if not groups:
        return [], []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    contexts = sorted(groups)
    averages, summary = {}, []
    for tokens in contexts:
        averages[tokens] = {}
        for arm in ARMS:
            values = [record[arm]["median_ms"] for record in groups[tokens].values()]
            value = mean(values)
            averages[tokens][arm] = value
            summary.append({"tokens": tokens, "arm": arm, "label": LABELS[arm],
                            "windows": len(values), "window_ids": json.dumps(sorted(groups[tokens])),
                            "mean_of_window_medians_ms": value,
                            "ratio_to_native_mean_of_medians": value / averages[tokens]["native_bf16"],
                            "statistic": "arithmetic mean of per-window medians; not pooled samples"})
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
        colors = ("#3679ae", "#d28935", "#8064a5")
        width = .24
        for ax, arms, title in zip(axes, (ARMS[:3], ARMS[3:]),
                                   ("Without output commitments", "Matched output commitments"), strict=True):
            for position, (arm, color) in enumerate(zip(arms, colors, strict=True)):
                x = [index + (position - 1) * width for index in range(len(contexts))]
                bars = ax.bar(x, [averages[tokens][arm] for tokens in contexts], width,
                              color=color, label=method_name(arm), zorder=3)
                ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
            ax.set_xticks(range(len(contexts)), [str(value) for value in contexts])
            ax.set_xlabel("Context length (tokens; batch size 1)")
            ax.set_title(title, fontsize=11)
            ax.grid(axis="y", color="#dce1e6", linewidth=.7, zorder=0)
            ax.set_axisbelow(True)
            ax.legend(loc="upper left", fontsize=8, frameon=False)
        peak = max(value for by_arm in averages.values() for value in by_arm.values())
        axes[0].set_ylim(0, peak * 1.3 if peak else 1)
        axes[0].set_ylabel("Whole-prefill latency (ms)")
        model = data.get("environment", {}).get("model", "Qwen2")
        fig.suptitle(f"{model}: whole-prefill latency", fontsize=14)
        counts = {len(windows) for windows in groups.values()}
        window_note = ("Single-window median" if counts == {1} else
                       f"Mean of {next(iter(counts))} per-window medians"
                       if len(counts) == 1 else "Mean of available per-window medians (counts in CSV)")
        note = (window_note + "; equal window weights; shared y-axis.\n"
                "Ends at last-token logits, full KV cache and any selected receipts ready. "
                "Prepared factors; verifier replay excluded.")
        fig.text(.5, .025, note, ha="center", va="bottom", fontsize=8, color="#47515b")
        fig.tight_layout(rect=(0, .11, 1, .93))
        paths = [directory / "whole_prefill_latency.png", directory / "whole_prefill_latency.svg"]
        for path in paths:
            fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
    return paths, summary


def export_results(input_json, out_dir):
    """Export only observed values; missing resource metrics remain empty cells.

    Figure bars are arithmetic means of each window's stored median_ms.
    Per-case quantiles and all resource scopes remain separate in the CSVs.
    """
    source, directory = Path(input_json), Path(out_dir)
    data = normalize_comparison(json.loads(source.read_text(encoding="utf-8")))
    if data.get("status") != "complete":
        raise ValueError("expected complete PCR comparison input")
    seen = set()
    layers, numerics, latencies, samples, resources, accounting, verification, setup = ([] for _ in range(8))
    for case in data["records"]:
        key = case["window"], case["tokens"]
        if key in seen:
            raise ValueError(f"duplicate case: {key}")
        seen.add(key)
        base = {"window": case["window"], "tokens": case["tokens"], "batch": case.get("batch")}
        for arm, result in case.get("numerical", {}).items():
            for layer in result.get("layers", []):
                for kind, metrics in layer.items():
                    if isinstance(metrics, dict):
                        layers.append({**base, "arm": arm, "arithmetic_base": ARITHMETIC.get(arm, arm),
                                       "layer": layer["layer"], "projection": kind,
                                       "value_unit": "decoded BF16", "relative_l2_unit": "ratio", **metrics})
            for metric, value in _flatten({key: value for key, value in result.items() if key != "layers"}):
                numerics.append({**base, "arm": arm, "metric": metric, "value": value, "unit": _unit(metric)})
        for scope, arms in case.get("timings", {}).items():
            for arm, result in arms.items():
                values = result["samples_ms"]
                if not values or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
                    raise ValueError(f"invalid latency samples: {key}, {scope}, {arm}")
                if not math.isclose(median(values), result["median_ms"], rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError("stored median does not match raw latency samples")
                latencies.append({**base, "scope": scope, "arm": arm, "label": LABELS.get(arm, arm),
                                  "samples": len(values), "unit": "ms", **{key: value for key, value in result.items()
                                  if key != "samples_ms" and not isinstance(value, (list, dict))}})
                samples.extend({**base, "scope": scope, "arm": arm, "repeat": i, "latency_ms": value}
                               for i, value in enumerate(values))
        resources.extend(_resource_rows(case, base))
        for scope, values in case.get("accounting", {}).items():
            for metric, value in _flatten(values):
                accounting.append({**base, "scope": scope, "metric": metric, "value": value,
                                   "unit": _unit(metric), "statistic": "source-level semantic accounting, not hardware counters"})
        for arm, values in case.get("verification", {}).items():
            for metric, value in _flatten(values):
                verification.append({**base, "arm": arm, "metric": metric, "value": value, "unit": _unit(metric)})
        for arm, values in case.get("factor_preparation", {}).items():
            for metric, value in _flatten(values):
                setup.append({**base, "arm": arm, "metric": metric, "value": value, "unit": _unit(metric)})
            setup.extend({**base, "arm": arm, "layer": i, "metric": "factor_stage_ms", "value": value, "unit": "ms"}
                         for i, value in enumerate(values.get("factor_stage_ms", [])))
    directory.mkdir(parents=True, exist_ok=True)
    common = ("window", "tokens", "batch")
    tables = {"per_layer_numerics.csv": (layers, (*common, "arm", "layer", "projection")),
              "numerical_summary.csv": (numerics, (*common, "arm", "metric", "value", "unit")),
              "latency.csv": (latencies, (*common, "scope", "arm", "label", "samples", "unit")),
              "latency_samples.csv": (samples, (*common, "scope", "arm", "repeat", "latency_ms")),
              "resource_medians.csv": (resources, (*common, "scope", "arm", "group", "metric", "value", "unit")),
              "logical_accounting.csv": (accounting, (*common, "scope", "metric", "value", "unit")),
              "verification.csv": (verification, (*common, "arm", "metric", "value", "unit")),
              "factor_preparation.csv": (setup, (*common, "arm", "metric", "value", "unit"))}
    for filename, (rows, fields) in tables.items():
        _csv(directory / filename, rows, fields)
    figures, averages = _figure(data, directory)
    _csv(directory / "whole_prefill_window_means.csv", averages,
         ("tokens", "arm", "label", "windows", "window_ids", "mean_of_window_medians_ms"))
    paths = [directory / filename for filename in tables] + [directory / "whole_prefill_window_means.csv", *figures]
    result = {"schema": "pcr-comparison-export-v2", "status": "complete",
              "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "methods_sha256": hashlib.sha256(Path(__file__).with_name("methods.py").read_bytes()).hexdigest(),
              "case_count": len(seen), "cases": [list(key) for key in sorted(seen)],
              "csv_rows": {name: len(rows) for name, (rows, _) in tables.items()},
              "figure_csv_rows": len(averages), "figures": [path.name for path in figures],
              "notes": ["Figure: arithmetic mean of stored window-level prefill_all medians, equal weights; not pooled samples or a confidence interval.",
                        "Resource cells retain only available windows; empty cells are unavailable, never imputed zero.",
                        "Torch high-water counters are exact; CuPy/NVML peaks are sampled. Retained setup is shared; per-allocator peaks are not additive.",
                        "Primary timings use prepared factors; fresh_prefill_all and factor preparation remain separate.",
                        "Errors compare BF16 storage decoded to values; relative L2 is a ratio and RMSE/max_abs use decoded numeric units.",
                        "Low-Rank Corrected BF16 is a floating-point encoding/correction baseline; Perturb-and-Recompute FP32 has its own sequential-FP32 reference. A commitment does not prove inference or fresh work.",
                        "Method keys, method_id and method_name use descriptive public identifiers and labels."],
              "artifacts": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    (directory / "export_manifest.json").write_text(
        json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    result = export_results(args.input_json, args.out_dir)
    print(json.dumps({"status": result["status"], "cases": result["case_count"],
                      "csv_rows": result["csv_rows"], "figures": result["figures"]}))


if __name__ == "__main__":
    main()
