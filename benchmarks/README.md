# Matched prefill comparison

Run from the PCR source tree with the `cuda12` dependencies and the same local BF16 checkpoint format used by the example. Provide one JSON array of real token IDs per request window. The benchmark uses the listed prefix lengths from each window, a batch size of one, and an empty KV cache.

```sh
python -m benchmarks.run --checkpoint /path/to/Qwen2.5-0.5B-Instruct \
  --tokens-json /path/to/window-a.json --tokens-json /path/to/window-b.json \
  --lengths 128 512 2048 --repeats 9 --fresh-repeats 3 --output results.json
```

The six comparison arms are Native BF16, Low-Rank Corrected BF16, Perturb-and-Recompute FP32, PCR, and the latter two numerical baselines with the same output commitment workflow. The three committed arms return their receipts before the wall timer stops. The arithmetic targets are described in the [baseline guide](../baselines/README.md).

The prepared-factor timing arms retain factors for their own fixed request and per-layer activations. In the fresh-factor scope, the forward callback regenerates the factors on each timed invocation of the same request. In the layer-0 prefill scope, later layers run native BF16. The all-layer scope applies each arm to every layer. Verification replays the corresponding arithmetic in a separate forward, copies the retained QKV outputs to CPU, and checks each receipt using the CPU reference. Its measurements sit outside producer timing.

The default resource pass runs on the first input window. It reports sampled board power/energy and memory if NVML exposes them, Torch allocator high-water marks, and CuPy pool observations. Per-arm attributed storage and static arithmetic counts are separate from those process-wide observations. Sustained rates describe a single closed-loop caller on one GPU.

To run resource collection in a separate process, leave the timing pass's `--resource-lengths` list empty, run a one-window pass with `--resources-only` and matching `--lengths`/`--resource-lengths`, and then merge the two JSONs.

Install Matplotlib if you want to export CSVs and figures together.

```sh
python -m benchmarks.merge timings.json resources.json results.json
python -m benchmarks.report --input results.json --output comparison.md
python -m pip install matplotlib
python -m benchmarks.export results.json /path/to/tables-and-figure
```

Optional CUDA activity profiling and Nsight diagnostics run separately from the benchmark timer.

New comparison JSON uses schema `pcr-comparison-v2` and descriptive method IDs.
The report, export and merge commands also read historical version-1 JSON without
changing its measured files. `native_receipt_matches` counts receipts equal to
the native result; it is distinct from the wrong-task and tampered-root controls.
