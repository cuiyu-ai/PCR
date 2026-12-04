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

The comparison runner, report, export, and merge commands use the
`pcr-comparison-v2` schema and descriptive method IDs. The
`native_receipt_matches` field counts receipts equal to the native result.

## Matched QKV snapshot benchmark

Build the optional CPU Merkle worker against OpenSSL 3. For example, on Linux:

```sh
c++ -O3 -std=c++17 -shared -fPIC benchmarks/cpu_merkle.cpp -lcrypto -o libpcr_cpu_merkle.so
python -m benchmarks.reuse_ablation --checkpoint /path/to/Qwen2.5-0.5B-Instruct \
  --tokens-json /path/to/window-a.json --tokens-json /path/to/window-b.json \
  --cpu-merkle-lib ./libpcr_cpu_merkle.so --output qkv-snapshot.json
```

On Windows, supply the built DLL and use `--openssl-dll-dir` if its dependencies are outside the default search path. The standard-library CPU reference is available when `--cpu-merkle-lib` is omitted. The GPU snapshot control copies to preallocated storage on the same side stream used by the GPU hash worker. The host control uses asynchronous pinned copies and one CPU worker. Both construct the same per-layer commitment as PCR. The independent Python reference checks all receipts before timing.

## Read-only linear probe benchmark

Prepare a fixed subset of [Stanford SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) with `pyarrow` and `tokenizers` available for data preparation:

```sh
python -m benchmarks.fetch_probe_fixture --output-dir /path/to/sst2-fixture
python -m benchmarks.prepare_probe_data --fixture-dir /path/to/sst2-fixture \
  --tokenizer /path/to/Qwen2.5-0.5B-Instruct/tokenizer.json --output sst2-tokenized.json
```

The external components use the pinned [DMI revision](https://github.com/ProjectDMX/DMI/tree/86e937b549315f473be500683eb15a88818d4abc) and [xMIx LinearProbe source](https://github.com/mishaster/xMIx/blob/a1292229e413e71affc6fb45da4886680b118624/vllm/activations_extractor/read_activations.py). Supply a DMI checkout or source directory of that revision and the pinned xMIx source file:

```sh
python -m benchmarks.probe_ablation --checkpoint /path/to/Qwen2.5-0.5B-Instruct \
  --dataset sst2-tokenized.json --tokens-json /path/to/window-a.json \
  --tokens-json /path/to/window-b.json --dmi-source /path/to/DMI \
  --xmix-source /path/to/read_activations.py --output linear-probe.json
```

The runner uses one fixed pre-residual post-MLP activation and one learned head. The DMI adapter uses the pinned fused head arithmetic with direct dense score storage. The xMIx adapter executes the pinned `LinearProbe` class with an explicit BF16-to-FP32 conversion. Both run inside the same Qwen benchmark driver. Held-out classification uses the final prompt position. The timing harness scores every position and waits for the entire GPU score vector, logits, and KV cache.
