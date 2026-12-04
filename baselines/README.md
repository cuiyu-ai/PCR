# Numerical baselines

Compare three projection methods on the same BF16 activation, packed Q/K/V weight and bias. These tools run from the PCR source tree with local fixtures.

| Method | Python class | Computation and numerical target |
|---|---|---|
| Native BF16 | `NativeBF16` | Native `torch.nn.functional.linear`. Exact behavior depends on the deployed library and hardware. |
| Low-Rank Corrected BF16 | `LowRankCorrectedBF16` | Low-rank encoding, BF16 conversion of both operands, a BF16 cuBLAS main product with FP32 output, two FP32 correction steps, then bias and BF16 conversion. Encoding roundoff can produce differences from Native BF16. |
| Perturb-and-Recompute FP32 | `PerturbRecomputeFP32` | FP32 low-rank encoding and a perturbed product, followed by an independent clean product. The clean reference uses an increasing-k FP32 FMA chain, separate RN bias addition and BF16 RNE conversion. |

Rounding in the encoded BF16 operands can leave a residual after algebraic correction. Perturb-and-Recompute FP32 delivers its own ordered clean reference. Use Native BF16 as the bitwise reference for native Torch BF16 execution.

## Run a comparison

Requires Python >=3.10, NumPy, a BF16-capable CUDA GPU, Torch, CuPy and usable NVRTC/CUDA headers. Install PCR's CUDA optional dependencies first. On Windows, `CUDA_PATH` usually points to the CUDA Toolkit. Linux can use `CUDA_HOME`. CUDA source is compiled in memory, including when the source path contains non-ASCII characters.

Run these commands from the PCR directory.

```sh
python -m unittest discover -s baselines/tests -v
python -m baselines.cli --help
python -m baselines.cli --fixture qkv.npz --output baseline_results.json --device cuda:0 --repeats 25
```

The CLI runs all three methods by default. Use `--arms` to select methods.

```sh
python -m baselines.cli --fixture qkv.npz --output selected_results.json \
  --arms native low_rank_corrected_bf16 perturb_recompute_fp32
```

An existing output requires `--overwrite`. `--rank`, `--alpha` and `--factor-seed` control the public demonstration factors. Defaults are rank `min(4,m)` and alpha 0.01. The `--model-id` seed label defaults to `Qwen2.5-0.5B-live-BF16`. Changing the label changes the factors.

## Fixture format

Supply these C-contiguous arrays in an NPZ. Each little-endian `uint16` is the bit representation of a BF16 word.

| Key | Shape |
|---|---|
| `activation` | `[m,k]` or `[B,L,k]` |
| `weight` | `[n,k]`, using the Torch linear layout |
| `bias` | `[n]` |

Loading uses `allow_pickle=False`. Extra arrays are ignored. The caller fixes the packed Q/K/V order. Each method computes the complete output matrix.

## Python API

```python
import torch
from baselines import (
    LowRankCorrectedBF16,
    NativeBF16,
    PerturbRecomputeFP32,
    prepare_factors,
)

# x: BF16 CUDA [B,L,k], w: BF16 CUDA [n,k], b: BF16 CUDA [n]
with torch.inference_mode():
    factors = prepare_factors(x, w, b)
    native = NativeBF16()
    corrected = LowRankCorrectedBF16()
    recompute = PerturbRecomputeFP32()
    y_native = native(x, w, b)
    y_corrected = corrected(x, w, b, factors)
    y_recomputed = recompute(x, w, b, factors)
    y_ordered_reference = recompute.reference(x, w, b)
    corrected.close()
    recompute.close()
```

Factor preparation performs GPU-to-CPU transfers, CPU RMS/digests/SHAKE and transfers back to CUDA. Factors are contiguous FP32 CUDA tensors `U[m,r], V[r,k], P[k,r], R[r,n]`. A dictionary with keys `u/v/p/r` is also accepted. The factors are public benchmark inputs derived from the seed and operand digests.

The CLI disables TF32 and BF16 reduced-precision reduction. Baseline classes inherit the caller's global precision settings.

## Numerical and measurement notes

Low-Rank Corrected BF16 uses cuBLAS `gemmEx` with BF16 inputs, `CUBLAS_COMPUTE_32F` and FP32 output. The correction applies `result.addmm_(X @ P, R, alpha=-1)` and `result.addmm_(U, V @ encoded_weight.float(), alpha=-1)`, followed by FP32 bias addition and BF16 conversion. Replacing the intermediate main product with a BF16-returning matmul changes the computation.

Perturb-and-Recompute FP32 stores the two low-rank perturbations, encoded operands and perturbed product, then computes an independent clean projection. Its nominal matrix multiply-add count is `2*m*k*n + r*(m*k + k*n)`. The retained workspace is `4*(2*m*k + 2*k*n + m*n)` bytes, excluding inputs, factors, new output words and returned BF16 storage. These counts describe arithmetic and buffer capacity.

A recomputation workspace is bound to one CUDA device and stream. Use separate instances for concurrent streams. Keep operands and factors immutable until queued CUDA uses complete. Returned results own separate storage. First use and shape changes allocate new workspace. The CLI starts timing after it warms up the selected methods.

The CLI saves randomized, interleaved synchronized host-wall timings, all samples, P10/P50/P90, numerical errors and environment settings. Each timed projection includes conversions, launches, output allocation and use of prepared workspace. The CLI reports factor preparation separately. It measures differences from Native BF16 and checks Perturb-and-Recompute FP32 against its ordered reference bit for bit.

The full-prefill benchmark supplies output commitments through PCR. See the [PCR documentation](../README.md). Low-Rank Corrected BF16 builds on the encoding and correction identity in [Proofs of Useful Work from Arbitrary Matrix Multiplication](https://arxiv.org/abs/2504.09971v4).
