# PCR — Prefill Computation Reuse

PCR provides a mechanism for reusing native inference computation, enabling auxiliary tasks to directly consume intermediate results produced during inference, thereby avoiding redundant recomputation while preserving the numerical behavior of the primary inference path. PCR lets one native LLM prefill serve both inference and a read-only auxiliary task. The current implementation shares packed BF16 QKV between attention and a CUDA consumer, with output commitments as the case study.

## Architecture

![PCR architecture showing one packed QKV projection shared by native inference and a read-only commitment consumer](docs/pcr-architecture.png)

| Design goal | How PCR achieves it |
| --- | --- |
| **Reuse projection work** | The consumer borrows the packed QKV tensor before head splitting and RoPE. Attention and the consumer share the same device storage. For the 24-layer model, prefill still runs **24 native BF16 QKV projections** and adds **zero QKV matrix multiply-accumulates**. |
| **Preserve inference results** | Attention uses the original projection output. A CUDA event orders the consumer's reads after the projection, and PCR retains the buffer until those reads finish. Across six input cases, all layer receipts matched an independent native replay covering **148,635,648 BF16 QKV values**. The KV caches and last-token logits matched native prefill bit for bit. |
| **Limit auxiliary overhead** | Inference continues on its original CUDA stream while the commitment runs on a side stream. The default batches up to four equal-sized layer outputs per submission. Each layer has its own BLAKE2s Merkle tree, with the final levels fused in one CUDA thread block per tree. The GPU returns one **32-byte root per layer**. The host binds each root to its task metadata and collects the receipts at request completion. |

The commitment adds a hash pass and extends QKV buffer lifetimes. A verifier can check each receipt by independently replaying the prefill under the same numeric profile. A fresh-work guarantee requires a separate protocol.

## Benchmark results

**Qwen2.5-0.5B-Instruct · NVIDIA GeForce MX570 · batch size 1 · all 24 layers.** At 2,048 tokens, PCR finishes in **385.12 ms**, or **4.05%** above Native BF16. PCR takes **13.3%** less time than Low-Rank Corrected BF16 + commitment and **39.2%** less than Perturb-and-Recompute FP32 + commitment.

| Metric | 1. Native<br>BF16 | 2. Low-Rank<br>Corrected BF16 | 3. Perturb-and-<br>Recompute FP32 | **4. PCR** | 5. Low-Rank<br>Corrected BF16<br>+ commitment | 6. Perturb-and-<br>Recompute FP32<br>+ commitment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Producer latency · ms** |  |  |  |  |  |  |
| Full prefill · 128 tokens | 51.81 | 86.32 | 84.63 | **63.51** | 90.62 | 94.39 |
| Full prefill · 512 tokens | 101.73 | 129.70 | 163.74 | **112.80** | 134.50 | 161.91 |
| Full prefill · 2,048 tokens | 370.12 | 429.28 | 615.25 | **385.12** | 443.99 | 633.66 |
| Layer-0 QKV · 128 tokens | 0.21 | 1.03 | 1.69 | **0.88** | 1.70 | 2.18 |
| Layer-0 QKV · 512 tokens | 0.51 | 1.74 | 3.39 | **1.12** | 2.36 | 4.07 |
| Layer-0 QKV · 2,048 tokens | 0.93 | 3.69 | 10.25 | **2.38** | 5.13 | 11.90 |
| Full prefill, fresh factors · 128 tokens | 75.85 | 688.22 | 791.26 | **85.58** | 742.23 | 766.32 |
| Full prefill, fresh factors · 512 tokens | 112.56 | 933.04 | 1,015.68 | **105.91** | 902.14 | 989.50 |
| Full prefill, fresh factors · 2,048 tokens | 372.06 | 1,996.81 | 1,981.36 | **383.74** | 2,164.07 | 2,151.89 |
| **Sustained throughput · input tokens/s** |  |  |  |  |  |  |
| 128 tokens | 3,040 | 2,024 | 1,246 | **2,888** | 1,415 | 1,523 |
| 512 tokens | 5,226 | 3,467 | 3,084 | **4,120** | 3,892 | 3,028 |
| 2,048 tokens | 4,540 | 3,161 | 3,091 | **4,596** | 3,028 | 2,632 |
| **QKV work and GPU resources · 2,048 tokens** |  |  |  |  |  |  |
| Full-size QKV products | 24 | 24 | 48 | **24** | 24 | 48 |
| Matrix FMA terms · billion | 50.73 | 51.74 | 101.74 | **50.73** | 51.74 | 101.74 |
| Added matrix FMA terms · billion | 0.00 | 1.00 | 51.01 | **0.00** | 1.00 | 51.01 |
| Retained method storage · MiB | 0.00 | 1.83 | 32.70 | **3.38** | 5.20 | 36.08 |
| Torch peak allocation increase · MiB | 110.64 | 110.58 | 105.58 | **179.20** | 198.58 | 105.58 |
| GPU board energy · J/prefill | 7.78 | 9.59 | 12.71 | **7.56** | 10.40 | 14.22 |
| Receipt payload · bytes | 0 | 0 | 0 | **1,536** | 1,536 | 1,536 |
| **Numerics and verification · 2,048 tokens** |  |  |  |  |  |  |
| QKV BF16 word mismatch · % | 0.00 | 76.70 | 73.34 | **0.00** | 76.70 | 73.34 |
| KV cache BF16 word mismatch · % | 0.00 | 77.45 | 73.55 | **0.00** | 77.45 | 73.55 |
| Last-token logits BF16 word mismatch · % | 0.00 | 89.50 | 89.39 | **0.00** | 89.50 | 89.39 |
| Independent receipt verification · s | — | — | — | **4.82** | 5.31 | 6.01 |

![Benchmark overview with full-prefill latency at 128, 512, and 2,048 tokens, plus QKV arithmetic, sustained throughput, retained storage and GPU energy at 2,048 tokens](benchmarks/results/benchmark-overview.png)

Latency averages the medians of two input windows, with nine trials for prepared inputs and three for fresh factors. Fresh rows include factor generation for methods that use it. Producer timing includes receipt collection. Resource and throughput medians use three trials on the first window. FMA counts cover QKV arithmetic. Retained storage covers method-owned factors and scratch. The Torch peak measures runtime allocation growth above the shared warm state. Each layer's receipt payload contains a 32-byte Merkle root and a 32-byte task tag. Mismatch rates are relative to Native BF16, pool both windows, and include changes propagated across layers. Verification time is the mean total time for independent replay, output transfer, and CPU receipt checks across the two windows.

Low-Rank Corrected BF16 multiplies BF16-encoded operands and corrects the FP32 result. Perturb-and-Recompute FP32 runs two ordered FP32 products and returns the clean result in BF16.

### Matched QKV reuse ablation

Both matched configurations hash the same packed BF16 QKV bytes with the same side-stream schedule and four-layer batches. The duplicate-projection control runs a second BF16 projection on the producer stream for commitment. Both configurations feed the first projection to attention. B1 and B4 are hash submission batches of one and four layers, respectively.

| Metric | Native BF16 | Duplicate projection<br>side stream · B4 | **PCR reuse**<br>**side stream · B4** | Reuse<br>side stream · B1 | Reuse<br>same stream · B4 | Reuse<br>same stream · B1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full prefill · 128 tokens · ms | 47.58 | 55.18 | **56.19** | 73.68 | 62.01 | 71.22 |
| Full prefill · 512 tokens · ms | 105.45 | 140.42 | **131.54** | 168.69 | 127.74 | 153.32 |
| Full prefill · 2,048 tokens · ms | 369.25 | 399.55 | **383.87** | 389.57 | 386.23 | 393.41 |
| Packed QKV projections per prefill | 24 | 48 | **24** | 24 | 24 | 24 |
| Extra QKV multiply-accumulate terms · 2,048 tokens · billion | 0.00 | 50.73 | **0.00** | 0.00 | 0.00 | 0.00 |
| Peak Torch allocation increase · 2,048 tokens · MiB | 110.58 | 218.58 | **214.14** | 197.02 | 205.14 | 196.92 |

At 2,048 tokens, PCR saves **15.68 ms (3.92%)** versus the duplicate-projection control and adds **14.62 ms (3.96%)** over native prefill. It is faster than the duplicate-projection control in all 18 randomized trial blocks at this length. At 128 tokens, PCR is 1.01 ms slower than the matched control. On the side stream, batching four layers improves latency at all three lengths. The side-stream effect varies by input length.

The ablation uses the same checkpoint, GPU, and input batch size as the main benchmark. Latency is the mean of the two input-window medians, with nine randomized trials per window and completion at logits, KV cache, and receipt readiness. Across the five commitment configurations, all 720 receipts match the independent CPU reference, and the last-token logits and KV cache match native prefill bit for bit. The duplicate QKV tensors also match the original tensors bit for bit. Peak Torch allocation growth averages separate probes above a shared warmed state. [Raw trial data](benchmarks/results/qkv-reuse-ablation.json)

## Quick start

Use Python 3.10+, CUDA-enabled PyTorch, and a local BF16 Qwen2 checkpoint.

```sh
python -m pip install -e '.[cuda12]'
python -m examples.qwen_prefill \
  --checkpoint /path/to/Qwen2.5-0.5B-Instruct \
  --tokens 128 --verify-roots
```

## References

- Ilan Komargodski and Omri Weinstein (2025). arXiv:2504.09971v4. Source of the encoding and correction identity for the Low-Rank Corrected BF16 baseline. [Proofs of Useful Work from Arbitrary Matrix Multiplication](https://arxiv.org/abs/2504.09971v4)
- Youlong Ding (2026). arXiv:2610.25347v1. Related work on tunable noise in Pearl's matrix-multiplication proof of useful work. [On Pearl Blockchain's Proof of Useful Work: Systematization and Flexibility](https://arxiv.org/abs/2610.25347v1)
- Markku-Juhani O. Saarinen (ed.) and Jean-Philippe Aumasson (2015). RFC 7693. Specification used for BLAKE2s hashing. [The BLAKE2 Cryptographic Hash and Message Authentication Code (MAC)](https://www.rfc-editor.org/rfc/rfc7693)
- An Yang et al. (2024). arXiv:2412.15115v1. Technical report for the benchmark model family. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115v1)
- DeepSeek-AI (2026). GitHub repository. Design reference for stream dependencies and buffer lifetimes. [DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer)
- Guoxia Wang et al. (2025). International Conference on Learning Representations (ICLR). Related work on sparse attention masks. [FlashMask: Efficient and Rich Mask Extension of FlashAttention](https://proceedings.iclr.cc/paper_files/paper/2025/hash/44c624d8f4e802453ad12593b2aa8e38-Abstract-Conference.html)
- The FlashMask Authors (2026). GitHub repository. Implementation reference for deriving auxiliary outputs from existing attention intermediates. [FlashMask](https://github.com/PaddlePaddle/FlashMask)
