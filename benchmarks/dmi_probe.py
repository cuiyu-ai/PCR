"""Pinned DMI head-arithmetic component for a matched linear-probe benchmark.

This is not the DMI runtime, HookPoint, Ring2 transport, or serving integration.
The externally supplied Apache-2.0 source is checked before extraction. The
producer_fused head arithmetic and load/reduction helpers are included verbatim
at runtime. The wrapper selects all dense rows, enables only HEAD_SINGLE slots,
and writes FP32 scores to a contiguous output instead of a publishing ring.

No source download, CUDA initialization, or compilation happens on import.
The returned scores are pre-sigmoid: a full logistic probe must also pay for its
sigmoid. Output storage is borrowed and overwritten by the next call.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Any

SOURCE_COMMIT = "86e937b549315f473be500683eb15a88818d4abc"
SOURCE_RELATIVE_PATH = "native/csrc/ring/producer.cu"
SOURCE_SHA256 = "6e9dde8e58f5153eadd89fa6273798e2b03954bc1e4f8300df3a309629fdb2df"
HEADER_RELATIVE_PATH = "native/csrc/ring/producer.cuh"
HEADER_SHA256 = "439525423076000a2593c5981f6d9fc71002fb3122b28f22f861019b0c770eb1"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
SOURCE_URL = f"https://raw.githubusercontent.com/ProjectDMX/DMI/{SOURCE_COMMIT}"


class ComponentUnavailable(RuntimeError):
    """The exact external component cannot be prepared in this environment."""


def _checked(path: Path, expected: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ComponentUnavailable(f"supply the pinned DMI source file: {path}") from error
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"DMI source SHA-256 mismatch for {path.name}: {actual}")
    return data


def _function(text: str, marker: str) -> str:
    """Extract one balanced function from the SHA-pinned, trusted source."""
    if text.count(marker) != 1:
        raise ValueError(f"expected exactly one DMI source marker: {marker}")
    start = text.index(marker)
    left = text.index("{", start)
    depth = 0
    for end in range(left, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start:end + 1]
    raise ValueError("unbalanced pinned DMI function")


def _block(text: str, start_marker: str, end_marker: str) -> str:
    if text.count(start_marker) != 1 or text.count(end_marker) != 1:
        raise ValueError("pinned DMI component boundaries differ")
    start, end = text.index(start_marker), text.index(end_marker)
    if start >= end:
        raise ValueError("invalid pinned DMI component range")
    return text[start:end]


def build_source(source_dir: str | Path) -> tuple[str, dict[str, Any]]:
    """Build the dense single-node wrapper without importing Torch or CuPy.

    ``source_dir`` is a DMI checkout root containing the original LICENSE,
    producer.cu and producer.cuh from SOURCE_COMMIT. Whole-file hashes fail
    closed; extraction never executes Python from that checkout.
    """
    root = Path(source_dir).resolve()
    data = _checked(root / SOURCE_RELATIVE_PATH, SOURCE_SHA256)
    header = _checked(root / HEADER_RELATIVE_PATH, HEADER_SHA256).decode("utf-8")
    _checked(root / "LICENSE", LICENSE_SHA256)
    text = data.decode("utf-8")
    constants = {"PRODUCER_BLOCK_DIM": 256, "PRODUCER_MAX_BLOCKS": 264,
                 "HEAD_MAX_SLOTS": 16, "HEAD_MAX_ACC": 16,
                 "HEAD_RT": 4, "HEAD_ST": 4, "HEAD_HDR_WORDS": 64,
                 "HEAD_BIAS_WORD": 32}
    for name, value in constants.items():
        if not re.search(rf"\b{name}\s*=\s*{value}\s*;", header):
            raise ValueError(f"pinned DMI launch constant differs: {name}")
    helpers = [
        _function(text, "__device__ inline void head_load8(const __nv_bfloat16*"),
        _function(text, "__device__ inline void head_load8(const float*"),
        _function(text, "__device__ inline float head_elem(const __nv_bfloat16*"),
        _function(text, "__device__ inline float head_elem(const float*"),
        _function(text, "__device__ inline uint64_t table_src_row("),
        _function(text, "__device__ inline void store_f32_with_wrap("),
    ]
    fused = _function(text, "__global__ void producer_fused_kernel(")
    header_load = _block(fused, "    const uint32_t hdr_t0 =", "    const uint32_t gn =")
    compact = _block(fused, "    if (h_on && threadIdx.x == 0)", "    const uint64_t g_rows")
    math = _block(fused, "    // ---- head part ----", "    if (!join_last_block(P))")
    preamble = """
#include <cuda_bf16.h>
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uintptr_t;
struct RingState { uint8_t* payload_buf; };
struct TwoSpan { uint64_t off1, len1, off2, len2; };
struct HeadNodeHeader { int32_t mode[16]; int32_t acc[16]; };
enum HeadMode { HEAD_FREE=0, HEAD_SINGLE=1, HEAD_FIRST=2, HEAD_MID=3, HEAD_LAST=4 };
"""
    declarations = "\n".join(f"static constexpr uint32_t {name} = {v};"
                              for name, v in constants.items())
    begin = """
template<typename T, typename W> __device__ void dmi_dense_body(
    const T* src, const int32_t* node, float* output,
    uint64_t h_rows, uint32_t hidden, uint32_t K) {
    const bool h_on = true;
    const uint32_t NW = blockDim.x >> 5;
    const uint32_t P = gridDim.x;
    const uint32_t hn = 1;
    const uint64_t fill = h_rows * K;
    const RingState ring = {reinterpret_cast<uint8_t*>(output)};
    const TwoSpan hsp = {0, fill * sizeof(float), 0, 0};
    float* acc = nullptr;
    const uint64_t acc_rows = 0;
    __shared__ int64_t h_src[1], h_pre[2];
    __shared__ int32_t s_list[HEAD_MAX_SLOTS];
    __shared__ int32_t s_mode[HEAD_MAX_SLOTS];
    __shared__ int32_t s_acc[HEAD_MAX_SLOTS];
    __shared__ float s_bias[HEAD_MAX_SLOTS];
    __shared__ uint32_t s_nact;
    if (threadIdx.x == 0) { h_src[0] = 0; h_pre[0] = 0; h_pre[1] = h_rows; }
"""
    after_header = """
    __syncthreads(); // Corresponds to the original row-table load barrier.
"""
    before_math = """
    const uint32_t nact = s_nact;
    const uint64_t n_sg = (nact + HEAD_ST - 1) / HEAD_ST;
    const uint64_t h_items = ((h_rows + HEAD_RT - 1) / HEAD_RT) * n_sg;
"""
    wrappers = """
}
extern "C" __global__ void dmi_dense_bf16(
    const uint8_t* src, const int32_t* node, float* output,
    uint64_t rows, uint32_t hidden, uint32_t slots) {
    dmi_dense_body<__nv_bfloat16, float>(
        reinterpret_cast<const __nv_bfloat16*>(src), node, output, rows, hidden, slots);
}
extern "C" __global__ void dmi_dense_fp32(
    const uint8_t* src, const int32_t* node, float* output,
    uint64_t rows, uint32_t hidden, uint32_t slots) {
    dmi_dense_body<float, float>(
        reinterpret_cast<const float*>(src), node, output, rows, hidden, slots);
}
"""
    source = "\n".join([preamble, declarations, *helpers, begin, header_load,
                         after_header, compact, before_math, math, wrappers])
    pieces = {"head_metadata": header_load, "active_slot_compaction": compact,
              "head_math_and_store": math,
              **{f"helper_{i}": value for i, value in enumerate(helpers)}}
    metadata = {
        "scope": "DMI extracted dense HEAD_SINGLE CUDA component; not full DMI",
        "source_commit": SOURCE_COMMIT, "source_relative_path": SOURCE_RELATIVE_PATH,
        "source_url": f"{SOURCE_URL}/{SOURCE_RELATIVE_PATH}",
        "source_sha256": SOURCE_SHA256, "header_sha256": HEADER_SHA256,
        "license": "Apache-2.0; external source license retained separately",
        "license_sha256": LICENSE_SHA256,
        "component_sha256": {name: hashlib.sha256(value.encode()).hexdigest()
                             for name, value in pieces.items()},
        "compiled_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "constants": constants,
        "verbatim_extracted_pieces": list(pieces),
        "adaptations": [
            "Dense identity row table; all rows processed, no filtering or dropping.",
            "All configured slots use HEAD_SINGLE with FP32 weights/bias.",
            "Nonwrapping contiguous FP32 score storage replaces payload-ring addressing.",
            "No raw activation capture, row-copy producer, toggling, arrival atomics, task publication, or host drain.",
            "Launch only participating head CTAs, capped at the original 264-block cap.",
        ],
        "score_stage": "pre_sigmoid", "result_shape": "[number_of_tokens, classes]",
        "output_lifetime": "borrowed; overwritten by next call",
        "graph_capture": "not validated by this adapter",
    }
    return source, metadata


class PreparedProbe:
    """Single-stream component with owned parameters and borrowed score storage."""

    def __init__(self, torch_module, cupy_module, module, functions, arena, output,
                 device, hidden_size, slots, metadata):
        self._torch, self._cp = torch_module, cupy_module
        self._module, self._functions = module, functions
        self._arena, self._output = arena, output
        self.device, self.hidden_size, self.n_classes = device, hidden_size, slots
        self.max_rows = output.shape[0]
        self.metadata = metadata
        self._lock = threading.RLock()
        self._stream = None
        self._ready = torch_module.cuda.Event()
        self._ready.record(torch_module.cuda.current_stream(device))

    @property
    def scratch_bytes(self) -> int:
        """Reusable score buffer; excludes parameter arena and allocator reserve."""
        return self._output.numel() * self._output.element_size()

    @property
    def parameter_bytes(self) -> int:
        return self._arena.numel() * self._arena.element_size()

    def __call__(self, tensor):
        torch = self._torch
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("activation must be a torch.Tensor")
        if tensor.device != self.device or tensor.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("activation must be BF16 or FP32 on the prepared CUDA device")
        if tensor.ndim < 1 or tensor.shape[-1] != self.hidden_size or not tensor.is_contiguous():
            raise ValueError("activation must be contiguous (..., hidden_size)")
        rows = tensor.numel() // self.hidden_size
        if rows > self.max_rows:
            raise ValueError("activation exceeds the prepared row capacity")
        with self._lock, torch.cuda.device(self.device), self._cp.cuda.Device(self.device.index):
            stream = torch.cuda.current_stream(self.device)
            handle = int(stream.cuda_stream)
            if self._stream is not None and self._stream != handle:
                raise RuntimeError("use one prepared DMI component per CUDA stream")
            if self._stream is None:
                stream.wait_event(self._ready)
                self._stream = handle
            result = self._output[:rows]
            if not rows:
                return result
            with self._cp.cuda.ExternalStream(handle):
                # CuPy need not support BF16 as a dtype: this is a byte alias.
                src = self._cp.from_dlpack(tensor.view(torch.uint8))
                arena = self._cp.from_dlpack(self._arena)
                dst = self._cp.from_dlpack(result)
                slots = self.n_classes
                blocks = min(((rows + 3) // 4) * ((slots + 3) // 4), 264)
                name = "dmi_dense_bf16" if tensor.dtype == torch.bfloat16 else "dmi_dense_fp32"
                import numpy as np

                self._functions[name]((blocks,), (256,),
                                      (src, arena, dst, np.uint64(rows),
                                       np.uint32(self.hidden_size), np.uint32(slots)))
            tensor.record_stream(stream)
            return result


def prepare(weight, bias, device, max_rows: int, *, source_dir: str | Path):
    """Prepare the exact-source component, with no implicit Torch fallback.

    FP32 weights are ``[classes, hidden]`` or ``[hidden]``; bias is ``[classes]``
    or scalar for one class. There are 1..16 classes. Parameters are copied at
    setup. CUDA/NVRTC preparation may fail explicitly on unsupported machines;
    a separate fallback must be labeled as a different numerical implementation.
    """
    source, metadata = build_source(source_dir)
    import torch

    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise TypeError("weight and bias must be Torch tensors")
    if weight.dtype != torch.float32 or bias.dtype != torch.float32:
        raise TypeError("the matched DMI component uses FP32 weights and bias")
    if weight.ndim not in (1, 2) or any(size < 1 for size in weight.shape):
        raise ValueError("weight must be nonempty [hidden] or [classes, hidden]")
    slots = 1 if weight.ndim == 1 else weight.shape[0]
    hidden = weight.shape[-1]
    if not 1 <= slots <= 16 or hidden > 2**31 - 1:
        raise ValueError("DMI supports 1..16 slots and an int32-sized hidden dimension")
    if bias.shape != (slots,) and not (slots == 1 and bias.ndim == 0):
        raise ValueError("bias shape must match the number of classes")
    target = torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("this CUDA component requires an explicit device such as cuda:0")
    try:
        import cupy as cp
        from cupy.cuda.compiler import compile_using_nvrtc
    except ImportError as error:
        raise ComponentUnavailable("the DMI component requires CuPy and NVRTC") from error
    options = ["--std=c++14", "--ftz=false", "--fmad=false"]
    toolkit = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if toolkit:
        options.append("-I" + str(Path(toolkit) / "include"))
    with torch.inference_mode(), torch.cuda.device(target), cp.cuda.Device(target.index):
        properties = cp.cuda.runtime.getDeviceProperties(target.index)
        arch = str(properties["major"]) + str(properties["minor"])
        try:
            binary, _ = compile_using_nvrtc(source, options=tuple(options), arch=arch,
                                          cache_in_memory=True)
            module = cp.cuda.function.Module()
            module.load(binary)
            functions = {name: module.get_function(name)
                         for name in ("dmi_dense_bf16", "dmi_dense_fp32")}
        except Exception as error:
            raise ComponentUnavailable("DMI extracted component failed CUDA preparation") from error
        arena = torch.zeros(64 + slots * hidden, dtype=torch.int32, device=target)
        arena[:slots] = 1  # HEAD_SINGLE. Other modes remain HEAD_FREE.
        arena.view(torch.float32)[32:32 + slots].copy_(bias.detach().reshape(slots))
        arena.view(torch.float32)[64:].copy_(weight.detach().reshape(-1))
        output = torch.empty((max_rows, slots), dtype=torch.float32, device=target)
        metadata.update({"compile_options": options, "architecture": arch,
                         "compiled_binary_sha256": hashlib.sha256(binary).hexdigest(),
                         "weight_dtype": "torch.float32", "bias_dtype": "torch.float32",
                         "input_dtype": "torch.bfloat16 or torch.float32",
                         "source_dir": str(Path(source_dir).resolve())})
        return PreparedProbe(torch, cp, module, functions, arena, output,
                             target, hidden, slots, metadata)
