"""Local ordered-FMA kernels compiled by NVRTC in memory."""

import hashlib
import os
from pathlib import Path

import numpy as np


class OrderedKernels:
    NAMES = ("opt_gemm", "opt_encode_flat", "opt_reference", "gemm32")

    def __init__(self, device=0):
        import cupy as cp
        from cupy.cuda.compiler import compile_using_nvrtc

        self.cp = cp
        self.device = int(device)
        source_path = Path(__file__).parent / "cuda" / "ordered_core.cu"
        self.source = source_path.read_text(encoding="utf-8")
        self.source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        options = ["--std=c++14", "--ftz=false", "--fmad=false"]
        toolkit = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if toolkit:
            options.append("-I" + str(Path(toolkit) / "include"))
        self.options = tuple(options)
        with cp.cuda.Device(self.device):
            props = cp.cuda.runtime.getDeviceProperties(self.device)
            self.arch = str(props["major"]) + str(props["minor"])
            blob, _ = compile_using_nvrtc(self.source, options=self.options,
                                         arch=self.arch, cache_in_memory=True)
            self.binary_sha256 = hashlib.sha256(blob).hexdigest()
            self.module = cp.cuda.function.Module()
            self.module.load(blob)
            self.fn = {name: self.module.get_function(name) for name in self.NAMES}

    def flat(self, name, count, args):
        self.fn[name](((int(count) + 255) // 256,), (256,), args)

    def fast_tile(self, name, m, n, args):
        self.fn[name](((int(n) + 63) // 64, (int(m) + 31) // 32), (32, 4), args)

    def gemm(self, a, w, out):
        m, k = a.shape
        n = w.shape[1]
        self.fn["gemm32"](((int(n) + 15) // 16, (int(m) + 15) // 16), (16, 16),
                          (a, w, out, np.int32(m), np.int32(k), np.int32(n)))

    def fast_gemm(self, a, w, out):
        m, k = a.shape
        n = w.shape[1]
        if min(m, n) < 16:
            self.gemm(a, w, out)
        else:
            self.fast_tile("opt_gemm", m, n,
                           (a, w, out, np.int32(m), np.int32(k), np.int32(n)))

    def metadata(self):
        return {"source_sha256": self.source_sha256,
                "compiled_binary_sha256": self.binary_sha256,
                "compile_options": list(self.options), "architecture": self.arch}
