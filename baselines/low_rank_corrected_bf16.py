"""Low-Rank Corrected BF16 projection with an FP32 algebraic correction."""

from threading import RLock

import numpy as np

from ._validation import factor_values, operands


class LowRankCorrectedBF16:
    """BF16 encoded main product followed by FP32 low-rank correction.

    Factors and operands must remain immutable until queued CUDA uses finish.
    A handle is lazily created and bound to one device; calls are serialized
    through a host lock. No CUDA work occurs on import or construction.
    """

    def __init__(self):
        self._lock = RLock()
        self._device = None
        self.handle = None
        self.blas = None
        self.alpha = np.array(1, dtype=np.float32)
        self.beta = np.array(0, dtype=np.float32)

    def __call__(self, x, weight, bias, factors):
        import cupy as cp
        import torch

        shape = operands(x, weight, bias)
        u, v, p, r = factor_values(factors, x, shape)
        device = int(x.device.index)
        with self._lock, torch.cuda.device(device), cp.cuda.Device(device):
            if self.handle is None:
                self.blas = cp.cuda.cublas
                self.handle = self.blas.create()
                self.blas.setMathMode(self.handle, self.blas.CUBLAS_DEFAULT_MATH)
                self._device = device
            elif self._device != device:
                raise ValueError("LowRankCorrectedBF16 is device-bound; use another instance or close it")
            xf = x.reshape(-1, x.size(-1)).float().contiguous()
            wf = weight.T.float().contiguous()
            a = torch.addmm(xf, u, v).to(torch.bfloat16)
            encoded_w = torch.addmm(wf, p, r).to(torch.bfloat16)
            m, k = a.shape
            n = encoded_w.size(1)
            result = torch.empty((m, n), dtype=torch.float32, device=x.device)
            blas = self.blas
            blas.setStream(self.handle, torch.cuda.current_stream(x.device).cuda_stream)
            # CUDA_R_16BF=14; CUDA_R_32F=0. Output is FP32, not a BF16 matmul result.
            blas.gemmEx(self.handle, blas.CUBLAS_OP_N, blas.CUBLAS_OP_N,
                        n, m, k, self.alpha.ctypes.data, encoded_w.data_ptr(), 14, n,
                        a.data_ptr(), 14, k, self.beta.ctypes.data, result.data_ptr(), 0, n,
                        blas.CUBLAS_COMPUTE_32F, blas.CUBLAS_GEMM_DEFAULT_TENSOR_OP)
            result.addmm_(xf @ p, r, alpha=-1)
            result.addmm_(u, v @ encoded_w.float(), alpha=-1)
            result.add_(bias.float())
            return result.to(torch.bfloat16).reshape(*x.shape[:-1], n)

    def close(self):
        import torch

        with self._lock:
            if self.handle is not None:
                torch.cuda.synchronize(self._device)
                self.blas.destroy(self.handle)
                self.handle = None
                self._device = None
