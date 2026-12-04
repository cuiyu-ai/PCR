"""Perturb-and-Recompute FP32 projection using an independent clean product."""

from types import SimpleNamespace

from ._ordered_recompute import OrderedRecompute
from ._validation import factor_values, operands
from .kernels import OrderedKernels


class PerturbRecomputeFP32:
    """Noisy FP32 projection, then independent specified clean FP32 projection.

    The returned BF16 tensor equals this class's reference(), not necessarily
    native Torch BF16 linear. A single instance uses one CUDA device/stream.
    Constructing it does not compile or initialize CUDA; first use does.
    """

    def __init__(self):
        self.kernels = None
        self.low_level = None

    def _ensure(self, device):
        import cupy as cp

        if self.kernels is None:
            self.kernels = OrderedKernels(device)
            self.low_level = OrderedRecompute(SimpleNamespace(xp=cp), self.kernels)
        elif self.kernels.device != device:
            raise ValueError("PerturbRecomputeFP32 is device-bound; use another instance")

    def _run(self, x, weight, bias, factors, reference):
        import cupy as cp
        import torch

        shape = operands(x, weight, bias)
        values = () if reference else factor_values(factors, x, shape)
        self._ensure(int(x.device.index))
        xf = x.reshape(-1, x.size(-1)).float().contiguous()
        wf, bf = weight.T.float().contiguous(), bias.float().contiguous()
        with cp.cuda.Device(x.device.index), cp.cuda.ExternalStream(
            torch.cuda.current_stream(x.device).cuda_stream
        ):
            converted = tuple(cp.from_dlpack(value) for value in (xf, wf, bf, *values))
            if reference:
                bits = self.low_level.reference(*converted)
            else:
                bits = self.low_level.run(*converted[:3], converted[3:])
            output = torch.from_dlpack(bits.astype(cp.int16))
        return output.view(torch.bfloat16).reshape(*x.shape[:-1], weight.size(0))

    def __call__(self, x, weight, bias, factors):
        return self._run(x, weight, bias, factors, False)

    def reference(self, x, weight, bias):
        return self._run(x, weight, bias, None, True)

    def close(self):
        if self.low_level is not None:
            self.low_level.release()
