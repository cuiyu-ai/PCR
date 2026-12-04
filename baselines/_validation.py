"""Input validation; importing this module does not initialize CUDA."""


def operands(x, weight, bias):
    import torch

    if not all(isinstance(t, torch.Tensor) for t in (x, weight, bias)):
        raise TypeError("activation, weight and bias must be Torch tensors")
    if x.ndim not in (2, 3) or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("expected activation [m,k] or [B,L,k], weight [n,k], bias [n]")
    if any(t.dtype != torch.bfloat16 for t in (x, weight, bias)):
        raise TypeError("these baselines require BF16 activation, weight and bias")
    if not x.is_cuda or any(t.device != x.device for t in (weight, bias)):
        raise ValueError("all operands must belong to one CUDA device")
    k, n = x.shape[-1], weight.shape[0]
    if k < 1:
        raise ValueError("empty projection dimensions")
    m = x.numel() // k
    if min(m, k, n) < 1 or weight.shape[1] != k or bias.shape[0] != n:
        raise ValueError("incompatible or empty projection shapes")
    return int(m), int(k), int(n)


def factor_values(factors, x, shape):
    from collections.abc import Mapping

    import torch

    if factors is None:
        raise ValueError("supply prepared factors explicitly; preparation is not part of __call__")
    values = tuple(factors[key] for key in ("u", "v", "p", "r")) if isinstance(
        factors, Mapping
    ) else tuple(factors)
    if len(values) != 4:
        raise ValueError("factors must contain (u, v, p, r)")
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 or t.dtype != torch.float32
           or t.device != x.device or not t.is_contiguous() for t in values):
        raise ValueError("factors must be contiguous FP32 Torch tensors on the operand device")
    m, k, n = shape
    rank = int(values[0].shape[1])
    if rank < 1 or tuple(tuple(t.shape) for t in values) != (
        (m, rank), (rank, k), (k, rank), (rank, n)
    ):
        raise ValueError("incompatible factor shapes")
    return values
