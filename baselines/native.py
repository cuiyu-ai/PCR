"""Unmodified Torch BF16 linear projection."""

from ._validation import operands


class NativeBF16:
    def __call__(self, x, weight, bias, factors=None):
        from torch.nn import functional as F

        operands(x, weight, bias)
        return F.linear(x, weight, bias)

    @staticmethod
    def close():
        pass
