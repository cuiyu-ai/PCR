"""CPU preparation of deterministic low-rank factors."""

import math

import numpy as np

from ._factor_math import array_digest, make_factors
from ._validation import operands


def prepare_factors(x, weight, bias, *, rank=None, alpha=0.01,
                    model_id="Qwen2.5-0.5B-live-BF16", seed_id=0,
                    seed_material=None, return_metadata=False):
    """Generate input-bound low-rank factors using SHAKE.

    This performs GPU-to-CPU transfers, CPU digests/RMS/SHAKE and transfers
    factors back to CUDA. Prepared-core benchmarks call it before timing.
    model_id contributes a label to the default seed dictionary. Supplying
    seed_material replaces that dictionary.
    """
    import torch

    m, k, n = operands(x, weight, bias)
    rank = min(4, m) if rank is None else rank
    if type(rank) is not int or rank < 1:
        raise ValueError("rank must be a positive integer")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    xf = x.reshape(-1, x.size(-1)).float().contiguous().cpu().numpy()
    wf = weight.T.float().contiguous().cpu().numpy()
    bf = bias.float().contiguous().cpu().numpy()
    xrms = float(np.sqrt(np.mean(np.square(xf, dtype=np.float64))))
    wrms = float(np.sqrt(np.mean(np.square(wf, dtype=np.float64))))
    if not all(math.isfinite(v) for v in (xrms, wrms)) or not np.isfinite(bf).all():
        raise ValueError("factor preparation requires finite operands")
    seed = dict(domain="certified-recovery-v1", model=model_id, shape=[m, k, n],
                rank=rank, alpha=alpha, encoded_format="fp32", seed_id=seed_id,
                input_digest=array_digest(xf), weights_digest=array_digest(wf),
                bias_digest=array_digest(bf)) if seed_material is None else seed_material
    arrays = make_factors((m, k, n), rank, alpha, xrms, wrms, seed)
    values = tuple(torch.from_numpy(a).to(x.device) for a in arrays)
    if return_metadata:
        return values, {"seed_material": seed, "rank": rank, "alpha": alpha,
                        "activation_rms_fp64": xrms, "weight_rms_fp64": wrms,
                        "factor_sha256": [array_digest(a) for a in arrays],
                        "sampler": "public-demo-SHAKE-v1-not-a-hardness-assumption"}
    return values
