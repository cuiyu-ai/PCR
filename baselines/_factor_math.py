"""Canonical array digests and deterministic factor sampling."""
import hashlib
import json
import math

import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def array_digest(value):
    value=np.ascontiguousarray(value)
    h=hashlib.sha256(b"qkv-array-v1\0")
    h.update(canonical({"shape":list(value.shape),"dtype":value.dtype.str}))
    h.update(value.tobytes(order="C"))
    return h.hexdigest()


def make_factors(shape, rank, alpha, x_rms, w_rms, seed_material):
    """Generate SHAKE-derived factors for the requested shape and scale."""
    m,k,n=shape
    sizes=[m*rank,rank*k,k*rank,rank*n]
    seed=hashlib.sha256(b"qkv-noise-demo-v1\0"+canonical(seed_material)).digest()
    raw=hashlib.shake_256(seed).digest(4*sum(sizes))
    vals=np.frombuffer(raw,dtype="<u4").astype(np.float64)
    vals=((vals+.5)/(2.0**32)*2.0-1.0)*math.sqrt(3.0)
    shapes=[(m,rank),(rank,k),(k,rank),(rank,n)]
    factors=[]
    start=0
    for size,dims in zip(sizes,shapes):
        factors.append(vals[start:start+size].astype(np.float32).reshape(dims).copy())
        start+=size
    factors[0]*=np.float32(alpha*x_rms/math.sqrt(rank))
    factors[2]*=np.float32(alpha*w_rms/math.sqrt(rank))
    return factors
