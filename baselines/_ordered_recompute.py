"""Ordered FP32 projections with a reusable single-stream workspace.

Inputs are C-contiguous FP32 CuPy arrays x[m,k], w[k,n], bias[n] and factors
(u[m,r], v[r,k], p[k,r], r[r,n]). run() encodes both operands, computes their
perturbed product and then computes an independent clean projection. Output
words are stored in uint32 arrays; BF16 words occupy the lower 16 bits.

The caller prepares factors and converts inputs before calling this module.
Use the same CuPy ExternalStream as the Torch producer, and keep inputs and
factors read-only until their queued uses complete. Concurrent streams need
separate instances.

One shape's E/F/A/B/Z workspace is retained at a time. Returned output words
have independent storage. Optional intermediate views alias the workspace and
remain valid until the next run or release. Import and construction perform
no CUDA work.
"""

from collections.abc import Mapping
from threading import RLock

import numpy as np


FORMATS = {'fp32': 0, 'fp16': 1, 'bf16': 2}


class OrderedRecompute:
    """Run ordered projections using compiled kernels and one workspace."""

    def __init__(self, backend, kernels):
        self.backend = backend
        self.cp = backend.xp
        self.kernels = kernels
        for name in ('opt_encode_flat', 'opt_gemm', 'opt_reference'):
            if name not in kernels.fn:
                raise ValueError(f'existing compiled kernels lack {name}')
        for name in ('flat', 'fast_gemm', 'fast_tile'):
            if not callable(getattr(kernels, name, None)):
                raise TypeError(f'existing kernel wrapper must provide {name}')
        self._workspace = None
        self._shape = None
        self._device_id = None
        self._stream = None
        self._stream_ptr = None
        self._lock = RLock()

    @staticmethod
    def _format(output_format):
        try:
            return FORMATS[output_format]
        except (KeyError, TypeError) as error:
            raise ValueError('output_format must be fp32, fp16 or bf16') from error

    @staticmethod
    def _float_array(value, name, ndim):
        if (getattr(value, 'dtype', None) != np.dtype(np.float32)
                or getattr(value, 'ndim', None) != ndim):
            raise TypeError(f'{name} must be a FP32 CUDA array with ndim={ndim}')
        if not value.flags.c_contiguous:
            raise ValueError(f'{name} must be C contiguous')
        device = getattr(value, 'device', None)
        if device is None or not hasattr(device, 'id'):
            raise TypeError(f'{name} must be a CUDA array, not a host array')
        return int(device.id)

    def _operands(self, x, w, bias):
        devices = [self._float_array(x, 'x', 2),
                   self._float_array(w, 'w', 2),
                   self._float_array(bias, 'bias', 1)]
        if len(set(devices)) != 1:
            raise ValueError('all operands must belong to one CUDA device')
        m, k = map(int, x.shape)
        wk, n = map(int, w.shape)
        if wk != k or tuple(bias.shape) != (n,):
            raise ValueError('incompatible x/w/bias shapes')
        if min(m, k, n) < 1 or max(m*k, k*n, m*n) >= 2**31:
            raise ValueError('shape exceeds the archived signed-int index scope')
        # The reference kernel uses 32-row tiles along grid.y.
        if (m + 31) // 32 > 65535:
            raise ValueError('shape exceeds the CUDA grid.y scope')
        return (m, k, n), devices[0]

    def _factors(self, factors, shape, device_id):
        if isinstance(factors, Mapping):
            values = tuple(factors[name] for name in ('u', 'v', 'p', 'r'))
        else:
            values = tuple(factors)
        if len(values) != 4:
            raise ValueError('supply exactly (u, v, p, r) factors')
        for name, value in zip(('u', 'v', 'p', 'r'), values):
            if self._float_array(value, name, 2) != device_id:
                raise ValueError('factors and operands must use the same device')
        m, k, n = shape
        rank = int(values[0].shape[1])
        expected = ((m, rank), (rank, k), (k, rank), (rank, n))
        if rank < 1 or any(tuple(a.shape) != s for a, s in zip(values, expected)):
            raise ValueError('incompatible low-rank factor shapes')
        if max(m*rank, k*rank, rank*n) >= 2**31:
            raise ValueError('factor shape exceeds the archived index scope')
        return values, rank

    def _bind_workspace_stream(self, device_id):
        stream = self.cp.cuda.get_current_stream()
        ptr = int(stream.ptr)
        if self._stream_ptr is None:
            self._stream = stream
            self._stream_ptr = ptr
            self._device_id = device_id
        elif self._stream_ptr != ptr or self._device_id != device_id:
            raise ValueError('workspace is single-stream/device; release it or use another instance')

    def _reserve(self, shape):
        if shape != self._shape:
            m, k, n = shape
            # Store perturbations separately from the encoded operands.
            replacement = dict(e=self.cp.empty((m, k), np.float32),
                               f=self.cp.empty((k, n), np.float32),
                               a=self.cp.empty((m, k), np.float32),
                               bb=self.cp.empty((k, n), np.float32),
                               z=self.cp.empty((m, n), np.float32))
            self._workspace = replacement
            self._shape = shape
        return self._workspace

    def _reference(self, x, w, bias, shape, fmt):
        m, k, n = shape
        bits = self.cp.empty((m, n), np.uint32)
        self.kernels.fast_tile('opt_reference', m, n,
            (x, w, bias, bits, np.int32(m), np.int32(k), np.int32(n), np.int32(fmt)))
        return bits

    def reference(self, x, w, bias, output_format='bf16'):
        """Compute the clean projection in the specified arithmetic order.

        Each output uses an increasing-k __fmaf_rn chain, a separate
        __fadd_rn bias addition and the requested output conversion. This fixed
        order can differ from library GEMM. Output storage is independent of
        run() and its workspace.
        """
        fmt = self._format(output_format)
        shape, device_id = self._operands(x, w, bias)
        with self._lock, self.cp.cuda.Device(device_id):
            return self._reference(x, w, bias, shape, fmt)

    def run(self, x, w, bias, factors, output_format='bf16', *,
            return_intermediates=False):
        """Compute the perturbed product and an independent clean projection.

        Returns bits by default.  With return_intermediates=True, returns
        (bits, {'e','f','a','bb','z'}); those five arrays are borrowed diagnostic
        views, overwritten by a later run or invalidated by release().
        Callers supply prepared factors and converted inputs. First use and
        shape changes allocate workspace.
        """
        fmt = self._format(output_format)
        shape, device_id = self._operands(x, w, bias)
        (u, v, p, r), rank = self._factors(factors, shape, device_id)
        m, k, n = shape
        with self._lock, self.cp.cuda.Device(device_id):
            self._bind_workspace_stream(device_id)
            work = self._reserve(shape)
            for left, right, clean, noise, encoded in (
                    (u, v, x, work['e'], work['a']),
                    (p, r, w, work['f'], work['bb'])):
                rows, inner = map(int, left.shape)
                cols = int(right.shape[1])
                self.kernels.flat('opt_encode_flat', rows*cols,
                    (left, right, clean, noise, encoded, np.int32(rows),
                     np.int32(inner), np.int32(cols), np.int32(0)))
            self.kernels.fast_gemm(work['a'], work['bb'], work['z'])
            bits = self._reference(x, w, bias, shape, fmt)
            return (bits, dict(work)) if return_intermediates else bits

    @property
    def workspace_bytes(self):
        """Retained E/F/A/B/Z capacity; excludes inputs, factors and outputs."""
        return 0 if self._workspace is None else sum(a.nbytes for a in self._workspace.values())

    @property
    def workspace_shape(self):
        return self._shape

    @staticmethod
    def logical_work(m, k, n, rank=4):
        """Return nominal arithmetic and buffer counts for one projection."""
        if any(type(x) is not int or x < 1 for x in (m, k, n, rank)):
            raise ValueError('positive integer dimensions/rank required')
        main = m*k*n
        encode = rank*(m*k + k*n)
        return dict(noisy_projection_fmas=main, encoding_fmas=encode,
                    independent_clean_projection_fmas=main,
                    total_matrix_fmas=2*main + encode,
                    noisy_checkpoints=False, post_fma_summary_adds=0,
                    correction_fmas=0, norm_scans=0,
                    workspace_bytes=4*(2*m*k + 2*k*n + m*n),
                    fresh_output_bits_bytes=4*m*n)

    def release(self, *, synchronize=True):
        """Release the workspace, optionally waiting for its last-use stream.

        synchronize=False is only valid after the caller has already waited
        for all uses, including any borrowed diagnostics. Allocator caches
        and returned output words are unaffected.
        """
        with self._lock:
            if synchronize and self._stream is not None:
                self._stream.synchronize()
            self._workspace = None
            self._shape = None
            self._device_id = None
            self._stream = None
            self._stream_ptr = None

    close = release
