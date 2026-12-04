"""CUDA commitments over contiguous native BF16 outputs.

Torch, CuPy, NumPy and CUDA are loaded only when CudaCommitter is constructed.
Batching and shared-memory tail reductions preserve the canonical root bytes.

Inputs must have been produced on the enqueue caller's current Torch CUDA
stream. Keep their contents read-only until the returned pending object reports
done or result/close completes. record_stream protects allocator lifetime, not
against in-place writes or writes from an unordered external producer stream.
Multiple enqueue threads are serialized onto one workspace stream. Results are
independent, and queued transfers retain their input and pinned-buffer lifetimes
even if the caller drops its PendingCommitment. CUDA Graph capture is rejected.

asynchronous=False selects the construction caller's stream; it does not make
enqueue host-blocking. PendingCommitment.result() is the completion boundary.
close() drains queued work and releases this object's owned scratch references;
it does not clear global allocator caches. No output correctness/fresh-work
claim follows from a commitment alone; reference verification is a separate API.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module, resources
from threading import Lock, RLock
from typing import TYPE_CHECKING

from .commitment import DIGEST_BYTES, Commitment, Task, bind_task, leaf_count

if TYPE_CHECKING:
    import torch

# Keep resources alive if a CUDA fault prevents synchronization while device
# work may still reference them. The failed context requires application-level
# recovery or process termination.
_FAULT_QUARANTINE = []


class _Transfer:
    def __init__(self, torch, device, host, event, keepalive):
        self.torch, self.device = torch, device
        self.host, self.event, self.keepalive = host, event, keepalive
        self._roots = None
        self._lock = Lock()

    def done(self):
        with self._lock:
            if self._roots is not None:
                return True
            with self.torch.cuda.device(self.device):
                return bool(self.event.query())

    def finish(self, *, wait=True):
        with self._lock:
            if self._roots is not None:
                return self._roots
            with self.torch.cuda.device(self.device):
                if wait:
                    self.event.synchronize()
                elif not self.event.query():
                    return None
            roots = tuple(self.host[index].numpy().tobytes() for index in range(self.host.shape[0]))
            if any(len(root) != DIGEST_BYTES for root in roots):
                raise RuntimeError("CUDA digest readback has an invalid size")
            self._roots = roots
            self.host = self.event = None
            self.keepalive = ()
            return roots


class PendingCommitment:
    """A task-bound digest transfer; result() is thread-safe and idempotent."""

    def __init__(self, task: Task, transfer: _Transfer, row: int) -> None:
        self._task, self._transfer, self._row = task, transfer, row
        self._result: Commitment | None = None
        self._lock = Lock()

    @property
    def task(self) -> Task:
        return self._task

    def done(self) -> bool:
        """Whether the CUDA readback has completed; does not wait for it."""
        return self._transfer.done()

    def result(self) -> Commitment:
        """Wait for this digest, then bind its immutable task metadata on CPU."""
        with self._lock:
            if self._result is None:
                root = self._transfer.finish()[self._row]
                self._result = bind_task(self.task, root)
            return self._result


class CudaCommitter:
    """Preallocated committer on one explicit CUDA device.

    enqueue_batch accepts a sequence of 1..batch_size (Task, Tensor) pairs.
    Their byte lengths must match; shapes/tasks may differ. Read-only input
    aliases are allowed, but inputs cannot overlap this object's scratch.
    Each input must be a nonempty C-contiguous BF16 Tensor matching Task.shape.
    A small/partial batch uses the same reserved strides as a full batch.

    scratch_bytes counts owned scratch tensors only. It excludes caller outputs,
    kernel modules, allocator reserve, pinned readbacks and CUDA event objects.
    Use close() or a context manager to drain queued work and release scratch.
    Pending results remain readable after a successful close.
    """

    def __init__(
        self,
        device: str | torch.device,
        max_nbytes: int,
        *,
        batch_size: int = 4,
        asynchronous: bool = True,
        fused_tail: bool = True,
    ) -> None:
        if type(max_nbytes) is not int or max_nbytes < 1 or leaf_count(max_nbytes) >= 2**32:
            raise ValueError("max_nbytes must be a positive integer with fewer than 2^32 leaves")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError("batch_size must be an integer in [1,32]")
        if type(asynchronous) is not bool or type(fused_tail) is not bool:
            raise TypeError("asynchronous and fused_tail must be bool")
        try:
            torch, cp, np = (import_module(name) for name in ("torch", "cupy", "numpy"))
        except ImportError as error:
            raise ImportError(
                "CudaCommitter requires optional CUDA-enabled PyTorch, CuPy and NumPy"
            ) from error
        selected = torch.device(device)
        if selected.type != "cuda" or selected.index is None or selected.index < 0:
            raise ValueError("device must name an explicit CUDA index, for example cuda:0")
        if not torch.cuda.is_available() or selected.index >= torch.cuda.device_count():
            raise RuntimeError("The requested CUDA device is unavailable")
        self._torch, self._cp, self._np = torch, cp, np
        self._device, self._max_nbytes, self._batch_size = selected, max_nbytes, batch_size
        self._asynchronous, self._fused_tail = asynchronous, fused_tail
        self._launch_lock = RLock()
        self._closed, self._failure = False, None
        self._inflight = []
        self._buffers, self._views = (), ()
        self._addresses = self._roots = self._address_view = self._root_view = None
        self._module = self._stream = self._cupy_stream = None
        self._functions = {}
        leaves = leaf_count(max_nbytes)
        self._strides = (leaves * DIGEST_BYTES, ((leaves + 1) // 2) * DIGEST_BYTES)
        self._cu_device = cp.cuda.Device(selected.index)
        try:
            with torch.cuda.device(selected), self._cu_device:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("CudaCommitter does not support CUDA Graph capture")
                self._stream = (
                    torch.cuda.Stream(device=selected)
                    if asynchronous
                    else torch.cuda.current_stream(selected)
                )
                self._cupy_stream = cp.cuda.ExternalStream(self._stream.cuda_stream)
                source = "\n".join(
                    resources.files(__package__)
                    .joinpath("kernels", name)
                    .read_text(encoding="utf-8")
                    for name in ("gpu_commit.cu", "gpu_tail.cuh", "gpu_batch.cuh")
                )
                self._module = cp.RawModule(code=source, options=("--std=c++14",))
                names = (
                    "qc_blake2s_leaves",
                    "qc_blake2s_parents",
                    "qc_blake2s_tail",
                    "qc_blake2s_batch_leaves",
                    "qc_blake2s_batch_parents",
                    "qc_blake2s_batch_tail",
                )
                self._functions = {name: self._module.get_function(name) for name in names}
                with torch.cuda.stream(self._stream):
                    self._buffers = tuple(
                        torch.empty(batch_size * stride, dtype=torch.uint8, device=selected)
                        for stride in self._strides
                    )
                    if batch_size > 1:
                        self._addresses = torch.empty(
                            batch_size, dtype=torch.int64, device=selected
                        )
                        self._roots = torch.empty(
                            (batch_size, DIGEST_BYTES), dtype=torch.uint8, device=selected
                        )
                self._views = tuple(
                    self._byte_view(buffer, buffer.numel()) for buffer in self._buffers
                )
                if batch_size > 1:
                    self._address_view = self._byte_view(
                        self._addresses, self._addresses.numel() * 8
                    )
                    self._root_view = self._byte_view(self._roots, self._roots.numel())
        except BaseException:
            try:
                self.close()
            except BaseException:
                pass  # close quarantines resources if synchronization fails.
            raise

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def max_nbytes(self) -> int:
        return self._max_nbytes

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def asynchronous(self) -> bool:
        return self._asynchronous

    @property
    def fused_tail(self) -> bool:
        return self._fused_tail

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def scratch_bytes(self) -> int:
        with self._launch_lock:
            return (
                sum(buffer.numel() for buffer in self._buffers)
                + (self._addresses.numel() * 8 if self._addresses is not None else 0)
                + (self._roots.numel() if self._roots is not None else 0)
            )

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("CudaCommitter is closed")
        if self._failure is not None:
            raise RuntimeError(
                "CudaCommitter cannot be reused after a CUDA submission failure"
            ) from self._failure

    def _byte_view(self, tensor, size):
        memory = self._cp.cuda.UnownedMemory(tensor.data_ptr(), size, tensor, self.device.index)
        return self._cp.ndarray(
            (size,), self._cp.uint8, memptr=self._cp.cuda.MemoryPointer(memory, 0)
        )

    @staticmethod
    def _grid(count):
        return (min(4096, (count + 127) // 128),)

    def _validate_pair(self, pair: tuple[Task, torch.Tensor]) -> tuple[Task, torch.Tensor]:
        if not isinstance(pair, Sequence) or len(pair) != 2:
            raise TypeError("Each batch entry must be a (Task, Tensor) pair")
        task, output = pair
        if not isinstance(task, Task):
            raise TypeError("Expected pcr.commitment.Task")
        if not isinstance(output, self._torch.Tensor):
            raise TypeError("Output must be a Torch Tensor")
        if (
            output.dtype != self._torch.bfloat16
            or output.device != self.device
            or output.layout != self._torch.strided
            or not output.is_contiguous()
            or tuple(output.shape) != task.shape
        ):
            raise ValueError("Output must be same-device contiguous BF16 with the task shape")
        size = task.nbytes
        if size > self.max_nbytes or size != output.numel() * output.element_size():
            raise ValueError("Output exceeds capacity or has an invalid byte length")
        begin, end = output.data_ptr(), output.data_ptr() + size
        if begin <= 0 or end > 2**64:
            raise ValueError("Output has an unsupported device address range")
        for buffer in (*self._buffers, self._addresses, self._roots):
            if buffer is None:
                continue
            reserved_begin = buffer.data_ptr()
            reserved_end = reserved_begin + buffer.numel() * buffer.element_size()
            if begin < reserved_end and reserved_begin < end:
                raise ValueError("Input output tensor overlaps committer scratch storage")
        return task, output

    def _reap_locked(self):
        pending = []
        for transfer in self._inflight:
            if transfer.done():
                transfer.finish(wait=False)
            else:
                pending.append(transfer)
        self._inflight = pending

    def _resources(self):
        return (
            self._buffers,
            self._views,
            self._addresses,
            self._roots,
            self._address_view,
            self._root_view,
            self._module,
            self._functions,
            self._stream,
            self._cupy_stream,
        )

    def enqueue(self, task: Task, output: torch.Tensor) -> PendingCommitment:
        """Enqueue one exact-byte observation of a caller-stream-produced output."""
        return self.enqueue_batch(((task, output),))[0]

    def enqueue_batch(
        self, pairs: Sequence[tuple[Task, torch.Tensor]]
    ) -> tuple[PendingCommitment, ...]:
        """Enqueue exact-byte observations of equally sized outputs."""
        torch = self._torch
        with self._launch_lock:
            self._ensure_open()
            if not isinstance(pairs, Sequence) or not 1 <= len(pairs) <= self.batch_size:
                raise ValueError("pairs must be a sequence of 1..batch_size entries")
            fixed = tuple(self._validate_pair(pair) for pair in pairs)
            jobs, size = len(fixed), fixed[0][0].nbytes
            if any(task.nbytes != size for task, _ in fixed):
                raise ValueError("Batched outputs must have equal byte lengths")
            with torch.cuda.device(self.device), self._cu_device:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("CudaCommitter does not support CUDA Graph capture")
                caller = torch.cuda.current_stream(self.device)
                if not self.asynchronous and caller != self._stream:
                    raise ValueError("asynchronous=False requires its original construction stream")
                self._reap_locked()
                with torch.cuda.stream(self._stream), self._cupy_stream:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "CudaCommitter workspace stream is under CUDA Graph capture"
                        )
                    host = torch.empty((jobs, DIGEST_BYTES), dtype=torch.uint8, pin_memory=True)
                    addresses = None
                    if jobs > 1:
                        addresses = torch.empty(jobs, dtype=torch.int64, pin_memory=True)
                        addresses.numpy()[:] = [output.data_ptr() for _, output in fixed]
                    complete = torch.cuda.Event()
                    ready = torch.cuda.Event() if self.asynchronous else None
                    outputs = tuple(output for _, output in fixed)
                    transfer = _Transfer(
                        torch,
                        self.device,
                        host,
                        complete,
                        (outputs, addresses, ready, self._resources()),
                    )
                    try:
                        if ready is not None:
                            ready.record(caller)
                            self._stream.wait_event(ready)
                        for output in outputs:
                            output.record_stream(self._stream)
                        if jobs == 1:
                            self._launch_single(outputs[0], size, host)
                        else:
                            self._launch_batch(jobs, size, addresses, host)
                        complete.record(self._stream)
                    except BaseException as error:
                        self._failure = error
                        try:
                            self._stream.synchronize()
                        except BaseException:
                            _FAULT_QUARANTINE.append((transfer, self._resources()))
                        raise
                self._inflight.append(transfer)
                return tuple(
                    PendingCommitment(task, transfer, index)
                    for index, (task, _) in enumerate(fixed)
                )

    def _launch_single(self, output, size, host):
        np = self._np
        count, level, source, target = leaf_count(size), 0, 0, 1
        data = self._byte_view(output, size)
        self._functions["qc_blake2s_leaves"](
            self._grid(count),
            (128,),
            (data, self._views[source], np.uint64(size), np.uint32(count)),
        )
        stop = 256 if self.fused_tail else 1
        while count > stop:
            level += 1
            parent_count = (count + 1) // 2
            self._functions["qc_blake2s_parents"](
                self._grid(parent_count),
                (128,),
                (
                    self._views[source],
                    self._views[target],
                    np.uint32(count),
                    np.uint32(level),
                    np.uint64(size),
                ),
            )
            source, target, count = target, source, parent_count
        if count > 1:
            self._functions["qc_blake2s_tail"](
                (1,),
                (128,),
                (
                    self._views[source],
                    self._views[target],
                    np.uint32(count),
                    np.uint32(level + 1),
                    np.uint64(size),
                ),
            )
            source = target
        host[0].copy_(self._buffers[source][:DIGEST_BYTES], non_blocking=True)

    def _launch_batch(self, jobs, size, addresses, host):
        np = self._np
        self._addresses[:jobs].copy_(addresses, non_blocking=True)
        count, level, source, target = leaf_count(size), 0, 0, 1
        self._functions["qc_blake2s_batch_leaves"](
            (*self._grid(count), jobs),
            (128,),
            (
                self._address_view,
                self._views[source],
                np.uint64(size),
                np.uint32(count),
                np.uint64(self._strides[source]),
            ),
        )
        stop = 256 if self.fused_tail else 1
        while count > stop:
            level += 1
            parent_count = (count + 1) // 2
            self._functions["qc_blake2s_batch_parents"](
                (*self._grid(parent_count), jobs),
                (128,),
                (
                    self._views[source],
                    self._views[target],
                    np.uint32(count),
                    np.uint32(level),
                    np.uint64(size),
                    np.uint64(self._strides[source]),
                    np.uint64(self._strides[target]),
                ),
            )
            source, target, count = target, source, parent_count
        if count > 1:
            self._functions["qc_blake2s_batch_tail"](
                (jobs,),
                (128,),
                (
                    self._views[source],
                    self._root_view,
                    np.uint32(count),
                    np.uint32(level + 1),
                    np.uint64(size),
                    np.uint64(self._strides[source]),
                    np.uint64(DIGEST_BYTES),
                ),
            )
        else:
            roots = self._buffers[source].view(self.batch_size, -1)
            self._roots[:jobs].copy_(roots[:jobs, :DIGEST_BYTES])
        host.copy_(self._roots[:jobs], non_blocking=True)

    def close(self) -> None:
        """Block until queued reads/copies finish, then drop owned scratch refs."""
        lock = getattr(self, "_launch_lock", None)
        if lock is None:
            return
        with lock:
            if self._closed and not self._buffers and not self._inflight:
                return
            self._closed = True
            try:
                with self._torch.cuda.device(self.device), self._cu_device:
                    if self._stream is not None:
                        self._stream.synchronize()
                    for transfer in self._inflight:
                        transfer.finish(wait=False)
            except BaseException:
                _FAULT_QUARANTINE.append((tuple(self._inflight), self._resources()))
                raise
            self._inflight = []
            self._views, self._buffers = (), ()
            self._addresses = self._roots = self._address_view = self._root_view = None
            self._functions = {}
            self._module = None
            self._cupy_stream = self._stream = None

    def __enter__(self) -> CudaCommitter:
        with self._launch_lock:
            self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except BaseException:
            pass
