"""Collect observations from a single prefill without recomputing its projections."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .commitment import Commitment, Task

if TYPE_CHECKING:
    import torch

    from .cuda import CudaCommitter, PendingCommitment


class PrefillObserver:
    """Observe selected packed BF16 QKV layers in one empty-cache prefill.

    Submit on one producer CUDA stream from one host thread. Keep borrowed
    outputs read-only until :meth:`finish` completes. The caller supplies task
    metadata matching the actual request and numeric profile. PCR neither
    derives nor authenticates that metadata from the tensor.

    The committer can be shared across independent observers. Each observer
    owns its queue and results and can be used for exactly one prefill.
    """

    def __init__(self, committer: CudaCommitter, tasks: Iterable[Task]) -> None:
        self._committer = committer
        self._tasks: dict[int, Task] = {}
        identity: tuple[str, str, str, str, str, tuple[int, ...]] | None = None
        for task in tasks:
            if not isinstance(task, Task):
                raise TypeError("each observation requires a PCR Task")
            if task.layer in self._tasks:
                raise ValueError(f"duplicate task for layer {task.layer}")
            if task.nbytes > committer.max_nbytes:
                raise ValueError(f"layer {task.layer} exceeds the committer capacity")
            key = (
                task.request_id,
                task.round_challenge,
                task.checkpoint_sha256,
                task.token_ids_sha256,
                task.profile,
                task.shape[:2],
            )
            if identity is not None and key != identity:
                raise ValueError(
                    "all tasks must describe the same request, round, profile, and token shape"
                )
            self._tasks[task.layer] = task
            identity = key
        if not self._tasks:
            raise ValueError("an observer requires at least one layer task")
        self._seen: set[int] = set()
        self._queue: list[tuple[Task, torch.Tensor]] = []
        self._pending: dict[int, PendingCommitment] = {}
        self._producer_stream: torch.cuda.Stream | None = None
        self._results: dict[int, Commitment] | None = None
        self._closed = False
        self._native_linear_calls = 0

    @property
    def native_linear_calls(self) -> int:
        """Projection calls made through this observer's callable adapter."""
        return self._native_linear_calls

    def _task_for(self, layer: int) -> Task:
        if self._closed or self._results is not None:
            raise RuntimeError("this prefill observer is no longer accepting outputs")
        if type(layer) is not int or layer not in self._tasks:
            raise ValueError("no task configured for this layer")
        if layer in self._seen:
            raise RuntimeError(f"layer {layer} was already observed in this prefill")
        return self._tasks[layer]

    def _flush(self) -> None:
        if not self._queue:
            return
        queued = tuple(self._queue)
        try:
            pending = self._committer.enqueue_batch(queued)
            self._pending.update(
                (task.layer, result) for (task, _), result in zip(queued, pending, strict=True)
            )
        except BaseException:
            # A submitted CUDA launch cannot be rolled back or safely retried.
            self.close()
            raise
        self._queue.clear()

    def observe(self, layer: int, output: torch.Tensor) -> torch.Tensor:
        """Borrow an existing projection tensor from the current producer stream."""
        import torch

        task = self._task_for(layer)
        if not isinstance(output, torch.Tensor):
            raise TypeError("the observed output must be a torch.Tensor")
        if (
            output.dtype != torch.bfloat16
            or output.device != self._committer.device
            or not output.is_contiguous()
            or tuple(output.shape) != task.shape
        ):
            raise ValueError("expected the contiguous CUDA BF16 output described by the task")
        caller = torch.cuda.current_stream(output.device)
        if self._producer_stream is None:
            self._producer_stream = caller
        elif caller != self._producer_stream:
            raise ValueError("all observations of a prefill must use the same producer stream")
        if self._queue and self._queue[0][0].nbytes != task.nbytes:
            self._flush()
        self._queue.append((task, output))
        self._seen.add(layer)
        if len(self._queue) == self._committer.batch_size or len(self._seen) == len(self._tasks):
            self._flush()
        return output

    def __call__(
        self,
        layer: int,
        activation: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run an observed packed linear once. Return None for unobserved layers."""
        if type(layer) is not int:
            raise TypeError("layer must be an integer")
        if layer not in self._tasks:
            return None
        self._task_for(layer)
        from torch.nn.functional import linear

        output = linear(activation, weight, bias)
        self._native_linear_calls += 1
        return self.observe(layer, output)

    def finish(self) -> dict[int, Commitment]:
        """Wait for all selected layers and return receipts in layer order."""
        if self._closed:
            raise RuntimeError("this prefill observer was closed")
        if self._results is None:
            missing = self._tasks.keys() - self._pending.keys()
            if missing:
                raise RuntimeError(
                    f"prefill did not produce all selected layers: {sorted(missing)}"
                )
            self._results = {layer: self._pending[layer].result() for layer in sorted(self._tasks)}
            self._pending.clear()
        return self._results.copy()

    def close(self) -> None:
        """Abandon results without waiting or closing the shared committer.

        Do not mutate already submitted tensors until the committer finishes
        reading them. Close the committer to wait when abandoning a request.
        """
        self._closed = True
        self._queue.clear()
        self._pending.clear()

    def __enter__(self) -> PrefillObserver:
        if self._closed:
            raise RuntimeError("this prefill observer was closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
