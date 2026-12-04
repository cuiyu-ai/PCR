"""Prefill Computation Reuse (PCR). CPU-only installations can verify receipts."""

from .commitment import Commitment, Task, bind_task, raw_root, token_digest, verify_output
from .cuda import CudaCommitter, PendingCommitment
from .observer import PrefillObserver

__all__ = [
    "Commitment",
    "CudaCommitter",
    "PendingCommitment",
    "PrefillObserver",
    "Task",
    "bind_task",
    "raw_root",
    "token_digest",
    "verify_output",
]
