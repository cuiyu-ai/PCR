"""Adapter for the pinned xMIx LinearProbe component, not its serving engine.

The source file is supplied separately and checked byte for byte. Only its
``LinearProbe`` class is compiled; module imports and other classes do not run.
The original component computes ``mm -> add_(bias) -> sigmoid_`` in the weight
dtype. For FP32 weights, this adapter accepts BF16 activations by copying them
into a preallocated FP32 buffer. That conversion is part of every such call.
"""

from __future__ import annotations

import ast
import hashlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

SOURCE_COMMIT = "a1292229e413e71affc6fb45da4886680b118624"
SOURCE_RELATIVE_PATH = "vllm/activations_extractor/read_activations.py"
SOURCE_URL = (
    "https://raw.githubusercontent.com/mishaster/xMIx/" f"{SOURCE_COMMIT}/{SOURCE_RELATIVE_PATH}"
)
SOURCE_SHA256 = "b93e985bdbecfa73dc29954b1d5b958755e811533da05dcb044782e3a0476d28"


def _load_class(source_path: str | Path, torch_module: Any) -> type:
    source = Path(source_path).read_bytes()
    actual = hashlib.sha256(source).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"xMIx source SHA-256 mismatch: expected {SOURCE_SHA256}, got {actual}")
    tree = ast.parse(source.decode("utf-8"), filename=str(source_path))
    classes = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LinearProbe"
    ]
    if len(classes) != 1:
        raise ValueError("the pinned source must contain one top-level LinearProbe class")
    isolated = ast.Module(body=classes, type_ignores=[])
    namespace = {"torch": torch_module, "__name__": "benchmarks._pinned_xmix_probe"}
    exec(compile(isolated, str(source_path), "exec"), namespace)
    return namespace["LinearProbe"]


class PreparedProbe:
    """One borrowed-output, single-stream instance of the original component.

    Accept contiguous tensors shaped ``(..., hidden_size)`` and return a
    ``[number_of_tokens, number_of_classes]`` view. The result is overwritten by
    the next call; consumers retaining it must copy or finish before that call.
    CUDA calls must all use the same stream. No host synchronization, source
    tensor copy-back, or input mutation occurs in the call. Graph capture is not
    claimed by this adapter.
    """

    def __init__(self, torch_module: Any, component: Any, device: Any, source_path: str | Path):
        self._torch = torch_module
        self.component = component
        self.device = device
        self.dtype = component.weights.dtype
        self.max_rows = component.max_tokens
        self.hidden_size = component.hidden_size
        self.n_classes = component.n_classes
        self._lock = threading.RLock()
        self._stream = None
        self._initialization = None
        self._cast_input = (
            torch_module.empty((self.max_rows, self.hidden_size), dtype=self.dtype, device=device)
            if self.dtype == torch_module.float32
            else None
        )
        if device.type == "cuda":
            self._initialization = torch_module.cuda.Event()
            self._initialization.record(torch_module.cuda.current_stream(device))
        self.metadata = {
            "scope": "pinned xMIx LinearProbe component adaptation; not full xMIx/vLLM",
            "source_commit": SOURCE_COMMIT,
            "source_path": str(Path(source_path)),
            "source_relative_path": SOURCE_RELATIVE_PATH,
            "source_url": SOURCE_URL,
            "source_sha256": SOURCE_SHA256,
            "executed_source": "only top-level LinearProbe class",
            "operation": "torch.mm(out=) -> add_(bias) -> sigmoid_",
            "operation_dtype": str(self.dtype),
            "bf16_to_fp32": "per-call preallocated copy, when weights are FP32",
            "result_shape": "[product(input.shape[:-1]), n_classes]",
            "result_unit": "sigmoid probability in [0,1] for finite inputs",
            "output_lifetime": "borrowed; overwritten by next call",
            "math_configuration": "caller-owned torch CUDA matmul/TF32 settings",
            "graph_capture": "not validated by this adapter",
        }

    @property
    def scratch_bytes(self) -> int:
        """Output and conversion buffers; excludes parameters and allocator reserve."""
        tensors = [self.component.output]
        if self._cast_input is not None:
            tensors.append(self._cast_input)
        return sum(t.numel() * t.element_size() for t in tensors)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        torch_module = self._torch
        if not isinstance(tensor, torch_module.Tensor):
            raise TypeError("activation must be a torch.Tensor")
        if tensor.ndim < 1 or tensor.shape[-1] != self.hidden_size:
            raise ValueError("activation must end in hidden_size")
        if not tensor.is_contiguous() or tensor.device != self.device:
            raise ValueError("activation must be contiguous and on the prepared device")
        rows = tensor.numel() // self.hidden_size
        if not 1 <= rows <= self.max_rows:
            raise ValueError("activation row count must be within [1,max_rows]")
        if tensor.dtype != self.dtype and not (
            self.dtype == torch_module.float32 and tensor.dtype == torch_module.bfloat16
        ):
            raise TypeError("activation dtype must match weights, or be BF16 for FP32 weights")
        with self._lock, torch_module.inference_mode():
            if self.device.type == "cuda":
                caller = torch_module.cuda.current_stream(self.device)
                if self._stream is None:
                    caller.wait_event(self._initialization)
                    self._stream = caller
                elif caller != self._stream:
                    raise ValueError("a prepared xMIx probe must use one CUDA stream")
            if tensor.dtype != self.dtype:
                converted = self._cast_input[:rows]
                converted.copy_(tensor.view(rows, self.hidden_size))
                tensor = converted
            return self.component.run(tensor)


def prepare(
    weight: torch.Tensor,
    bias: torch.Tensor,
    device: str | torch.device,
    max_rows: int,
    source_path: str | Path,
) -> PreparedProbe:
    """Prepare the original probe with owned weights and fixed output capacity.

    ``weight`` is FP32 or BF16, shaped ``[classes, hidden]`` or ``[hidden]``;
    ``bias`` has the same dtype and is shaped ``[classes]`` or scalar for one
    class. FP32 weights permit FP32 or BF16 inputs. BF16 weights require BF16
    inputs. GEMM accumulation details follow the installed Torch/CUDA backend;
    this function does not change TF32 or precision flags. CPU is supported for
    adapter checks; CUDA requires an explicit device index such as ``cuda:0``.
    """
    import torch

    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise TypeError("weight and bias must be torch.Tensor values")
    if weight.dtype not in (torch.float32, torch.bfloat16) or bias.dtype != weight.dtype:
        raise TypeError("weight and bias must share FP32 or BF16 dtype")
    if weight.ndim not in (1, 2) or any(dim < 1 for dim in weight.shape):
        raise ValueError("weight must be nonempty [hidden] or [classes,hidden]")
    classes = 1 if weight.ndim == 1 else weight.shape[0]
    if bias.shape != (classes,) and not (classes == 1 and bias.ndim == 0):
        raise ValueError("bias shape must match the number of classes")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and target.index is None):
        raise ValueError("device must be CPU or an explicitly indexed CUDA device")
    probe_class = _load_class(source_path, torch)
    with torch.inference_mode():
        owned_weight = weight.detach().to(device=target, copy=True).contiguous()
        owned_bias = bias.detach().to(device=target, copy=True).contiguous()
        component = probe_class(owned_weight, owned_bias, max_tokens=max_rows)
        return PreparedProbe(torch, component, target, source_path)
