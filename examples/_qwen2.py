"""Offline Qwen2 reference for packed BF16, unpadded, empty-cache prefill.

Weights are loaded and packed before the forward pass. The optional projection
callback receives the normalized activation, packed weight and bias on their
current device. It can supply the native QKV result or return None to let the
runner call linear. Forward returns last-token logits and the KV cache, with
rotated keys and unexpanded KV heads.
"""

from __future__ import annotations

import json
import math
import mmap
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

QKVOverride = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]
ModelOutput = tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]


class _BF16SafeFile:
    """Minimal read-only BF16 safetensors reader; never executes checkpoint code."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._map = None
        try:
            self._file.seek(0, 2)
            size = self._file.tell()
            self._file.seek(0)
            prefix = self._file.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated safetensors header length")
            header_size = struct.unpack("<Q", prefix)[0]
            if not (2 <= header_size <= 100_000_000 and 8 + header_size <= size):
                raise ValueError("Invalid safetensors header length")
            header = json.loads(self._file.read(header_size))
            if not isinstance(header, dict):
                raise ValueError("Safetensors header must be a JSON object")
            self.data_start = 8 + header_size
            self.tensors = {}
            ranges = []
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                if not isinstance(spec, dict) or spec.get("dtype") != "BF16":
                    raise ValueError(f"Only BF16 tensors are supported: {name}")
                shape = spec.get("shape")
                offsets = spec.get("data_offsets")
                if (
                    not isinstance(shape, list)
                    or any(type(d) is not int or d < 0 for d in shape)
                    or not isinstance(offsets, list)
                    or len(offsets) != 2
                    or any(type(v) is not int for v in offsets)
                ):
                    raise ValueError(f"Malformed tensor metadata: {name}")
                start, end = offsets
                count = math.prod(shape)
                if (
                    start < 0
                    or end < start
                    or end - start != count * 2
                    or self.data_start + end > size
                    or start % 2
                ):
                    raise ValueError(f"Invalid tensor byte range: {name}")
                self.tensors[name] = (tuple(shape), start, end)
                ranges.append((start, end, name))
            ranges.sort()
            if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
                raise ValueError("Overlapping safetensors tensor ranges")
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            self.close()
            raise

    def array(self, name, shape):
        """Return an owned CPU uint16 copy, preserving every BF16 payload bit."""
        if self._map is None:
            raise RuntimeError("Checkpoint reader is closed")
        if name not in self.tensors:
            raise ValueError(f"Missing checkpoint tensor: {name}")
        actual, start, _ = self.tensors[name]
        if tuple(shape) != actual:
            raise ValueError(f"{name}: expected {tuple(shape)}, found {actual}")
        # The owned copy prevents writes through a read-only NumPy/mmap view and
        # allows the mmap to close independently of returned torch tensors.
        return (
            np.frombuffer(
                self._map, dtype="<u2", count=math.prod(actual), offset=self.data_start + start
            )
            .reshape(actual)
            .copy()
        )

    def tensor(self, name, shape, device):
        return torch.from_numpy(self.array(name, shape)).view(torch.bfloat16).to(device)

    def close(self):
        if getattr(self, "_map", None) is not None:
            self._map.close()
            self._map = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None


def _positive_int(config: dict, name: str) -> int:
    value = config.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class QwenCuda:
    def __init__(self, checkpoint: Path, device: torch.device | str = "cuda:0") -> None:
        checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        c = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if not isinstance(c, dict):
            raise ValueError("checkpoint config must be a JSON object")
        if (
            c.get("model_type") != "qwen2"
            or c.get("hidden_act") != "silu"
            or c.get("torch_dtype") != "bfloat16"
            or c.get("use_sliding_window", False)
            or c.get("rope_scaling") is not None
            or c.get("partial_rotary_factor", 1) != 1
        ):
            raise ValueError("Requires BF16 Qwen2 with SiLU, default RoPE, no sliding window")
        self.hidden_size = _positive_int(c, "hidden_size")
        self.intermediate_size = _positive_int(c, "intermediate_size")
        self.num_layers = _positive_int(c, "num_hidden_layers")
        self.num_heads = _positive_int(c, "num_attention_heads")
        self.num_kv_heads = _positive_int(c, "num_key_value_heads")
        self.vocab_size = _positive_int(c, "vocab_size")
        if self.hidden_size % self.num_heads or self.num_heads % self.num_kv_heads:
            raise ValueError("Unsupported Qwen2 dimensions/head grouping")
        self.head_dim = self.hidden_size // self.num_heads
        if self.head_dim % 2 or ("head_dim" in c and _positive_int(c, "head_dim") != self.head_dim):
            raise ValueError("RoPE requires even heads that divide the hidden size")
        self.qkv_sizes = (
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )
        self.qkv_size = sum(self.qkv_sizes)
        self.eps = float(c["rms_norm_eps"])
        self.rope_theta = float(c["rope_theta"])
        self.max_positions = _positive_int(c, "max_position_embeddings")
        if not (
            self.eps > 0
            and math.isfinite(self.eps)
            and self.rope_theta > 0
            and math.isfinite(self.rope_theta)
        ):
            raise ValueError("Invalid RMSNorm epsilon or RoPE base")
        reader = _BF16SafeFile(checkpoint / "model.safetensors")
        try:
            self.embed_weight = reader.tensor(
                "model.embed_tokens.weight", (self.vocab_size, self.hidden_size), self.device
            )
            self.final_norm_weight = reader.tensor(
                "model.norm.weight", (self.hidden_size,), self.device
            )
            self.lm_head_weight = (
                self.embed_weight
                if c.get("tie_word_embeddings", False)
                else reader.tensor(
                    "lm_head.weight", (self.vocab_size, self.hidden_size), self.device
                )
            )
            self.layers = [self._load_layer(reader, i) for i in range(self.num_layers)]
            # Initialize the default RoPE table on CPU to preserve its rounding.
            self.inv_freq = (
                1.0
                / (
                    self.rope_theta
                    ** (
                        torch.arange(0, self.head_dim, 2, dtype=torch.int64).float() / self.head_dim
                    )
                )
            ).to(self.device)
        finally:
            reader.close()

    def _load_layer(self, reader: _BF16SafeFile, layer_id: int) -> dict[str, torch.Tensor]:
        p = f"model.layers.{layer_id}."
        h, f = self.hidden_size, self.intermediate_size
        qw = [
            reader.array(p + f"self_attn.{name}_proj.weight", (size, h))
            for name, size in zip(("q", "k", "v"), self.qkv_sizes)
        ]
        qb = [
            reader.array(p + f"self_attn.{name}_proj.bias", (size,))
            for name, size in zip(("q", "k", "v"), self.qkv_sizes)
        ]
        layer = {
            "qkv_weight": torch.from_numpy(np.concatenate(qw, axis=0))
            .view(torch.bfloat16)
            .to(self.device),
            "qkv_bias": torch.from_numpy(np.concatenate(qb, axis=0))
            .view(torch.bfloat16)
            .to(self.device),
        }
        shapes = {
            "in_norm": ("input_layernorm.weight", (h,)),
            "post_norm": ("post_attention_layernorm.weight", (h,)),
            "o_weight": ("self_attn.o_proj.weight", (h, h)),
            "gate_weight": ("mlp.gate_proj.weight", (f, h)),
            "up_weight": ("mlp.up_proj.weight", (f, h)),
            "down_weight": ("mlp.down_proj.weight", (h, f)),
        }
        for key, (suffix, shape) in shapes.items():
            layer[key] = reader.tensor(p + suffix, shape, self.device)
        return layer

    def _norm(self, x, weight):
        original_dtype = x.dtype
        xf = x.to(torch.float32)
        variance = xf.pow(2).mean(-1, keepdim=True)
        normalized = xf * torch.rsqrt(variance + self.eps)
        # Match HF RMSNorm: cast back before multiplying by the BF16 norm weight.
        return weight * normalized.to(original_dtype)

    @staticmethod
    def _rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    def _rope(self, positions, dtype):
        expanded = self.inv_freq[None, :, None].float().expand(positions.shape[0], -1, 1)
        with torch.autocast(device_type=self.device.type, enabled=False):
            freqs = (expanded.float() @ positions[:, None, :].float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        return cos.to(dtype).unsqueeze(1), sin.to(dtype).unsqueeze(1)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        qkv_override: QKVOverride | None = None,
        *,
        post_mlp_observe: Callable[[int, torch.Tensor], None] | None = None,
    ) -> ModelOutput:
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch tensor [B,L]")
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have nonempty [B,L] shape")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain int32 or int64 token IDs")
        ids = input_ids.to(self.device)
        batch, length = ids.shape
        if length > self.max_positions:
            raise ValueError("Requested sequence exceeds checkpoint max_position_embeddings")
        positions = torch.arange(length, device=self.device).unsqueeze(0).expand(batch, -1)
        groups = self.num_heads // self.num_kv_heads
        new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        # No autocast: weights/activations are explicitly BF16, norm/RoPE FP32.
        with torch.autocast(device_type=self.device.type, enabled=False):
            x = F.embedding(ids, self.embed_weight)
            cos, sin = self._rope(positions, x.dtype)
            for layer, weights in enumerate(self.layers):
                residual = x
                normalized = self._norm(x, weights["in_norm"])
                weight, bias = weights["qkv_weight"], weights["qkv_bias"]
                packed = qkv_override(layer, normalized, weight, bias) if qkv_override else None
                if packed is None:
                    packed = F.linear(normalized, weight, bias)
                elif (
                    not isinstance(packed, torch.Tensor)
                    or tuple(packed.shape) != (batch, length, self.qkv_size)
                    or packed.dtype != self.dtype
                    or packed.device != normalized.device
                ):
                    raise ValueError(
                        "QKV callback must return same-device BF16 [B,L,Q+K+V] or None"
                    )

                query, key, value = packed.split(self.qkv_sizes, dim=-1)
                query = query.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
                key = key.view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
                value = value.view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
                query = query * cos + self._rotate_half(query) * sin
                key = key * cos + self._rotate_half(key) * sin
                # Compact the cache so a V slice does not retain the packed QKV allocation.
                key, value = key.contiguous(), value.contiguous()
                new_cache.append((key, value))
                repeated_key = key.repeat_interleave(groups, dim=1) if groups != 1 else key
                repeated_value = value.repeat_interleave(groups, dim=1) if groups != 1 else value
                attention = F.scaled_dot_product_attention(
                    query, repeated_key, repeated_value, dropout_p=0.0, is_causal=length > 1
                )
                attention = (
                    attention.transpose(1, 2).contiguous().view(batch, length, self.hidden_size)
                )
                x = residual + F.linear(attention, weights["o_weight"])
                residual = x
                normalized = self._norm(x, weights["post_norm"])
                mlp = F.silu(F.linear(normalized, weights["gate_weight"])) * F.linear(
                    normalized, weights["up_weight"]
                )
                mlp_output = F.linear(mlp, weights["down_weight"])
                if post_mlp_observe is not None:
                    post_mlp_observe(layer, mlp_output)
                x = residual + mlp_output
                # Release large layer temporaries before the next projection.
                del normalized, packed, query, key, value
                del repeated_key, repeated_value, attention, mlp, mlp_output, residual
            x = self._norm(x, self.final_norm_weight)
            logits = F.linear(x[:, -1, :], self.lm_head_weight)
        return logits, tuple(new_cache)

    __call__ = forward
