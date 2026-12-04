"""Version-1 commitments to canonical, little-endian BF16 output bytes.

This module uses only the Python standard library. Its wire format uses
QKV-LF1/QKV-PN1 tree nodes and QKV-CTX1 task tags. Callers supply exact storage
bytes; these functions do not convert floating-point values.

A Merkle opening proves membership, not correct inference.  ``verify_output``
needs an independently obtained reference for the same task/runtime profile.
Task fields are claims, and the public task tag is neither a signature nor a
MAC.  None of these functions proves execution or fresh computational work.

Builders raise TypeError/ValueError for invalid input.  Verification functions
return False for malformed records.  Large allocations/work are bounded by
the caller; representable uint64 lengths are not an allocation guarantee.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import operator
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Optional, Union

LEAF_BYTES = 256
DIGEST_BYTES = 32
ZERO_DIGEST = bytes(DIGEST_BYTES)

_U64_MAX = 2**64 - 1
_U32_MAX = 2**32 - 1
_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1
_LEAF_HEADER = struct.Struct("<8sQQII")
_PARENT_HEADER = struct.Struct("<8sIIQQ")
_LENGTH = struct.Struct("<Q")
_TOKEN_HEADER = struct.Struct("<QQ")
_TOKEN_VALUE = struct.Struct("<q")
_BAD_INPUT = (
    TypeError,
    ValueError,
    OverflowError,
    IndexError,
    AttributeError,
    BufferError,
    struct.error,
)
BytesLike = Union[bytes, bytearray, memoryview]
Siblings = tuple[Optional[bytes], ...]


def _integer(value: int, name: str, maximum: int, minimum: int = 0) -> int:
    # bool is an int subclass, but is not a canonical length/index.
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not bool or a coercible value")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _snapshot(value: BytesLike, name: str) -> bytes:
    if type(value) is bytes:
        return value
    try:
        return memoryview(value).tobytes(order="C")
    except TypeError as error:
        raise TypeError(f"{name} must expose a binary buffer") from error


def _digest32(value: BytesLike, name: str) -> bytes:
    data = _snapshot(value, name)
    if len(data) != DIGEST_BYTES:
        raise ValueError(f"{name} must contain exactly {DIGEST_BYTES} bytes")
    return data


def digest(payload: BytesLike) -> bytes:
    """Unkeyed BLAKE2s-256 of a snapshot of a binary buffer."""
    return hashlib.blake2s(_snapshot(payload, "payload")).digest()


def leaf_count(nbytes: int) -> int:
    """Number of 256-byte leaves; empty bytes have one empty-data leaf."""
    size = _integer(nbytes, "nbytes", _U64_MAX)
    return max(1, (size + LEAF_BYTES - 1) // LEAF_BYTES)


def leaf_hash(chunk: BytesLike, nbytes: int, index: int) -> bytes:
    """Hash the exact canonical leaf, including its offset and tail length."""
    size = _integer(nbytes, "nbytes", _U64_MAX)
    position = _integer(index, "index", leaf_count(size) - 1)
    data = _snapshot(chunk, "chunk")
    expected = min(LEAF_BYTES, size - position * LEAF_BYTES)
    if len(data) != expected:
        raise ValueError("chunk length does not match this leaf and total size")
    header = _LEAF_HEADER.pack(b"QKV-LF1", size, position, len(data), LEAF_BYTES)
    return digest(header + data.ljust(LEAF_BYTES, b"\x00"))


def parent_hash(
    left: BytesLike, right: Optional[BytesLike], nbytes: int, level: int, index: int
) -> bytes:
    """Hash a node header; the tree builder/verifier supplies its geometry.

    ``right=None`` encodes one child, distinct from a real zero-digest child.
    ``level`` starts at one.  Its uint32 and the length/index uint64 encodings
    are preserved exactly; this function does not allocate a tree.
    """
    a = _digest32(left, "left digest")
    b = ZERO_DIGEST if right is None else _digest32(right, "right digest")
    size = _integer(nbytes, "nbytes", _U64_MAX)
    depth = _integer(level, "level", _U32_MAX, 1)
    position = _integer(index, "index", _U64_MAX)
    count = 1 if right is None else 2
    return digest(_PARENT_HEADER.pack(b"QKV-PN1", depth, count, position, size) + a + b)


def merkle_levels(raw: BytesLike) -> list[list[bytes]]:
    """Build all levels from one immutable snapshot; O(bytes) storage/work."""
    data = _snapshot(raw, "raw output")
    size = len(data)
    current = [
        leaf_hash(data[i * LEAF_BYTES : (i + 1) * LEAF_BYTES], size, i)
        for i in range(leaf_count(size))
    ]
    levels = [current]
    while len(current) > 1:
        following = []
        for start in range(0, len(current), 2):
            right = current[start + 1] if start + 1 < len(current) else None
            following.append(parent_hash(current[start], right, size, len(levels), start // 2))
        levels.append(following)
        current = following
    return levels


def raw_root(raw: BytesLike) -> bytes:
    """Return the version-1 root; no context or model semantics are inferred."""
    return merkle_levels(raw)[-1][0]


def _shape(value: tuple[int, int, int]) -> tuple[int, int, int]:
    if type(value) not in (tuple, list):
        raise TypeError("shape must be a three-item tuple or list")
    if len(value) != 3:
        raise ValueError("shape must be [batch, length, packed width]")
    result = tuple(_integer(item, "shape dimension", _U64_MAX, 1) for item in value)
    if 2 * result[0] * result[1] * result[2] > _U64_MAX:
        raise ValueError("BF16 byte length exceeds the uint64 wire field")
    return result


def _text(value: str, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _hex32(value: str, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a lowercase hexadecimal string")
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must encode 32 bytes as lowercase hexadecimal")
    return value


@dataclass(frozen=True, slots=True)
class Task:
    """Canonical prefill claim: position zero, empty KV, packed BF16 output.

    A list shape is copied into an immutable tuple.  Checkpoint/token hashes
    identify declared data; the producer/independent verifier must establish
    their relationship to the actual model execution.  No cache/decode task
    or extra JSON field is silently added to this version-1 schema.
    """

    request_id: str
    round_challenge: str
    checkpoint_sha256: str
    token_ids_sha256: str
    profile: str
    layer: int
    shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _shape(self.shape))
        self._fields()  # Validate every field at construction.

    def _fields(self) -> dict:
        if type(self.layer) is not int:
            raise TypeError("layer must be an integer, not bool")
        if self.layer < 0:
            raise ValueError("layer must be nonnegative")
        # Fixed explicit schema, not asdict(): future dataclass fields must not
        # accidentally alter hashes.  Existing sorted JSON bytes stay identical.
        return dict(
            request_id=_text(self.request_id, "request_id"),
            round_challenge=_text(self.round_challenge, "round_challenge"),
            checkpoint_sha256=_hex32(self.checkpoint_sha256, "checkpoint_sha256"),
            token_ids_sha256=_hex32(self.token_ids_sha256, "token_ids_sha256"),
            profile=_text(self.profile, "profile"),
            layer=self.layer,
            shape=_shape(self.shape),
            dtype="bf16-le",
            order="C",
            position_start=0,
            kv_prefix="empty",
        )

    @property
    def nbytes(self) -> int:
        batch, length, width = _shape(self.shape)
        return batch * length * width * 2

    def encode(self) -> bytes:
        """Exact version-1 sorted, compact ASCII-escaped JSON metadata."""
        return json.dumps(
            self._fields(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")


def token_digest(ids: Iterable[Iterable[int]]) -> str:
    """SHA256 of the rectangular signed-int64 token wire format.

    Lossless integer-index values are accepted, but bool/float/text are not.
    This validates serialization, not vocabulary membership or tokenizer use.
    """
    forbidden = (str, bytes, bytearray, memoryview, Mapping)
    if isinstance(ids, forbidden):
        raise TypeError("ids must be a rectangular iterable of integer rows")
    rows = []
    for sequence in ids:
        if isinstance(sequence, forbidden):
            raise TypeError("a token row must be an iterable of integers")
        row = []
        for token in sequence:
            if type(token) is bool:
                raise TypeError("boolean token IDs are not canonical integers")
            value = operator.index(token)
            if not _I64_MIN <= value <= _I64_MAX:
                raise ValueError("token ID exceeds the signed-int64 wire range")
            row.append(value)
        rows.append(tuple(row))
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a rectangular nonempty token batch")
    _integer(len(rows), "token batch size", _U64_MAX, 1)
    _integer(len(rows[0]), "token row length", _U64_MAX, 1)
    hasher = hashlib.sha256(b"QKV-TOK1" + _TOKEN_HEADER.pack(len(rows), len(rows[0])))
    for row in rows:
        for token in row:
            hasher.update(_TOKEN_VALUE.pack(token))
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class Commitment:
    """Immutable root and public task tag, each exactly 32 bytes."""

    root: bytes
    task_tag: bytes

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", _digest32(self.root, "root"))
        object.__setattr__(self, "task_tag", _digest32(self.task_tag, "task_tag"))


def bind_task(task: Task, root: BytesLike) -> Commitment:
    """Bind public metadata to a root; this is not ownership authentication."""
    if type(task) is not Task:
        raise TypeError("task must be a canonical Task")
    fixed_root = _digest32(root, "root")
    metadata = task.encode()
    _integer(len(metadata), "metadata length", _U64_MAX)
    tag = digest(b"QKV-CTX1" + _LENGTH.pack(len(metadata)) + metadata + fixed_root)
    return Commitment(fixed_root, tag)


def _commitment(value: Commitment) -> None:
    if type(value) is not Commitment:
        raise TypeError("commitment must be a Commitment")
    for name in ("root", "task_tag"):
        data = getattr(value, name)
        if type(data) is not bytes or len(data) != DIGEST_BYTES:
            raise ValueError(f"invalid immutable {name}")


def verify_output(task: Task, commitment: Commitment, reference: BytesLike) -> bool:
    """Check the full claimed root against independently obtained raw bytes.

    No independent reference is computed here.  A mutable binary buffer is
    snapshotted once, and a wrong-sized buffer is rejected before copying it.
    """
    try:
        if type(task) is not Task:
            return False
        _commitment(commitment)
        if memoryview(reference).nbytes != task.nbytes:
            return False
        expected = bind_task(task, raw_root(_snapshot(reference, "reference")))
        return hmac.compare_digest(expected.root, commitment.root) and hmac.compare_digest(
            expected.task_tag, commitment.task_tag
        )
    except _BAD_INPUT:
        return False


def opening(raw: BytesLike, index: int) -> tuple[bytes, Siblings]:
    """Open one exact leaf; build once with merkle_levels for many requests."""
    data = _snapshot(raw, "raw output")
    if type(index) is not int:
        raise TypeError("index must be an integer, not bool")
    if not 0 <= index < leaf_count(len(data)):
        raise IndexError("leaf index out of range")
    levels = merkle_levels(data)
    begin = index * LEAF_BYTES
    siblings = []
    for current in levels[:-1]:
        sibling = index ^ 1
        siblings.append(current[sibling] if sibling < len(current) else None)
        index //= 2
    return data[begin : begin + LEAF_BYTES], tuple(siblings)


def verify_opening(
    task: Task, commitment: Commitment, index: int, chunk: bytes, siblings: Siblings
) -> bool:
    """Verify canonical membership only, not the correctness of this chunk.

    Network-facing opening records must use immutable bytes and tuple paths.
    Wrong offsets, tail lengths, missing-child flags and path depths reject.
    """
    try:
        if type(task) is not Task or type(index) is not int:
            return False
        _commitment(commitment)
        size = task.nbytes
        count = leaf_count(size)
        if not 0 <= index < count:
            return False
        if type(chunk) is not bytes or len(chunk) != min(LEAF_BYTES, size - index * LEAF_BYTES):
            return False
        if type(siblings) is not tuple or len(siblings) != (count - 1).bit_length():
            return False
        if not hmac.compare_digest(bind_task(task, commitment.root).task_tag, commitment.task_tag):
            return False
        value = leaf_hash(chunk, size, index)
        for level, sibling in enumerate(siblings, 1):
            missing = (index ^ 1) >= count
            if missing != (sibling is None):
                return False
            if sibling is not None and (type(sibling) is not bytes or len(sibling) != DIGEST_BYTES):
                return False
            value = (
                parent_hash(sibling, value, size, level, index // 2)
                if index % 2
                else parent_hash(value, sibling, size, level, index // 2)
            )
            index //= 2
            count = (count + 1) // 2
        return hmac.compare_digest(value, commitment.root)
    except _BAD_INPUT:
        return False
