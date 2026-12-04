"""Wire compatibility and malformed-input tests using the standard library.

Golden vectors fix version-1 byte compatibility. The independent oracle encodes
messages with hashlib/struct instead of PCR hash helpers.
"""

import hashlib
import json
import random
import struct
import unittest
from dataclasses import FrozenInstanceError, replace

from pcr.commitment import (
    DIGEST_BYTES,
    LEAF_BYTES,
    ZERO_DIGEST,
    Commitment,
    Task,
    bind_task,
    digest,
    leaf_count,
    leaf_hash,
    merkle_levels,
    opening,
    parent_hash,
    raw_root,
    token_digest,
    verify_opening,
    verify_output,
)


def payload(size):
    return bytes((i * 29 + 7) % 256 for i in range(size))


def wire_oracle(data):
    """Version-1 test oracle with direct hashlib/struct encoding."""
    count = max(1, (len(data) + 255) // 256)
    level = []
    for position in range(count):
        part = data[256 * position : 256 * (position + 1)]
        message = (
            struct.pack("<8sQQII", b"QKV-LF1", len(data), position, len(part), 256)
            + part
            + bytes(256 - len(part))
        )
        level.append(hashlib.blake2s(message).digest())
    tree = [level]
    while len(level) > 1:
        following = []
        for position in range(0, len(level), 2):
            has_right = position + 1 < len(level)
            header = struct.pack(
                "<8sIIQQ", b"QKV-PN1", len(tree), 2 if has_right else 1, position // 2, len(data)
            )
            following.append(
                hashlib.blake2s(
                    header + level[position] + (level[position + 1] if has_right else bytes(32))
                ).digest()
            )
        tree.append(following)
        level = following
    return tree


def task_for(raw):
    if not raw or len(raw) % 2:
        raise ValueError("test Task requires nonempty BF16 storage bytes")
    return Task(
        "request-1",
        "round-1",
        "0" * 64,
        "1" * 64,
        "native-packed-bf16-v1",
        0,
        (1, 1, len(raw) // 2),
    )


class WireCompatibility(unittest.TestCase):
    def test_blake2s_known_vectors(self):
        self.assertEqual(
            digest(b"").hex(), "69217a3079908094e11121d042354a7c1f55b6482ca1a51e1b250dfd1ed0eef9"
        )
        self.assertEqual(
            digest(b"abc").hex(), "508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982"
        )

    def test_frozen_tree_roots(self):
        vectors = {
            0: "9e76fb01fcc9f852b62bb40f88ac16a431c554a34cd3a7d70df0a400dfdfb4d6",
            1: "a439985e79c7ec6178738230704f8f170960d6877eee328e09cad6dd5f376e57",
            2: "0fc079dc29f6cb1e7d0d3763cf09bcf18148169c9b20cbfe817ee5d795e52dcf",
            255: "7e9cfc2d38063ec6490e27006e17d4d0e1e0667269cec1ca4680f2536965ec7a",
            256: "3132006623de179642ddd1ed7087003c2e1099b639c98f7c3d504b4cf8f3b550",
            257: "3b55989f3415c6abef4f4e737c8508a0a3022d0a3087d2211b88e2fdbefd6414",
            768: "43bc4de47a894a8dad727c2787c4eed6287b4ee07d18c67fe86e0e988cbc6432",
            1025: "ef3da54f3b6650d608e61ce682f5726f1b276f64aa0fbeaf1982e75423549704",
        }
        for size, expected in vectors.items():
            with self.subTest(size=size):
                self.assertEqual(raw_root(payload(size)).hex(), expected)

    def test_tree_differential_boundaries_and_random_payloads(self):
        sizes = [
            0,
            1,
            2,
            254,
            255,
            256,
            257,
            258,
            511,
            512,
            513,
            767,
            768,
            769,
            1023,
            1024,
            1025,
            4097,
        ]
        rng = random.Random(20261203)
        for size in sizes:
            data = rng.randbytes(size)
            with self.subTest(size=size):
                self.assertEqual(merkle_levels(data), wire_oracle(data))

    def test_exact_task_json_and_tag(self):
        task = Task("req-中文-1", "round/7", "0" * 64, "1" * 64, "native-bf16-v1", 3, (1, 2, 3))
        expected = (
            '{"checkpoint_sha256":"'
            + "0" * 64
            + '","dtype":"bf16-le","kv_prefix":"empty","layer":3,'
            '"order":"C","position_start":0,"profile":"native-bf16-v1",'
            '"request_id":"req-\\u4e2d\\u6587-1","round_challenge":"round/7",'
            '"shape":[1,2,3],"token_ids_sha256":"' + "1" * 64 + '"}'
        ).encode("ascii")
        self.assertEqual(task.encode(), expected)
        self.assertEqual(
            set(json.loads(task.encode())),
            {
                "request_id",
                "round_challenge",
                "checkpoint_sha256",
                "token_ids_sha256",
                "profile",
                "layer",
                "shape",
                "dtype",
                "order",
                "position_start",
                "kv_prefix",
            },
        )
        claimed = bind_task(task, raw_root(bytes(range(12))))
        self.assertEqual(
            claimed.root.hex(), "f81f9da9009743074f96346d99dcf03fad451c37a9146aa64940e8e10757ca79"
        )
        self.assertEqual(
            claimed.task_tag.hex(),
            "5ff19d0f4e914c3bf1d1a1ce65ecfe8957cb0e13d65d16f7add3d047b7f4ddca",
        )

    def test_token_wire_and_rectangular_shape_are_bound(self):
        self.assertEqual(
            token_digest([[1, 2, 3], [4, 5, 6]]),
            "adcc1db6b7b85746ac6b6c76019bf4874b392b7c1d3e338eac5afe0c18bf5150",
        )
        self.assertNotEqual(token_digest([[1, 2], [3, 4]]), token_digest([[1, 2, 3, 4]]))
        ids = [[-(2**63), -1, 0, 2**63 - 1]]
        expected = hashlib.sha256(
            b"QKV-TOK1" + struct.pack("<QQ", 1, 4) + struct.pack("<4q", *ids[0])
        ).hexdigest()
        self.assertEqual(token_digest(ids), expected)

    def test_missing_right_is_not_a_zero_digest_child(self):
        self.assertNotEqual(
            parent_hash(bytes(32), None, 768, 1, 1), parent_hash(bytes(32), bytes(32), 768, 1, 1)
        )
        self.assertNotEqual(leaf_hash(b"\0", 1, 0), leaf_hash(b"\0\0", 2, 0))
        self.assertNotEqual(leaf_hash(bytes(256), 512, 0), leaf_hash(bytes(256), 512, 1))


class ImmutableRecords(unittest.TestCase):
    def test_task_snapshots_shape_and_freezes_fields(self):
        shape = [1, 2, 3]
        task = Task("r", "c", "0" * 64, "1" * 64, "p", 0, shape)
        before = task.encode()
        shape[1] = 99
        self.assertEqual(task.shape, (1, 2, 3))
        self.assertEqual(task.encode(), before)
        with self.assertRaises(FrozenInstanceError):
            task.request_id = "changed"
        with self.assertRaises(TypeError):
            task.shape[0] = 4

    def test_commitment_snapshots_mutable_buffers(self):
        root, tag = bytearray(range(32)), bytearray(range(32, 64))
        claimed = Commitment(root, memoryview(tag))
        root[0] ^= 1
        tag[0] ^= 1
        self.assertEqual(claimed.root, bytes(range(32)))
        self.assertEqual(claimed.task_tag, bytes(range(32, 64)))
        with self.assertRaises(FrozenInstanceError):
            claimed.root = bytes(32)

    def test_binary_buffer_snapshot_semantics(self):
        data = bytearray(payload(600))
        root = raw_root(data)
        data[0] ^= 1
        self.assertNotEqual(root, raw_root(data))
        view = memoryview(bytes(range(20)))[::2]
        self.assertEqual(raw_root(view), raw_root(bytes(range(0, 20, 2))))


class ReferenceAndOpeningChecks(unittest.TestCase):
    def test_full_reference_binding_and_public_rebinding_limit(self):
        data = payload(1026)
        task = task_for(data)
        claimed = bind_task(task, raw_root(data))
        self.assertTrue(verify_output(task, claimed, data))
        self.assertTrue(verify_output(task, claimed, bytearray(data)))
        self.assertFalse(verify_output(task, claimed, data[:-1]))
        self.assertFalse(verify_output(task, claimed, data[:-1] + bytes([data[-1] ^ 1])))
        for field, changed in [
            ("request_id", "another"),
            ("round_challenge", "new-round"),
            ("profile", "other"),
            ("layer", 1),
            ("checkpoint_sha256", "2" * 64),
            ("token_ids_sha256", "3" * 64),
            ("shape", (1, 3, 171)),
        ]:
            with self.subTest(field=field):
                altered = replace(task, **{field: changed})
                self.assertFalse(verify_output(altered, claimed, data))
        # This is a PUBLIC tag, so relabeling the same output is possible.
        other = replace(task, round_challenge="new-round")
        self.assertTrue(verify_output(other, bind_task(other, claimed.root), data))

    def test_all_openings_for_even_and_odd_tree_geometries(self):
        words = [1, 127, 128, 129, 383, 385, 1001]
        words.extend(128 * leaves - 1 for leaves in range(1, 18))
        for length in words:
            data = payload(2 * length)
            task = task_for(data)
            claimed = bind_task(task, raw_root(data))
            for index in range(leaf_count(len(data))):
                chunk, path = opening(data, index)
                with self.subTest(words=length, index=index):
                    self.assertTrue(verify_opening(task, claimed, index, chunk, path))
                    damaged = bytes([chunk[0] ^ 1]) + chunk[1:]
                    self.assertFalse(verify_opening(task, claimed, index, damaged, path))

    def test_paths_cannot_change_offset_depth_or_missing_child(self):
        data = payload(3 * 256)
        task = task_for(data)
        claimed = bind_task(task, raw_root(data))
        chunk, path = opening(data, 2)
        self.assertIsNone(path[0])
        for index, raw, siblings in [
            (0, chunk, path),
            (2, chunk[:-1], path),
            (2, chunk + b"\0", path),
            (2, chunk, path[:-1]),
            (2, chunk, path + (bytes(32),)),
            (2, chunk, (bytes(32), *path[1:])),
            (2, chunk, list(path)),
            (2, chunk, (None, bytearray(path[1]))),
            (2, bytearray(chunk), path),
        ]:
            with self.subTest(index=index, raw_type=type(raw), path_type=type(siblings)):
                self.assertFalse(verify_opening(task, claimed, index, raw, siblings))
        changed = replace(task, round_challenge="other")
        self.assertFalse(verify_opening(changed, claimed, 2, chunk, path))
        with self.assertRaises(IndexError):
            opening(data, -1)
        with self.assertRaises(IndexError):
            opening(data, 3)
        with self.assertRaises(TypeError):
            opening(data, True)


class MalformedInputs(unittest.TestCase):
    def test_task_rejects_noncanonical_fields_and_overflow(self):
        base = dict(
            request_id="r",
            round_challenge="c",
            checkpoint_sha256="0" * 64,
            token_ids_sha256="1" * 64,
            profile="p",
            layer=0,
            shape=(1, 2, 3),
        )
        bad = [
            ("shape", (1, 0, 3)),
            ("shape", (True, 2, 3)),
            ("shape", (1.0, 2, 3)),
            ("shape", "123"),
            ("shape", (1, 2)),
            ("shape", (1, 1, 2**63)),
            ("layer", True),
            ("layer", -1),
            ("request_id", ""),
            ("profile", None),
            ("checkpoint_sha256", "A" * 64),
            ("token_ids_sha256", "f" * 63),
        ]
        for key, value in bad:
            with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                Task(**dict(base, **{key: value}))
        large = Task(**dict(base, shape=(1, 1, (2**64 - 1) // 2)))
        self.assertEqual(large.nbytes, 2**64 - 2)
        self.assertFalse(verify_output(large, Commitment(bytes(32), bytes(32)), b""))

    def test_binary_and_header_boundaries(self):
        self.assertEqual((LEAF_BYTES, DIGEST_BYTES, len(ZERO_DIGEST)), (256, 32, 32))
        self.assertEqual(leaf_count(0), 1)
        self.assertEqual(leaf_count(2**64 - 1), 2**56)
        for size in [-1, 2**64, True, 1.0, "2"]:
            with self.subTest(size=size), self.assertRaises((TypeError, ValueError)):
                leaf_count(size)
        for operation in [
            lambda: digest("text"),
            lambda: digest(4),
            lambda: leaf_hash(b"x", 2, 0),
            lambda: leaf_hash(b"", 1, 1),
            lambda: parent_hash(bytes(31), None, 1, 1, 0),
            lambda: parent_hash(bytes(32), b"", 1, 1, 0),
            lambda: parent_hash(bytes(32), None, 1, 0, 0),
            lambda: parent_hash(bytes(32), None, 1, 2**32, 0),
            lambda: parent_hash(bytes(32), None, 1, 1, 2**64),
            lambda: Commitment(bytes(31), bytes(32)),
            lambda: Commitment(bytes(32), "0" * 32),
        ]:
            with self.assertRaises((TypeError, ValueError)):
                operation()

    def test_token_rejects_ambiguous_or_unrepresentable_values(self):
        for ids in [
            [],
            [[]],
            [[1], [1, 2]],
            [[True]],
            [[1.0]],
            [["1"]],
            [[2**63]],
            [[-(2**63) - 1]],
            "123",
            {0: [1]},
        ]:
            with self.subTest(ids=ids), self.assertRaises((TypeError, ValueError)):
                token_digest(ids)

    def test_verifiers_fail_closed_on_malformed_records(self):
        data = payload(258)
        task = task_for(data)
        claimed = bind_task(task, raw_root(data))
        chunk, path = opening(data, 0)
        for bad_task, bad_claim, reference in [
            (None, claimed, data),
            ({}, claimed, data),
            (task, None, data),
            (task, {"root": claimed.root}, data),
            (task, claimed, None),
            (task, claimed, "text"),
            (task, claimed, 5),
        ]:
            self.assertFalse(verify_output(bad_task, bad_claim, reference))
        for index in [None, True, 0.0, -1, 2, 2**100]:
            self.assertFalse(verify_opening(task, claimed, index, chunk, path))
        for value in [None, (), [], b"", (None,), (bytes(31),)]:
            self.assertFalse(verify_opening(task, claimed, 0, chunk, value))
        # Simulate a malformed deserialized object bypassing the public constructor.
        object.__setattr__(claimed, "task_tag", bytearray(32))
        self.assertFalse(verify_output(task, claimed, data))
        self.assertFalse(verify_opening(task, claimed, 0, chunk, path))
        object.__setattr__(task, "shape", (1, 1, 2**64))
        self.assertFalse(verify_output(task, claimed, data))


if __name__ == "__main__":
    unittest.main()
