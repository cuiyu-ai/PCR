"""CPU-only known-answer, format and source checks; no CUDA initialization."""

import ast
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from argparse import ArgumentTypeError
from copy import deepcopy
from pathlib import Path

import numpy as np
from baselines._factor_math import array_digest, canonical, make_factors
from baselines.fixture_io import load_raw_fixture


def _ast_value(value):
    """Stable structural form across Python 3.10/3.12 AST schema additions.

    Ignore absent/default-empty node fields, including 3.12's type_params=[],
    but keep list positions and meaningful scalar values such as False/0/"".
    """
    if isinstance(value, ast.AST):
        fields = [[name, _ast_value(field)] for name, field in sorted(ast.iter_fields(value))
                  if field is not None and not (isinstance(field, list) and not field)]
        return [type(value).__name__, fields]
    if isinstance(value, list):
        return [_ast_value(item) for item in value]
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    return value


def _ast_hash(node):
    encoded = json.dumps(_ast_value(node), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _code_ast_hash(node):
    """Fingerprint executable structure while excluding docstrings/comments."""
    class StripDocstrings(ast.NodeTransformer):
        def clean(self, value):
            self.generic_visit(value)
            if (value.body and isinstance(value.body[0], ast.Expr)
                    and isinstance(value.body[0].value, ast.Constant)
                    and isinstance(value.body[0].value.value, str)):
                value.body.pop(0)
            return value

        visit_Module = clean
        visit_ClassDef = clean
        visit_FunctionDef = clean
        visit_AsyncFunctionDef = clean

    return _ast_hash(StripDocstrings().visit(deepcopy(node)))


class StandaloneBaselineCPU(unittest.TestCase):
    def test_public_imports(self):
        from baselines import (
            LowRankCorrectedBF16,
            NativeBF16,
            PerturbRecomputeFP32,
        )
        from baselines.low_rank_corrected_bf16 import LowRankCorrectedBF16 as Corrected
        from baselines.perturb_recompute_fp32 import PerturbRecomputeFP32 as Recompute

        self.assertIs(LowRankCorrectedBF16, Corrected)
        self.assertIs(PerturbRecomputeFP32, Recompute)
        self.assertEqual(LowRankCorrectedBF16.__name__, "LowRankCorrectedBF16")
        self.assertEqual(PerturbRecomputeFP32.__name__, "PerturbRecomputeFP32")
        self.assertEqual(NativeBF16.__name__, "NativeBF16")
        self.assertEqual(LowRankCorrectedBF16.__module__, "baselines.low_rank_corrected_bf16")
        self.assertEqual(PerturbRecomputeFP32.__module__, "baselines.perturb_recompute_fp32")

    def test_cli_uses_canonical_names(self):
        from baselines.cli import ARM_LABELS, ARMS, _canonical_arm, main

        self.assertEqual(tuple(_canonical_arm(name) for name in ARMS), ARMS)
        self.assertEqual(ARM_LABELS["low_rank_corrected_bf16"], "Low-Rank Corrected BF16")
        self.assertEqual(ARM_LABELS["perturb_recompute_fp32"], "Perturb-and-Recompute FP32")
        text = io.StringIO()
        with contextlib.redirect_stdout(text), self.assertRaises(SystemExit) as stopped:
            main(["--help"])
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn("low_rank_corrected_bf16", text.getvalue())
        self.assertIn("perturb_recompute_fp32", text.getvalue())
        with self.assertRaises(ArgumentTypeError):
            _canonical_arm("unknown_method")

    def test_sampler_known_answer(self):
        values = make_factors((3, 5, 7), 2, .01, 1.25, .75,
                              {"context": "pcr-cpu-known-answer", "seed": 17})
        expected = [
            "f3523ab5d53119840e3874a464ce5bd8279a99d39d2c922ade03432512e30d16",
            "d0a5e6de9aa7c6b2d1669458c4d0ae524d5faf3cdb738de10d575903b65d5c4a",
            "d5452ee9516575f61de3d713778d3cf0fac3a7b76d0cf0611f3781eef563b781",
            "b2e3656ce43eb31670ca45e3d6ec775fc81e9541502f357a670b4da037046262",
        ]
        self.assertEqual([array_digest(a) for a in values], expected)
        self.assertEqual([a.shape for a in values], [(3, 2), (2, 5), (5, 2), (2, 7)])

    def test_canonical_seed(self):
        self.assertEqual(canonical({"b": 2, "a": "汉"}), canonical({"a": "汉", "b": 2}))
        with self.assertRaises(ValueError):
            canonical({"nonfinite": float("nan")})

    def test_digest_binds_shape_and_dtype(self):
        data = np.arange(6, dtype=np.float32)
        self.assertNotEqual(array_digest(data), array_digest(data.reshape(2, 3)))
        self.assertNotEqual(array_digest(data), array_digest(data.view(np.uint32)))

    def test_raw_fixture_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.npz"
            x = np.arange(30, dtype="<u2").reshape(2, 3, 5)
            w = np.arange(35, dtype="<u2").reshape(7, 5)
            b = np.arange(7, dtype="<u2")
            np.savez(path, activation=x, weight=w, bias=b, metadata=np.array("ignored"))
            result = load_raw_fixture(path)
            for key, expected in zip(("activation", "weight", "bias"), (x, w, b)):
                np.testing.assert_array_equal(result[key], expected)
            np.savez(path, activation=x.astype(np.float32), weight=w, bias=b)
            with self.assertRaises(TypeError):
                load_raw_fixture(path)
            np.savez(path, activation=x, weight=w[:, :4], bias=b)
            with self.assertRaises(ValueError):
                load_raw_fixture(path)
            np.savez(path, activation=x, weight=w)
            with self.assertRaises(ValueError):
                load_raw_fixture(path)

    def test_packaged_source_fingerprints(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "pcr-baseline-provenance-v2")
        self.assertEqual(manifest["path_base"], "baselines/")
        self.assertEqual(set(manifest["sources"]), {
            "_ordered_recompute.py", "_factor_math.py",
            "low_rank_corrected_bf16.py", "cuda/ordered_core.cu",
        })
        for relative, entry in manifest["sources"].items():
            path = root / relative
            self.assertTrue(path.resolve().is_relative_to(root))
            data = path.read_bytes()
            self.assertEqual(len(data), entry["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
            if path.suffix == ".py":
                self.assertEqual(_code_ast_hash(ast.parse(data.decode("utf-8"))),
                                 entry["code_ast_sha256"])

    def test_cuda_function_fingerprints(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        text = (root / "cuda" / "ordered_core.cu").read_text(encoding="utf-8")
        count = 0
        for entry in manifest["cuda_functions"]:
            self.assertEqual(entry["source"], "cuda/ordered_core.cu")
            marker = entry["marker"]
            start = text.index(marker)
            left, depth = text.index("{", start), 0
            for end in range(left, len(text)):
                depth += (text[end] == "{") - (text[end] == "}")
                if depth == 0:
                    break
            self.assertEqual(hashlib.sha256(text[start:end + 1].encode()).hexdigest(),
                             entry["utf8_sha256"])
            self.assertEqual(text.count("\n", 0, start) + 1, entry["line_start"])
            self.assertEqual(text.count("\n", 0, end) + 1, entry["line_end"])
            count += 1
        self.assertEqual(count, 8)

    def test_ordered_core_executable_fingerprint(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        entry = manifest["sources"]["_ordered_recompute.py"]
        self.assertEqual(hashlib.sha256((root / "_ordered_recompute.py").read_bytes()).hexdigest(),
                         entry["sha256"])
        tree = ast.parse((root / "_ordered_recompute.py").read_text(encoding="utf-8"))
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "OrderedRecompute"]
        self.assertEqual(len(classes), 1)
        self.assertEqual(_code_ast_hash(tree), entry["code_ast_sha256"])

    def test_factor_sampler_ast_identity(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        tree = ast.parse((root / "_factor_math.py").read_text(encoding="utf-8"))
        actual = {node.name: _code_ast_hash(node)
                  for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual(actual, manifest["factor_function_code_ast_sha256"])

    def test_code_fingerprint_excludes_only_docstrings(self):
        first = ast.parse('"""Module A."""\nclass C:\n """Class A."""\n def f(self):\n  """A."""\n  return "value"')
        second = ast.parse('"""Module B."""\nclass C:\n """Class B."""\n def f(self):\n  """B."""\n  return "value"')
        changed = ast.parse('"""Module B."""\nclass C:\n """Class B."""\n def f(self):\n  """B."""\n  return "different"')
        self.assertEqual(_code_ast_hash(first), _code_ast_hash(second))
        self.assertNotEqual(_code_ast_hash(first), _code_ast_hash(changed))
        self.assertNotEqual(_ast_hash(first), _ast_hash(second))

    def test_ast_fingerprint_version_defaults(self):
        node = ast.parse("def f(x): return x + 0").body[0]
        original = _ast_hash(node)
        previous_fields = node._fields
        node._fields = previous_fields + ("future_empty_list", "future_optional")
        node.future_empty_list, node.future_optional = [], None
        self.assertEqual(_ast_hash(node), original)
        node.future_empty_list = [ast.Constant(value=0)]
        self.assertNotEqual(_ast_hash(node), original)
        self.assertNotEqual(_ast_hash(ast.Constant(value=False)), _ast_hash(ast.Constant(value=0)))


if __name__ == "__main__":
    unittest.main()
