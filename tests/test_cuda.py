"""Run CUDA byte parity and integration checks when the optional runtime is present."""

from __future__ import annotations

import importlib.util
import unittest
from unittest.mock import patch

from pcr import CudaCommitter, PrefillObserver, Task, bind_task, raw_root, token_digest


def _task(layer: int, shape: tuple[int, int, int], *, request_id: str = "test-prefill") -> Task:
    batch, tokens, _ = shape
    return Task(
        request_id=request_id,
        round_challenge="round-1",
        checkpoint_sha256="01" * 32,
        token_ids_sha256=token_digest([list(range(tokens)) for _ in range(batch)]),
        profile="pcr-test-bf16",
        layer=layer,
        shape=shape,
    )


class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if any(importlib.util.find_spec(name) is None for name in ("torch", "cupy", "numpy")):
            raise unittest.SkipTest("optional Torch, CuPy and NumPy dependencies are required")
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("a CUDA device is required")
        cls.torch = torch

    def _expected(self, task, tensor):
        raw_bytes = tensor.view(self.torch.uint8).cpu().numpy().tobytes()
        return bind_task(task, raw_root(raw_bytes))

    def test_gpu_matches_cpu_for_leaf_and_tree_boundaries(self) -> None:
        torch = self.torch
        for fused_tail in (True, False):
            with CudaCommitter("cuda:0", 66000, fused_tail=fused_tail) as committer:
                for width, jobs in ((1, 1), (129, 3), (257, 4), (32897, 4)):
                    with self.subTest(fused_tail=fused_tail, width=width, jobs=jobs):
                        shape = (1, 1, width)
                        pairs = [
                            (
                                _task(layer, shape),
                                (torch.arange(width, device="cuda:0") + 32768 + layer)
                                .to(torch.int16)
                                .view(torch.bfloat16)
                                .reshape(shape),
                            )
                            for layer in range(jobs)
                        ]
                        pending = committer.enqueue_batch(pairs)
                        for (task, tensor), result in zip(pairs, pending, strict=True):
                            self.assertEqual(result.result(), self._expected(task, tensor))
                            self.assertTrue(result.done())

    def test_close_drains_different_producers_and_caches_results(self) -> None:
        torch = self.torch
        task1 = _task(0, (1, 5, 257))
        task2 = _task(1, task1.shape)
        with CudaCommitter("cuda:0", task1.nbytes) as committer:
            first_stream = torch.cuda.Stream()
            with torch.cuda.stream(first_stream):
                first = torch.empty(task1.shape, dtype=torch.bfloat16, device="cuda:0")
                first.fill_(-2.0)
                one = committer.enqueue(task1, first)
            second_stream = torch.cuda.Stream()
            with torch.cuda.stream(second_stream):
                second = torch.empty(task2.shape, dtype=torch.bfloat16, device="cuda:0")
                second.fill_(7.0)
                two = committer.enqueue(task2, second)
        self.assertEqual(one.result(), self._expected(task1, first))
        self.assertEqual(two.result(), self._expected(task2, second))
        self.assertIs(one.result(), one.result())
        self.assertEqual(committer.scratch_bytes, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            committer.enqueue(task1, first)

    def test_forward_adapter_calls_native_linear_once_and_observe_preserves_identity(self) -> None:
        torch = self.torch
        if not torch.cuda.is_bf16_supported():
            self.skipTest("native BF16 linear support is required")
        tasks = [_task(0, (1, 5, 7)), _task(3, (1, 5, 9)), _task(4, (1, 5, 9))]
        with CudaCommitter("cuda:0", tasks[-1].nbytes) as committer:
            with PrefillObserver(committer, tasks) as observer, torch.inference_mode():
                activation = torch.ones((1, 5, 8), dtype=torch.bfloat16, device="cuda:0")
                weight = torch.ones((7, 8), dtype=torch.bfloat16, device="cuda:0")
                bias = torch.zeros((7,), dtype=torch.bfloat16, device="cuda:0")
                linear = torch.nn.functional.linear
                reference = linear(activation, weight, bias)
                with patch.object(torch.nn.functional, "linear", wraps=linear) as observed:
                    output = observer(0, activation, weight, bias)
                    self.assertIsNone(observer(1, activation, weight, bias))
                    observed.assert_called_once_with(activation, weight, bias)
                self.assertTrue(torch.equal(reference.view(torch.int16), output.view(torch.int16)))
                second = torch.zeros(tasks[1].shape, dtype=torch.bfloat16, device="cuda:0")
                third = torch.ones(tasks[2].shape, dtype=torch.bfloat16, device="cuda:0")
                self.assertIs(observer.observe(3, second), second)
                with self.assertRaisesRegex(RuntimeError, "already observed"):
                    observer.observe(3, second)
                with self.assertRaisesRegex(RuntimeError, "did not produce"):
                    observer.finish()
                self.assertIs(observer.observe(4, third), third)
                result = observer.finish()
                self.assertEqual(list(result), [0, 3, 4])
                self.assertEqual(observer.native_linear_calls, 1)
                for task, tensor in zip(tasks, (output, second, third), strict=True):
                    self.assertEqual(result[task.layer], self._expected(task, tensor))
                result.clear()
                self.assertEqual(len(observer.finish()), len(tasks))


if __name__ == "__main__":
    unittest.main()
