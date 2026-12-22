# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest import mock

import torch
import torch._dynamo.testing
from torch.utils.checkpoint import checkpoint

from torchtitan.distributed.accelerator_graph import accelerator_graph_manager
from torchtitan.distributed.kernel_override import kernel_override, override_kernels


class _Scaler:
    factor = 3

    @kernel_override("test_kernel_override.scale")
    def scale(self, x: int, *, offset: int = 0) -> int:
        return x * self.factor + offset


def scale_kernel(self: _Scaler, x: int, *, offset: int = 0) -> int:
    """Importable kernel for the ``module.attribute`` form."""
    return -(x * self.factor + offset)


@kernel_override("test_kernel_override.square")
def square(x: torch.Tensor) -> torch.Tensor:
    return x * x


class TestKernelOverride(unittest.TestCase):
    def test_kernel_runs_only_inside_block(self):
        scaler = _Scaler()
        self.assertEqual(scaler.scale(2, offset=1), 7)
        with override_kernels(
            {"test_kernel_override.scale": f"{__name__}.scale_kernel"}
        ):
            # The kernel gets the declared function's arguments, self included.
            self.assertEqual(scaler.scale(2, offset=1), -7)
            with override_kernels({"test_kernel_override.scale": lambda s, x, **_: 0}):
                self.assertEqual(scaler.scale(2), 0)
            self.assertEqual(scaler.scale(2, offset=1), -7)
        self.assertEqual(scaler.scale(2, offset=1), 7)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "not declared"):
            with override_kernels({"test_kernel_override.missing": scale_kernel}):
                pass
        with self.assertRaisesRegex(ValueError, "already declared"):
            kernel_override("test_kernel_override.scale")(scale_kernel)
        with self.assertRaisesRegex(ValueError, "not a callable"):
            with override_kernels({"test_kernel_override.scale": f"{__name__}.nope"}):
                pass

    def test_profiling_tags(self):
        """While the profiler records, a call runs in a "ko::<name>" range, the
        backward of the nodes it created in "ko::<name>:bwd", and a call
        replayed inside backward (activation recompute) in "ko::<name>:rc";
        a bound kernel is tagged the same."""
        x = torch.ones(4, requires_grad=True)
        tag = "ko::test_kernel_override.square"
        cpu = [torch.profiler.ProfilerActivity.CPU]
        for kernels in ({}, {"test_kernel_override.square": lambda t: t.pow(2)}):
            with override_kernels(kernels), torch.profiler.profile(activities=cpu) as p:
                square(x).sum().backward()
                checkpoint(square, x, use_reentrant=False).sum().backward()
            names = [e.name for e in p.events()]
            self.assertEqual(names.count(tag), 2, kernels)  # the two forwards
            self.assertEqual(names.count(tag + ":rc"), 1, kernels)
            # MulBackward0 / PowBackward0, twice: no AccumulateGrad
            self.assertEqual(names.count(tag + ":bwd"), 2, kernels)

    def test_no_tagging_work_without_a_profiler(self):
        x = torch.ones(4, requires_grad=True)
        no = mock.Mock(side_effect=AssertionError("tagged without a profiler"))
        with (
            mock.patch.object(torch.profiler, "record_function", no),
            mock.patch.object(torch.autograd.graph, "node_creation_hook", no),
        ):
            square(x).sum().backward()

    def test_tagging_state_does_not_recompile(self):
        """Under torch.compile a call reads no tagging state, so starting the
        profiler or a capture doesn't recompile the region around it."""
        counter = torch._dynamo.testing.CompileCounter()
        fn = torch.compile(lambda t: square(t) + 1, backend=counter)
        x = torch.ones(4)
        fn(x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
            fn(x)
        with mock.patch.object(accelerator_graph_manager, "annotating", True):
            fn(x)
        self.assertEqual(counter.frame_count, 1)


if __name__ == "__main__":
    unittest.main()
