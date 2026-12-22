# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.accelerator_graph import (
    accelerator_graph_manager,
    accelerator_graph_teardown,
    get_accelerator_graph_annotations,
)
from torchtitan.distributed.kernel_override import kernel_override


@kernel_override("test_kernel_override_tags.silu_mul")
def silu_mul(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(x) * x


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.graph_annotations.is_available(),
    "needs CUDA graph annotations (cuda-bindings, a CUDA >= 13.1 driver)",
)
class TestKernelOverrideGraphTags(unittest.TestCase):
    def tearDown(self):
        accelerator_graph_teardown()

    def test_captured_kernels_carry_the_tag(self):
        """An accelerator graph capture tags the call's kernels, forward and
        backward, by graph node."""
        x = torch.randn(4096, device="cuda", requires_grad=True)

        def step(x):
            silu_mul(x).square().sum().backward()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            step(x)  # warm up outside the capture
        torch.cuda.current_stream().wait_stream(stream)
        accelerator_graph_manager.maybe_initialize()
        accelerator_graph_manager.capture(step, (x,), annotation_config=None)
        self.assertFalse(accelerator_graph_manager.annotating)
        tags = [a for v in get_accelerator_graph_annotations().values() for a in v]
        name = "ko::test_kernel_override_tags.silu_mul"
        self.assertIn({"name": name}, tags)
        self.assertIn({"name": name, "autograd_phase": "backward"}, tags)


if __name__ == "__main__":
    unittest.main()
