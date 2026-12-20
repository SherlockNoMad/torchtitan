# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from dataclasses import dataclass

import torch
import torch_remat as remat
from torch import nn

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.models.common.linear import GroupedLinear

# Shape suffix legend: R = routed rows, E = experts, I = input features,
# O = flattened output features, including stacked projections.


class GptOssGroupedLinear(GroupedLinear):
    """Grouped linear with GPT-OSS per-expert bias."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.bias = nn.Parameter(torch.empty(self.weight.shape[:-1]))

    def forward(
        self,
        input_RI: torch.Tensor,
        offsets_E: torch.Tensor,
        *,
        scores_R: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_RO = super().forward(input_RI, offsets_E, scores_R=scores_R)
        bias_RO = self._expand_grouped_bias(
            self.bias.flatten(1), offsets_E, output_RO.shape[0]
        )
        if scores_R is not None:
            bias_RO = (bias_RO * scores_R.reshape(-1, 1).to(torch.float32)).to(
                output_RO.dtype
            )
        # Match the matmul's policy: replaying even this cheap add after a saved
        # matmul would force retention of its full routed output.
        return remat.region(
            self._add_grouped_bias,
            self.remat_region_name("bias_add"),
            recompute=self.remat_should_recompute("grouped_mm"),
        )(output_RO, bias_RO.reshape_as(output_RO))

    @staticmethod
    @kernel_override("gpt_oss_expand_grouped_bias")
    def _expand_grouped_bias(
        bias_EO: torch.Tensor,
        offsets_E: torch.Tensor,
        output_rows: int,
    ) -> torch.Tensor:
        """Expand expert bias across routed rows and zero-valued tail padding.

        Row ``r`` of the result is ``bias_EO[e]`` for the expert ``e`` that owns
        it, ``offsets_E[e - 1] <= r < offsets_E[e]`` (lower bound 0 for
        ``e = 0``), and zero for the tail rows ``r >= offsets_E[E - 1]``.

        Args:
            bias_EO: Biases of the local experts ``[E, O]`` (E local experts
                under EP; O = ``num_linears * out_features``, e.g. the stacked
                gate and up projections of w13). The ``bias`` parameter: bf16
                under FSDP mixed precision, else fp32.
            offsets_E: Exclusive cumulative row end of each expert ``[E]``,
                int32, non-decreasing; experts may own no rows.
            output_rows: R, the number of routed rows, ``>= offsets_E[E - 1]``.

        Returns:
            ``[R, O]`` in ``bias_EO``'s dtype, copied bias rows (no rounding),
            computed without a host sync (eager passes ``output_size``).

        Backward returns the gradient of ``bias_EO`` only: row ``e`` is the sum
        of the ``[R, O]`` gradient over expert ``e``'s rows (tail rows
        dropped). Eager sums with ``index_add`` (``repeat_interleave``'s
        backward) in ``bias_EO``'s dtype: under deterministic algorithms one
        row at a time in row order, rounding after each add; otherwise with
        atomics in no fixed order.
        """
        counts_E = torch.diff(torch.cat((offsets_E.new_zeros(1), offsets_E)))
        tail_count = (output_rows - offsets_E[-1]).unsqueeze(0).to(counts_E.dtype)
        padded_bias = torch.cat((bias_EO, bias_EO.new_zeros(1, bias_EO.shape[-1])))
        return padded_bias.repeat_interleave(
            torch.cat((counts_E, tail_count)).long(),
            dim=0,
            output_size=output_rows,
        )

    def _add_grouped_bias(
        self,
        output_RO: torch.Tensor,
        bias_RO: torch.Tensor,
    ) -> torch.Tensor:
        return output_RO + bias_RO.to(output_RO.dtype)
