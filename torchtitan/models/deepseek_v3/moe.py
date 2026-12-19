# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.models.common.moe import TokenChoiceTopKRouter

# Shape suffix legend:
#   T = num tokens, E = num experts, G = num expert groups,
#   P = num experts per group, Q = two experts, L = num selected groups


class DeepSeekV3Router(TokenChoiceTopKRouter):
    """DeepSeek V3 router with optional group-limited expert selection."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_expert_groups: int | None = None
        num_limited_groups: int | None = None

        def __post_init__(self) -> None:
            if self.num_expert_groups is not None and self.num_expert_groups < 1:
                raise ValueError(
                    f"num_expert_groups must be positive, got {self.num_expert_groups}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_expert_groups = config.num_expert_groups
        self.num_limited_groups = config.num_limited_groups

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if self.num_expert_groups is None:
            return super()._select_experts(
                scores_TE,
                expert_bias_E,
                **router_kwargs,
            )
        if self.num_limited_groups is None:
            raise ValueError(
                "num_limited_groups must be set when num_expert_groups is set"
            )
        if self.num_experts % self.num_expert_groups != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by "
                f"num_expert_groups ({self.num_expert_groups})"
            )

        num_experts_per_group = self.num_experts // self.num_expert_groups
        if num_experts_per_group < 2:
            raise ValueError(
                f"num_experts_per_group ({num_experts_per_group}) must be >= 2"
            )

        return _group_limited_topk(
            scores_TE,
            expert_bias_E,
            num_expert_groups=self.num_expert_groups,
            num_limited_groups=self.num_limited_groups,
            top_k=self.top_k,
        )


@kernel_override("deepseek_v3_group_limited_topk")
def _group_limited_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> torch.Tensor:
    """Pick each token's top-k experts from its best-scoring expert groups.

    ``s_TE = scores_TE + expert_bias_E`` (``scores_TE`` alone without a bias; the
    router passes float32 for both). The E experts form G = ``num_expert_groups``
    contiguous groups of P = E / G. A group's score is the sum of its two largest
    ``s``. Each token keeps the L = ``num_limited_groups`` groups with the largest
    scores and returns the int64 ids ``(T, K)`` of the K = ``top_k`` largest ``s``
    among their experts.

    Both choices are ``torch.topk(..., sorted=False)``. On CUDA it breaks ties at the
    k-th value toward the smaller index and returns the ids above the k-th value in
    ascending order, followed by the ids equal to it. Route ``t * K + k`` follows
    this column order and the MoE combine sums a token's routes in it, so a kernel
    that picks the same experts in another order changes the combine's rounding.

    Forward only: the ids carry no gradient.

    This is the contract of a ``deepseek_v3_group_limited_topk`` kernel override.
    """
    scores_for_choice_TE = (
        scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    )
    scores_TGP = scores_for_choice_TE.unflatten(-1, (num_expert_groups, -1))
    top2_scores_TGQ = scores_TGP.topk(2, dim=-1).values
    group_scores_TG = top2_scores_TGQ.sum(dim=-1)
    selected_group_ids_TL = torch.topk(
        group_scores_TG,
        k=num_limited_groups,
        dim=-1,
        sorted=False,
    ).indices
    unselected_groups_TG = torch.ones_like(group_scores_TG, dtype=torch.bool)
    unselected_groups_TG.scatter_(-1, selected_group_ids_TL, False)
    scores_for_choice_TE = scores_TGP.masked_fill(
        unselected_groups_TG.unsqueeze(-1), float("-inf")
    ).flatten(-2)
    return torch.topk(
        scores_for_choice_TE,
        k=top_k,
        dim=-1,
        sorted=False,
    ).indices
