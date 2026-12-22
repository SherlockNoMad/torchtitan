# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flash-Next normalization conventions and rounding boundaries."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.norm import GatedRMSNorm
from torchtitan.models.qwen3_5.model import OffsetRMSNorm

# T = tokens, S = residual streams, D = features, C = S * D, H = heads,
# V = value head dimension.


@local_compile(
    "offset_rmsnorm", is_batch_invariant=False, is_bitwise=False, recompile_limit=16
)
def _grouped_offset_rmsnorm_region(
    x_TC: torch.Tensor, weight_C: torch.Tensor, *, group_size: int, eps: float
) -> torch.Tensor:
    """The ``offset_rmsnorm`` region: ``_grouped_offset_rmsnorm`` without its override.

    ``embedding._ple_gate``, the ``ple_gate`` region, runs it too, so the
    region still covers ``PLELayer``'s norms when ``ple_gate`` runs eagerly.
    """
    # Unflatten before casting to fp32: with the cast first, Inductor fuses the
    # backward into one 2D reduction over S * D (1.5x slower static T, 4.8x
    # slower dynamic T at group_size=2560 on GB300).
    x_TSD = x_TC.unflatten(-1, (-1, group_size)).float()
    normed_TSD = F.rms_norm(x_TSD, (group_size,), None, eps)
    return (normed_TSD.flatten(-2) * (1 + weight_C.float())).to(x_TC.dtype)


@kernel_override("grouped_offset_rmsnorm")
def _grouped_offset_rmsnorm(
    x_TC: torch.Tensor, weight_C: torch.Tensor, *, group_size: int, eps: float
) -> torch.Tensor:
    """RMSNorm over each group of ``group_size`` channels, scaled by ``1 + weight_C``.

    Kernel contract (S = C / group_size streams of D = group_size features):

    - Inputs: ``x_TC`` ``[T, C]``, bf16 in mixed-precision training;
      ``weight_C`` ``[C]``, bf16 under FSDP mixed precision.
    - Output: ``[T, C]`` in ``x_TC``'s dtype. In float32: each stream
      ``x_TC.unflatten(-1, (S, D)).float()`` normalized on its own by
      ``F.rms_norm`` without a weight, flattened back and times
      ``1 + weight_C.float()``, rounded once.
    - Backward: the gradients of ``x_TC`` and ``weight_C`` in their dtypes,
      autograd's of the float32 ops above; the weight gradient sums over T in
      float32.
    """
    return _grouped_offset_rmsnorm_region(
        x_TC, weight_C, group_size=group_size, eps=eps
    )


class GroupedOffsetRMSNorm(OffsetRMSNorm):
    """Apply (1 + weight) RMSNorm independently to each residual stream."""

    @dataclass(kw_only=True, slots=True)
    class Config(OffsetRMSNorm.Config):
        group_size: int

        def __post_init__(self):
            if self.group_size <= 0 or self.dim % self.group_size:
                raise ValueError("group_size must be positive and divide dim")

    def __init__(self, config: Config):
        super().__init__(config)
        self.group_size = config.group_size

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return _grouped_offset_rmsnorm(
            input, self.weight, group_size=self.group_size, eps=self.eps
        )


def _apply_input_dtype_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    eps: float,
) -> torch.Tensor:
    """``InputDtypeGatedRMSNorm``'s math; its callers hold the ``gated_rmsnorm`` region.

    The unweighted float32 RMSNorm rounded to ``x_THV``'s dtype, times
    ``weight_V`` in that dtype, times ``activation(gate_THV.float())``, cast back.
    """
    normalized_THV = F.rms_norm(x_THV.float(), (x_THV.shape[-1],), eps=eps)
    normalized_THV = normalized_THV.to(x_THV.dtype) * weight_V
    return (normalized_THV * activation(gate_THV.float())).to(x_THV.dtype)


@kernel_override("input_dtype_sigmoid_gated_rmsnorm")
@local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
def _input_dtype_sigmoid_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """``InputDtypeGatedRMSNorm`` with ``Sigmoid``, as Flash-Next's GatedDeltaNet runs it.

    Kernel contract:

    - Inputs: ``x_THV`` and ``gate_THV`` ``[T, H, V]``, bf16 in mixed-precision
      training; ``weight_V`` ``[V]`` in ``x_THV``'s dtype (FSDP mixed precision
      casts it).
    - Output: ``[T, H, V]`` in ``x_THV``'s dtype:
      ``F.rms_norm(x_THV.float(), (V,), eps=eps)`` (no weight, float32)
      rounded to ``x_THV``'s dtype, times ``weight_V`` in that dtype, then
      times ``sigmoid(gate_THV.float())`` in float32, rounded once.
    - Backward: the gradients of ``x_THV``, ``gate_THV`` and ``weight_V`` in
      their dtypes, autograd's of the ops above; the weight gradient reduces
      over T and H as autograd does for the ``x_THV``-dtype product.
    """
    return _apply_input_dtype_gated_rmsnorm(
        x_THV, gate_THV, weight_V, torch.sigmoid, eps=eps
    )


class InputDtypeGatedRMSNorm(GatedRMSNorm):
    """Round the unweighted RMSNorm before the learned scale and FP32 gate.

    This ordering matches the released Qwen4Exp reference in BF16. A
    ``Sigmoid`` gate runs as the ``input_dtype_sigmoid_gated_rmsnorm`` kernel
    override point.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GatedRMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # Exact types: a subclass of this norm (one that overrides only
        # _gated_rmsnorm) or of the activation may compute something else.
        if type(self) is InputDtypeGatedRMSNorm and type(self.activation_fn) is Sigmoid:
            return _input_dtype_sigmoid_gated_rmsnorm(
                input, gate, self.weight, eps=self.eps
            )
        return self._gated_rmsnorm(input, gate)

    @local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
    def _gated_rmsnorm(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _apply_input_dtype_gated_rmsnorm(
            input, gate, self.weight, self.activation_fn, eps=self.eps
        )
