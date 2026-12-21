# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared normalization modules."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import Sigmoid, SiLU, UnaryActivationFn
from torchtitan.models.common.nn_modules import RMSNorm

# T = tokens, D = model dimension, H = heads, V = value head dimension.


def _apply_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    eps: float,
) -> torch.Tensor:
    """``GatedRMSNorm``'s math: ``rms_norm(x_THV, weight_V) * activation(gate_THV)``.

    In float32, cast back to ``x_THV``'s dtype. Its callers hold the
    ``gated_rmsnorm`` region.
    """
    input_dtype = x_THV.dtype
    normalized = F.rms_norm(
        x_THV.float(),
        (x_THV.shape[-1],),
        weight_V.float(),
        eps,
    )
    return (normalized * activation(gate_THV.float())).to(input_dtype)


@kernel_override("sigmoid_gated_rmsnorm")
@local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
def _sigmoid_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """``GatedRMSNorm`` with ``Sigmoid``: ``rms_norm(x_THV, weight_V) * sigmoid(gate_THV)``.

    Kernel contract (Kimi K3's KDA ``output_norm``):

    - Inputs: ``x_THV`` and ``gate_THV`` ``[T, H, V]``, bf16 in mixed-precision
      training; ``weight_V`` ``[V]``, bf16 under FSDP mixed precision.
    - Output: ``[T, H, V]`` in ``x_THV``'s dtype. In float32:
      ``F.rms_norm(x_THV.float(), (V,), weight_V.float(), eps)`` times
      ``sigmoid(gate_THV.float())``, rounded once.
    - Backward: the gradients of ``x_THV``, ``gate_THV`` and ``weight_V`` in
      their dtypes, autograd's of the float32 ops above; the weight gradient
      sums over T and H in float32.
    """
    return _apply_gated_rmsnorm(x_THV, gate_THV, weight_V, torch.sigmoid, eps=eps)


@kernel_override("silu_gated_rmsnorm")
@local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
def _silu_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """``GatedRMSNorm`` with ``SiLU``: ``rms_norm(x_THV, weight_V) * silu(gate_THV)``.

    Kernel contract (Qwen3.5's GatedDeltaNet ``norm``):

    - Inputs: ``x_THV`` and ``gate_THV`` ``[T, H, V]``, bf16 in mixed-precision
      training; ``x_THV`` may be strided (the GDN kernel's output is
      token-minor). ``weight_V`` ``[V]``, float32 (Qwen3.5 keeps it out of
      mixed precision).
    - Output: ``[T, H, V]`` in ``x_THV``'s dtype. In float32:
      ``F.rms_norm(x_THV.float(), (V,), weight_V.float(), eps)`` times
      ``silu(gate_THV.float())``, rounded once.
    - Backward: the gradients of ``x_THV``, ``gate_THV`` and ``weight_V`` in
      their dtypes, autograd's of the float32 ops above; the weight gradient
      sums over T and H in float32.
    """
    return _apply_gated_rmsnorm(x_THV, gate_THV, weight_V, F.silu, eps=eps)


class GatedRMSNorm(Module):
    """Apply RMSNorm followed by a unary gate activation.

    A ``Sigmoid`` or ``SiLU`` gate runs as the ``sigmoid_gated_rmsnorm`` or
    ``silu_gated_rmsnorm`` kernel override point.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float
        activation_fn: UnaryActivationFn.Config

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.activation_fn = config.activation_fn.build()
        self.weight = nn.Parameter(torch.empty(config.dim))

    def forward(
        self,
        input: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        # Exact types: a subclass of this norm (one that overrides only
        # _gated_rmsnorm) or of the activation may compute something else.
        if type(self) is GatedRMSNorm:
            if type(self.activation_fn) is Sigmoid:
                return _sigmoid_gated_rmsnorm(input, gate, self.weight, eps=self.eps)
            if type(self.activation_fn) is SiLU:
                return _silu_gated_rmsnorm(input, gate, self.weight, eps=self.eps)
        return self._gated_rmsnorm(input, gate)

    @local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
    def _gated_rmsnorm(
        self,
        input: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return _apply_gated_rmsnorm(
            input, gate, self.weight, self.activation_fn, eps=self.eps
        )


@kernel_override("residual_sum_and_rmsnorm")
@local_compile("residual_sum_and_norm", is_batch_invariant=False, is_bitwise=False)
def _residual_sum_and_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``residual_sum_and_norm`` with an ``RMSNorm``: ``(h, rms_norm(h, weight_D))``.

    Kernel contract:

    - Inputs: ``residual_TD`` and ``delta_TD`` ``[T, D]`` in one dtype, bf16 in
      mixed-precision training; ``weight_D`` ``[D]`` in that dtype (FSDP mixed
      precision casts it).
    - Outputs: ``h_TD = residual_TD + delta_TD`` rounded to the input dtype, and
      ``F.rms_norm(h_TD, (D,), weight_D, eps)``: statistics and normalization in
      float32, rounded once to the input dtype. Both ``[T, D]``.
    - Backward: the gradients of ``residual_TD`` and ``delta_TD``, each the sum
      of ``h_TD``'s output gradient and the norm's input gradient in the input
      dtype, and of ``weight_D``, summed over T in float32.
    """
    h_TD = residual_TD + delta_TD
    return h_TD, F.rms_norm(h_TD, (h_TD.shape[-1],), weight_D, eps)


@local_compile("residual_sum_and_norm", is_batch_invariant=False, is_bitwise=False)
def _residual_sum_and_norm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_TD = residual_TD + delta_TD
    return h_TD, norm(h_TD)


def residual_sum_and_norm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the residual sum and its module-normalized value.

    An ``RMSNorm`` with a weight runs as the ``residual_sum_and_rmsnorm``
    kernel override point.

    Example:
        x, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
    """
    # Exact type: a subclass may normalize differently (Inkling2RMSNorm).
    if type(norm) is RMSNorm and norm.weight is not None and norm.eps is not None:
        return _residual_sum_and_rmsnorm(
            residual_TD, delta_TD, norm.weight, eps=norm.eps
        )
    return _residual_sum_and_norm(residual_TD, delta_TD, norm)


__all__ = ["GatedRMSNorm", "residual_sum_and_norm"]
